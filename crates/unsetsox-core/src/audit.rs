//! Audio quality & health audit engine (`unsetsox audit`).
//!
//! Inspects decoded audio buffers or files for common production and AI-dataset defects:
//! - Digital clipping (samples reaching full-scale `|x| >= clip_sample_threshold`)
//! - True Peak ceiling exceedance (4x oversampled ITU-R BS.1770-4 dBTP)
//! - DC offset bias (per-channel mean amplitude above `max_dc_offset`)
//! - Digital / near-digital silence (overall RMS below `silence_rms_db` or zero frames)
//! - Optional integrated LUFS loudness bounds (`min_lufs` / `max_lufs`)

use std::fmt;
use std::path::Path;

use crate::codec::decode_file;
use crate::error::{CoreError, Result};
use crate::format::FileFormatOptions;
use crate::loudnorm::measure_loudness;
use crate::pipeline::AudioBuffer;

/// Configurable thresholds for [`audit_buffer`] and [`audit_file`].
#[derive(Debug, Clone, PartialEq)]
pub struct AuditThresholds {
    /// Absolute sample threshold above which a sample counts as clipped (default `0.9999`).
    pub clip_sample_threshold: f64,
    /// Maximum allowed 4x oversampled True Peak in dBTP (default `-1.0`).
    pub max_true_peak_dbtp: f64,
    /// Maximum allowed absolute per-channel DC offset (default `0.005`, ~-46 dBFS).
    pub max_dc_offset: f64,
    /// RMS floor in dBFS below which a file is flagged as silent (default `-60.0`).
    pub silence_rms_db: f64,
    /// Optional minimum integrated LUFS loudness bound.
    pub min_lufs: Option<f64>,
    /// Optional maximum integrated LUFS loudness bound.
    pub max_lufs: Option<f64>,
}

impl Default for AuditThresholds {
    fn default() -> Self {
        Self {
            clip_sample_threshold: 0.9999,
            max_true_peak_dbtp: -1.0,
            max_dc_offset: 0.005,
            silence_rms_db: -60.0,
            min_lufs: None,
            max_lufs: None,
        }
    }
}

/// Specific quality defect flagged by an audio audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditIssue {
    Clipped,
    TruePeakExceeded,
    DcOffset,
    Silent,
    LoudnessTooLow,
    LoudnessTooHigh,
}

impl AuditIssue {
    /// Machine-readable snake_case identifier for JSON output.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Clipped => "clipped",
            Self::TruePeakExceeded => "true_peak_exceeded",
            Self::DcOffset => "dc_offset",
            Self::Silent => "silent",
            Self::LoudnessTooLow => "loudness_too_low",
            Self::LoudnessTooHigh => "loudness_too_high",
        }
    }
}

impl fmt::Display for AuditIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Full quality audit metrics and flagged issues for a single audio buffer or file.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioAuditReport {
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub frames: usize,
    pub duration_secs: f64,
    pub peak_linear: f64,
    pub peak_db: f64,
    pub rms_db: f64,
    pub true_peak_dbtp: f64,
    pub integrated_lufs: f64,
    pub dc_offset: f64,
    pub clipped_samples: u64,
    pub issues: Vec<AuditIssue>,
    pub passed: bool,
}

fn linear_to_db(val: f64) -> f64 {
    if val <= 0.0 || !val.is_finite() {
        f64::NEG_INFINITY
    } else {
        20.0 * val.log10()
    }
}

/// Audits an in-memory `AudioBuffer` against `thresholds`.
#[must_use]
pub fn audit_buffer(
    buffer: &AudioBuffer,
    bits_per_sample: u32,
    thresholds: &AuditThresholds,
) -> AudioAuditReport {
    let fmt = buffer.format();
    let frames = buffer.frames();
    let ch = fmt.channels as usize;
    let duration_secs = if fmt.sample_rate > 0 {
        (frames as f64) / f64::from(fmt.sample_rate)
    } else {
        0.0
    };

    let samples = buffer.samples();
    let mut peak_linear = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut clipped_samples: u64 = 0;
    let mut ch_sums = vec![0.0_f64; ch];

    if ch > 0 {
        for frame in samples.chunks_exact(ch) {
            for (c, &s) in frame.iter().enumerate() {
                let a = s.abs();
                if a > peak_linear {
                    peak_linear = a;
                }
                if a >= thresholds.clip_sample_threshold {
                    clipped_samples = clipped_samples.saturating_add(1);
                }
                sum_sq += s * s;
                ch_sums[c] += s;
            }
        }
    }

    let rms_linear = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / (samples.len() as f64)).sqrt()
    };
    let peak_db = linear_to_db(peak_linear);
    let rms_db = linear_to_db(rms_linear);

    let dc_offset = if frames > 0 && ch > 0 {
        ch_sums
            .iter()
            .map(|&sum| (sum / (frames as f64)).abs())
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };

    let loudness = measure_loudness(buffer);

    let mut issues = Vec::new();
    if frames == 0 || !rms_db.is_finite() || rms_db < thresholds.silence_rms_db {
        issues.push(AuditIssue::Silent);
    }
    if clipped_samples > 0 {
        issues.push(AuditIssue::Clipped);
    }
    if loudness.true_peak_dbtp.is_finite()
        && loudness.true_peak_dbtp > thresholds.max_true_peak_dbtp
    {
        issues.push(AuditIssue::TruePeakExceeded);
    }
    if dc_offset > thresholds.max_dc_offset {
        issues.push(AuditIssue::DcOffset);
    }
    if let Some(min_l) = thresholds.min_lufs {
        if !loudness.integrated_lufs.is_finite() || loudness.integrated_lufs < min_l {
            issues.push(AuditIssue::LoudnessTooLow);
        }
    }
    if let Some(max_l) = thresholds.max_lufs {
        if loudness.integrated_lufs.is_finite() && loudness.integrated_lufs > max_l {
            issues.push(AuditIssue::LoudnessTooHigh);
        }
    }

    let passed = issues.is_empty();
    AudioAuditReport {
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
        bits_per_sample,
        frames,
        duration_secs,
        peak_linear,
        peak_db,
        rms_db,
        true_peak_dbtp: loudness.true_peak_dbtp,
        integrated_lufs: loudness.integrated_lufs,
        dc_offset,
        clipped_samples,
        issues,
        passed,
    }
}

/// Decodes an audio file and audits it against `thresholds`.
pub fn audit_file(path: &Path, thresholds: &AuditThresholds) -> Result<AudioAuditReport> {
    if !thresholds.clip_sample_threshold.is_finite() || thresholds.clip_sample_threshold <= 0.0 {
        return Err(CoreError::InvalidInput(
            "clip_sample_threshold must be finite and > 0".to_string(),
        ));
    }
    if !thresholds.max_dc_offset.is_finite() || thresholds.max_dc_offset < 0.0 {
        return Err(CoreError::InvalidInput(
            "max_dc_offset must be finite and >= 0".to_string(),
        ));
    }
    let (meta, buf) = decode_file(path, &FileFormatOptions::default())?;
    Ok(audit_buffer(&buf, meta.bits_per_sample, thresholds))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::format::AudioFormat;

    fn make_sine(sr: u32, ch: u32, secs: f64, amp: f64, dc: f64) -> Result<AudioBuffer> {
        let frames = (f64::from(sr) * secs).round() as usize;
        let mut samples = Vec::with_capacity(frames * (ch as usize));
        for i in 0..frames {
            let v = (amp * (2.0 * PI * 1000.0 * (i as f64) / f64::from(sr)).sin() + dc)
                .clamp(-1.0, 1.0);
            for _ in 0..ch {
                samples.push(v);
            }
        }
        let fmt = AudioFormat::try_new(sr, ch)?;
        AudioBuffer::from_interleaved(fmt, samples)
    }

    #[test]
    fn clean_audio_passes_default_audit() -> Result<()> {
        let buf = make_sine(48_000, 2, 1.0, 0.25, 0.0)?;
        let rep = audit_buffer(&buf, 24, &AuditThresholds::default());
        assert!(rep.passed);
        assert!(rep.issues.is_empty());
        assert_eq!(rep.clipped_samples, 0);
        assert!(rep.dc_offset < 1e-4);
        Ok(())
    }

    #[test]
    fn clipped_dc_and_silent_audio_are_flagged() -> Result<()> {
        let clipped = make_sine(48_000, 1, 0.5, 1.2, 0.0)?;
        let rep_clip = audit_buffer(&clipped, 16, &AuditThresholds::default());
        assert!(!rep_clip.passed);
        assert!(rep_clip.issues.contains(&AuditIssue::Clipped));
        assert!(rep_clip.issues.contains(&AuditIssue::TruePeakExceeded));
        assert!(rep_clip.clipped_samples > 0);

        let dc_buf = make_sine(48_000, 1, 0.5, 0.2, 0.05)?;
        let rep_dc = audit_buffer(&dc_buf, 16, &AuditThresholds::default());
        assert!(rep_dc.issues.contains(&AuditIssue::DcOffset));
        assert!(rep_dc.dc_offset > 0.04);

        let silent = AudioBuffer::try_zeros(AudioFormat::try_new(48_000, 1)?, 24_000)?;
        let rep_sil = audit_buffer(&silent, 16, &AuditThresholds::default());
        assert!(rep_sil.issues.contains(&AuditIssue::Silent));
        Ok(())
    }
}
