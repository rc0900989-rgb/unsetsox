//! ITU-R BS.1770-4 / EBU R128 loudness measurement and normalization (`loudnorm`).
//!
//! Pure-Rust, `#![forbid(unsafe_code)]`, zero-dependency implementation:
//! - Stage 1 high-shelf pre-filter + Stage 2 RLB high-pass (K-weighting)
//! - 400 ms gating blocks with 75% overlap (100 ms hop), `-70 LUFS` absolute gate,
//!   and `-10 LU` relative gate (Integrated LUFS)
//! - 4x oversampled True Peak (dBTP) using ITU-R BS.1770-4 Annex 2 48-tap polyphase FIR

use std::f64::consts::PI;

use crate::effect::Effect;
use crate::error::{CoreError, Result};
use crate::format::AudioFormat;
use crate::pipeline::AudioBuffer;

/// ITU-R BS.1770-4 Annex 2 Table 3: 48-tap 4x oversampling FIR filter
/// decomposed into 4 polyphase branches of 12 taps each (scaled by 4.0 for unity DC gain).
const TRUE_PEAK_PHASES: [[f64; 12]; 4] = [
    [
        0.001_708_984_375_0,
        0.010_986_328_125_0,
        -0.019_653_320_312_5,
        0.033_203_125_000_0,
        -0.059_448_242_187_5,
        0.137_329_101_562_5,
        0.972_167_968_750_0,
        -0.102_294_921_875_0,
        0.047_607_421_875_0,
        -0.026_611_328_125_0,
        0.014_892_578_125_0,
        -0.008_300_781_250_0,
    ],
    [
        -0.029_174_804_687_5,
        0.029_296_875_000_0,
        -0.051_757_812_500_0,
        0.089_111_328_125_0,
        -0.166_503_906_250_0,
        0.465_087_890_625_0,
        0.779_785_156_250_0,
        -0.200_317_382_812_5,
        0.101_562_500_000_0,
        -0.058_227_539_062_5,
        0.033_081_054_687_5,
        -0.018_920_898_437_5,
    ],
    [
        -0.018_920_898_437_5,
        0.033_081_054_687_5,
        -0.058_227_539_062_5,
        0.101_562_500_000_0,
        -0.200_317_382_812_5,
        0.779_785_156_250_0,
        0.465_087_890_625_0,
        -0.166_503_906_250_0,
        0.089_111_328_125_0,
        -0.051_757_812_500_0,
        0.029_296_875_000_0,
        -0.029_174_804_687_5,
    ],
    [
        -0.008_300_781_250_0,
        0.014_892_578_125_0,
        -0.026_611_328_125_0,
        0.047_607_421_875_0,
        -0.102_294_921_875_0,
        0.972_167_968_750_0,
        0.137_329_101_562_5,
        -0.059_448_242_187_5,
        0.033_203_125_000_0,
        -0.019_653_320_312_5,
        0.010_986_328_125_0,
        0.001_708_984_375_0,
    ],
];

/// Direct-form II transposed biquad section.
#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn process(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// Computes the two ITU-R BS.1770-4 K-weighting biquad stages for any sample rate.
/// Uses the exact specification coefficients at 48 kHz and bilinear-transformed
/// analog prototype coefficients at all other sample rates.
fn k_weighting_coeffs(sample_rate: u32) -> (BiquadCoeffs, BiquadCoeffs) {
    if sample_rate == 48_000 {
        let stage1 = BiquadCoeffs {
            b0: 1.535_124_859_586_97,
            b1: -2.691_696_189_406_38,
            b2: 1.198_392_810_852_85,
            a1: -1.690_659_293_182_41,
            a2: 0.732_480_774_215_85,
        };
        let stage2 = BiquadCoeffs {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: -1.990_047_454_833_98,
            a2: 0.990_072_250_366_21,
        };
        return (stage1, stage2);
    }

    let fs = f64::from(sample_rate);

    // Stage 1: Acoustic head-effect high-shelf (+3.99984385 dB)
    let db = 3.999_843_853_973_347;
    let f0_1 = 1_681.974_450_955_533;
    let q_1 = 0.707_175_236_955_419_6;
    let k1 = (PI * f0_1 / fs).tan();
    let vh = 10.0_f64.powf(db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0_1 = 1.0 + k1 / q_1 + k1 * k1;
    let stage1 = BiquadCoeffs {
        b0: (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
        b1: 2.0 * (k1 * k1 - vh) / a0_1,
        b2: (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
        a1: 2.0 * (k1 * k1 - 1.0) / a0_1,
        a2: (1.0 - k1 / q_1 + k1 * k1) / a0_1,
    };

    // Stage 2: RLB high-pass (~38.14 Hz)
    let f0_2 = 38.135_470_876_024_44;
    let q_2 = 0.500_327_037_323_877_3;
    let k2 = (PI * f0_2 / fs).tan();
    let a0_2 = 1.0 + k2 / q_2 + k2 * k2;
    let stage2 = BiquadCoeffs {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: 2.0 * (k2 * k2 - 1.0) / a0_2,
        a2: (1.0 - k2 / q_2 + k2 * k2) / a0_2,
    };

    (stage1, stage2)
}

/// ITU-R BS.1770-4 channel weighting factor $G_i$.
fn channel_weight(channel_idx: usize, total_channels: usize) -> f64 {
    match total_channels {
        1..=3 => 1.0,
        4 => {
            if channel_idx >= 2 {
                1.41
            } else {
                1.0
            }
        }
        5 => {
            if channel_idx >= 3 {
                1.41
            } else {
                1.0
            }
        }
        _ => match channel_idx {
            0..=2 => 1.0,
            3 => 0.0, // LFE excluded per ITU-R BS.1770-4
            4 | 5 => 1.41,
            _ => 1.0,
        },
    }
}

/// ITU-R BS.1770-4 / EBU R128 loudness and True Peak measurement report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessReport {
    /// Integrated loudness in LUFS (`f64::NEG_INFINITY` for digital silence / below `-70 LUFS`).
    pub integrated_lufs: f64,
    /// Maximum 4x oversampled True Peak in dBTP (`f64::NEG_INFINITY` for digital silence).
    pub true_peak_dbtp: f64,
    /// Maximum 4x oversampled True Peak linear amplitude.
    pub true_peak_linear: f64,
}

/// Measures ITU-R BS.1770-4 / EBU R128 Integrated LUFS and 4x oversampled True Peak (dBTP).
#[must_use]
pub fn measure_loudness(buffer: &AudioBuffer) -> LoudnessReport {
    let fmt = buffer.format();
    let ch = fmt.channels as usize;
    let frames = buffer.frames();
    if ch == 0 || frames == 0 {
        return LoudnessReport {
            integrated_lufs: f64::NEG_INFINITY,
            true_peak_dbtp: f64::NEG_INFINITY,
            true_peak_linear: 0.0,
        };
    }

    let samples = buffer.samples();
    let (s1_coeffs, s2_coeffs) = k_weighting_coeffs(fmt.sample_rate);
    let mut s1 = vec![BiquadState::default(); ch];
    let mut s2 = vec![BiquadState::default(); ch];
    let weights: Vec<f64> = (0..ch).map(|c| channel_weight(c, ch)).collect();

    // 4x True Peak delay lines (12 taps per channel)
    let mut tp_hist = vec![[0.0_f64; 12]; ch];
    let mut max_tp = 0.0_f64;

    // 400 ms gating block, 100 ms hop (75% overlap)
    let block_len = ((f64::from(fmt.sample_rate) * 0.4).round() as usize).max(1);
    let hop_len = ((f64::from(fmt.sample_rate) * 0.1).round() as usize).max(1);

    // Weighted instantaneous squared K-weighted energy per frame: sum_i G_i * y_i[n]^2
    // Accumulated in 100 ms sub-blocks (4 sub-blocks = 1 gating block) when frames >= block_len.
    let mut frame_weighted_sq = Vec::with_capacity(frames);

    for f in 0..frames {
        let base = f * ch;
        let mut weighted_sq = 0.0_f64;
        for c in 0..ch {
            let x = samples[base + c];

            // Update 4x oversampled True Peak
            let hist = &mut tp_hist[c];
            hist.copy_within(0..11, 1);
            hist[0] = x;
            for phase in &TRUE_PEAK_PHASES {
                let mut acc = 0.0_f64;
                for t in 0..12 {
                    acc = hist[t].mul_add(phase[t], acc);
                }
                let abs_v = acc.abs();
                if abs_v > max_tp {
                    max_tp = abs_v;
                }
            }

            // K-weighting filter cascade
            let y1 = s1[c].process(&s1_coeffs, x);
            let y2 = s2[c].process(&s2_coeffs, y1);
            weighted_sq += weights[c] * y2 * y2;
        }
        frame_weighted_sq.push(weighted_sq);
    }

    // Flush 6 samples of tail through True Peak FIR to capture end-of-file inter-sample peaks
    for _ in 0..6 {
        for hist in &mut tp_hist {
            hist.copy_within(0..11, 1);
            hist[0] = 0.0;
            for phase in &TRUE_PEAK_PHASES {
                let mut acc = 0.0_f64;
                for t in 0..12 {
                    acc = hist[t].mul_add(phase[t], acc);
                }
                let abs_v = acc.abs();
                if abs_v > max_tp {
                    max_tp = abs_v;
                }
            }
        }
    }

    let true_peak_dbtp = if max_tp > 0.0 {
        20.0 * max_tp.log10()
    } else {
        f64::NEG_INFINITY
    };

    // Prefix sums for O(1) 400 ms block mean-square queries
    let mut prefix = Vec::with_capacity(frames + 1);
    prefix.push(0.0_f64);
    let mut running = 0.0_f64;
    for &v in &frame_weighted_sq {
        running += v;
        prefix.push(running);
    }

    let mut block_energies = Vec::new();
    if frames >= block_len {
        let mut start = 0usize;
        while start + block_len <= frames {
            let energy = (prefix[start + block_len] - prefix[start]) / (block_len as f64);
            block_energies.push(energy);
            start += hop_len;
        }
    } else {
        // Short clip (< 400 ms): fall back to ungated whole-buffer energy
        let energy = running / (frames as f64);
        block_energies.push(energy);
    }

    // Stage 1: Absolute gate (> -70.0 LUFS)
    let abs_thresh_energy = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let mut abs_sum = 0.0_f64;
    let mut abs_count = 0usize;
    for &e in &block_energies {
        if e > abs_thresh_energy {
            abs_sum += e;
            abs_count += 1;
        }
    }

    if abs_count == 0 {
        return LoudnessReport {
            integrated_lufs: f64::NEG_INFINITY,
            true_peak_dbtp,
            true_peak_linear: max_tp,
        };
    }

    // Stage 2: Relative gate (> Gamma_r = ungated_abs_mean_lufs - 10.0 LU)
    let abs_mean_energy = abs_sum / (abs_count as f64);
    let rel_thresh_energy = abs_mean_energy * 0.1; // -10 dB in power

    let mut rel_sum = 0.0_f64;
    let mut rel_count = 0usize;
    for &e in &block_energies {
        if e > abs_thresh_energy && e > rel_thresh_energy {
            rel_sum += e;
            rel_count += 1;
        }
    }

    let integrated_lufs = if rel_count > 0 {
        let mean_e = rel_sum / (rel_count as f64);
        if mean_e > 0.0 {
            -0.691 + 10.0 * mean_e.log10()
        } else {
            f64::NEG_INFINITY
        }
    } else {
        f64::NEG_INFINITY
    };

    LoudnessReport {
        integrated_lufs,
        true_peak_dbtp,
        true_peak_linear: max_tp,
    }
}

/// ITU-R BS.1770-4 / EBU R128 loudness normalization effect (`loudnorm <target_lufs> [max_tp_dbtp]`).
pub struct LoudnormEffect {
    target_lufs: f64,
    max_tp_dbtp: Option<f64>,
}

impl LoudnormEffect {
    /// Parses `loudnorm <target_lufs> [max_tp_dbtp]`.
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() || args.len() > 2 {
            return Err(CoreError::InvalidInput(
                "loudnorm requires 1 or 2 arguments: loudnorm <target_lufs> [max_tp_dbtp]"
                    .to_string(),
            ));
        }
        let target_lufs: f64 = args[0].parse().map_err(|_| {
            CoreError::InvalidInput(format!("invalid loudnorm target LUFS '{}'", args[0]))
        })?;
        if !target_lufs.is_finite() || !(-70.0..=0.0).contains(&target_lufs) {
            return Err(CoreError::InvalidInput(format!(
                "loudnorm target LUFS {target_lufs} must be finite and within -70.0..=0.0"
            )));
        }
        let max_tp_dbtp = if let Some(tp_s) = args.get(1) {
            let tp: f64 = tp_s.parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid loudnorm max true peak '{tp_s}'"))
            })?;
            if !tp.is_finite() || !(-20.0..=0.0).contains(&tp) {
                return Err(CoreError::InvalidInput(format!(
                    "loudnorm max true peak {tp} dBTP must be finite and within -20.0..=0.0"
                )));
            }
            Some(tp)
        } else {
            None
        };
        Ok(Self {
            target_lufs,
            max_tp_dbtp,
        })
    }
}

impl Effect for LoudnormEffect {
    fn name(&self) -> &'static str {
        "loudnorm"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let report = measure_loudness(input);
        if !report.integrated_lufs.is_finite() {
            return Ok(input.clone());
        }
        let mut gain_db = self.target_lufs - report.integrated_lufs;
        if let Some(max_tp) = self.max_tp_dbtp {
            if report.true_peak_dbtp.is_finite() && report.true_peak_dbtp + gain_db > max_tp {
                gain_db = max_tp - report.true_peak_dbtp;
            }
        }
        let factor = 10.0_f64.powf(gain_db / 20.0);
        let samples: Vec<f64> = input.samples().iter().map(|&s| s * factor).collect();
        AudioBuffer::from_interleaved(input.format(), samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_buffer(
        sr: u32,
        ch: u32,
        secs: f64,
        freq_hz: f64,
        peak_amp: f64,
    ) -> Result<AudioBuffer> {
        let frames = (f64::from(sr) * secs).round() as usize;
        let mut samples = Vec::with_capacity(frames * (ch as usize));
        for n in 0..frames {
            let t = (n as f64) / f64::from(sr);
            let v = peak_amp * (2.0 * PI * freq_hz * t).sin();
            for _ in 0..ch {
                samples.push(v);
            }
        }
        let fmt = AudioFormat::try_new(sr, ch)?;
        AudioBuffer::from_interleaved(fmt, samples)
    }

    #[test]
    fn sine_1khz_minus23_dbfs_measures_minus23_lufs() -> Result<()> {
        let peak_stereo = 10.0_f64.powf(-23.0 / 20.0);
        let stereo = sine_buffer(48_000, 2, 3.0, 1000.0, peak_stereo)?;
        let rep = measure_loudness(&stereo);
        assert!(
            (rep.integrated_lufs - (-23.0)).abs() <= 0.1,
            "expected -23.0 +- 0.1 LUFS, got {:.4}",
            rep.integrated_lufs
        );
        assert!(
            (rep.true_peak_dbtp - (-23.0)).abs() <= 0.1,
            "expected -23.0 +- 0.1 dBTP, got {:.4}",
            rep.true_peak_dbtp
        );
        Ok(())
    }

    #[test]
    fn loudnorm_hits_target_lufs_and_respects_true_peak_cap() -> Result<()> {
        let peak = 10.0_f64.powf(-30.0 / 20.0);
        let stereo = sine_buffer(48_000, 2, 2.0, 1000.0, peak)?;
        let mut eff = LoudnormEffect {
            target_lufs: -16.0,
            max_tp_dbtp: Some(-1.0),
        };
        let buf = eff.process(&stereo)?;
        let rep = measure_loudness(&buf);
        assert!(
            (rep.integrated_lufs - (-16.0)).abs() <= 0.05,
            "expected -16.0 LUFS, got {:.4}",
            rep.integrated_lufs
        );
        assert!(rep.true_peak_dbtp <= -1.0 + 1e-6);

        let mut capped = LoudnormEffect {
            target_lufs: -2.0,
            max_tp_dbtp: Some(-6.0),
        };
        let buf2 = capped.process(&stereo)?;
        let rep2 = measure_loudness(&buf2);
        assert!(
            (rep2.true_peak_dbtp - (-6.0)).abs() <= 0.05,
            "expected TP capped at -6.0 dBTP, got {:.4}",
            rep2.true_peak_dbtp
        );
        Ok(())
    }
}
