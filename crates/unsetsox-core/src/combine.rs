//! Multi-input audio synthesis matching classic `SoX 14.4.2` combine modes:
//! - `Concatenate` (`sox a.wav b.wav out.wav`, default)
//! - `Mix` (`-m` / `--combine mix`, scales each input by `1 / N` before summing)
//! - `MixPower` (`--combine mix-power`, scales each input by `1 / sqrt(N)` before summing)
//! - `Merge` (`-M` / `--combine merge`, interleaves channels of all inputs)

use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, MAX_BUFFER_SAMPLES, MAX_CHANNELS};
use crate::pipeline::AudioBuffer;

/// Multi-input combination mode matching SoX's `--combine` / `-m` / `-M` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CombineMode {
    /// Play inputs sequentially end-to-end (default when multiple inputs are supplied).
    #[default]
    Concatenate,
    /// Mix inputs together, scaling each input by `1 / N` (SoX `-m` / `--combine mix`).
    Mix,
    /// Mix inputs together, scaling each input by `1 / sqrt(N)` (SoX `--combine mix-power`).
    MixPower,
    /// Merge input channels into a wider multi-channel stream (SoX `-M` / `--combine merge`).
    Merge,
}

impl CombineMode {
    /// Parses a SoX `--combine <mode>` string.
    pub fn from_sox_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "concatenate" | "concat" => Ok(Self::Concatenate),
            "mix" => Ok(Self::Mix),
            "mix-power" => Ok(Self::MixPower),
            "merge" => Ok(Self::Merge),
            other => Err(CoreError::Unsupported(format!(
                "unsupported combine mode '{other}' (expected concatenate, mix, mix-power, or merge)"
            ))),
        }
    }
}

/// Combines one or more decoded `AudioBuffer`s according to `mode`.
pub fn combine_buffers(buffers: &[AudioBuffer], mode: CombineMode) -> Result<AudioBuffer> {
    let first = buffers.first().ok_or_else(|| {
        CoreError::InvalidInput("combine_buffers requires at least one input buffer".to_string())
    })?;
    if buffers.len() == 1 {
        return Ok(first.clone());
    }

    let sample_rate = first.format().sample_rate;
    for (idx, buf) in buffers.iter().enumerate().skip(1) {
        if buf.format().sample_rate != sample_rate {
            return Err(CoreError::InvalidInput(format!(
                "input {} sample rate ({} Hz) does not match input 1 ({sample_rate} Hz)",
                idx + 1,
                buf.format().sample_rate
            )));
        }
    }

    match mode {
        CombineMode::Concatenate => combine_concatenate(buffers, sample_rate),
        CombineMode::Mix => combine_mix(buffers, sample_rate, 1.0 / (buffers.len() as f64)),
        CombineMode::MixPower => {
            combine_mix(buffers, sample_rate, 1.0 / (buffers.len() as f64).sqrt())
        }
        CombineMode::Merge => combine_merge(buffers, sample_rate),
    }
}

fn combine_concatenate(buffers: &[AudioBuffer], sample_rate: u32) -> Result<AudioBuffer> {
    let channels = buffers[0].format().channels;
    let mut total_samples: usize = 0;
    for (idx, buf) in buffers.iter().enumerate() {
        if buf.format().channels != channels {
            return Err(CoreError::InvalidInput(format!(
                "concatenate requires matching channel counts: input {} has {} ch, input 1 has {channels} ch",
                idx + 1,
                buf.format().channels
            )));
        }
        total_samples = total_samples
            .checked_add(buf.samples().len())
            .ok_or_else(|| {
                CoreError::LimitExceeded("concatenated sample count overflow".to_string())
            })?;
    }
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "concatenated buffer has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }
    let fmt = AudioFormat::try_new(sample_rate, channels)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total_samples)
        .map_err(|e| CoreError::LimitExceeded(format!("concatenate alloc failed: {e}")))?;
    for buf in buffers {
        out.extend_from_slice(buf.samples());
    }
    AudioBuffer::from_interleaved(fmt, out)
}

fn combine_mix(buffers: &[AudioBuffer], sample_rate: u32, scale: f64) -> Result<AudioBuffer> {
    let channels = buffers[0].format().channels;
    let mut max_frames: usize = 0;
    for (idx, buf) in buffers.iter().enumerate() {
        if buf.format().channels != channels {
            return Err(CoreError::InvalidInput(format!(
                "mix requires matching channel counts: input {} has {} ch, input 1 has {channels} ch",
                idx + 1,
                buf.format().channels
            )));
        }
        max_frames = max_frames.max(buf.frames());
    }
    let fmt = AudioFormat::try_new(sample_rate, channels)?;
    let mut out = AudioBuffer::try_zeros(fmt, max_frames)?;
    let dst = out.samples_mut();
    for buf in buffers {
        let src = buf.samples();
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s * scale;
        }
    }
    Ok(out)
}

fn combine_merge(buffers: &[AudioBuffer], sample_rate: u32) -> Result<AudioBuffer> {
    let mut total_channels: u32 = 0;
    let mut max_frames: usize = 0;
    for buf in buffers {
        total_channels = total_channels
            .checked_add(buf.format().channels)
            .ok_or_else(|| CoreError::LimitExceeded("merged channel count overflow".to_string()))?;
        max_frames = max_frames.max(buf.frames());
    }
    if total_channels > MAX_CHANNELS {
        return Err(CoreError::LimitExceeded(format!(
            "merged channel count {total_channels} exceeds limit {MAX_CHANNELS}"
        )));
    }
    let fmt = AudioFormat::try_new(sample_rate, total_channels)?;
    let mut out = AudioBuffer::try_zeros(fmt, max_frames)?;
    let out_ch = total_channels as usize;
    let dst = out.samples_mut();

    let mut ch_offset = 0usize;
    for buf in buffers {
        let in_ch = buf.format().channels as usize;
        let frames = buf.frames();
        let src = buf.samples();
        for f in 0..frames {
            let dst_base = f * out_ch + ch_offset;
            let src_base = f * in_ch;
            dst[dst_base..dst_base + in_ch].copy_from_slice(&src[src_base..src_base + in_ch]);
        }
        ch_offset += in_ch;
    }
    Ok(out)
}
