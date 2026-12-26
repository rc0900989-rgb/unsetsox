use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, MAX_BUFFER_SAMPLES};

/// Interleaved `f64` audio buffer in full-scale `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    format: AudioFormat,
    samples: Vec<f64>,
}

impl AudioBuffer {
    /// Allocates a zero-filled `f64` buffer after checking overflow and memory bounds.
    pub fn try_zeros(format: AudioFormat, frames: usize) -> Result<Self> {
        let channels = usize::try_from(format.channels)
            .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;
        let total_samples = frames.checked_mul(channels).ok_or_else(|| {
            CoreError::LimitExceeded("frame count * channels overflow".to_string())
        })?;
        if total_samples > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(format!(
                "requested {total_samples} samples exceeds limit {MAX_BUFFER_SAMPLES}"
            )));
        }
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(total_samples)
            .map_err(|err| CoreError::LimitExceeded(format!("allocation failed: {err}")))?;
        samples.resize(total_samples, 0.0);
        Ok(Self { format, samples })
    }

    /// Constructs a buffer from existing interleaved `f64` samples.
    pub fn from_interleaved(format: AudioFormat, samples: Vec<f64>) -> Result<Self> {
        let channels = usize::try_from(format.channels)
            .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;
        if samples.len() > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(format!(
                "buffer has {} samples, exceeding limit {MAX_BUFFER_SAMPLES}",
                samples.len()
            )));
        }
        if channels == 0 || samples.len() % channels != 0 {
            return Err(CoreError::InvalidInput(format!(
                "sample count {} is not divisible by channel count {channels}",
                samples.len()
            )));
        }
        Ok(Self { format, samples })
    }

    /// Stream format of this buffer.
    #[must_use]
    pub const fn format(&self) -> AudioFormat {
        self.format
    }

    /// Number of multi-channel frames in this buffer.
    #[must_use]
    pub fn frames(&self) -> usize {
        let ch = self.format.channels as usize;
        self.samples.len().checked_div(ch).unwrap_or(0)
    }

    /// Immutable slice of interleaved `f64` samples.
    #[must_use]
    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    /// Mutable slice of interleaved `f64` samples.
    #[must_use]
    pub fn samples_mut(&mut self) -> &mut [f64] {
        &mut self.samples
    }

    /// Consumes the buffer and returns the underlying sample vector.
    #[must_use]
    pub fn into_samples(self) -> Vec<f64> {
        self.samples
    }

    /// Returns a new `AudioBuffer` containing frames `[start_frame .. start_frame + count]`,
    /// clamped safely to the available frame range.
    pub fn slice_frames(&self, start_frame: usize, max_frames: Option<usize>) -> Result<Self> {
        let total_frames = self.frames();
        let ch = usize::try_from(self.format.channels)
            .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;
        let clamped_start = start_frame.min(total_frames);
        let available = total_frames.saturating_sub(clamped_start);
        let take_frames = max_frames.map_or(available, |m| m.min(available));
        let start_sample = clamped_start.saturating_mul(ch);
        let end_sample = clamped_start
            .saturating_add(take_frames)
            .saturating_mul(ch)
            .min(self.samples.len());
        let mut out = Vec::new();
        let len = end_sample.saturating_sub(start_sample);
        out.try_reserve_exact(len)
            .map_err(|err| CoreError::LimitExceeded(format!("slice allocation failed: {err}")))?;
        out.extend_from_slice(&self.samples[start_sample..end_sample]);
        Self::from_interleaved(self.format, out)
    }
}

/// Converts a single normalized `f64` sample in `[-1.0, 1.0]` to signed `i32`
/// of the given bit depth (e.g., 16, 24, 32) matching SoX rounding/clipping.
#[must_use]
pub fn f64_to_signed_pcm(sample: f64, bits: u32) -> i32 {
    let clamped = sample.clamp(-1.0, 1.0);
    match bits {
        16 => {
            let v = (clamped * 32_768.0).round();
            v.clamp(-32_768.0, 32_767.0) as i32
        }
        24 => {
            let v = (clamped * 8_388_608.0).round();
            v.clamp(-8_388_608.0, 8_388_607.0) as i32
        }
        32 => {
            let v = (clamped * 2_147_483_648.0).round();
            v.clamp(-2_147_483_648.0, 2_147_483_647.0) as i32
        }
        _ => {
            let half = (1i64 << (bits.saturating_sub(1).min(31))) as f64;
            let v = (clamped * half).round();
            v.clamp(-half, half - 1.0) as i32
        }
    }
}

/// Converts a signed PCM integer of the given bit depth to `f64` in `[-1.0, 1.0]`.
#[must_use]
pub fn signed_pcm_to_f64(value: i32, bits: u32) -> f64 {
    match bits {
        16 => f64::from(value) / 32_768.0,
        24 => f64::from(value) / 8_388_608.0,
        32 => f64::from(value) / 2_147_483_648.0,
        _ => {
            let half = (1i64 << (bits.saturating_sub(1).min(31))) as f64;
            f64::from(value) / half
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[allow(dead_code)]
    fn stub_format(_args: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_pcm_quantization_bounds() {
        let sample: f64 = kani::any();
        let bits: u32 = kani::any();
        let q = f64_to_signed_pcm(sample, bits);
        let back = signed_pcm_to_f64(q, bits);
        if sample.is_finite() && (bits == 8 || bits == 16 || bits == 24 || bits == 32) {
            assert!(back.is_finite());
            assert!(back >= -1.0 && back <= 1.0);
        }
    }
}
