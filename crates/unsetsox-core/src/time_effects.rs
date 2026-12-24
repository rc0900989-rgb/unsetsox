//! High-frequency time/pitch/amplitude effects (M9):
//! - `reverse`: exact per-channel frame reversal
//! - `vol`: SoX-compatible `gain` alias (amplitude / dB / power + optional limiter)
//! - `speed`: windowed-sinc pitch+tempo scaling (with anti-aliasing cutoff)
//! - `tempo`: pure-Rust WSOLA time-stretching without pitch change
//! - `pitch`: pure-Rust pitch shifting in cents without tempo change

use std::f64::consts::PI;

use crate::effect::Effect;
use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, MAX_BUFFER_SAMPLES};
use crate::pipeline::AudioBuffer;

// ============================================================================
// 1. reverse
// ============================================================================

/// Reverses the audio frame order while preserving channel ordering within each frame.
pub struct ReverseEffect;

impl ReverseEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if !args.is_empty() {
            return Err(CoreError::InvalidInput(format!(
                "reverse takes no arguments, got '{}'",
                args.join(" ")
            )));
        }
        Ok(Self)
    }
}

impl Effect for ReverseEffect {
    fn name(&self) -> &'static str {
        "reverse"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let frames = input.frames();
        let mut out = AudioBuffer::try_zeros(fmt, frames)?;
        let src = input.samples();
        let dst = out.samples_mut();
        for f in 0..frames {
            let src_off = (frames - 1 - f) * ch;
            let dst_off = f * ch;
            dst[dst_off..dst_off + ch].copy_from_slice(&src[src_off..src_off + ch]);
        }
        Ok(out)
    }
}

// ============================================================================
// 2. vol (SoX-compatible alias for gain)
// ============================================================================

/// SoX `vol <gain> [type [limiter-gain]]` effect.
///
/// Defaults to linear `amplitude` scaling; also supports `dB` and `power`,
/// plus an optional soft-clipping `limiter-gain` parameter.
pub struct VolEffect {
    linear_gain: f64,
    limiter_gain: Option<f64>,
}

impl VolEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let gain_str = args.first().ok_or_else(|| {
            CoreError::InvalidInput("vol requires a gain value: vol <gain> [type [limiter]]".into())
        })?;
        let raw_gain: f64 = gain_str
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid vol gain '{gain_str}'")))?;
        if !raw_gain.is_finite() {
            return Err(CoreError::InvalidInput(format!(
                "non-finite vol gain '{gain_str}'"
            )));
        }

        let mode = args
            .get(1)
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "amplitude".to_string());

        let linear_gain = match mode.as_str() {
            "amplitude" => raw_gain,
            "db" => 10.0_f64.powf(raw_gain / 20.0),
            "power" => {
                if raw_gain >= 0.0 {
                    raw_gain.sqrt()
                } else {
                    -(-raw_gain).sqrt()
                }
            }
            other => {
                return Err(CoreError::InvalidInput(format!(
                    "invalid vol type '{other}' (expected amplitude, dB, or power)"
                )));
            }
        };

        let limiter_gain = if let Some(lim_str) = args.get(2) {
            let v: f64 = lim_str.parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid vol limiter-gain '{lim_str}'"))
            })?;
            if !v.is_finite() || v <= 0.0 || v >= 1.0 {
                return Err(CoreError::InvalidInput(format!(
                    "vol limiter-gain must be in (0, 1), got '{lim_str}'"
                )));
            }
            Some(v)
        } else {
            None
        };

        if args.len() > 3 {
            return Err(CoreError::InvalidInput(
                "vol accepts at most 3 arguments: vol <gain> [type [limiter-gain]]".into(),
            ));
        }

        Ok(Self {
            linear_gain,
            limiter_gain,
        })
    }
}

impl Effect for VolEffect {
    fn name(&self) -> &'static str {
        "vol"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let mut out = input.clone();
        let g = self.linear_gain;
        if let Some(lim) = self.limiter_gain {
            let knee = 1.0 - lim;
            for s in out.samples_mut() {
                let x = *s * g;
                let ax = x.abs();
                *s = if ax <= knee {
                    x
                } else {
                    let excess = (ax - knee) / lim;
                    let shaped = knee + lim * excess.tanh();
                    shaped.copysign(x)
                };
            }
        } else {
            for s in out.samples_mut() {
                *s *= g;
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 3. speed (windowed-sinc resampling for pitch + tempo scaling)
// ============================================================================

/// Resamples interleaved audio by `factor` (>1.0 speeds up & raises pitch,
/// <1.0 slows down & lowers pitch) using a Blackman-Harris windowed sinc kernel
/// with anti-aliasing low-pass cutoff `min(1.0, 1.0 / factor)`.
pub(crate) fn resample_by_speed_factor(input: &AudioBuffer, factor: f64) -> Result<AudioBuffer> {
    let fmt = input.format();
    let in_frames = input.frames();
    let ch = fmt.channels as usize;
    if in_frames == 0 || (factor - 1.0).abs() < 1e-12 {
        return Ok(input.clone());
    }

    let out_frames_f = ((in_frames as f64) / factor).round();
    if !out_frames_f.is_finite() || out_frames_f < 1.0 {
        return AudioBuffer::try_zeros(fmt, 0);
    }
    let out_frames = out_frames_f as usize;
    let total_samples = out_frames
        .checked_mul(ch)
        .ok_or_else(|| CoreError::LimitExceeded("speed output sample count overflow".into()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "speed output has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let mut out = AudioBuffer::try_zeros(fmt, out_frames)?;
    let src = input.samples();
    let dst = out.samples_mut();

    // Anti-aliasing cutoff prevents aliasing when speeding up (factor > 1.0).
    let cutoff = (1.0 / factor).min(1.0);
    let half_taps: isize = if factor > 1.0 {
        ((16.0 * factor).ceil() as isize).clamp(16, 128)
    } else {
        16
    };
    let radius = half_taps as f64;

    for out_f in 0..out_frames {
        let center = (out_f as f64) * factor;
        let center_i = center.floor() as isize;
        let start = center_i - half_taps + 1;
        let end = center_i + half_taps;

        let mut weight_sum = 0.0;
        // Accumulate per channel cleanly without extra heap allocations.
        let mut acc = [0.0_f64; 16];
        let mut acc_heap: Vec<f64> = if ch > 16 { vec![0.0; ch] } else { Vec::new() };
        let acc_slice: &mut [f64] = if ch > 16 {
            &mut acc_heap
        } else {
            &mut acc[..ch]
        };

        for idx in start..=end {
            let x = (idx as f64) - center;
            if x.abs() >= radius {
                continue;
            }
            // Blackman-Harris window over [-radius, +radius]
            let u = (x + radius) / (2.0 * radius);
            let win = 0.35875 - 0.48829 * (2.0 * PI * u).cos() + 0.14128 * (4.0 * PI * u).cos()
                - 0.01168 * (6.0 * PI * u).cos();
            let sx = PI * cutoff * x;
            let sinc = if sx.abs() < 1e-12 {
                cutoff
            } else {
                cutoff * sx.sin() / sx
            };
            let w = sinc * win;
            weight_sum += w;

            if idx >= 0 && (idx as usize) < in_frames {
                let base = (idx as usize) * ch;
                for c in 0..ch {
                    acc_slice[c] += src[base + c] * w;
                }
            }
        }

        let inv_w = if weight_sum.abs() > 1e-12 {
            1.0 / weight_sum
        } else {
            1.0
        };
        let out_base = out_f * ch;
        for c in 0..ch {
            dst[out_base + c] = acc_slice[c] * inv_w;
        }
    }

    Ok(out)
}

/// SoX `speed <factor>[c]` effect: adjusts playback speed and pitch together.
pub struct SpeedEffect {
    factor: f64,
}

impl SpeedEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let arg = args.first().ok_or_else(|| {
            CoreError::InvalidInput("speed requires a factor: speed <factor>[c]".into())
        })?;
        if args.len() > 1 {
            return Err(CoreError::InvalidInput(
                "speed accepts a single factor argument".into(),
            ));
        }
        let factor = if let Some(cents_str) = arg.strip_suffix('c') {
            let cents: f64 = cents_str
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid speed cents '{arg}'")))?;
            if !cents.is_finite() {
                return Err(CoreError::InvalidInput(format!(
                    "non-finite speed cents '{arg}'"
                )));
            }
            2.0_f64.powf(cents / 1200.0)
        } else {
            let f: f64 = arg
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid speed factor '{arg}'")))?;
            f
        };
        if !factor.is_finite() || factor <= 0.0 {
            return Err(CoreError::InvalidInput(format!(
                "speed factor must be positive and finite, got '{arg}'"
            )));
        }
        Ok(Self { factor })
    }
}

impl Effect for SpeedEffect {
    fn name(&self) -> &'static str {
        "speed"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        resample_by_speed_factor(input, self.factor)
    }
}

// ============================================================================
// 4. tempo (Pure-Rust WSOLA time-stretching without pitch change)
// ============================================================================

/// Pure-Rust WSOLA (Waveform Similarity Overlap-Add) time-stretching.
///
/// `factor > 1.0` speeds up (shorter duration, same pitch);
/// `factor < 1.0` slows down (longer duration, same pitch).
pub(crate) fn wsola_time_stretch(
    input: &AudioBuffer,
    factor: f64,
    segment_ms: f64,
    search_ms: f64,
    overlap_ms: f64,
) -> Result<AudioBuffer> {
    let fmt = input.format();
    let sr = f64::from(fmt.sample_rate);
    let ch = fmt.channels as usize;
    let in_frames = input.frames();

    if in_frames == 0 || (factor - 1.0).abs() < 1e-12 {
        return Ok(input.clone());
    }

    let target_out_frames = ((in_frames as f64) / factor).round().max(1.0) as usize;
    let total_samples = target_out_frames
        .checked_mul(ch)
        .ok_or_else(|| CoreError::LimitExceeded("tempo output sample count overflow".into()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "tempo output has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let mut seg = ((segment_ms * 0.001) * sr).round() as usize;
    let mut ov = ((overlap_ms * 0.001) * sr).round() as usize;
    let search = ((search_ms * 0.001) * sr).round() as usize;

    // Clamp window sizes gracefully for short clips.
    seg = seg.max(32).min(in_frames);
    ov = ov.clamp(8, seg / 2).min(in_frames / 2).max(1);
    let hop_s = seg.saturating_sub(ov).max(1);

    // If the input is too short for WSOLA overlap-add, return a cleanly trimmed/padded slice.
    if in_frames <= seg + 2 {
        let mut out = AudioBuffer::try_zeros(fmt, target_out_frames)?;
        let copy_frames = in_frames.min(target_out_frames);
        out.samples_mut()[..copy_frames * ch].copy_from_slice(&input.samples()[..copy_frames * ch]);
        return Ok(out);
    }

    let src = input.samples();
    let mut out = AudioBuffer::try_zeros(fmt, target_out_frames)?;
    let dst = out.samples_mut();

    // Precompute raised-cosine crossfade ramp over `ov` frames.
    let mut fade_in = Vec::with_capacity(ov);
    for i in 0..ov {
        let phase = PI * (i as f64) / (ov as f64);
        fade_in.push(0.5 * (1.0 - phase.cos()));
    }

    // Seed initial segment from frame 0.
    let first_copy = seg.min(target_out_frames).min(in_frames);
    dst[..first_copy * ch].copy_from_slice(&src[..first_copy * ch]);

    let mut out_pos = hop_s;
    let mut step: usize = 1;
    let max_start = in_frames.saturating_sub(seg);

    while out_pos < target_out_frames {
        let nominal_in = (((step * hop_s) as f64) * factor).round() as isize;
        let lo = (nominal_in - (search as isize)).max(0) as usize;
        let hi = ((nominal_in + (search as isize)).max(0) as usize).min(max_start);

        // Find best alignment offset `cand` in `[lo..=hi]` maximizing normalized
        // cross-correlation with the existing output overlap tail at `out_pos..out_pos+ov`.
        let cmp_len = ov.min(target_out_frames - out_pos);
        let best_in = if search == 0 || lo >= hi || cmp_len == 0 {
            lo.min(max_start)
        } else {
            let mut best_pos = lo;
            let mut best_score = f64::NEG_INFINITY;
            // Subsample stride for fast search on high sample rates without losing phase lock.
            let stride = if cmp_len > 256 { 2 } else { 1 };
            for cand in lo..=hi {
                let mut dot = 0.0_f64;
                let mut energy_cand = 0.0_f64;
                let mut k = 0usize;
                while k < cmp_len {
                    let o_base = (out_pos + k) * ch;
                    let c_base = (cand + k) * ch;
                    for c in 0..ch {
                        let ov_s = dst[o_base + c];
                        let cs = src[c_base + c];
                        dot += ov_s * cs;
                        energy_cand += cs * cs;
                    }
                    k += stride;
                }
                let denom = energy_cand.sqrt() + 1e-12;
                let score = dot / denom;
                if score > best_score {
                    best_score = score;
                    best_pos = cand;
                }
            }
            best_pos
        };

        // Crossfade overlap region `0..ov`, then copy body `ov..seg`.
        let write_len = seg
            .min(target_out_frames - out_pos)
            .min(in_frames - best_in);
        let ov_len = ov.min(write_len);
        for (k, &w_in) in fade_in.iter().enumerate().take(ov_len) {
            let w_out = 1.0 - w_in;
            let o_base = (out_pos + k) * ch;
            let i_base = (best_in + k) * ch;
            for c in 0..ch {
                dst[o_base + c] = dst[o_base + c] * w_out + src[i_base + c] * w_in;
            }
        }
        for k in ov_len..write_len {
            let o_base = (out_pos + k) * ch;
            let i_base = (best_in + k) * ch;
            dst[o_base..o_base + ch].copy_from_slice(&src[i_base..i_base + ch]);
        }

        out_pos = out_pos.saturating_add(hop_s);
        step = step.saturating_add(1);
    }

    Ok(out)
}

/// SoX `tempo [-q] [-m|-s|-l] <factor> [segment [search [overlap]]]` effect.
pub struct TempoEffect {
    factor: f64,
    segment_ms: f64,
    search_ms: f64,
    overlap_ms: f64,
}

impl TempoEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut idx = 0usize;
        let mut segment_ms = 82.0_f64;
        let mut search_ms = 14.68_f64;
        let mut overlap_ms = 12.0_f64;

        while idx < args.len() {
            match args[idx].as_str() {
                "-q" => idx += 1,
                "-m" => {
                    segment_ms = 82.0;
                    search_ms = 14.68;
                    overlap_ms = 12.0;
                    idx += 1;
                }
                "-s" => {
                    segment_ms = 40.0;
                    search_ms = 15.0;
                    overlap_ms = 8.0;
                    idx += 1;
                }
                "-l" => {
                    segment_ms = 32.0;
                    search_ms = 0.0;
                    overlap_ms = 8.0;
                    idx += 1;
                }
                _ => break,
            }
        }

        let pos = &args[idx..];
        let factor_str = pos.first().ok_or_else(|| {
            CoreError::InvalidInput(
                "tempo requires a factor: tempo [-q] [-m|-s|-l] <factor> [segment [search [overlap]]]"
                    .into(),
            )
        })?;
        let factor: f64 = factor_str
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid tempo factor '{factor_str}'")))?;
        if !factor.is_finite() || !(0.1..=100.0).contains(&factor) {
            return Err(CoreError::InvalidInput(format!(
                "tempo factor must be in [0.1, 100], got '{factor_str}'"
            )));
        }

        if let Some(s) = pos.get(1) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid tempo segment '{s}'")))?;
            if !v.is_finite() || !(10.0..=120.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "tempo segment must be in [10, 120] ms, got '{s}'"
                )));
            }
            segment_ms = v;
        }
        if let Some(s) = pos.get(2) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid tempo search '{s}'")))?;
            if !v.is_finite() || !(0.0..=30.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "tempo search must be in [0, 30] ms, got '{s}'"
                )));
            }
            search_ms = v;
        }
        if let Some(s) = pos.get(3) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid tempo overlap '{s}'")))?;
            if !v.is_finite() || !(0.0..=30.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "tempo overlap must be in [0, 30] ms, got '{s}'"
                )));
            }
            overlap_ms = v;
        }
        if pos.len() > 4 {
            return Err(CoreError::InvalidInput(
                "too many arguments to tempo".into(),
            ));
        }

        Ok(Self {
            factor,
            segment_ms,
            search_ms,
            overlap_ms,
        })
    }
}

impl Effect for TempoEffect {
    fn name(&self) -> &'static str {
        "tempo"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        wsola_time_stretch(
            input,
            self.factor,
            self.segment_ms,
            self.search_ms,
            self.overlap_ms,
        )
    }
}

// ============================================================================
// 5. pitch (Pure-Rust pitch shifting in cents without tempo change)
// ============================================================================

/// SoX `pitch [-q] <cents> [segment [search [overlap]]]` effect.
///
/// Shifts pitch by `cents` (100 cents = 1 semitone, 1200 cents = 1 octave)
/// while preserving original duration via WSOLA + windowed-sinc resampling.
pub struct PitchEffect {
    cents: f64,
    segment_ms: f64,
    search_ms: f64,
    overlap_ms: f64,
}

impl PitchEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut idx = 0usize;
        let mut segment_ms = 82.0_f64;
        let mut search_ms = 14.68_f64;
        let mut overlap_ms = 12.0_f64;

        while idx < args.len() && args[idx] == "-q" {
            idx += 1;
        }
        let pos = &args[idx..];
        let cents_str = pos.first().ok_or_else(|| {
            CoreError::InvalidInput(
                "pitch requires shift in cents: pitch [-q] <cents> [segment [search [overlap]]]"
                    .into(),
            )
        })?;
        let cents: f64 = cents_str
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid pitch cents '{cents_str}'")))?;
        if !cents.is_finite() || !(-4800.0..=4800.0).contains(&cents) {
            return Err(CoreError::InvalidInput(format!(
                "pitch shift must be in [-4800, 4800] cents, got '{cents_str}'"
            )));
        }

        if let Some(s) = pos.get(1) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid pitch segment '{s}'")))?;
            if !v.is_finite() || !(10.0..=120.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "pitch segment must be in [10, 120] ms, got '{s}'"
                )));
            }
            segment_ms = v;
        }
        if let Some(s) = pos.get(2) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid pitch search '{s}'")))?;
            if !v.is_finite() || !(0.0..=30.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "pitch search must be in [0, 30] ms, got '{s}'"
                )));
            }
            search_ms = v;
        }
        if let Some(s) = pos.get(3) {
            let v: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid pitch overlap '{s}'")))?;
            if !v.is_finite() || !(0.0..=30.0).contains(&v) {
                return Err(CoreError::InvalidInput(format!(
                    "pitch overlap must be in [0, 30] ms, got '{s}'"
                )));
            }
            overlap_ms = v;
        }
        if pos.len() > 4 {
            return Err(CoreError::InvalidInput(
                "too many arguments to pitch".into(),
            ));
        }

        Ok(Self {
            cents,
            segment_ms,
            search_ms,
            overlap_ms,
        })
    }
}

impl Effect for PitchEffect {
    fn name(&self) -> &'static str {
        "pitch"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        if input.frames() == 0 || self.cents.abs() < 1e-9 {
            return Ok(input.clone());
        }
        let factor = 2.0_f64.powf(self.cents / 1200.0);
        // Step 1: time-stretch by `1.0 / factor` (keeps original pitch, scales duration by `factor`).
        let stretched = wsola_time_stretch(
            input,
            1.0 / factor,
            self.segment_ms,
            self.search_ms,
            self.overlap_ms,
        )?;
        // Step 2: resample by `factor` (scales pitch by `factor`, restores original duration).
        resample_by_speed_factor(&stretched, factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrogram::fft_radix2;

    fn sine_buffer(sr: u32, ch: u32, secs: f64, freq: f64, amp: f64) -> Option<AudioBuffer> {
        let frames = (f64::from(sr) * secs).round() as usize;
        let mut samples = Vec::with_capacity(frames * (ch as usize));
        for i in 0..frames {
            let v = amp * (2.0 * PI * freq * (i as f64) / f64::from(sr)).sin();
            for _ in 0..ch {
                samples.push(v);
            }
        }
        let fmt = AudioFormat::try_new(sr, ch).ok()?;
        AudioBuffer::from_interleaved(fmt, samples).ok()
    }

    fn dominant_freq_hz(buf: &AudioBuffer) -> f64 {
        let sr = f64::from(buf.format().sample_rate);
        let ch = buf.format().channels as usize;
        let frames = buf.frames();
        let n = 8192usize.min(frames.next_power_of_two() / 2).max(256);
        let start = frames.saturating_sub(n) / 2;
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        for (i, slot) in re.iter_mut().enumerate().take(n) {
            let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / (n as f64)).cos());
            *slot = buf.samples()[(start + i) * ch] * w;
        }
        fft_radix2(&mut re, &mut im);
        let mut best_bin = 1usize;
        let mut best_mag = -1.0_f64;
        for bin in 1..(n / 2) {
            let mag = re[bin] * re[bin] + im[bin] * im[bin];
            if mag > best_mag {
                best_mag = mag;
                best_bin = bin;
            }
        }
        (best_bin as f64) * sr / (n as f64)
    }

    #[test]
    fn reverse_is_involution_and_preserves_stereo_channels() {
        let fmt = AudioFormat::try_new(48_000, 2).ok();
        assert!(fmt.is_some());
        let Some(fmt) = fmt else { return };
        let samples = vec![0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4];
        let buf = AudioBuffer::from_interleaved(fmt, samples).ok();
        assert!(buf.is_some());
        let Some(buf) = buf else { return };

        let rev = ReverseEffect::from_args(&[]).ok();
        assert!(rev.is_some());
        let Some(mut rev) = rev else { return };

        let once = rev.process(&buf).ok();
        assert!(once.is_some());
        let Some(once) = once else { return };
        assert_eq!(
            once.samples(),
            &[0.4, -0.4, 0.3, -0.3, 0.2, -0.2, 0.1, -0.1]
        );

        let twice = rev.process(&once).ok();
        assert!(twice.is_some());
        let Some(twice) = twice else { return };
        assert_eq!(twice.samples(), buf.samples());
    }

    #[test]
    fn vol_amplitude_db_power_and_limiter() {
        let buf = sine_buffer(48_000, 1, 0.1, 1000.0, 0.5);
        assert!(buf.is_some());
        let Some(buf) = buf else { return };

        let mut vol_amp = VolEffect::from_args(&["0.5".into()]).ok();
        assert!(vol_amp.is_some());
        if let Some(ref mut e) = vol_amp {
            let out = e.process(&buf).ok();
            assert!(out.is_some());
            if let Some(out) = out {
                let peak = out
                    .samples()
                    .iter()
                    .map(|s| s.abs())
                    .fold(0.0_f64, f64::max);
                assert!((peak - 0.25).abs() < 1e-3);
            }
        }

        let mut vol_db = VolEffect::from_args(&["-6.0205999".into(), "dB".into()]).ok();
        assert!(vol_db.is_some());
        if let Some(ref mut e) = vol_db {
            let out = e.process(&buf).ok();
            assert!(out.is_some());
            if let Some(out) = out {
                let peak = out
                    .samples()
                    .iter()
                    .map(|s| s.abs())
                    .fold(0.0_f64, f64::max);
                assert!((peak - 0.25).abs() < 1e-3);
            }
        }

        let mut vol_lim =
            VolEffect::from_args(&["4.0".into(), "amplitude".into(), "0.1".into()]).ok();
        assert!(vol_lim.is_some());
        if let Some(ref mut e) = vol_lim {
            let out = e.process(&buf).ok();
            assert!(out.is_some());
            if let Some(out) = out {
                let peak = out
                    .samples()
                    .iter()
                    .map(|s| s.abs())
                    .fold(0.0_f64, f64::max);
                assert!(peak <= 1.0001);
            }
        }
    }

    #[test]
    fn speed_doubles_frequency_and_halves_duration() {
        let buf = sine_buffer(48_000, 2, 1.0, 440.0, 0.5);
        assert!(buf.is_some());
        let Some(buf) = buf else { return };
        let eff = SpeedEffect::from_args(&["2.0".into()]).ok();
        assert!(eff.is_some());
        let Some(mut eff) = eff else { return };
        let out = eff.process(&buf).ok();
        assert!(out.is_some());
        let Some(out) = out else { return };
        assert_eq!(out.frames(), 24_000);
        let f = dominant_freq_hz(&out);
        assert!((f - 880.0).abs() < 15.0, "expected ~880 Hz, got {f} Hz");
    }

    #[test]
    fn tempo_halves_duration_and_preserves_pitch() {
        let buf = sine_buffer(48_000, 1, 1.5, 440.0, 0.5);
        assert!(buf.is_some());
        let Some(buf) = buf else { return };
        let eff = TempoEffect::from_args(&["-m".into(), "2.0".into()]).ok();
        assert!(eff.is_some());
        let Some(mut eff) = eff else { return };
        let out = eff.process(&buf).ok();
        assert!(out.is_some());
        let Some(out) = out else { return };
        assert_eq!(out.frames(), 36_000);
        let f = dominant_freq_hz(&out);
        assert!((f - 440.0).abs() < 15.0, "expected ~440 Hz, got {f} Hz");
    }

    #[test]
    fn pitch_shifts_up_one_octave_and_preserves_duration() {
        let buf = sine_buffer(48_000, 1, 1.0, 440.0, 0.5);
        assert!(buf.is_some());
        let Some(buf) = buf else { return };
        let eff = PitchEffect::from_args(&["1200".into()]).ok();
        assert!(eff.is_some());
        let Some(mut eff) = eff else { return };
        let out = eff.process(&buf).ok();
        assert!(out.is_some());
        let Some(out) = out else { return };
        assert!((out.frames() as isize - 48_000).abs() <= 4);
        let f = dominant_freq_hz(&out);
        assert!((f - 880.0).abs() < 20.0, "expected ~880 Hz, got {f} Hz");
    }
}
