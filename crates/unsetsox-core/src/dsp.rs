//! M3 DSP effects on the unified `f64` pipeline:
//! `fade`, `highpass`, `lowpass`, `equalizer`, `norm`, `stats`, `silence`, and `rate`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use crate::effect::{parse_sox_position, Effect};
use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, MAX_BUFFER_SAMPLES};
use crate::pipeline::AudioBuffer;

// ============================================================================
// 1. fade
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FadeType {
    QuarterSine,      // q
    HalfSine,         // h
    Linear,           // t (default)
    Logarithmic,      // l
    InvertedParabola, // p
}

impl FadeType {
    fn from_code(s: &str) -> Option<Self> {
        match s {
            "q" => Some(Self::QuarterSine),
            "h" => Some(Self::HalfSine),
            "t" => Some(Self::Linear),
            "l" => Some(Self::Logarithmic),
            "p" => Some(Self::InvertedParabola),
            _ => None,
        }
    }

    fn gain(self, progress: f64) -> f64 {
        let p = progress.clamp(0.0, 1.0);
        if p >= 1.0 {
            return 1.0;
        }
        match self {
            Self::Linear => p,
            Self::QuarterSine => (p * PI * 0.5).sin(),
            Self::HalfSine => (1.0 - (p * PI).cos()) * 0.5,
            Self::Logarithmic => 10.0_f64.powf(-100.0 * (1.0 - p) / 20.0),
            Self::InvertedParabola => {
                let d = 1.0 - p;
                1.0 - d * d
            }
        }
    }
}

pub struct FadeEffect {
    fade_type: FadeType,
    in_spec: String,
    stop_spec: Option<String>,
    out_spec: Option<String>,
}

impl FadeEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() {
            return Err(CoreError::InvalidInput(
                "fade requires at least a fade-in length".to_string(),
            ));
        }
        let (fade_type, rest) = if let Some(ft) = FadeType::from_code(&args[0]) {
            (ft, &args[1..])
        } else {
            (FadeType::Linear, args)
        };
        let in_spec = rest
            .first()
            .ok_or_else(|| CoreError::InvalidInput("fade requires fade-in length".to_string()))?
            .clone();
        let stop_spec = rest.get(1).cloned();
        let out_spec = rest.get(2).cloned();
        Ok(Self {
            fade_type,
            in_spec,
            stop_spec,
            out_spec,
        })
    }
}

impl Effect for FadeEffect {
    fn name(&self) -> &'static str {
        "fade"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = fmt.sample_rate;
        let ch = fmt.channels as usize;
        let total = input.frames();
        let in_len = parse_sox_position(&self.in_spec, sr)?;

        let stop_pos = match &self.stop_spec {
            Some(s) if s != "0" => parse_sox_position(s, sr)?.min(total),
            _ => total,
        };
        let out_len = match &self.out_spec {
            Some(s) => parse_sox_position(s, sr)?,
            None => match &self.stop_spec {
                Some(s) if s != "0" => in_len,
                _ => 0,
            },
        };
        let out_start = stop_pos.saturating_sub(out_len);

        let mut samples = input.samples()[..stop_pos * ch].to_vec();
        for f in 0..stop_pos {
            let mut g = 1.0_f64;
            if in_len > 0 && f < in_len {
                let p = (f as f64) / (in_len as f64);
                g *= self.fade_type.gain(p);
            }
            if out_len > 0 && f >= out_start {
                let p = ((stop_pos - f) as f64) / (out_len as f64);
                g *= self.fade_type.gain(p);
            }
            for c in 0..ch {
                samples[f * ch + c] *= g;
            }
        }
        AudioBuffer::from_interleaved(fmt, samples)
    }
}

// ============================================================================
// 2. Biquad filters: highpass, lowpass, equalizer (RBJ Audio EQ Cookbook)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

fn parse_freq_hz(spec: &str) -> Result<f64> {
    let (num, mult) = if let Some(s) = spec.strip_suffix('k') {
        (s, 1000.0)
    } else if let Some(s) = spec.strip_suffix('K') {
        (s, 1000.0)
    } else {
        (spec, 1.0)
    };
    let v: f64 = num
        .parse()
        .map_err(|_| CoreError::InvalidInput(format!("invalid frequency '{spec}'")))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "frequency must be positive finite Hz, got '{spec}'"
        )));
    }
    Ok(v * mult)
}

fn parse_width_to_q(spec: &str, freq_hz: f64) -> Result<f64> {
    let q = if let Some(s) = spec.strip_suffix('q') {
        s.parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid Q '{spec}'")))?
    } else if let Some(s) = spec.strip_suffix('o') {
        let bw = s
            .parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid octave width '{spec}'")))?;
        if bw <= 0.0 {
            return Err(CoreError::InvalidInput("bandwidth must be > 0".to_string()));
        }
        1.0 / (2.0 * (bw * 0.5 * std::f64::consts::LN_2).sinh())
    } else if let Some(s) = spec.strip_suffix('h') {
        let hz = s
            .parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid Hz width '{spec}'")))?;
        if hz <= 0.0 {
            return Err(CoreError::InvalidInput("bandwidth must be > 0".to_string()));
        }
        freq_hz / hz
    } else if let Some(s) = spec.strip_suffix('k') {
        let khz = s
            .parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid kHz width '{spec}'")))?;
        if khz <= 0.0 {
            return Err(CoreError::InvalidInput("bandwidth must be > 0".to_string()));
        }
        freq_hz / (khz * 1000.0)
    } else {
        // SoX default unit for highpass/lowpass/equalizer width without suffix is Q
        spec.parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid width '{spec}'")))?
    };
    if !q.is_finite() || q <= 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "invalid Q derived from '{spec}'"
        )));
    }
    Ok(q)
}

#[derive(Debug, Clone, Copy)]
enum BiquadKind {
    Highpass { poles: u8, freq_hz: f64, q: f64 },
    Lowpass { poles: u8, freq_hz: f64, q: f64 },
    Equalizer { freq_hz: f64, q: f64, gain_db: f64 },
}

fn compute_biquad(kind: BiquadKind, sr: f64) -> BiquadCoeffs {
    match kind {
        BiquadKind::Highpass {
            poles: 1, freq_hz, ..
        } => {
            let w0 = 2.0 * PI * freq_hz / sr;
            let a1 = -(-w0).exp();
            let b0 = (1.0 - a1) * 0.5;
            BiquadCoeffs {
                b0,
                b1: -b0,
                b2: 0.0,
                a1,
                a2: 0.0,
            }
        }
        BiquadKind::Lowpass {
            poles: 1, freq_hz, ..
        } => {
            let w0 = 2.0 * PI * freq_hz / sr;
            let a1 = -(-w0).exp();
            let b0 = 1.0 + a1;
            BiquadCoeffs {
                b0,
                b1: 0.0,
                b2: 0.0,
                a1,
                a2: 0.0,
            }
        }
        BiquadKind::Highpass { freq_hz, q, .. } => {
            let w0 = 2.0 * PI * freq_hz / sr;
            let cos_w0 = w0.cos();
            let alpha = w0.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            BiquadCoeffs {
                b0: ((1.0 + cos_w0) * 0.5) / a0,
                b1: (-(1.0 + cos_w0)) / a0,
                b2: ((1.0 + cos_w0) * 0.5) / a0,
                a1: (-2.0 * cos_w0) / a0,
                a2: (1.0 - alpha) / a0,
            }
        }
        BiquadKind::Lowpass { freq_hz, q, .. } => {
            let w0 = 2.0 * PI * freq_hz / sr;
            let cos_w0 = w0.cos();
            let alpha = w0.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            BiquadCoeffs {
                b0: ((1.0 - cos_w0) * 0.5) / a0,
                b1: (1.0 - cos_w0) / a0,
                b2: ((1.0 - cos_w0) * 0.5) / a0,
                a1: (-2.0 * cos_w0) / a0,
                a2: (1.0 - alpha) / a0,
            }
        }
        BiquadKind::Equalizer {
            freq_hz,
            q,
            gain_db,
        } => {
            let w0 = 2.0 * PI * freq_hz / sr;
            let cos_w0 = w0.cos();
            let alpha = w0.sin() / (2.0 * q);
            let a = 10.0_f64.powf(gain_db / 40.0);
            let a0 = 1.0 + alpha / a;
            BiquadCoeffs {
                b0: (1.0 + alpha * a) / a0,
                b1: (-2.0 * cos_w0) / a0,
                b2: (1.0 - alpha * a) / a0,
                a1: (-2.0 * cos_w0) / a0,
                a2: (1.0 - alpha / a) / a0,
            }
        }
    }
}

pub struct BiquadEffect {
    effect_name: &'static str,
    kind: BiquadKind,
}

impl BiquadEffect {
    pub fn highpass(args: &[String]) -> Result<Self> {
        let (poles, rest) = if args.first().map(String::as_str) == Some("-1") {
            (1u8, &args[1..])
        } else if args.first().map(String::as_str) == Some("-2") {
            (2u8, &args[1..])
        } else {
            (2u8, args)
        };
        let freq_s = rest
            .first()
            .ok_or_else(|| CoreError::InvalidInput("highpass requires frequency".to_string()))?;
        let freq_hz = parse_freq_hz(freq_s)?;
        let q = match rest.get(1) {
            Some(w) => parse_width_to_q(w, freq_hz)?,
            None => std::f64::consts::FRAC_1_SQRT_2,
        };
        Ok(Self {
            effect_name: "highpass",
            kind: BiquadKind::Highpass { poles, freq_hz, q },
        })
    }

    pub fn lowpass(args: &[String]) -> Result<Self> {
        let (poles, rest) = if args.first().map(String::as_str) == Some("-1") {
            (1u8, &args[1..])
        } else if args.first().map(String::as_str) == Some("-2") {
            (2u8, &args[1..])
        } else {
            (2u8, args)
        };
        let freq_s = rest
            .first()
            .ok_or_else(|| CoreError::InvalidInput("lowpass requires frequency".to_string()))?;
        let freq_hz = parse_freq_hz(freq_s)?;
        let q = match rest.get(1) {
            Some(w) => parse_width_to_q(w, freq_hz)?,
            None => std::f64::consts::FRAC_1_SQRT_2,
        };
        Ok(Self {
            effect_name: "lowpass",
            kind: BiquadKind::Lowpass { poles, freq_hz, q },
        })
    }

    pub fn equalizer(args: &[String]) -> Result<Self> {
        if args.len() < 3 {
            return Err(CoreError::InvalidInput(
                "equalizer requires <freq> <width> <gain_db>".to_string(),
            ));
        }
        let freq_hz = parse_freq_hz(&args[0])?;
        let q = parse_width_to_q(&args[1], freq_hz)?;
        let gain_db: f64 = args[2]
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid gain dB '{}'", args[2])))?;
        Ok(Self {
            effect_name: "equalizer",
            kind: BiquadKind::Equalizer {
                freq_hz,
                q,
                gain_db,
            },
        })
    }

    pub(crate) fn coeffs_for_rate(&self, sample_rate: u32) -> (f64, f64, f64, f64, f64) {
        let c = compute_biquad(self.kind, f64::from(sample_rate));
        (c.b0, c.b1, c.b2, c.a1, c.a2)
    }
}

impl Effect for BiquadEffect {
    fn name(&self) -> &'static str {
        self.effect_name
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let c = compute_biquad(self.kind, f64::from(fmt.sample_rate));

        let mut samples = input.samples().to_vec();
        biquad_process_in_place(&mut samples, ch, c.b0, c.b1, c.b2, c.a1, c.a2);
        AudioBuffer::from_interleaved(fmt, samples)
    }
}

/// Zero-allocation in-place biquad filter kernel (up to `MAX_CHANNELS` channels).
pub fn biquad_process_in_place(
    samples: &mut [f64],
    ch: usize,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
) {
    if ch == 0 || ch > crate::format::MAX_CHANNELS as usize {
        return;
    }
    if ch == 1 {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for s in samples.iter_mut() {
            let x = *s;
            let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            *s = y;
        }
        return;
    }
    if ch == 2 {
        let (mut x1l, mut x2l, mut y1l, mut y2l) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut x1r, mut x2r, mut y1r, mut y2r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for pair in samples.chunks_exact_mut(2) {
            let xl = pair[0];
            let yl = b0 * xl + b1 * x1l + b2 * x2l - a1 * y1l - a2 * y2l;
            x2l = x1l;
            x1l = xl;
            y2l = y1l;
            y1l = yl;
            pair[0] = yl;

            let xr = pair[1];
            let yr = b0 * xr + b1 * x1r + b2 * x2r - a1 * y1r - a2 * y2r;
            x2r = x1r;
            x1r = xr;
            y2r = y1r;
            y1r = yr;
            pair[1] = yr;
        }
        return;
    }
    let mut x1 = [0.0_f64; crate::format::MAX_CHANNELS as usize];
    let mut x2 = [0.0_f64; crate::format::MAX_CHANNELS as usize];
    let mut y1 = [0.0_f64; crate::format::MAX_CHANNELS as usize];
    let mut y2 = [0.0_f64; crate::format::MAX_CHANNELS as usize];
    for frame in samples.chunks_exact_mut(ch) {
        for c in 0..ch {
            let x = frame[c];
            let y = b0 * x + b1 * x1[c] + b2 * x2[c] - a1 * y1[c] - a2 * y2[c];
            x2[c] = x1[c];
            x1[c] = x;
            y2[c] = y1[c];
            y1[c] = y;
            frame[c] = y;
        }
    }
}

/// Zero-allocation in-place linear gain scaling kernel (LLVM auto-vectorizable).
pub fn gain_process_in_place(samples: &mut [f64], linear_gain: f64) {
    for s in samples.iter_mut() {
        *s *= linear_gain;
    }
}

// ============================================================================
// 3. norm
// ============================================================================

pub struct NormEffect {
    target_db: f64,
}

impl NormEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let target_db = match args.first() {
            Some(s) => s
                .parse::<f64>()
                .map_err(|_| CoreError::InvalidInput(format!("invalid norm level '{s}'")))?,
            None => 0.0,
        };
        if !target_db.is_finite() {
            return Err(CoreError::InvalidInput(
                "norm level must be finite".to_string(),
            ));
        }
        Ok(Self { target_db })
    }
}

impl Effect for NormEffect {
    fn name(&self) -> &'static str {
        "norm"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let mut peak = 0.0_f64;
        for &s in input.samples() {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
        if peak <= 0.0 {
            return Ok(input.clone());
        }
        let target_lin = 10.0_f64.powf(self.target_db / 20.0);
        let gain = target_lin / peak;
        let samples = input.samples().iter().map(|&s| s * gain).collect();
        AudioBuffer::from_interleaved(input.format(), samples)
    }
}

// ============================================================================
// 4. stats (reporting pass-through effect)
// ============================================================================

fn lin_to_db(v: f64) -> String {
    if v <= 0.0 {
        "-inf".to_string()
    } else {
        format!("{:.2}", 20.0 * v.log10())
    }
}

pub struct StatsEffect;

impl StatsEffect {
    pub fn from_args(_args: &[String]) -> Result<Self> {
        Ok(Self)
    }
}

impl Effect for StatsEffect {
    fn name(&self) -> &'static str {
        "stats"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let frames = input.frames();
        let n = input.samples().len();
        let mut dc = 0.0_f64;
        let mut min_v = 0.0_f64;
        let mut max_v = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        if n > 0 {
            min_v = input.samples()[0];
            max_v = input.samples()[0];
            for &s in input.samples() {
                dc += s;
                if s < min_v {
                    min_v = s;
                }
                if s > max_v {
                    max_v = s;
                }
                sum_sq += s * s;
            }
            dc /= n as f64;
        }
        let rms = if n > 0 {
            (sum_sq / (n as f64)).sqrt()
        } else {
            0.0
        };
        let peak = max_v.abs().max(min_v.abs());
        let crest = if rms > 0.0 { peak / rms } else { 0.0 };
        let len_s = (frames as f64) / f64::from(fmt.sample_rate);

        eprintln!("DC offset  {:8.6}", dc);
        eprintln!("Min level  {:8.6}", min_v);
        eprintln!("Max level  {:8.6}", max_v);
        eprintln!("Pk lev dB  {:>8}", lin_to_db(peak));
        eprintln!("RMS lev dB {:>8}", lin_to_db(rms));
        eprintln!("Crest factor {:6.2}", crest);
        eprintln!("Num samples {:>7}", frames);
        eprintln!("Length s   {:8.3}", len_s);

        Ok(input.clone())
    }
}

// ============================================================================
// 5. silence
// ============================================================================

fn parse_threshold(spec: &str) -> Result<f64> {
    if let Some(s) = spec.strip_suffix('d') {
        let db: f64 = s
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid dB threshold '{spec}'")))?;
        Ok(10.0_f64.powf(db / 20.0))
    } else if let Some(s) = spec.strip_suffix('%') {
        let pct: f64 = s
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid % threshold '{spec}'")))?;
        Ok((pct / 100.0).abs())
    } else {
        let v: f64 = spec
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid threshold '{spec}'")))?;
        Ok(v.abs())
    }
}

pub struct SilenceEffect {
    above_periods: usize,
    above_dur_spec: Option<String>,
    above_thresh: f64,
    below_periods: i32,
    below_dur_spec: Option<String>,
    below_thresh: f64,
    leave_dur: bool,
}

impl SilenceEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let (leave_dur, rest) = if args.first().map(String::as_str) == Some("-l") {
            (true, &args[1..])
        } else {
            (false, args)
        };
        let above_periods: usize = rest
            .first()
            .ok_or_else(|| CoreError::InvalidInput("silence requires above-periods".to_string()))?
            .parse()
            .map_err(|_| CoreError::InvalidInput("invalid silence above-periods".to_string()))?;
        let (above_dur_spec, above_thresh) = if above_periods > 0 {
            let dur = rest
                .get(1)
                .ok_or_else(|| CoreError::InvalidInput("silence requires duration".to_string()))?;
            let th = rest
                .get(2)
                .ok_or_else(|| CoreError::InvalidInput("silence requires threshold".to_string()))?;
            (Some(dur.clone()), parse_threshold(th)?)
        } else {
            (None, 0.0)
        };

        let below_idx = if above_periods > 0 { 3 } else { 1 };
        let (below_periods, below_dur_spec, below_thresh) = if let Some(bp_s) = rest.get(below_idx)
        {
            let bp: i32 = bp_s.parse().map_err(|_| {
                CoreError::InvalidInput("invalid silence below-periods".to_string())
            })?;
            let dur = rest.get(below_idx + 1).ok_or_else(|| {
                CoreError::InvalidInput("silence requires below duration".to_string())
            })?;
            let th = rest.get(below_idx + 2).ok_or_else(|| {
                CoreError::InvalidInput("silence requires below threshold".to_string())
            })?;
            (bp, Some(dur.clone()), parse_threshold(th)?)
        } else {
            (0, None, 0.0)
        };

        Ok(Self {
            above_periods,
            above_dur_spec,
            above_thresh,
            below_periods,
            below_dur_spec,
            below_thresh,
            leave_dur,
        })
    }
}

impl Effect for SilenceEffect {
    fn name(&self) -> &'static str {
        "silence"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let frames = input.frames();
        let src = input.samples();

        // Use a short RMS window (~20ms) matching SoX silence's envelope detector
        // so zero-crossings in tonal signals do not reset the threshold run.
        let win = ((fmt.sample_rate as usize) / 50).max(1).min(frames.max(1));
        let mut energy = vec![0.0_f64; frames];
        for f in 0..frames {
            let mut sum_sq = 0.0_f64;
            for c in 0..ch {
                let v = src[f * ch + c];
                sum_sq += v * v;
            }
            energy[f] = sum_sq / (ch as f64);
        }
        let mut rms = vec![0.0_f64; frames];
        let mut running = 0.0_f64;
        for f in 0..frames {
            running += energy[f];
            if f >= win {
                running -= energy[f - win];
            }
            let denom = (f + 1).min(win) as f64;
            rms[f] = (running.max(0.0) / denom).sqrt();
        }
        let frame_is_above = |f: usize, th: f64| -> bool { rms[f] > th };

        let mut start = 0usize;
        if self.above_periods > 0 {
            let dur = match &self.above_dur_spec {
                Some(s) => parse_sox_position(s, fmt.sample_rate)?,
                None => 0,
            };
            let mut found = 0usize;
            let mut run = 0usize;
            let mut triggered = false;
            for f in 0..frames {
                if frame_is_above(f, self.above_thresh) {
                    run += 1;
                    if run >= dur.max(1) {
                        found += 1;
                        if found >= self.above_periods {
                            // Start at the exact first frame exceeding the RMS threshold
                            let trig_start = (f + 1).saturating_sub(run);
                            start = if self.leave_dur {
                                trig_start.saturating_sub(dur)
                            } else {
                                trig_start
                            };
                            triggered = true;
                            break;
                        }
                        run = 0;
                    }
                } else {
                    run = 0;
                }
            }
            if !triggered {
                start = frames;
            }
        }

        let mut end = frames;
        if self.below_periods != 0 && start < end {
            let dur = match &self.below_dur_spec {
                Some(s) => parse_sox_position(s, fmt.sample_rate)?,
                None => 0,
            };
            let mut run = 0usize;
            for f in start..frames {
                if !frame_is_above(f, self.below_thresh) {
                    run += 1;
                    if run >= dur.max(1) {
                        let sil_start = f + 1 - run;
                        end = if self.leave_dur {
                            (sil_start + dur).min(frames)
                        } else {
                            (sil_start + 1).min(frames)
                        };
                        break;
                    }
                } else {
                    run = 0;
                }
            }
        }

        let sliced = if start < end {
            src[start * ch..end * ch].to_vec()
        } else {
            Vec::new()
        };
        AudioBuffer::from_interleaved(fmt, sliced)
    }
}

// ============================================================================
// 6. rate (linear-phase polyphase Kaiser-windowed sinc resampler in f64)
// ============================================================================

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let y = x * x * 0.25;
    for k in 1..40 {
        term *= y / ((k * k) as f64);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// Precomputed polyphase Kaiser-windowed sinc resampler.
///
/// Table construction allocates once per sample-rate pair; `process_into`
/// performs strictly **zero heap allocations** in the hot convolution loop.
pub struct PolyphaseResampler {
    in_rate: u32,
    out_rate: u32,
    ratio: f64,
    half_taps: usize,
    num_taps: usize,
    /// Exact rational phase count when `up <= MAX_EXACT_PHASES`, else 0 (interpolated).
    exact_up: u64,
    exact_down: u64,
    num_phases: usize,
    /// Flattened normalized tap weights: `table[phase * num_taps + tap]`.
    table: Vec<f64>,
}

const MAX_EXACT_PHASES: u64 = 1024;
const INTERP_PHASES: usize = 1024;

impl PolyphaseResampler {
    /// Builds a linear-phase Kaiser-windowed sinc polyphase filter bank (default `-h` quality).
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self> {
        Self::new_with_quality(in_rate, out_rate, false)
    }

    /// Builds a linear-phase Kaiser-windowed sinc polyphase filter bank.
    ///
    /// When `very_high` (`-v`) is true, uses Kaiser `beta = 17.5` and extended tap
    /// span for mastering-grade >= 150 dB stopband attenuation and < 0.001 dB ripple.
    pub fn new_with_quality(in_rate: u32, out_rate: u32, very_high: bool) -> Result<Self> {
        let _ = AudioFormat::try_new(in_rate, 1)?;
        let _ = AudioFormat::try_new(out_rate, 1)?;

        let ratio = f64::from(out_rate) / f64::from(in_rate);
        // Linear-phase Kaiser-windowed sinc matching SoX -h / -v quality
        let cutoff = 0.9565_f64.min(ratio * 0.9565);
        let (half_taps, beta) = if very_high {
            let ht = if ratio < 1.0 {
                (224.0 / ratio).ceil().min(896.0) as usize
            } else {
                160usize
            };
            (ht, 17.5_f64)
        } else {
            let ht = if ratio < 1.0 {
                (128.0 / ratio).ceil().min(512.0) as usize
            } else {
                96usize
            };
            (ht, 13.0_f64)
        };
        let num_taps = half_taps * 2 + 1;
        let i0_beta = bessel_i0(beta);

        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let up = u64::from(out_rate) / g;
        let down = u64::from(in_rate) / g;

        let (exact_up, exact_down, num_phases) = if up <= MAX_EXACT_PHASES {
            (up, down, up as usize)
        } else {
            (0, 0, INTERP_PHASES + 1)
        };

        let mut table = vec![0.0_f64; num_phases * num_taps];
        let half_f = half_taps as f64;

        for p in 0..num_phases {
            let frac = if exact_up > 0 {
                let num = ((p as u64) * exact_down) % exact_up;
                (num as f64) / (exact_up as f64)
            } else {
                (p as f64) / (INTERP_PHASES as f64)
            };

            let row = &mut table[p * num_taps..(p + 1) * num_taps];
            let mut wsum = 0.0_f64;
            for (t, slot) in row.iter_mut().enumerate() {
                let k = (t as i64) - (half_taps as i64);
                let dist = frac - (k as f64);
                let u = dist / half_f;
                let w = if u.abs() >= 1.0 {
                    0.0
                } else {
                    let win = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
                    let x = dist * cutoff;
                    let sinc = if x.abs() < 1e-12 {
                        1.0
                    } else {
                        (PI * x).sin() / (PI * x)
                    };
                    sinc * win
                };
                *slot = w;
                wsum += w;
            }
            if wsum.abs() > 1e-12 {
                let inv = 1.0 / wsum;
                for w in row.iter_mut() {
                    *w *= inv;
                }
            }
        }

        Ok(Self {
            in_rate,
            out_rate,
            ratio,
            half_taps,
            num_taps,
            exact_up,
            exact_down,
            num_phases,
            table,
        })
    }

    /// Computes expected output frame count for `in_frames`.
    #[must_use]
    pub fn output_frames(&self, in_frames: usize) -> usize {
        if self.in_rate == self.out_rate {
            return in_frames;
        }
        ((in_frames as f64) * self.ratio + 0.5).floor() as usize
    }

    /// Resamples interleaved `src` into pre-allocated interleaved `dst` with
    /// **zero heap allocations**.
    pub fn process_into(&self, src: &[f64], ch: usize, dst: &mut [f64]) -> Result<()> {
        self.process_range_into(src, ch, 0, dst)
    }

    /// Resamples output frame range `start_of .. start_of + (dst.len() / ch)` into `dst`
    /// with **zero heap allocations** (enables lock-free parallel chunking in `RateEffect`).
    pub fn process_range_into(
        &self,
        src: &[f64],
        ch: usize,
        start_of: usize,
        dst: &mut [f64],
    ) -> Result<()> {
        if ch == 0 || ch > crate::format::MAX_CHANNELS as usize {
            return Err(CoreError::InvalidInput(format!(
                "invalid channel count {ch}"
            )));
        }
        let in_frames = src.len() / ch;
        let out_frames = dst.len() / ch;
        if in_frames == 0 || out_frames == 0 {
            return Ok(());
        }
        if self.in_rate == self.out_rate {
            let src_start = start_of.saturating_mul(ch).min(src.len());
            let n = (src.len() - src_start).min(dst.len());
            dst[..n].copy_from_slice(&src[src_start..src_start + n]);
            return Ok(());
        }

        let half = self.half_taps as i64;
        let num_taps = self.num_taps;
        let in_frames_i64 = in_frames as i64;
        let mut acc_buf = [0.0_f64; crate::format::MAX_CHANNELS as usize];

        for local_of in 0..out_frames {
            let of = start_of + local_of;
            let (base, phase_idx, interp_alpha) =
                if let Some(base_u) = ((of as u64) * self.exact_down).checked_div(self.exact_up) {
                    let phase = (of as u64).checked_rem(self.exact_up).unwrap_or(0) as usize;
                    (base_u as i64, phase, 0.0_f64)
                } else {
                    let center = (of as f64) / self.ratio;
                    let base = center.floor() as i64;
                    let frac = center - (base as f64);
                    let scaled = frac * (INTERP_PHASES as f64);
                    let p0 = (scaled.floor() as usize).min(self.num_phases.saturating_sub(2));
                    (base, p0, scaled - (p0 as f64))
                };

            let first_idx = base - half;
            let last_idx = base + half;

            // Fast interior path: zero per-tap bounds checks, LLVM auto-vectorizable
            if first_idx >= 0 && last_idx < in_frames_i64 && self.exact_up > 0 {
                let start_frame = first_idx as usize;
                let taps = &self.table[phase_idx * num_taps..(phase_idx + 1) * num_taps];
                if ch == 1 {
                    let s_win = &src[start_frame..start_frame + num_taps];
                    let mut a0 = 0.0_f64;
                    let mut a1 = 0.0_f64;
                    let mut a2 = 0.0_f64;
                    let mut a3 = 0.0_f64;
                    let s_chunks = s_win.chunks_exact(4);
                    let w_chunks = taps.chunks_exact(4);
                    let s_rem = s_chunks.remainder();
                    let w_rem = w_chunks.remainder();
                    for (sc, wc) in s_chunks.zip(w_chunks) {
                        a0 += sc[0] * wc[0];
                        a1 += sc[1] * wc[1];
                        a2 += sc[2] * wc[2];
                        a3 += sc[3] * wc[3];
                    }
                    let mut sum = (a0 + a1) + (a2 + a3);
                    for (&s, &w) in s_rem.iter().zip(w_rem.iter()) {
                        sum += s * w;
                    }
                    dst[local_of] = sum;
                } else if ch == 2 {
                    let s_win = &src[start_frame * 2..(start_frame + num_taps) * 2];
                    let (mut l0, mut l1, mut l2, mut l3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    let (mut r0, mut r1, mut r2, mut r3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    let s_chunks = s_win.chunks_exact(8);
                    let w_chunks = taps.chunks_exact(4);
                    let s_rem = s_chunks.remainder();
                    let w_rem = w_chunks.remainder();
                    for (sc, wc) in s_chunks.zip(w_chunks) {
                        l0 += sc[0] * wc[0];
                        r0 += sc[1] * wc[0];
                        l1 += sc[2] * wc[1];
                        r1 += sc[3] * wc[1];
                        l2 += sc[4] * wc[2];
                        r2 += sc[5] * wc[2];
                        l3 += sc[6] * wc[3];
                        r3 += sc[7] * wc[3];
                    }
                    let mut acc_l = (l0 + l1) + (l2 + l3);
                    let mut acc_r = (r0 + r1) + (r2 + r3);
                    for (pair, &w) in s_rem.chunks_exact(2).zip(w_rem.iter()) {
                        acc_l += pair[0] * w;
                        acc_r += pair[1] * w;
                    }
                    dst[local_of * 2] = acc_l;
                    dst[local_of * 2 + 1] = acc_r;
                } else {
                    for v in acc_buf[..ch].iter_mut() {
                        *v = 0.0;
                    }
                    let s_win = &src[start_frame * ch..(start_frame + num_taps) * ch];
                    for (frame_s, &w) in s_win.chunks_exact(ch).zip(taps.iter()) {
                        for (a, &s) in acc_buf[..ch].iter_mut().zip(frame_s.iter()) {
                            *a += s * w;
                        }
                    }
                    dst[local_of * ch..local_of * ch + ch].copy_from_slice(&acc_buf[..ch]);
                }
            } else {
                // Boundary or non-rational interpolated path (still 0 heap allocations)
                for v in acc_buf[..ch].iter_mut() {
                    *v = 0.0;
                }
                let row0 = &self.table[phase_idx * num_taps..(phase_idx + 1) * num_taps];
                let row1 = if self.exact_up == 0 {
                    &self.table[(phase_idx + 1) * num_taps..(phase_idx + 2) * num_taps]
                } else {
                    row0
                };
                let one_minus = 1.0 - interp_alpha;
                let mut wsum = 0.0_f64;
                for t in 0..num_taps {
                    let idx = first_idx + (t as i64);
                    let w = if self.exact_up > 0 {
                        row0[t]
                    } else {
                        row0[t] * one_minus + row1[t] * interp_alpha
                    };
                    wsum += w;
                    if idx >= 0 && idx < in_frames_i64 {
                        let s_off = (idx as usize) * ch;
                        for c in 0..ch {
                            acc_buf[c] += src[s_off + c] * w;
                        }
                    }
                }
                if wsum.abs() > 1e-12 {
                    let inv = 1.0 / wsum;
                    let d_off = local_of * ch;
                    for c in 0..ch {
                        dst[d_off + c] = acc_buf[c] * inv;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Cached single-precision polyphase FIR resampler optimized for AI/ML `f32` pipelines.
///
/// Uses Kaiser `beta = 9.0` (~90 dB stopband attenuation) with `0.91` Nyquist passband and
/// 8-wide padded tap rows so LLVM auto-vectorizes the inner dot product with SIMD instructions.
struct FastPolyphaseF32 {
    in_rate: u32,
    out_rate: u32,
    half_taps: usize,
    num_taps: usize,
    padded_taps: usize,
    exact_up: u64,
    exact_down: u64,
    table: Vec<f32>,
}

const FAST_F32_CACHE_CAP: usize = 16;
type FastResamplerCacheEntry = ((u32, u32), Arc<FastPolyphaseF32>);
static FAST_F32_CACHE: OnceLock<Mutex<Vec<FastResamplerCacheEntry>>> = OnceLock::new();

impl FastPolyphaseF32 {
    fn get_or_build(in_rate: u32, out_rate: u32) -> Result<Arc<Self>> {
        let cache = FAST_F32_CACHE.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(guard) = cache.lock() {
            if let Some((_, entry)) = guard.iter().find(|(k, _)| *k == (in_rate, out_rate)) {
                return Ok(Arc::clone(entry));
            }
        }
        let built = Arc::new(Self::build(in_rate, out_rate)?);
        if let Ok(mut guard) = cache.lock() {
            if !guard.iter().any(|(k, _)| *k == (in_rate, out_rate)) {
                if guard.len() >= FAST_F32_CACHE_CAP {
                    guard.remove(0);
                }
                guard.push(((in_rate, out_rate), Arc::clone(&built)));
            }
        }
        Ok(built)
    }

    fn build(in_rate: u32, out_rate: u32) -> Result<Self> {
        let _ = AudioFormat::try_new(in_rate, 1)?;
        let _ = AudioFormat::try_new(out_rate, 1)?;

        let ratio = f64::from(out_rate) / f64::from(in_rate);
        let cutoff = 0.91_f64.min(ratio * 0.91);
        let beta = 9.0_f64;
        let half_taps = if ratio < 1.0 {
            (20.0 / ratio).ceil().min(240.0) as usize
        } else {
            20usize
        };
        let num_taps = half_taps * 2 + 1;
        let padded_taps = (num_taps + 7) & !7;
        let i0_beta = bessel_i0(beta);

        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let up = u64::from(out_rate) / g;
        let down = u64::from(in_rate) / g;

        let (exact_up, exact_down, num_phases) = if up <= MAX_EXACT_PHASES {
            (up, down, up as usize)
        } else {
            (0, 0, INTERP_PHASES + 1)
        };

        let mut table = vec![0.0_f32; num_phases * padded_taps];
        let half_f = half_taps as f64;

        for p in 0..num_phases {
            let frac = if exact_up > 0 {
                let num = ((p as u64) * exact_down) % exact_up;
                (num as f64) / (exact_up as f64)
            } else {
                (p as f64) / (INTERP_PHASES as f64)
            };

            let row = &mut table[p * padded_taps..p * padded_taps + num_taps];
            let mut wsum = 0.0_f64;
            let mut row_f64 = vec![0.0_f64; num_taps];
            for (t, slot) in row_f64.iter_mut().enumerate() {
                let k = (t as i64) - (half_taps as i64);
                let dist = frac - (k as f64);
                let u = dist / half_f;
                let w = if u.abs() >= 1.0 {
                    0.0
                } else {
                    let win = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
                    let x = dist * cutoff;
                    let sinc = if x.abs() < 1e-12 {
                        1.0
                    } else {
                        (PI * x).sin() / (PI * x)
                    };
                    sinc * win
                };
                *slot = w;
                wsum += w;
            }
            if wsum.abs() > 1e-12 {
                let inv = 1.0 / wsum;
                for (dst, &w) in row.iter_mut().zip(row_f64.iter()) {
                    *dst = (w * inv) as f32;
                }
            }
        }

        Ok(Self {
            in_rate,
            out_rate,
            half_taps,
            num_taps,
            padded_taps,
            exact_up,
            exact_down,
            table,
        })
    }

    #[inline]
    fn dot_f32_8(win: &[f32], row: &[f32]) -> f32 {
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        let mut s4 = 0.0_f32;
        let mut s5 = 0.0_f32;
        let mut s6 = 0.0_f32;
        let mut s7 = 0.0_f32;
        for (x, w) in win.chunks_exact(8).zip(row.chunks_exact(8)) {
            s0 += x[0] * w[0];
            s1 += x[1] * w[1];
            s2 += x[2] * w[2];
            s3 += x[3] * w[3];
            s4 += x[4] * w[4];
            s5 += x[5] * w[5];
            s6 += x[6] * w[6];
            s7 += x[7] * w[7];
        }
        ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    }

    fn process_mono(&self, src: &[f32], out_frames: usize) -> Result<Vec<f32>> {
        let in_frames = src.len();
        let mut dst = Vec::new();
        dst.try_reserve_exact(out_frames)
            .map_err(|e| CoreError::LimitExceeded(format!("f32 resample alloc failed: {e}")))?;
        dst.resize(out_frames, 0.0_f32);
        if in_frames == 0 || out_frames == 0 {
            return Ok(dst);
        }

        let ht = self.half_taps as i64;
        let in_f_i64 = in_frames as i64;
        let pt = self.padded_taps;
        let nt = self.num_taps;
        let inv_ratio = f64::from(self.in_rate) / f64::from(self.out_rate);

        if self.exact_up > 0 {
            let eu = self.exact_up;
            let ed = self.exact_down;
            for (of, out_slot) in dst.iter_mut().enumerate() {
                let of_u64 = of as u64;
                let base = ((of_u64 * ed) / eu) as i64;
                let phase = (of_u64 % eu) as usize;
                let row = &self.table[phase * pt..(phase + 1) * pt];

                let first = base - ht;
                if first >= 0 && (first as usize) + pt <= in_frames {
                    let win = &src[first as usize..first as usize + pt];
                    *out_slot = Self::dot_f32_8(win, row);
                } else {
                    let mut acc = 0.0_f32;
                    let mut wsum = 0.0_f32;
                    for (t, &w) in row[..nt].iter().enumerate() {
                        let idx = first + (t as i64);
                        if idx >= 0 && idx < in_f_i64 {
                            acc += src[idx as usize] * w;
                            wsum += w;
                        }
                    }
                    if wsum.abs() > 1e-6 {
                        *out_slot = acc / wsum;
                    }
                }
            }
        } else {
            for (of, out_slot) in dst.iter_mut().enumerate() {
                let pos = (of as f64) * inv_ratio;
                let base = pos.floor() as i64;
                let frac = pos - (base as f64);
                let scaled = frac * (INTERP_PHASES as f64);
                let p0 = (scaled.floor() as usize).min(INTERP_PHASES - 1);
                let alpha = (scaled - (p0 as f64)) as f32;
                let one_minus = 1.0_f32 - alpha;
                let row0 = &self.table[p0 * pt..(p0 + 1) * pt];
                let row1 = &self.table[(p0 + 1) * pt..(p0 + 2) * pt];

                let first = base - ht;
                if first >= 0 && (first as usize) + pt <= in_frames {
                    let win = &src[first as usize..first as usize + pt];
                    let a0 = Self::dot_f32_8(win, row0);
                    let a1 = Self::dot_f32_8(win, row1);
                    *out_slot = a0 * one_minus + a1 * alpha;
                } else {
                    let mut acc = 0.0_f32;
                    let mut wsum = 0.0_f32;
                    for t in 0..nt {
                        let idx = first + (t as i64);
                        if idx >= 0 && idx < in_f_i64 {
                            let w = row0[t] * one_minus + row1[t] * alpha;
                            acc += src[idx as usize] * w;
                            wsum += w;
                        }
                    }
                    if wsum.abs() > 1e-6 {
                        *out_slot = acc / wsum;
                    }
                }
            }
        }
        Ok(dst)
    }
}

/// Fast single-precision polyphase resampling for interleaved `f32` audio.
///
/// Preserves `in_rate == out_rate` as a direct clone and caches filter tables across calls.
pub fn resample_interleaved_f32(
    input: &[f32],
    channels: usize,
    in_rate: u32,
    out_rate: u32,
) -> Result<Vec<f32>> {
    if channels == 0 {
        return Err(CoreError::InvalidInput(
            "channel count must be >= 1".to_string(),
        ));
    }
    if in_rate == out_rate || input.is_empty() {
        return Ok(input.to_vec());
    }
    let in_frames = input.len() / channels;
    let ratio = f64::from(out_rate) / f64::from(in_rate);
    let out_frames = ((in_frames as f64) * ratio).round() as usize;
    let out_samples = out_frames.checked_mul(channels).ok_or_else(|| {
        CoreError::LimitExceeded("f32 resample sample count overflow".to_string())
    })?;
    if out_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "resampled output {out_samples} samples exceeds limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let resampler = FastPolyphaseF32::get_or_build(in_rate, out_rate)?;
    if channels == 1 {
        return resampler.process_mono(input, out_frames);
    }

    let mut out = Vec::new();
    out.try_reserve_exact(out_samples)
        .map_err(|e| CoreError::LimitExceeded(format!("f32 resample out alloc failed: {e}")))?;
    out.resize(out_samples, 0.0_f32);

    let mut plane = Vec::new();
    plane
        .try_reserve_exact(in_frames)
        .map_err(|e| CoreError::LimitExceeded(format!("f32 resample plane alloc failed: {e}")))?;
    plane.resize(in_frames, 0.0_f32);

    for c in 0..channels {
        for (f, dst) in plane.iter_mut().enumerate() {
            *dst = input[f * channels + c];
        }
        let resampled_ch = resampler.process_mono(&plane, out_frames)?;
        for (f, &v) in resampled_ch.iter().enumerate() {
            out[f * channels + c] = v;
        }
    }
    Ok(out)
}

pub struct RateEffect {
    target_rate: u32,
    very_high: bool,
}

impl RateEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut rate_arg: Option<&str> = None;
        let mut very_high = false;
        for a in args {
            if a.starts_with('-') {
                if a == "-v" {
                    very_high = true;
                }
                continue;
            }
            rate_arg = Some(a.as_str());
        }
        let s = rate_arg.ok_or_else(|| {
            CoreError::InvalidInput("rate requires target sample rate".to_string())
        })?;
        let sr = parse_freq_hz(s)?;
        let target = sr.round() as u32;
        let _ = AudioFormat::try_new(target, 1)?;
        Ok(Self {
            target_rate: target,
            very_high,
        })
    }
}

impl Effect for RateEffect {
    fn name(&self) -> &'static str {
        "rate"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        AudioFormat::try_new(self.target_rate, input_format.channels)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let in_fmt = input.format();
        if in_fmt.sample_rate == self.target_rate {
            return Ok(input.clone());
        }
        let ch = in_fmt.channels as usize;
        let in_frames = input.frames();
        let out_fmt = AudioFormat::try_new(self.target_rate, in_fmt.channels)?;
        if in_frames == 0 {
            return AudioBuffer::try_zeros(out_fmt, 0);
        }

        let resampler = PolyphaseResampler::new_with_quality(
            in_fmt.sample_rate,
            self.target_rate,
            self.very_high,
        )?;
        let out_frames = resampler.output_frames(in_frames);
        let mut out = AudioBuffer::try_zeros(out_fmt, out_frames)?;

        if out_frames >= 32_768 {
            let workers = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .clamp(1, 8);
            if workers > 1 {
                let frames_per_worker = out_frames.div_ceil(workers);
                let chunk_samples = frames_per_worker * ch;
                let src_samples = input.samples();
                let resampler_ref = &resampler;
                let first_err: std::sync::Mutex<Option<CoreError>> = std::sync::Mutex::new(None);
                std::thread::scope(|scope| {
                    for (w_idx, dst_chunk) in
                        out.samples_mut().chunks_mut(chunk_samples).enumerate()
                    {
                        let start_of = w_idx * frames_per_worker;
                        let err_ref = &first_err;
                        scope.spawn(move || {
                            if let Err(e) = resampler_ref.process_range_into(
                                src_samples,
                                ch,
                                start_of,
                                dst_chunk,
                            ) {
                                if let Ok(mut guard) = err_ref.lock() {
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                            }
                        });
                    }
                });
                if let Ok(mut guard) = first_err.lock() {
                    if let Some(e) = guard.take() {
                        return Err(e);
                    }
                }
                return Ok(out);
            }
        }

        resampler.process_into(input.samples(), ch, out.samples_mut())?;
        Ok(out)
    }
}
