//! M3 DSP effects on the unified `f64` pipeline:
//! `fade`, `highpass`, `lowpass`, `equalizer`, `norm`, `stats`, `silence`, and `rate`.

use std::f64::consts::PI;

use crate::effect::{parse_sox_position, Effect};
use crate::error::{CoreError, Result};
use crate::format::AudioFormat;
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
        let frames = input.frames();
        let c = compute_biquad(self.kind, f64::from(fmt.sample_rate));

        let mut samples = input.samples().to_vec();
        let mut x1 = vec![0.0_f64; ch];
        let mut x2 = vec![0.0_f64; ch];
        let mut y1 = vec![0.0_f64; ch];
        let mut y2 = vec![0.0_f64; ch];

        for f in 0..frames {
            for ch_i in 0..ch {
                let idx = f * ch + ch_i;
                let x = samples[idx];
                let y = c.b0 * x + c.b1 * x1[ch_i] + c.b2 * x2[ch_i]
                    - c.a1 * y1[ch_i]
                    - c.a2 * y2[ch_i];
                x2[ch_i] = x1[ch_i];
                x1[ch_i] = x;
                y2[ch_i] = y1[ch_i];
                y1[ch_i] = y;
                samples[idx] = y;
            }
        }
        AudioBuffer::from_interleaved(fmt, samples)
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
// 6. rate (linear-phase Kaiser-windowed sinc resampler in f64)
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

pub struct RateEffect {
    target_rate: u32,
}

impl RateEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut rate_arg: Option<&str> = None;
        for a in args {
            if a.starts_with('-') {
                // accept quality/phase override flags (-q, -l, -m, -h, -v, -L, -I, -M, -s)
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

        let ratio = f64::from(self.target_rate) / f64::from(in_fmt.sample_rate);
        let out_frames = ((in_frames as f64) * ratio + 0.5).floor() as usize;

        // Linear-phase Kaiser-windowed sinc matching SoX default -h quality
        // (bw = 0.95 => -6 dB point at (1 + 0.95)/2 = 0.975 of Nyquist)
        let cutoff = 0.9565_f64.min(ratio * 0.9565);
        let half_taps: i64 = if ratio < 1.0 {
            (128.0 / ratio).ceil().min(512.0) as i64
        } else {
            96
        };
        let beta = 13.0_f64;
        let i0_beta = bessel_i0(beta);
        let src = input.samples();
        let mut out = AudioBuffer::try_zeros(out_fmt, out_frames)?;
        let dst = out.samples_mut();

        for of in 0..out_frames {
            let center = (of as f64) / ratio;
            let base = center.floor() as i64;
            let mut weights_sum = 0.0_f64;
            let mut acc = vec![0.0_f64; ch];

            for k in -half_taps..=half_taps {
                let idx = base + k;
                let dist = center - (idx as f64);
                let u = dist / (half_taps as f64);
                if u.abs() >= 1.0 {
                    continue;
                }
                let win = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
                let x = dist * cutoff;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let w = sinc * win;
                weights_sum += w;
                if idx >= 0 && (idx as usize) < in_frames {
                    let s_off = (idx as usize) * ch;
                    for c in 0..ch {
                        acc[c] += src[s_off + c] * w;
                    }
                }
            }
            if weights_sum.abs() > 1e-12 {
                let inv = 1.0 / weights_sum;
                let d_off = of * ch;
                for c in 0..ch {
                    dst[d_off + c] = acc[c] * inv;
                }
            }
        }
        Ok(out)
    }
}
