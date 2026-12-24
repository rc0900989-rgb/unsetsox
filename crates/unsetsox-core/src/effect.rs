//! Unified `Effect` trait, ordered `EffectChain`, and M2 exact effects:
//! `trim`, `pad`, `channels`, `remix`, and non-dithered `gain`.

use crate::error::{CoreError, Result};
use crate::format::AudioFormat;
use crate::pipeline::AudioBuffer;

/// Unified trait for every v0.1 audio effect on the `f64` pipeline.
pub trait Effect: Send {
    /// Canonical SoX effect name.
    fn name(&self) -> &'static str;

    /// Negotiates output stream format given the upstream format.
    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat>;

    /// Processes a chunk of interleaved `f64` frames.
    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer>;

    /// Flushes any buffered filter/resampler tail at end-of-stream.
    fn flush(&mut self) -> Result<Option<AudioBuffer>> {
        Ok(None)
    }
}

/// Ordered chain of effects applied in CLI argv order.
#[derive(Default)]
pub struct EffectChain {
    effects: Vec<Box<dyn Effect>>,
}

impl EffectChain {
    #[must_use]
    pub fn new() -> Self {
        Self {
            effects: Vec::new(),
        }
    }

    pub fn push(&mut self, effect: Box<dyn Effect>) {
        self.effects.push(effect);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.effects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    pub fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        let mut current = input_format;
        for effect in &mut self.effects {
            current = effect.negotiate(current)?;
        }
        Ok(current)
    }

    /// Runs the entire effect chain on an in-memory `AudioBuffer`.
    pub fn process_all(&mut self, input: AudioBuffer) -> Result<AudioBuffer> {
        let mut current = input;
        for effect in &mut self.effects {
            let _ = effect.negotiate(current.format())?;
            current = effect.process(&current)?;
        }
        Ok(current)
    }
}

/// Parses a SoX time/sample specification (e.g. `1200s`, `0.5`, `00:01:02.5`).
pub fn parse_sox_position(spec: &str, sample_rate: u32) -> Result<usize> {
    if let Some(samples_str) = spec.strip_suffix('s') {
        let val: f64 = samples_str
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid sample count '{spec}'")))?;
        if !val.is_finite() || val < 0.0 {
            return Err(CoreError::InvalidInput(format!(
                "negative or non-finite sample count '{spec}'"
            )));
        }
        return Ok(val.round() as usize);
    }

    let parts: Vec<&str> = spec.split(':').collect();
    let seconds = match parts.as_slice() {
        [s] => s
            .parse::<f64>()
            .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?,
        [m, s] => {
            let mv: f64 = m
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?;
            let sv: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?;
            mv * 60.0 + sv
        }
        [h, m, s] => {
            let hv: f64 = h
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?;
            let mv: f64 = m
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?;
            let sv: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid time spec '{spec}'")))?;
            hv * 3600.0 + mv * 60.0 + sv
        }
        _ => {
            return Err(CoreError::InvalidInput(format!(
                "invalid time spec '{spec}'"
            )));
        }
    };
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "negative or non-finite time spec '{spec}'"
        )));
    }
    Ok((seconds * f64::from(sample_rate) + 0.5).floor() as usize)
}

// ---- trim ----

pub struct TrimEffect {
    start_spec: String,
    length_spec: Option<String>,
    is_end_pos: bool,
}

impl TrimEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let start_spec = args
            .first()
            .ok_or_else(|| {
                CoreError::InvalidInput("trim requires at least a start position".to_string())
            })?
            .clone();
        let (length_spec, is_end_pos) = if let Some(arg2) = args.get(1) {
            if let Some(end) = arg2.strip_prefix('=') {
                (Some(end.to_string()), true)
            } else {
                (Some(arg2.clone()), false)
            }
        } else {
            (None, false)
        };
        if args.len() > 2 {
            return Err(CoreError::Unsupported(
                "v0.1 trim supports start [duration|=end]".to_string(),
            ));
        }
        Ok(Self {
            start_spec,
            length_spec,
            is_end_pos,
        })
    }
}

impl Effect for TrimEffect {
    fn name(&self) -> &'static str {
        "trim"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let total = input.frames();
        let start = parse_sox_position(&self.start_spec, fmt.sample_rate)?.min(total);
        let end = match &self.length_spec {
            None => total,
            Some(spec) => {
                let val = parse_sox_position(spec, fmt.sample_rate)?;
                if self.is_end_pos {
                    val.max(start).min(total)
                } else {
                    start.saturating_add(val).min(total)
                }
            }
        };
        let sliced = input.samples()[start * ch..end * ch].to_vec();
        AudioBuffer::from_interleaved(fmt, sliced)
    }
}

// ---- pad ----

pub struct PadEffect {
    before_spec: String,
    after_spec: Option<String>,
}

impl PadEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() || args.len() > 2 {
            return Err(CoreError::InvalidInput(
                "pad requires 1 or 2 length arguments: pad <before> [after]".to_string(),
            ));
        }
        Ok(Self {
            before_spec: args[0].clone(),
            after_spec: args.get(1).cloned(),
        })
    }
}

impl Effect for PadEffect {
    fn name(&self) -> &'static str {
        "pad"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let before = parse_sox_position(&self.before_spec, fmt.sample_rate)?;
        let after = match &self.after_spec {
            Some(s) => parse_sox_position(s, fmt.sample_rate)?,
            None => 0,
        };
        let out_frames = before
            .checked_add(input.frames())
            .and_then(|v| v.checked_add(after))
            .ok_or_else(|| CoreError::LimitExceeded("pad output frame overflow".to_string()))?;
        let mut out = AudioBuffer::try_zeros(fmt, out_frames)?;
        let start = before * ch;
        let src = input.samples();
        out.samples_mut()[start..start + src.len()].copy_from_slice(src);
        Ok(out)
    }
}

// ---- gain (non-dithered) ----

pub struct GainEffect {
    gain_db: f64,
}

impl GainEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() {
            return Ok(Self { gain_db: 0.0 });
        }
        if args.len() == 1 {
            let db: f64 = args[0]
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid gain dB '{}'", args[0])))?;
            if !db.is_finite() {
                return Err(CoreError::InvalidInput(
                    "gain dB must be finite".to_string(),
                ));
            }
            return Ok(Self { gain_db: db });
        }
        Err(CoreError::Unsupported(
            "v0.1 M2 gain supports numeric dB argument only (norm/limiter enter in M3)".to_string(),
        ))
    }
}

impl Effect for GainEffect {
    fn name(&self) -> &'static str {
        "gain"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let factor = 10.0_f64.powf(self.gain_db / 20.0);
        let samples = input.samples().iter().map(|&s| s * factor).collect();
        AudioBuffer::from_interleaved(input.format(), samples)
    }
}

// ---- channels ----

pub struct ChannelsEffect {
    target_channels: u32,
}

impl ChannelsEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let raw = args
            .first()
            .ok_or_else(|| CoreError::InvalidInput("channels requires target count".to_string()))?;
        let target: u32 = raw
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid channel count '{raw}'")))?;
        let _ = AudioFormat::try_new(48_000, target)?;
        Ok(Self {
            target_channels: target,
        })
    }
}

impl Effect for ChannelsEffect {
    fn name(&self) -> &'static str {
        "channels"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        AudioFormat::try_new(input_format.sample_rate, self.target_channels)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let in_fmt = input.format();
        let in_ch = in_fmt.channels as usize;
        let out_ch = self.target_channels as usize;
        let out_fmt = AudioFormat::try_new(in_fmt.sample_rate, self.target_channels)?;
        let frames = input.frames();
        if in_ch == out_ch {
            return Ok(input.clone());
        }
        let mut out = AudioBuffer::try_zeros(out_fmt, frames)?;
        let src = input.samples();
        let dst = out.samples_mut();
        if out_ch < in_ch {
            // Downmix: average matching groups (matches SoX channels downmix for 2->1, 4->2, etc.)
            for f in 0..frames {
                for oc in 0..out_ch {
                    let mut sum = 0.0;
                    let mut count = 0usize;
                    let mut ic = oc;
                    while ic < in_ch {
                        sum += src[f * in_ch + ic];
                        count += 1;
                        ic += out_ch;
                    }
                    dst[f * out_ch + oc] = sum / (count as f64);
                }
            }
        } else {
            // Upmix: repeat input channels cyclically (matches SoX 1->2, etc.)
            for f in 0..frames {
                for oc in 0..out_ch {
                    dst[f * out_ch + oc] = src[f * in_ch + (oc % in_ch)];
                }
            }
        }
        Ok(out)
    }
}

// ---- remix ----

#[derive(Debug, Clone)]
struct RemixTerm {
    in_ch: usize, // 0-based
    gain: f64,
}

pub struct RemixEffect {
    outputs: Vec<Vec<RemixTerm>>,
}

impl RemixEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() {
            return Err(CoreError::InvalidInput(
                "remix requires at least one output channel spec".to_string(),
            ));
        }
        let mut auto_mix = false;
        let mut outputs = Vec::new();

        for arg in args {
            if arg == "-m" {
                continue;
            }
            if arg == "-a" {
                auto_mix = true;
                continue;
            }
            if arg == "0" {
                outputs.push(Vec::new());
                continue;
            }
            let mut terms = Vec::new();
            for token in arg.split(',') {
                if token.is_empty() {
                    continue;
                }
                let (ch_part, gain) = if let Some(pos) = token.find('v') {
                    let ch_s = &token[..pos];
                    let g_s = &token[pos + 1..];
                    let g: f64 = g_s.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid remix gain in '{token}'"))
                    })?;
                    (ch_s, g)
                } else {
                    (token, 1.0)
                };
                let ch_1based: usize = ch_part.parse().map_err(|_| {
                    CoreError::InvalidInput(format!("invalid remix channel '{ch_part}'"))
                })?;
                if ch_1based == 0 {
                    return Err(CoreError::InvalidInput(
                        "remix channel indices are 1-based".to_string(),
                    ));
                }
                terms.push(RemixTerm {
                    in_ch: ch_1based - 1,
                    gain,
                });
            }
            if auto_mix && terms.len() > 1 {
                let scale = 1.0 / (terms.len() as f64);
                for t in &mut terms {
                    t.gain *= scale;
                }
            }
            outputs.push(terms);
        }

        if outputs.is_empty() {
            return Err(CoreError::InvalidInput(
                "remix produced zero output channels".to_string(),
            ));
        }
        Ok(Self { outputs })
    }
}

impl Effect for RemixEffect {
    fn name(&self) -> &'static str {
        "remix"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        AudioFormat::try_new(input_format.sample_rate, self.outputs.len() as u32)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let in_fmt = input.format();
        let in_ch = in_fmt.channels as usize;
        let out_ch = self.outputs.len();
        let out_fmt = AudioFormat::try_new(in_fmt.sample_rate, out_ch as u32)?;
        let frames = input.frames();
        let mut out = AudioBuffer::try_zeros(out_fmt, frames)?;
        let src = input.samples();
        let dst = out.samples_mut();

        for oc in 0..out_ch {
            let terms = &self.outputs[oc];
            for t in terms {
                if t.in_ch >= in_ch {
                    return Err(CoreError::InvalidInput(format!(
                        "remix references channel {}, but input has only {in_ch} channel(s)",
                        t.in_ch + 1
                    )));
                }
            }
            for f in 0..frames {
                let mut acc = 0.0;
                for t in terms {
                    acc += src[f * in_ch + t.in_ch] * t.gain;
                }
                dst[f * out_ch + oc] = acc;
            }
        }
        Ok(out)
    }
}

/// Builds an M2/M3 effect instance from its SoX argv name and arguments.
pub fn build_effect(name: &str, args: &[String]) -> Result<Box<dyn Effect>> {
    match name {
        "trim" => Ok(Box::new(TrimEffect::from_args(args)?)),
        "pad" => Ok(Box::new(PadEffect::from_args(args)?)),
        "gain" => Ok(Box::new(GainEffect::from_args(args)?)),
        "channels" => Ok(Box::new(ChannelsEffect::from_args(args)?)),
        "remix" => Ok(Box::new(RemixEffect::from_args(args)?)),
        "fade" => Ok(Box::new(crate::dsp::FadeEffect::from_args(args)?)),
        "highpass" => Ok(Box::new(crate::dsp::BiquadEffect::highpass(args)?)),
        "lowpass" => Ok(Box::new(crate::dsp::BiquadEffect::lowpass(args)?)),
        "equalizer" => Ok(Box::new(crate::dsp::BiquadEffect::equalizer(args)?)),
        "norm" => Ok(Box::new(crate::dsp::NormEffect::from_args(args)?)),
        "stats" => Ok(Box::new(crate::dsp::StatsEffect::from_args(args)?)),
        "silence" => Ok(Box::new(crate::dsp::SilenceEffect::from_args(args)?)),
        "rate" => Ok(Box::new(crate::dsp::RateEffect::from_args(args)?)),
        "loudnorm" => Ok(Box::new(crate::loudnorm::LoudnormEffect::from_args(args)?)),
        "dcshift" => Ok(Box::new(crate::pro_effects::DcshiftEffect::from_args(
            args,
        )?)),
        "dither" => Ok(Box::new(crate::pro_effects::DitherEffect::from_args(args)?)),
        "compand" => Ok(Box::new(crate::pro_effects::CompandEffect::from_args(
            args,
        )?)),
        "spectrogram" => Ok(Box::new(crate::spectrogram::SpectrogramEffect::from_args(
            args,
        )?)),
        "reverse" => Ok(Box::new(crate::time_effects::ReverseEffect::from_args(
            args,
        )?)),
        "vol" => Ok(Box::new(crate::time_effects::VolEffect::from_args(args)?)),
        "speed" => Ok(Box::new(crate::time_effects::SpeedEffect::from_args(args)?)),
        "tempo" => Ok(Box::new(crate::time_effects::TempoEffect::from_args(args)?)),
        "pitch" => Ok(Box::new(crate::time_effects::PitchEffect::from_args(args)?)),
        other => Err(CoreError::Unsupported(format!(
            "unsupported effect '{other}'"
        ))),
    }
}
