//! M7 professional audio effects on the unified `f64` pipeline:
//! - `dcshift`: DC offset removal/addition with optional monotonic soft-limiter
//! - `dither`: TPDF / sloped TPDF / noise-shaped dithering for quantization noise whitening
//! - `compand`: Dynamic range compressor/expander/limiter with soft- and hard-knee curves

use crate::effect::Effect;
use crate::error::{CoreError, Result};
use crate::format::AudioFormat;
use crate::pipeline::AudioBuffer;

// ============================================================================
// 1. dcshift
// ============================================================================

/// `dcshift <shift> [limitergain]`
pub struct DcshiftEffect {
    shift: f64,
    limiter_gain: Option<f64>,
}

impl DcshiftEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() || args.len() > 2 {
            return Err(CoreError::InvalidInput(
                "dcshift expects: dcshift <shift> [limitergain]".to_string(),
            ));
        }
        let shift: f64 = args[0]
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid dcshift value '{}'", args[0])))?;
        if !shift.is_finite() || !(-2.0..=2.0).contains(&shift) {
            return Err(CoreError::InvalidInput(format!(
                "dcshift must be finite in [-2.0, 2.0], got {shift}"
            )));
        }
        let limiter_gain = if let Some(lg_str) = args.get(1) {
            let lg: f64 = lg_str.parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid dcshift limitergain '{lg_str}'"))
            })?;
            if !lg.is_finite() || lg <= 0.0 || lg >= 1.0 {
                return Err(CoreError::InvalidInput(format!(
                    "dcshift limitergain must be in (0.0, 1.0), got {lg}"
                )));
            }
            Some(lg)
        } else {
            None
        };
        Ok(Self {
            shift,
            limiter_gain,
        })
    }

    #[inline]
    fn apply_sample(&self, x: f64) -> f64 {
        let shifted = x + self.shift;
        if let Some(lg) = self.limiter_gain {
            let threshold = 1.0 - lg;
            if shifted > threshold {
                let excess = shifted - threshold;
                threshold + lg * (excess / (lg + excess))
            } else if shifted < -threshold {
                let excess = -shifted - threshold;
                -(threshold + lg * (excess / (lg + excess)))
            } else {
                shifted
            }
        } else {
            shifted.clamp(-1.0, 1.0)
        }
    }
}

impl Effect for DcshiftEffect {
    fn name(&self) -> &'static str {
        "dcshift"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let mut out = input.samples().to_vec();
        for s in &mut out {
            *s = self.apply_sample(*s);
        }
        AudioBuffer::from_interleaved(input.format(), out)
    }
}

// ============================================================================
// 2. dither (TPDF / Sloped TPDF / Noise-Shaped)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DitherMode {
    /// Standard white TPDF (`u1 - u2`, range `[-1 LSB, +1 LSB]`, flat noise floor).
    Tpdf,
    /// Sloped (high-pass) TPDF (`r[n] - r[n-1]`, zero DC energy).
    SlopedTpdf,
    /// First-order error-feedback noise-shaped TPDF.
    Shaped,
}

/// Deterministic SplitMix64 PRNG (`#![forbid(unsafe_code)]`, zero external deps).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for full IEEE-754 mantissa precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// `dither [-S|-s|-f <filter>] [-a] [-p <precision>]`
pub struct DitherEffect {
    mode: DitherMode,
    auto: bool,
    precision_bits: u32,
}

impl DitherEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut mode = DitherMode::Tpdf;
        let mut auto = false;
        let mut precision_bits: u32 = 16;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-S" => {
                    mode = DitherMode::SlopedTpdf;
                    i += 1;
                }
                "-s" => {
                    mode = DitherMode::Shaped;
                    i += 1;
                }
                "-f" => {
                    let filter = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput("dither -f requires a filter name".to_string())
                    })?;
                    match filter.as_str() {
                        "lipshitz"
                        | "f-weighted"
                        | "modified-e-weighted"
                        | "improved-e-weighted"
                        | "gesemann"
                        | "shibata"
                        | "low-shibata"
                        | "high-shibata" => {
                            mode = DitherMode::Shaped;
                        }
                        other => {
                            return Err(CoreError::InvalidInput(format!(
                                "unknown dither shaping filter '{other}'"
                            )));
                        }
                    }
                    i += 2;
                }
                "-a" => {
                    auto = true;
                    i += 1;
                }
                "-p" => {
                    let p_str = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput(
                            "dither -p requires a precision in bits".to_string(),
                        )
                    })?;
                    let bits: u32 = p_str.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid dither precision '{p_str}'"))
                    })?;
                    if !(1..=24).contains(&bits) {
                        return Err(CoreError::InvalidInput(format!(
                            "dither precision must be in 1..=24 bits, got {bits}"
                        )));
                    }
                    precision_bits = bits;
                    i += 2;
                }
                other => {
                    return Err(CoreError::InvalidInput(format!(
                        "unknown dither option '{other}'"
                    )));
                }
            }
        }

        Ok(Self {
            mode,
            auto,
            precision_bits,
        })
    }
}

impl Effect for DitherEffect {
    fn name(&self) -> &'static str {
        "dither"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let ch = input.format().channels as usize;
        let frames = input.frames();
        let mut out = input.samples().to_vec();

        // 1 LSB in normalized [-1.0, 1.0] signed PCM of `precision_bits`
        let full_scale = (1_u64 << (self.precision_bits - 1)) as f64;
        let lsb = 1.0 / full_scale;

        let mut rng = SplitMix64::new(0x554E_5345_5453_4F58); // "UNSETSOX"
        let mut prev_r = vec![0.0_f64; ch];
        let mut err_fb = vec![0.0_f64; ch];

        for f in 0..frames {
            for c in 0..ch {
                let idx = f * ch + c;
                let x = out[idx];
                if self.auto && x == 0.0 {
                    prev_r[c] = 0.0;
                    err_fb[c] = 0.0;
                    continue;
                }
                let y = match self.mode {
                    DitherMode::Tpdf => {
                        // Triangular PDF in [-1 LSB, +1 LSB], zero mean, variance = (1/6) LSB^2
                        let u1 = rng.next_f64();
                        let u2 = rng.next_f64();
                        let tpdf = (u1 - u2) * lsb;
                        (x + tpdf).clamp(-1.0, 1.0)
                    }
                    DitherMode::SlopedTpdf => {
                        // First-order high-pass TPDF: r[n] - r[n-1], r ~ U[-0.5, 0.5)
                        let r = rng.next_f64() - 0.5;
                        let sloped = (r - prev_r[c]) * lsb;
                        prev_r[c] = r;
                        (x + sloped).clamp(-1.0, 1.0)
                    }
                    DitherMode::Shaped => {
                        // 1st-order error-feedback noise shaping with TPDF dither
                        let u1 = rng.next_f64();
                        let u2 = rng.next_f64();
                        let tpdf = (u1 - u2) * lsb;
                        let shaped = x - 0.5 * err_fb[c];
                        let dithered = shaped + tpdf;
                        let quantized = (dithered * full_scale).round() / full_scale;
                        err_fb[c] = quantized - shaped;
                        quantized.clamp(-1.0, 1.0)
                    }
                };
                out[idx] = y;
            }
        }

        AudioBuffer::from_interleaved(input.format(), out)
    }
}

// ============================================================================
// 3. compand (Dynamic Range Compressor / Expander / Limiter)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct AttackDecay {
    attack_secs: f64,
    decay_secs: f64,
}

#[derive(Debug, Clone, Copy)]
struct TransferSegment {
    /// Input threshold in dB (x_i)
    x: f64,
    /// Output level in dB (y_i)
    y: f64,
    /// Slope from segment i to i+1
    slope: f64,
}

/// `compand attack1,decay1{,attack2,decay2} [soft-knee-dB:]in1[,out1]{,in2,out2} [gain [initial-volume-dB [delay]]]`
pub struct CompandEffect {
    attack_decays: Vec<AttackDecay>,
    soft_knee_db: f64,
    segments: Vec<TransferSegment>,
    out_gain_db: f64,
    initial_volume_db: f64,
    delay_secs: f64,
}

fn parse_db_or_neg_inf(s: &str) -> Result<f64> {
    if s.eq_ignore_ascii_case("-inf") {
        Ok(f64::NEG_INFINITY)
    } else {
        let v: f64 = s
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid compand dB value '{s}'")))?;
        if v.is_nan() || v.is_infinite() {
            return Err(CoreError::InvalidInput(format!(
                "invalid compand dB value '{s}'"
            )));
        }
        Ok(v)
    }
}

impl CompandEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.len() < 2 || args.len() > 5 {
            return Err(CoreError::InvalidInput(
                "compand expects: compand attack,decay [soft-knee:]in,out,... [gain [initial-volume [delay]]]"
                    .to_string(),
            ));
        }

        // 1. Parse attack,decay pairs
        let ad_tokens: Vec<&str> = args[0].split(',').collect();
        if ad_tokens.len() < 2 || ad_tokens.len() % 2 != 0 {
            return Err(CoreError::InvalidInput(format!(
                "compand attack/decay must be comma-separated pairs, got '{}'",
                args[0]
            )));
        }
        let mut attack_decays = Vec::with_capacity(ad_tokens.len() / 2);
        for pair in ad_tokens.chunks_exact(2) {
            let a: f64 = pair[0].parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid compand attack time '{}'", pair[0]))
            })?;
            let d: f64 = pair[1].parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid compand decay time '{}'", pair[1]))
            })?;
            if !a.is_finite() || !d.is_finite() || a < 0.0 || d < 0.0 {
                return Err(CoreError::InvalidInput(
                    "compand attack and decay times must be non-negative finite numbers"
                        .to_string(),
                ));
            }
            attack_decays.push(AttackDecay {
                attack_secs: a,
                decay_secs: d,
            });
        }

        // 2. Parse [soft-knee-dB:]transfer-function
        let (soft_knee_db, table_str) = if let Some((knee_s, rest)) = args[1].split_once(':') {
            let k: f64 = knee_s.parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid compand soft-knee '{knee_s}'"))
            })?;
            if !k.is_finite() || k < 0.0 {
                return Err(CoreError::InvalidInput(format!(
                    "compand soft-knee must be >= 0, got {k}"
                )));
            }
            (k, rest)
        } else {
            (0.0, args[1].as_str())
        };

        let raw_vals: Vec<f64> = table_str
            .split(',')
            .map(parse_db_or_neg_inf)
            .collect::<Result<Vec<_>>>()?;

        if raw_vals.len() < 2 {
            return Err(CoreError::InvalidInput(
                "compand transfer function requires at least 2 dB values".to_string(),
            ));
        }

        // SoX convention: pairs (in_dB, out_dB); if odd count, final value is in_dB with out_dB = 0.0,
        // and if that in_dB < 0.0, hold 0.0 dB ceiling up to 0.0 dB input (matching SoX compand.c).
        let mut points: Vec<(f64, f64)> = Vec::new();
        let mut idx = 0;
        while idx + 1 < raw_vals.len() {
            points.push((raw_vals[idx], raw_vals[idx + 1]));
            idx += 2;
        }
        if idx < raw_vals.len() {
            let x_last = raw_vals[idx];
            points.push((x_last, 0.0));
            if x_last < 0.0 {
                points.push((0.0, 0.0));
            }
        }

        // Handle leading -inf point and ensure monotonically increasing finite x coordinates.
        let mut finite_points: Vec<(f64, f64)> = Vec::new();
        for (x, y) in points {
            if x.is_infinite() && x.is_sign_negative() {
                // -inf input point represents silence floor; clamp to -120 dB floor
                let y_clamped = if y.is_infinite() && y.is_sign_negative() {
                    -120.0
                } else {
                    y
                };
                finite_points.push((-120.0, y_clamped));
            } else {
                let y_val = if y.is_infinite() && y.is_sign_negative() {
                    -120.0
                } else {
                    y
                };
                finite_points.push((x, y_val));
            }
        }
        // If only 1 point was supplied (e.g. `0,-6`), add unity reference below it at -120 dB
        if finite_points.len() == 1 {
            let (x0, y0) = finite_points[0];
            finite_points.insert(0, (x0 - 120.0, y0 - 120.0));
        }
        for w in finite_points.windows(2) {
            if w[1].0 <= w[0].0 {
                return Err(CoreError::InvalidInput(
                    "compand transfer function input dB values must be strictly increasing"
                        .to_string(),
                ));
            }
        }

        let segments = build_transfer_segments(&finite_points);

        // 3. Optional gain, initial-volume-dB, delay
        let out_gain_db = if let Some(s) = args.get(2) {
            let g: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid compand gain '{s}'")))?;
            if !g.is_finite() {
                return Err(CoreError::InvalidInput(
                    "compand gain must be finite".to_string(),
                ));
            }
            g
        } else {
            0.0
        };

        let initial_volume_db = if let Some(s) = args.get(3) {
            let v: f64 = s.parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid compand initial-volume '{s}'"))
            })?;
            if !v.is_finite() {
                return Err(CoreError::InvalidInput(
                    "compand initial-volume must be finite".to_string(),
                ));
            }
            v
        } else {
            -90.0
        };

        let delay_secs = if let Some(s) = args.get(4) {
            let d: f64 = s
                .parse()
                .map_err(|_| CoreError::InvalidInput(format!("invalid compand delay '{s}'")))?;
            if !d.is_finite() || !(0.0..=10.0).contains(&d) {
                return Err(CoreError::InvalidInput(format!(
                    "compand delay must be in [0.0, 10.0] seconds, got {d}"
                )));
            }
            d
        } else {
            0.0
        };

        Ok(Self {
            attack_decays,
            soft_knee_db,
            segments,
            out_gain_db,
            initial_volume_db,
            delay_secs,
        })
    }

    /// Evaluates transfer function output dB for an input level `in_db`.
    fn eval_transfer_db(&self, in_db: f64) -> f64 {
        let n = self.segments.len();
        if n == 0 {
            return in_db;
        }
        if n == 1 {
            return self.segments[0].y + (in_db - self.segments[0].x) * self.segments[0].slope;
        }

        // Check soft-knee quadratic transition zones around each interior breakpoint.
        let half_knee = self.soft_knee_db * 0.5;
        if half_knee > 0.0 {
            for i in 1..(n - 1) {
                let seg = &self.segments[i];
                let prev = &self.segments[i - 1];
                let next = &self.segments[i + 1];
                // Clamp knee radius so adjacent knees never overlap
                let max_r = ((seg.x - prev.x) * 0.5)
                    .min((next.x - seg.x) * 0.5)
                    .min(half_knee);
                if max_r > 0.0 && (in_db - seg.x).abs() <= max_r {
                    let dx = in_db - (seg.x - max_r);
                    let y_start = prev.y + (seg.x - max_r - prev.x) * prev.slope;
                    let d_slope = (seg.slope - prev.slope) / (4.0 * max_r);
                    return y_start + prev.slope * dx + d_slope * dx * dx;
                }
            }
        }

        // Piecewise linear evaluation outside soft-knee zones.
        if in_db <= self.segments[0].x {
            return self.segments[0].y + (in_db - self.segments[0].x) * self.segments[0].slope;
        }
        for i in 0..(n - 1) {
            if in_db <= self.segments[i + 1].x {
                return self.segments[i].y + (in_db - self.segments[i].x) * self.segments[i].slope;
            }
        }
        // Above the highest breakpoint: continue with the final segment's slope (typically flat/compressed).
        let last = &self.segments[n - 1];
        last.y + (in_db - last.x) * last.slope
    }
}

fn build_transfer_segments(points: &[(f64, f64)]) -> Vec<TransferSegment> {
    let n = points.len();
    let mut segs = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = points[i];
        let slope = if i + 1 < n {
            let (nx, ny) = points[i + 1];
            (ny - y) / (nx - x)
        } else if n >= 2 {
            // Above top point (usually 0 dB): hold slope of final segment (or 0 for brickwall limiter)
            let (px, py) = points[n - 2];
            ((y - py) / (x - px)).min(1.0)
        } else {
            1.0
        };
        segs.push(TransferSegment { x, y, slope });
    }
    segs
}

impl Effect for CompandEffect {
    fn name(&self) -> &'static str {
        "compand"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = fmt.sample_rate as f64;
        let ch = fmt.channels as usize;
        let frames = input.frames();
        let src = input.samples();

        // Precompute per-channel attack/decay one-pole smoothing coefficients (SoX formula)
        let mut attack_coeffs = Vec::with_capacity(ch);
        let mut decay_coeffs = Vec::with_capacity(ch);
        for c in 0..ch {
            let ad = self.attack_decays[c.min(self.attack_decays.len() - 1)];
            let a_c = if ad.attack_secs > 1.0 / sr {
                1.0 - (-1.0 / (sr * ad.attack_secs)).exp()
            } else {
                1.0
            };
            let d_c = if ad.decay_secs > 1.0 / sr {
                1.0 - (-1.0 / (sr * ad.decay_secs)).exp()
            } else {
                1.0
            };
            attack_coeffs.push(a_c);
            decay_coeffs.push(d_c);
        }

        let init_lin = 10.0_f64.powf(self.initial_volume_db / 20.0);
        let mut env = vec![init_lin; ch];

        let delay_frames = (self.delay_secs * sr).round() as usize;
        let mut delay_buf = if delay_frames > 0 {
            vec![0.0_f64; delay_frames * ch]
        } else {
            Vec::new()
        };
        let mut delay_pos = 0_usize;

        let mut out = vec![0.0_f64; src.len()];

        for f in 0..frames {
            // Update per-channel envelope from current input frame
            let mut max_env = 0.0_f64;
            for c in 0..ch {
                let abs_x = src[f * ch + c].abs();
                let delta = abs_x - env[c];
                if delta > 0.0 {
                    env[c] += delta * attack_coeffs[c];
                } else {
                    env[c] += delta * decay_coeffs[c];
                }
                if env[c] > max_env {
                    max_env = env[c];
                }
            }

            // Linked-stereo/multi-channel gain computation (prevents stereo image shift, matching SoX)
            let in_db = if max_env > 1e-12 {
                20.0 * max_env.log10()
            } else {
                -240.0
            };
            let target_db = self.eval_transfer_db(in_db);
            let gain_db = (target_db - in_db) + self.out_gain_db;
            let gain_lin = 10.0_f64.powf(gain_db / 20.0);

            for c in 0..ch {
                let sample = if delay_frames > 0 {
                    let slot = delay_pos * ch + c;
                    let delayed = delay_buf[slot];
                    delay_buf[slot] = src[f * ch + c];
                    delayed
                } else {
                    src[f * ch + c]
                };
                out[f * ch + c] = (sample * gain_lin).clamp(-1.0, 1.0);
            }
            if delay_frames > 0 {
                delay_pos = (delay_pos + 1) % delay_frames;
            }
        }

        AudioBuffer::from_interleaved(fmt, out)
    }
}
