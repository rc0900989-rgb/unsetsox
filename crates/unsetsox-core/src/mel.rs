//! Pure-Rust, zero-C-dependency Mel Spectrogram engine (`#![forbid(unsafe_code)]`)
//! with cached mixed-radix real-to-complex `f32` FFT and sparse Slaney/HTK Mel filterbanks.
//!
//! Matches `librosa.feature.melspectrogram` and OpenAI Whisper (`n_fft=400, hop_length=160, n_mels=80/128`)
//! while running in pure Rust with the Python GIL released.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use crate::error::{CoreError, Result};

/// Configuration for [`mel_spectrogram_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelConfig {
    /// FFT window length (e.g. `400` for Whisper, `512` / `1024` / `2048` for general audio).
    pub n_fft: usize,
    /// Stride in samples between consecutive frames (e.g. `160` for Whisper, `512` default).
    pub hop_length: usize,
    /// Number of Mel filterbank bands (e.g. `80` or `128`).
    pub n_mels: usize,
    /// Lowest frequency in Hz (default `0.0`).
    pub fmin: f64,
    /// Highest frequency in Hz (`None` defaults to `sample_rate / 2.0`).
    pub fmax: Option<f64>,
    /// Spectrogram exponent (`2.0` for power spectrogram, `1.0` for magnitude).
    pub power: f32,
    /// If `true`, reflect-pads the input by `n_fft / 2` on both sides (matching `librosa` & Whisper).
    pub center: bool,
    /// If `true`, uses HTK Mel formula; if `false`, uses Slaney formula (matching `librosa` & Whisper).
    pub htk: bool,
    /// If `true`, converts output to decibels (`10 * log10(max(S, 1e-10))`).
    pub log_mel: bool,
    /// Optional dynamic range ceiling in dB when `log_mel` is `true` (e.g. `Some(80.0)`).
    pub top_db: Option<f32>,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            n_fft: 2048,
            hop_length: 512,
            n_mels: 128,
            fmin: 0.0,
            fmax: None,
            power: 2.0,
            center: true,
            htk: false,
            log_mel: false,
            top_db: None,
        }
    }
}

/// Output of [`mel_spectrogram_f32`] stored in row-major `[n_mels, n_frames]` layout.
#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    pub n_mels: usize,
    pub n_frames: usize,
    pub data: Vec<f32>,
}

// ============================================================================
// 1. Mixed-Radix Precomputed-Twiddle f32 FFT (Radix 2, 3, 5 + DFT fallback)
// ============================================================================

#[derive(Clone)]
struct MixedRadixFft {
    n: usize,
    radices: Vec<usize>,
    /// Precomputed `(cos, -sin)` twiddles per stage.
    twiddles: Vec<Vec<(f32, f32)>>,
}

impl MixedRadixFft {
    fn new(n: usize) -> Self {
        let mut rem = n;
        let mut radices = Vec::new();
        while rem > 1 {
            if rem % 2 == 0 {
                radices.push(2);
                rem /= 2;
            } else if rem % 5 == 0 {
                radices.push(5);
                rem /= 5;
            } else if rem % 3 == 0 {
                radices.push(3);
                rem /= 3;
            } else {
                radices.push(rem);
                rem = 1;
            }
        }

        // Precompute Stockham stage twiddles.
        let mut twiddles = Vec::with_capacity(radices.len());
        let mut m = 1usize;
        for &r in &radices {
            let step = m * r;
            let mut stage_tw = Vec::with_capacity(m * (r - 1));
            for j in 0..m {
                for k in 1..r {
                    let angle = -2.0 * PI * ((j * k) as f64) / (step as f64);
                    stage_tw.push((angle.cos() as f32, angle.sin() as f32));
                }
            }
            twiddles.push(stage_tw);
            m = step;
        }

        Self {
            n,
            radices,
            twiddles,
        }
    }

    /// Out-of-place Stockham auto-sort forward complex FFT (`in_re/in_im` -> `out_re/out_im`).
    /// Uses `in_*` and `out_*` as ping-pong buffers; final result is always in `out_re`/`out_im`.
    fn forward(
        &self,
        in_re: &mut [f32],
        in_im: &mut [f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) {
        let n = self.n;
        if n <= 1 {
            if n == 1 {
                out_re[0] = in_re[0];
                out_im[0] = in_im[0];
            }
            return;
        }

        // If number of stages is even, start by copying into out? No, simpler: track ping-pong
        // and copy once at the end only if final landed in `in_*`.
        let mut src_is_in = true;
        let mut m = 1usize;

        for (stage_idx, &r) in self.radices.iter().enumerate() {
            let l = n / (m * r);
            let tw = &self.twiddles[stage_idx];
            let (s_re, s_im, d_re, d_im): (&[f32], &[f32], &mut [f32], &mut [f32]) = if src_is_in {
                (in_re, in_im, out_re, out_im)
            } else {
                (out_re, out_im, in_re, in_im)
            };

            match r {
                2 => Self::stage_radix2(s_re, s_im, d_re, d_im, l, m, tw),
                3 => Self::stage_radix3(s_re, s_im, d_re, d_im, l, m, tw),
                5 => Self::stage_radix5(s_re, s_im, d_re, d_im, l, m, tw),
                _ => Self::stage_generic(s_re, s_im, d_re, d_im, l, m, r, tw),
            }

            m *= r;
            src_is_in = !src_is_in;
        }

        // If src_is_in is true now, the last write went into `in_*`; copy to `out_*`.
        if src_is_in {
            out_re.copy_from_slice(in_re);
            out_im.copy_from_slice(in_im);
        }
    }

    #[inline]
    fn stage_radix2(
        s_re: &[f32],
        s_im: &[f32],
        d_re: &mut [f32],
        d_im: &mut [f32],
        l: usize,
        m: usize,
        tw: &[(f32, f32)],
    ) {
        let lm = l * m;
        for (j, &(wr, wi)) in tw.iter().enumerate().take(m) {
            let out_base_0 = j;
            let out_base_1 = j + m;
            for k in 0..l {
                let i0 = k * m + j;
                let i1 = i0 + lm;
                let a_re = s_re[i0];
                let a_im = s_im[i0];
                let b_re = s_re[i1];
                let b_im = s_im[i1];
                let t_re = b_re * wr - b_im * wi;
                let t_im = b_re * wi + b_im * wr;

                let o0 = 2 * k * m + out_base_0;
                let o1 = 2 * k * m + out_base_1;
                d_re[o0] = a_re + t_re;
                d_im[o0] = a_im + t_im;
                d_re[o1] = a_re - t_re;
                d_im[o1] = a_im - t_im;
            }
        }
    }

    #[inline]
    fn stage_radix3(
        s_re: &[f32],
        s_im: &[f32],
        d_re: &mut [f32],
        d_im: &mut [f32],
        l: usize,
        m: usize,
        tw: &[(f32, f32)],
    ) {
        const C3_RE: f32 = -0.5;
        const C3_IM: f32 = -0.866_025_4; // -sqrt(3)/2
        let lm = l * m;
        for j in 0..m {
            let (w1r, w1i) = tw[j * 2];
            let (w2r, w2i) = tw[j * 2 + 1];
            for k in 0..l {
                let i0 = k * m + j;
                let i1 = i0 + lm;
                let i2 = i1 + lm;

                let x0r = s_re[i0];
                let x0i = s_im[i0];
                let x1r = s_re[i1] * w1r - s_im[i1] * w1i;
                let x1i = s_re[i1] * w1i + s_im[i1] * w1r;
                let x2r = s_re[i2] * w2r - s_im[i2] * w2i;
                let x2i = s_re[i2] * w2i + s_im[i2] * w2r;

                let sum_r = x1r + x2r;
                let sum_i = x1i + x2i;
                let diff_r = x1r - x2r;
                let diff_i = x1i - x2i;

                let base = 3 * k * m + j;
                d_re[base] = x0r + sum_r;
                d_im[base] = x0i + sum_i;

                let mid_r = x0r + C3_RE * sum_r;
                let mid_i = x0i + C3_RE * sum_i;
                let rot_r = -C3_IM * diff_i;
                let rot_i = C3_IM * diff_r;

                d_re[base + m] = mid_r + rot_r;
                d_im[base + m] = mid_i + rot_i;
                d_re[base + 2 * m] = mid_r - rot_r;
                d_im[base + 2 * m] = mid_i - rot_i;
            }
        }
    }

    #[inline]
    fn stage_radix5(
        s_re: &[f32],
        s_im: &[f32],
        d_re: &mut [f32],
        d_im: &mut [f32],
        l: usize,
        m: usize,
        tw: &[(f32, f32)],
    ) {
        const C1: f32 = 0.309_017; // cos(2*pi/5)
        const S1: f32 = -0.951_056_5; // -sin(2*pi/5)
        const C2: f32 = -0.809_017; // cos(4*pi/5)
        const S2: f32 = -0.587_785_24; // -sin(4*pi/5)
        let lm = l * m;
        for j in 0..m {
            let (w1r, w1i) = tw[j * 4];
            let (w2r, w2i) = tw[j * 4 + 1];
            let (w3r, w3i) = tw[j * 4 + 2];
            let (w4r, w4i) = tw[j * 4 + 3];
            for k in 0..l {
                let i0 = k * m + j;
                let i1 = i0 + lm;
                let i2 = i1 + lm;
                let i3 = i2 + lm;
                let i4 = i3 + lm;

                let x0r = s_re[i0];
                let x0i = s_im[i0];
                let x1r = s_re[i1] * w1r - s_im[i1] * w1i;
                let x1i = s_re[i1] * w1i + s_im[i1] * w1r;
                let x2r = s_re[i2] * w2r - s_im[i2] * w2i;
                let x2i = s_re[i2] * w2i + s_im[i2] * w2r;
                let x3r = s_re[i3] * w3r - s_im[i3] * w3i;
                let x3i = s_re[i3] * w3i + s_im[i3] * w3r;
                let x4r = s_re[i4] * w4r - s_im[i4] * w4i;
                let x4i = s_re[i4] * w4i + s_im[i4] * w4r;

                let t1r = x1r + x4r;
                let t1i = x1i + x4i;
                let t2r = x2r + x3r;
                let t2i = x2i + x3i;
                let t3r = x1r - x4r;
                let t3i = x1i - x4i;
                let t4r = x2r - x3r;
                let t4i = x2i - x3i;

                let base = 5 * k * m + j;
                d_re[base] = x0r + t1r + t2r;
                d_im[base] = x0i + t1i + t2i;

                let r1r = x0r + C1 * t1r + C2 * t2r;
                let r1i = x0i + C1 * t1i + C2 * t2i;
                let r2r = x0r + C2 * t1r + C1 * t2r;
                let r2i = x0i + C2 * t1i + C1 * t2i;

                let i1r = -(S1 * t3i + S2 * t4i);
                let i1i = S1 * t3r + S2 * t4r;
                let i2r = -(S2 * t3i - S1 * t4i);
                let i2i = S2 * t3r - S1 * t4r;

                d_re[base + m] = r1r + i1r;
                d_im[base + m] = r1i + i1i;
                d_re[base + 4 * m] = r1r - i1r;
                d_im[base + 4 * m] = r1i - i1i;
                d_re[base + 2 * m] = r2r + i2r;
                d_im[base + 2 * m] = r2i + i2i;
                d_re[base + 3 * m] = r2r - i2r;
                d_im[base + 3 * m] = r2i - i2i;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_generic(
        s_re: &[f32],
        s_im: &[f32],
        d_re: &mut [f32],
        d_im: &mut [f32],
        l: usize,
        m: usize,
        r: usize,
        tw: &[(f32, f32)],
    ) {
        let lm = l * m;
        let mut xr = vec![0.0_f32; r];
        let mut xi = vec![0.0_f32; r];
        for j in 0..m {
            let tw_off = j * (r - 1);
            for k in 0..l {
                let i0 = k * m + j;
                xr[0] = s_re[i0];
                xi[0] = s_im[i0];
                for p in 1..r {
                    let idx = i0 + p * lm;
                    let (wr, wi) = tw[tw_off + p - 1];
                    xr[p] = s_re[idx] * wr - s_im[idx] * wi;
                    xi[p] = s_re[idx] * wi + s_im[idx] * wr;
                }
                let base = r * k * m + j;
                for q in 0..r {
                    let mut sum_r = xr[0];
                    let mut sum_i = xi[0];
                    for p in 1..r {
                        let angle = -2.0 * PI * ((p * q) as f64) / (r as f64);
                        let wr = angle.cos() as f32;
                        let wi = angle.sin() as f32;
                        sum_r += xr[p] * wr - xi[p] * wi;
                        sum_i += xr[p] * wi + xi[p] * wr;
                    }
                    d_re[base + q * m] = sum_r;
                    d_im[base + q * m] = sum_i;
                }
            }
        }
    }
}

// ============================================================================
// 2. Mel Scale & Sparse Filterbank Plan (Cached)
// ============================================================================

fn hz_to_mel(hz: f64, htk: bool) -> f64 {
    if htk {
        2595.0 * (1.0 + hz / 700.0).log10()
    } else {
        const F_SP: f64 = 200.0 / 3.0;
        const MIN_LOG_HZ: f64 = 1000.0;
        const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
        let logstep = (6.4_f64).ln() / 27.0;
        if hz >= MIN_LOG_HZ {
            MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
        } else {
            hz / F_SP
        }
    }
}

fn mel_to_hz(mel: f64, htk: bool) -> f64 {
    if htk {
        700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
    } else {
        const F_SP: f64 = 200.0 / 3.0;
        const MIN_LOG_HZ: f64 = 1000.0;
        const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
        let logstep = (6.4_f64).ln() / 27.0;
        if mel >= MIN_LOG_MEL {
            MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
        } else {
            F_SP * mel
        }
    }
}

struct SparseMelBand {
    start_bin: usize,
    weights: Vec<f32>,
}

struct MelPlan {
    n_fft: usize,
    n_bins: usize,
    use_half_real_fft: bool,
    fft: MixedRadixFft,
    /// Unpack twiddles for real-FFT of even length `N` via `N/2` complex FFT.
    real_unpack_tw: Vec<(f32, f32)>,
    window: Vec<f32>,
    bands: Vec<SparseMelBand>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MelPlanKey {
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin_bits: u64,
    fmax_bits: u64,
    htk: bool,
}

const MEL_PLAN_CACHE_CAP: usize = 16;
type MelPlanCacheEntry = (MelPlanKey, Arc<MelPlan>);
static MEL_PLAN_CACHE: OnceLock<Mutex<Vec<MelPlanCacheEntry>>> = OnceLock::new();

impl MelPlan {
    fn get_or_build(sample_rate: u32, cfg: &MelConfig) -> Result<Arc<Self>> {
        let fmax = cfg.fmax.unwrap_or_else(|| f64::from(sample_rate) * 0.5);
        if cfg.n_fft < 2 {
            return Err(CoreError::InvalidInput("n_fft must be >= 2".to_string()));
        }
        if cfg.hop_length == 0 {
            return Err(CoreError::InvalidInput(
                "hop_length must be >= 1".to_string(),
            ));
        }
        if cfg.n_mels == 0 {
            return Err(CoreError::InvalidInput("n_mels must be >= 1".to_string()));
        }
        if !cfg.fmin.is_finite() || !fmax.is_finite() || cfg.fmin < 0.0 || fmax <= cfg.fmin {
            return Err(CoreError::InvalidInput(format!(
                "invalid frequency bounds fmin={} fmax={}",
                cfg.fmin, fmax
            )));
        }

        let key = MelPlanKey {
            sample_rate,
            n_fft: cfg.n_fft,
            n_mels: cfg.n_mels,
            fmin_bits: cfg.fmin.to_bits(),
            fmax_bits: fmax.to_bits(),
            htk: cfg.htk,
        };

        let cache = MEL_PLAN_CACHE.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(guard) = cache.lock() {
            if let Some((_, plan)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Arc::clone(plan));
            }
        }

        let built = Arc::new(Self::build(
            sample_rate,
            cfg.n_fft,
            cfg.n_mels,
            cfg.fmin,
            fmax,
            cfg.htk,
        ));
        if let Ok(mut guard) = cache.lock() {
            if !guard.iter().any(|(k, _)| *k == key) {
                if guard.len() >= MEL_PLAN_CACHE_CAP {
                    guard.remove(0);
                }
                guard.push((key, Arc::clone(&built)));
            }
        }
        Ok(built)
    }

    fn build(
        sample_rate: u32,
        n_fft: usize,
        n_mels: usize,
        fmin: f64,
        fmax: f64,
        htk: bool,
    ) -> Self {
        let n_bins = n_fft / 2 + 1;
        let use_half_real_fft = n_fft % 2 == 0;
        let fft = if use_half_real_fft {
            MixedRadixFft::new(n_fft / 2)
        } else {
            MixedRadixFft::new(n_fft)
        };

        let mut real_unpack_tw = Vec::new();
        if use_half_real_fft {
            let half = n_fft / 2;
            real_unpack_tw.reserve_exact(half);
            for k in 0..half {
                let angle = -2.0 * PI * (k as f64) / (n_fft as f64);
                real_unpack_tw.push((angle.cos() as f32, angle.sin() as f32));
            }
        }

        // Periodic Hann window matching librosa & PyTorch `hann_window(n_fft, periodic=True)`.
        let mut window = vec![0.0_f32; n_fft];
        let n_f = n_fft as f64;
        for (i, slot) in window.iter_mut().enumerate() {
            *slot = (0.5 * (1.0 - (2.0 * PI * (i as f64) / n_f).cos())) as f32;
        }

        // Build sparse triangular Slaney-normalized Mel filterbank matching `librosa.filters.mel`.
        let mel_min = hz_to_mel(fmin, htk);
        let mel_max = hz_to_mel(fmax, htk);
        let mut mel_pts = Vec::with_capacity(n_mels + 2);
        for i in 0..(n_mels + 2) {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
            mel_pts.push(mel_to_hz(m, htk));
        }

        let sr_f = f64::from(sample_rate);
        let fft_freqs: Vec<f64> = (0..n_bins)
            .map(|b| (b as f64) * sr_f / (n_fft as f64))
            .collect();

        let mut bands = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let f_left = mel_pts[m];
            let f_center = mel_pts[m + 1];
            let f_right = mel_pts[m + 2];
            let denom_left = (f_center - f_left).max(1e-12);
            let denom_right = (f_right - f_center).max(1e-12);
            let enorm = 2.0 / (f_right - f_left).max(1e-12);

            let mut start_bin = n_bins;
            let mut weights = Vec::new();
            for (b, &f) in fft_freqs.iter().enumerate() {
                let lower = (f - f_left) / denom_left;
                let upper = (f_right - f) / denom_right;
                let w = lower.min(upper).max(0.0) * enorm;
                if w > 0.0 {
                    if start_bin == n_bins {
                        start_bin = b;
                    }
                    weights.push(w as f32);
                } else if start_bin != n_bins {
                    break;
                }
            }
            if start_bin == n_bins {
                start_bin = 0;
            }
            bands.push(SparseMelBand { start_bin, weights });
        }

        Self {
            n_fft,
            n_bins,
            use_half_real_fft,
            fft,
            real_unpack_tw,
            window,
            bands,
        }
    }

    #[inline]
    fn reflect_sample(samples: &[f32], idx: isize) -> f32 {
        let len = samples.len() as isize;
        if len <= 1 {
            return samples.first().copied().unwrap_or(0.0);
        }
        let period = 2 * (len - 1);
        let mut p = idx % period;
        if p < 0 {
            p += period;
        }
        if p >= len {
            p = period - p;
        }
        samples[p as usize]
    }

    /// Computes power/magnitude spectrum for one frame into `spec_buf` (`len == n_bins`).
    #[allow(clippy::too_many_arguments)]
    fn compute_frame_spectrum(
        &self,
        samples: &[f32],
        frame_start: isize,
        power: f32,
        in_re: &mut [f32],
        in_im: &mut [f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        spec_buf: &mut [f32],
    ) {
        let n = self.n_fft;
        let len = samples.len() as isize;
        let inside = frame_start >= 0 && frame_start + (n as isize) <= len;

        if self.use_half_real_fft {
            let half = n / 2;
            if inside {
                let seg = &samples[frame_start as usize..frame_start as usize + n];
                for k in 0..half {
                    let i0 = k * 2;
                    in_re[k] = seg[i0] * self.window[i0];
                    in_im[k] = seg[i0 + 1] * self.window[i0 + 1];
                }
            } else {
                for k in 0..half {
                    let i0 = k * 2;
                    let s0 = Self::reflect_sample(samples, frame_start + i0 as isize);
                    let s1 = Self::reflect_sample(samples, frame_start + (i0 + 1) as isize);
                    in_re[k] = s0 * self.window[i0];
                    in_im[k] = s1 * self.window[i0 + 1];
                }
            }

            self.fft.forward(in_re, in_im, out_re, out_im);

            // Unpack DC (k=0) and Nyquist (k=half).
            let z0r = out_re[0];
            let z0i = out_im[0];
            let dc = z0r + z0i;
            let nyq = z0r - z0i;
            spec_buf[0] = dc * dc;
            spec_buf[half] = nyq * nyq;

            // Unpack k = 1..half using conjugate symmetry.
            for k in 1..half {
                let nk = half - k;
                let zkr = out_re[k];
                let zki = out_im[k];
                let znr = out_re[nk];
                let zni = out_im[nk];

                let er = 0.5 * (zkr + znr);
                let ei = 0.5 * (zki - zni);
                let or = 0.5 * (zki + zni);
                let oi = -0.5 * (zkr - znr);

                let (wr, wi) = self.real_unpack_tw[k];
                let tr = or * wr - oi * wi;
                let ti = or * wi + oi * wr;

                let xr = er + tr;
                let xi = ei + ti;
                spec_buf[k] = xr * xr + xi * xi;
            }
        } else {
            if inside {
                let seg = &samples[frame_start as usize..frame_start as usize + n];
                for i in 0..n {
                    in_re[i] = seg[i] * self.window[i];
                    in_im[i] = 0.0;
                }
            } else {
                for i in 0..n {
                    in_re[i] =
                        Self::reflect_sample(samples, frame_start + i as isize) * self.window[i];
                    in_im[i] = 0.0;
                }
            }
            self.fft.forward(in_re, in_im, out_re, out_im);
            for k in 0..self.n_bins {
                spec_buf[k] = out_re[k] * out_re[k] + out_im[k] * out_im[k];
            }
        }

        if (power - 1.0).abs() < 1e-6 {
            for v in spec_buf.iter_mut() {
                *v = v.sqrt();
            }
        } else if (power - 2.0).abs() > 1e-6 {
            let half_p = power * 0.5;
            for v in spec_buf.iter_mut() {
                *v = v.powf(half_p);
            }
        }
    }
}

/// Computes a Mel spectrogram (or log-Mel dB spectrogram) from mono `f32` audio samples.
///
/// Output is stored in row-major `[n_mels, n_frames]` layout matching `librosa` and Whisper.
pub fn mel_spectrogram_f32(
    samples: &[f32],
    sample_rate: u32,
    cfg: &MelConfig,
) -> Result<MelSpectrogram> {
    if sample_rate == 0 {
        return Err(CoreError::InvalidInput(
            "sample_rate must be > 0".to_string(),
        ));
    }
    let plan = MelPlan::get_or_build(sample_rate, cfg)?;
    let n_mels = cfg.n_mels;

    if samples.is_empty() {
        return Ok(MelSpectrogram {
            n_mels,
            n_frames: 0,
            data: Vec::new(),
        });
    }

    let pad = if cfg.center { cfg.n_fft / 2 } else { 0 };
    let padded_len = samples.len() + 2 * pad;
    if padded_len < cfg.n_fft {
        return Ok(MelSpectrogram {
            n_mels,
            n_frames: 0,
            data: Vec::new(),
        });
    }
    let n_frames = (padded_len - cfg.n_fft) / cfg.hop_length + 1;

    // Compute in frame-major `[n_frames, n_mels]` during parallel pass (contiguous per frame),
    // then transpose to standard `[n_mels, n_frames]` layout.
    let total = n_frames
        .checked_mul(n_mels)
        .ok_or_else(|| CoreError::LimitExceeded("mel spectrogram size overflow".to_string()))?;
    let mut frame_major = vec![0.0_f32; total];

    let fft_len = if plan.use_half_real_fft {
        plan.n_fft / 2
    } else {
        plan.n_fft
    };
    let workers = if n_frames >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };

    let process_chunk = |start_frame: usize, out_chunk: &mut [f32]| {
        let mut in_re = vec![0.0_f32; fft_len];
        let mut in_im = vec![0.0_f32; fft_len];
        let mut out_re = vec![0.0_f32; fft_len];
        let mut out_im = vec![0.0_f32; fft_len];
        let mut spec = vec![0.0_f32; plan.n_bins];

        let local_frames = out_chunk.len() / n_mels;
        for lf in 0..local_frames {
            let f = start_frame + lf;
            let frame_start = (f * cfg.hop_length) as isize - (pad as isize);
            plan.compute_frame_spectrum(
                samples,
                frame_start,
                cfg.power,
                &mut in_re,
                &mut in_im,
                &mut out_re,
                &mut out_im,
                &mut spec,
            );
            let dst = &mut out_chunk[lf * n_mels..(lf + 1) * n_mels];
            for (m, band) in plan.bands.iter().enumerate() {
                let mut acc = 0.0_f32;
                let s_slice = &spec[band.start_bin..band.start_bin + band.weights.len()];
                for (&sv, &w) in s_slice.iter().zip(band.weights.iter()) {
                    acc += sv * w;
                }
                dst[m] = acc;
            }
        }
    };

    if workers == 1 {
        process_chunk(0, &mut frame_major);
    } else {
        let frames_per_worker = n_frames.div_ceil(workers);
        let chunk_elems = frames_per_worker * n_mels;
        std::thread::scope(|scope| {
            for (w_idx, chunk) in frame_major.chunks_mut(chunk_elems).enumerate() {
                let start_frame = w_idx * frames_per_worker;
                scope.spawn(move || {
                    process_chunk(start_frame, chunk);
                });
            }
        });
    }

    // Transpose `[n_frames, n_mels]` -> `[n_mels, n_frames]` and apply optional log-mel dB.
    let mut data = vec![0.0_f32; total];
    if cfg.log_mel {
        let mut max_db = f32::NEG_INFINITY;
        for f in 0..n_frames {
            let row = &frame_major[f * n_mels..(f + 1) * n_mels];
            for m in 0..n_mels {
                let db = 10.0_f32 * row[m].max(1e-10_f32).log10();
                if db > max_db {
                    max_db = db;
                }
                data[m * n_frames + f] = db;
            }
        }
        if let Some(top_db) = cfg.top_db {
            if top_db.is_finite() && top_db >= 0.0 && max_db.is_finite() {
                let floor_db = max_db - top_db;
                for v in data.iter_mut() {
                    if *v < floor_db {
                        *v = floor_db;
                    }
                }
            }
        }
    } else {
        for f in 0..n_frames {
            let row = &frame_major[f * n_mels..(f + 1) * n_mels];
            for m in 0..n_mels {
                data[m * n_frames + f] = row[m];
            }
        }
    }

    Ok(MelSpectrogram {
        n_mels,
        n_frames,
        data,
    })
}

/// Configuration for [`stft_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StftConfig {
    /// FFT window length (e.g. `400`, `512`, `1024`, `2048`).
    pub n_fft: usize,
    /// Stride in samples between consecutive frames (e.g. `160`, `512`).
    pub hop_length: usize,
    /// Spectrogram exponent (`1.0` for magnitude `|STFT|`, `2.0` for power `|STFT|^2`).
    pub power: f32,
    /// If `true`, reflect-pads the input by `n_fft / 2` on both sides (matching `librosa`).
    pub center: bool,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 2048,
            hop_length: 512,
            power: 1.0,
            center: true,
        }
    }
}

/// Output of [`stft_f32`] stored in row-major `[n_bins, n_frames]` layout (`n_bins = n_fft / 2 + 1`).
#[derive(Debug, Clone)]
pub struct StftSpectrogram {
    pub n_bins: usize,
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Computes an STFT magnitude or power spectrogram from mono `f32` audio samples.
///
/// Reuses the cached mixed-radix real FFT and periodic Hann window, matching `np.abs(librosa.stft(...)) ** power`.
pub fn stft_f32(samples: &[f32], sample_rate: u32, cfg: &StftConfig) -> Result<StftSpectrogram> {
    if sample_rate == 0 {
        return Err(CoreError::InvalidInput(
            "sample_rate must be > 0".to_string(),
        ));
    }
    let dummy_mel = MelConfig {
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        n_mels: 1,
        fmin: 0.0,
        fmax: None,
        power: cfg.power,
        center: cfg.center,
        htk: false,
        log_mel: false,
        top_db: None,
    };
    let plan = MelPlan::get_or_build(sample_rate, &dummy_mel)?;
    let n_bins = plan.n_bins;

    if samples.is_empty() {
        return Ok(StftSpectrogram {
            n_bins,
            n_frames: 0,
            data: Vec::new(),
        });
    }

    let pad = if cfg.center { cfg.n_fft / 2 } else { 0 };
    let padded_len = samples.len() + 2 * pad;
    if padded_len < cfg.n_fft {
        return Ok(StftSpectrogram {
            n_bins,
            n_frames: 0,
            data: Vec::new(),
        });
    }
    let n_frames = (padded_len - cfg.n_fft) / cfg.hop_length + 1;
    let total = n_frames
        .checked_mul(n_bins)
        .ok_or_else(|| CoreError::LimitExceeded("STFT spectrogram size overflow".to_string()))?;
    let mut frame_major = vec![0.0_f32; total];

    let fft_len = if plan.use_half_real_fft {
        plan.n_fft / 2
    } else {
        plan.n_fft
    };
    let workers = if n_frames >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };

    let process_chunk = |start_frame: usize, out_chunk: &mut [f32]| {
        let mut in_re = vec![0.0_f32; fft_len];
        let mut in_im = vec![0.0_f32; fft_len];
        let mut out_re = vec![0.0_f32; fft_len];
        let mut out_im = vec![0.0_f32; fft_len];
        let local_frames = out_chunk.len() / n_bins;
        for lf in 0..local_frames {
            let f = start_frame + lf;
            let frame_start = (f * cfg.hop_length) as isize - (pad as isize);
            let spec = &mut out_chunk[lf * n_bins..(lf + 1) * n_bins];
            plan.compute_frame_spectrum(
                samples,
                frame_start,
                cfg.power,
                &mut in_re,
                &mut in_im,
                &mut out_re,
                &mut out_im,
                spec,
            );
        }
    };

    if workers == 1 {
        process_chunk(0, &mut frame_major);
    } else {
        let frames_per_worker = n_frames.div_ceil(workers);
        let chunk_elems = frames_per_worker * n_bins;
        std::thread::scope(|scope| {
            for (w_idx, chunk) in frame_major.chunks_mut(chunk_elems).enumerate() {
                let start_frame = w_idx * frames_per_worker;
                scope.spawn(move || {
                    process_chunk(start_frame, chunk);
                });
            }
        });
    }

    let mut data = vec![0.0_f32; total];
    for f in 0..n_frames {
        let row = &frame_major[f * n_bins..(f + 1) * n_bins];
        for b in 0..n_bins {
            data[b * n_frames + f] = row[b];
        }
    }

    Ok(StftSpectrogram {
        n_bins,
        n_frames,
        data,
    })
}

/// Complex STFT output stored in row-major `[n_bins, n_frames]` split real/imaginary planes.
#[derive(Debug, Clone)]
pub struct StftComplexSpectrogram {
    pub n_bins: usize,
    pub n_frames: usize,
    pub re: Vec<f32>,
    pub im: Vec<f32>,
}

/// Computes a complex-valued STFT (`re`, `im`) from mono `f32` audio samples, matching `librosa.stft`.
pub fn stft_complex_f32(
    samples: &[f32],
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    center: bool,
) -> Result<StftComplexSpectrogram> {
    if sample_rate == 0 {
        return Err(CoreError::InvalidInput(
            "sample_rate must be > 0".to_string(),
        ));
    }
    let dummy_mel = MelConfig {
        n_fft,
        hop_length,
        n_mels: 1,
        fmin: 0.0,
        fmax: None,
        power: 1.0,
        center,
        htk: false,
        log_mel: false,
        top_db: None,
    };
    let plan = MelPlan::get_or_build(sample_rate, &dummy_mel)?;
    let n_bins = plan.n_bins;

    if samples.is_empty() {
        return Ok(StftComplexSpectrogram {
            n_bins,
            n_frames: 0,
            re: Vec::new(),
            im: Vec::new(),
        });
    }

    let pad = if center { n_fft / 2 } else { 0 };
    let padded_len = samples.len() + 2 * pad;
    if padded_len < n_fft {
        return Ok(StftComplexSpectrogram {
            n_bins,
            n_frames: 0,
            re: Vec::new(),
            im: Vec::new(),
        });
    }
    let n_frames = (padded_len - n_fft) / hop_length + 1;
    let total = n_frames
        .checked_mul(n_bins)
        .ok_or_else(|| CoreError::LimitExceeded("complex STFT size overflow".to_string()))?;

    let mut frame_re = vec![0.0_f32; total];
    let mut frame_im = vec![0.0_f32; total];
    let fft_len = if plan.use_half_real_fft {
        plan.n_fft / 2
    } else {
        plan.n_fft
    };

    let mut in_re = vec![0.0_f32; fft_len];
    let mut in_im = vec![0.0_f32; fft_len];
    let mut out_re = vec![0.0_f32; fft_len];
    let mut out_im = vec![0.0_f32; fft_len];
    let n = plan.n_fft;
    let len = samples.len() as isize;

    for f in 0..n_frames {
        let frame_start = (f * hop_length) as isize - (pad as isize);
        let dst_re = &mut frame_re[f * n_bins..(f + 1) * n_bins];
        let dst_im = &mut frame_im[f * n_bins..(f + 1) * n_bins];
        let inside = frame_start >= 0 && frame_start + (n as isize) <= len;

        if plan.use_half_real_fft {
            let half = n / 2;
            if inside {
                let seg = &samples[frame_start as usize..frame_start as usize + n];
                for k in 0..half {
                    let i0 = k * 2;
                    in_re[k] = seg[i0] * plan.window[i0];
                    in_im[k] = seg[i0 + 1] * plan.window[i0 + 1];
                }
            } else {
                for k in 0..half {
                    let i0 = k * 2;
                    let s0 = MelPlan::reflect_sample(samples, frame_start + i0 as isize);
                    let s1 = MelPlan::reflect_sample(samples, frame_start + (i0 + 1) as isize);
                    in_re[k] = s0 * plan.window[i0];
                    in_im[k] = s1 * plan.window[i0 + 1];
                }
            }
            plan.fft
                .forward(&mut in_re, &mut in_im, &mut out_re, &mut out_im);
            let z0r = out_re[0];
            let z0i = out_im[0];
            dst_re[0] = z0r + z0i;
            dst_im[0] = 0.0;
            dst_re[half] = z0r - z0i;
            dst_im[half] = 0.0;
            for k in 1..half {
                let nk = half - k;
                let zkr = out_re[k];
                let zki = out_im[k];
                let znr = out_re[nk];
                let zni = out_im[nk];
                let er = 0.5 * (zkr + znr);
                let ei = 0.5 * (zki - zni);
                let or = 0.5 * (zki + zni);
                let oi = -0.5 * (zkr - znr);
                let (wr, wi) = plan.real_unpack_tw[k];
                dst_re[k] = er + (wr * or - wi * oi);
                dst_im[k] = ei + (wr * oi + wi * or);
            }
        } else {
            if inside {
                let seg = &samples[frame_start as usize..frame_start as usize + n];
                for k in 0..n {
                    in_re[k] = seg[k] * plan.window[k];
                    in_im[k] = 0.0;
                }
            } else {
                for k in 0..n {
                    in_re[k] =
                        MelPlan::reflect_sample(samples, frame_start + k as isize) * plan.window[k];
                    in_im[k] = 0.0;
                }
            }
            plan.fft
                .forward(&mut in_re, &mut in_im, &mut out_re, &mut out_im);
            dst_re.copy_from_slice(&out_re[..n_bins]);
            dst_im.copy_from_slice(&out_im[..n_bins]);
        }
    }

    let mut re = vec![0.0_f32; total];
    let mut im = vec![0.0_f32; total];
    for f in 0..n_frames {
        let r_row = &frame_re[f * n_bins..(f + 1) * n_bins];
        let i_row = &frame_im[f * n_bins..(f + 1) * n_bins];
        for b in 0..n_bins {
            re[b * n_frames + f] = r_row[b];
            im[b * n_frames + f] = i_row[b];
        }
    }

    Ok(StftComplexSpectrogram {
        n_bins,
        n_frames,
        re,
        im,
    })
}

/// Inverse STFT (`istft`) reconstructing a mono `f32` time-domain waveform from a complex
/// `[n_bins, n_frames]` spectrogram (`n_fft = (n_bins - 1) * 2`) via periodic Hann overlap-add.
///
/// Matches `librosa.istft(..., window='hann', center=center, length=length)`.
pub fn istft_f32(
    re: &[f32],
    im: &[f32],
    n_bins: usize,
    n_frames: usize,
    hop_length: usize,
    center: bool,
    length: Option<usize>,
) -> Result<Vec<f32>> {
    if n_bins < 2 || hop_length == 0 {
        return Err(CoreError::InvalidInput(
            "istft requires n_bins >= 2 and hop_length > 0".to_string(),
        ));
    }
    let expected = n_bins
        .checked_mul(n_frames)
        .ok_or_else(|| CoreError::LimitExceeded("istft input size overflow".to_string()))?;
    if re.len() != expected || im.len() != expected {
        return Err(CoreError::InvalidInput(format!(
            "istft re/im length mismatch: expected {expected}, got ({}, {})",
            re.len(),
            im.len()
        )));
    }
    if n_frames == 0 {
        return Ok(vec![0.0_f32; length.unwrap_or(0)]);
    }

    let n_fft = (n_bins - 1) * 2;
    let fft = MixedRadixFft::new(n_fft);
    let mut window = vec![0.0_f32; n_fft];
    for (i, w) in window.iter_mut().enumerate() {
        *w = (0.5 * (1.0 - (2.0 * PI * (i as f64) / (n_fft as f64)).cos())) as f32;
    }

    let out_len = n_fft.saturating_add(hop_length.saturating_mul(n_frames - 1));
    let mut y = vec![0.0_f32; out_len];
    let mut win_sum = vec![0.0_f32; out_len];

    let mut in_re = vec![0.0_f32; n_fft];
    let mut in_im = vec![0.0_f32; n_fft];
    let mut out_re = vec![0.0_f32; n_fft];
    let mut out_im = vec![0.0_f32; n_fft];
    let inv_n = 1.0_f32 / (n_fft as f32);

    for f in 0..n_frames {
        // Conjugate input spectrum: IFFT(X) = conj(FFT(conj(X))) / N.
        in_re[0] = re[f];
        in_im[0] = -im[f];
        in_re[n_bins - 1] = re[(n_bins - 1) * n_frames + f];
        in_im[n_bins - 1] = -im[(n_bins - 1) * n_frames + f];
        for b in 1..(n_bins - 1) {
            let xr = re[b * n_frames + f];
            let xi = im[b * n_frames + f];
            in_re[b] = xr;
            in_im[b] = -xi;
            in_re[n_fft - b] = xr;
            in_im[n_fft - b] = xi;
        }
        fft.forward(&mut in_re, &mut in_im, &mut out_re, &mut out_im);
        let pos = f * hop_length;
        for i in 0..n_fft {
            let w = window[i];
            y[pos + i] += out_re[i] * inv_n * w;
            win_sum[pos + i] += w * w;
        }
    }

    for i in 0..out_len {
        if win_sum[i] > 1e-11_f32 {
            y[i] /= win_sum[i];
        }
    }

    let pad = if center { n_fft / 2 } else { 0 };
    let mut trimmed = if let Some(target_len) = length {
        let start = pad.min(y.len());
        let avail = y.len().saturating_sub(start).min(target_len);
        let mut res = vec![0.0_f32; target_len];
        res[..avail].copy_from_slice(&y[start..start + avail]);
        res
    } else if center && y.len() > 2 * pad {
        y[pad..y.len() - pad].to_vec()
    } else {
        y
    };
    // Ensure deterministic finite output.
    for v in trimmed.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    Ok(trimmed)
}

/// Configuration for [`mfcc_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MfccConfig {
    /// Number of MFCC coefficients to return (default `20`, matching `librosa.feature.mfcc`).
    pub n_mfcc: usize,
    /// FFT window length (default `2048`).
    pub n_fft: usize,
    /// Stride in samples between consecutive frames (default `512`).
    pub hop_length: usize,
    /// Number of Mel filterbank bands (default `128`).
    pub n_mels: usize,
    /// Lowest frequency in Hz (default `0.0`).
    pub fmin: f64,
    /// Highest frequency in Hz (`None` defaults to `sample_rate / 2.0`).
    pub fmax: Option<f64>,
    /// If `true`, reflect-pads the input by `n_fft / 2` on both sides.
    pub center: bool,
    /// If `true`, uses HTK Mel formula; if `false`, uses Slaney formula.
    pub htk: bool,
    /// Dynamic range ceiling in dB for log-Mel (default `Some(80.0)`, matching `librosa`).
    pub top_db: Option<f32>,
}

impl Default for MfccConfig {
    fn default() -> Self {
        Self {
            n_mfcc: 20,
            n_fft: 2048,
            hop_length: 512,
            n_mels: 128,
            fmin: 0.0,
            fmax: None,
            center: true,
            htk: false,
            top_db: Some(80.0),
        }
    }
}

/// Output of [`mfcc_f32`] stored in row-major `[n_mfcc, n_frames]` layout.
#[derive(Debug, Clone)]
pub struct MfccOutput {
    pub n_mfcc: usize,
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Computes MFCCs from mono `f32` audio samples using orthonormal Type-II DCT on log-Mel dB.
///
/// Matches `librosa.feature.mfcc(y=..., sr=..., n_mfcc=..., dct_type=2, norm='ortho')`.
pub fn mfcc_f32(samples: &[f32], sample_rate: u32, cfg: &MfccConfig) -> Result<MfccOutput> {
    if cfg.n_mfcc == 0 || cfg.n_mfcc > cfg.n_mels {
        return Err(CoreError::InvalidInput(format!(
            "n_mfcc ({}) must be in 1..=n_mels ({})",
            cfg.n_mfcc, cfg.n_mels
        )));
    }
    let mel_cfg = MelConfig {
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        n_mels: cfg.n_mels,
        fmin: cfg.fmin,
        fmax: cfg.fmax,
        power: 2.0,
        center: cfg.center,
        htk: cfg.htk,
        log_mel: true,
        top_db: cfg.top_db,
    };
    let mel = mel_spectrogram_f32(samples, sample_rate, &mel_cfg)?;
    let n_mels = mel.n_mels;
    let n_frames = mel.n_frames;
    let n_mfcc = cfg.n_mfcc;
    if n_frames == 0 {
        return Ok(MfccOutput {
            n_mfcc,
            n_frames: 0,
            data: Vec::new(),
        });
    }

    // Orthonormal DCT-II basis `[n_mfcc, n_mels]` matching `scipy.fft.dct(..., type=2, norm='ortho')`.
    let mut dct_basis = vec![0.0_f32; n_mfcc * n_mels];
    let n_f = n_mels as f64;
    let scale0 = (1.0 / n_f).sqrt();
    let scale_k = (2.0 / n_f).sqrt();
    for k in 0..n_mfcc {
        let s = if k == 0 { scale0 } else { scale_k };
        for n in 0..n_mels {
            let angle = PI * (k as f64) * ((n as f64) + 0.5) / n_f;
            dct_basis[k * n_mels + n] = (s * angle.cos()) as f32;
        }
    }

    let mut data = vec![0.0_f32; n_mfcc * n_frames];
    for k in 0..n_mfcc {
        let basis_row = &dct_basis[k * n_mels..(k + 1) * n_mels];
        let out_row = &mut data[k * n_frames..(k + 1) * n_frames];
        for (m, &w) in basis_row.iter().enumerate() {
            let mel_row = &mel.data[m * n_frames..(m + 1) * n_frames];
            for (dst, &mv) in out_row.iter_mut().zip(mel_row.iter()) {
                *dst += w * mv;
            }
        }
    }

    Ok(MfccOutput {
        n_mfcc,
        n_frames,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_mel_spectrogram_400_fft_detects_1khz_peak() {
        let sr = 16_000_u32;
        let samples: Vec<f32> = (0..sr)
            .map(|i| (2.0 * PI * 1000.0 * (i as f64) / f64::from(sr)).sin() as f32)
            .collect();
        let cfg = MelConfig {
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            log_mel: true,
            top_db: Some(80.0),
            ..Default::default()
        };
        let mel = mel_spectrogram_f32(&samples, sr, &cfg).ok();
        assert!(mel.is_some());
        if let Some(m) = mel {
            assert_eq!(m.n_mels, 80);
            assert_eq!(m.n_frames, 101);
            // Mid frame (frame 50) peak band for 1000 Hz on 80-mel 0..8000 Hz Slaney scale is ~band 26..30.
            let mut peak_band = 0usize;
            let mut peak_val = f32::NEG_INFINITY;
            for b in 0..m.n_mels {
                let v = m.data[b * m.n_frames + 50];
                if v > peak_val {
                    peak_val = v;
                    peak_band = b;
                }
            }
            assert!(
                (24..=32).contains(&peak_band),
                "unexpected peak band {peak_band}"
            );
        }
    }

    #[test]
    fn stft_and_mfcc_detect_1khz_tone() {
        let sr = 16_000_u32;
        let samples: Vec<f32> = (0..sr)
            .map(|i| (2.0 * PI * 1000.0 * (i as f64) / f64::from(sr)).sin() as f32)
            .collect();

        let stft_cfg = StftConfig {
            n_fft: 512,
            hop_length: 160,
            power: 1.0,
            center: true,
        };
        let stft = stft_f32(&samples, sr, &stft_cfg).ok();
        assert!(stft.is_some());
        if let Some(s) = stft {
            assert_eq!(s.n_bins, 257);
            assert_eq!(s.n_frames, 101);
            // 1000 Hz at sr=16000, n_fft=512 -> bin = 1000 * 512 / 16000 = 32
            let mut peak_bin = 0usize;
            let mut peak_val = f32::NEG_INFINITY;
            for b in 0..s.n_bins {
                let v = s.data[b * s.n_frames + 50];
                if v > peak_val {
                    peak_val = v;
                    peak_bin = b;
                }
            }
            assert_eq!(peak_bin, 32);
        }

        let mfcc_cfg = MfccConfig {
            n_mfcc: 13,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            ..Default::default()
        };
        let mfcc = mfcc_f32(&samples, sr, &mfcc_cfg).ok();
        assert!(mfcc.is_some());
        if let Some(m) = mfcc {
            assert_eq!(m.n_mfcc, 13);
            assert_eq!(m.n_frames, 101);
            assert!(m.data.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn stft_complex_and_istft_roundtrip_is_exact() {
        let sr = 16_000_u32;
        let samples: Vec<f32> = (0..4096)
            .map(|i| {
                let t = (i as f64) / f64::from(sr);
                (0.5 * (2.0 * PI * 440.0 * t).sin() + 0.25 * (2.0 * PI * 1200.0 * t).cos()) as f32
            })
            .collect();

        for (n_fft, hop) in [(512usize, 128usize), (400usize, 160usize)] {
            let stft = stft_complex_f32(&samples, sr, n_fft, hop, true).ok();
            assert!(stft.is_some());
            if let Some(s) = stft {
                let rec = istft_f32(
                    &s.re,
                    &s.im,
                    s.n_bins,
                    s.n_frames,
                    hop,
                    true,
                    Some(samples.len()),
                )
                .ok();
                assert!(rec.is_some());
                if let Some(r) = rec {
                    assert_eq!(r.len(), samples.len());
                    let mut sig_p = 0.0_f64;
                    let mut err_p = 0.0_f64;
                    for (&a, &b) in samples.iter().zip(r.iter()) {
                        sig_p += f64::from(a) * f64::from(a);
                        let d = f64::from(a - b);
                        err_p += d * d;
                    }
                    let snr = 10.0 * (sig_p / err_p.max(1e-24)).log10();
                    assert!(snr > 100.0, "istft SNR too low for n_fft={n_fft}: {snr} dB");
                }
            }
        }
    }
}
