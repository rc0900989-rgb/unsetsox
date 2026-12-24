//! M7 pure-Rust `spectrogram` effect:
//! - Radix-2 Cooley-Tukey FFT (zero C dependencies, `#![forbid(unsafe_code)]`)
//! - Hann / Hamming / Bartlett / Rectangular / Kaiser windowing
//! - Pure-Rust RFC 2083 PNG encoder (CRC-32 + zlib/DEFLATE + Adler-32, zero `libpng`)
//! - Atomic disk output via `write_atomic_with`

use std::f64::consts::PI;
use std::path::PathBuf;

use crate::atomic::write_atomic_with;
use crate::effect::Effect;
use crate::error::{CoreError, Result};
use crate::format::AudioFormat;
use crate::pipeline::AudioBuffer;

// ============================================================================
// 1. Window functions
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowType {
    Hann,
    Hamming,
    Bartlett,
    Rectangular,
    Kaiser,
}

impl WindowType {
    fn from_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "hann" | "hanning" => Ok(Self::Hann),
            "hamming" => Ok(Self::Hamming),
            "bartlett" => Ok(Self::Bartlett),
            "rectangular" | "rect" => Ok(Self::Rectangular),
            "kaiser" => Ok(Self::Kaiser),
            other => Err(CoreError::InvalidInput(format!(
                "unsupported spectrogram window '{other}' (expected Hann/Hamming/Bartlett/Rectangular/Kaiser)"
            ))),
        }
    }

    fn build(self, n: usize) -> Vec<f64> {
        let mut w = vec![0.0_f64; n];
        if n <= 1 {
            if let Some(first) = w.first_mut() {
                *first = 1.0;
            }
            return w;
        }
        let denom = (n - 1) as f64;
        match self {
            Self::Hann => {
                for (i, val) in w.iter_mut().enumerate() {
                    *val = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
                }
            }
            Self::Hamming => {
                for (i, val) in w.iter_mut().enumerate() {
                    *val = 0.54 - 0.46 * (2.0 * PI * (i as f64) / denom).cos();
                }
            }
            Self::Bartlett => {
                let half = denom * 0.5;
                for (i, val) in w.iter_mut().enumerate() {
                    *val = 1.0 - ((i as f64 - half) / half).abs();
                }
            }
            Self::Rectangular => {
                w.fill(1.0);
            }
            Self::Kaiser => {
                // Kaiser beta = 8.6 (classic SoX default ~ -85 dB sidelobes)
                let beta = 8.6_f64;
                let denom_i0 = bessel_i0(beta);
                for (i, val) in w.iter_mut().enumerate() {
                    let r = 2.0 * (i as f64) / denom - 1.0;
                    let arg = beta * (1.0 - r * r).max(0.0).sqrt();
                    *val = bessel_i0(arg) / denom_i0;
                }
            }
        }
        w
    }
}

/// Zeroth-order modified Bessel function of the first kind `I_0(x)`.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = x * 0.5;
    for k in 1..=25 {
        term *= (half_x / (k as f64)).powi(2);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

// ============================================================================
// 2. Pure-Rust Iterative Radix-2 Cooley-Tukey FFT
// ============================================================================

/// In-place forward radix-2 FFT on power-of-two length `re.len() == im.len()`.
pub fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n <= 1 || n != im.len() || !n.is_power_of_two() {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0_usize;
        while start < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let t_re = w_re * re[v_idx] - w_im * im[v_idx];
                let t_im = w_re * im[v_idx] + w_im * re[v_idx];
                re[v_idx] = re[u_idx] - t_re;
                im[v_idx] = im[u_idx] - t_im;
                re[u_idx] += t_re;
                im[u_idx] += t_im;

                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

// ============================================================================
// 3. Color Map (SoX-inspired inferno/heat + monochrome)
// ============================================================================

fn color_map(norm: f64, monochrome: bool, light_bg: bool) -> [u8; 3] {
    let t = norm.clamp(0.0, 1.0);
    if monochrome {
        let v = if light_bg {
            ((1.0 - t) * 255.0).round() as u8
        } else {
            (t * 255.0).round() as u8
        };
        return [v, v, v];
    }

    // 7-stop SoX-style perceptual spectrogram gradient:
    // black -> indigo -> magenta -> red -> orange -> yellow -> white
    const STOPS: [(f64, [f64; 3]); 7] = [
        (0.00, [0.0, 0.0, 0.0]),
        (0.18, [22.0, 11.0, 78.0]),
        (0.36, [120.0, 20.0, 128.0]),
        (0.55, [205.0, 42.0, 42.0]),
        (0.74, [245.0, 128.0, 20.0]),
        (0.90, [252.0, 224.0, 72.0]),
        (1.00, [255.0, 255.0, 255.0]),
    ];

    for pair in STOPS.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            let r = (c0[0] + (c1[0] - c0[0]) * f).round() as u8;
            let g = (c0[1] + (c1[1] - c0[1]) * f).round() as u8;
            let b = (c0[2] + (c1[2] - c0[2]) * f).round() as u8;
            return if light_bg {
                [255 - r, 255 - g, 255 - b]
            } else {
                [r, g, b]
            };
        }
    }
    if light_bg {
        [0, 0, 0]
    } else {
        [255, 255, 255]
    }
}

// ============================================================================
// 4. Pure-Rust RFC 2083 PNG Encoder (Zero `libpng`, Zero External Crates)
// ============================================================================

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) -> Result<()> {
    let len = u32::try_from(data.len())
        .map_err(|_| CoreError::InvalidInput("PNG chunk exceeds u32 length".to_string()))?;
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

/// Encodes an RGB888 buffer (`width * height * 3` bytes) into a valid RFC 2083 PNG byte vector.
pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| CoreError::InvalidInput("PNG dimensions overflow".to_string()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(CoreError::InvalidInput(
            "invalid PNG buffer dimensions".to_string(),
        ));
    }

    // Build filtered scanlines (filter type 0 = None per row)
    let row_bytes = (width as usize) * 3;
    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0_u8); // Filter type 0 (None)
        let row_start = y * row_bytes;
        raw_scanlines.extend_from_slice(&rgb[row_start..row_start + row_bytes]);
    }

    // Wrap raw scanlines in an RFC 1950 zlib stream using RFC 1951 stored DEFLATE blocks (max 65535 B each)
    let mut zlib =
        Vec::with_capacity(raw_scanlines.len() + (raw_scanlines.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: DEFLATE, 32K window
    zlib.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)

    let total = raw_scanlines.len();
    let mut offset = 0_usize;
    while offset < total {
        let chunk_len = (total - offset).min(65535);
        let is_final = offset + chunk_len >= total;
        zlib.push(u8::from(is_final)); // BFINAL | BTYPE=00 (uncompressed stored block)
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    let adler = adler32(&raw_scanlines);
    zlib.extend_from_slice(&adler.to_be_bytes());

    // Assemble PNG file
    let mut png = Vec::with_capacity(zlib.len() + 128);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = [0_u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth = 8
    ihdr[9] = 2; // color type = Truecolour RGB
    ihdr[10] = 0; // compression = deflate
    ihdr[11] = 0; // filter = adaptive
    ihdr[12] = 0; // interlace = none
    write_png_chunk(&mut png, *b"IHDR", &ihdr)?;
    write_png_chunk(&mut png, *b"IDAT", &zlib)?;
    write_png_chunk(&mut png, *b"IEND", &[])?;

    Ok(png)
}

// ============================================================================
// 5. SpectrogramEffect
// ============================================================================

/// `spectrogram [-o <file>] [-x <width>] [-y <height>] [-z <range_db>] [-Z <top_db>] [-w <window>] [-m] [-r] [-l] [-a]`
pub struct SpectrogramEffect {
    output_path: PathBuf,
    width: usize,
    height: usize,
    z_range_db: f64,
    z_top_db: f64,
    window: WindowType,
    monochrome: bool,
    raw: bool,
    light_bg: bool,
    suppress_axes: bool,
}

impl SpectrogramEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut output_path = PathBuf::from("spectrogram.png");
        let mut width: usize = 800;
        let mut height: usize = 513;
        let mut z_range_db: f64 = 120.0;
        let mut z_top_db: f64 = 0.0;
        let mut window = WindowType::Hann;
        let mut monochrome = false;
        let mut raw = false;
        let mut light_bg = false;
        let mut suppress_axes = false;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-o" => {
                    let p = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput(
                            "spectrogram -o requires an output path".to_string(),
                        )
                    })?;
                    output_path = PathBuf::from(p);
                    i += 2;
                }
                "-x" => {
                    let v = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput("spectrogram -x requires a pixel width".to_string())
                    })?;
                    let w: usize = v.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid spectrogram width '{v}'"))
                    })?;
                    if !(16..=8192).contains(&w) {
                        return Err(CoreError::InvalidInput(format!(
                            "spectrogram -x width must be in 16..=8192, got {w}"
                        )));
                    }
                    width = w;
                    i += 2;
                }
                "-y" | "-Y" => {
                    let v = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput(
                            "spectrogram -y requires a pixel height".to_string(),
                        )
                    })?;
                    let h: usize = v.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid spectrogram height '{v}'"))
                    })?;
                    if !(16..=4097).contains(&h) {
                        return Err(CoreError::InvalidInput(format!(
                            "spectrogram -y height must be in 16..=4097, got {h}"
                        )));
                    }
                    height = h;
                    i += 2;
                }
                "-z" => {
                    let v = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput("spectrogram -z requires a dB range".to_string())
                    })?;
                    let z: f64 = v.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid spectrogram -z '{v}'"))
                    })?;
                    if !z.is_finite() || !(20.0..=180.0).contains(&z) {
                        return Err(CoreError::InvalidInput(format!(
                            "spectrogram -z range must be in 20..=180 dB, got {z}"
                        )));
                    }
                    z_range_db = z;
                    i += 2;
                }
                "-Z" => {
                    let v = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput(
                            "spectrogram -Z requires a dBFS top level".to_string(),
                        )
                    })?;
                    let z: f64 = v.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid spectrogram -Z '{v}'"))
                    })?;
                    if !z.is_finite() || !(-100.0..=100.0).contains(&z) {
                        return Err(CoreError::InvalidInput(format!(
                            "spectrogram -Z top level must be in -100..=100 dBFS, got {z}"
                        )));
                    }
                    z_top_db = z;
                    i += 2;
                }
                "-w" => {
                    let v = args.get(i + 1).ok_or_else(|| {
                        CoreError::InvalidInput("spectrogram -w requires a window name".to_string())
                    })?;
                    window = WindowType::from_name(v)?;
                    i += 2;
                }
                "-m" => {
                    monochrome = true;
                    i += 1;
                }
                "-r" => {
                    raw = true;
                    i += 1;
                }
                "-l" => {
                    light_bg = true;
                    i += 1;
                }
                "-a" => {
                    suppress_axes = true;
                    i += 1;
                }
                // Accepted compatibility flags with 1 argument
                "-t" | "-c" | "-X" | "-q" | "-p" | "-W" | "-d" | "-S" => {
                    if args.get(i + 1).is_none() {
                        return Err(CoreError::InvalidInput(format!(
                            "spectrogram {} requires an argument",
                            args[i]
                        )));
                    }
                    i += 2;
                }
                // Accepted boolean compatibility flags
                "-s" | "-h" | "-A" => {
                    i += 1;
                }
                other => {
                    return Err(CoreError::InvalidInput(format!(
                        "unknown spectrogram option '{other}'"
                    )));
                }
            }
        }

        Ok(Self {
            output_path,
            width,
            height,
            z_range_db,
            z_top_db,
            window,
            monochrome,
            raw,
            light_bg,
            suppress_axes,
        })
    }

    /// Renders the spectrogram of `input` into PNG bytes (pure Rust).
    pub fn render_png(&self, input: &AudioBuffer) -> Result<Vec<u8>> {
        let ch = input.format().channels as usize;
        let frames = input.frames();
        let src = input.samples();

        // Downmix to mono for STFT analysis
        let mut mono = vec![0.0_f64; frames];
        let inv_ch = 1.0 / (ch.max(1) as f64);
        for f in 0..frames {
            let mut acc = 0.0_f64;
            for c in 0..ch {
                acc += src[f * ch + c];
            }
            mono[f] = acc * inv_ch;
        }

        // Choose power-of-two FFT size >= 2 * (height - 1) and >= 512
        let min_fft = ((self.height.saturating_sub(1)) * 2).max(512);
        let fft_size = min_fft.next_power_of_two().min(16384);
        let num_bins = fft_size / 2 + 1;
        let win = self.window.build(fft_size);
        let win_sum: f64 = win.iter().sum::<f64>().max(1e-12);

        let cols = self.width;
        let rows = self.height;

        // Canvas geometry: raw = exact (cols x rows); decorated = border + right colorbar
        let (pad_left, pad_top, pad_right, pad_bottom) = if self.raw {
            (0_usize, 0_usize, 0_usize, 0_usize)
        } else {
            (24_usize, 16_usize, 44_usize, 24_usize)
        };
        let img_w = cols + pad_left + pad_right;
        let img_h = rows + pad_top + pad_bottom;

        let bg = if self.light_bg {
            [248_u8, 248, 248]
        } else {
            [18_u8, 18, 22]
        };
        let fg = if self.light_bg {
            [30_u8, 30, 30]
        } else {
            [210_u8, 210, 220]
        };

        let mut rgb = vec![0_u8; img_w * img_h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }

        let mut re = vec![0.0_f64; fft_size];
        let mut im = vec![0.0_f64; fft_size];

        let max_center = frames.saturating_sub(1) as f64;
        let half_fft = fft_size / 2;

        for x in 0..cols {
            let center = if cols > 1 {
                ((x as f64) / ((cols - 1) as f64) * max_center).round() as isize
            } else {
                0
            };
            let start = center - (half_fft as isize);

            for k in 0..fft_size {
                let idx = start + (k as isize);
                let sample = if idx >= 0 && (idx as usize) < frames {
                    mono[idx as usize]
                } else {
                    0.0
                };
                re[k] = sample * win[k];
                im[k] = 0.0;
            }
            fft_radix2(&mut re, &mut im);

            for y in 0..rows {
                // Bottom row (y = rows - 1) = DC (0 Hz); top row (y = 0) = Nyquist (sr / 2)
                let freq_frac = if rows > 1 {
                    1.0 - (y as f64) / ((rows - 1) as f64)
                } else {
                    0.0
                };
                let bin_f = freq_frac * ((num_bins - 1) as f64);
                let b0 = (bin_f.floor() as usize).min(num_bins - 1);
                let b1 = (b0 + 1).min(num_bins - 1);
                let frac = bin_f - (b0 as f64);

                let mag0 = (re[b0] * re[b0] + im[b0] * im[b0]).sqrt();
                let mag1 = (re[b1] * re[b1] + im[b1] * im[b1]).sqrt();
                let mag = mag0 + (mag1 - mag0) * frac;

                // Normalize single-sided amplitude (2.0 / win_sum for AC bins)
                let amp = (2.0 * mag) / win_sum;
                let db = if amp > 1e-12 {
                    20.0 * amp.log10()
                } else {
                    -240.0
                };
                let norm = (db - (self.z_top_db - self.z_range_db)) / self.z_range_db;
                let color = color_map(norm, self.monochrome, self.light_bg);

                let px_x = pad_left + x;
                let px_y = pad_top + y;
                let off = (px_y * img_w + px_x) * 3;
                rgb[off..off + 3].copy_from_slice(&color);
            }
        }

        // Draw crisp axes border + ticks + colorbar legend in non-raw mode
        if !self.raw && !self.suppress_axes {
            let set_px = |buf: &mut [u8], px: usize, py: usize, c: [u8; 3]| {
                if px < img_w && py < img_h {
                    let o = (py * img_w + px) * 3;
                    buf[o..o + 3].copy_from_slice(&c);
                }
            };

            // Border around spectrogram area
            let x0 = pad_left.saturating_sub(1);
            let x1 = pad_left + cols;
            let y0 = pad_top.saturating_sub(1);
            let y1 = pad_top + rows;
            for x in x0..=x1 {
                set_px(&mut rgb, x, y0, fg);
                set_px(&mut rgb, x, y1, fg);
            }
            for y in y0..=y1 {
                set_px(&mut rgb, x0, y, fg);
                set_px(&mut rgb, x1, y, fg);
            }

            // 8 horizontal frequency ticks on left axis & 8 vertical time ticks on bottom axis
            for t in 0..=8 {
                let ty = pad_top + (rows.saturating_sub(1) * t) / 8;
                for dx in 1..=5 {
                    set_px(&mut rgb, x0.saturating_sub(dx), ty, fg);
                }
                let tx = pad_left + (cols.saturating_sub(1) * t) / 8;
                for dy in 1..=5 {
                    set_px(&mut rgb, tx, y1 + dy, fg);
                }
            }

            // Right-hand dB colorbar (14 px wide)
            let bar_x0 = pad_left + cols + 14;
            let bar_w = 14_usize;
            for y in 0..rows {
                let norm = if rows > 1 {
                    1.0 - (y as f64) / ((rows - 1) as f64)
                } else {
                    1.0
                };
                let c = color_map(norm, self.monochrome, self.light_bg);
                for dx in 0..bar_w {
                    set_px(&mut rgb, bar_x0 + dx, pad_top + y, c);
                }
            }
        }

        encode_png_rgb(img_w as u32, img_h as u32, &rgb)
    }
}

impl Effect for SpectrogramEffect {
    fn name(&self) -> &'static str {
        "spectrogram"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let png_bytes = self.render_png(input)?;
        write_atomic_with(&self.output_path, |tmp_path| {
            std::fs::write(tmp_path, &png_bytes)?;
            Ok(())
        })?;
        Ok(input.clone())
    }
}
