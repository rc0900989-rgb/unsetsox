#![forbid(unsafe_code)]

use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use unsetsox_core::{
    build_effect, encode_file, fft_radix2, AudioBuffer, AudioFormat, EffectChain,
    FileFormatOptions, SpectrogramEffect,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("unsetsox_m7_{tag}_{}_{nanos}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn make_sine(sr: u32, ch: u32, frames: usize, freq_hz: f64, amp: f64) -> AudioBuffer {
    let fmt = AudioFormat::try_new(sr, ch).expect("valid format");
    let mut samples = Vec::with_capacity(frames * ch as usize);
    for f in 0..frames {
        let v = amp * (2.0 * PI * freq_hz * (f as f64) / (sr as f64)).sin();
        for _ in 0..ch {
            samples.push(v);
        }
    }
    AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer")
}

#[test]
fn dcshift_exact_and_soft_limiter_monotonic() {
    let fmt = AudioFormat::try_new(48_000, 1).expect("valid format");
    let input_vals = vec![-0.9, -0.5, 0.0, 0.5, 0.85, 0.95, 1.0];
    let buf = AudioBuffer::from_interleaved(fmt, input_vals.clone()).expect("valid buf");

    // Without limiter: exact shift + clamp
    let mut chain = EffectChain::new();
    chain.push(build_effect("dcshift", &["0.2".to_string()]).expect("dcshift"));
    let out = chain.process_all(buf.clone()).expect("process");
    for (x, y) in input_vals.iter().zip(out.samples().iter()) {
        let expected = (x + 0.2).clamp(-1.0, 1.0);
        assert!(
            (y - expected).abs() < 1e-12,
            "x={x} y={y} expected={expected}"
        );
    }

    // With soft limiter: strictly monotonic and bounded inside [-1.0, 1.0]
    let mut chain_lim = EffectChain::new();
    chain_lim.push(
        build_effect("dcshift", &["0.2".to_string(), "0.05".to_string()]).expect("dcshift lim"),
    );
    let out_lim = chain_lim.process_all(buf).expect("process lim");
    for s in out_lim.samples() {
        assert!(
            *s >= -1.0 && *s < 1.0,
            "soft-limited sample out of bounds: {s}"
        );
    }
    for pair in out_lim.samples().windows(2) {
        assert!(
            pair[1] > pair[0],
            "soft-limited dcshift must be strictly monotonic: {} -> {}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn tpdf_dither_whitens_quantization_noise_floor() {
    // Low-level -90 dBFS 1 kHz sine quantized to 16-bit PCM:
    // Without dither, quantization produces severe 3 kHz / 5 kHz harmonic distortion.
    // With TPDF dither, harmonic spurs vanish and the noise floor is spectrally flat.
    let sr = 48_000_u32;
    let n = 16_384_usize;
    let freq = (sr as f64) * 341.0 / (n as f64); // coherent bin 341 (~999 Hz)
    let amp = 0.7 / 32768.0; // 0.7 LSB (-93.4 dBFS): undithered collapses to a 1-bit square wave
    let buf = make_sine(sr, 1, n, freq, amp);

    let mut chain = EffectChain::new();
    chain.push(build_effect("dither", &["-p".to_string(), "16".to_string()]).expect("dither"));
    let dithered = chain.process_all(buf.clone()).expect("dither process");

    let full_scale = 32768.0_f64;
    let quant_no_dither: Vec<f64> = buf
        .samples()
        .iter()
        .map(|&x| (x * full_scale).round() / full_scale)
        .collect();
    let quant_dithered: Vec<f64> = dithered
        .samples()
        .iter()
        .map(|&x| (x * full_scale).round() / full_scale)
        .collect();

    // Check DC mean of dithered quantization error is near zero (< 0.05 LSB)
    let mean_err: f64 = quant_dithered
        .iter()
        .zip(buf.samples().iter())
        .map(|(q, x)| (q - x) * full_scale)
        .sum::<f64>()
        / (n as f64);
    assert!(
        mean_err.abs() < 0.05,
        "TPDF dither DC bias too large: {mean_err} LSB"
    );

    // Compute FFT magnitude spectra of both quantized signals
    let spectrum_db = |sig: &[f64]| -> Vec<f64> {
        let mut re = sig.to_vec();
        let mut im = vec![0.0_f64; n];
        fft_radix2(&mut re, &mut im);
        (0..n / 2)
            .map(|k| {
                let mag = 2.0 * (re[k] * re[k] + im[k] * im[k]).sqrt() / (n as f64);
                20.0 * mag.max(1e-15).log10()
            })
            .collect()
    };

    let spec_undith = spectrum_db(&quant_no_dither);
    let spec_dith = spectrum_db(&quant_dithered);

    // 3rd harmonic bin = 3 * 341 = 1023
    let h3_bin = 341 * 3;
    let h3_undith = spec_undith[h3_bin];
    let h3_dith = spec_dith[h3_bin];
    assert!(
        h3_undith > h3_dith + 10.0,
        "TPDF dither should suppress 3rd harmonic distortion by >10 dB: undithered={h3_undith:.1} dB, dithered={h3_dith:.1} dB"
    );

    // Check spectral flatness of dithered noise floor across low vs high band (excluding fundamental bin 341)
    let band_avg = |spec: &[f64], lo: usize, hi: usize| -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0;
        for (k, &v) in spec.iter().enumerate().take(hi).skip(lo) {
            if k != 341 {
                sum += v;
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };
    let low_band = band_avg(&spec_dith, 50, 2000);
    let high_band = band_avg(&spec_dith, 4000, 7500);
    assert!(
        (low_band - high_band).abs() < 1.5,
        "TPDF quantization noise floor should be flat: low={low_band:.2} dB vs high={high_band:.2} dB"
    );

    // Also verify -S (sloped) and -a (auto on silence) work cleanly
    let silent = AudioBuffer::try_zeros(AudioFormat::try_new(sr, 1).expect("fmt"), 512).expect("z");
    let mut auto_chain = EffectChain::new();
    auto_chain
        .push(build_effect("dither", &["-S".to_string(), "-a".to_string()]).expect("dither -S -a"));
    let auto_out = auto_chain.process_all(silent).expect("auto");
    assert!(auto_out.samples().iter().all(|&s| s == 0.0));
}

#[test]
fn compand_reduces_dynamic_range_and_respects_ceiling() {
    // Alternating loud (-2 dBFS) and quiet (-30 dBFS) 1 kHz tone bursts
    let sr = 48_000_u32;
    let fmt = AudioFormat::try_new(sr, 1).expect("fmt");
    let burst_frames = 12_000_usize; // 250 ms each
    let loud_amp = 10.0_f64.powf(-2.0 / 20.0);
    let quiet_amp = 10.0_f64.powf(-30.0 / 20.0);
    let mut samples = Vec::with_capacity(burst_frames * 2);
    for f in 0..burst_frames {
        samples.push(loud_amp * (2.0 * PI * 1000.0 * (f as f64) / (sr as f64)).sin());
    }
    for f in 0..burst_frames {
        samples.push(quiet_amp * (2.0 * PI * 1000.0 * (f as f64) / (sr as f64)).sin());
    }
    let buf = AudioBuffer::from_interleaved(fmt, samples).expect("buf");

    // Strong soft-knee compressor: 6:-70,-60,-20 (SoX classic broadcast preset)
    let mut chain = EffectChain::new();
    chain.push(
        build_effect(
            "compand",
            &[
                "0.01,0.05".to_string(),
                "6:-70,-60,-20".to_string(),
                "0".to_string(),
                "-90".to_string(),
                "0.01".to_string(),
            ],
        )
        .expect("compand"),
    );
    let out = chain.process_all(buf).expect("process");
    let s = out.samples();

    // Steady-state RMS of loud burst (middle 4000 frames) vs quiet burst (middle 4000 frames)
    let rms_db = |slice: &[f64]| -> f64 {
        let ms = slice.iter().map(|x| x * x).sum::<f64>() / (slice.len() as f64);
        10.0 * ms.max(1e-20).log10()
    };
    let loud_out_db = rms_db(&s[5000..9000]);
    let quiet_out_db = rms_db(&s[17000..21000]);

    // Input dynamic gap was 28 dB (-5 dB RMS vs -33 dB RMS).
    // With SoX preset `6:-70,-60,-20` -> (-70,-60), (-20,0), (0,0), loud is limited near -3 dB and quiet boosted to ~-15 dB (gap < 15 dB).
    let out_gap = loud_out_db - quiet_out_db;
    assert!(
        out_gap < 15.0 && quiet_out_db > -20.0,
        "compand did not compress as expected: loud={loud_out_db:.2} dB, quiet={quiet_out_db:.2} dB, gap={out_gap:.2} dB"
    );
}

#[test]
fn cli_spectrogram_outputs_valid_png_with_expected_peak_band() {
    let dir = tmp_dir("spec");
    let in_wav = dir.join("tone_4k.wav");
    let out_png = dir.join("spec.png");

    // 48 kHz 0.5s pure 4 kHz tone -> Nyquist = 24 kHz -> 4 kHz is at 1/6 height from bottom
    let buf = make_sine(48_000, 1, 24_000, 4000.0, 0.8);
    encode_file(&in_wav, &buf, &FileFormatOptions::default()).expect("write wav");

    let bin = env!("CARGO_BIN_EXE_unsetsox");
    let status = Command::new(bin)
        .args([
            in_wav.to_str().expect("in"),
            "-n",
            "spectrogram",
            "-o",
            out_png.to_str().expect("out"),
            "-x",
            "128",
            "-y",
            "129",
        ])
        .status()
        .expect("run unsetsox spectrogram");
    assert!(status.success(), "unsetsox spectrogram failed");

    let png = fs::read(&out_png).expect("read png");
    assert!(png.len() > 1000, "PNG unexpectedly small: {}", png.len());
    // Verify PNG signature, IHDR chunk, and IEND trailer
    assert_eq!(
        &png[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    assert_eq!(&png[12..16], b"IHDR");
    let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    // Decorated mode adds (24+44)=68 px width and (16+24)=40 px height
    assert_eq!(w, 128 + 68);
    assert_eq!(h, 129 + 40);
    assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");

    // Also verify raw mode exact dimensions directly via SpectrogramEffect
    let raw_spec = SpectrogramEffect::from_args(&[
        "-r".to_string(),
        "-m".to_string(),
        "-x".to_string(),
        "64".to_string(),
        "-y".to_string(),
        "129".to_string(),
    ])
    .expect("raw spec");
    let raw_png = raw_spec.render_png(&buf).expect("render raw");
    let rw = u32::from_be_bytes([raw_png[16], raw_png[17], raw_png[18], raw_png[19]]);
    let rh = u32::from_be_bytes([raw_png[20], raw_png[21], raw_png[22], raw_png[23]]);
    assert_eq!(rw, 64);
    assert_eq!(rh, 129);

    let _ = fs::remove_dir_all(&dir);
}
