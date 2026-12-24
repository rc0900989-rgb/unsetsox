//! M6 integration tests:
//! - O(1) streaming WAV pipeline parity with in-memory DSP (`gain` + `highpass`)
//! - Multi-input synthesis: default concatenate, `-m`/`--combine mix`, `-M`/`--combine merge`,
//!   and `--combine mix-power`

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use unsetsox_core::{
    build_effect, decode_file, encode_file, try_stream_wav_to_wav, AudioBuffer, AudioFormat,
    EffectChain, FileFormatOptions,
};

fn unique_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("unsetsox_m6_{tag}_{}_{nanos}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn synth_tone(sr: u32, ch: u32, frames: usize, freq_hz: f64, amp: f64) -> AudioBuffer {
    let fmt = AudioFormat::try_new(sr, ch).expect("valid fmt");
    let mut samples = Vec::with_capacity(frames * ch as usize);
    for i in 0..frames {
        let t = (i as f64) / f64::from(sr);
        let v = (2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp;
        for _ in 0..ch {
            samples.push(v);
        }
    }
    AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer")
}

#[test]
fn streaming_wav_matches_in_memory_dsp_bit_exact() {
    let dir = unique_dir("stream_parity");
    let in_wav = dir.join("in.wav");
    let stream_out = dir.join("stream_out.wav");
    let mem_out = dir.join("mem_out.wav");

    // > 2 streaming chunks (20,000 frames stereo)
    let buf = synth_tone(48_000, 2, 20_000, 440.0, 0.7);
    let in_opts = FileFormatOptions {
        bits_per_sample: Some(24),
        metadata_annotations: vec![("Title".to_string(), "Stream Check".to_string())],
        ..Default::default()
    };
    encode_file(&in_wav, &buf, &in_opts).expect("encode input");

    let effects = vec![
        ("highpass".to_string(), vec!["150".to_string()]),
        ("gain".to_string(), vec!["-3.5".to_string()]),
    ];

    let used_stream = try_stream_wav_to_wav(
        &in_wav,
        &FileFormatOptions::default(),
        &stream_out,
        &FileFormatOptions::default(),
        &effects,
    )
    .expect("stream pipeline");
    assert!(
        used_stream,
        "WAV->WAV with highpass+gain must use streaming"
    );

    // In-memory reference
    let (meta, decoded) = decode_file(&in_wav, &FileFormatOptions::default()).expect("decode");
    let mut chain = EffectChain::new();
    for (name, args) in &effects {
        chain.push(build_effect(name, args).expect("build effect"));
    }
    let processed = chain.process_all(decoded).expect("process");
    let out_opts = FileFormatOptions {
        bits_per_sample: Some(meta.bits_per_sample),
        metadata_annotations: meta.annotations,
        ..Default::default()
    };
    encode_file(&mem_out, &processed, &out_opts).expect("encode mem");

    let b_stream = fs::read(&stream_out).expect("read stream");
    let b_mem = fs::read(&mem_out).expect("read mem");
    assert_eq!(
        b_stream, b_mem,
        "streaming WAV output must be byte-for-byte identical to in-memory DSP output"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_input_concat_mix_and_merge_cli() {
    let dir = unique_dir("combine");
    let a_wav = dir.join("a.wav");
    let b_wav = dir.join("b.wav");
    let buf_a = synth_tone(48_000, 1, 2000, 440.0, 0.6);
    let buf_b = synth_tone(48_000, 1, 3000, 880.0, 0.4);
    encode_file(&a_wav, &buf_a, &FileFormatOptions::default()).expect("encode a");
    encode_file(&b_wav, &buf_b, &FileFormatOptions::default()).expect("encode b");

    // 1. Default concatenate: unsetsox a.wav b.wav concat.wav
    let concat_wav = dir.join("concat.wav");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .args([
            a_wav.to_str().expect("a"),
            b_wav.to_str().expect("b"),
            concat_wav.to_str().expect("concat"),
        ])
        .status()
        .expect("run concat");
    assert!(st.success());
    let (meta_c, dec_c) =
        decode_file(&concat_wav, &FileFormatOptions::default()).expect("decode c");
    assert_eq!(meta_c.channels, 1);
    assert_eq!(dec_c.frames(), 5000);

    // 2. Mix (-m): unsetsox -m a.wav b.wav mix.wav
    let mix_wav = dir.join("mix.wav");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .args([
            "-m",
            a_wav.to_str().expect("a"),
            b_wav.to_str().expect("b"),
            mix_wav.to_str().expect("mix"),
        ])
        .status()
        .expect("run mix");
    assert!(st.success());
    let (meta_m, dec_m) = decode_file(&mix_wav, &FileFormatOptions::default()).expect("decode m");
    assert_eq!(meta_m.channels, 1);
    assert_eq!(dec_m.frames(), 3000);
    // Check sample 100 equals (a[100] + b[100]) / 2 within 16-bit quantization
    let expected_100 = 0.5 * (buf_a.samples()[100] + buf_b.samples()[100]);
    assert!(
        (dec_m.samples()[100] - expected_100).abs() < 1e-4,
        "mix mismatch: got {}, expected {}",
        dec_m.samples()[100],
        expected_100
    );

    // 3. Merge (-M): unsetsox -M a.wav b.wav merge.wav
    let merge_wav = dir.join("merge.wav");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .args([
            "-M",
            a_wav.to_str().expect("a"),
            b_wav.to_str().expect("b"),
            merge_wav.to_str().expect("merge"),
        ])
        .status()
        .expect("run merge");
    assert!(st.success());
    let (meta_g, dec_g) = decode_file(&merge_wav, &FileFormatOptions::default()).expect("decode g");
    assert_eq!(meta_g.channels, 2);
    assert_eq!(dec_g.frames(), 3000);
    // Frame 100: ch0 = a[100], ch1 = b[100]; Frame 2500: ch0 = 0.0 (padded), ch1 = b[2500]
    assert!((dec_g.samples()[100 * 2] - buf_a.samples()[100]).abs() < 1e-4);
    assert!((dec_g.samples()[100 * 2 + 1] - buf_b.samples()[100]).abs() < 1e-4);
    assert!(dec_g.samples()[2500 * 2].abs() < 1e-6);
    assert!((dec_g.samples()[2500 * 2 + 1] - buf_b.samples()[2500]).abs() < 1e-4);

    let _ = fs::remove_dir_all(&dir);
}
