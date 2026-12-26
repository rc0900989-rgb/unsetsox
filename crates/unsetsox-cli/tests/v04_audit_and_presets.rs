//! End-to-end v0.4 CLI integration tests:
//! - `unsetsox audit` (clipping, True Peak, DC offset, silence, LUFS, JSON & `--strict`)
//! - `unsetsox --batch --preset whisper|broadcast|sample`
//! - `unsetsox --batch --skip-existing`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::process::Command;

use unsetsox_core::{
    decode_file, encode_file, inspect_file, measure_loudness, AudioBuffer, AudioFormat, FileFormat,
    FileFormatOptions,
};

fn write_wav(path: &Path, sr: u32, ch: u32, samples: Vec<f64>, bits: u32) {
    let fmt = AudioFormat::try_new(sr, ch).expect("valid format");
    let buf = AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer");
    let opts = FileFormatOptions {
        file_format: Some(FileFormat::Wav),
        bits_per_sample: Some(bits),
        ..Default::default()
    };
    encode_file(path, &buf, &opts).expect("encode wav");
}

fn sine_samples(sr: u32, ch: u32, secs: f64, freq: f64, amp: f64, dc: f64) -> Vec<f64> {
    let frames = (f64::from(sr) * secs).round() as usize;
    let mut out = Vec::with_capacity(frames * (ch as usize));
    for i in 0..frames {
        let v = (amp * (2.0 * PI * freq * (i as f64) / f64::from(sr)).sin() + dc).clamp(-1.0, 1.0);
        for _ in 0..ch {
            out.push(v);
        }
    }
    out
}

#[test]
fn cli_audit_flags_defects_and_outputs_json_with_strict_exit() {
    let tmp = std::env::temp_dir().join(format!("unsetsox_audit_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create tmp");

    write_wav(
        &tmp.join("01_clean.wav"),
        48_000,
        2,
        sine_samples(48_000, 2, 0.5, 1000.0, 0.25, 0.0),
        24,
    );
    write_wav(
        &tmp.join("02_clipped.wav"),
        48_000,
        1,
        sine_samples(48_000, 1, 0.5, 1000.0, 1.25, 0.0),
        16,
    );
    write_wav(
        &tmp.join("03_dc.wav"),
        48_000,
        1,
        sine_samples(48_000, 1, 0.5, 1000.0, 0.2, 0.06),
        16,
    );
    write_wav(
        &tmp.join("04_silent.wav"),
        48_000,
        1,
        vec![0.0; 24_000],
        16,
    );

    let exe = env!("CARGO_BIN_EXE_unsetsox");
    let out = Command::new(exe)
        .args(["audit", tmp.to_str().unwrap(), "--json", "--strict"])
        .output()
        .expect("run audit");

    // --strict must return non-zero (exit code 2) when defects exist
    assert_eq!(out.status.code(), Some(2));

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"total\": 4"));
    assert!(stdout.contains("\"passed\": 1"));
    assert!(stdout.contains("\"flagged\": 3"));
    assert!(stdout.contains("\"clipped\""));
    assert!(stdout.contains("\"true_peak_exceeded\""));
    assert!(stdout.contains("\"dc_offset\""));
    assert!(stdout.contains("\"silent\""));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_batch_presets_and_skip_existing() {
    let tmp = std::env::temp_dir().join(format!("unsetsox_presets_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let in_dir = tmp.join("in");
    let whisper_dir = tmp.join("whisper");
    let broadcast_dir = tmp.join("broadcast");
    let sample_dir = tmp.join("sample");
    fs::create_dir_all(&in_dir).expect("create in_dir");

    // 48kHz stereo input with leading/trailing silence + slight DC offset
    let mut padded = vec![0.0; 48_000 * 2 / 4]; // 0.25s silence
    padded.extend(sine_samples(48_000, 2, 1.0, 440.0, 0.2, 0.02));
    padded.extend(vec![0.0; 48_000 * 2 / 4]); // 0.25s silence
    write_wav(&in_dir.join("clip.wav"), 48_000, 2, padded, 24);

    let exe = env!("CARGO_BIN_EXE_unsetsox");

    // 1. --preset whisper -> 16 kHz mono 16-bit WAV
    let st_w = Command::new(exe)
        .args([
            "--batch",
            in_dir.to_str().unwrap(),
            whisper_dir.to_str().unwrap(),
            "--preset",
            "whisper",
        ])
        .status()
        .expect("run whisper preset");
    assert!(st_w.success());
    let w_meta = inspect_file(&whisper_dir.join("clip.wav"), &FileFormatOptions::default())
        .expect("inspect whisper");
    assert_eq!(w_meta.sample_rate, 16_000);
    assert_eq!(w_meta.channels, 1);
    assert_eq!(w_meta.bits_per_sample, 16);

    // 2. --preset broadcast -> 48 kHz 24-bit, normalized to ~-14 LUFS and <= -1 dBTP
    let st_b = Command::new(exe)
        .args([
            "--batch",
            in_dir.to_str().unwrap(),
            broadcast_dir.to_str().unwrap(),
            "--preset=broadcast",
        ])
        .status()
        .expect("run broadcast preset");
    assert!(st_b.success());
    let (b_meta, b_buf) =
        decode_file(&broadcast_dir.join("clip.wav"), &FileFormatOptions::default())
            .expect("decode broadcast");
    assert_eq!(b_meta.sample_rate, 48_000);
    assert_eq!(b_meta.bits_per_sample, 24);
    let b_loud = measure_loudness(&b_buf);
    assert!((b_loud.integrated_lufs - (-14.0)).abs() < 0.3);
    assert!(b_loud.true_peak_dbtp <= -0.95);

    // 3. --preset sample -> 48 kHz 24-bit WAV, silence trimmed (< 1.2s vs original 1.5s)
    let st_s = Command::new(exe)
        .args([
            "--batch",
            in_dir.to_str().unwrap(),
            sample_dir.to_str().unwrap(),
            "--preset",
            "sample",
        ])
        .status()
        .expect("run sample preset");
    assert!(st_s.success());
    let s_meta = inspect_file(&sample_dir.join("clip.wav"), &FileFormatOptions::default())
        .expect("inspect sample");
    assert_eq!(s_meta.sample_rate, 48_000);
    assert_eq!(s_meta.bits_per_sample, 24);
    let s_frames = s_meta.total_frames.expect("sample frames");
    assert!(
        s_frames < 55_000,
        "expected leading/trailing silence trimmed, got {s_frames} frames"
    );

    // 4. --skip-existing must skip already-written clip.wav without touching it
    let sentinel = b"SENTINEL_KEEP_ME";
    fs::write(whisper_dir.join("clip.wav"), sentinel).expect("write sentinel");
    let out_skip = Command::new(exe)
        .args([
            "--batch",
            in_dir.to_str().unwrap(),
            whisper_dir.to_str().unwrap(),
            "--preset",
            "whisper",
            "--skip-existing",
        ])
        .output()
        .expect("run skip-existing");
    assert!(out_skip.status.success());
    let skip_stdout = String::from_utf8_lossy(&out_skip.stdout);
    assert!(
        skip_stdout.contains("skipped=1"),
        "expected skipped=1 in stdout, got: {skip_stdout}"
    );
    assert_eq!(
        fs::read(whisper_dir.join("clip.wav")).expect("read sentinel"),
        sentinel
    );

    let _ = fs::remove_dir_all(&tmp);
}
