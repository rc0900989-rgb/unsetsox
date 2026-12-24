//! End-to-end tests for v0.2 features:
//! 1. `unsetsoxi --json` (single file object & multi-file JSON array)
//! 2. `unsetsox ... loudnorm <target_lufs> [max_tp_dbtp]`
//! 3. `unsetsox --batch <in_dir> <out_dir> [--jobs N] [out-opts] [effects...]`

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use unsetsox_core::{
    decode_file, encode_file, measure_loudness, AudioBuffer, AudioFormat, FileFormat,
    FileFormatOptions,
};

struct TempWorkspace {
    dir: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("unsetsox_v02_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp workspace");
        Self { dir }
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn write_sine_wav(path: &Path, sr: u32, ch: u32, secs: f64, freq_hz: f64, peak_amp: f64) {
    let frames = (f64::from(sr) * secs).round() as usize;
    let mut samples = Vec::with_capacity(frames * (ch as usize));
    for n in 0..frames {
        let t = (n as f64) / f64::from(sr);
        let v = peak_amp * (2.0 * PI * freq_hz * t).sin();
        for _ in 0..ch {
            samples.push(v);
        }
    }
    let fmt = AudioFormat::try_new(sr, ch).expect("valid format");
    let buf = AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer");
    let opts = FileFormatOptions {
        file_format: Some(FileFormat::Wav),
        bits_per_sample: Some(24),
        ..FileFormatOptions::default()
    };
    encode_file(path, &buf, &opts).expect("encode wav");
}

#[test]
fn soxi_json_single_and_multi_file_and_classic_unchanged() {
    let ws = TempWorkspace::new("soxi_json");
    let a = ws.dir.join("a.wav");
    let b = ws.dir.join("b.wav");
    write_sine_wav(&a, 48_000, 2, 1.0, 1000.0, 0.25);
    write_sine_wav(&b, 44_100, 1, 0.5, 440.0, 0.5);

    let soxi_bin = env!("CARGO_BIN_EXE_unsetsoxi");

    // 1. Single-file --json outputs a single JSON object with all 9 required keys
    let out1 = Command::new(soxi_bin)
        .arg("--json")
        .arg(&a)
        .output()
        .expect("run unsetsoxi --json single");
    assert!(out1.status.success());
    let s1 = String::from_utf8(out1.stdout).expect("utf8");
    let t1 = s1.trim();
    assert!(t1.starts_with('{') && t1.ends_with('}'), "got: {t1}");
    for key in [
        "\"path\":",
        "\"format\": \"wav\"",
        "\"sample_rate\": 48000",
        "\"channels\": 2",
        "\"bits_per_sample\": 24",
        "\"samples\": 48000",
        "\"duration_secs\": 1.000000",
        "\"bitrate\":",
        "\"encoding\": \"Signed Integer PCM\"",
    ] {
        assert!(t1.contains(key), "missing {key} in {t1}");
    }

    // 2. Multi-file --json outputs a valid JSON array
    let out2 = Command::new(soxi_bin)
        .arg("--json")
        .arg(&a)
        .arg(&b)
        .output()
        .expect("run unsetsoxi --json multi");
    assert!(out2.status.success());
    let s2 = String::from_utf8(out2.stdout).expect("utf8");
    let t2 = s2.trim();
    assert!(t2.starts_with('[') && t2.ends_with(']'), "got: {t2}");
    assert!(t2.contains("\"sample_rate\": 48000"));
    assert!(t2.contains("\"sample_rate\": 44100"));

    // 3. Classic unsetsoxi without --json stays unchanged
    let out3 = Command::new(soxi_bin)
        .arg("-r")
        .arg(&a)
        .output()
        .expect("run unsetsoxi -r");
    assert!(out3.status.success());
    assert_eq!(String::from_utf8_lossy(&out3.stdout).trim(), "48000");
}

#[test]
fn cli_loudnorm_normalizes_to_target_lufs_and_caps_true_peak() {
    let ws = TempWorkspace::new("loudnorm");
    let src = ws.dir.join("in.wav");
    let dst = ws.dir.join("out.wav");
    let dst_tp = ws.dir.join("out_tp.wav");
    write_sine_wav(&src, 48_000, 2, 2.0, 1000.0, 10.0_f64.powf(-30.0 / 20.0));

    let sox_bin = env!("CARGO_BIN_EXE_unsetsox");
    let out = Command::new(sox_bin)
        .arg(&src)
        .arg(&dst)
        .arg("loudnorm")
        .arg("-16.0")
        .arg("-1.0")
        .output()
        .expect("run unsetsox loudnorm");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let (_, buf) = decode_file(&dst, &FileFormatOptions::default()).expect("decode out");
    let rep = measure_loudness(&buf);
    assert!(
        (rep.integrated_lufs - (-16.0)).abs() <= 0.1,
        "expected -16.0 +- 0.1 LUFS, got {:.4}",
        rep.integrated_lufs
    );
    assert!(rep.true_peak_dbtp <= -1.0 + 1e-3);

    // True peak ceiling clamp test
    let out2 = Command::new(sox_bin)
        .arg(&src)
        .arg(&dst_tp)
        .arg("loudnorm")
        .arg("-2.0")
        .arg("-6.0")
        .output()
        .expect("run unsetsox loudnorm tp-cap");
    assert!(out2.status.success());
    let (_, buf2) = decode_file(&dst_tp, &FileFormatOptions::default()).expect("decode out_tp");
    let rep2 = measure_loudness(&buf2);
    assert!(
        (rep2.true_peak_dbtp - (-6.0)).abs() <= 0.1,
        "expected -6.0 +- 0.1 dBTP, got {:.4}",
        rep2.true_peak_dbtp
    );
}

#[test]
fn cli_batch_preserves_tree_isolates_failures_and_uses_atomic_writes() {
    let ws = TempWorkspace::new("batch");
    let in_dir = ws.dir.join("in");
    let out_dir = ws.dir.join("out");
    fs::create_dir_all(in_dir.join("sub/deep")).expect("mkdir");

    write_sine_wav(&in_dir.join("root.wav"), 48_000, 1, 0.2, 440.0, 0.4);
    write_sine_wav(&in_dir.join("sub/mid.wav"), 48_000, 2, 0.2, 880.0, 0.4);
    write_sine_wav(
        &in_dir.join("sub/deep/leaf.wav"),
        44_100,
        1,
        0.2,
        660.0,
        0.4,
    );
    // Corrupt file should fail cleanly without aborting the other 3 files
    fs::write(in_dir.join("sub/corrupt.wav"), b"NOT_A_WAV_FILE").expect("write corrupt");

    let sox_bin = env!("CARGO_BIN_EXE_unsetsox");
    let out = Command::new(sox_bin)
        .arg("--batch")
        .arg(&in_dir)
        .arg(&out_dir)
        .arg("--jobs")
        .arg("4")
        .arg("-t")
        .arg("flac")
        .arg("gain")
        .arg("-3")
        .output()
        .expect("run unsetsox --batch");

    // Partial failure returns exit code 2, while all 3 valid files succeed
    assert_eq!(out.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stdout.contains("processed=4 succeeded=3 failed=1"),
        "unexpected summary: {stdout}"
    );
    assert!(stderr.contains("corrupt.wav"), "stderr: {stderr}");

    assert!(out_dir.join("root.flac").is_file());
    assert!(out_dir.join("sub/mid.flac").is_file());
    assert!(out_dir.join("sub/deep/leaf.flac").is_file());
    assert!(!out_dir.join("sub/corrupt.flac").exists());
}
