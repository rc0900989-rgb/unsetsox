#![forbid(unsafe_code)]

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use unsetsox_core::{encode_file, AudioBuffer, AudioFormat, FileFormatOptions};

static CLI_SEQ: AtomicU64 = AtomicU64::new(0);

struct CliTempDir(PathBuf);

impl CliTempDir {
    fn new(tag: &str) -> Self {
        let id = CLI_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("unsetsox_cli_fi_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create cli temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn leftover_temps(&self) -> Vec<String> {
        fs::read_dir(&self.0)
            .expect("read dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".unsetsox-tmp-"))
            .collect()
    }
}

impl Drop for CliTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_test_wav(path: &Path, frames: usize) {
    let fmt = AudioFormat::try_new(48_000, 2).expect("valid format");
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = (i as f64) / 48_000.0;
        let v = 0.4 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
        samples.push(v);
        samples.push(-v);
    }
    let buf = AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer");
    encode_file(
        path,
        &buf,
        &FileFormatOptions {
            bits_per_sample: Some(16),
            ..FileFormatOptions::default()
        },
    )
    .expect("write test wav");
}

#[test]
fn cli_epipe_broken_stdout_pipe_zero_panic() {
    let dir = CliTempDir::new("epipe");
    let src = dir.path().join("in.wav");
    // 2 seconds of stereo 48kHz (~384 KB WAV) — larger than OS pipe buffer
    make_test_wav(&src, 96_000);

    let bin = env!("CARGO_BIN_EXE_unsetsox");
    let mut child = Command::new(bin)
        .arg(&src)
        .arg("-t")
        .arg("wav")
        .arg("-")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unsetsox");

    let mut stdout = child.stdout.take().expect("stdout pipe");
    let mut head = [0u8; 32];
    let _ = stdout.read_exact(&mut head);
    // Deliberately sever the pipe while unsetsox is writing
    drop(stdout);

    let output = child.wait_with_output().expect("wait unsetsox");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "unsetsox panicked on EPIPE: {stderr}"
    );
    assert!(
        dir.leftover_temps().is_empty(),
        "leftover temps after EPIPE: {:?}",
        dir.leftover_temps()
    );
}

#[test]
fn cli_soxi_epipe_broken_stdout_pipe_zero_panic() {
    let dir = CliTempDir::new("soxi_epipe");
    let src = dir.path().join("in.wav");
    make_test_wav(&src, 4800);

    let bin = env!("CARGO_BIN_EXE_unsetsoxi");
    let mut cmd = Command::new(bin);
    // Repeat input many times to produce >64 KiB of stdout so pipe write triggers EPIPE
    for _ in 0..400 {
        cmd.arg(&src);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unsetsoxi");

    let stdout = child.stdout.take().expect("stdout pipe");
    drop(stdout);

    let output = child.wait_with_output().expect("wait unsetsoxi");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "unsetsoxi panicked on EPIPE: {stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn cli_real_linux_dev_full_enospc_zero_panic() {
    let dir = CliTempDir::new("dev_full");
    let src = dir.path().join("in.wav");
    make_test_wav(&src, 4800);

    let bin = env!("CARGO_BIN_EXE_unsetsox");
    let output = Command::new(bin)
        .arg(&src)
        .arg("-t")
        .arg("wav")
        .arg("/dev/full")
        .output()
        .expect("run unsetsox -> /dev/full");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "expected exit 2 on /dev/full ENOSPC, got {:?} ({stderr})",
        output.status.code()
    );
    assert!(
        !stderr.contains("panicked at"),
        "unsetsox panicked on /dev/full ENOSPC: {stderr}"
    );
}

#[test]
fn cli_corrupt_input_preserves_existing_output_and_leaves_zero_dirty_files() {
    let dir = CliTempDir::new("atomic_preserve");
    let bad = dir.path().join("corrupt.wav");
    fs::write(&bad, b"RIFF\x10\x00\x00\x00WAVEfmt \x00\x00\x00\x00").expect("write bad wav");

    let existing_dest = dir.path().join("existing.wav");
    let sentinel = b"EXISTING_VALID_OUTPUT_MUST_NOT_BE_TOUCHED";
    fs::write(&existing_dest, sentinel).expect("write sentinel");

    let fresh_dest = dir.path().join("fresh_should_not_exist.wav");

    let bin = env!("CARGO_BIN_EXE_unsetsox");

    let out1 = Command::new(bin)
        .arg(&bad)
        .arg(&existing_dest)
        .output()
        .expect("run unsetsox on corrupt input -> existing");
    assert_eq!(out1.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&out1.stderr).contains("panicked at"));
    assert_eq!(fs::read(&existing_dest).expect("read sentinel"), sentinel);

    let out2 = Command::new(bin)
        .arg(&bad)
        .arg(&fresh_dest)
        .output()
        .expect("run unsetsox on corrupt input -> fresh");
    assert_eq!(out2.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&out2.stderr).contains("panicked at"));
    assert!(!fresh_dest.exists());
    assert!(dir.leftover_temps().is_empty());
}

#[test]
fn cli_stdin_pipe_and_soxi_flags_end_to_end() {
    let dir = CliTempDir::new("pipe_and_soxi");
    let src = dir.path().join("in.wav");
    make_test_wav(&src, 4800);
    let wav_bytes = fs::read(&src).expect("read wav");

    let sox_bin = env!("CARGO_BIN_EXE_unsetsox");
    let out_flac = dir.path().join("out.flac");

    // Pipe stdin -> atomic FLAC file
    let mut child = Command::new(sox_bin)
        .args(["-t", "wav", "-"])
        .arg(&out_flac)
        .args(["gain", "-3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unsetsox stdin");

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&wav_bytes).expect("write stdin");
    }
    let res = child.wait_with_output().expect("wait");
    assert!(
        res.status.success(),
        "stdin->flac failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_flac.exists());
    assert!(dir.leftover_temps().is_empty());

    // Null output (-n) + help
    let help = Command::new(sox_bin).arg("--help").output().expect("help");
    assert!(help.status.success());
    let null_out = Command::new(sox_bin)
        .arg(&src)
        .arg("-n")
        .arg("stats")
        .output()
        .expect("null out");
    assert!(null_out.status.success());

    // Exercise unsetsoxi flags
    let soxi_bin = env!("CARGO_BIN_EXE_unsetsoxi");
    for flag in [
        "-t", "-r", "-c", "-s", "-d", "-D", "-b", "-B", "-p", "-e", "-a",
    ] {
        let out = Command::new(soxi_bin)
            .arg(flag)
            .arg(&out_flac)
            .output()
            .expect("run unsetsoxi flag");
        assert!(
            out.status.success(),
            "unsetsoxi {flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Multi-file summary + Total Duration
    let multi = Command::new(soxi_bin)
        .arg(&src)
        .arg(&out_flac)
        .output()
        .expect("multi-file unsetsoxi");
    assert!(multi.status.success());
    let stdout = String::from_utf8_lossy(&multi.stdout);
    assert!(stdout.contains("Total Duration of 2 files"));
}
