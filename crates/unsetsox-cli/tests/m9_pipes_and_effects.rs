//! End-to-end M9 integration tests:
//! - Unix stdin/stdout piping (`unsetsox -t wav - -t wav - <effects>`)
//! - `reverse`, `vol` (vs `gain` differential check), `speed`, `tempo`, `pitch`

use std::f64::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};

use unsetsox_core::{
    decode_bytes, encode_bytes, inspect_bytes, AudioBuffer, AudioFormat, FileFormat,
    FileFormatOptions,
};

fn make_sine_wav_bytes(sr: u32, ch: u32, secs: f64, freq: f64, amp: f64) -> Vec<u8> {
    let frames = (f64::from(sr) * secs).round() as usize;
    let mut samples = Vec::with_capacity(frames * (ch as usize));
    for i in 0..frames {
        let v = amp * (2.0 * PI * freq * (i as f64) / f64::from(sr)).sin();
        for c in 0..ch {
            // Slight channel asymmetry for stereo tests
            let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
            samples.push(v * sign);
        }
    }
    let fmt = AudioFormat::try_new(sr, ch).expect("valid format");
    let buf = AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer");
    let opts = FileFormatOptions {
        file_format: Some(FileFormat::Wav),
        bits_per_sample: Some(16),
        ..Default::default()
    };
    encode_bytes(&buf, &opts).expect("encode wav bytes")
}

fn run_pipe(stdin_bytes: &[u8], args: &[&str]) -> Vec<u8> {
    let exe = env!("CARGO_BIN_EXE_unsetsox");
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unsetsox");

    {
        let mut stdin = child.stdin.take().expect("open stdin");
        stdin.write_all(stdin_bytes).expect("write stdin");
    }

    let output = child.wait_with_output().expect("wait unsetsox");
    assert!(
        output.status.success(),
        "unsetsox pipe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn pipe_stdin_to_stdout_wav_and_flac() {
    let wav_in = make_sine_wav_bytes(48_000, 2, 0.25, 1000.0, 0.5);

    // 1. WAV -> WAV through `reverse` twice must be bit-exact identical to input samples
    let rev1 = run_pipe(&wav_in, &["-t", "wav", "-", "-t", "wav", "-", "reverse"]);
    let rev2 = run_pipe(&rev1, &["-t", "wav", "-", "-t", "wav", "-", "reverse"]);

    let (_, orig_buf) = decode_bytes(&wav_in, &FileFormatOptions::default()).expect("decode orig");
    let (_, rev1_buf) = decode_bytes(&rev1, &FileFormatOptions::default()).expect("decode rev1");
    let (_, rev2_buf) = decode_bytes(&rev2, &FileFormatOptions::default()).expect("decode rev2");

    assert_eq!(orig_buf.frames(), rev1_buf.frames());
    assert_eq!(orig_buf.samples(), rev2_buf.samples());
    // Ensure rev1 actually reversed sample order
    assert_ne!(orig_buf.samples()[0..2], rev1_buf.samples()[0..2]);

    // 2. WAV -> FLAC through `vol 0.5` on stdin/stdout pipe
    let flac_out = run_pipe(
        &wav_in,
        &["-t", "wav", "-", "-t", "flac", "-", "vol", "0.5"],
    );
    assert_eq!(&flac_out[..4], b"fLaC");
    let flac_meta = inspect_bytes(&flac_out, &FileFormatOptions::default()).expect("inspect flac");
    assert_eq!(flac_meta.file_format, FileFormat::Flac);
    assert_eq!(flac_meta.sample_rate, 48_000);
    assert_eq!(flac_meta.channels, 2);
    assert_eq!(flac_meta.total_frames, Some(12_000));
}

#[test]
fn vol_db_matches_gain_db_bit_exact() {
    let wav_in = make_sine_wav_bytes(48_000, 1, 0.2, 440.0, 0.6);

    let out_vol = run_pipe(
        &wav_in,
        &["-t", "wav", "-", "-t", "wav", "-", "vol", "-6", "dB"],
    );
    let out_gain = run_pipe(&wav_in, &["-t", "wav", "-", "-t", "wav", "-", "gain", "-6"]);
    assert_eq!(out_vol, out_gain);
}

#[test]
fn pipe_speed_tempo_pitch_effects() {
    let wav_in = make_sine_wav_bytes(48_000, 1, 1.0, 440.0, 0.5);

    // speed 2.0 -> half duration
    let speed_out = run_pipe(
        &wav_in,
        &["-t", "wav", "-", "-t", "wav", "-", "speed", "2.0"],
    );
    let speed_meta =
        inspect_bytes(&speed_out, &FileFormatOptions::default()).expect("inspect speed");
    assert_eq!(speed_meta.total_frames, Some(24_000));

    // tempo 2.0 -> half duration
    let tempo_out = run_pipe(
        &wav_in,
        &["-t", "wav", "-", "-t", "wav", "-", "tempo", "2.0"],
    );
    let tempo_meta =
        inspect_bytes(&tempo_out, &FileFormatOptions::default()).expect("inspect tempo");
    assert_eq!(tempo_meta.total_frames, Some(24_000));

    // pitch 1200 -> preserves ~1.0s duration
    let pitch_out = run_pipe(
        &wav_in,
        &["-t", "wav", "-", "-t", "wav", "-", "pitch", "1200"],
    );
    let pitch_meta =
        inspect_bytes(&pitch_out, &FileFormatOptions::default()).expect("inspect pitch");
    let frames = pitch_meta.total_frames.expect("pitch frames");
    assert!((frames as isize - 48_000).abs() <= 4);
}

#[test]
fn output_rate_and_channels_flags_work_for_single_file_and_batch() {
    let wav_in = make_sine_wav_bytes(48_000, 2, 0.25, 440.0, 0.5);
    let tmp = std::env::temp_dir().join(format!(
        "unsetsox_rc_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let in_dir = tmp.join("in");
    let out_dir = tmp.join("out");
    std::fs::create_dir_all(&in_dir).expect("create in_dir");

    let in_file = in_dir.join("stereo48k.wav");
    let single_out = tmp.join("mono16k.wav");
    std::fs::write(&in_file, &wav_in).expect("write input wav");

    let exe = env!("CARGO_BIN_EXE_unsetsox");

    // 1. Single-file WAV -> WAV with output -r 16000 -c 1 (must bypass O(1) pass-through stream and resample/downmix)
    let status = Command::new(exe)
        .args([
            in_file.to_str().unwrap(),
            "-r",
            "16000",
            "-c",
            "1",
            single_out.to_str().unwrap(),
        ])
        .status()
        .expect("run single-file -r/-c");
    assert!(status.success(), "single-file -r/-c failed");

    let single_bytes = std::fs::read(&single_out).expect("read single_out");
    let single_meta =
        inspect_bytes(&single_bytes, &FileFormatOptions::default()).expect("inspect single_out");
    assert_eq!(single_meta.sample_rate, 16_000);
    assert_eq!(single_meta.channels, 1);

    // 2. --batch with -r 22050 -c 1
    let status_batch = Command::new(exe)
        .args([
            "--batch",
            in_dir.to_str().unwrap(),
            out_dir.to_str().unwrap(),
            "-r",
            "22050",
            "-c",
            "1",
        ])
        .status()
        .expect("run batch -r/-c");
    assert!(status_batch.success(), "batch -r/-c failed");

    let batch_out = out_dir.join("stereo48k.wav");
    let batch_bytes = std::fs::read(&batch_out).expect("read batch_out");
    let batch_meta =
        inspect_bytes(&batch_bytes, &FileFormatOptions::default()).expect("inspect batch_out");
    assert_eq!(batch_meta.sample_rate, 22_050);
    assert_eq!(batch_meta.channels, 1);

    let _ = std::fs::remove_dir_all(&tmp);
}
