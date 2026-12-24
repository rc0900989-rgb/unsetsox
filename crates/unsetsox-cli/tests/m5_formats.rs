//! M5 integration tests:
//! - Magic-byte format sniffing (wrong/missing extensions)
//! - RF64 (`RF64`/`ds64`) encode, decode, inspect, and stdin pipe round-trip
//! - Lossless metadata round-trip: WAV `LIST/INFO`, FLAC `VORBIS_COMMENT`, AIFF `MARK`/`INST`

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use unsetsox_core::{
    decode_file, encode_file, encode_wav_rf64, inspect_file, sniff_magic_bytes, AudioBuffer,
    AudioFormat, FileFormat, FileFormatOptions,
};

fn unique_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("unsetsox_m5_{tag}_{}_{nanos}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn make_sine_buffer(sr: u32, ch: u32, frames: usize) -> AudioBuffer {
    let fmt = AudioFormat::try_new(sr, ch).expect("valid format");
    let mut samples = Vec::with_capacity(frames * ch as usize);
    for i in 0..frames {
        let t = (i as f64) / f64::from(sr);
        let v = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.5;
        for _ in 0..ch {
            samples.push(v);
        }
    }
    AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer")
}

#[test]
fn magic_byte_sniffing_table() {
    assert_eq!(
        sniff_magic_bytes(b"RIFF\x24\x00\x00\x00WAVE"),
        Some(FileFormat::Wav)
    );
    assert_eq!(
        sniff_magic_bytes(b"RF64\xff\xff\xff\xffWAVE"),
        Some(FileFormat::Wav)
    );
    assert_eq!(
        sniff_magic_bytes(b"fLaC\x00\x00\x00\x22"),
        Some(FileFormat::Flac)
    );
    assert_eq!(
        sniff_magic_bytes(b"FORM\x00\x00\x00\x24AIFF"),
        Some(FileFormat::Aiff)
    );
    assert_eq!(
        sniff_magic_bytes(b"FORM\x00\x00\x00\x24AIFC"),
        Some(FileFormat::Aiff)
    );
    assert_eq!(sniff_magic_bytes(b"OggS\x00\x02"), Some(FileFormat::Ogg));
    assert_eq!(
        sniff_magic_bytes(b"\x00\x00\x00\x18ftypM4A "),
        Some(FileFormat::M4a)
    );
    assert_eq!(sniff_magic_bytes(b"ID3\x04\x00"), Some(FileFormat::Mp3));
    assert_eq!(
        sniff_magic_bytes(&[0xFF, 0xFB, 0x90, 0x64]),
        Some(FileFormat::Mp3)
    );
    assert_eq!(sniff_magic_bytes(b"not-audio-at-all"), None);
}

#[test]
fn wrong_extension_does_not_fool_magic_sniffer() {
    let dir = unique_dir("wrong_ext");
    let buf = make_sine_buffer(44_100, 1, 2048);

    // Real FLAC disguised as .wav
    let real_flac = dir.join("source.flac");
    let fake_wav = dir.join("disguised.wav");
    encode_file(&real_flac, &buf, &FileFormatOptions::default()).expect("encode flac");
    fs::copy(&real_flac, &fake_wav).expect("copy");

    let meta = inspect_file(&fake_wav, &FileFormatOptions::default()).expect("sniff flac");
    assert_eq!(meta.file_format, FileFormat::Flac);
    assert_eq!(meta.total_frames, Some(2048));

    // Real WAV disguised as .mp3 and with no extension at all
    let real_wav = dir.join("source.wav");
    let fake_mp3 = dir.join("disguised.mp3");
    let no_ext = dir.join("mystery_blob");
    encode_file(&real_wav, &buf, &FileFormatOptions::default()).expect("encode wav");
    fs::copy(&real_wav, &fake_mp3).expect("copy");
    fs::copy(&real_wav, &no_ext).expect("copy");

    let meta_mp3 = inspect_file(&fake_mp3, &FileFormatOptions::default()).expect("sniff wav");
    assert_eq!(meta_mp3.file_format, FileFormat::Wav);
    let (_, decoded) = decode_file(&no_ext, &FileFormatOptions::default()).expect("decode no ext");
    assert_eq!(decoded.frames(), 2048);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rf64_encode_decode_and_stdin_pipe_roundtrip() {
    let dir = unique_dir("rf64");
    let buf = make_sine_buffer(48_000, 2, 1024);
    let rf64_path = dir.join("large_header.wav");

    let opts = FileFormatOptions {
        bits_per_sample: Some(24),
        metadata_annotations: vec![
            ("Title".to_string(), "RF64 Master".to_string()),
            ("Artist".to_string(), "UnsetLab".to_string()),
        ],
        ..Default::default()
    };
    encode_wav_rf64(&rf64_path, &buf, &opts).expect("encode rf64");

    let raw_bytes = fs::read(&rf64_path).expect("read rf64");
    assert_eq!(&raw_bytes[0..4], b"RF64");
    assert_eq!(&raw_bytes[8..12], b"WAVE");
    assert_eq!(&raw_bytes[12..16], b"ds64");

    let (meta, decoded) =
        decode_file(&rf64_path, &FileFormatOptions::default()).expect("decode rf64");
    assert_eq!(meta.file_format, FileFormat::Wav);
    assert_eq!(meta.sample_rate, 48_000);
    assert_eq!(meta.channels, 2);
    assert_eq!(meta.bits_per_sample, 24);
    assert_eq!(meta.total_frames, Some(1024));
    assert_eq!(decoded.frames(), 1024);
    assert!(meta
        .annotations
        .iter()
        .any(|(k, v)| k == "Title" && v == "RF64 Master"));

    // Verify stdin pipe accepts RF64 directly without even passing -t wav
    let out_wav = dir.join("from_stdin.wav");
    let mut child = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .arg("-")
        .arg(&out_wav)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unsetsox");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(&raw_bytes)
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "stdin RF64 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let piped_meta = inspect_file(&out_wav, &FileFormatOptions::default()).expect("inspect piped");
    assert_eq!(piped_meta.total_frames, Some(1024));
    assert!(piped_meta
        .annotations
        .iter()
        .any(|(k, v)| k == "Artist" && v == "UnsetLab"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn metadata_roundtrip_wav_flac_and_aiff_loop_points() {
    let dir = unique_dir("meta_rt");
    let buf = make_sine_buffer(44_100, 1, 1024);

    // 1. WAV LIST/INFO round-trip through CLI unsetsox
    let wav_in = dir.join("tagged.wav");
    let wav_out = dir.join("tagged_out.wav");
    let wav_opts = FileFormatOptions {
        bits_per_sample: Some(16),
        metadata_annotations: vec![
            ("Title".to_string(), "Solar Flare".to_string()),
            ("Artist".to_string(), "Quillon Holden".to_string()),
            ("Album".to_string(), "UnsetLab Tests".to_string()),
        ],
        ..Default::default()
    };
    encode_file(&wav_in, &buf, &wav_opts).expect("encode tagged wav");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .arg(&wav_in)
        .arg(&wav_out)
        .status()
        .expect("run unsetsox wav->wav");
    assert!(st.success());
    let wav_meta = inspect_file(&wav_out, &FileFormatOptions::default()).expect("inspect wav_out");
    assert_eq!(wav_meta.annotations, wav_opts.metadata_annotations);

    // 2. Cross-format WAV -> FLAC Vorbis Comments round-trip
    let flac_out = dir.join("tagged_out.flac");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .arg(&wav_in)
        .arg(&flac_out)
        .status()
        .expect("run unsetsox wav->flac");
    assert!(st.success());
    let flac_meta =
        inspect_file(&flac_out, &FileFormatOptions::default()).expect("inspect flac_out");
    assert_eq!(flac_meta.annotations, wav_opts.metadata_annotations);

    // 3. AIFF MARK / INST loop points lossless round-trip
    let aiff_in = dir.join("looped.aiff");
    let aiff_out = dir.join("looped_out.aiff");
    // Minimal valid AIFF MARK chunk (2 markers) + INST chunk (20 bytes per AIFF spec)
    let mark_payload: Vec<u8> = vec![
        0x00, 0x02, // numMarkers = 2
        0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x04, b'L', b'o', b'o', b'p',
        0x00, // id=1, pos=64
        0x00, 0x02, 0x00, 0x00, 0x02, 0x00, 0x03, b'E', b'n', b'd', // id=2, pos=512
    ];
    let inst_payload: Vec<u8> = vec![
        60, 0, 0, 127, 1, 127, 0, 0, // baseNote=60, detune, low/high note/vel, gain
        0x00, 0x01, 0x00, 0x01, 0x00, 0x02, // sustainLoop: Forward, begin=1, end=2
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // releaseLoop: NoLoop
    ];
    let aiff_opts = FileFormatOptions {
        bits_per_sample: Some(16),
        aiff_extra_chunks: vec![
            (*b"MARK", mark_payload.clone()),
            (*b"INST", inst_payload.clone()),
        ],
        ..Default::default()
    };
    encode_file(&aiff_in, &buf, &aiff_opts).expect("encode looped aiff");
    let st = Command::new(env!("CARGO_BIN_EXE_unsetsox"))
        .arg(&aiff_in)
        .arg(&aiff_out)
        .status()
        .expect("run unsetsox aiff->aiff");
    assert!(st.success());
    let aiff_meta =
        inspect_file(&aiff_out, &FileFormatOptions::default()).expect("inspect aiff_out");
    assert_eq!(aiff_meta.aiff_extra_chunks.len(), 2);
    assert_eq!(aiff_meta.aiff_extra_chunks[0], (*b"MARK", mark_payload));
    assert_eq!(aiff_meta.aiff_extra_chunks[1], (*b"INST", inst_payload));

    let _ = fs::remove_dir_all(&dir);
}
