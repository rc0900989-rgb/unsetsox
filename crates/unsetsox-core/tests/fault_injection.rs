#![forbid(unsafe_code)]

use std::fs;
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use unsetsox_core::{
    build_effect, decode_file, encode_file, inspect_file, write_atomic_with, AudioBuffer,
    AudioFormat, CoreError, EffectChain, Encoding, Endianness, FileFormat, FileFormatOptions,
};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        let id = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("unsetsox_fi_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create test dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn temp_files(&self) -> Vec<String> {
        fs::read_dir(&self.0)
            .expect("read test dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".unsetsox-tmp-"))
            .collect()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn synth_sine(sample_rate: u32, channels: u32, frames: usize) -> AudioBuffer {
    let fmt = AudioFormat::try_new(sample_rate, channels).expect("valid format");
    let mut samples = Vec::with_capacity(frames * channels as usize);
    for i in 0..frames {
        let t = (i as f64) / f64::from(sample_rate);
        let v = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
        for ch in 0..channels {
            let phase = if ch % 2 == 0 { v } else { -v * 0.8 };
            samples.push(phase);
        }
    }
    AudioBuffer::from_interleaved(fmt, samples).expect("valid buffer")
}

#[test]
fn atomic_write_preserves_existing_file_on_enospc() {
    let dir = TestDir::new("enospc");
    let dest = dir.path().join("target.wav");
    let sentinel = b"ORIGINAL_SENTINEL_AUDIO_BYTES_DO_NOT_CORRUPT";
    fs::write(&dest, sentinel).expect("write sentinel");

    let res = write_atomic_with(&dest, |tmp| {
        let mut f = fs::File::create(tmp)?;
        f.write_all(b"RIFF\x24\x00\x00\x00WAVEfmt ")?;
        f.flush()?;
        Err(CoreError::Io(io::Error::new(
            ErrorKind::StorageFull,
            "injected ENOSPC: no space left on device",
        )))
    });

    match res {
        Err(CoreError::Io(err)) => assert_eq!(err.kind(), ErrorKind::StorageFull),
        other => panic!("expected StorageFull Io error, got {other:?}"),
    }
    assert_eq!(fs::read(&dest).expect("read sentinel"), sentinel);
    assert!(
        dir.temp_files().is_empty(),
        "leftover temp files after ENOSPC: {:?}",
        dir.temp_files()
    );
}

#[test]
fn atomic_write_leaves_no_dirty_file_on_eio() {
    let dir = TestDir::new("eio_new");
    let dest = dir.path().join("brand_new.wav");
    assert!(!dest.exists());

    let res = write_atomic_with(&dest, |tmp| {
        let mut f = fs::File::create(tmp)?;
        f.write_all(b"PARTIAL_HEADER_BEFORE_EIO")?;
        Err(CoreError::Io(io::Error::other(
            "injected EIO: input/output error at byte 25",
        )))
    });

    assert!(res.is_err());
    assert!(
        !dest.exists(),
        "half-written dirty file must not exist after EIO"
    );
    assert!(
        dir.temp_files().is_empty(),
        "leftover temp files after EIO: {:?}",
        dir.temp_files()
    );
}

#[test]
fn atomic_write_commits_cleanly_and_replaces_existing_file() {
    let dir = TestDir::new("atomic_ok");
    let dest = dir.path().join("out.wav");
    fs::write(&dest, b"OLD_STALE_DATA").expect("write old data");

    let buf = synth_sine(16_000, 2, 1600);
    let opts = FileFormatOptions {
        bits_per_sample: Some(16),
        ..FileFormatOptions::default()
    };
    encode_file(&dest, &buf, &opts).expect("atomic encode_file succeeds");

    let (meta, decoded) = decode_file(&dest, &FileFormatOptions::default()).expect("decode ok");
    assert_eq!(meta.sample_rate, 16_000);
    assert_eq!(meta.channels, 2);
    assert_eq!(decoded.frames(), 1600);
    assert!(dir.temp_files().is_empty());
}

#[test]
fn encode_file_unsupported_format_never_clobbers_existing_target() {
    let dir = TestDir::new("unsupported");
    let buf = synth_sine(8_000, 1, 256);

    for name in ["keep.mp3", "keep.ogg", "keep.xyz"] {
        let dest = dir.path().join(name);
        let sentinel = b"PRESERVE_ME";
        fs::write(&dest, sentinel).expect("write sentinel");

        let res = encode_file(&dest, &buf, &FileFormatOptions::default());
        assert!(matches!(res, Err(CoreError::Unsupported(_))));
        assert_eq!(fs::read(&dest).expect("read back"), sentinel);
        assert!(dir.temp_files().is_empty());
    }
}

#[test]
fn truncated_byte_offset_eio_sweep_across_all_codecs() {
    let dir = TestDir::new("trunc_sweep");
    let buf = synth_sine(16_000, 2, 1024);

    let fixtures: Vec<(&str, FileFormatOptions)> = vec![
        (
            "ref_16.wav",
            FileFormatOptions {
                file_format: Some(FileFormat::Wav),
                bits_per_sample: Some(16),
                ..FileFormatOptions::default()
            },
        ),
        (
            "ref_f32.wav",
            FileFormatOptions {
                file_format: Some(FileFormat::Wav),
                bits_per_sample: Some(32),
                encoding: Some(Encoding::FloatingPoint),
                ..FileFormatOptions::default()
            },
        ),
        (
            "ref_24.aiff",
            FileFormatOptions {
                file_format: Some(FileFormat::Aiff),
                bits_per_sample: Some(24),
                ..FileFormatOptions::default()
            },
        ),
        (
            "ref_16.flac",
            FileFormatOptions {
                file_format: Some(FileFormat::Flac),
                bits_per_sample: Some(16),
                ..FileFormatOptions::default()
            },
        ),
        (
            "ref_24.flac",
            FileFormatOptions {
                file_format: Some(FileFormat::Flac),
                bits_per_sample: Some(24),
                ..FileFormatOptions::default()
            },
        ),
        (
            "ref_s16.raw",
            FileFormatOptions {
                file_format: Some(FileFormat::Raw),
                sample_rate: Some(16_000),
                channels: Some(2),
                bits_per_sample: Some(16),
                encoding: Some(Encoding::SignedInteger),
                endianness: Some(Endianness::Little),
                ..FileFormatOptions::default()
            },
        ),
    ];

    for (name, opts) in &fixtures {
        let full_path = dir.path().join(name);
        encode_file(&full_path, &buf, opts).expect("encode reference");
        let full_bytes = fs::read(&full_path).expect("read reference");
        assert!(full_bytes.len() > 64);

        // Sweep every single byte offset 0..=64 plus key mid-file boundaries
        let mut offsets: Vec<usize> = (0..=64).collect();
        for frac in [8usize, 4, 2] {
            offsets.push(full_bytes.len() / frac);
        }
        offsets.push(full_bytes.len().saturating_sub(1));

        let read_opts = if opts.file_format == Some(FileFormat::Raw) {
            opts.clone()
        } else {
            FileFormatOptions::default()
        };

        for cut in offsets {
            let cut = cut.min(full_bytes.len());
            let trunc_path = dir.path().join(format!("trunc_{cut}_{name}"));
            fs::write(&trunc_path, &full_bytes[..cut]).expect("write truncated");
            // Must never panic on either inspect or decode at any truncation offset
            let _ = inspect_file(&trunc_path, &read_opts);
            let _ = decode_file(&trunc_path, &read_opts);
            let _ = fs::remove_file(&trunc_path);
        }
    }
}

#[test]
fn dsp_effects_and_codec_variants_comprehensive_branch_exercise() {
    let dir = TestDir::new("dsp_branches");
    let stereo = synth_sine(48_000, 2, 4800);

    // Exercise all 13 effects with valid args
    let effect_cases: Vec<(&str, Vec<&str>)> = vec![
        ("trim", vec!["0.01", "0.05"]),
        ("pad", vec!["0.01", "0.01"]),
        ("gain", vec!["-3"]),
        ("channels", vec!["1"]),
        ("remix", vec!["1", "2"]),
        ("remix", vec!["1,2"]),
        ("fade", vec!["t", "0.01", "0.08", "0.01"]),
        ("fade", vec!["q", "0.01"]),
        ("highpass", vec!["200"]),
        ("lowpass", vec!["4000"]),
        ("equalizer", vec!["1000", "1.0q", "3"]),
        ("norm", vec!["-1"]),
        ("stats", vec![]),
        ("silence", vec!["1", "0.005", "1%"]),
        ("rate", vec!["-v", "24000"]),
        ("rate", vec!["-m", "44100"]),
    ];

    for (name, args) in effect_cases {
        let sargs: Vec<String> = args.into_iter().map(str::to_string).collect();
        let eff = build_effect(name, &sargs).expect("build effect");
        let mut chain = EffectChain::new();
        chain.push(eff);
        let out = chain.process_all(stereo.clone()).expect("process effect");
        assert!(out.frames() <= stereo.frames() * 3);
    }

    // Exercise error branches cleanly (0 panics)
    let bad_effects: Vec<(&str, Vec<&str>)> = vec![
        ("unknown_fx", vec![]),
        ("trim", vec!["not_a_time"]),
        ("gain", vec!["not_a_num"]),
        ("gain", vec!["-n", "-1"]),
        ("channels", vec!["0"]),
        ("channels", vec!["999"]),
        ("rate", vec!["0"]),
        ("highpass", vec![]),
        ("lowpass", vec!["-10"]),
        ("equalizer", vec!["1000"]),
        ("fade", vec![]),
    ];
    for (name, args) in bad_effects {
        let sargs: Vec<String> = args.into_iter().map(str::to_string).collect();
        let failed = match build_effect(name, &sargs) {
            Err(_) => true,
            Ok(eff) => {
                let mut chain = EffectChain::new();
                chain.push(eff);
                chain.process_all(stereo.clone()).is_err()
            }
        };
        assert!(failed, "{name} should fail on build or process");
    }

    // Exercise WAV/AIFF/RAW bit-depth & endianness encode/decode branches
    let codec_variants = vec![
        (
            "v_u8.wav",
            FileFormatOptions {
                bits_per_sample: Some(8),
                encoding: Some(Encoding::UnsignedInteger),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_24.wav",
            FileFormatOptions {
                bits_per_sample: Some(24),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_32.wav",
            FileFormatOptions {
                bits_per_sample: Some(32),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_f64.wav",
            FileFormatOptions {
                bits_per_sample: Some(64),
                encoding: Some(Encoding::FloatingPoint),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_16.aiff",
            FileFormatOptions {
                bits_per_sample: Some(16),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_32.aiff",
            FileFormatOptions {
                bits_per_sample: Some(32),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_be24.raw",
            FileFormatOptions {
                file_format: Some(FileFormat::Raw),
                sample_rate: Some(48_000),
                channels: Some(2),
                bits_per_sample: Some(24),
                encoding: Some(Encoding::SignedInteger),
                endianness: Some(Endianness::Big),
                ..FileFormatOptions::default()
            },
        ),
        (
            "v_f32.raw",
            FileFormatOptions {
                file_format: Some(FileFormat::Raw),
                sample_rate: Some(48_000),
                channels: Some(2),
                bits_per_sample: Some(32),
                encoding: Some(Encoding::FloatingPoint),
                endianness: Some(Endianness::Little),
                ..FileFormatOptions::default()
            },
        ),
    ];

    let short = synth_sine(48_000, 2, 512);
    for (name, opts) in codec_variants {
        let p = dir.path().join(name);
        encode_file(&p, &short, &opts).expect("encode variant");
        let ropts = if opts.file_format == Some(FileFormat::Raw) {
            opts
        } else {
            FileFormatOptions::default()
        };
        let meta = inspect_file(&p, &ropts).expect("inspect variant");
        assert_eq!(meta.sample_rate, 48_000);
        let (_, dec) = decode_file(&p, &ropts).expect("decode variant");
        assert_eq!(dec.frames(), 512);
    }
}
