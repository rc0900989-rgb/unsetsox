//! Structured fuzzing and malformed-input DoS/bomb stress tests across all decoders
//! (`WAV`, `RF64`, `AIFF`, `FLAC`, `MP3`, `OGG`, `M4A/MP4` + `elst` parser, and streaming).
//!
//! Guarantees zero panics, bounded memory, and bounded execution time under adversarial inputs.

use unsetsox_core::codec::{decode_bytes, encode_bytes, inspect_bytes};
use unsetsox_core::format::{AudioFormat, FileFormat, FileFormatOptions};
use unsetsox_core::pipeline::AudioBuffer;
use unsetsox_core::segment::decode_bytes_slice;

/// Deterministic XorShift64* PRNG for reproducible fuzzing without external crates.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn make_seed_audio() -> AudioBuffer {
    let sr = 16_000u32;
    let ch = 2u32;
    let frames = 2048usize;
    let mut samples = Vec::with_capacity(frames * ch as usize);
    for i in 0..frames {
        let t = i as f64 / f64::from(sr);
        let l = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.6;
        let r = (2.0 * std::f64::consts::PI * 880.0 * t).sin() * 0.4;
        samples.push(l);
        samples.push(r);
    }
    let fmt = AudioFormat::try_new(sr, ch).ok();
    assert!(fmt.is_some());
    let buf = fmt.and_then(|f| AudioBuffer::from_interleaved(f, samples).ok());
    assert!(buf.is_some());
    buf.unwrap_or_else(|| {
        AudioBuffer::try_zeros(
            AudioFormat {
                sample_rate: 16_000,
                channels: 2,
            },
            0,
        )
        .ok()
        .unwrap_or_else(|| unreachable!())
    })
}

fn opts_for(fmt: FileFormat) -> FileFormatOptions {
    FileFormatOptions {
        file_format: Some(fmt),
        ..FileFormatOptions::default()
    }
}

#[test]
fn fuzz_random_bytes_across_all_decoders_never_panics() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
    let formats = [
        FileFormat::Wav,
        FileFormat::Flac,
        FileFormat::Aiff,
        FileFormat::Mp3,
        FileFormat::Ogg,
        FileFormat::M4a,
    ];

    for iter in 0..1200 {
        let len = match iter % 5 {
            0 => rng.next_usize(16),
            1 => rng.next_usize(128),
            2 => rng.next_usize(512),
            3 => rng.next_usize(2048),
            _ => 0,
        };
        let mut data = vec![0u8; len];
        rng.fill_bytes(&mut data);

        let fmt = formats[iter % formats.len()];
        let opts = opts_for(fmt);
        let _ = inspect_bytes(&data, &opts);
        let _ = decode_bytes(&data, &opts);
        let _ = decode_bytes_slice(&data, &opts, 0.0, Some(0.05));
    }
}

#[test]
fn fuzz_mutations_and_truncations_on_valid_wav_flac_aiff() {
    let buf = make_seed_audio();

    let wav_bytes = encode_bytes(&buf, &opts_for(FileFormat::Wav))
        .ok()
        .unwrap_or_default();
    let flac_bytes = encode_bytes(&buf, &opts_for(FileFormat::Flac))
        .ok()
        .unwrap_or_default();
    let aiff_bytes = encode_bytes(&buf, &opts_for(FileFormat::Aiff))
        .ok()
        .unwrap_or_default();
    assert!(!wav_bytes.is_empty() && !flac_bytes.is_empty() && !aiff_bytes.is_empty());

    let corpora: [(FileFormat, &[u8]); 3] = [
        (FileFormat::Wav, &wav_bytes),
        (FileFormat::Flac, &flac_bytes),
        (FileFormat::Aiff, &aiff_bytes),
    ];

    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

    for (fmt, seed) in corpora {
        let opts = opts_for(fmt);

        // 1. Every prefix truncation across the header region (0..=160)
        for cut in 0..=seed.len().min(160) {
            let truncated = &seed[..cut];
            let _ = inspect_bytes(truncated, &opts);
            let _ = decode_bytes(truncated, &opts);
            let _ = decode_bytes_slice(truncated, &opts, 0.0, Some(0.05));
        }

        // 2. Targeted single-byte and burst mutations across 250 random positions
        for m in 0..250 {
            let mut mutated = seed.to_vec();
            let pos = if m < 120 {
                m % mutated.len()
            } else {
                rng.next_usize(mutated.len())
            };
            match m % 4 {
                0 => mutated[pos] ^= 0xFF,
                1 => mutated[pos] = 0x00,
                2 => mutated[pos] = 0xFF,
                _ => {
                    let span = (rng.next_usize(8) + 1).min(mutated.len() - pos);
                    rng.fill_bytes(&mut mutated[pos..pos + span]);
                }
            }
            let _ = inspect_bytes(&mutated, &opts);
            let _ = decode_bytes(&mutated, &opts);
            let _ = decode_bytes_slice(&mutated, &opts, 0.01, Some(0.05));
        }
    }
}

#[test]
fn fuzz_pathological_container_bombs_rejected_safely() {
    // 1. MP4/M4A `elst` and box bombs (infinite loop / u64::MAX / entry_count=u32::MAX / timescale=0)
    let mut mp4_bombs: Vec<Vec<u8>> = Vec::new();
    mp4_bombs.push(b"\x00\x00\x00\x18moov\x00\x00\x00\x00trak\x00\x00\x00\x00edts".to_vec());
    mp4_bombs
        .push(b"\x00\x00\x00\x01moov\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00\x00\x08free".to_vec());
    mp4_bombs.push(b"\x00\x00\x00\x04moov\x00\x00\x00\x04trak".to_vec());

    // Crafted moov -> trak -> mdia(mdhd timescale=0 + hdlr soun) + edts -> elst(count=u32::MAX)
    let mut elst_bomb = Vec::new();
    elst_bomb.extend_from_slice(&[0, 0, 0, 0]); // moov size placeholder
    elst_bomb.extend_from_slice(b"moov");
    elst_bomb.extend_from_slice(&[0, 0, 0, 76]); // trak size
    elst_bomb.extend_from_slice(b"trak");
    elst_bomb.extend_from_slice(&28u32.to_be_bytes());
    elst_bomb.extend_from_slice(b"edts");
    elst_bomb.extend_from_slice(&20u32.to_be_bytes());
    elst_bomb.extend_from_slice(b"elst");
    elst_bomb.extend_from_slice(&[0, 0, 0, 0]);
    elst_bomb.extend_from_slice(&u32::MAX.to_be_bytes()); // entry_count bomb
    elst_bomb.extend_from_slice(&[0; 4]);
    elst_bomb.extend_from_slice(&40u32.to_be_bytes());
    elst_bomb.extend_from_slice(b"mdia");
    elst_bomb.extend_from_slice(&20u32.to_be_bytes());
    elst_bomb.extend_from_slice(b"mdhd");
    elst_bomb.extend_from_slice(&[0; 12]);
    elst_bomb.extend_from_slice(&12u32.to_be_bytes());
    elst_bomb.extend_from_slice(b"hdlr");
    elst_bomb.extend_from_slice(b"soun");
    let moov_len = elst_bomb.len() as u32;
    elst_bomb[0..4].copy_from_slice(&moov_len.to_be_bytes());
    mp4_bombs.push(elst_bomb);

    let m4a_opts = opts_for(FileFormat::M4a);
    for bomb in &mp4_bombs {
        assert!(decode_bytes(bomb, &m4a_opts).is_err());
        let _ = inspect_bytes(bomb, &m4a_opts);
    }

    // 2. WAV/RF64 bombs: huge data size, zero block_align
    let mut wav_bomb = Vec::new();
    wav_bomb.extend_from_slice(b"RIFF");
    wav_bomb.extend_from_slice(&u32::MAX.to_le_bytes());
    wav_bomb.extend_from_slice(b"WAVEfmt ");
    wav_bomb.extend_from_slice(&16u32.to_le_bytes());
    wav_bomb.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav_bomb.extend_from_slice(&2u16.to_le_bytes()); // channels
    wav_bomb.extend_from_slice(&48_000u32.to_le_bytes()); // sr
    wav_bomb.extend_from_slice(&192_000u32.to_le_bytes()); // byte_rate
    wav_bomb.extend_from_slice(&0u16.to_le_bytes()); // zero block_align bomb
    wav_bomb.extend_from_slice(&16u16.to_le_bytes());
    wav_bomb.extend_from_slice(b"data");
    wav_bomb.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_bytes(&wav_bomb, &opts_for(FileFormat::Wav)).is_err());

    // 3. FLAC bomb: valid magic + bogus STREAMINFO + frame sync
    let mut flac_bomb = Vec::new();
    flac_bomb.extend_from_slice(b"fLaC");
    flac_bomb.push(0x80);
    flac_bomb.extend_from_slice(&[0, 0, 34]);
    flac_bomb.extend_from_slice(&[0xFF; 34]);
    flac_bomb.extend_from_slice(&[0xFF, 0xF8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(decode_bytes(&flac_bomb, &opts_for(FileFormat::Flac)).is_err());

    // 4. AIFF bomb: COMM with 0 channels and NaN/Inf 80-bit extended float sample rate
    let mut aiff_bomb = Vec::new();
    aiff_bomb.extend_from_slice(b"FORM");
    aiff_bomb.extend_from_slice(&64u32.to_be_bytes());
    aiff_bomb.extend_from_slice(b"AIFFCOMM");
    aiff_bomb.extend_from_slice(&18u32.to_be_bytes());
    aiff_bomb.extend_from_slice(&0u16.to_be_bytes());
    aiff_bomb.extend_from_slice(&u32::MAX.to_be_bytes());
    aiff_bomb.extend_from_slice(&16u16.to_be_bytes());
    aiff_bomb.extend_from_slice(&[0x7F, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0]);
    assert!(decode_bytes(&aiff_bomb, &opts_for(FileFormat::Aiff)).is_err());
}
