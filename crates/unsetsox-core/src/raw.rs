//! Headerless RAW PCM metadata, decode, and encode module (M2).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, Endianness, FileFormat, FileFormatOptions,
    MAX_BUFFER_SAMPLES,
};
use crate::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64, AudioBuffer};

fn resolve_raw_opts(opts: &FileFormatOptions) -> Result<(u32, u32, u32, Encoding, Endianness)> {
    let sr = opts.sample_rate.ok_or_else(|| {
        CoreError::InvalidInput("RAW format requires explicit sample rate (-r)".to_string())
    })?;
    let ch = opts.channels.unwrap_or(1);
    let _ = AudioFormat::try_new(sr, ch)?;
    let bps = opts.bits_per_sample.ok_or_else(|| {
        CoreError::InvalidInput("RAW format requires explicit bit depth (-b)".to_string())
    })?;
    if bps != 8 && bps != 16 && bps != 24 && bps != 32 && bps != 64 {
        return Err(CoreError::InvalidInput(format!(
            "unsupported RAW bit depth: {bps}"
        )));
    }
    let enc = opts.encoding.ok_or_else(|| {
        CoreError::InvalidInput("RAW format requires explicit encoding (-e)".to_string())
    })?;
    let endian = opts.endianness.unwrap_or(Endianness::Little);
    Ok((sr, ch, bps, enc, endian))
}

/// Inspects a headerless RAW file using required explicit format options.
pub fn inspect_raw(path: &Path, opts: &FileFormatOptions) -> Result<AudioMetadata> {
    let file_size = File::open(path)?.metadata()?.len();
    inspect_raw_len(file_size, opts)
}

/// Inspects an in-memory headerless RAW byte slice using required explicit format options.
pub fn inspect_raw_bytes(bytes: &[u8], opts: &FileFormatOptions) -> Result<AudioMetadata> {
    inspect_raw_len(bytes.len() as u64, opts)
}

fn inspect_raw_len(file_size: u64, opts: &FileFormatOptions) -> Result<AudioMetadata> {
    let (sr, ch, bps, enc, endian) = resolve_raw_opts(opts)?;
    let frame_bytes = u64::from(ch) * u64::from(bps / 8);
    if frame_bytes == 0 || file_size % frame_bytes != 0 {
        return Err(CoreError::InvalidInput(format!(
            "RAW file size ({file_size}) is not divisible by frame size ({frame_bytes})"
        )));
    }
    let total_frames = file_size / frame_bytes;
    Ok(AudioMetadata {
        file_format: FileFormat::Raw,
        sample_rate: sr,
        channels: ch,
        precision_bits: bps,
        bits_per_sample: bps,
        total_frames: Some(total_frames),
        file_size,
        encoding: enc,
        endianness: Some(endian),
        annotations: Vec::new(),
        aiff_extra_chunks: Vec::new(),
    })
}

/// Decodes a headerless RAW file into the unified `f64` pipeline buffer.
pub fn decode_raw(path: &Path, opts: &FileFormatOptions) -> Result<(AudioMetadata, AudioBuffer)> {
    let meta = inspect_raw(path, opts)?;
    let mut raw = Vec::new();
    let byte_len = usize::try_from(meta.file_size)
        .map_err(|_| CoreError::LimitExceeded("RAW file too large".to_string()))?;
    raw.try_reserve_exact(byte_len)
        .map_err(|e| CoreError::LimitExceeded(format!("RAW alloc failed: {e}")))?;
    File::open(path)?.read_to_end(&mut raw)?;
    decode_raw_bytes(&raw, opts)
}

/// Decodes an in-memory headerless RAW byte slice into the unified `f64` pipeline buffer.
pub fn decode_raw_bytes(
    raw: &[u8],
    opts: &FileFormatOptions,
) -> Result<(AudioMetadata, AudioBuffer)> {
    let meta = inspect_raw_bytes(raw, opts)?;
    let bps = meta.bits_per_sample;
    let bytes_per_sample = (bps / 8) as usize;
    let total_samples = usize::try_from(meta.file_size / (bytes_per_sample as u64))
        .map_err(|_| CoreError::LimitExceeded("RAW sample count overflow".to_string()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "RAW has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }
    let endian = meta.endianness.unwrap_or(Endianness::Little);
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|e| CoreError::LimitExceeded(format!("RAW f64 alloc failed: {e}")))?;

    match (meta.encoding, bps, endian) {
        (Encoding::UnsignedInteger, 8, _) => {
            for &b in raw {
                samples.push((f64::from(b) - 128.0) / 128.0);
            }
        }
        (Encoding::SignedInteger, 8, _) => {
            for &b in raw {
                samples.push(f64::from(b as i8) / 128.0);
            }
        }
        (Encoding::SignedInteger, 16, Endianness::Little) => {
            for c in raw.chunks_exact(2) {
                samples.push(signed_pcm_to_f64(
                    i32::from(i16::from_le_bytes([c[0], c[1]])),
                    16,
                ));
            }
        }
        (Encoding::SignedInteger, 16, Endianness::Big) => {
            for c in raw.chunks_exact(2) {
                samples.push(signed_pcm_to_f64(
                    i32::from(i16::from_be_bytes([c[0], c[1]])),
                    16,
                ));
            }
        }
        (Encoding::SignedInteger, 24, Endianness::Little) => {
            for c in raw.chunks_exact(3) {
                let raw_i32 =
                    (i32::from(c[2]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[0]) << 8);
                samples.push(signed_pcm_to_f64(raw_i32 >> 8, 24));
            }
        }
        (Encoding::SignedInteger, 24, Endianness::Big) => {
            for c in raw.chunks_exact(3) {
                let raw_i32 =
                    (i32::from(c[0]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[2]) << 8);
                samples.push(signed_pcm_to_f64(raw_i32 >> 8, 24));
            }
        }
        (Encoding::SignedInteger, 32, Endianness::Little) => {
            for c in raw.chunks_exact(4) {
                samples.push(signed_pcm_to_f64(
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    32,
                ));
            }
        }
        (Encoding::SignedInteger, 32, Endianness::Big) => {
            for c in raw.chunks_exact(4) {
                samples.push(signed_pcm_to_f64(
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]]),
                    32,
                ));
            }
        }
        (Encoding::FloatingPoint, 32, Endianness::Little) => {
            for c in raw.chunks_exact(4) {
                samples.push(f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
        }
        (Encoding::FloatingPoint, 32, Endianness::Big) => {
            for c in raw.chunks_exact(4) {
                samples.push(f64::from(f32::from_be_bytes([c[0], c[1], c[2], c[3]])));
            }
        }
        _ => {
            return Err(CoreError::Unsupported(format!(
                "unsupported RAW decode format: {:?} {bps}-bit {:?}",
                meta.encoding, endian
            )));
        }
    }

    let fmt = AudioFormat::try_new(meta.sample_rate, meta.channels)?;
    Ok((meta, AudioBuffer::from_interleaved(fmt, samples)?))
}

/// Encodes an `AudioBuffer` as a headerless RAW PCM file.
pub fn encode_raw(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let out = encode_raw_bytes(buffer, opts)?;
    let mut file = File::create(path)?;
    file.write_all(&out)?;
    Ok(())
}

/// Encodes an `AudioBuffer` into an in-memory headerless RAW PCM byte buffer.
pub fn encode_raw_bytes(buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<Vec<u8>> {
    let bps = opts.bits_per_sample.unwrap_or(16);
    let enc = opts.encoding.unwrap_or(match bps {
        8 => Encoding::UnsignedInteger,
        _ => Encoding::SignedInteger,
    });
    let endian = opts.endianness.unwrap_or(Endianness::Little);

    let mut out = Vec::new();
    let expected = buffer.samples().len() * ((bps / 8) as usize);
    out.try_reserve_exact(expected)
        .map_err(|e| CoreError::LimitExceeded(format!("RAW encode alloc failed: {e}")))?;

    match (enc, bps, endian) {
        (Encoding::UnsignedInteger, 8, _) => {
            for &s in buffer.samples() {
                out.push(
                    ((s.clamp(-1.0, 1.0) * 128.0) + 128.0)
                        .round()
                        .clamp(0.0, 255.0) as u8,
                );
            }
        }
        (Encoding::SignedInteger, 8, _) => {
            for &s in buffer.samples() {
                out.push((s.clamp(-1.0, 1.0) * 128.0).round().clamp(-128.0, 127.0) as i8 as u8);
            }
        }
        (Encoding::SignedInteger, 16, Endianness::Little) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&(f64_to_signed_pcm(s, 16) as i16).to_le_bytes());
            }
        }
        (Encoding::SignedInteger, 16, Endianness::Big) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&(f64_to_signed_pcm(s, 16) as i16).to_be_bytes());
            }
        }
        (Encoding::SignedInteger, 24, Endianness::Little) => {
            for &s in buffer.samples() {
                let b = f64_to_signed_pcm(s, 24).to_le_bytes();
                out.extend_from_slice(&[b[0], b[1], b[2]]);
            }
        }
        (Encoding::SignedInteger, 24, Endianness::Big) => {
            for &s in buffer.samples() {
                let b = f64_to_signed_pcm(s, 24).to_be_bytes();
                out.extend_from_slice(&[b[1], b[2], b[3]]);
            }
        }
        (Encoding::SignedInteger, 32, Endianness::Little) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&f64_to_signed_pcm(s, 32).to_le_bytes());
            }
        }
        (Encoding::SignedInteger, 32, Endianness::Big) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&f64_to_signed_pcm(s, 32).to_be_bytes());
            }
        }
        (Encoding::FloatingPoint, 32, Endianness::Little) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&(s as f32).to_le_bytes());
            }
        }
        (Encoding::FloatingPoint, 32, Endianness::Big) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&(s as f32).to_be_bytes());
            }
        }
        _ => {
            return Err(CoreError::Unsupported(format!(
                "unsupported RAW encode format: {:?} {bps}-bit {:?}",
                enc, endian
            )));
        }
    }

    Ok(out)
}
