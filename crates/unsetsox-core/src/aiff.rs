//! Pure-Rust AIFF / AIFC metadata reader, decoder, and encoder (M2).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, Endianness, FileFormat, FileFormatOptions,
    MAX_BUFFER_SAMPLES,
};
use crate::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64, AudioBuffer};

const MAX_CHUNKS: usize = 4096;

/// Decodes an 80-bit IEEE 754 extended floating-point sample rate (big-endian)
/// using exact, NaN-free integer arithmetic.
fn decode_f80_be(bytes: &[u8; 10]) -> Result<u32> {
    let exp_raw = u16::from_be_bytes([bytes[0], bytes[1]]);
    let sign = exp_raw & 0x8000;
    let exp = i32::from(exp_raw & 0x7FFF);
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    // Reject negative, zero, subnormal, infinity, and NaN (exp == 0x7FFF).
    if sign != 0 || exp == 0 || exp == 0x7FFF || mantissa == 0 {
        return Err(CoreError::InvalidInput(
            "invalid AIFF 80-bit extended sample rate".to_string(),
        ));
    }
    let lz = mantissa.leading_zeros() as i32;
    let norm_m = mantissa << lz;
    let unbiased = (exp - lz) - 16383;
    if !(-1..=31).contains(&unbiased) {
        return Err(CoreError::InvalidInput(
            "AIFF sample rate out of range".to_string(),
        ));
    }
    let rounded: u64 = if unbiased == -1 {
        // Value is in [0.5, 1.0), rounds to 1 Hz.
        1
    } else {
        let rshift = (63 - unbiased) as u32;
        let int_part = norm_m >> rshift;
        let half_bit = (norm_m >> (rshift - 1)) & 1;
        int_part.saturating_add(half_bit)
    };
    if rounded == 0 || rounded > u64::from(u32::MAX) {
        return Err(CoreError::InvalidInput(
            "AIFF sample rate out of range".to_string(),
        ));
    }
    Ok(rounded as u32)
}

/// Encodes an integer sample rate as 80-bit IEEE 754 extended float (big-endian).
fn encode_f80_be(rate: u32) -> [u8; 10] {
    let mut out = [0u8; 10];
    if rate == 0 {
        return out;
    }
    let mut m = u64::from(rate);
    let mut exp: i32 = 16383 + 63;
    while (m & (1u64 << 63)) == 0 {
        m <<= 1;
        exp -= 1;
    }
    let exp_bytes = (exp as u16).to_be_bytes();
    out[0] = exp_bytes[0];
    out[1] = exp_bytes[1];
    let m_bytes = m.to_be_bytes();
    out[2..10].copy_from_slice(&m_bytes);
    out
}

#[derive(Debug, Clone)]
struct AiffLayout {
    meta: AudioMetadata,
    ssnd_data_offset: u64,
    total_frames: u64,
    little_endian: bool,
}

fn parse_aiff_layout<R: Read + Seek>(file: &mut R) -> Result<AiffLayout> {
    let file_size = file.seek(SeekFrom::End(0))?;
    if file_size < 12 {
        return Err(CoreError::InvalidInput(format!(
            "AIFF file too small ({file_size} bytes)"
        )));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; 12];
    file.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"FORM" {
        return Err(CoreError::InvalidInput("missing FORM header".to_string()));
    }
    let is_aifc = match &hdr[8..12] {
        b"AIFF" => false,
        b"AIFC" => true,
        _ => {
            return Err(CoreError::InvalidInput(
                "FORM type is neither AIFF nor AIFC".to_string(),
            ));
        }
    };

    let mut channels: Option<u32> = None;
    let mut total_frames: Option<u64> = None;
    let mut bits_per_sample: Option<u32> = None;
    let mut sample_rate: Option<u32> = None;
    let mut little_endian = false;
    let mut encoding = Encoding::SignedInteger;
    let mut ssnd_data_offset: Option<u64> = None;
    let mut aiff_extra_chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();

    let mut offset = 12u64;
    let mut chunks = 0usize;
    while offset + 8 <= file_size {
        chunks += 1;
        if chunks > MAX_CHUNKS {
            return Err(CoreError::LimitExceeded(
                "AIFF exceeds maximum chunk count".to_string(),
            ));
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut ch_hdr = [0u8; 8];
        file.read_exact(&mut ch_hdr)?;
        let id = [ch_hdr[0], ch_hdr[1], ch_hdr[2], ch_hdr[3]];
        let size = u64::from(u32::from_be_bytes([
            ch_hdr[4], ch_hdr[5], ch_hdr[6], ch_hdr[7],
        ]));
        let payload_start = offset
            .checked_add(8)
            .ok_or_else(|| CoreError::InvalidInput("AIFF chunk offset overflow".to_string()))?;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| CoreError::InvalidInput("AIFF chunk size overflow".to_string()))?;
        if payload_end > file_size {
            return Err(CoreError::InvalidInput(format!(
                "truncated AIFF chunk '{}'",
                String::from_utf8_lossy(&id)
            )));
        }

        match &id {
            b"COMM" => {
                if size < 18 {
                    return Err(CoreError::InvalidInput(
                        "AIFF COMM chunk shorter than 18 bytes".to_string(),
                    ));
                }
                let read_len = usize::try_from(size.min(64)).unwrap_or(18);
                let mut buf = vec![0u8; read_len];
                file.read_exact(&mut buf)?;
                let ch = u32::from(u16::from_be_bytes([buf[0], buf[1]]));
                let frames = u64::from(u32::from_be_bytes([buf[2], buf[3], buf[4], buf[5]]));
                let bps = u32::from(u16::from_be_bytes([buf[6], buf[7]]));
                let mut f80 = [0u8; 10];
                f80.copy_from_slice(&buf[8..18]);
                let sr = decode_f80_be(&f80)?;
                let _ = AudioFormat::try_new(sr, ch)?;
                if bps == 0 || bps > 64 || bps % 8 != 0 {
                    return Err(CoreError::InvalidInput(format!(
                        "unsupported AIFF sample size: {bps}"
                    )));
                }
                if is_aifc && buf.len() >= 22 {
                    match &buf[18..22] {
                        b"NONE" => {
                            little_endian = false;
                            encoding = Encoding::SignedInteger;
                        }
                        b"sowt" => {
                            little_endian = true;
                            encoding = Encoding::SignedInteger;
                        }
                        b"fl32" | b"FL32" => {
                            little_endian = false;
                            encoding = Encoding::FloatingPoint;
                        }
                        other => {
                            return Err(CoreError::Unsupported(format!(
                                "unsupported AIFC compression '{}'",
                                String::from_utf8_lossy(other)
                            )));
                        }
                    }
                }
                channels = Some(ch);
                total_frames = Some(frames);
                bits_per_sample = Some(bps);
                sample_rate = Some(sr);
            }
            b"SSND" => {
                if size < 8 {
                    return Err(CoreError::InvalidInput(
                        "AIFF SSND chunk shorter than 8 bytes".to_string(),
                    ));
                }
                let mut ssnd_hdr = [0u8; 8];
                file.read_exact(&mut ssnd_hdr)?;
                let data_off = u64::from(u32::from_be_bytes([
                    ssnd_hdr[0],
                    ssnd_hdr[1],
                    ssnd_hdr[2],
                    ssnd_hdr[3],
                ]));
                let start = payload_start
                    .checked_add(8)
                    .and_then(|v| v.checked_add(data_off))
                    .ok_or_else(|| {
                        CoreError::InvalidInput("AIFF SSND offset overflow".to_string())
                    })?;
                ssnd_data_offset = Some(start);
            }
            b"MARK" | b"INST" if size <= 1024 * 1024 => {
                let sz = usize::try_from(size).unwrap_or(0);
                let mut chunk_data = Vec::new();
                if chunk_data.try_reserve_exact(sz).is_ok()
                    && Read::by_ref(file)
                        .take(size)
                        .read_to_end(&mut chunk_data)
                        .is_ok()
                    && chunk_data.len() == sz
                {
                    aiff_extra_chunks.push((id, chunk_data));
                }
            }
            _ => {}
        }

        let padded = size.saturating_add(size & 1);
        offset = payload_start
            .checked_add(padded)
            .ok_or_else(|| CoreError::InvalidInput("AIFF next chunk overflow".to_string()))?;
    }

    let ch =
        channels.ok_or_else(|| CoreError::InvalidInput("AIFF missing COMM chunk".to_string()))?;
    let frames = total_frames
        .ok_or_else(|| CoreError::InvalidInput("AIFF missing frame count".to_string()))?;
    let bps = bits_per_sample
        .ok_or_else(|| CoreError::InvalidInput("AIFF missing bit depth".to_string()))?;
    let sr = sample_rate
        .ok_or_else(|| CoreError::InvalidInput("AIFF missing sample rate".to_string()))?;
    let data_offset = ssnd_data_offset.unwrap_or(file_size);

    Ok(AiffLayout {
        meta: AudioMetadata {
            file_format: FileFormat::Aiff,
            sample_rate: sr,
            channels: ch,
            precision_bits: bps,
            bits_per_sample: bps,
            total_frames: Some(frames),
            file_size,
            encoding,
            endianness: Some(if little_endian {
                Endianness::Little
            } else {
                Endianness::Big
            }),
            annotations: Vec::new(),
            aiff_extra_chunks,
        },
        ssnd_data_offset: data_offset,
        total_frames: frames,
        little_endian,
    })
}

/// Inspects an AIFF/AIFC file's metadata.
pub fn inspect_aiff(path: &Path) -> Result<AudioMetadata> {
    let mut file = File::open(path)?;
    Ok(parse_aiff_layout(&mut file)?.meta)
}

/// Inspects an in-memory AIFF/AIFC byte slice.
pub fn inspect_aiff_bytes(bytes: &[u8]) -> Result<AudioMetadata> {
    let mut cursor = std::io::Cursor::new(bytes);
    Ok(parse_aiff_layout(&mut cursor)?.meta)
}

/// Decodes an AIFF/AIFC file into the unified `f64` pipeline buffer.
pub fn decode_aiff(path: &Path) -> Result<(AudioMetadata, AudioBuffer)> {
    let mut file = File::open(path)?;
    decode_aiff_reader(&mut file)
}

/// Decodes an in-memory AIFF/AIFC byte slice into the unified `f64` pipeline buffer.
pub fn decode_aiff_bytes(bytes: &[u8]) -> Result<(AudioMetadata, AudioBuffer)> {
    let mut cursor = std::io::Cursor::new(bytes);
    decode_aiff_reader(&mut cursor)
}

/// Decodes an AIFF/AIFC stream from any `Read + Seek` source.
pub fn decode_aiff_reader<R: Read + Seek>(file: &mut R) -> Result<(AudioMetadata, AudioBuffer)> {
    let layout = parse_aiff_layout(file)?;
    let bps = layout.meta.bits_per_sample;
    let ch = layout.meta.channels;
    let bytes_per_sample = (bps / 8) as u64;
    let total_samples_u64 = layout
        .total_frames
        .checked_mul(u64::from(ch))
        .ok_or_else(|| CoreError::LimitExceeded("AIFF sample count overflow".to_string()))?;
    let total_samples = usize::try_from(total_samples_u64)
        .map_err(|_| CoreError::LimitExceeded("AIFF sample count exceeds usize".to_string()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "AIFF has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }
    let payload_bytes_u64 = total_samples_u64
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| CoreError::LimitExceeded("AIFF payload byte overflow".to_string()))?;
    let payload_bytes = usize::try_from(payload_bytes_u64)
        .map_err(|_| CoreError::LimitExceeded("AIFF payload exceeds usize".to_string()))?;

    let mut raw = Vec::new();
    raw.try_reserve_exact(payload_bytes)
        .map_err(|e| CoreError::LimitExceeded(format!("AIFF alloc failed: {e}")))?;
    file.seek(SeekFrom::Start(layout.ssnd_data_offset))?;
    Read::by_ref(file)
        .take(payload_bytes_u64)
        .read_to_end(&mut raw)?;
    if raw.len() != payload_bytes {
        return Err(CoreError::InvalidInput(format!(
            "truncated AIFF SSND payload: expected {payload_bytes} bytes, got {}",
            raw.len()
        )));
    }

    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|e| CoreError::LimitExceeded(format!("AIFF f64 alloc failed: {e}")))?;

    match (layout.meta.encoding, bps, layout.little_endian) {
        (Encoding::SignedInteger, 16, false) => {
            for c in raw.chunks_exact(2) {
                samples.push(signed_pcm_to_f64(
                    i32::from(i16::from_be_bytes([c[0], c[1]])),
                    16,
                ));
            }
        }
        (Encoding::SignedInteger, 16, true) => {
            for c in raw.chunks_exact(2) {
                samples.push(signed_pcm_to_f64(
                    i32::from(i16::from_le_bytes([c[0], c[1]])),
                    16,
                ));
            }
        }
        (Encoding::SignedInteger, 24, false) => {
            for c in raw.chunks_exact(3) {
                let raw_i32 =
                    (i32::from(c[0]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[2]) << 8);
                samples.push(signed_pcm_to_f64(raw_i32 >> 8, 24));
            }
        }
        (Encoding::SignedInteger, 24, true) => {
            for c in raw.chunks_exact(3) {
                let raw_i32 =
                    (i32::from(c[2]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[0]) << 8);
                samples.push(signed_pcm_to_f64(raw_i32 >> 8, 24));
            }
        }
        (Encoding::SignedInteger, 32, false) => {
            for c in raw.chunks_exact(4) {
                samples.push(signed_pcm_to_f64(
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]]),
                    32,
                ));
            }
        }
        (Encoding::SignedInteger, 32, true) => {
            for c in raw.chunks_exact(4) {
                samples.push(signed_pcm_to_f64(
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    32,
                ));
            }
        }
        (Encoding::FloatingPoint, 32, false) => {
            for c in raw.chunks_exact(4) {
                samples.push(f64::from(f32::from_be_bytes([c[0], c[1], c[2], c[3]])));
            }
        }
        _ => {
            return Err(CoreError::Unsupported(format!(
                "unsupported AIFF decode format: {:?} {bps}-bit",
                layout.meta.encoding
            )));
        }
    }

    let fmt = AudioFormat::try_new(layout.meta.sample_rate, layout.meta.channels)?;
    Ok((layout.meta, AudioBuffer::from_interleaved(fmt, samples)?))
}

/// Encodes an `AudioBuffer` as standard big-endian signed-PCM AIFF (16/24/32-bit).
pub fn encode_aiff(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let mut file = File::create(path)?;
    encode_aiff_writer(&mut file, buffer, opts)
}

/// Encodes an `AudioBuffer` into an in-memory AIFF byte buffer.
pub fn encode_aiff_bytes(buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    encode_aiff_writer(&mut out, buffer, opts)?;
    Ok(out)
}

fn encode_aiff_writer<W: Write>(
    file: &mut W,
    buffer: &AudioBuffer,
    opts: &FileFormatOptions,
) -> Result<()> {
    let bits = opts.bits_per_sample.unwrap_or(16);
    if bits != 16 && bits != 24 && bits != 32 {
        return Err(CoreError::Unsupported(format!(
            "unsupported AIFF output bit depth: {bits}"
        )));
    }
    let fmt = buffer.format();
    let channels = fmt.channels as u16;
    let frames = u32::try_from(buffer.frames())
        .map_err(|_| CoreError::LimitExceeded("AIFF frame count exceeds u32".to_string()))?;
    let bytes_per_sample = bits / 8;
    let data_bytes =
        u32::try_from((buffer.samples().len() as u64) * u64::from(bytes_per_sample))
            .map_err(|_| CoreError::LimitExceeded("AIFF payload exceeds u32".to_string()))?;
    let ssnd_size = 8u32.saturating_add(data_bytes);
    let pad = data_bytes & 1;
    let mut extra_total = 0u32;
    for (_, payload) in &opts.aiff_extra_chunks {
        let Ok(sz) = u32::try_from(payload.len()) else {
            continue;
        };
        extra_total = extra_total
            .saturating_add(8)
            .saturating_add(sz)
            .saturating_add(sz & 1);
    }
    let form_size = 4u32
        .saturating_add(8 + 18)
        .saturating_add(8 + ssnd_size + pad)
        .saturating_add(extra_total);

    file.write_all(b"FORM")?;
    file.write_all(&form_size.to_be_bytes())?;
    file.write_all(b"AIFF")?;

    file.write_all(b"COMM")?;
    file.write_all(&18u32.to_be_bytes())?;
    file.write_all(&channels.to_be_bytes())?;
    file.write_all(&frames.to_be_bytes())?;
    file.write_all(&(bits as u16).to_be_bytes())?;
    file.write_all(&encode_f80_be(fmt.sample_rate))?;

    file.write_all(b"SSND")?;
    file.write_all(&ssnd_size.to_be_bytes())?;
    file.write_all(&0u32.to_be_bytes())?; // offset
    file.write_all(&0u32.to_be_bytes())?; // blockSize

    let mut out = Vec::new();
    out.try_reserve_exact(data_bytes as usize)
        .map_err(|e| CoreError::LimitExceeded(format!("AIFF encode buffer failed: {e}")))?;
    match bits {
        16 => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 16) as i16;
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
        24 => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 24);
                let b = v.to_be_bytes();
                out.extend_from_slice(&[b[1], b[2], b[3]]);
            }
        }
        32 => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 32);
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
        _ => {}
    }
    file.write_all(&out)?;
    if pad == 1 {
        file.write_all(&[0u8])?;
    }
    for (id, payload) in &opts.aiff_extra_chunks {
        let Ok(sz) = u32::try_from(payload.len()) else {
            continue;
        };
        file.write_all(id)?;
        file.write_all(&sz.to_be_bytes())?;
        file.write_all(payload)?;
        if (sz & 1) == 1 {
            file.write_all(&[0u8])?;
        }
    }
    Ok(())
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[allow(dead_code)]
    fn stub_format(_args: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_aiff_decode_f80_be_arbitrary() {
        let bytes: [u8; 10] = kani::any();
        if let Ok(sr) = decode_f80_be(&bytes) {
            assert!(sr >= 1);
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    #[kani::unwind(66)]
    fn verify_aiff_encode_f80_be_bounded() {
        let rate: u32 = kani::any();
        kani::assume(rate <= crate::format::MAX_SAMPLE_RATE);
        let encoded = encode_f80_be(rate);
        if rate == 0 {
            assert_eq!(encoded, [0u8; 10]);
        } else {
            assert_eq!(decode_f80_be(&encoded).ok(), Some(rate));
        }
    }
}
