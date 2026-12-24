//! Strict, bounded-allocation WAV metadata reader, decoder, and encoder (M2).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, Endianness, FileFormat, FileFormatOptions,
    MAX_BUFFER_SAMPLES,
};
use crate::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64, AudioBuffer};

const WAV_FORMAT_PCM: u16 = 0x0001;
const WAV_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAV_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

const GUID_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

const GUID_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

const MAX_META_CHUNK_BYTES: u64 = 1024 * 1024;
const MAX_CHUNKS: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub(crate) struct WavFmt {
    pub(crate) channels: u32,
    pub(crate) sample_rate: u32,
    pub(crate) block_align: u16,
    pub(crate) bits_per_sample: u16,
    pub(crate) precision_bits: u32,
    pub(crate) encoding: Encoding,
}

#[derive(Debug, Clone)]
pub(crate) struct WavLayout {
    pub(crate) meta: AudioMetadata,
    pub(crate) data_offset: u64,
    pub(crate) data_bytes: u64,
    pub(crate) fmt: WavFmt,
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| CoreError::InvalidInput("truncated WAV fmt field (u16)".to_string()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| CoreError::InvalidInput("truncated WAV fmt field (u32)".to_string()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_fmt_chunk(payload: &[u8]) -> Result<WavFmt> {
    if payload.len() < 16 {
        return Err(CoreError::InvalidInput(format!(
            "WAV fmt chunk too short ({} bytes, expected >= 16)",
            payload.len()
        )));
    }

    let raw_tag = read_u16_le(payload, 0)?;
    let channels = u32::from(read_u16_le(payload, 2)?);
    let sample_rate = read_u32_le(payload, 4)?;
    let block_align = read_u16_le(payload, 12)?;
    let bits_per_sample = read_u16_le(payload, 14)?;

    let _ = AudioFormat::try_new(sample_rate, channels)?;

    if bits_per_sample == 0 || bits_per_sample > 64 || bits_per_sample % 8 != 0 {
        return Err(CoreError::InvalidInput(format!(
            "unsupported or invalid WAV bits per sample: {bits_per_sample}"
        )));
    }

    let expected_align = channels
        .checked_mul(u32::from(bits_per_sample / 8))
        .ok_or_else(|| CoreError::InvalidInput("WAV block_align overflow".to_string()))?;
    if u32::from(block_align) != expected_align {
        return Err(CoreError::InvalidInput(format!(
            "WAV block_align mismatch: header={block_align}, expected={expected_align}"
        )));
    }

    let (encoding, precision_bits) = match raw_tag {
        WAV_FORMAT_PCM => {
            let enc = if bits_per_sample == 8 {
                Encoding::UnsignedInteger
            } else {
                Encoding::SignedInteger
            };
            (enc, u32::from(bits_per_sample))
        }
        WAV_FORMAT_IEEE_FLOAT => {
            if bits_per_sample != 32 && bits_per_sample != 64 {
                return Err(CoreError::InvalidInput(format!(
                    "invalid IEEE float WAV bit depth: {bits_per_sample}"
                )));
            }
            (Encoding::FloatingPoint, u32::from(bits_per_sample))
        }
        WAV_FORMAT_EXTENSIBLE => {
            if payload.len() < 40 {
                return Err(CoreError::InvalidInput(
                    "WAVE_FORMAT_EXTENSIBLE fmt chunk shorter than 40 bytes".to_string(),
                ));
            }
            let valid_bits = read_u16_le(payload, 18)?;
            let subformat = payload
                .get(24..40)
                .ok_or_else(|| CoreError::InvalidInput("truncated extensible GUID".to_string()))?;
            let precision = if valid_bits == 0 {
                u32::from(bits_per_sample)
            } else {
                u32::from(valid_bits.min(bits_per_sample))
            };
            if subformat == GUID_SUBTYPE_PCM {
                let enc = if bits_per_sample == 8 {
                    Encoding::UnsignedInteger
                } else {
                    Encoding::SignedInteger
                };
                (enc, precision)
            } else if subformat == GUID_SUBTYPE_IEEE_FLOAT {
                (Encoding::FloatingPoint, precision)
            } else {
                return Err(CoreError::Unsupported(
                    "unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID".to_string(),
                ));
            }
        }
        other => {
            return Err(CoreError::Unsupported(format!(
                "unsupported WAV format tag: 0x{other:04x}"
            )));
        }
    };

    Ok(WavFmt {
        channels,
        sample_rate,
        block_align,
        bits_per_sample,
        precision_bits,
        encoding,
    })
}

/// Parsed RF64 `ds64` chunk (EBU Tech 3306) for >4 GiB WAV containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rf64Ds64 {
    pub(crate) riff_size: u64,
    pub(crate) data_size: u64,
    pub(crate) sample_count: u64,
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| CoreError::InvalidInput("WAV u64 offset overflow".to_string()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| CoreError::InvalidInput("truncated WAV ds64 field (u64)".to_string()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

pub(crate) fn parse_ds64_chunk(payload: &[u8]) -> Result<Rf64Ds64> {
    if payload.len() < 28 {
        return Err(CoreError::InvalidInput(format!(
            "RF64 ds64 chunk too short ({} bytes, expected >= 28)",
            payload.len()
        )));
    }
    let riff_size = read_u64_le(payload, 0)?;
    let data_size = read_u64_le(payload, 8)?;
    let sample_count = read_u64_le(payload, 16)?;
    let table_len = read_u32_le(payload, 24)?;
    let table_bytes = u64::from(table_len)
        .checked_mul(12)
        .ok_or_else(|| CoreError::InvalidInput("RF64 ds64 table size overflow".to_string()))?;
    let min_len = 28u64
        .checked_add(table_bytes)
        .ok_or_else(|| CoreError::InvalidInput("RF64 ds64 total size overflow".to_string()))?;
    if min_len > payload.len() as u64 {
        return Err(CoreError::InvalidInput(format!(
            "truncated RF64 ds64 table: needs {min_len} bytes, chunk has {}",
            payload.len()
        )));
    }
    if riff_size < 4 {
        return Err(CoreError::InvalidInput(format!(
            "invalid RF64 ds64 riff_size: {riff_size}"
        )));
    }
    Ok(Rf64Ds64 {
        riff_size,
        data_size,
        sample_count,
    })
}

fn info_tag_to_soxi_key(tag: &[u8]) -> Option<&'static str> {
    match tag {
        b"INAM" => Some("Title"),
        b"IART" => Some("Artist"),
        b"IPRD" => Some("Album"),
        b"ICRD" => Some("Year"),
        b"ICMT" => Some("Comment"),
        b"IGNR" => Some("Genre"),
        b"ITRK" => Some("Tracknumber"),
        _ => None,
    }
}

fn soxi_key_to_info_tag(key: &str) -> Option<&'static [u8; 4]> {
    match key.to_ascii_lowercase().as_str() {
        "title" => Some(b"INAM"),
        "artist" => Some(b"IART"),
        "album" => Some(b"IPRD"),
        "year" | "date" => Some(b"ICRD"),
        "comment" | "description" => Some(b"ICMT"),
        "genre" => Some(b"IGNR"),
        "tracknumber" | "track" => Some(b"ITRK"),
        _ => None,
    }
}

pub(crate) fn build_list_info_chunk(annotations: &[(String, String)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (k, v) in annotations {
        if v.is_empty() {
            continue;
        }
        let Some(tag) = soxi_key_to_info_tag(k) else {
            continue;
        };
        let val_bytes = v.as_bytes();
        let Ok(raw_len) = u32::try_from(val_bytes.len().saturating_add(1)) else {
            continue;
        };
        body.extend_from_slice(tag);
        body.extend_from_slice(&raw_len.to_le_bytes());
        body.extend_from_slice(val_bytes);
        body.push(0u8);
        if (raw_len & 1) == 1 {
            body.push(0u8);
        }
    }
    if body.is_empty() {
        return Vec::new();
    }
    let Ok(list_size) = u32::try_from(4usize.saturating_add(body.len())) else {
        return Vec::new();
    };
    let mut chunk = Vec::with_capacity(12 + body.len());
    chunk.extend_from_slice(b"LIST");
    chunk.extend_from_slice(&list_size.to_le_bytes());
    chunk.extend_from_slice(b"INFO");
    chunk.extend_from_slice(&body);
    chunk
}

fn parse_list_info_chunk(payload: &[u8], out: &mut Vec<(String, String)>) {
    if payload.len() < 4 || payload.get(0..4) != Some(b"INFO") {
        return;
    }
    let mut pos = 4usize;
    while let Some(header) = payload.get(pos..pos.saturating_add(8)) {
        let tag = &header[0..4];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        pos = pos.saturating_add(8);
        let raw_val = match payload.get(pos..pos.saturating_add(size)) {
            Some(v) => v,
            None => break,
        };
        if let Some(key) = info_tag_to_soxi_key(tag) {
            let trimmed_end = raw_val
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(raw_val.len());
            if let Ok(text) = std::str::from_utf8(&raw_val[..trimmed_end]) {
                let value = text.trim();
                if !value.is_empty() {
                    out.push((key.to_string(), value.to_string()));
                }
            }
        }
        let padded = size.saturating_add(size & 1);
        pos = pos.saturating_add(padded);
    }
}

fn read_bounded_chunk<R: Read>(
    file: &mut R,
    size: u64,
    limit: u64,
    label: &str,
) -> Result<Vec<u8>> {
    if size > limit {
        return Err(CoreError::LimitExceeded(format!(
            "WAV {label} chunk too large ({size} bytes, limit {limit})"
        )));
    }
    let size_usize = usize::try_from(size)
        .map_err(|_| CoreError::LimitExceeded(format!("{label} chunk size overflows usize")))?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(size_usize)
        .map_err(|e| CoreError::LimitExceeded(format!("allocation failed: {e}")))?;
    Read::by_ref(file).take(size).read_to_end(&mut payload)?;
    if payload.len() != size_usize {
        return Err(CoreError::InvalidInput(format!(
            "truncated WAV {label} chunk: expected {size_usize} bytes, got {}",
            payload.len()
        )));
    }
    Ok(payload)
}

pub(crate) fn parse_wav_layout<R: Read + Seek>(file: &mut R) -> Result<WavLayout> {
    let file_size = file.seek(SeekFrom::End(0))?;
    if file_size < 12 {
        return Err(CoreError::InvalidInput(format!(
            "WAV file too small ({file_size} bytes, minimum RIFF header is 12)"
        )));
    }

    file.seek(SeekFrom::Start(0))?;
    let mut riff_header = [0u8; 12];
    file.read_exact(&mut riff_header)?;
    let is_rf64 = &riff_header[0..4] == b"RF64";
    if (&riff_header[0..4] != b"RIFF" && !is_rf64) || &riff_header[8..12] != b"WAVE" {
        return Err(CoreError::InvalidInput(
            "missing RIFF/RF64 WAVE signature".to_string(),
        ));
    }

    let declared_riff_size = u64::from(u32::from_le_bytes([
        riff_header[4],
        riff_header[5],
        riff_header[6],
        riff_header[7],
    ]));
    if !is_rf64 {
        if declared_riff_size < 4 {
            return Err(CoreError::InvalidInput(format!(
                "invalid RIFF chunk size: {declared_riff_size}"
            )));
        }
        let expected_end = declared_riff_size
            .checked_add(8)
            .ok_or_else(|| CoreError::InvalidInput("RIFF size overflow".to_string()))?;
        if expected_end > file_size {
            return Err(CoreError::InvalidInput(format!(
                "truncated WAV file: header declares {expected_end} bytes, file has {file_size}"
            )));
        }
    }

    let mut ds64: Option<Rf64Ds64> = None;
    let mut fmt: Option<WavFmt> = None;
    let mut data_info: Option<(u64, u64)> = None;
    let mut annotations = Vec::new();
    let mut offset = 12u64;
    let mut chunks_seen = 0usize;

    while offset + 8 <= file_size {
        chunks_seen += 1;
        if chunks_seen > MAX_CHUNKS {
            return Err(CoreError::LimitExceeded(
                "WAV file exceeds maximum allowed chunk count".to_string(),
            ));
        }

        file.seek(SeekFrom::Start(offset))?;
        let mut chunk_hdr = [0u8; 8];
        file.read_exact(&mut chunk_hdr)?;
        let id = [chunk_hdr[0], chunk_hdr[1], chunk_hdr[2], chunk_hdr[3]];
        let raw_size = u64::from(u32::from_le_bytes([
            chunk_hdr[4],
            chunk_hdr[5],
            chunk_hdr[6],
            chunk_hdr[7],
        ]));
        let size = if is_rf64 && &id == b"data" && raw_size == u64::from(u32::MAX) {
            ds64.ok_or_else(|| {
                CoreError::InvalidInput(
                    "RF64 'data' chunk requires preceding 'ds64' chunk".to_string(),
                )
            })?
            .data_size
        } else {
            raw_size
        };
        let payload_start = offset
            .checked_add(8)
            .ok_or_else(|| CoreError::InvalidInput("WAV chunk offset overflow".to_string()))?;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| CoreError::InvalidInput("WAV chunk size overflow".to_string()))?;
        if payload_end > file_size {
            return Err(CoreError::InvalidInput(format!(
                "truncated WAV chunk '{}': needs {payload_end} bytes, file has {file_size}",
                String::from_utf8_lossy(&id)
            )));
        }

        match &id {
            b"ds64" => {
                let payload = read_bounded_chunk(file, size, MAX_META_CHUNK_BYTES, "ds64")?;
                let parsed = parse_ds64_chunk(&payload)?;
                let expected_end = parsed
                    .riff_size
                    .checked_add(8)
                    .ok_or_else(|| CoreError::InvalidInput("RF64 size overflow".to_string()))?;
                if expected_end > file_size {
                    return Err(CoreError::InvalidInput(format!(
                        "truncated RF64 WAV: ds64 declares {expected_end} bytes, file has {file_size}"
                    )));
                }
                ds64 = Some(parsed);
            }
            b"fmt " => {
                let payload = read_bounded_chunk(file, size, MAX_META_CHUNK_BYTES, "fmt ")?;
                fmt = Some(parse_fmt_chunk(&payload)?);
            }
            b"data" => {
                data_info = Some((payload_start, size));
            }
            b"LIST" if size <= MAX_META_CHUNK_BYTES => {
                if let Ok(payload) = read_bounded_chunk(file, size, MAX_META_CHUNK_BYTES, "LIST") {
                    parse_list_info_chunk(&payload, &mut annotations);
                }
            }
            _ => {}
        }

        let padded = size.saturating_add(size & 1);
        offset = payload_start
            .checked_add(padded)
            .ok_or_else(|| CoreError::InvalidInput("WAV next chunk offset overflow".to_string()))?;
    }

    let fmt =
        fmt.ok_or_else(|| CoreError::InvalidInput("WAV file missing 'fmt ' chunk".to_string()))?;
    let (data_offset, data_bytes) = data_info
        .ok_or_else(|| CoreError::InvalidInput("WAV file missing 'data' chunk".to_string()))?;

    let frame_bytes = u64::from(fmt.block_align);
    if frame_bytes == 0 {
        return Err(CoreError::InvalidInput(
            "WAV block_align cannot be zero".to_string(),
        ));
    }
    let total_frames = data_bytes / frame_bytes;

    Ok(WavLayout {
        meta: AudioMetadata {
            file_format: FileFormat::Wav,
            sample_rate: fmt.sample_rate,
            channels: fmt.channels,
            precision_bits: fmt.precision_bits,
            bits_per_sample: u32::from(fmt.bits_per_sample),
            total_frames: Some(total_frames),
            file_size,
            encoding: fmt.encoding,
            endianness: Some(Endianness::Little),
            annotations,
            aiff_extra_chunks: Vec::new(),
        },
        data_offset,
        data_bytes,
        fmt,
    })
}

/// Inspects a WAV file's header and metadata with strict bounds checks.
pub fn inspect_wav(path: &Path) -> Result<AudioMetadata> {
    let mut file = File::open(path)?;
    Ok(parse_wav_layout(&mut file)?.meta)
}

/// Inspects an in-memory WAV/RF64 byte slice with strict bounds checks.
pub fn inspect_wav_bytes(bytes: &[u8]) -> Result<AudioMetadata> {
    let mut cursor = std::io::Cursor::new(bytes);
    Ok(parse_wav_layout(&mut cursor)?.meta)
}

/// Decodes a WAV file into the unified `f64` pipeline buffer.
pub fn decode_wav(path: &Path) -> Result<(AudioMetadata, AudioBuffer)> {
    let mut file = File::open(path)?;
    decode_wav_reader(&mut file)
}

/// Decodes an in-memory WAV/RF64 byte slice into the unified `f64` pipeline buffer.
pub fn decode_wav_bytes(bytes: &[u8]) -> Result<(AudioMetadata, AudioBuffer)> {
    let mut cursor = std::io::Cursor::new(bytes);
    decode_wav_reader(&mut cursor)
}

/// Decodes a WAV/RF64 stream from any `Read + Seek` source.
pub fn decode_wav_reader<R: Read + Seek>(file: &mut R) -> Result<(AudioMetadata, AudioBuffer)> {
    let layout = parse_wav_layout(file)?;
    let fmt = layout.fmt;
    let bps = u32::from(fmt.bits_per_sample);
    let bytes_per_sample = (bps / 8) as usize;
    let total_samples_u64 = layout.data_bytes / (bytes_per_sample as u64);
    let total_samples = usize::try_from(total_samples_u64)
        .map_err(|_| CoreError::LimitExceeded("WAV sample count overflow".to_string()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "WAV has {total_samples} samples, exceeding limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let total_frames = total_samples / (fmt.channels as usize);
    let usable_bytes = total_frames * (fmt.block_align as usize);

    file.seek(SeekFrom::Start(layout.data_offset))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(usable_bytes)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV buffer alloc failed: {e}")))?;
    Read::by_ref(file)
        .take(usable_bytes as u64)
        .read_to_end(&mut raw)?;
    if raw.len() != usable_bytes {
        return Err(CoreError::InvalidInput(format!(
            "truncated WAV audio payload: expected {usable_bytes} bytes, got {}",
            raw.len()
        )));
    }

    let mut samples = Vec::new();
    let sample_count = total_frames * (fmt.channels as usize);
    samples
        .try_reserve_exact(sample_count)
        .map_err(|e| CoreError::LimitExceeded(format!("f64 buffer alloc failed: {e}")))?;

    match (fmt.encoding, bps) {
        (Encoding::UnsignedInteger, 8) => {
            for &b in &raw {
                samples.push((f64::from(b) - 128.0) / 128.0);
            }
        }
        (Encoding::SignedInteger, 16) => {
            for chunk in raw.chunks_exact(2) {
                let v = i16::from_le_bytes([chunk[0], chunk[1]]);
                samples.push(signed_pcm_to_f64(i32::from(v), 16));
            }
        }
        (Encoding::SignedInteger, 24) => {
            for chunk in raw.chunks_exact(3) {
                let raw_i32 = (i32::from(chunk[2]) << 24)
                    | (i32::from(chunk[1]) << 16)
                    | (i32::from(chunk[0]) << 8);
                samples.push(signed_pcm_to_f64(raw_i32 >> 8, 24));
            }
        }
        (Encoding::SignedInteger, 32) => {
            for chunk in raw.chunks_exact(4) {
                let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                samples.push(signed_pcm_to_f64(v, 32));
            }
        }
        (Encoding::FloatingPoint, 32) => {
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                samples.push(f64::from(v));
            }
        }
        (Encoding::FloatingPoint, 64) => {
            for chunk in raw.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                samples.push(v);
            }
        }
        _ => {
            return Err(CoreError::Unsupported(format!(
                "unsupported WAV decoding format: {:?} {bps}-bit",
                fmt.encoding
            )));
        }
    }

    let audio_fmt = AudioFormat::try_new(fmt.sample_rate, fmt.channels)?;
    let buf = AudioBuffer::from_interleaved(audio_fmt, samples)?;
    Ok((layout.meta, buf))
}

/// Encodes an `AudioBuffer` into a WAV file (16/24/32-bit PCM or 32/64-bit IEEE float),
/// automatically switching to RF64 (`RF64`/`ds64`) when the payload exceeds the 4 GiB RIFF limit.
pub fn encode_wav(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let mut file = File::create(path)?;
    encode_wav_inner(&mut file, buffer, opts, false)
}

/// Encodes an `AudioBuffer` into an in-memory WAV byte buffer.
pub fn encode_wav_bytes(buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    encode_wav_inner(&mut out, buffer, opts, false)?;
    Ok(out)
}

fn encode_wav_inner<W: Write>(
    file: &mut W,
    buffer: &AudioBuffer,
    opts: &FileFormatOptions,
    force_rf64: bool,
) -> Result<()> {
    let bits = opts.bits_per_sample.unwrap_or(16);
    let encoding = opts.encoding.unwrap_or(match bits {
        8 => Encoding::UnsignedInteger,
        _ => Encoding::SignedInteger,
    });
    let (format_tag, valid_bits) = match (encoding, bits) {
        (Encoding::UnsignedInteger, 8) => (WAV_FORMAT_PCM, 8u16),
        (Encoding::SignedInteger, 16 | 24 | 32) => (WAV_FORMAT_PCM, bits as u16),
        (Encoding::FloatingPoint, 32 | 64) => (WAV_FORMAT_IEEE_FLOAT, bits as u16),
        _ => {
            return Err(CoreError::Unsupported(format!(
                "unsupported WAV output encoding: {:?} {bits}-bit",
                encoding
            )));
        }
    };

    let fmt = buffer.format();
    let channels = fmt.channels as u16;
    let block_align = channels * (valid_bits / 8);
    let byte_rate = fmt.sample_rate * u32::from(block_align);
    let data_bytes_u64 = (buffer.samples().len() as u64) * u64::from(valid_bits / 8);
    let data_pad = data_bytes_u64 & 1;
    let list_chunk = build_list_info_chunk(&opts.metadata_annotations);
    let list_len = list_chunk.len() as u64;
    let std_riff_size = 36u64
        .saturating_add(data_bytes_u64)
        .saturating_add(data_pad)
        .saturating_add(list_len);
    let use_rf64 = force_rf64 || std_riff_size > u64::from(u32::MAX);

    if use_rf64 {
        // RF64 header (12) + ds64 chunk (8 + 28 = 36) + fmt (24) + data header (8) + payload + pad + LIST
        let rf64_riff_size = 4u64
            .saturating_add(36)
            .saturating_add(24)
            .saturating_add(8)
            .saturating_add(data_bytes_u64)
            .saturating_add(data_pad)
            .saturating_add(list_len);
        file.write_all(b"RF64")?;
        file.write_all(&u32::MAX.to_le_bytes())?;
        file.write_all(b"WAVE")?;

        file.write_all(b"ds64")?;
        file.write_all(&28u32.to_le_bytes())?;
        file.write_all(&rf64_riff_size.to_le_bytes())?;
        file.write_all(&data_bytes_u64.to_le_bytes())?;
        file.write_all(&(buffer.frames() as u64).to_le_bytes())?;
        file.write_all(&0u32.to_le_bytes())?; // tableLength = 0
    } else {
        file.write_all(b"RIFF")?;
        file.write_all(&(std_riff_size as u32).to_le_bytes())?;
        file.write_all(b"WAVE")?;
    }

    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&format_tag.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&fmt.sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&valid_bits.to_le_bytes())?;

    file.write_all(b"data")?;
    if use_rf64 {
        file.write_all(&u32::MAX.to_le_bytes())?;
    } else {
        file.write_all(&(data_bytes_u64 as u32).to_le_bytes())?;
    }

    let byte_len = usize::try_from(data_bytes_u64)
        .map_err(|_| CoreError::LimitExceeded("WAV payload exceeds usize".to_string()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(byte_len)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV encode buffer failed: {e}")))?;

    match (encoding, bits) {
        (Encoding::UnsignedInteger, 8) => {
            for &s in buffer.samples() {
                let v = ((s.clamp(-1.0, 1.0) * 128.0) + 128.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                out.push(v);
            }
        }
        (Encoding::SignedInteger, 16) => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 16) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        (Encoding::SignedInteger, 24) => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 24);
                let b = v.to_le_bytes();
                out.extend_from_slice(&[b[0], b[1], b[2]]);
            }
        }
        (Encoding::SignedInteger, 32) => {
            for &s in buffer.samples() {
                let v = f64_to_signed_pcm(s, 32);
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        (Encoding::FloatingPoint, 32) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&(s as f32).to_le_bytes());
            }
        }
        (Encoding::FloatingPoint, 64) => {
            for &s in buffer.samples() {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        _ => {}
    }

    file.write_all(&out)?;
    if data_pad == 1 {
        file.write_all(&[0u8])?;
    }
    if !list_chunk.is_empty() {
        file.write_all(&list_chunk)?;
    }
    Ok(())
}

/// Encodes an `AudioBuffer` explicitly as an RF64 (`RF64`/`ds64`) WAV container.
pub fn encode_wav_rf64(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let mut file = File::create(path)?;
    encode_wav_inner(&mut file, buffer, opts, true)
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
    fn verify_wav_parse_fmt_16b_arbitrary() {
        let buf: [u8; 16] = kani::any();
        if let Ok(fmt) = parse_fmt_chunk(&buf) {
            assert!(fmt.channels >= 1 && fmt.channels <= crate::format::MAX_CHANNELS);
            assert!(fmt.sample_rate >= 1 && fmt.sample_rate <= crate::format::MAX_SAMPLE_RATE);
            assert!(
                fmt.bits_per_sample > 0
                    && fmt.bits_per_sample <= 64
                    && fmt.bits_per_sample % 8 == 0
            );
            assert!(fmt.block_align > 0);
            assert_eq!(
                u32::from(fmt.block_align),
                fmt.channels * u32::from(fmt.bits_per_sample / 8)
            );
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_wav_parse_fmt_40b_extensible_arbitrary() {
        let buf: [u8; 40] = kani::any();
        if let Ok(fmt) = parse_fmt_chunk(&buf) {
            assert!(fmt.channels >= 1 && fmt.channels <= crate::format::MAX_CHANNELS);
            assert!(fmt.sample_rate >= 1 && fmt.sample_rate <= crate::format::MAX_SAMPLE_RATE);
            assert!(fmt.block_align > 0);
            assert!(fmt.precision_bits <= u32::from(fmt.bits_per_sample));
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_wav_parse_fmt_truncated_arbitrary() {
        let buf: [u8; 15] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 15);
        assert!(parse_fmt_chunk(&buf[..len]).is_err());
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_wav_parse_ds64_arbitrary() {
        let buf: [u8; 40] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 40);
        if let Ok(ds64) = parse_ds64_chunk(&buf[..len]) {
            assert!(len >= 28);
            assert!(ds64.riff_size >= 4);
        }
    }
}
