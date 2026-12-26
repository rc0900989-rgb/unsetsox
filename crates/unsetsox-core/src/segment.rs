//! Exact time/frame slicing and automatic silence-based segmentation (`split_silence`)
//! for AI datasets, speech preprocessing, and sample-pack chopping.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::codec::{decode_bytes, decode_file, resolve_input_format};
use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, FileFormat, FileFormatOptions, MAX_BUFFER_SAMPLES,
};
use crate::pipeline::AudioBuffer;
use crate::stream::{WavStreamReader, STREAM_CHUNK_FRAMES};
use crate::wav::parse_wav_layout;

/// Configuration for RMS-windowed silence segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitSilenceConfig {
    /// Silence threshold in dBFS (e.g. `-40.0`). Windows with RMS >= `threshold_db` are active.
    pub threshold_db: f64,
    /// Minimum contiguous silence duration (seconds) required to split two segments.
    pub min_silence_secs: f64,
    /// Minimum active segment duration (seconds); shorter bursts/clicks are discarded.
    pub min_speech_secs: f64,
    /// Natural padding (seconds) preserved on both sides of each segment without overlapping neighbors.
    pub keep_silence_secs: f64,
    /// Analysis window size in milliseconds (default `20.0`).
    pub frame_ms: f64,
    /// Analysis hop size in milliseconds (default `10.0`).
    pub hop_ms: f64,
}

impl Default for SplitSilenceConfig {
    fn default() -> Self {
        Self {
            threshold_db: -40.0,
            min_silence_secs: 0.3,
            min_speech_secs: 0.25,
            keep_silence_secs: 0.05,
            frame_ms: 20.0,
            hop_ms: 10.0,
        }
    }
}

/// Metadata describing a single non-silent segment detected by [`split_silence`].
#[derive(Debug, Clone, PartialEq)]
pub struct SilenceSegment {
    /// Zero-based segment index.
    pub index: usize,
    /// Inclusive start frame in the source buffer.
    pub start_frame: usize,
    /// Exclusive end frame in the source buffer.
    pub end_frame: usize,
    /// Start timestamp in seconds.
    pub start_secs: f64,
    /// End timestamp in seconds.
    pub end_secs: f64,
    /// Segment duration in seconds.
    pub duration_secs: f64,
    /// Maximum absolute sample peak in dBFS (`f64::NEG_INFINITY` for digital silence).
    pub peak_db: f64,
    /// Overall RMS energy in dBFS (`f64::NEG_INFINITY` for digital silence).
    pub rms_db: f64,
}

fn validate_slice_params(offset_secs: f64, duration_secs: Option<f64>) -> Result<()> {
    if !offset_secs.is_finite() || offset_secs < 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "offset_secs must be finite and >= 0, got {offset_secs}"
        )));
    }
    if let Some(dur) = duration_secs {
        if !dur.is_finite() || dur < 0.0 {
            return Err(CoreError::InvalidInput(format!(
                "duration_secs must be finite and >= 0, got {dur}"
            )));
        }
    }
    Ok(())
}

/// Decodes a time-bounded slice `[offset_secs, offset_secs + duration_secs)` from an audio file.
///
/// For WAV and RF64 files, seeks directly to `offset_secs` in O(1) and decodes only the
/// requested frames without reading the entire file into memory.
pub fn decode_file_slice(
    path: &Path,
    opts: &FileFormatOptions,
    offset_secs: f64,
    duration_secs: Option<f64>,
) -> Result<(AudioMetadata, AudioBuffer)> {
    validate_slice_params(offset_secs, duration_secs)?;

    let fmt = resolve_input_format(path, opts)?;
    if fmt == FileFormat::Wav {
        let mut reader = WavStreamReader::open(path)?;
        let meta = reader.metadata().clone();
        let audio_fmt = reader.format();
        let sr = f64::from(audio_fmt.sample_rate);
        let ch = usize::try_from(audio_fmt.channels)
            .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;

        let start_frame_u64 = (offset_secs * sr).round() as u64;
        let _ = reader.skip_frames(start_frame_u64)?;

        let max_frames: Option<usize> = match duration_secs {
            Some(dur) => {
                let raw = (dur * sr).round();
                if raw > (usize::MAX as f64) {
                    return Err(CoreError::LimitExceeded(
                        "requested slice duration exceeds addressable frame limit".to_string(),
                    ));
                }
                Some(raw as usize)
            }
            None => None,
        };

        let mut samples = Vec::new();
        if let Some(target_frames) = max_frames {
            let target_samples = target_frames.checked_mul(ch).ok_or_else(|| {
                CoreError::LimitExceeded("slice sample count overflow".to_string())
            })?;
            if target_samples > MAX_BUFFER_SAMPLES {
                return Err(CoreError::LimitExceeded(format!(
                    "requested slice {target_samples} samples exceeds limit {MAX_BUFFER_SAMPLES}"
                )));
            }
            samples
                .try_reserve_exact(target_samples)
                .map_err(|e| CoreError::LimitExceeded(format!("slice alloc failed: {e}")))?;
        }

        let mut chunk = Vec::new();
        chunk
            .try_reserve_exact(STREAM_CHUNK_FRAMES * ch)
            .map_err(|e| CoreError::LimitExceeded(format!("slice chunk alloc failed: {e}")))?;
        chunk.resize(STREAM_CHUNK_FRAMES * ch, 0.0);

        let mut frames_read: usize = 0;
        loop {
            if let Some(limit) = max_frames {
                if frames_read >= limit {
                    break;
                }
                let rem = limit - frames_read;
                let req = rem.min(STREAM_CHUNK_FRAMES);
                let got = reader.read_chunk_into(&mut chunk[..req * ch])?;
                if got == 0 {
                    break;
                }
                samples.extend_from_slice(&chunk[..got * ch]);
                frames_read = frames_read.saturating_add(got);
            } else {
                let got = reader.read_chunk_into(&mut chunk)?;
                if got == 0 {
                    break;
                }
                let new_len = samples.len().saturating_add(got * ch);
                if new_len > MAX_BUFFER_SAMPLES {
                    return Err(CoreError::LimitExceeded(format!(
                        "slice exceeded maximum buffer limit of {MAX_BUFFER_SAMPLES} samples"
                    )));
                }
                samples.extend_from_slice(&chunk[..got * ch]);
                frames_read = frames_read.saturating_add(got);
            }
        }

        let buf = AudioBuffer::from_interleaved(audio_fmt, samples)?;
        return Ok((meta, buf));
    }

    // Fallback for compressed/other formats: decode and exact-frame slice.
    let (meta, buf) = decode_file(path, opts)?;
    let sr = f64::from(buf.format().sample_rate);
    let start_frame = (offset_secs * sr).round() as usize;
    let max_frames = duration_secs.map(|d| (d * sr).round() as usize);
    let sliced = buf.slice_frames(start_frame, max_frames)?;
    Ok((meta, sliced))
}

/// Fast-path O(1) WAV/RF64 slice decoder producing `f32` samples directly with optional fused
/// mono downmixing and a single `read_exact` call (zero intermediate `f64` allocation).
///
/// Returns `Ok(None)` for non-WAV files or unsupported encodings so callers can fall back to
/// [`decode_file_slice`].
pub fn decode_wav_slice_f32(
    path: &Path,
    opts: &FileFormatOptions,
    offset_secs: f64,
    duration_secs: Option<f64>,
    mono: bool,
) -> Result<Option<(AudioFormat, Vec<f32>)>> {
    validate_slice_params(offset_secs, duration_secs)?;
    if resolve_input_format(path, opts)? != FileFormat::Wav {
        return Ok(None);
    }

    let mut file = File::open(path)?;
    let layout = parse_wav_layout(&mut file)?;
    let enc = layout.fmt.encoding;
    let bps = layout.fmt.bits_per_sample;
    let supported = matches!(
        (enc, bps),
        (Encoding::UnsignedInteger, 8)
            | (Encoding::SignedInteger, 16 | 24 | 32)
            | (Encoding::FloatingPoint, 32 | 64)
    );
    let frame_bytes = usize::from(layout.fmt.block_align);
    let ch = usize::try_from(layout.fmt.channels)
        .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;
    if !supported || frame_bytes == 0 || ch == 0 {
        return Ok(None);
    }

    let sr = f64::from(layout.fmt.sample_rate);
    let total_frames = layout.data_bytes / (frame_bytes as u64);
    let start_frame = ((offset_secs * sr).round() as u64).min(total_frames);
    let avail_frames = total_frames.saturating_sub(start_frame);

    let frames_u64 = match duration_secs {
        Some(dur) => ((dur * sr).round() as u64).min(avail_frames),
        None => avail_frames,
    };
    let frames = usize::try_from(frames_u64).map_err(|_| {
        CoreError::LimitExceeded("requested slice exceeds addressable frames".to_string())
    })?;

    let out_ch = if mono && ch > 1 { 1 } else { ch };
    let out_samples = frames
        .checked_mul(out_ch)
        .ok_or_else(|| CoreError::LimitExceeded("slice sample count overflow".to_string()))?;
    if out_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "requested slice {out_samples} samples exceeds limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let out_fmt = AudioFormat {
        sample_rate: layout.fmt.sample_rate,
        channels: out_ch as u32,
    };
    if frames == 0 {
        return Ok(Some((out_fmt, Vec::new())));
    }

    let seek_offset = layout
        .data_offset
        .checked_add(start_frame.saturating_mul(frame_bytes as u64))
        .ok_or_else(|| CoreError::LimitExceeded("WAV seek offset overflow".to_string()))?;
    file.seek(SeekFrom::Start(seek_offset))?;

    let bytes_to_read = frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| CoreError::LimitExceeded("WAV read byte count overflow".to_string()))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(bytes_to_read)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV raw alloc failed: {e}")))?;
    raw.resize(bytes_to_read, 0u8);
    file.read_exact(&mut raw)?;

    let mut out = Vec::new();
    out.try_reserve_exact(out_samples)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV f32 alloc failed: {e}")))?;
    out.resize(out_samples, 0.0_f32);

    const INV_U8: f32 = 1.0 / 128.0;
    const INV_I16: f32 = 1.0 / 32_768.0;
    const INV_I16_HALF: f32 = 0.5 / 32_768.0;
    const INV_I24: f32 = 1.0 / 8_388_608.0;
    const INV_I24_HALF: f32 = 0.5 / 8_388_608.0;
    const INV_I32: f32 = 1.0 / 2_147_483_648.0;

    if mono && ch == 2 {
        match (enc, bps) {
            (Encoding::SignedInteger, 16) => {
                for (dst, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    let l = f32::from(i16::from_le_bytes([c[0], c[1]]));
                    let r = f32::from(i16::from_le_bytes([c[2], c[3]]));
                    *dst = (l + r) * INV_I16_HALF;
                }
                return Ok(Some((out_fmt, out)));
            }
            (Encoding::SignedInteger, 24) => {
                for (dst, c) in out.iter_mut().zip(raw.chunks_exact(6)) {
                    let l = ((i32::from(c[2]) << 24)
                        | (i32::from(c[1]) << 16)
                        | (i32::from(c[0]) << 8))
                        >> 8;
                    let r = ((i32::from(c[5]) << 24)
                        | (i32::from(c[4]) << 16)
                        | (i32::from(c[3]) << 8))
                        >> 8;
                    *dst = (l as f32 + r as f32) * INV_I24_HALF;
                }
                return Ok(Some((out_fmt, out)));
            }
            (Encoding::FloatingPoint, 32) => {
                for (dst, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
                    let l = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let r = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    *dst = (l + r) * 0.5;
                }
                return Ok(Some((out_fmt, out)));
            }
            _ => {}
        }
    }

    let decode_all = |dst_buf: &mut [f32]| match (enc, bps) {
        (Encoding::UnsignedInteger, 8) => {
            for (d, &b) in dst_buf.iter_mut().zip(raw.iter()) {
                *d = (f32::from(b) - 128.0) * INV_U8;
            }
        }
        (Encoding::SignedInteger, 16) => {
            for (d, c) in dst_buf.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from(i16::from_le_bytes([c[0], c[1]])) * INV_I16;
            }
        }
        (Encoding::SignedInteger, 24) => {
            for (d, c) in dst_buf.iter_mut().zip(raw.chunks_exact(3)) {
                let v =
                    ((i32::from(c[2]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[0]) << 8))
                        >> 8;
                *d = (v as f32) * INV_I24;
            }
        }
        (Encoding::SignedInteger, 32) => {
            for (d, c) in dst_buf.iter_mut().zip(raw.chunks_exact(4)) {
                *d = (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32) * INV_I32;
            }
        }
        (Encoding::FloatingPoint, 32) => {
            for (d, c) in dst_buf.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        (Encoding::FloatingPoint, 64) => {
            for (d, c) in dst_buf.iter_mut().zip(raw.chunks_exact(8)) {
                *d = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
            }
        }
        _ => {}
    };

    if !mono || ch == 1 {
        decode_all(&mut out);
    } else {
        let total_in_samples = frames
            .checked_mul(ch)
            .ok_or_else(|| CoreError::LimitExceeded("WAV sample count overflow".to_string()))?;
        let mut tmp = Vec::new();
        tmp.try_reserve_exact(total_in_samples)
            .map_err(|e| CoreError::LimitExceeded(format!("WAV downmix alloc failed: {e}")))?;
        tmp.resize(total_in_samples, 0.0_f32);
        decode_all(&mut tmp);
        let inv_ch = 1.0_f32 / (ch as f32);
        for (dst, frame) in out.iter_mut().zip(tmp.chunks_exact(ch)) {
            let mut sum = 0.0_f32;
            for &s in frame {
                sum += s;
            }
            *dst = sum * inv_ch;
        }
    }

    Ok(Some((out_fmt, out)))
}

/// Raw uncompressed WAV/RF64 slice bytes read in a single I/O call, ready to decode
/// directly into an output `f32` byte buffer without intermediate `Vec<f32>` allocation.
pub struct RawWavSlice {
    pub raw: Vec<u8>,
    pub encoding: Encoding,
    pub bits_per_sample: u16,
    pub in_channels: usize,
    pub out_format: AudioFormat,
    pub frames: usize,
    pub mono: bool,
}

/// Reads a time-bounded slice from an uncompressed WAV/RF64 file into raw bytes in a single
/// `File::seek` + `read_exact` call. Returns `Ok(None)` for non-WAV or unsupported encodings.
pub fn read_wav_slice_raw(
    path: &Path,
    opts: &FileFormatOptions,
    offset_secs: f64,
    duration_secs: Option<f64>,
    mono: bool,
) -> Result<Option<RawWavSlice>> {
    validate_slice_params(offset_secs, duration_secs)?;
    if resolve_input_format(path, opts)? != FileFormat::Wav {
        return Ok(None);
    }

    let mut file = File::open(path)?;
    let layout = parse_wav_layout(&mut file)?;
    let enc = layout.fmt.encoding;
    let bps = layout.fmt.bits_per_sample;
    let supported = matches!(
        (enc, bps),
        (Encoding::UnsignedInteger, 8)
            | (Encoding::SignedInteger, 16 | 24 | 32)
            | (Encoding::FloatingPoint, 32 | 64)
    );
    let frame_bytes = usize::from(layout.fmt.block_align);
    let ch = usize::try_from(layout.fmt.channels)
        .map_err(|_| CoreError::LimitExceeded("channel count overflow".to_string()))?;
    if !supported || frame_bytes == 0 || ch == 0 {
        return Ok(None);
    }

    let sr = f64::from(layout.fmt.sample_rate);
    let total_frames = layout.data_bytes / (frame_bytes as u64);
    let start_frame = ((offset_secs * sr).round() as u64).min(total_frames);
    let avail_frames = total_frames.saturating_sub(start_frame);

    let frames_u64 = match duration_secs {
        Some(dur) => ((dur * sr).round() as u64).min(avail_frames),
        None => avail_frames,
    };
    let frames = usize::try_from(frames_u64).map_err(|_| {
        CoreError::LimitExceeded("requested slice exceeds addressable frames".to_string())
    })?;

    let out_ch = if mono && ch > 1 { 1 } else { ch };
    let out_samples = frames
        .checked_mul(out_ch)
        .ok_or_else(|| CoreError::LimitExceeded("slice sample count overflow".to_string()))?;
    if out_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::LimitExceeded(format!(
            "requested slice {out_samples} samples exceeds limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let out_format = AudioFormat {
        sample_rate: layout.fmt.sample_rate,
        channels: out_ch as u32,
    };
    if frames == 0 {
        return Ok(Some(RawWavSlice {
            raw: Vec::new(),
            encoding: enc,
            bits_per_sample: bps,
            in_channels: ch,
            out_format,
            frames: 0,
            mono,
        }));
    }

    let seek_offset = layout
        .data_offset
        .checked_add(start_frame.saturating_mul(frame_bytes as u64))
        .ok_or_else(|| CoreError::LimitExceeded("WAV seek offset overflow".to_string()))?;
    file.seek(SeekFrom::Start(seek_offset))?;

    let bytes_to_read = frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| CoreError::LimitExceeded("WAV read byte count overflow".to_string()))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(bytes_to_read)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV raw alloc failed: {e}")))?;
    raw.resize(bytes_to_read, 0u8);
    file.read_exact(&mut raw)?;

    Ok(Some(RawWavSlice {
        raw,
        encoding: enc,
        bits_per_sample: bps,
        in_channels: ch,
        out_format,
        frames,
        mono,
    }))
}

/// Decodes a [`RawWavSlice`] directly into a caller-provided little-endian `f32` byte slice
/// (e.g. a Python `bytearray`) with zero intermediate `Vec<f32>` allocation.
pub fn decode_raw_wav_to_f32_le_bytes(
    slice: &RawWavSlice,
    dst: &mut [u8],
    channels_first: bool,
) -> Result<()> {
    let ch = slice.in_channels;
    let out_ch = slice.out_format.channels as usize;
    let frames = slice.frames;
    let expected = frames
        .checked_mul(out_ch)
        .and_then(|s| s.checked_mul(4))
        .ok_or_else(|| CoreError::LimitExceeded("output byte length overflow".to_string()))?;
    if dst.len() != expected {
        return Err(CoreError::InvalidInput(format!(
            "destination buffer length {} != expected {}",
            dst.len(),
            expected
        )));
    }
    if frames == 0 {
        return Ok(());
    }

    const INV_U8: f32 = 1.0 / 128.0;
    const INV_I16: f32 = 1.0 / 32_768.0;
    const INV_I16_HALF: f32 = 0.5 / 32_768.0;
    const INV_I24: f32 = 1.0 / 8_388_608.0;
    const INV_I24_HALF: f32 = 0.5 / 8_388_608.0;
    const INV_I32: f32 = 1.0 / 2_147_483_648.0;

    let raw = &slice.raw;
    let enc = slice.encoding;
    let bps = slice.bits_per_sample;

    // Fastest path: already IEEE float32, no downmix, interleaved -> straight memcpy.
    if (!slice.mono || ch == 1)
        && (!channels_first || out_ch <= 1)
        && enc == Encoding::FloatingPoint
        && bps == 32
    {
        dst.copy_from_slice(raw);
        return Ok(());
    }

    // Fused stereo-to-mono direct to f32 bytes.
    if slice.mono && ch == 2 {
        match (enc, bps) {
            (Encoding::SignedInteger, 16) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(4)) {
                    let l = f32::from(i16::from_le_bytes([c[0], c[1]]));
                    let r = f32::from(i16::from_le_bytes([c[2], c[3]]));
                    d.copy_from_slice(&((l + r) * INV_I16_HALF).to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::SignedInteger, 24) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(6)) {
                    let l = ((i32::from(c[2]) << 24)
                        | (i32::from(c[1]) << 16)
                        | (i32::from(c[0]) << 8))
                        >> 8;
                    let r = ((i32::from(c[5]) << 24)
                        | (i32::from(c[4]) << 16)
                        | (i32::from(c[3]) << 8))
                        >> 8;
                    d.copy_from_slice(&(((l as f32) + (r as f32)) * INV_I24_HALF).to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::FloatingPoint, 32) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(8)) {
                    let l = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let r = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    d.copy_from_slice(&((l + r) * 0.5).to_le_bytes());
                }
                return Ok(());
            }
            _ => {}
        }
    }

    // Direct interleaved output (no downmix, no transpose).
    if (!slice.mono || ch == 1) && (!channels_first || out_ch <= 1) {
        match (enc, bps) {
            (Encoding::UnsignedInteger, 8) => {
                for (d, &b) in dst.chunks_exact_mut(4).zip(raw.iter()) {
                    d.copy_from_slice(&((f32::from(b) - 128.0) * INV_U8).to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::SignedInteger, 16) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(2)) {
                    let v = f32::from(i16::from_le_bytes([c[0], c[1]])) * INV_I16;
                    d.copy_from_slice(&v.to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::SignedInteger, 24) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(3)) {
                    let v = ((i32::from(c[2]) << 24)
                        | (i32::from(c[1]) << 16)
                        | (i32::from(c[0]) << 8))
                        >> 8;
                    d.copy_from_slice(&((v as f32) * INV_I24).to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::SignedInteger, 32) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(4)) {
                    let v = (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32) * INV_I32;
                    d.copy_from_slice(&v.to_le_bytes());
                }
                return Ok(());
            }
            (Encoding::FloatingPoint, 64) => {
                for (d, c) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(8)) {
                    let v =
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    d.copy_from_slice(&v.to_le_bytes());
                }
                return Ok(());
            }
            _ => {}
        }
    }

    // General fallback (planar transpose or >2ch mono downmix).
    let total_in = frames
        .checked_mul(ch)
        .ok_or_else(|| CoreError::LimitExceeded("WAV sample count overflow".to_string()))?;
    let mut tmp = Vec::new();
    tmp.try_reserve_exact(total_in)
        .map_err(|e| CoreError::LimitExceeded(format!("WAV decode alloc failed: {e}")))?;
    tmp.resize(total_in, 0.0_f32);
    match (enc, bps) {
        (Encoding::UnsignedInteger, 8) => {
            for (d, &b) in tmp.iter_mut().zip(raw.iter()) {
                *d = (f32::from(b) - 128.0) * INV_U8;
            }
        }
        (Encoding::SignedInteger, 16) => {
            for (d, c) in tmp.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from(i16::from_le_bytes([c[0], c[1]])) * INV_I16;
            }
        }
        (Encoding::SignedInteger, 24) => {
            for (d, c) in tmp.iter_mut().zip(raw.chunks_exact(3)) {
                let v =
                    ((i32::from(c[2]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[0]) << 8))
                        >> 8;
                *d = (v as f32) * INV_I24;
            }
        }
        (Encoding::SignedInteger, 32) => {
            for (d, c) in tmp.iter_mut().zip(raw.chunks_exact(4)) {
                *d = (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32) * INV_I32;
            }
        }
        (Encoding::FloatingPoint, 32) => {
            for (d, c) in tmp.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        (Encoding::FloatingPoint, 64) => {
            for (d, c) in tmp.iter_mut().zip(raw.chunks_exact(8)) {
                *d = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
            }
        }
        _ => {}
    }

    if slice.mono && ch > 1 {
        let inv_ch = 1.0_f32 / (ch as f32);
        for (d, frame) in dst.chunks_exact_mut(4).zip(tmp.chunks_exact(ch)) {
            let mut sum = 0.0_f32;
            for &s in frame {
                sum += s;
            }
            d.copy_from_slice(&(sum * inv_ch).to_le_bytes());
        }
    } else {
        let mut pos = 0usize;
        for c in 0..out_ch {
            for f in 0..frames {
                dst[pos..pos + 4].copy_from_slice(&tmp[f * out_ch + c].to_le_bytes());
                pos += 4;
            }
        }
    }
    Ok(())
}

/// Decodes a time-bounded slice `[offset_secs, offset_secs + duration_secs)` from in-memory bytes.
pub fn decode_bytes_slice(
    data: &[u8],
    opts: &FileFormatOptions,
    offset_secs: f64,
    duration_secs: Option<f64>,
) -> Result<(AudioMetadata, AudioBuffer)> {
    validate_slice_params(offset_secs, duration_secs)?;
    let (meta, buf) = decode_bytes(data, opts)?;
    if offset_secs == 0.0 && duration_secs.is_none() {
        return Ok((meta, buf));
    }
    let sr = f64::from(buf.format().sample_rate);
    let start_frame = (offset_secs * sr).round() as usize;
    let max_frames = duration_secs.map(|d| (d * sr).round() as usize);
    let sliced = buf.slice_frames(start_frame, max_frames)?;
    Ok((meta, sliced))
}

fn linear_to_db(val: f64) -> f64 {
    if val <= 0.0 || !val.is_finite() {
        f64::NEG_INFINITY
    } else {
        20.0 * val.log10()
    }
}

fn measure_segment_stats(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += s * s;
    }
    let rms = (sum_sq / (samples.len() as f64)).sqrt();
    (linear_to_db(peak), linear_to_db(rms))
}

/// Splits an `AudioBuffer` into non-silent segments using windowed RMS energy detection.
///
/// Adjacent silent gaps shorter than `cfg.min_silence_secs` are bridged; active islands
/// shorter than `cfg.min_speech_secs` are discarded; each surviving segment is padded by
/// up to `cfg.keep_silence_secs` on both sides without overlapping neighboring segments.
pub fn split_silence(
    buffer: &AudioBuffer,
    cfg: &SplitSilenceConfig,
) -> Result<Vec<SilenceSegment>> {
    if !cfg.threshold_db.is_finite() {
        return Err(CoreError::InvalidInput(
            "threshold_db must be finite".to_string(),
        ));
    }
    if !cfg.min_silence_secs.is_finite() || cfg.min_silence_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "min_silence_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.min_speech_secs.is_finite() || cfg.min_speech_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "min_speech_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.keep_silence_secs.is_finite() || cfg.keep_silence_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "keep_silence_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.frame_ms.is_finite() || cfg.frame_ms <= 0.0 {
        return Err(CoreError::InvalidInput(
            "frame_ms must be finite and > 0".to_string(),
        ));
    }
    if !cfg.hop_ms.is_finite() || cfg.hop_ms <= 0.0 {
        return Err(CoreError::InvalidInput(
            "hop_ms must be finite and > 0".to_string(),
        ));
    }

    let total_frames = buffer.frames();
    let fmt = buffer.format();
    let sr = f64::from(fmt.sample_rate);
    let ch = fmt.channels as usize;
    if total_frames == 0 || ch == 0 || fmt.sample_rate == 0 {
        return Ok(Vec::new());
    }

    let win_frames = ((cfg.frame_ms * sr / 1000.0).round() as usize).max(1);
    let hop_frames = ((cfg.hop_ms * sr / 1000.0).round() as usize).max(1);
    let thresh_sq = 10.0_f64.powf(cfg.threshold_db / 10.0);

    // 1. Classify each analysis window as active (above threshold) or silent.
    let samples = buffer.samples();
    let mut win_starts: Vec<usize> = Vec::new();
    let mut win_active: Vec<bool> = Vec::new();
    let mut pos = 0usize;
    while pos < total_frames {
        let end = (pos + win_frames).min(total_frames);
        let slice = &samples[pos * ch..end * ch];
        let mut sum_sq = 0.0_f64;
        for &s in slice {
            sum_sq += s * s;
        }
        let mean_sq = if slice.is_empty() {
            0.0
        } else {
            sum_sq / (slice.len() as f64)
        };
        win_starts.push(pos);
        win_active.push(mean_sq >= thresh_sq);
        pos = pos.saturating_add(hop_frames);
    }

    // 2. Collect raw active frame intervals [start, end).
    let mut raw_intervals: Vec<(usize, usize)> = Vec::new();
    let mut in_seg = false;
    let mut seg_start = 0usize;
    for (idx, &active) in win_active.iter().enumerate() {
        if active && !in_seg {
            seg_start = win_starts[idx];
            in_seg = true;
        } else if !active && in_seg {
            let seg_end = win_starts[idx].min(total_frames);
            raw_intervals.push((seg_start, seg_end));
            in_seg = false;
        }
    }
    if in_seg {
        raw_intervals.push((seg_start, total_frames));
    }

    if raw_intervals.is_empty() {
        return Ok(Vec::new());
    }

    // 3. Bridge silent gaps shorter than `min_silence_secs`.
    let min_silence_frames = (cfg.min_silence_secs * sr).round() as usize;
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_intervals.len());
    for (s, e) in raw_intervals {
        if let Some(last) = merged.last_mut() {
            if s.saturating_sub(last.1) < min_silence_frames {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    // 4. Filter out short bursts below `min_speech_secs`.
    let min_speech_frames = (cfg.min_speech_secs * sr).round() as usize;
    merged.retain(|&(s, e)| e.saturating_sub(s) >= min_speech_frames);

    if merged.is_empty() {
        return Ok(Vec::new());
    }

    // 5. Apply `keep_silence_secs` padding without overlapping adjacent segments.
    let pad_frames = (cfg.keep_silence_secs * sr).round() as usize;
    let mut padded: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
    for i in 0..merged.len() {
        let (s, e) = merged[i];
        let prev_limit = if i == 0 {
            0
        } else {
            let prev_end = merged[i - 1].1;
            prev_end + (s.saturating_sub(prev_end)) / 2
        };
        let next_limit = if i + 1 == merged.len() {
            total_frames
        } else {
            let next_start = merged[i + 1].0;
            e + (next_start.saturating_sub(e)) / 2
        };
        let ps = s.saturating_sub(pad_frames).max(prev_limit);
        let pe = e.saturating_add(pad_frames).min(next_limit);
        padded.push((ps, pe));
    }

    // 6. Build structured SilenceSegment reports.
    let mut out = Vec::with_capacity(padded.len());
    for (index, (start_frame, end_frame)) in padded.into_iter().enumerate() {
        let seg_slice = &samples[start_frame * ch..end_frame * ch];
        let (peak_db, rms_db) = measure_segment_stats(seg_slice);
        let start_secs = (start_frame as f64) / sr;
        let end_secs = (end_frame as f64) / sr;
        out.push(SilenceSegment {
            index,
            start_frame,
            end_frame,
            start_secs,
            end_secs,
            duration_secs: end_secs - start_secs,
            peak_db,
            rms_db,
        });
    }

    Ok(out)
}

/// Fast single-precision (`f32`) windowed RMS silence segmentation, avoiding `f64` allocation
/// on AI/Python preprocessing paths.
pub fn split_silence_f32(
    samples: &[f32],
    fmt: AudioFormat,
    cfg: &SplitSilenceConfig,
) -> Result<Vec<SilenceSegment>> {
    if !cfg.threshold_db.is_finite() {
        return Err(CoreError::InvalidInput(
            "threshold_db must be finite".to_string(),
        ));
    }
    if !cfg.min_silence_secs.is_finite() || cfg.min_silence_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "min_silence_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.min_speech_secs.is_finite() || cfg.min_speech_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "min_speech_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.keep_silence_secs.is_finite() || cfg.keep_silence_secs < 0.0 {
        return Err(CoreError::InvalidInput(
            "keep_silence_secs must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.frame_ms.is_finite() || cfg.frame_ms <= 0.0 {
        return Err(CoreError::InvalidInput(
            "frame_ms must be finite and > 0".to_string(),
        ));
    }
    if !cfg.hop_ms.is_finite() || cfg.hop_ms <= 0.0 {
        return Err(CoreError::InvalidInput(
            "hop_ms must be finite and > 0".to_string(),
        ));
    }

    let ch = fmt.channels as usize;
    if samples.is_empty() || ch == 0 || fmt.sample_rate == 0 {
        return Ok(Vec::new());
    }
    let total_frames = samples.len() / ch;
    let sr = f64::from(fmt.sample_rate);
    let win_frames = ((cfg.frame_ms * sr / 1000.0).round() as usize).max(1);
    let hop_frames = ((cfg.hop_ms * sr / 1000.0).round() as usize).max(1);
    let thresh_sq = 10.0_f64.powf(cfg.threshold_db / 10.0) as f32;

    let mut win_starts: Vec<usize> = Vec::with_capacity(total_frames / hop_frames + 1);
    let mut win_active: Vec<bool> = Vec::with_capacity(total_frames / hop_frames + 1);
    let mut pos = 0usize;
    while pos < total_frames {
        let end = (pos + win_frames).min(total_frames);
        let slice = &samples[pos * ch..end * ch];
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        let chunks = slice.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            s0 += c[0] * c[0];
            s1 += c[1] * c[1];
            s2 += c[2] * c[2];
            s3 += c[3] * c[3];
        }
        let mut sum_sq = (s0 + s1) + (s2 + s3);
        for &s in rem {
            sum_sq += s * s;
        }
        let mean_sq = if slice.is_empty() {
            0.0_f32
        } else {
            sum_sq / (slice.len() as f32)
        };
        win_starts.push(pos);
        win_active.push(mean_sq >= thresh_sq);
        pos = pos.saturating_add(hop_frames);
    }

    let mut raw_intervals: Vec<(usize, usize)> = Vec::new();
    let mut in_seg = false;
    let mut seg_start = 0usize;
    for (idx, &active) in win_active.iter().enumerate() {
        if active && !in_seg {
            seg_start = win_starts[idx];
            in_seg = true;
        } else if !active && in_seg {
            raw_intervals.push((seg_start, win_starts[idx].min(total_frames)));
            in_seg = false;
        }
    }
    if in_seg {
        raw_intervals.push((seg_start, total_frames));
    }
    if raw_intervals.is_empty() {
        return Ok(Vec::new());
    }

    let min_silence_frames = (cfg.min_silence_secs * sr).round() as usize;
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_intervals.len());
    for (s, e) in raw_intervals {
        if let Some(last) = merged.last_mut() {
            if s.saturating_sub(last.1) < min_silence_frames {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    let min_speech_frames = (cfg.min_speech_secs * sr).round() as usize;
    merged.retain(|&(s, e)| e.saturating_sub(s) >= min_speech_frames);
    if merged.is_empty() {
        return Ok(Vec::new());
    }

    let pad_frames = (cfg.keep_silence_secs * sr).round() as usize;
    let mut padded: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
    for i in 0..merged.len() {
        let (s, e) = merged[i];
        let prev_limit = if i == 0 {
            0
        } else {
            let prev_end = merged[i - 1].1;
            prev_end + (s.saturating_sub(prev_end)) / 2
        };
        let next_limit = if i + 1 == merged.len() {
            total_frames
        } else {
            let next_start = merged[i + 1].0;
            e + (next_start.saturating_sub(e)) / 2
        };
        padded.push((
            s.saturating_sub(pad_frames).max(prev_limit),
            e.saturating_add(pad_frames).min(next_limit),
        ));
    }

    let mut out = Vec::with_capacity(padded.len());
    for (index, (start_frame, end_frame)) in padded.into_iter().enumerate() {
        let seg_slice = &samples[start_frame * ch..end_frame * ch];
        let mut peak = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        for &s in seg_slice {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            let sf = f64::from(s);
            sum_sq += sf * sf;
        }
        let peak_db = linear_to_db(f64::from(peak));
        let rms_db = if seg_slice.is_empty() {
            f64::NEG_INFINITY
        } else {
            linear_to_db((sum_sq / (seg_slice.len() as f64)).sqrt())
        };
        let start_secs = (start_frame as f64) / sr;
        let end_secs = (end_frame as f64) / sr;
        out.push(SilenceSegment {
            index,
            start_frame,
            end_frame,
            start_secs,
            end_secs,
            duration_secs: end_secs - start_secs,
            peak_db,
            rms_db,
        });
    }

    Ok(out)
}

/// Extracts audio buffers corresponding to a list of [`SilenceSegment`] intervals.
pub fn extract_segments(
    buffer: &AudioBuffer,
    segments: &[SilenceSegment],
) -> Result<Vec<AudioBuffer>> {
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        let len = seg.end_frame.saturating_sub(seg.start_frame);
        out.push(buffer.slice_frames(seg.start_frame, Some(len))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::codec::encode_file;
    use crate::format::AudioFormat;

    fn make_segmented_buffer(sr: u32, ch: u32) -> Result<AudioBuffer> {
        // 0.5s silence | 0.6s tone | 0.5s silence | 0.8s tone | 0.5s silence = 2.9s
        let total_frames = (f64::from(sr) * 2.9).round() as usize;
        let mut samples = vec![0.0_f64; total_frames * (ch as usize)];
        let ranges = [
            (
                (0.5 * f64::from(sr)) as usize,
                (1.1 * f64::from(sr)) as usize,
            ),
            (
                (1.6 * f64::from(sr)) as usize,
                (2.4 * f64::from(sr)) as usize,
            ),
        ];
        for (start, end) in ranges {
            for f in start..end {
                let v = 0.5 * (2.0 * PI * 440.0 * (f as f64) / f64::from(sr)).sin();
                for c in 0..(ch as usize) {
                    samples[f * (ch as usize) + c] = v;
                }
            }
        }
        let fmt = AudioFormat::try_new(sr, ch)?;
        AudioBuffer::from_interleaved(fmt, samples)
    }

    #[test]
    fn split_silence_finds_two_clean_segments() -> Result<()> {
        let buf = make_segmented_buffer(16_000, 1)?;
        let cfg = SplitSilenceConfig {
            threshold_db: -35.0,
            min_silence_secs: 0.3,
            min_speech_secs: 0.2,
            keep_silence_secs: 0.05,
            frame_ms: 20.0,
            hop_ms: 10.0,
        };
        let segs = split_silence(&buf, &cfg)?;
        assert_eq!(segs.len(), 2);
        assert!((segs[0].start_secs - 0.45).abs() < 0.05);
        assert!((segs[0].end_secs - 1.15).abs() < 0.05);
        assert!((segs[1].start_secs - 1.55).abs() < 0.05);
        assert!((segs[1].end_secs - 2.45).abs() < 0.05);
        assert!(segs[0].peak_db > -8.0 && segs[0].peak_db < -5.0);

        let extracted = extract_segments(&buf, &segs)?;
        assert_eq!(extracted.len(), 2);
        assert_eq!(
            extracted[0].frames(),
            segs[0].end_frame - segs[0].start_frame
        );
        Ok(())
    }

    #[test]
    fn decode_file_slice_wav_exact_seek_matches_in_memory_slice() -> Result<()> {
        let buf = make_segmented_buffer(48_000, 2)?;
        let tmp_wav =
            std::env::temp_dir().join(format!("unsetsox_slice_test_{}.wav", std::process::id()));
        let opts = FileFormatOptions {
            file_format: Some(FileFormat::Wav),
            bits_per_sample: Some(16),
            ..Default::default()
        };
        encode_file(&tmp_wav, &buf, &opts)?;

        let (_, full) = decode_file(&tmp_wav, &FileFormatOptions::default())?;
        let (_, sliced) =
            decode_file_slice(&tmp_wav, &FileFormatOptions::default(), 0.5, Some(0.6))?;
        let expected = full.slice_frames(24_000, Some(28_800))?;

        assert_eq!(sliced.format(), expected.format());
        assert_eq!(sliced.frames(), expected.frames());
        assert_eq!(sliced.samples(), expected.samples());

        let _ = std::fs::remove_file(&tmp_wav);
        Ok(())
    }
}
