//! Pure-Rust read-only MP3, OGG (Vorbis), and M4A (AAC / ALAC) inspector and decoder via `symphonia`.
//!
//! Encoding MP3/OGG/M4A is intentionally out of scope (`CoreError::Unsupported`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{
    CodecParameters, DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_ALAC, CODEC_TYPE_MP3,
    CODEC_TYPE_VORBIS,
};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, AudioMetadata, Encoding, FileFormat, MAX_BUFFER_SAMPLES};
use crate::pipeline::AudioBuffer;

type ProbedStream = (
    Box<dyn symphonia::core::formats::FormatReader>,
    u32,
    CodecParameters,
    u64,
);

/// Shields callers against rare upstream panics inside third-party compressed decoders
/// (e.g. `symphonia-codec-aac` ADTS overflow on adversarial/corrupt byte streams).
fn guard_symphonia<T, F>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(_) => Err(CoreError::InvalidInput(
            "corrupt compressed audio stream rejected by decoder panic guard".to_string(),
        )),
    }
}

fn open_probed_source(
    source: Box<dyn symphonia::core::io::MediaSource>,
    file_size: u64,
    label: &str,
    expected_fmt: FileFormat,
) -> Result<ProbedStream> {
    let mss = MediaSourceStream::new(source, Default::default());

    let mut hint = Hint::new();
    match expected_fmt {
        FileFormat::Mp3 => {
            hint.with_extension("mp3");
        }
        FileFormat::Ogg => {
            hint.with_extension("ogg");
        }
        FileFormat::M4a => {
            hint.with_extension("m4a");
        }
        _ => {}
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .map_err(|e| CoreError::InvalidInput(format!("failed to probe '{label}': {e}")))?;

    let format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| CoreError::InvalidInput("no supported audio track found".to_string()))?;

    let codec_params = track.codec_params.clone();
    let track_id = track.id;

    match codec_params.codec {
        CODEC_TYPE_MP3 | CODEC_TYPE_VORBIS | CODEC_TYPE_AAC | CODEC_TYPE_ALAC => {}
        other => {
            return Err(CoreError::Unsupported(format!(
                "unsupported codec type {other:?} in '{label}'"
            )));
        }
    }

    Ok((format, track_id, codec_params, file_size))
}

fn open_probed(path: &Path, expected_fmt: FileFormat) -> Result<ProbedStream> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let label = path.display().to_string();
    open_probed_source(Box::new(file), file_size, &label, expected_fmt)
}

fn open_probed_bytes(bytes: &[u8], expected_fmt: FileFormat) -> Result<ProbedStream> {
    let file_size = bytes.len() as u64;
    let cursor = std::io::Cursor::new(bytes.to_vec());
    open_probed_source(Box::new(cursor), file_size, "<memory>", expected_fmt)
}

fn build_metadata(
    expected_fmt: FileFormat,
    codec_params: &CodecParameters,
    file_size: u64,
    decoded_frames: Option<u64>,
    override_sr: Option<u32>,
    override_ch: Option<u32>,
) -> Result<AudioMetadata> {
    let sample_rate = codec_params
        .sample_rate
        .or(override_sr)
        .ok_or_else(|| CoreError::InvalidInput("missing sample rate in stream".to_string()))?;
    let channels = codec_params
        .channels
        .map(|c| c.count() as u32)
        .or(override_ch)
        .ok_or_else(|| CoreError::InvalidInput("missing channel layout in stream".to_string()))?;
    let _ = AudioFormat::try_new(sample_rate, channels)?;

    let (file_format, encoding) = match codec_params.codec {
        CODEC_TYPE_MP3 => (FileFormat::Mp3, Encoding::Mp3),
        CODEC_TYPE_VORBIS => (FileFormat::Ogg, Encoding::Vorbis),
        CODEC_TYPE_AAC => (FileFormat::M4a, Encoding::Aac),
        CODEC_TYPE_ALAC => (FileFormat::M4a, Encoding::Alac),
        _ => (
            expected_fmt,
            match expected_fmt {
                FileFormat::Mp3 => Encoding::Mp3,
                FileFormat::M4a => Encoding::Aac,
                _ => Encoding::Vorbis,
            },
        ),
    };

    let precision_bits = codec_params.bits_per_sample.unwrap_or(16);
    let bits_per_sample = if encoding == Encoding::Alac {
        precision_bits
    } else {
        0
    };
    let total_frames = decoded_frames.or(codec_params.n_frames);

    Ok(AudioMetadata {
        file_format,
        sample_rate,
        channels,
        precision_bits,
        bits_per_sample,
        total_frames,
        file_size,
        encoding,
        endianness: None,
        annotations: Vec::new(),
        aiff_extra_chunks: Vec::new(),
    })
}

/// Inspects metadata for an MP3, OGG (Vorbis), or M4A (AAC/ALAC) file without failing
/// when container headers omit channel layout or frame counts.
pub fn inspect_mp3_or_ogg(path: &Path, expected_fmt: FileFormat) -> Result<AudioMetadata> {
    guard_symphonia(|| {
        let probed = open_probed(path, expected_fmt)?;
        inspect_probed(probed, expected_fmt)
    })
}

/// Inspects metadata for an in-memory MP3, OGG (Vorbis), or M4A (AAC/ALAC) byte slice.
pub fn inspect_mp3_or_ogg_bytes(bytes: &[u8], expected_fmt: FileFormat) -> Result<AudioMetadata> {
    guard_symphonia(|| {
        let probed = open_probed_bytes(bytes, expected_fmt)?;
        inspect_probed(probed, expected_fmt)
    })
}

fn inspect_probed(probed: ProbedStream, expected_fmt: FileFormat) -> Result<AudioMetadata> {
    let (format, track_id, codec_params, file_size) = probed;
    let mut resolved_sr = codec_params.sample_rate;
    let mut resolved_ch = codec_params.channels.map(|c| c.count() as u32);
    let need_frame_count = codec_params.n_frames.is_none();

    let mut decoded_frames: Option<u64> = None;
    if resolved_sr.is_none() || resolved_ch.is_none() || need_frame_count {
        let mut decoder = symphonia::default::get_codecs()
            .make(&codec_params, &DecoderOptions::default())
            .map_err(|e| CoreError::InvalidInput(format!("decoder init failed: {e}")))?;
        let mut reader = format;
        let mut frames: u64 = 0;
        loop {
            let packet = match reader.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(ref e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(CoreError::InvalidInput(format!("packet read failed: {e}")));
                }
            };
            if packet.track_id() != track_id {
                continue;
            }
            match decoder.decode(&packet) {
                Ok(audio_buf) => {
                    let spec = *audio_buf.spec();
                    resolved_sr.get_or_insert(spec.rate);
                    resolved_ch.get_or_insert(spec.channels.count() as u32);
                    frames = frames.saturating_add(audio_buf.frames() as u64);
                    if !need_frame_count && resolved_sr.is_some() && resolved_ch.is_some() {
                        break;
                    }
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => {
                    return Err(CoreError::InvalidInput(format!("decode failed: {e}")));
                }
            }
        }
        if need_frame_count {
            decoded_frames = Some(frames);
        }
    }

    build_metadata(
        expected_fmt,
        &codec_params,
        file_size,
        decoded_frames,
        resolved_sr,
        resolved_ch,
    )
}

#[derive(Debug, Clone, Copy)]
struct Mp4EditList {
    mvhd_timescale: u32,
    mdhd_timescale: u32,
    segment_duration: u64,
    media_time: u64,
}

fn read_be_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_be_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn parse_mp4_moov_elst(moov: &[u8]) -> Option<Mp4EditList> {
    let mut mvhd_timescale = 0u32;
    let mut pos = 0usize;
    let mut audio_elst: Option<(u32, u64, u64)> = None;

    while pos + 8 <= moov.len() {
        let size32 = read_be_u32(moov, pos)? as usize;
        let kind = moov.get(pos + 4..pos + 8)?;
        let (hdr, box_size) = if size32 == 1 {
            let s64 = usize::try_from(read_be_u64(moov, pos + 8)?).ok()?;
            (16usize, s64)
        } else if size32 == 0 {
            (8usize, moov.len() - pos)
        } else {
            (8usize, size32)
        };
        if box_size < hdr || pos.checked_add(box_size)? > moov.len() {
            break;
        }
        let payload = &moov[pos + hdr..pos + box_size];
        if kind == b"mvhd" && payload.len() >= 16 {
            let ver = payload[0];
            mvhd_timescale = if ver == 1 {
                read_be_u32(payload, 20).unwrap_or(0)
            } else {
                read_be_u32(payload, 12).unwrap_or(0)
            };
        } else if kind == b"trak" {
            if let Some(found) = parse_mp4_trak_elst(payload) {
                audio_elst = Some(found);
            }
        }
        pos += box_size;
    }

    let (mdhd_timescale, segment_duration, media_time) = audio_elst?;
    Some(Mp4EditList {
        mvhd_timescale,
        mdhd_timescale,
        segment_duration,
        media_time,
    })
}

fn parse_mp4_trak_elst(trak: &[u8]) -> Option<(u32, u64, u64)> {
    let mut is_audio = false;
    let mut mdhd_timescale = 0u32;
    let mut elst_entry: Option<(u64, u64)> = None;

    let mut pos = 0usize;
    while pos + 8 <= trak.len() {
        let size32 = read_be_u32(trak, pos)? as usize;
        let kind = trak.get(pos + 4..pos + 8)?;
        let (hdr, box_size) = if size32 == 1 {
            (16usize, usize::try_from(read_be_u64(trak, pos + 8)?).ok()?)
        } else if size32 == 0 {
            (8usize, trak.len() - pos)
        } else {
            (8usize, size32)
        };
        if box_size < hdr || pos.checked_add(box_size)? > trak.len() {
            break;
        }
        let payload = &trak[pos + hdr..pos + box_size];
        if kind == b"edts" {
            elst_entry = parse_mp4_edts_elst(payload);
        } else if kind == b"mdia" {
            let mut mpos = 0usize;
            while mpos + 8 <= payload.len() {
                let ms32 = read_be_u32(payload, mpos)? as usize;
                let mkind = payload.get(mpos + 4..mpos + 8)?;
                let (mhdr, msize) = if ms32 == 1 {
                    (
                        16usize,
                        usize::try_from(read_be_u64(payload, mpos + 8)?).ok()?,
                    )
                } else if ms32 == 0 {
                    (8usize, payload.len() - mpos)
                } else {
                    (8usize, ms32)
                };
                if msize < mhdr || mpos.checked_add(msize)? > payload.len() {
                    break;
                }
                let mp = &payload[mpos + mhdr..mpos + msize];
                if mkind == b"mdhd" && mp.len() >= 16 {
                    let ver = mp[0];
                    mdhd_timescale = if ver == 1 {
                        read_be_u32(mp, 20).unwrap_or(0)
                    } else {
                        read_be_u32(mp, 12).unwrap_or(0)
                    };
                } else if mkind == b"hdlr" && mp.len() >= 12 && &mp[8..12] == b"soun" {
                    is_audio = true;
                }
                mpos += msize;
            }
        }
        pos += box_size;
    }

    if is_audio && mdhd_timescale > 0 {
        let (seg_dur, media_time) = elst_entry?;
        Some((mdhd_timescale, seg_dur, media_time))
    } else {
        None
    }
}

fn parse_mp4_edts_elst(edts: &[u8]) -> Option<(u64, u64)> {
    let mut pos = 0usize;
    while pos + 8 <= edts.len() {
        let size32 = read_be_u32(edts, pos)? as usize;
        let kind = edts.get(pos + 4..pos + 8)?;
        let (hdr, box_size) = if size32 == 1 {
            (16usize, usize::try_from(read_be_u64(edts, pos + 8)?).ok()?)
        } else if size32 == 0 {
            (8usize, edts.len() - pos)
        } else {
            (8usize, size32)
        };
        if box_size < hdr || pos.checked_add(box_size)? > edts.len() {
            break;
        }
        let payload = &edts[pos + hdr..pos + box_size];
        if kind == b"elst" && payload.len() >= 8 {
            let ver = payload[0];
            let count = read_be_u32(payload, 4)? as usize;
            let mut epos = 8usize;
            for _ in 0..count.min(64) {
                if ver == 1 {
                    let seg_dur = read_be_u64(payload, epos)?;
                    let mtime = read_be_u64(payload, epos + 8)? as i64;
                    epos += 20;
                    if mtime >= 0 {
                        return Some((seg_dur, mtime as u64));
                    }
                } else {
                    let seg_dur = u64::from(read_be_u32(payload, epos)?);
                    let mtime = read_be_u32(payload, epos + 4)? as i32;
                    epos += 12;
                    if mtime >= 0 {
                        return Some((seg_dur, mtime as u64));
                    }
                }
            }
        }
        pos += box_size;
    }
    None
}

fn read_mp4_elst_from_file(path: &Path) -> Option<Mp4EditList> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut pos = 0u64;
    let mut hdr = [0u8; 8];
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos)).ok()?;
        file.read_exact(&mut hdr).ok()?;
        let size32 = u64::from(u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
        let kind = &hdr[4..8];
        let (hdr_len, box_size) = if size32 == 1 {
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext).ok()?;
            (16u64, u64::from_be_bytes(ext))
        } else if size32 == 0 {
            (8u64, file_len - pos)
        } else {
            (8u64, size32)
        };
        if box_size < hdr_len || pos.checked_add(box_size)? > file_len {
            break;
        }
        if kind == b"moov" {
            let payload_len = usize::try_from(box_size - hdr_len).ok()?;
            if payload_len <= 16 * 1024 * 1024 {
                let mut moov = vec![0u8; payload_len];
                file.read_exact(&mut moov).ok()?;
                return parse_mp4_moov_elst(&moov);
            }
            return None;
        }
        pos += box_size;
    }
    None
}

fn read_mp4_elst_from_bytes(bytes: &[u8]) -> Option<Mp4EditList> {
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let size32 = read_be_u32(bytes, pos)? as usize;
        let kind = bytes.get(pos + 4..pos + 8)?;
        let (hdr, box_size) = if size32 == 1 {
            (16usize, usize::try_from(read_be_u64(bytes, pos + 8)?).ok()?)
        } else if size32 == 0 {
            (8usize, bytes.len() - pos)
        } else {
            (8usize, size32)
        };
        if box_size < hdr || pos.checked_add(box_size)? > bytes.len() {
            break;
        }
        if kind == b"moov" {
            return parse_mp4_moov_elst(&bytes[pos + hdr..pos + box_size]);
        }
        pos += box_size;
    }
    None
}

/// Decodes an MP3, OGG (Vorbis), or M4A (AAC/ALAC) file into the unified `f64` pipeline buffer.
pub fn decode_mp3_or_ogg(
    path: &Path,
    expected_fmt: FileFormat,
) -> Result<(AudioMetadata, AudioBuffer)> {
    guard_symphonia(|| {
        let elst = if expected_fmt == FileFormat::M4a {
            read_mp4_elst_from_file(path)
        } else {
            None
        };
        let probed = open_probed(path, expected_fmt)?;
        decode_probed(probed, expected_fmt, elst)
    })
}

/// Decodes an in-memory MP3, OGG (Vorbis), or M4A (AAC/ALAC) byte slice.
pub fn decode_mp3_or_ogg_bytes(
    bytes: &[u8],
    expected_fmt: FileFormat,
) -> Result<(AudioMetadata, AudioBuffer)> {
    guard_symphonia(|| {
        let elst = if expected_fmt == FileFormat::M4a {
            read_mp4_elst_from_bytes(bytes)
        } else {
            None
        };
        let probed = open_probed_bytes(bytes, expected_fmt)?;
        decode_probed(probed, expected_fmt, elst)
    })
}

fn decode_probed(
    probed: ProbedStream,
    expected_fmt: FileFormat,
    mp4_elst: Option<Mp4EditList>,
) -> Result<(AudioMetadata, AudioBuffer)> {
    let (mut format, track_id, codec_params, file_size) = probed;
    let mut resolved_sr = codec_params.sample_rate;
    let mut resolved_ch = codec_params.channels.map(|c| c.count() as u32);
    if let (Some(sr), Some(ch)) = (resolved_sr, resolved_ch) {
        let _ = AudioFormat::try_new(sr, ch)?;
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| CoreError::InvalidInput(format!("decoder init failed: {e}")))?;

    let mut out_samples: Vec<f64> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f64>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(CoreError::InvalidInput(format!("packet read failed: {e}")));
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                resolved_sr.get_or_insert(spec.rate);
                resolved_ch.get_or_insert(spec.channels.count() as u32);
                let frames = decoded.frames();
                if frames == 0 {
                    continue;
                }
                let needed_cap = frames as u64;
                let sbuf = match &mut sample_buf {
                    Some(b) if b.capacity() >= frames * spec.channels.count() => b,
                    slot => {
                        *slot = Some(SampleBuffer::<f64>::new(needed_cap, spec));
                        match slot {
                            Some(b) => b,
                            None => {
                                return Err(CoreError::InvalidInput(
                                    "failed to allocate sample buffer".to_string(),
                                ));
                            }
                        }
                    }
                };
                sbuf.copy_interleaved_ref(decoded);
                let chunk = sbuf.samples();
                if out_samples.len().saturating_add(chunk.len()) > MAX_BUFFER_SAMPLES {
                    return Err(CoreError::LimitExceeded(
                        "decoded compressed stream exceeds MAX_BUFFER_SAMPLES".to_string(),
                    ));
                }
                out_samples.extend_from_slice(chunk);
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => {
                return Err(CoreError::InvalidInput(format!("decode failed: {e}")));
            }
        }
    }

    let sample_rate = resolved_sr
        .ok_or_else(|| CoreError::InvalidInput("missing sample rate in stream".to_string()))?;
    let channels = resolved_ch
        .ok_or_else(|| CoreError::InvalidInput("missing channel layout in stream".to_string()))?;
    let audio_fmt = AudioFormat::try_new(sample_rate, channels)?;
    let ch = channels as usize;

    // Apply MP4 `elst` edit-list priming delay & trailing padding trim for AAC (matching ffmpeg).
    if codec_params.codec == CODEC_TYPE_AAC {
        if let Some(elst) = mp4_elst {
            let total_raw = out_samples.len().checked_div(ch).unwrap_or(0);
            let skip_frames = if elst.mdhd_timescale > 0 {
                let num = u128::from(elst.media_time).saturating_mul(u128::from(sample_rate));
                let den = u128::from(elst.mdhd_timescale);
                usize::try_from((num + den / 2) / den).unwrap_or(0)
            } else {
                0
            };
            let start_frame = skip_frames.min(total_raw);
            let keep_frames = if elst.segment_duration > 0 && elst.mvhd_timescale > 0 {
                let num = u128::from(elst.segment_duration).saturating_mul(u128::from(sample_rate));
                let den = u128::from(elst.mvhd_timescale);
                let target = usize::try_from((num + den / 2) / den).unwrap_or(total_raw);
                target.min(total_raw.saturating_sub(start_frame))
            } else {
                total_raw.saturating_sub(start_frame)
            };
            if start_frame > 0 || start_frame + keep_frames < total_raw {
                let s_off = start_frame * ch;
                let e_off = (start_frame + keep_frames) * ch;
                out_samples = out_samples[s_off..e_off].to_vec();
            }
        }
    }

    let total_frames = out_samples.len().checked_div(ch).unwrap_or(0);
    let buf = AudioBuffer::from_interleaved(audio_fmt, out_samples)?;
    let meta = build_metadata(
        expected_fmt,
        &codec_params,
        file_size,
        Some(total_frames as u64),
        Some(sample_rate),
        Some(channels),
    )?;
    Ok((meta, buf))
}

fn compute_aac_elst_bounds(elst: Mp4EditList, sample_rate: u32) -> (usize, Option<usize>) {
    let skip_frames = if elst.mdhd_timescale > 0 {
        let num = u128::from(elst.media_time).saturating_mul(u128::from(sample_rate));
        let den = u128::from(elst.mdhd_timescale);
        usize::try_from((num + den / 2) / den).unwrap_or(0)
    } else {
        0
    };
    let max_frames = if elst.segment_duration > 0 && elst.mvhd_timescale > 0 {
        let num = u128::from(elst.segment_duration).saturating_mul(u128::from(sample_rate));
        let den = u128::from(elst.mvhd_timescale);
        usize::try_from((num + den / 2) / den).ok()
    } else {
        None
    };
    (skip_frames, max_frames)
}

/// Packet-by-packet O(1) constant-memory streaming decoder for MP3, OGG (Vorbis),
/// and M4A (AAC / ALAC) with on-the-fly MP4 `elst` gapless trimming and optional mono downmix.
pub struct SymphoniaStreamDecoder {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
    track_id: u32,
    in_format: AudioFormat,
    mono: bool,
    out_channels: usize,
    sample_buf: Option<SampleBuffer<f32>>,
    skip_remaining: usize,
    frames_remaining: Option<usize>,
    pending: Vec<f32>,
    pending_cursor: usize,
    eof: bool,
}

impl SymphoniaStreamDecoder {
    /// Opens an MP3, OGG, or M4A file for packet-by-packet `f32` streaming.
    pub fn open(path: &Path, expected_fmt: FileFormat, mono: bool) -> Result<Self> {
        guard_symphonia(|| Self::open_inner(path, expected_fmt, mono))
    }

    fn open_inner(path: &Path, expected_fmt: FileFormat, mono: bool) -> Result<Self> {
        let elst = if expected_fmt == FileFormat::M4a {
            read_mp4_elst_from_file(path)
        } else {
            None
        };
        let (mut format, track_id, codec_params, _file_size) = open_probed(path, expected_fmt)?;
        let mut decoder = symphonia::default::get_codecs()
            .make(&codec_params, &DecoderOptions::default())
            .map_err(|e| CoreError::InvalidInput(format!("decoder init failed: {e}")))?;

        let mut resolved_sr = codec_params.sample_rate;
        let mut resolved_ch = codec_params.channels.map(|c| c.count() as u32);
        let mut sample_buf: Option<SampleBuffer<f32>> = None;
        let mut initial_samples: Vec<f32> = Vec::new();
        let mut eof = false;

        // If container headers omit sample rate or channel count, decode the first packet to resolve them.
        if resolved_sr.is_none() || resolved_ch.is_none() {
            loop {
                let packet = match format.next_packet() {
                    Ok(p) => p,
                    Err(SymphoniaError::IoError(ref e))
                        if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                    {
                        eof = true;
                        break;
                    }
                    Err(SymphoniaError::ResetRequired) => {
                        decoder.reset();
                        continue;
                    }
                    Err(e) => {
                        return Err(CoreError::InvalidInput(format!("packet read failed: {e}")));
                    }
                };
                if packet.track_id() != track_id {
                    continue;
                }
                match decoder.decode(&packet) {
                    Ok(decoded) => {
                        let spec = *decoded.spec();
                        resolved_sr.get_or_insert(spec.rate);
                        resolved_ch.get_or_insert(spec.channels.count() as u32);
                        let frames = decoded.frames();
                        if frames > 0 {
                            let sbuf =
                                sample_buf.insert(SampleBuffer::<f32>::new(frames as u64, spec));
                            sbuf.copy_interleaved_ref(decoded);
                            initial_samples.extend_from_slice(sbuf.samples());
                            break;
                        }
                    }
                    Err(SymphoniaError::DecodeError(_)) => continue,
                    Err(e) => {
                        return Err(CoreError::InvalidInput(format!("decode failed: {e}")));
                    }
                }
            }
        }

        let sample_rate = resolved_sr
            .ok_or_else(|| CoreError::InvalidInput("missing sample rate in stream".to_string()))?;
        let channels = resolved_ch.ok_or_else(|| {
            CoreError::InvalidInput("missing channel layout in stream".to_string())
        })?;
        let in_format = AudioFormat::try_new(sample_rate, channels)?;
        let out_channels = if mono { 1 } else { channels as usize };

        let (skip_remaining, frames_remaining) = if codec_params.codec == CODEC_TYPE_AAC {
            match elst {
                Some(e) => compute_aac_elst_bounds(e, sample_rate),
                None => (0, None),
            }
        } else {
            (0, None)
        };

        let mut dec = Self {
            format,
            decoder,
            track_id,
            in_format,
            mono,
            out_channels,
            sample_buf,
            skip_remaining,
            frames_remaining,
            pending: Vec::new(),
            pending_cursor: 0,
            eof,
        };

        if !initial_samples.is_empty() {
            dec.push_decoded_packet(&initial_samples);
        }

        Ok(dec)
    }

    #[must_use]
    pub fn input_format(&self) -> AudioFormat {
        self.in_format
    }

    #[must_use]
    pub fn output_channels(&self) -> usize {
        self.out_channels
    }

    fn push_decoded_packet(&mut self, interleaved: &[f32]) {
        let in_ch = self.in_format.channels as usize;
        if in_ch == 0 || interleaved.is_empty() {
            return;
        }
        let mut pkt_frames = interleaved.len() / in_ch;
        let mut start_frame = 0usize;

        if self.skip_remaining > 0 {
            let skip = self.skip_remaining.min(pkt_frames);
            self.skip_remaining -= skip;
            start_frame += skip;
            pkt_frames -= skip;
        }

        if pkt_frames == 0 {
            return;
        }

        if let Some(rem) = self.frames_remaining {
            if rem == 0 {
                self.eof = true;
                return;
            }
            let take = pkt_frames.min(rem);
            pkt_frames = take;
            let new_rem = rem - take;
            self.frames_remaining = Some(new_rem);
            if new_rem == 0 {
                self.eof = true;
            }
        }

        let slice = &interleaved[start_frame * in_ch..(start_frame + pkt_frames) * in_ch];
        if self.mono && in_ch == 2 {
            self.pending.reserve(pkt_frames);
            for pair in slice.chunks_exact(2) {
                self.pending.push((pair[0] + pair[1]) * 0.5);
            }
        } else if self.mono && in_ch > 1 {
            let inv = 1.0_f32 / (in_ch as f32);
            self.pending.reserve(pkt_frames);
            for frame in slice.chunks_exact(in_ch) {
                let sum: f32 = frame.iter().sum();
                self.pending.push(sum * inv);
            }
        } else {
            self.pending.extend_from_slice(slice);
        }
    }

    /// Reads up to `max_frames` interleaved `f32` frames into `dst`, returning the frame count read (`0` on EOF).
    pub fn read_frames_into(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> Result<usize> {
        guard_symphonia(|| self.read_frames_into_inner(max_frames, dst))
    }

    fn read_frames_into_inner(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> Result<usize> {
        if max_frames == 0 {
            return Ok(0);
        }
        let out_ch = self.out_channels;
        let mut frames_written = 0usize;

        while frames_written < max_frames {
            let avail_samples = self.pending.len().saturating_sub(self.pending_cursor);
            let avail_frames = avail_samples / out_ch;
            if avail_frames > 0 {
                let take_frames = (max_frames - frames_written).min(avail_frames);
                let take_samples = take_frames * out_ch;
                let end = self.pending_cursor + take_samples;
                dst.extend_from_slice(&self.pending[self.pending_cursor..end]);
                self.pending_cursor = end;
                frames_written += take_frames;
                if self.pending_cursor >= self.pending.len() {
                    self.pending.clear();
                    self.pending_cursor = 0;
                }
                continue;
            }

            if self.eof {
                break;
            }

            let packet = match self.format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(ref e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.eof = true;
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(CoreError::InvalidInput(format!("packet read failed: {e}")));
                }
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let frames = decoded.frames();
                    if frames == 0 {
                        continue;
                    }
                    let spec = *decoded.spec();
                    let needed_samples = frames * spec.channels.count();
                    let sbuf = match &mut self.sample_buf {
                        Some(b) if b.capacity() >= needed_samples => b,
                        slot => {
                            *slot = Some(SampleBuffer::<f32>::new(frames as u64, spec));
                            match slot {
                                Some(b) => b,
                                None => {
                                    return Err(CoreError::InvalidInput(
                                        "failed to allocate sample buffer".to_string(),
                                    ));
                                }
                            }
                        }
                    };
                    sbuf.copy_interleaved_ref(decoded);
                    // Copy out of sbuf before mutably borrowing self for push_decoded_packet.
                    let mut tmp = Vec::with_capacity(sbuf.samples().len());
                    tmp.extend_from_slice(sbuf.samples());
                    self.push_decoded_packet(&tmp);
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => {
                    return Err(CoreError::InvalidInput(format!("decode failed: {e}")));
                }
            }
        }

        Ok(frames_written)
    }
}
