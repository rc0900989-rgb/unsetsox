//! Pure-Rust read-only MP3, OGG (Vorbis), and M4A (AAC / ALAC) inspector and decoder via `symphonia`.
//!
//! Encoding MP3/OGG/M4A is intentionally out of scope (`CoreError::Unsupported`).

use std::fs::File;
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
    let probed = open_probed(path, expected_fmt)?;
    inspect_probed(probed, expected_fmt)
}

/// Inspects metadata for an in-memory MP3, OGG (Vorbis), or M4A (AAC/ALAC) byte slice.
pub fn inspect_mp3_or_ogg_bytes(bytes: &[u8], expected_fmt: FileFormat) -> Result<AudioMetadata> {
    let probed = open_probed_bytes(bytes, expected_fmt)?;
    inspect_probed(probed, expected_fmt)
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

/// Decodes an MP3, OGG (Vorbis), or M4A (AAC/ALAC) file into the unified `f64` pipeline buffer.
pub fn decode_mp3_or_ogg(
    path: &Path,
    expected_fmt: FileFormat,
) -> Result<(AudioMetadata, AudioBuffer)> {
    let probed = open_probed(path, expected_fmt)?;
    decode_probed(probed, expected_fmt)
}

/// Decodes an in-memory MP3, OGG (Vorbis), or M4A (AAC/ALAC) byte slice.
pub fn decode_mp3_or_ogg_bytes(
    bytes: &[u8],
    expected_fmt: FileFormat,
) -> Result<(AudioMetadata, AudioBuffer)> {
    let probed = open_probed_bytes(bytes, expected_fmt)?;
    decode_probed(probed, expected_fmt)
}

fn decode_probed(
    probed: ProbedStream,
    expected_fmt: FileFormat,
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
