//! Pure-Rust read-only MP3 and OGG (Vorbis) inspector and decoder via `symphonia`.
//!
//! Encoding MP3/OGG is intentionally out of scope for v0.1 (`CoreError::Unsupported`).

use std::fs::File;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CodecParameters, DecoderOptions, CODEC_TYPE_MP3, CODEC_TYPE_VORBIS};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, AudioMetadata, Encoding, FileFormat, MAX_BUFFER_SAMPLES};
use crate::pipeline::AudioBuffer;

fn open_probed(
    path: &Path,
    expected_fmt: FileFormat,
) -> Result<(
    Box<dyn symphonia::core::formats::FormatReader>,
    u32,
    CodecParameters,
    u64,
)> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    match expected_fmt {
        FileFormat::Mp3 => {
            hint.with_extension("mp3");
        }
        FileFormat::Ogg => {
            hint.with_extension("ogg");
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
        .map_err(|e| {
            CoreError::InvalidInput(format!("failed to probe '{}': {e}", path.display()))
        })?;

    let format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| CoreError::InvalidInput("no supported audio track found".to_string()))?;

    let codec_params = track.codec_params.clone();
    let track_id = track.id;

    // Ensure the track matches MP3 or Vorbis
    match codec_params.codec {
        CODEC_TYPE_MP3 | CODEC_TYPE_VORBIS => {}
        other => {
            return Err(CoreError::Unsupported(format!(
                "unsupported codec type {:?} in '{}'",
                other,
                path.display()
            )));
        }
    }

    Ok((format, track_id, codec_params, file_size))
}

fn build_metadata(
    expected_fmt: FileFormat,
    codec_params: &CodecParameters,
    file_size: u64,
    decoded_frames: Option<u64>,
) -> Result<AudioMetadata> {
    let sample_rate = codec_params
        .sample_rate
        .ok_or_else(|| CoreError::InvalidInput("missing sample rate in stream".to_string()))?;
    let channels = codec_params
        .channels
        .map(|c| c.count() as u32)
        .ok_or_else(|| CoreError::InvalidInput("missing channel layout in stream".to_string()))?;
    let _ = AudioFormat::try_new(sample_rate, channels)?;

    let (file_format, encoding) = match codec_params.codec {
        CODEC_TYPE_MP3 => (FileFormat::Mp3, Encoding::Mp3),
        CODEC_TYPE_VORBIS => (FileFormat::Ogg, Encoding::Vorbis),
        _ => (
            expected_fmt,
            if expected_fmt == FileFormat::Mp3 {
                Encoding::Mp3
            } else {
                Encoding::Vorbis
            },
        ),
    };

    let precision_bits = codec_params.bits_per_sample.unwrap_or(16);
    let total_frames = decoded_frames.or(codec_params.n_frames);

    Ok(AudioMetadata {
        file_format,
        sample_rate,
        channels,
        precision_bits,
        bits_per_sample: 0,
        total_frames,
        file_size,
        encoding,
        endianness: None,
        annotations: Vec::new(),
    })
}

/// Inspects metadata for an MP3 or OGG (Vorbis) file without failing on missing frame counts.
pub fn inspect_mp3_or_ogg(path: &Path, expected_fmt: FileFormat) -> Result<AudioMetadata> {
    let (format, track_id, codec_params, file_size) = open_probed(path, expected_fmt)?;
    let mut meta = build_metadata(expected_fmt, &codec_params, file_size, None)?;

    // For accurate frame count matching soxi when header omits n_frames, decode frame counts safely.
    if meta.total_frames.is_none() {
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
                    frames = frames.saturating_add(audio_buf.frames() as u64);
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => {
                    return Err(CoreError::InvalidInput(format!("decode failed: {e}")));
                }
            }
        }
        meta.total_frames = Some(frames);
    }

    Ok(meta)
}

/// Decodes an MP3 or OGG (Vorbis) file into the unified `f64` pipeline buffer.
pub fn decode_mp3_or_ogg(
    path: &Path,
    expected_fmt: FileFormat,
) -> Result<(AudioMetadata, AudioBuffer)> {
    let (mut format, track_id, codec_params, file_size) = open_probed(path, expected_fmt)?;
    let sample_rate = codec_params
        .sample_rate
        .ok_or_else(|| CoreError::InvalidInput("missing sample rate in stream".to_string()))?;
    let channels = codec_params
        .channels
        .map(|c| c.count() as u32)
        .ok_or_else(|| CoreError::InvalidInput("missing channel layout in stream".to_string()))?;
    let audio_fmt = AudioFormat::try_new(sample_rate, channels)?;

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
                        "decoded MP3/OGG stream exceeds MAX_BUFFER_SAMPLES".to_string(),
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

    let ch = channels as usize;
    let total_frames = if ch > 0 { out_samples.len() / ch } else { 0 };
    let buf = AudioBuffer::from_interleaved(audio_fmt, out_samples)?;
    let meta = build_metadata(
        expected_fmt,
        &codec_params,
        file_size,
        Some(total_frames as u64),
    )?;
    Ok((meta, buf))
}
