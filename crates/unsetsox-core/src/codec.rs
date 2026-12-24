//! Unified codec dispatcher for `inspect`, `decode`, and `encode` (M3).

use std::path::Path;

use crate::aiff::{decode_aiff, encode_aiff, inspect_aiff};
use crate::atomic::write_atomic_with;
use crate::error::{CoreError, Result};
use crate::flac::{decode_flac, encode_flac, inspect_flac};
use crate::format::{AudioMetadata, FileFormat, FileFormatOptions};
use crate::mp3_ogg::{decode_mp3_or_ogg, inspect_mp3_or_ogg};
use crate::pipeline::AudioBuffer;
use crate::raw::{decode_raw, encode_raw, inspect_raw};
use crate::wav::{decode_wav, encode_wav, inspect_wav};

/// Resolves the effective file format from explicit `-t` or file extension.
pub fn resolve_format(path: &Path, opts: &FileFormatOptions) -> Result<FileFormat> {
    if let Some(fmt) = opts.file_format {
        return Ok(fmt);
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if let Some(fmt) = FileFormat::from_extension(ext) {
            return Ok(fmt);
        }
        return Err(CoreError::Unsupported(format!(
            "unsupported file extension '.{ext}' for '{}'",
            path.display()
        )));
    }
    Err(CoreError::InvalidInput(format!(
        "cannot determine format for '{}' (specify -t)",
        path.display()
    )))
}

/// Inspects metadata for any supported M3 format (WAV, FLAC, AIFF, RAW, MP3, OGG).
pub fn inspect_file(path: &Path, opts: &FileFormatOptions) -> Result<AudioMetadata> {
    let fmt = resolve_format(path, opts)?;
    match fmt {
        FileFormat::Wav => inspect_wav(path),
        FileFormat::Flac => inspect_flac(path),
        FileFormat::Aiff => inspect_aiff(path),
        FileFormat::Raw => inspect_raw(path, opts),
        FileFormat::Mp3 | FileFormat::Ogg => inspect_mp3_or_ogg(path, fmt),
    }
}

/// Decodes any supported M3 format into the unified `f64` pipeline buffer.
pub fn decode_file(path: &Path, opts: &FileFormatOptions) -> Result<(AudioMetadata, AudioBuffer)> {
    let fmt = resolve_format(path, opts)?;
    match fmt {
        FileFormat::Wav => decode_wav(path),
        FileFormat::Flac => decode_flac(path),
        FileFormat::Aiff => decode_aiff(path),
        FileFormat::Raw => decode_raw(path, opts),
        FileFormat::Mp3 | FileFormat::Ogg => decode_mp3_or_ogg(path, fmt),
    }
}

/// Encodes an `AudioBuffer` into any supported output format using atomic
/// sibling-temp + fsync + rename persistence for regular files.
pub fn encode_file(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let fmt = resolve_format(path, opts)?;
    if matches!(fmt, FileFormat::Mp3 | FileFormat::Ogg) {
        return Err(CoreError::Unsupported(format!(
            "{:?} encode is out of scope for v0.1 (PLAN.md §2.2)",
            fmt
        )));
    }
    write_atomic_with(path, |tmp| match fmt {
        FileFormat::Wav => encode_wav(tmp, buffer, opts),
        FileFormat::Flac => encode_flac(tmp, buffer, opts),
        FileFormat::Aiff => encode_aiff(tmp, buffer, opts),
        FileFormat::Raw => encode_raw(tmp, buffer, opts),
        FileFormat::Mp3 | FileFormat::Ogg => Err(CoreError::Unsupported(format!(
            "{:?} encode is out of scope for v0.1 (PLAN.md §2.2)",
            fmt
        ))),
    })
}
