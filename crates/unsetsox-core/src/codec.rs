//! Unified codec dispatcher for `inspect`, `decode`, and `encode` (M3–M5).

use std::fs::File;
use std::io::Read;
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

/// Sniffs container/codec format from the first up to 12 header bytes.
///
/// Recognizes WAV (`RIFF....WAVE`), RF64 (`RF64....WAVE`), FLAC (`fLaC`),
/// AIFF/AIFC (`FORM....AIFF`/`AIFC`), OGG (`OggS`), M4A/MP4 (`....ftyp`),
/// and MP3 (`ID3` tag or MPEG frame sync).
#[must_use]
pub fn sniff_magic_bytes(header: &[u8]) -> Option<FileFormat> {
    if header.len() >= 12 {
        let head4 = &header[0..4];
        let tag4 = &header[8..12];
        if (head4 == b"RIFF" || head4 == b"RF64") && tag4 == b"WAVE" {
            return Some(FileFormat::Wav);
        }
        if head4 == b"FORM" && (tag4 == b"AIFF" || tag4 == b"AIFC") {
            return Some(FileFormat::Aiff);
        }
        if &header[4..8] == b"ftyp" {
            return Some(FileFormat::M4a);
        }
    }
    if header.len() >= 4 {
        if &header[0..4] == b"fLaC" {
            return Some(FileFormat::Flac);
        }
        if &header[0..4] == b"OggS" {
            return Some(FileFormat::Ogg);
        }
    }
    if header.len() >= 3 && &header[0..3] == b"ID3" {
        return Some(FileFormat::Mp3);
    }
    if header.len() >= 2
        && header[0] == 0xFF
        && (header[1] & 0xE0) == 0xE0
        && (header[1] & 0x06) != 0
    {
        return Some(FileFormat::Mp3);
    }
    None
}

/// Reads up to the first 12 bytes of `path` and sniffs its format via magic bytes.
pub fn sniff_file_format(path: &Path) -> Option<FileFormat> {
    let mut file = File::open(path).ok()?;
    let mut buf = [0u8; 12];
    let mut read_total = 0usize;
    while read_total < buf.len() {
        match file.read(&mut buf[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(_) => break,
        }
    }
    sniff_magic_bytes(&buf[..read_total])
}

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

/// Resolves an input file's format: explicit `-t` first, then magic-byte sniffing,
/// then file extension fallback (e.g. headerless `.raw`).
pub fn resolve_input_format(path: &Path, opts: &FileFormatOptions) -> Result<FileFormat> {
    if let Some(fmt) = opts.file_format {
        return Ok(fmt);
    }
    if let Some(fmt) = sniff_file_format(path) {
        return Ok(fmt);
    }
    resolve_format(path, opts)
}

/// Inspects metadata for any supported format (WAV/RF64, FLAC, AIFF, RAW, MP3, OGG, M4A).
pub fn inspect_file(path: &Path, opts: &FileFormatOptions) -> Result<AudioMetadata> {
    let fmt = resolve_input_format(path, opts)?;
    match fmt {
        FileFormat::Wav => inspect_wav(path),
        FileFormat::Flac => inspect_flac(path),
        FileFormat::Aiff => inspect_aiff(path),
        FileFormat::Raw => inspect_raw(path, opts),
        FileFormat::Mp3 | FileFormat::Ogg | FileFormat::M4a => inspect_mp3_or_ogg(path, fmt),
    }
}

/// Decodes any supported format into the unified `f64` pipeline buffer.
pub fn decode_file(path: &Path, opts: &FileFormatOptions) -> Result<(AudioMetadata, AudioBuffer)> {
    let fmt = resolve_input_format(path, opts)?;
    match fmt {
        FileFormat::Wav => decode_wav(path),
        FileFormat::Flac => decode_flac(path),
        FileFormat::Aiff => decode_aiff(path),
        FileFormat::Raw => decode_raw(path, opts),
        FileFormat::Mp3 | FileFormat::Ogg | FileFormat::M4a => decode_mp3_or_ogg(path, fmt),
    }
}

/// Encodes an `AudioBuffer` into any supported output format using atomic
/// sibling-temp + fsync + rename persistence for regular files.
pub fn encode_file(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let fmt = resolve_format(path, opts)?;
    if matches!(fmt, FileFormat::Mp3 | FileFormat::Ogg | FileFormat::M4a) {
        return Err(CoreError::Unsupported(format!(
            "{fmt:?} encode is not supported (read-only decoder)"
        )));
    }
    write_atomic_with(path, |tmp| match fmt {
        FileFormat::Wav => encode_wav(tmp, buffer, opts),
        FileFormat::Flac => encode_flac(tmp, buffer, opts),
        FileFormat::Aiff => encode_aiff(tmp, buffer, opts),
        FileFormat::Raw => encode_raw(tmp, buffer, opts),
        FileFormat::Mp3 | FileFormat::Ogg | FileFormat::M4a => Err(CoreError::Unsupported(
            format!("{fmt:?} encode is not supported (read-only decoder)"),
        )),
    })
}
