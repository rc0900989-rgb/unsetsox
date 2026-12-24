use crate::error::{CoreError, Result};

/// Maximum accepted channel count on untrusted inputs.
pub const MAX_CHANNELS: u32 = 64;

/// Maximum accepted sample rate (Hz) on untrusted inputs.
pub const MAX_SAMPLE_RATE: u32 = 1_000_000;

/// Maximum total `f64` samples allowed in a single in-memory buffer (~1 GiB).
pub const MAX_BUFFER_SAMPLES: usize = 128 * 1024 * 1024;

/// Supported container/codec formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFormat {
    Wav,
    Flac,
    Aiff,
    Raw,
    Mp3,
    Ogg,
    M4a,
}

impl FileFormat {
    /// Canonical lowercase SoX format name.
    #[must_use]
    pub const fn as_sox_name(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Aiff => "aiff",
            Self::Raw => "raw",
            Self::Mp3 => "mp3",
            Self::Ogg => "vorbis",
            Self::M4a => "m4a",
        }
    }

    /// Parses a SoX `-t` format string.
    pub fn from_sox_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "wav" | "wave" | "rf64" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "aiff" | "aif" | "aifc" => Ok(Self::Aiff),
            "raw" | "s16" | "s24" | "s32" | "u8" | "f32" | "f64" => Ok(Self::Raw),
            "mp3" => Ok(Self::Mp3),
            "ogg" | "vorbis" | "oga" => Ok(Self::Ogg),
            "m4a" | "mp4" | "aac" | "alac" => Ok(Self::M4a),
            other => Err(CoreError::Unsupported(format!(
                "unsupported format type: '{other}'"
            ))),
        }
    }

    /// Infers format from a file extension.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "wav" | "wave" | "rf64" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            "aiff" | "aif" | "aifc" => Some(Self::Aiff),
            "raw" | "pcm" => Some(Self::Raw),
            "mp3" => Some(Self::Mp3),
            "ogg" | "oga" => Some(Self::Ogg),
            "m4a" | "mp4" | "aac" => Some(Self::M4a),
            _ => None,
        }
    }
}

/// Sample encoding representation at codec boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    SignedInteger,
    UnsignedInteger,
    FloatingPoint,
    Flac,
    Mp3,
    Vorbis,
    Aac,
    Alac,
}

impl Encoding {
    /// Canonical `soxi -e` encoding description.
    #[must_use]
    pub const fn as_soxi_name(self) -> &'static str {
        match self {
            Self::SignedInteger => "Signed Integer PCM",
            Self::UnsignedInteger => "Unsigned Integer PCM",
            Self::FloatingPoint => "Floating Point PCM",
            Self::Flac => "FLAC",
            Self::Mp3 => "MPEG audio (layer I, II or III)",
            Self::Vorbis => "Vorbis",
            Self::Aac => "AAC",
            Self::Alac => "ALAC",
        }
    }

    /// Parses a SoX `-e` encoding name.
    pub fn from_sox_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "signed-integer" | "signed" | "s" => Ok(Self::SignedInteger),
            "unsigned-integer" | "unsigned" | "u" => Ok(Self::UnsignedInteger),
            "floating-point" | "float" | "f" => Ok(Self::FloatingPoint),
            other => Err(CoreError::Unsupported(format!(
                "unsupported encoding: '{other}'"
            ))),
        }
    }
}

/// Byte order for multi-byte PCM encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

/// Core stream parameters flowing through the `f64` pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u32,
}

impl AudioFormat {
    /// Validates untrusted stream parameters against safe bounds.
    pub fn try_new(sample_rate: u32, channels: u32) -> Result<Self> {
        if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
            return Err(CoreError::InvalidInput(format!(
                "sample rate {sample_rate} out of valid range 1..={MAX_SAMPLE_RATE}"
            )));
        }
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(CoreError::InvalidInput(format!(
                "channel count {channels} out of valid range 1..={MAX_CHANNELS}"
            )));
        }
        Ok(Self {
            sample_rate,
            channels,
        })
    }
}

/// Per-file format options (supplied via `-t`, `-r`, `-c`, `-b`, `-e`, `-L`/`-B`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileFormatOptions {
    pub file_format: Option<FileFormat>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub bits_per_sample: Option<u32>,
    pub encoding: Option<Encoding>,
    pub endianness: Option<Endianness>,
    /// Key-value text annotations (WAV `LIST/INFO`, FLAC `VORBIS_COMMENT`) to preserve on encode.
    pub metadata_annotations: Vec<(String, String)>,
    /// Raw AIFF chunks (`MARK`, `INST`) to preserve losslessly on encode.
    pub aiff_extra_chunks: Vec<([u8; 4], Vec<u8>)>,
}

/// File-level metadata matching the fields inspected by `soxi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioMetadata {
    pub file_format: FileFormat,
    pub sample_rate: u32,
    pub channels: u32,
    pub precision_bits: u32,
    pub bits_per_sample: u32,
    pub total_frames: Option<u64>,
    pub file_size: u64,
    pub encoding: Encoding,
    pub endianness: Option<Endianness>,
    pub annotations: Vec<(String, String)>,
    /// Preserved AIFF loop/marker chunks (`MARK`, `INST`).
    pub aiff_extra_chunks: Vec<([u8; 4], Vec<u8>)>,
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
    fn verify_audio_format_bounds() {
        let sr: u32 = kani::any();
        let ch: u32 = kani::any();
        if let Ok(fmt) = AudioFormat::try_new(sr, ch) {
            assert!(fmt.sample_rate >= 1 && fmt.sample_rate <= MAX_SAMPLE_RATE);
            assert!(fmt.channels >= 1 && fmt.channels <= MAX_CHANNELS);
            // Guarantees channels * bytes_per_sample (up to 64 * 8 = 512) never overflows u16.
            let max_align = fmt.channels.checked_mul(8);
            assert!(matches!(max_align, Some(a) if a > 0 && a <= u32::from(u16::MAX)));
        }
    }
}
