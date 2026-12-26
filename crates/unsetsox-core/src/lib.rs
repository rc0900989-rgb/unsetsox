#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable
)]

//! `unsetsox-core`: Pure-Rust, zero-C-dependency audio engine for `unsetsox`.
//!
//! All internal audio processing uses unified `f64` samples in `[-1.0, 1.0]`.

pub mod aiff;
pub mod atomic;
pub mod audit;
pub mod codec;
pub mod combine;
pub mod dsp;
pub mod effect;
pub mod error;
pub mod flac;
pub mod format;
pub mod loudnorm;
pub mod mel;
pub mod mp3_ogg;
pub mod pipeline;
pub mod pro_effects;
pub mod raw;
pub mod segment;
pub mod spectrogram;
pub mod stream;
pub mod time_effects;
pub mod wav;

pub use atomic::write_atomic_with;
pub use audit::{audit_buffer, audit_file, AudioAuditReport, AuditIssue, AuditThresholds};
pub use codec::{
    decode_bytes, decode_file, encode_bytes, encode_file, inspect_bytes, inspect_file,
    resolve_bytes_format, resolve_format, resolve_input_format, sniff_file_format,
    sniff_magic_bytes,
};
pub use combine::{combine_buffers, CombineMode};
pub use dsp::resample_interleaved_f32;
pub use effect::{build_effect, Effect, EffectChain};
pub use error::{CoreError, Result};
pub use flac::{decode_flac_slice_f32, FlacStreamDecoder};
pub use format::{AudioFormat, AudioMetadata, Encoding, Endianness, FileFormat, FileFormatOptions};
pub use loudnorm::{measure_loudness, LoudnessReport, LoudnormEffect};
pub use mel::{
    istft_f32, mel_spectrogram_f32, mfcc_f32, stft_complex_f32, stft_f32, MelConfig,
    MelSpectrogram, MfccConfig, MfccOutput, StftComplexSpectrogram, StftConfig, StftSpectrogram,
};
pub use mp3_ogg::SymphoniaStreamDecoder;
pub use pipeline::AudioBuffer;
pub use pro_effects::{CompandEffect, DcshiftEffect, DitherEffect};
pub use segment::{
    decode_bytes_slice, decode_file_slice, decode_raw_wav_to_f32_le_bytes, decode_wav_slice_f32,
    extract_segments, read_wav_slice_raw, split_silence, split_silence_f32, RawWavSlice,
    SilenceSegment, SplitSilenceConfig,
};
pub use spectrogram::{encode_png_rgb, fft_radix2, SpectrogramEffect};
pub use stream::{
    try_stream_wav_to_wav, AudioChunkReader, StreamChain, WavStreamReader, WavStreamWriter,
    STREAM_CHUNK_FRAMES,
};
pub use time_effects::{PitchEffect, ReverseEffect, SpeedEffect, TempoEffect, VolEffect};
pub use wav::{encode_wav_rf64, inspect_wav};
