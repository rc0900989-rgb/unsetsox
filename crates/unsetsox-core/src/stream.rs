//! O(1) constant-memory streaming WAV/RF64 pipeline with zero heap allocations
//! on the per-chunk decode -> DSP -> encode hot loop (M6).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::atomic::write_atomic_with;
use crate::codec::{resolve_format, resolve_input_format};
use crate::dsp::{gain_process_in_place, BiquadEffect};
use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, FileFormat, FileFormatOptions, MAX_CHANNELS,
};
use crate::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64};
use crate::wav::{build_list_info_chunk, parse_wav_layout, WavFmt};

/// Fixed frame chunk size for O(1) streaming (~128 KiB per stereo `f64` buffer).
pub const STREAM_CHUNK_FRAMES: usize = 8192;

const WAV_FORMAT_PCM: u16 = 0x0001;
const WAV_FORMAT_IEEE_FLOAT: u16 = 0x0003;

/// Fixed-memory chunked reader for standard RIFF WAV and >4 GiB RF64 WAV files.
pub struct WavStreamReader {
    file: File,
    meta: AudioMetadata,
    fmt: WavFmt,
    data_remaining: u64,
    frame_bytes: usize,
    raw_buf: Vec<u8>,
}

impl WavStreamReader {
    /// Opens a WAV/RF64 file, parses its header, and seeks to the start of `data`.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let layout = parse_wav_layout(&mut file)?;
        let frame_bytes = usize::from(layout.fmt.block_align);
        if frame_bytes == 0 {
            return Err(CoreError::InvalidInput(
                "WAV block_align cannot be zero".to_string(),
            ));
        }
        file.seek(SeekFrom::Start(layout.data_offset))?;
        let raw_cap = STREAM_CHUNK_FRAMES.saturating_mul(frame_bytes);
        let mut raw_buf = Vec::new();
        raw_buf.try_reserve_exact(raw_cap).map_err(|e| {
            CoreError::LimitExceeded(format!("stream read buffer alloc failed: {e}"))
        })?;
        raw_buf.resize(raw_cap, 0u8);

        Ok(Self {
            file,
            meta: layout.meta,
            fmt: layout.fmt,
            data_remaining: layout.data_bytes,
            frame_bytes,
            raw_buf,
        })
    }

    #[must_use]
    pub fn metadata(&self) -> &AudioMetadata {
        &self.meta
    }

    #[must_use]
    pub fn format(&self) -> AudioFormat {
        AudioFormat {
            sample_rate: self.fmt.sample_rate,
            channels: self.fmt.channels,
        }
    }

    /// Seeks forward by up to `frames` frames in O(1) without decoding skipped audio.
    /// Returns the actual number of frames skipped.
    pub fn skip_frames(&mut self, frames: u64) -> Result<u64> {
        if frames == 0 || self.frame_bytes == 0 {
            return Ok(0);
        }
        let avail_frames = self.data_remaining / (self.frame_bytes as u64);
        let to_skip = frames.min(avail_frames);
        if to_skip == 0 {
            return Ok(0);
        }
        let skip_bytes = to_skip.saturating_mul(self.frame_bytes as u64);
        let seek_delta = i64::try_from(skip_bytes)
            .map_err(|_| CoreError::LimitExceeded("WAV seek offset overflow".to_string()))?;
        self.file.seek(SeekFrom::Current(seek_delta))?;
        self.data_remaining = self.data_remaining.saturating_sub(skip_bytes);
        Ok(to_skip)
    }

    /// Reads up to `min(STREAM_CHUNK_FRAMES, dst.len() / channels)` frames into `dst`,
    /// returning the number of frames decoded (`0` on EOF).
    ///
    /// Performs **zero heap allocations** on the hot path.
    pub fn read_chunk_into(&mut self, dst: &mut [f64]) -> Result<usize> {
        let ch = self.fmt.channels as usize;
        if ch == 0 || self.data_remaining < self.frame_bytes as u64 {
            return Ok(0);
        }
        let max_dst_frames = dst.len() / ch;
        let max_buf_frames = self.raw_buf.len() / self.frame_bytes;
        let rem_frames = (self.data_remaining / (self.frame_bytes as u64)) as usize;
        let frames = max_dst_frames.min(max_buf_frames).min(rem_frames);
        if frames == 0 {
            return Ok(0);
        }

        let bytes_to_read = frames * self.frame_bytes;
        self.file.read_exact(&mut self.raw_buf[..bytes_to_read])?;
        self.data_remaining = self.data_remaining.saturating_sub(bytes_to_read as u64);

        let raw = &self.raw_buf[..bytes_to_read];
        let out = &mut dst[..frames * ch];
        match (self.fmt.encoding, self.fmt.bits_per_sample) {
            (Encoding::UnsignedInteger, 8) => {
                for (d, &b) in out.iter_mut().zip(raw.iter()) {
                    *d = (f64::from(b) - 128.0) / 128.0;
                }
            }
            (Encoding::SignedInteger, 16) => {
                for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    let v = i16::from_le_bytes([c[0], c[1]]);
                    *d = signed_pcm_to_f64(i32::from(v), 16);
                }
            }
            (Encoding::SignedInteger, 24) => {
                for (d, c) in out.iter_mut().zip(raw.chunks_exact(3)) {
                    let raw_i32 =
                        (i32::from(c[2]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[0]) << 8);
                    *d = signed_pcm_to_f64(raw_i32 >> 8, 24);
                }
            }
            (Encoding::SignedInteger, 32) => {
                for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    *d = signed_pcm_to_f64(v, 32);
                }
            }
            (Encoding::FloatingPoint, 32) => {
                for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *d = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (Encoding::FloatingPoint, 64) => {
                for (d, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
                    *d = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                }
            }
            (enc, bps) => {
                return Err(CoreError::Unsupported(format!(
                    "unsupported streaming WAV decode format: {enc:?} {bps}-bit"
                )));
            }
        }
        Ok(frames)
    }
}

/// Fixed-memory chunked writer for RIFF WAV and >4 GiB RF64 WAV files.
pub struct WavStreamWriter {
    file: File,
    fmt: AudioFormat,
    encoding: Encoding,
    bits: u32,
    use_rf64: bool,
    frames_written: u64,
    data_bytes_written: u64,
    list_chunk: Vec<u8>,
    raw_buf: Vec<u8>,
}

impl WavStreamWriter {
    /// Creates a streaming WAV/RF64 writer and writes its initial header.
    pub fn create(
        path: &Path,
        fmt: AudioFormat,
        opts: &FileFormatOptions,
        expected_frames: Option<u64>,
    ) -> Result<Self> {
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
                    "unsupported WAV output encoding: {encoding:?} {bits}-bit"
                )));
            }
        };

        let channels = fmt.channels as u16;
        let block_align = channels * (valid_bits / 8);
        let byte_rate = fmt.sample_rate * u32::from(block_align);
        let list_chunk = build_list_info_chunk(&opts.metadata_annotations);
        let expected_data_bytes = expected_frames
            .unwrap_or(0)
            .saturating_mul(u64::from(block_align));
        let use_rf64 = expected_data_bytes
            .saturating_add(36)
            .saturating_add(list_chunk.len() as u64)
            > u64::from(u32::MAX);

        let mut file = File::create(path)?;
        if use_rf64 {
            file.write_all(b"RF64")?;
            file.write_all(&u32::MAX.to_le_bytes())?;
            file.write_all(b"WAVE")?;
            file.write_all(b"ds64")?;
            file.write_all(&28u32.to_le_bytes())?;
            file.write_all(&[0u8; 28])?; // patched in finish()
        } else {
            file.write_all(b"RIFF")?;
            file.write_all(&0u32.to_le_bytes())?; // patched in finish()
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
            file.write_all(&0u32.to_le_bytes())?;
        }

        let raw_cap = STREAM_CHUNK_FRAMES.saturating_mul(usize::from(block_align));
        let mut raw_buf = Vec::new();
        raw_buf.try_reserve_exact(raw_cap).map_err(|e| {
            CoreError::LimitExceeded(format!("stream write buffer alloc failed: {e}"))
        })?;

        Ok(Self {
            file,
            fmt,
            encoding,
            bits,
            use_rf64,
            frames_written: 0,
            data_bytes_written: 0,
            list_chunk,
            raw_buf,
        })
    }

    /// Encodes and writes a slice of interleaved `f64` samples.
    ///
    /// Performs **zero heap allocations** when `samples.len() <= STREAM_CHUNK_FRAMES * channels`.
    pub fn write_chunk(&mut self, samples: &[f64]) -> Result<()> {
        let ch = self.fmt.channels as usize;
        if ch == 0 || samples.is_empty() {
            return Ok(());
        }
        let max_samples = STREAM_CHUNK_FRAMES * ch;
        for part in samples.chunks(max_samples) {
            self.raw_buf.clear();
            match (self.encoding, self.bits) {
                (Encoding::UnsignedInteger, 8) => {
                    for &s in part {
                        let v = ((s.clamp(-1.0, 1.0) * 128.0) + 128.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        self.raw_buf.push(v);
                    }
                }
                (Encoding::SignedInteger, 16) => {
                    for &s in part {
                        let v = f64_to_signed_pcm(s, 16) as i16;
                        self.raw_buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                (Encoding::SignedInteger, 24) => {
                    for &s in part {
                        let v = f64_to_signed_pcm(s, 24);
                        let b = v.to_le_bytes();
                        self.raw_buf.extend_from_slice(&[b[0], b[1], b[2]]);
                    }
                }
                (Encoding::SignedInteger, 32) => {
                    for &s in part {
                        let v = f64_to_signed_pcm(s, 32);
                        self.raw_buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                (Encoding::FloatingPoint, 32) => {
                    for &s in part {
                        self.raw_buf.extend_from_slice(&(s as f32).to_le_bytes());
                    }
                }
                (Encoding::FloatingPoint, 64) => {
                    for &s in part {
                        self.raw_buf.extend_from_slice(&s.to_le_bytes());
                    }
                }
                _ => {}
            }
            self.file.write_all(&self.raw_buf)?;
            self.data_bytes_written = self
                .data_bytes_written
                .saturating_add(self.raw_buf.len() as u64);
            self.frames_written = self.frames_written.saturating_add((part.len() / ch) as u64);
        }
        Ok(())
    }

    /// Finalizes the WAV/RF64 file by writing optional padding & `LIST/INFO` metadata
    /// and patching the exact header sizes.
    pub fn finish(mut self) -> Result<()> {
        let data_pad = self.data_bytes_written & 1;
        if data_pad == 1 {
            self.file.write_all(&[0u8])?;
        }
        if !self.list_chunk.is_empty() {
            self.file.write_all(&self.list_chunk)?;
        }
        let list_len = self.list_chunk.len() as u64;

        if self.use_rf64 {
            let rf64_riff_size = 4u64
                .saturating_add(36)
                .saturating_add(24)
                .saturating_add(8)
                .saturating_add(self.data_bytes_written)
                .saturating_add(data_pad)
                .saturating_add(list_len);
            // Patch ds64 payload starting at offset 20 (12-byte RF64 header + 8-byte ds64 header)
            self.file.seek(SeekFrom::Start(20))?;
            self.file.write_all(&rf64_riff_size.to_le_bytes())?;
            self.file
                .write_all(&self.data_bytes_written.to_le_bytes())?;
            self.file.write_all(&self.frames_written.to_le_bytes())?;
            self.file.write_all(&0u32.to_le_bytes())?;
        } else {
            let std_riff_size = 36u64
                .saturating_add(self.data_bytes_written)
                .saturating_add(data_pad)
                .saturating_add(list_len);
            let riff_u32 = u32::try_from(std_riff_size).map_err(|_| {
                CoreError::LimitExceeded(
                    "streamed WAV exceeded 4 GiB without RF64 header".to_string(),
                )
            })?;
            let data_u32 = u32::try_from(self.data_bytes_written).map_err(|_| {
                CoreError::LimitExceeded(
                    "streamed WAV data exceeded 4 GiB without RF64 header".to_string(),
                )
            })?;
            self.file.seek(SeekFrom::Start(4))?;
            self.file.write_all(&riff_u32.to_le_bytes())?;
            self.file.seek(SeekFrom::Start(40))?;
            self.file.write_all(&data_u32.to_le_bytes())?;
        }
        self.file.flush()?;
        Ok(())
    }
}

/// Zero-allocation in-place streaming DSP stage.
pub enum StreamStage {
    Gain {
        linear: f64,
    },
    Biquad {
        b0: f64,
        b1: f64,
        b2: f64,
        a1: f64,
        a2: f64,
        z1: Box<[f64; MAX_CHANNELS as usize]>,
        z2: Box<[f64; MAX_CHANNELS as usize]>,
    },
}

/// Chain of zero-allocation stateful streaming DSP stages.
#[derive(Default)]
pub struct StreamChain {
    stages: Vec<StreamStage>,
}

impl StreamChain {
    /// Attempts to build a streaming DSP chain from CLI effect specs.
    /// Returns `Ok(None)` if any effect requires whole-file buffering (e.g. `loudnorm`, `norm`, `rate`, `trim`).
    pub fn try_build(effects: &[(String, Vec<String>)], sample_rate: u32) -> Result<Option<Self>> {
        let mut stages = Vec::with_capacity(effects.len());
        for (name, args) in effects {
            match name.as_str() {
                "gain" => {
                    // Only simple scalar `gain <dB>` is single-pass streaming; `-n`/`-b`/`-r` need whole-file peak scan.
                    if args.len() != 1
                        || args[0].starts_with("--")
                        || args[0] == "-n"
                        || args[0] == "-b"
                        || args[0] == "-r"
                    {
                        return Ok(None);
                    }
                    let Ok(db) = args[0].parse::<f64>() else {
                        return Ok(None);
                    };
                    if !db.is_finite() {
                        return Ok(None);
                    }
                    stages.push(StreamStage::Gain {
                        linear: 10.0_f64.powf(db / 20.0),
                    });
                }
                "highpass" => {
                    let eff = BiquadEffect::highpass(args)?;
                    let (b0, b1, b2, a1, a2) = eff.coeffs_for_rate(sample_rate);
                    stages.push(StreamStage::Biquad {
                        b0,
                        b1,
                        b2,
                        a1,
                        a2,
                        z1: Box::new([0.0; MAX_CHANNELS as usize]),
                        z2: Box::new([0.0; MAX_CHANNELS as usize]),
                    });
                }
                "lowpass" => {
                    let eff = BiquadEffect::lowpass(args)?;
                    let (b0, b1, b2, a1, a2) = eff.coeffs_for_rate(sample_rate);
                    stages.push(StreamStage::Biquad {
                        b0,
                        b1,
                        b2,
                        a1,
                        a2,
                        z1: Box::new([0.0; MAX_CHANNELS as usize]),
                        z2: Box::new([0.0; MAX_CHANNELS as usize]),
                    });
                }
                "equalizer" => {
                    let eff = BiquadEffect::equalizer(args)?;
                    let (b0, b1, b2, a1, a2) = eff.coeffs_for_rate(sample_rate);
                    stages.push(StreamStage::Biquad {
                        b0,
                        b1,
                        b2,
                        a1,
                        a2,
                        z1: Box::new([0.0; MAX_CHANNELS as usize]),
                        z2: Box::new([0.0; MAX_CHANNELS as usize]),
                    });
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(Self { stages }))
    }

    /// Processes a chunk of interleaved `f64` samples in-place with **zero heap allocations**.
    pub fn process_in_place(&mut self, samples: &mut [f64], channels: usize) {
        if channels == 0 || channels > MAX_CHANNELS as usize {
            return;
        }
        for stage in &mut self.stages {
            match stage {
                StreamStage::Gain { linear } => {
                    gain_process_in_place(samples, *linear);
                }
                StreamStage::Biquad {
                    b0,
                    b1,
                    b2,
                    a1,
                    a2,
                    z1,
                    z2,
                } => {
                    for frame in samples.chunks_exact_mut(channels) {
                        for (c, s) in frame.iter_mut().enumerate() {
                            let x = *s;
                            let y = *b0 * x + z1[c];
                            z1[c] = *b1 * x - *a1 * y + z2[c];
                            z2[c] = *b2 * x - *a2 * y;
                            *s = y;
                        }
                    }
                }
            }
        }
    }
}

/// Attempts to execute a single-input WAV/RF64 -> WAV/RF64 conversion through the O(1)
/// constant-memory streaming pipeline (atomic temp + fsync + rename).
///
/// Returns `Ok(true)` if handled via streaming, or `Ok(false)` if the caller should fall
/// back to the full in-memory pipeline.
pub fn try_stream_wav_to_wav(
    in_path: &Path,
    in_opts: &FileFormatOptions,
    out_path: &Path,
    out_opts: &FileFormatOptions,
    effects: &[(String, Vec<String>)],
) -> Result<bool> {
    let in_fmt = resolve_input_format(in_path, in_opts)?;
    let out_fmt = resolve_format(out_path, out_opts)?;
    if in_fmt != FileFormat::Wav || out_fmt != FileFormat::Wav {
        return Ok(false);
    }

    let mut reader = WavStreamReader::open(in_path)?;
    let fmt = reader.format();
    if out_opts.sample_rate.is_some_and(|sr| sr != fmt.sample_rate)
        || out_opts.channels.is_some_and(|ch| ch != fmt.channels)
    {
        return Ok(false);
    }
    let Some(mut chain) = StreamChain::try_build(effects, fmt.sample_rate)? else {
        return Ok(false);
    };

    let mut eff_out_opts = out_opts.clone();
    if eff_out_opts.bits_per_sample.is_none() {
        eff_out_opts.bits_per_sample = Some(match reader.metadata().bits_per_sample {
            16 | 24 | 32 => reader.metadata().bits_per_sample,
            _ => 16,
        });
    }
    if eff_out_opts.metadata_annotations.is_empty() {
        eff_out_opts.metadata_annotations = reader.metadata().annotations.clone();
    }

    let ch = fmt.channels as usize;
    let expected_frames = reader.metadata().total_frames;
    let mut chunk_buf = Vec::new();
    chunk_buf
        .try_reserve_exact(STREAM_CHUNK_FRAMES * ch)
        .map_err(|e| CoreError::LimitExceeded(format!("stream f64 buffer alloc failed: {e}")))?;
    chunk_buf.resize(STREAM_CHUNK_FRAMES * ch, 0.0);

    write_atomic_with(out_path, |tmp| {
        let mut writer = WavStreamWriter::create(tmp, fmt, &eff_out_opts, expected_frames)?;
        loop {
            let frames = reader.read_chunk_into(&mut chunk_buf)?;
            if frames == 0 {
                break;
            }
            let active = &mut chunk_buf[..frames * ch];
            chain.process_in_place(active, ch);
            writer.write_chunk(active)?;
        }
        writer.finish()
    })?;

    Ok(true)
}

enum ChunkReaderSource {
    Wav {
        reader: WavStreamReader,
        f64_scratch: Vec<f64>,
    },
    Flac(crate::flac::FlacStreamDecoder),
    Symphonia(crate::mp3_ogg::SymphoniaStreamDecoder),
    Buffered {
        format: AudioFormat,
        samples: Vec<f32>,
        cursor_frames: usize,
    },
}

/// Chunked audio reader for Python/Rust streaming pipelines.
///
/// Streams WAV/RF64, FLAC, MP3, OGG (Vorbis), and M4A (AAC/ALAC) in **O(1) constant memory**
/// directly from disk without loading the whole PCM buffer upfront; falls back to chunked
/// iteration for AIFF and RAW.
pub struct AudioChunkReader {
    source: ChunkReaderSource,
    in_format: AudioFormat,
    out_format: AudioFormat,
    chunk_frames: usize,
    mono: bool,
    target_sr: Option<u32>,
}

impl AudioChunkReader {
    /// Opens an audio file for chunked `f32` iteration with optional mono downmixing and resampling.
    pub fn open(
        path: &Path,
        chunk_frames: usize,
        target_sr: Option<u32>,
        mono: bool,
    ) -> Result<Self> {
        if chunk_frames == 0 {
            return Err(CoreError::InvalidInput(
                "chunk_frames must be >= 1".to_string(),
            ));
        }
        let opts = FileFormatOptions::default();
        let fmt_kind = resolve_input_format(path, &opts)?;

        if fmt_kind == FileFormat::Wav {
            let reader = WavStreamReader::open(path)?;
            let in_format = reader.format();
            let out_ch = if mono { 1 } else { in_format.channels };
            let out_sr = target_sr.unwrap_or(in_format.sample_rate);
            let out_format = AudioFormat::try_new(out_sr, out_ch)?;
            let scratch_len = STREAM_CHUNK_FRAMES
                .saturating_mul(in_format.channels as usize)
                .max(in_format.channels as usize);
            let f64_scratch = vec![0.0_f64; scratch_len];
            return Ok(Self {
                source: ChunkReaderSource::Wav {
                    reader,
                    f64_scratch,
                },
                in_format,
                out_format,
                chunk_frames,
                mono,
                target_sr,
            });
        }

        if fmt_kind == FileFormat::Flac {
            let dec = crate::flac::FlacStreamDecoder::open(path, mono)?;
            let in_format = dec.input_format();
            let out_ch = dec.output_channels() as u32;
            let out_sr = target_sr.unwrap_or(in_format.sample_rate);
            let out_format = AudioFormat::try_new(out_sr, out_ch)?;
            return Ok(Self {
                source: ChunkReaderSource::Flac(dec),
                in_format,
                out_format,
                chunk_frames,
                mono: false,
                target_sr,
            });
        }

        if matches!(
            fmt_kind,
            FileFormat::Mp3 | FileFormat::Ogg | FileFormat::M4a
        ) {
            let dec = crate::mp3_ogg::SymphoniaStreamDecoder::open(path, fmt_kind, mono)?;
            let in_format = dec.input_format();
            let out_ch = dec.output_channels() as u32;
            let out_sr = target_sr.unwrap_or(in_format.sample_rate);
            let out_format = AudioFormat::try_new(out_sr, out_ch)?;
            return Ok(Self {
                source: ChunkReaderSource::Symphonia(dec),
                in_format,
                out_format,
                chunk_frames,
                mono: false,
                target_sr,
            });
        }

        // Fallback to unified decoder for AIFF/RAW.
        let (in_format, samples) = {
            let (_, buf) = crate::codec::decode_file(path, &opts)?;
            let in_fmt = buf.format();
            let ch = in_fmt.channels as usize;
            let frames = buf.frames();
            if mono && ch > 1 {
                let inv = 1.0_f64 / (ch as f64);
                let mut mono_s = Vec::with_capacity(frames);
                for frame in buf.samples().chunks_exact(ch) {
                    let sum: f64 = frame.iter().sum();
                    mono_s.push((sum * inv) as f32);
                }
                (AudioFormat::try_new(in_fmt.sample_rate, 1)?, mono_s)
            } else {
                let s: Vec<f32> = buf.samples().iter().map(|&v| v as f32).collect();
                (in_fmt, s)
            }
        };

        let out_sr = target_sr.unwrap_or(in_format.sample_rate);
        let out_format = AudioFormat::try_new(out_sr, in_format.channels)?;
        Ok(Self {
            source: ChunkReaderSource::Buffered {
                format: in_format,
                samples,
                cursor_frames: 0,
            },
            in_format,
            out_format,
            chunk_frames,
            mono: false, // already downmixed above
            target_sr,
        })
    }

    #[must_use]
    pub fn input_format(&self) -> AudioFormat {
        self.in_format
    }

    #[must_use]
    pub fn output_format(&self) -> AudioFormat {
        self.out_format
    }

    /// Reads the next chunk of interleaved `f32` samples (`Ok(None)` on EOF).
    pub fn next_chunk(&mut self) -> Result<Option<(Vec<f32>, usize)>> {
        let mut raw_f32: Vec<f32> = Vec::new();
        let raw_channels: usize;

        match &mut self.source {
            ChunkReaderSource::Wav {
                reader,
                f64_scratch,
            } => {
                let in_ch = self.in_format.channels as usize;
                let out_ch = if self.mono { 1 } else { in_ch };
                raw_channels = out_ch;
                raw_f32.reserve(self.chunk_frames.saturating_mul(out_ch));
                let mut frames_collected = 0usize;

                while frames_collected < self.chunk_frames {
                    let want = (self.chunk_frames - frames_collected).min(STREAM_CHUNK_FRAMES);
                    let got = reader.read_chunk_into(&mut f64_scratch[..want * in_ch])?;
                    if got == 0 {
                        break;
                    }
                    let slice = &f64_scratch[..got * in_ch];
                    if self.mono && in_ch == 2 {
                        for pair in slice.chunks_exact(2) {
                            raw_f32.push(((pair[0] + pair[1]) * 0.5) as f32);
                        }
                    } else if self.mono && in_ch > 1 {
                        let inv = 1.0_f64 / (in_ch as f64);
                        for frame in slice.chunks_exact(in_ch) {
                            let sum: f64 = frame.iter().sum();
                            raw_f32.push((sum * inv) as f32);
                        }
                    } else {
                        for &v in slice {
                            raw_f32.push(v as f32);
                        }
                    }
                    frames_collected += got;
                }
                if frames_collected == 0 {
                    return Ok(None);
                }
            }
            ChunkReaderSource::Flac(dec) => {
                raw_channels = dec.output_channels();
                raw_f32.reserve(self.chunk_frames.saturating_mul(raw_channels));
                let got = dec.read_frames_into(self.chunk_frames, &mut raw_f32)?;
                if got == 0 {
                    return Ok(None);
                }
            }
            ChunkReaderSource::Symphonia(dec) => {
                raw_channels = dec.output_channels();
                raw_f32.reserve(self.chunk_frames.saturating_mul(raw_channels));
                let got = dec.read_frames_into(self.chunk_frames, &mut raw_f32)?;
                if got == 0 {
                    return Ok(None);
                }
            }
            ChunkReaderSource::Buffered {
                format,
                samples,
                cursor_frames,
            } => {
                let ch = format.channels as usize;
                raw_channels = ch;
                let total_frames = samples.len() / ch;
                if *cursor_frames >= total_frames {
                    return Ok(None);
                }
                let end = (*cursor_frames + self.chunk_frames).min(total_frames);
                raw_f32.extend_from_slice(&samples[*cursor_frames * ch..end * ch]);
                *cursor_frames = end;
            }
        }

        if let Some(target_sr) = self.target_sr {
            if target_sr != self.in_format.sample_rate {
                raw_f32 = crate::dsp::resample_interleaved_f32(
                    &raw_f32,
                    raw_channels,
                    self.in_format.sample_rate,
                    target_sr,
                )?;
            }
        }
        let out_frames = raw_f32.len().checked_div(raw_channels).unwrap_or(0);
        Ok(Some((raw_f32, out_frames)))
    }
}
