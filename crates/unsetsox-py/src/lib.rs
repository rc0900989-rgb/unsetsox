//! Python bindings for `unsetsox-core` via PyO3 (`abi3-py39`) + maturin.
//!
//! Exposes zero-system-dependency entry points:
//! - `info(path)` / `info_bytes(data)` -> structured audio metadata `dict`
//! - `convert(input_path, output_path, ...)` / `process_bytes(data, ...)` -> file & bytes DSP
//! - `loudnorm(input_path, output_path=None, ...)` -> ITU-R BS.1770-4 / EBU R128 measure & normalize
//! - `load(path, sr=None, mono=False, offset=0.0, duration=None, ...)` -> zero-temp-file NumPy `ndarray`
//! - `load_bytes(data, ...)` -> in-memory bytes to NumPy `ndarray`
//! - `save(path, samples, sample_rate, ...)` -> NumPy/PyTorch array to atomic audio file
//! - `process_array(samples, sample_rate, effects=None, ...)` -> in-memory array DSP pipeline
//! - `split_silence(path, ...)` / `split_silence_array(samples, sample_rate, ...)` -> RMS silence segmentation

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use pyo3::exceptions::{PyImportError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyBytes, PyDict, PyList, PyTuple};

use unsetsox_core::{
    audit_buffer, audit_file, build_effect, decode_bytes, decode_bytes_slice, decode_file,
    decode_file_slice, decode_flac_slice_f32, decode_raw_wav_to_f32_le_bytes, decode_wav_slice_f32,
    encode_bytes, encode_file, extract_segments, inspect_bytes, inspect_file, istft_f32,
    measure_loudness, mel_spectrogram_f32, mfcc_f32, read_wav_slice_raw, resample_interleaved_f32,
    split_silence, split_silence_f32, stft_complex_f32, stft_f32, AudioAuditReport, AudioBuffer,
    AudioChunkReader, AudioFormat, AudioMetadata, AuditThresholds, CoreError, EffectChain,
    FileFormat, FileFormatOptions, MelConfig, MfccConfig, RawWavSlice, SilenceSegment,
    SplitSilenceConfig, StftConfig,
};

const KNOWN_EFFECTS: &[&str] = &[
    "trim",
    "pad",
    "gain",
    "vol",
    "channels",
    "remix",
    "rate",
    "silence",
    "fade",
    "highpass",
    "lowpass",
    "equalizer",
    "stats",
    "norm",
    "loudnorm",
    "spectrogram",
    "dither",
    "dcshift",
    "compand",
    "speed",
    "tempo",
    "pitch",
    "reverse",
];

/// Option flags that take a following argument token, so a value matching a known
/// effect name (e.g. `spectrogram -t gain`) is not mis-split as a new effect.
const VALUE_FLAGS: &[&str] = &["-t", "-o", "-c", "-d", "-w", "-x", "-y", "-z", "-q"];

/// Accepts both flat (`["rate 48000", "gain -3"]` or `["rate", "48000", "gain", "-3"]`)
/// and nested (`[["rate", "48000"], ["gain", "-3"]]`) effect specifications.
///
/// `Flat` is listed first because in Python a `str` is itself a `Sequence[str]`, so trying
/// `Nested` first would unpack `"rate 48000"` into single-character strings.
#[derive(FromPyObject)]
enum EffectsArg {
    Flat(Vec<String>),
    Nested(Vec<Vec<String>>),
}

#[derive(Clone, Copy)]
enum ArrayDtype {
    Float32,
    Float64,
}

impl ArrayDtype {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "float32" | "f32" | "<f4" => Ok(Self::Float32),
            "float64" | "f64" | "<f8" => Ok(Self::Float64),
            other => Err(PyValueError::new_err(format!(
                "unsupported dtype '{other}'; expected 'float32' or 'float64'"
            ))),
        }
    }

    fn numpy_str(self) -> &'static str {
        match self {
            Self::Float32 => "<f4",
            Self::Float64 => "<f8",
        }
    }
}

fn core_err_to_py(err: CoreError) -> PyErr {
    match err {
        CoreError::InvalidInput(msg) | CoreError::Unsupported(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn import_numpy<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    py.import("numpy").map_err(|_| {
        PyImportError::new_err(
            "numpy is required for array APIs (load, save, process_array, split_silence with include_audio=True); install it with `pip install numpy`",
        )
    })
}

fn maybe_to_torch<'py>(
    py: Python<'py>,
    arr: Bound<'py, PyAny>,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if !as_torch {
        return Ok(arr);
    }
    let torch = py.import("torch").map_err(|_| {
        PyImportError::new_err(
            "PyTorch is required when `as_torch=True`; install it with `pip install torch`",
        )
    })?;
    torch.call_method1("from_numpy", (arr,))
}

/// Fast `f32` decode helper for WAV/RF64 and FLAC with fused mono downmix and slicing.
fn decode_fast_f32_slice(
    path: &Path,
    offset: f64,
    duration: Option<f64>,
    mono: bool,
) -> std::result::Result<Option<(AudioFormat, Vec<f32>)>, CoreError> {
    let opts = FileFormatOptions::default();
    if let Some(res) = decode_wav_slice_f32(path, &opts, offset, duration, mono)? {
        return Ok(Some(res));
    }
    decode_flac_slice_f32(path, &opts, offset, duration, mono)
}

fn metadata_to_dict<'py>(
    py: Python<'py>,
    path: Option<&str>,
    meta: &AudioMetadata,
) -> PyResult<Bound<'py, PyDict>> {
    let sr = meta.sample_rate;
    let ch = meta.channels;
    let bps = meta.bits_per_sample;
    let samples = meta.total_frames.unwrap_or(0);
    let duration_secs = if sr > 0 {
        (samples as f64) / f64::from(sr)
    } else {
        0.0
    };
    let bitrate = match meta.total_frames {
        Some(frames) if frames > 0 && sr > 0 => {
            let dur = (frames as f64) / f64::from(sr);
            ((meta.file_size as f64) * 8.0 / dur).round() as u64
        }
        _ => u64::from(sr)
            .saturating_mul(u64::from(ch))
            .saturating_mul(u64::from(bps)),
    };

    let dict = PyDict::new(py);
    if let Some(p) = path {
        dict.set_item("path", p)?;
    }
    dict.set_item("format", meta.file_format.as_sox_name())?;
    dict.set_item("sample_rate", sr)?;
    dict.set_item("channels", ch)?;
    dict.set_item("bits_per_sample", bps)?;
    dict.set_item("samples", samples)?;
    dict.set_item("duration_secs", duration_secs)?;
    dict.set_item("bitrate", bitrate)?;
    dict.set_item("encoding", meta.encoding.as_soxi_name())?;
    Ok(dict)
}

/// Parses a flat or space-separated `list[str]` of SoX effect tokens into an `EffectChain`.
///
/// Accepts both `["gain", "-3", "reverse"]` and `["gain -3", "reverse"]`.
fn parse_flat_effects(effects: &[String]) -> std::result::Result<EffectChain, CoreError> {
    let mut tokens: Vec<String> = Vec::new();
    for entry in effects {
        for tok in entry.split_whitespace() {
            tokens.push(tok.to_string());
        }
    }

    let mut chain = EffectChain::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let name = &tokens[i];
        let mut args: Vec<String> = Vec::new();
        i += 1;
        while i < tokens.len() {
            let prev_takes_val = args
                .last()
                .is_some_and(|prev| VALUE_FLAGS.contains(&prev.as_str()));
            if !prev_takes_val && KNOWN_EFFECTS.contains(&tokens[i].as_str()) {
                break;
            }
            args.push(tokens[i].clone());
            i += 1;
        }
        let eff = build_effect(name, &args)?;
        chain.push(eff);
    }
    Ok(chain)
}

fn parse_effects_arg(effects: Option<EffectsArg>) -> std::result::Result<EffectChain, CoreError> {
    match effects {
        None => Ok(EffectChain::new()),
        Some(EffectsArg::Flat(list)) if list.is_empty() => Ok(EffectChain::new()),
        Some(EffectsArg::Flat(list)) => parse_flat_effects(&list),
        Some(EffectsArg::Nested(specs)) => {
            let mut chain = EffectChain::new();
            for spec in specs {
                let Some((name, args)) = spec.split_first() else {
                    return Err(CoreError::InvalidInput(
                        "each effect entry must be a non-empty list [name, ...args]".to_string(),
                    ));
                };
                let eff = build_effect(name, args)?;
                chain.push(eff);
            }
            Ok(chain)
        }
    }
}

fn apply_post_format_overrides(
    buffer: AudioBuffer,
    sample_rate: Option<u32>,
    channels: Option<u32>,
) -> std::result::Result<AudioBuffer, CoreError> {
    let mut post_chain = EffectChain::new();
    let mut needs_post = false;
    let cur_ch = buffer.format().channels;
    let cur_sr = buffer.format().sample_rate;
    let downmix_first = channels.is_some_and(|ch| ch < cur_ch);

    if downmix_first {
        if let Some(ch) = channels {
            post_chain.push(build_effect("channels", &[ch.to_string()])?);
            needs_post = true;
        }
    }
    if let Some(sr) = sample_rate {
        if sr != cur_sr {
            post_chain.push(build_effect("rate", &[sr.to_string()])?);
            needs_post = true;
        }
    }
    if !downmix_first {
        if let Some(ch) = channels {
            if ch != cur_ch {
                post_chain.push(build_effect("channels", &[ch.to_string()])?);
                needs_post = true;
            }
        }
    }
    if needs_post {
        post_chain.process_all(buffer)
    } else {
        Ok(buffer)
    }
}

/// Packs an `AudioBuffer` into raw little-endian bytes (`float32` or `float64`) in either
/// interleaved `(frames, channels)` or planar `(channels, frames)` layout.
fn pack_buffer_bytes(buffer: &AudioBuffer, dtype: ArrayDtype, channels_first: bool) -> Vec<u8> {
    let frames = buffer.frames();
    let ch = buffer.format().channels as usize;
    let samples = buffer.samples();
    let elem_bytes = match dtype {
        ArrayDtype::Float32 => 4usize,
        ArrayDtype::Float64 => 8usize,
    };
    let mut out = Vec::with_capacity(samples.len().saturating_mul(elem_bytes));

    if !channels_first || ch <= 1 {
        match dtype {
            ArrayDtype::Float32 => {
                for &s in samples {
                    out.extend_from_slice(&(s as f32).to_le_bytes());
                }
            }
            ArrayDtype::Float64 => {
                for &s in samples {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    } else {
        match dtype {
            ArrayDtype::Float32 => {
                for c in 0..ch {
                    for f in 0..frames {
                        let s = samples[f * ch + c] as f32;
                        out.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            ArrayDtype::Float64 => {
                for c in 0..ch {
                    for f in 0..frames {
                        let s = samples[f * ch + c];
                        out.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// Converts packed little-endian bytes into a writable C-contiguous NumPy `ndarray`
/// without any C-API dependency (100% `abi3-py39` and NumPy 1.x/2.x compatible).
fn bytes_to_numpy<'py>(
    py: Python<'py>,
    raw: &[u8],
    frames: usize,
    channels: u32,
    dtype: ArrayDtype,
    channels_first: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    // Using `bytearray` gives a writable, C-contiguous NumPy view with zero extra `.copy()`.
    let py_buf = PyByteArray::new(py, raw);
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype.numpy_str())?;
    let flat = np.call_method("frombuffer", (py_buf,), Some(&kwargs))?;

    if channels == 1 && !channels_first {
        let shape = PyTuple::new(py, [frames])?;
        flat.call_method1("reshape", (shape,))
    } else if channels_first {
        let shape = PyTuple::new(py, [channels as usize, frames])?;
        flat.call_method1("reshape", (shape,))
    } else {
        let shape = PyTuple::new(py, [frames, channels as usize])?;
        flat.call_method1("reshape", (shape,))
    }
}

/// Writes `f32` samples directly into a Python `bytearray` with zero intermediate `Vec<u8>`
/// allocation, returning a writable C-contiguous NumPy `ndarray`.
fn f32_slice_to_numpy<'py>(
    py: Python<'py>,
    samples: &[f32],
    frames: usize,
    channels: u32,
    channels_first: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    let ch = channels as usize;
    let byte_len = samples.len().saturating_mul(4);
    let py_buf = PyByteArray::new_with(py, byte_len, |dst: &mut [u8]| -> PyResult<()> {
        if !channels_first || ch <= 1 {
            for (chunk, &s) in dst.chunks_exact_mut(4).zip(samples.iter()) {
                chunk.copy_from_slice(&s.to_le_bytes());
            }
        } else {
            let mut pos = 0usize;
            for c in 0..ch {
                for f in 0..frames {
                    let bytes = samples[f * ch + c].to_le_bytes();
                    dst[pos..pos + 4].copy_from_slice(&bytes);
                    pos += 4;
                }
            }
        }
        Ok(())
    })?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "<f4")?;
    let flat = np.call_method("frombuffer", (py_buf,), Some(&kwargs))?;

    if channels == 1 && !channels_first {
        let shape = PyTuple::new(py, [frames])?;
        flat.call_method1("reshape", (shape,))
    } else if channels_first {
        let shape = PyTuple::new(py, [ch, frames])?;
        flat.call_method1("reshape", (shape,))
    } else {
        let shape = PyTuple::new(py, [frames, ch])?;
        flat.call_method1("reshape", (shape,))
    }
}

/// Decodes a [`RawWavSlice`] directly into a Python `bytearray` with zero intermediate
/// `Vec<f32>` or `Vec<u8>` allocation, returning a writable C-contiguous NumPy `ndarray`.
fn raw_wav_slice_to_numpy<'py>(
    py: Python<'py>,
    slice: &RawWavSlice,
    channels_first: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    let channels = slice.out_format.channels;
    let ch = channels as usize;
    let frames = slice.frames;
    let byte_len = frames.saturating_mul(ch).saturating_mul(4);
    let py_buf = PyByteArray::new_with(py, byte_len, |dst: &mut [u8]| -> PyResult<()> {
        decode_raw_wav_to_f32_le_bytes(slice, dst, channels_first).map_err(core_err_to_py)
    })?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "<f4")?;
    let flat = np.call_method("frombuffer", (py_buf,), Some(&kwargs))?;

    if channels == 1 && !channels_first {
        let shape = PyTuple::new(py, [frames])?;
        flat.call_method1("reshape", (shape,))
    } else if channels_first {
        let shape = PyTuple::new(py, [ch, frames])?;
        flat.call_method1("reshape", (shape,))
    } else {
        let shape = PyTuple::new(py, [frames, ch])?;
        flat.call_method1("reshape", (shape,))
    }
}

/// Extracts a NumPy `ndarray`, PyTorch `Tensor`, or Python sequence into an `AudioBuffer`.
fn py_array_to_buffer(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    sample_rate: u32,
    channels_first: bool,
) -> PyResult<AudioBuffer> {
    let np = import_numpy(py)?;

    // Seamless PyTorch Tensor support: auto-call `.detach().cpu().numpy()` if available.
    let array_like =
        if samples.hasattr("detach")? && samples.hasattr("cpu")? && samples.hasattr("numpy")? {
            samples
                .call_method0("detach")?
                .call_method0("cpu")?
                .call_method0("numpy")?
        } else {
            samples.clone()
        };

    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "<f8")?;
    let contiguous = np.call_method("ascontiguousarray", (array_like,), Some(&kwargs))?;
    let shape: Vec<usize> = contiguous.getattr("shape")?.extract()?;
    let bytes_obj = contiguous.call_method0("tobytes")?;
    let raw: &[u8] = bytes_obj.extract()?;

    let (frames, channels, interleaved) = match shape.as_slice() {
        [n] => {
            let mut out = Vec::with_capacity(*n);
            for chunk in raw.chunks_exact(8) {
                out.push(f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
            (*n, 1u32, out)
        }
        [d0, d1] => {
            let (frames, ch) = if channels_first {
                (*d1, *d0)
            } else {
                (*d0, *d1)
            };
            let ch_u32 = u32::try_from(ch)
                .map_err(|_| PyValueError::new_err("channel count exceeds u32"))?;
            if channels_first && ch > 1 {
                let mut planar = Vec::with_capacity(frames.saturating_mul(ch));
                for chunk in raw.chunks_exact(8) {
                    planar.push(f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
                let mut out = vec![0.0_f64; frames.saturating_mul(ch)];
                for c in 0..ch {
                    for f in 0..frames {
                        out[f * ch + c] = planar[c * frames + f];
                    }
                }
                (frames, ch_u32, out)
            } else {
                let mut out = Vec::with_capacity(frames.saturating_mul(ch));
                for chunk in raw.chunks_exact(8) {
                    out.push(f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
                (frames, ch_u32, out)
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "expected 1D (frames,) or 2D audio array, got shape {other:?}"
            )));
        }
    };

    let _ = frames;
    let fmt = AudioFormat::try_new(sample_rate, channels).map_err(core_err_to_py)?;
    AudioBuffer::from_interleaved(fmt, interleaved).map_err(core_err_to_py)
}

fn segment_to_dict<'py>(
    py: Python<'py>,
    seg: &SilenceSegment,
    sample_rate: u32,
    channels: u32,
    audio_arr: Option<Bound<'py, PyAny>>,
    saved_path: Option<&Path>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("index", seg.index)?;
    dict.set_item("start_frame", seg.start_frame)?;
    dict.set_item("end_frame", seg.end_frame)?;
    dict.set_item("start_secs", seg.start_secs)?;
    dict.set_item("end_secs", seg.end_secs)?;
    dict.set_item("duration_secs", seg.duration_secs)?;
    dict.set_item("peak_db", seg.peak_db)?;
    dict.set_item("rms_db", seg.rms_db)?;
    dict.set_item("sample_rate", sample_rate)?;
    dict.set_item("channels", channels)?;
    if let Some(arr) = audio_arr {
        dict.set_item("audio", arr)?;
    }
    if let Some(p) = saved_path {
        dict.set_item("path", p.to_string_lossy().as_ref())?;
    }
    Ok(dict)
}

/// Inspects an audio file and returns a metadata dictionary matching `unsetsoxi --json`.
#[pyfunction]
fn info<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let meta = py
        .allow_threads(|| inspect_file(Path::new(path), &FileFormatOptions::default()))
        .map_err(core_err_to_py)?;
    metadata_to_dict(py, Some(path), &meta)
}

/// Inspects in-memory audio bytes with zero temporary files.
#[pyfunction]
fn info_bytes<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let meta = py
        .allow_threads(|| inspect_bytes(data, &FileFormatOptions::default()))
        .map_err(core_err_to_py)?;
    metadata_to_dict(py, None, &meta)
}

/// Processes in-memory audio bytes with optional SoX effects and returns encoded bytes
/// with zero temporary files.
#[pyfunction]
#[pyo3(signature = (data, effects = None, out_format = "wav"))]
fn process_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
    effects: Option<EffectsArg>,
    out_format: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let encoded = py
        .allow_threads(|| -> std::result::Result<Vec<u8>, CoreError> {
            let (in_meta, buffer) = decode_bytes(data, &FileFormatOptions::default())?;
            let mut chain = parse_effects_arg(effects)?;
            let processed = chain.process_all(buffer)?;

            let target_fmt = FileFormat::from_sox_name(out_format)?;
            let out_opts = FileFormatOptions {
                file_format: Some(target_fmt),
                bits_per_sample: Some(match in_meta.bits_per_sample {
                    16 | 24 | 32 => in_meta.bits_per_sample,
                    _ => 16,
                }),
                metadata_annotations: in_meta.annotations,
                aiff_extra_chunks: in_meta.aiff_extra_chunks,
                ..Default::default()
            };
            encode_bytes(&processed, &out_opts)
        })
        .map_err(core_err_to_py)?;
    Ok(PyBytes::new(py, &encoded))
}

/// Converts an audio file with optional SoX-compatible effects and output format overrides.
#[pyfunction]
#[pyo3(signature = (
    input_path,
    output_path,
    effects = None,
    sample_rate = None,
    channels = None,
    bits_per_sample = None,
    format = None
))]
#[allow(clippy::too_many_arguments)]
fn convert<'py>(
    py: Python<'py>,
    input_path: &str,
    output_path: &str,
    effects: Option<EffectsArg>,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    bits_per_sample: Option<u32>,
    format: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (fmt, frames) = py
        .allow_threads(|| -> std::result::Result<(AudioFormat, usize), CoreError> {
            let (in_meta, buffer) =
                decode_file(Path::new(input_path), &FileFormatOptions::default())?;
            let mut chain = parse_effects_arg(effects)?;
            let processed = chain.process_all(buffer)?;
            let processed = apply_post_format_overrides(processed, sample_rate, channels)?;

            if output_path != "-n" {
                let mut out_opts = FileFormatOptions::default();
                if let Some(fmt_name) = format {
                    out_opts.file_format = Some(FileFormat::from_sox_name(&fmt_name)?);
                }
                out_opts.bits_per_sample =
                    Some(bits_per_sample.unwrap_or(match in_meta.bits_per_sample {
                        16 | 24 | 32 => in_meta.bits_per_sample,
                        _ => 16,
                    }));
                out_opts.metadata_annotations = in_meta.annotations;
                out_opts.aiff_extra_chunks = in_meta.aiff_extra_chunks;

                encode_file(Path::new(output_path), &processed, &out_opts)?;
            }

            Ok((processed.format(), processed.frames()))
        })
        .map_err(core_err_to_py)?;

    let duration_secs = if fmt.sample_rate > 0 {
        (frames as f64) / f64::from(fmt.sample_rate)
    } else {
        0.0
    };

    let dict = PyDict::new(py);
    dict.set_item("input_path", input_path)?;
    dict.set_item("output_path", output_path)?;
    dict.set_item("sample_rate", fmt.sample_rate)?;
    dict.set_item("channels", fmt.channels)?;
    dict.set_item("frames", frames)?;
    dict.set_item("duration_secs", duration_secs)?;
    Ok(dict)
}

/// Measures ITU-R BS.1770-4 / EBU R128 Integrated LUFS & 4x True Peak (dBTP),
/// and optionally writes loudness-normalized audio to `output_path`.
#[pyfunction]
#[pyo3(signature = (input_path, output_path = None, target_lufs = -14.0, max_tp_dbtp = -1.0))]
fn loudnorm<'py>(
    py: Python<'py>,
    input_path: &str,
    output_path: Option<&str>,
    target_lufs: f64,
    max_tp_dbtp: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (in_report, out_report_opt) = py
        .allow_threads(|| -> std::result::Result<_, CoreError> {
            let (in_meta, buffer) =
                decode_file(Path::new(input_path), &FileFormatOptions::default())?;
            let in_report = measure_loudness(&buffer);

            let out_report_opt = if let Some(out_p) = output_path {
                let mut chain = EffectChain::new();
                let eff = build_effect(
                    "loudnorm",
                    &[target_lufs.to_string(), max_tp_dbtp.to_string()],
                )?;
                chain.push(eff);
                let processed = chain.process_all(buffer)?;
                let out_report = measure_loudness(&processed);

                let out_opts = FileFormatOptions {
                    bits_per_sample: Some(match in_meta.bits_per_sample {
                        16 | 24 | 32 => in_meta.bits_per_sample,
                        _ => 16,
                    }),
                    metadata_annotations: in_meta.annotations,
                    aiff_extra_chunks: in_meta.aiff_extra_chunks,
                    ..Default::default()
                };
                encode_file(Path::new(out_p), &processed, &out_opts)?;
                Some(out_report)
            } else {
                None
            };

            Ok((in_report, out_report_opt))
        })
        .map_err(core_err_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("input_lufs", in_report.integrated_lufs)?;
    dict.set_item("input_true_peak_dbtp", in_report.true_peak_dbtp)?;
    dict.set_item("input_true_peak_linear", in_report.true_peak_linear)?;

    if let (Some(out_p), Some(out_report)) = (output_path, out_report_opt) {
        dict.set_item("output_path", out_p)?;
        dict.set_item("target_lufs", target_lufs)?;
        dict.set_item("max_tp_dbtp", max_tp_dbtp)?;
        dict.set_item("output_lufs", out_report.integrated_lufs)?;
        dict.set_item("output_true_peak_dbtp", out_report.true_peak_dbtp)?;
    }

    Ok(dict)
}

/// Loads an audio file directly into a NumPy `ndarray` (or PyTorch `Tensor` when `as_torch=True`)
/// with zero temporary files.
///
/// Supports O(1) seek slicing for WAV/RF64 (`offset`, `duration`), fast `f32` decoding for WAV & FLAC,
/// on-the-fly resampling (`sr`), mono downmixing (`mono=True`), SoX effects, and both `(frames, channels)`
/// and `channels_first=True` `(channels, frames)` layouts.
#[pyfunction]
#[pyo3(signature = (
    path,
    sr = None,
    mono = false,
    offset = 0.0,
    duration = None,
    dtype = "float32",
    channels_first = false,
    effects = None,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn load<'py>(
    py: Python<'py>,
    path: &str,
    sr: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
    dtype: &str,
    channels_first: bool,
    effects: Option<EffectsArg>,
    as_torch: bool,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let dt = ArrayDtype::parse(dtype)?;
    let _ = import_numpy(py)?;

    // Fast path for float32 WAV/RF64 & FLAC loads without custom SoX effects.
    if matches!(dt, ArrayDtype::Float32) && effects.is_none() {
        if sr.is_none() {
            let raw_opt = py
                .allow_threads(|| {
                    read_wav_slice_raw(
                        Path::new(path),
                        &FileFormatOptions::default(),
                        offset,
                        duration,
                        mono,
                    )
                })
                .map_err(core_err_to_py)?;
            if let Some(raw_slice) = raw_opt {
                let sample_rate = raw_slice.out_format.sample_rate;
                let arr = raw_wav_slice_to_numpy(py, &raw_slice, channels_first)?;
                return Ok((maybe_to_torch(py, arr, as_torch)?, sample_rate));
            }
        }
        let fast = py
            .allow_threads(
                || -> std::result::Result<Option<(Vec<f32>, usize, AudioFormat)>, CoreError> {
                    let Some((mut fmt, mut samples)) =
                        decode_fast_f32_slice(Path::new(path), offset, duration, mono)?
                    else {
                        return Ok(None);
                    };
                    if let Some(target_sr) = sr {
                        if target_sr != fmt.sample_rate {
                            samples = resample_interleaved_f32(
                                &samples,
                                fmt.channels as usize,
                                fmt.sample_rate,
                                target_sr,
                            )?;
                            fmt.sample_rate = target_sr;
                        }
                    }
                    let frames = samples
                        .len()
                        .checked_div(fmt.channels as usize)
                        .unwrap_or(0);
                    Ok(Some((samples, frames, fmt)))
                },
            )
            .map_err(core_err_to_py)?;

        if let Some((samples, frames, fmt)) = fast {
            let arr = f32_slice_to_numpy(py, &samples, frames, fmt.channels, channels_first)?;
            return Ok((maybe_to_torch(py, arr, as_torch)?, fmt.sample_rate));
        }
    }

    let (raw, frames, fmt) = py
        .allow_threads(
            || -> std::result::Result<(Vec<u8>, usize, AudioFormat), CoreError> {
                let (_, buffer) = decode_file_slice(
                    Path::new(path),
                    &FileFormatOptions::default(),
                    offset,
                    duration,
                )?;
                let mut chain = parse_effects_arg(effects)?;
                let processed = chain.process_all(buffer)?;
                let target_ch = if mono { Some(1) } else { None };
                let processed = apply_post_format_overrides(processed, sr, target_ch)?;
                let fmt = processed.format();
                let frames = processed.frames();
                let raw = pack_buffer_bytes(&processed, dt, channels_first);
                Ok((raw, frames, fmt))
            },
        )
        .map_err(core_err_to_py)?;

    let arr = bytes_to_numpy(py, &raw, frames, fmt.channels, dt, channels_first)?;
    Ok((maybe_to_torch(py, arr, as_torch)?, fmt.sample_rate))
}

/// Loads in-memory audio bytes directly into a NumPy `ndarray` (or PyTorch `Tensor`) with zero temporary files.
#[pyfunction]
#[pyo3(signature = (
    data,
    sr = None,
    mono = false,
    offset = 0.0,
    duration = None,
    dtype = "float32",
    channels_first = false,
    effects = None,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn load_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
    sr: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
    dtype: &str,
    channels_first: bool,
    effects: Option<EffectsArg>,
    as_torch: bool,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let dt = ArrayDtype::parse(dtype)?;
    let _ = import_numpy(py)?;

    let (raw, frames, fmt) = py
        .allow_threads(
            || -> std::result::Result<(Vec<u8>, usize, AudioFormat), CoreError> {
                let (_, buffer) =
                    decode_bytes_slice(data, &FileFormatOptions::default(), offset, duration)?;
                let mut chain = parse_effects_arg(effects)?;
                let processed = chain.process_all(buffer)?;
                let target_ch = if mono { Some(1) } else { None };
                let processed = apply_post_format_overrides(processed, sr, target_ch)?;
                let fmt = processed.format();
                let frames = processed.frames();
                let raw = pack_buffer_bytes(&processed, dt, channels_first);
                Ok((raw, frames, fmt))
            },
        )
        .map_err(core_err_to_py)?;

    let arr = bytes_to_numpy(py, &raw, frames, fmt.channels, dt, channels_first)?;
    Ok((maybe_to_torch(py, arr, as_torch)?, fmt.sample_rate))
}

enum BatchLoadedItem {
    F32(Vec<f32>, usize, AudioFormat),
    Raw(Vec<u8>, usize, AudioFormat),
}

/// Loads a batch of audio files in parallel across native Rust worker threads (GIL released).
///
/// - When `pad=False` (default): returns `list[tuple[np.ndarray | Tensor, int]]` preserving input order.
/// - When `pad=True`: zero-pads all items to the longest clip and returns `(batch_array, lengths, sample_rate)`
///   where `lengths` is an `int64` array of original frame counts.
#[pyfunction]
#[pyo3(signature = (
    paths,
    sr = None,
    mono = false,
    offset = 0.0,
    duration = None,
    dtype = "float32",
    channels_first = false,
    jobs = None,
    pad = false,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn load_batch<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    sr: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
    dtype: &str,
    channels_first: bool,
    jobs: Option<usize>,
    pad: bool,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let dt = ArrayDtype::parse(dtype)?;
    let np = import_numpy(py)?;
    if paths.is_empty() {
        if pad {
            let empty_arr = np.call_method1("zeros", ((0usize, 0usize), dt.numpy_str()))?;
            let empty_len = np.call_method1("zeros", ((0usize,), "<i8"))?;
            let out_sr = sr.unwrap_or(0);
            let tuple = PyTuple::new(
                py,
                [
                    maybe_to_torch(py, empty_arr, as_torch)?,
                    maybe_to_torch(py, empty_len, as_torch)?,
                    out_sr.into_pyobject(py)?.into_any(),
                ],
            )?;
            return Ok(tuple.into_any());
        }
        return Ok(PyList::empty(py).into_any());
    }

    let default_jobs = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    let worker_count = jobs.unwrap_or(default_jobs).clamp(1, paths.len());

    let loaded: Vec<BatchLoadedItem> = py
        .allow_threads(|| -> std::result::Result<Vec<BatchLoadedItem>, CoreError> {
            let next_idx = AtomicUsize::new(0);
            let slots: Mutex<Vec<Option<BatchLoadedItem>>> =
                Mutex::new((0..paths.len()).map(|_| None).collect());
            let first_err: Mutex<Option<CoreError>> = Mutex::new(None);

            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    scope.spawn(|| loop {
                        if first_err.lock().map(|g| g.is_some()).unwrap_or(false) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= paths.len() {
                            break;
                        }
                        let path = Path::new(&paths[idx]);
                        let res = (|| -> std::result::Result<BatchLoadedItem, CoreError> {
                            if matches!(dt, ArrayDtype::Float32) {
                                if let Some((mut fmt, mut samples)) =
                                    decode_fast_f32_slice(path, offset, duration, mono)?
                                {
                                    if let Some(target_sr) = sr {
                                        if target_sr != fmt.sample_rate {
                                            samples = resample_interleaved_f32(
                                                &samples,
                                                fmt.channels as usize,
                                                fmt.sample_rate,
                                                target_sr,
                                            )?;
                                            fmt.sample_rate = target_sr;
                                        }
                                    }
                                    let frames = samples
                                        .len()
                                        .checked_div(fmt.channels as usize)
                                        .unwrap_or(0);
                                    return Ok(BatchLoadedItem::F32(samples, frames, fmt));
                                }
                            }
                            let (_, buffer) = decode_file_slice(
                                path,
                                &FileFormatOptions::default(),
                                offset,
                                duration,
                            )?;
                            let target_ch = if mono { Some(1) } else { None };
                            let processed = apply_post_format_overrides(buffer, sr, target_ch)?;
                            let fmt = processed.format();
                            let frames = processed.frames();
                            let raw = pack_buffer_bytes(&processed, dt, channels_first);
                            Ok(BatchLoadedItem::Raw(raw, frames, fmt))
                        })();

                        match res {
                            Ok(item) => {
                                if let Ok(mut guard) = slots.lock() {
                                    guard[idx] = Some(item);
                                }
                            }
                            Err(err) => {
                                if let Ok(mut guard) = first_err.lock() {
                                    if guard.is_none() {
                                        *guard = Some(err);
                                    }
                                }
                                break;
                            }
                        }
                    });
                }
            });

            if let Ok(mut err_guard) = first_err.lock() {
                if let Some(err) = err_guard.take() {
                    return Err(err);
                }
            }

            let mut out = Vec::with_capacity(paths.len());
            if let Ok(mut guard) = slots.lock() {
                for slot in guard.iter_mut() {
                    if let Some(item) = slot.take() {
                        out.push(item);
                    }
                }
            }
            Ok(out)
        })
        .map_err(core_err_to_py)?;

    if pad {
        let mut max_frames = 0usize;
        let mut common_ch: Option<u32> = None;
        let mut common_sr: Option<u32> = None;
        let mut lengths: Vec<i64> = Vec::with_capacity(loaded.len());

        for item in &loaded {
            let (frames, fmt) = match item {
                BatchLoadedItem::F32(_, f, fmt) | BatchLoadedItem::Raw(_, f, fmt) => (*f, *fmt),
            };
            if let Some(prev_ch) = common_ch {
                if prev_ch != fmt.channels {
                    return Err(PyValueError::new_err(format!(
                        "load_batch(pad=True) requires matching channel counts across files (got {prev_ch} and {}); pass mono=True to unify",
                        fmt.channels
                    )));
                }
            } else {
                common_ch = Some(fmt.channels);
            }
            if let Some(prev_sr) = common_sr {
                if prev_sr != fmt.sample_rate {
                    return Err(PyValueError::new_err(format!(
                        "load_batch(pad=True) requires matching sample rates across files (got {prev_sr} and {}); pass sr=... to resample",
                        fmt.sample_rate
                    )));
                }
            } else {
                common_sr = Some(fmt.sample_rate);
            }
            max_frames = max_frames.max(frames);
            lengths.push(frames as i64);
        }

        let ch = common_ch.unwrap_or(1) as usize;
        let out_sr = common_sr.unwrap_or(0);
        let batch_n = loaded.len();
        let shape_obj = if ch == 1 {
            PyTuple::new(py, [batch_n, max_frames])?.into_any()
        } else if channels_first {
            PyTuple::new(py, [batch_n, ch, max_frames])?.into_any()
        } else {
            PyTuple::new(py, [batch_n, max_frames, ch])?.into_any()
        };
        let batch_arr = np.call_method1("zeros", (shape_obj, dt.numpy_str()))?;
        for (idx, item) in loaded.into_iter().enumerate() {
            let (arr, frames) = match item {
                BatchLoadedItem::F32(samples, f, fmt) => (
                    f32_slice_to_numpy(py, &samples, f, fmt.channels, channels_first)?,
                    f,
                ),
                BatchLoadedItem::Raw(raw, f, fmt) => (
                    bytes_to_numpy(py, &raw, f, fmt.channels, dt, channels_first)?,
                    f,
                ),
            };
            if frames > 0 {
                let slice_0_f = pyo3::types::PySlice::new(py, 0, frames as isize, 1);
                if ch == 1 {
                    let key = PyTuple::new(
                        py,
                        [idx.into_pyobject(py)?.into_any(), slice_0_f.into_any()],
                    )?;
                    batch_arr.set_item(key, arr)?;
                } else if channels_first {
                    let all_ch = pyo3::types::PySlice::new(py, 0, ch as isize, 1);
                    let key = PyTuple::new(
                        py,
                        [
                            idx.into_pyobject(py)?.into_any(),
                            all_ch.into_any(),
                            slice_0_f.into_any(),
                        ],
                    )?;
                    batch_arr.set_item(key, arr)?;
                } else {
                    let all_ch = pyo3::types::PySlice::new(py, 0, ch as isize, 1);
                    let key = PyTuple::new(
                        py,
                        [
                            idx.into_pyobject(py)?.into_any(),
                            slice_0_f.into_any(),
                            all_ch.into_any(),
                        ],
                    )?;
                    batch_arr.set_item(key, arr)?;
                }
            }
        }
        let len_kwargs = PyDict::new(py);
        len_kwargs.set_item("dtype", "<i8")?;
        let lengths_arr = np.call_method("array", (lengths,), Some(&len_kwargs))?;
        let tuple = PyTuple::new(
            py,
            [
                maybe_to_torch(py, batch_arr, as_torch)?,
                maybe_to_torch(py, lengths_arr, as_torch)?,
                out_sr.into_pyobject(py)?.into_any(),
            ],
        )?;
        return Ok(tuple.into_any());
    }

    let py_list = PyList::empty(py);
    for item in loaded {
        let (arr, out_sr) = match item {
            BatchLoadedItem::F32(samples, frames, fmt) => (
                f32_slice_to_numpy(py, &samples, frames, fmt.channels, channels_first)?,
                fmt.sample_rate,
            ),
            BatchLoadedItem::Raw(raw, frames, fmt) => (
                bytes_to_numpy(py, &raw, frames, fmt.channels, dt, channels_first)?,
                fmt.sample_rate,
            ),
        };
        py_list.append((maybe_to_torch(py, arr, as_torch)?, out_sr))?;
    }
    Ok(py_list.into_any())
}

/// Saves a NumPy `ndarray` or PyTorch `Tensor` atomically to an audio file (WAV, FLAC, AIFF, RAW).
#[pyfunction]
#[pyo3(signature = (
    path,
    samples,
    sample_rate,
    bits_per_sample = 16,
    format = None,
    channels_first = false
))]
fn save<'py>(
    py: Python<'py>,
    path: &str,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    bits_per_sample: u32,
    format: Option<String>,
    channels_first: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let buffer = py_array_to_buffer(py, samples, sample_rate, channels_first)?;
    let fmt = buffer.format();
    let frames = buffer.frames();

    py.allow_threads(|| -> std::result::Result<(), CoreError> {
        let mut out_opts = FileFormatOptions {
            bits_per_sample: Some(bits_per_sample),
            ..Default::default()
        };
        if let Some(fmt_name) = format {
            out_opts.file_format = Some(FileFormat::from_sox_name(&fmt_name)?);
        }
        encode_file(Path::new(path), &buffer, &out_opts)
    })
    .map_err(core_err_to_py)?;

    let duration_secs = if fmt.sample_rate > 0 {
        (frames as f64) / f64::from(fmt.sample_rate)
    } else {
        0.0
    };

    let dict = PyDict::new(py);
    dict.set_item("path", path)?;
    dict.set_item("sample_rate", fmt.sample_rate)?;
    dict.set_item("channels", fmt.channels)?;
    dict.set_item("frames", frames)?;
    dict.set_item("duration_secs", duration_secs)?;
    Ok(dict)
}

/// Runs a SoX DSP effect chain directly on an in-memory NumPy `ndarray` or PyTorch `Tensor`
/// and returns `(processed_array, output_sample_rate)` with zero temporary files.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    effects = None,
    target_sr = None,
    mono = false,
    dtype = "float32",
    channels_first = false
))]
#[allow(clippy::too_many_arguments)]
fn process_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    effects: Option<EffectsArg>,
    target_sr: Option<u32>,
    mono: bool,
    dtype: &str,
    channels_first: bool,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let dt = ArrayDtype::parse(dtype)?;
    let buffer = py_array_to_buffer(py, samples, sample_rate, channels_first)?;

    let (raw, frames, fmt) = py
        .allow_threads(
            || -> std::result::Result<(Vec<u8>, usize, AudioFormat), CoreError> {
                let mut chain = parse_effects_arg(effects)?;
                let processed = chain.process_all(buffer)?;
                let target_ch = if mono { Some(1) } else { None };
                let processed = apply_post_format_overrides(processed, target_sr, target_ch)?;
                let fmt = processed.format();
                let frames = processed.frames();
                let raw = pack_buffer_bytes(&processed, dt, channels_first);
                Ok((raw, frames, fmt))
            },
        )
        .map_err(core_err_to_py)?;

    let arr = bytes_to_numpy(py, &raw, frames, fmt.channels, dt, channels_first)?;
    Ok((arr, fmt.sample_rate))
}

/// Splits an audio file into non-silent segments using windowed RMS detection.
///
/// Optionally returns each segment's NumPy array (`include_audio=True`) and/or writes
/// numbered audio files (`0001.wav`, `0002.wav`, ...) into `out_dir`.
#[pyfunction]
#[pyo3(name = "split_silence")]
#[pyo3(signature = (
    path,
    threshold_db = -40.0,
    min_silence_secs = 0.3,
    min_speech_secs = 0.25,
    keep_silence_secs = 0.05,
    frame_ms = 20.0,
    hop_ms = 10.0,
    sr = None,
    mono = false,
    include_audio = false,
    dtype = "float32",
    channels_first = false,
    out_dir = None,
    out_format = "wav"
))]
#[allow(clippy::too_many_arguments)]
fn py_split_silence<'py>(
    py: Python<'py>,
    path: &str,
    threshold_db: f64,
    min_silence_secs: f64,
    min_speech_secs: f64,
    keep_silence_secs: f64,
    frame_ms: f64,
    hop_ms: f64,
    sr: Option<u32>,
    mono: bool,
    include_audio: bool,
    dtype: &str,
    channels_first: bool,
    out_dir: Option<&str>,
    out_format: &str,
) -> PyResult<Bound<'py, PyList>> {
    let dt = ArrayDtype::parse(dtype)?;
    if include_audio {
        let _ = import_numpy(py)?;
    }

    let cfg = SplitSilenceConfig {
        threshold_db,
        min_silence_secs,
        min_speech_secs,
        keep_silence_secs,
        frame_ms,
        hop_ms,
    };

    // Fast f32 path for WAV/RF64 & FLAC when not exporting files to disk: avoids f64 buffers entirely.
    if matches!(dt, ArrayDtype::Float32) && out_dir.is_none() {
        type FastSplitResult = (AudioFormat, Vec<f32>, Vec<SilenceSegment>);
        let fast = py
            .allow_threads(
                || -> std::result::Result<Option<FastSplitResult>, CoreError> {
                    let Some((mut fmt, mut samples)) =
                        decode_fast_f32_slice(Path::new(path), 0.0, None, mono)?
                    else {
                        return Ok(None);
                    };
                    if let Some(target_sr) = sr {
                        if target_sr != fmt.sample_rate {
                            samples = resample_interleaved_f32(
                                &samples,
                                fmt.channels as usize,
                                fmt.sample_rate,
                                target_sr,
                            )?;
                            fmt.sample_rate = target_sr;
                        }
                    }
                    let segments = split_silence_f32(&samples, fmt, &cfg)?;
                    Ok(Some((fmt, samples, segments)))
                },
            )
            .map_err(core_err_to_py)?;

        if let Some((fmt, samples, segments)) = fast {
            let ch = fmt.channels as usize;
            let py_list = PyList::empty(py);
            for seg in segments {
                let audio_arr = if include_audio {
                    let frames = seg.end_frame.saturating_sub(seg.start_frame);
                    let slice = &samples[seg.start_frame * ch..seg.end_frame * ch];
                    Some(f32_slice_to_numpy(
                        py,
                        slice,
                        frames,
                        fmt.channels,
                        channels_first,
                    )?)
                } else {
                    None
                };
                let dict =
                    segment_to_dict(py, &seg, fmt.sample_rate, fmt.channels, audio_arr, None)?;
                py_list.append(dict)?;
            }
            return Ok(py_list);
        }
    }

    type PackedAudio = (Vec<u8>, usize);
    type SplitFileEntry = (SilenceSegment, Option<PackedAudio>, Option<PathBuf>);

    let (fmt, results) = py
        .allow_threads(
            || -> std::result::Result<(AudioFormat, Vec<SplitFileEntry>), CoreError> {
                let (in_meta, buffer) =
                    decode_file(Path::new(path), &FileFormatOptions::default())?;
                let target_ch = if mono { Some(1) } else { None };
                let buffer = apply_post_format_overrides(buffer, sr, target_ch)?;
                let fmt = buffer.format();
                let segments = split_silence(&buffer, &cfg)?;

                let need_buffers = include_audio || out_dir.is_some();
                let seg_buffers = if need_buffers {
                    extract_segments(&buffer, &segments)?
                } else {
                    Vec::new()
                };

                let target_file_fmt = if out_dir.is_some() {
                    Some(FileFormat::from_sox_name(out_format)?)
                } else {
                    None
                };
                if let Some(dir) = out_dir {
                    fs::create_dir_all(dir)?;
                }

                let mut out = Vec::with_capacity(segments.len());
                for (idx, seg) in segments.into_iter().enumerate() {
                    let packed = if include_audio {
                        let sb = &seg_buffers[idx];
                        Some((pack_buffer_bytes(sb, dt, channels_first), sb.frames()))
                    } else {
                        None
                    };
                    let saved = if let (Some(dir), Some(ff)) = (out_dir, target_file_fmt) {
                        let ext = ff.as_sox_name();
                        let file_path = Path::new(dir).join(format!("{:04}.{ext}", idx + 1));
                        let out_opts = FileFormatOptions {
                            file_format: Some(ff),
                            bits_per_sample: Some(match in_meta.bits_per_sample {
                                16 | 24 | 32 => in_meta.bits_per_sample,
                                _ => 16,
                            }),
                            ..Default::default()
                        };
                        encode_file(&file_path, &seg_buffers[idx], &out_opts)?;
                        Some(file_path)
                    } else {
                        None
                    };
                    out.push((seg, packed, saved));
                }

                Ok((fmt, out))
            },
        )
        .map_err(core_err_to_py)?;

    let py_list = PyList::empty(py);
    for (seg, packed_opt, saved_opt) in results {
        let audio_arr = match packed_opt {
            Some((raw, frames)) => Some(bytes_to_numpy(
                py,
                &raw,
                frames,
                fmt.channels,
                dt,
                channels_first,
            )?),
            None => None,
        };
        let dict = segment_to_dict(
            py,
            &seg,
            fmt.sample_rate,
            fmt.channels,
            audio_arr,
            saved_opt.as_deref(),
        )?;
        py_list.append(dict)?;
    }

    Ok(py_list)
}

/// Splits an in-memory NumPy `ndarray` or PyTorch `Tensor` into non-silent segments.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    threshold_db = -40.0,
    min_silence_secs = 0.3,
    min_speech_secs = 0.25,
    keep_silence_secs = 0.05,
    frame_ms = 20.0,
    hop_ms = 10.0,
    include_audio = false,
    dtype = "float32",
    channels_first = false
))]
#[allow(clippy::too_many_arguments)]
fn split_silence_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    threshold_db: f64,
    min_silence_secs: f64,
    min_speech_secs: f64,
    keep_silence_secs: f64,
    frame_ms: f64,
    hop_ms: f64,
    include_audio: bool,
    dtype: &str,
    channels_first: bool,
) -> PyResult<Bound<'py, PyList>> {
    let dt = ArrayDtype::parse(dtype)?;
    let buffer = py_array_to_buffer(py, samples, sample_rate, channels_first)?;
    let fmt = buffer.format();
    let cfg = SplitSilenceConfig {
        threshold_db,
        min_silence_secs,
        min_speech_secs,
        keep_silence_secs,
        frame_ms,
        hop_ms,
    };

    type PackedAudio = (Vec<u8>, usize);
    type SplitArrayEntry = (SilenceSegment, Option<PackedAudio>);

    let results = py
        .allow_threads(|| -> std::result::Result<Vec<SplitArrayEntry>, CoreError> {
            let segments = split_silence(&buffer, &cfg)?;
            let seg_buffers = if include_audio {
                extract_segments(&buffer, &segments)?
            } else {
                Vec::new()
            };
            let mut out = Vec::with_capacity(segments.len());
            for (idx, seg) in segments.into_iter().enumerate() {
                let packed = if include_audio {
                    let sb = &seg_buffers[idx];
                    Some((pack_buffer_bytes(sb, dt, channels_first), sb.frames()))
                } else {
                    None
                };
                out.push((seg, packed));
            }
            Ok(out)
        })
        .map_err(core_err_to_py)?;

    let py_list = PyList::empty(py);
    for (seg, packed_opt) in results {
        let audio_arr = match packed_opt {
            Some((raw, frames)) => Some(bytes_to_numpy(
                py,
                &raw,
                frames,
                fmt.channels,
                dt,
                channels_first,
            )?),
            None => None,
        };
        let dict = segment_to_dict(py, &seg, fmt.sample_rate, fmt.channels, audio_arr, None)?;
        py_list.append(dict)?;
    }

    Ok(py_list)
}

fn audit_report_to_dict<'py>(
    py: Python<'py>,
    path: Option<&str>,
    rep: &AudioAuditReport,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    if let Some(p) = path {
        dict.set_item("path", p)?;
    }
    dict.set_item("passed", rep.passed)?;
    dict.set_item("sample_rate", rep.sample_rate)?;
    dict.set_item("channels", rep.channels)?;
    dict.set_item("bits_per_sample", rep.bits_per_sample)?;
    dict.set_item("frames", rep.frames)?;
    dict.set_item("duration_secs", rep.duration_secs)?;
    dict.set_item("peak_linear", rep.peak_linear)?;
    dict.set_item("peak_db", rep.peak_db)?;
    dict.set_item("rms_db", rep.rms_db)?;
    dict.set_item("true_peak_dbtp", rep.true_peak_dbtp)?;
    dict.set_item("integrated_lufs", rep.integrated_lufs)?;
    dict.set_item("dc_offset", rep.dc_offset)?;
    dict.set_item("clipped_samples", rep.clipped_samples)?;
    let issues: Vec<&'static str> = rep.issues.iter().map(|i| i.code()).collect();
    dict.set_item("issues", issues)?;
    Ok(dict)
}

/// Audits an audio file for clipping, True Peak exceedance, DC offset, silence, and LUFS bounds.
#[pyfunction]
#[pyo3(signature = (
    path,
    clip_threshold = 0.9999,
    max_tp_dbtp = -1.0,
    max_dc_offset = 0.005,
    silence_rms_db = -60.0,
    min_lufs = None,
    max_lufs = None
))]
#[allow(clippy::too_many_arguments)]
fn audit<'py>(
    py: Python<'py>,
    path: &str,
    clip_threshold: f64,
    max_tp_dbtp: f64,
    max_dc_offset: f64,
    silence_rms_db: f64,
    min_lufs: Option<f64>,
    max_lufs: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let thresholds = AuditThresholds {
        clip_sample_threshold: clip_threshold,
        max_true_peak_dbtp: max_tp_dbtp,
        max_dc_offset,
        silence_rms_db,
        min_lufs,
        max_lufs,
    };
    let rep = py
        .allow_threads(|| audit_file(Path::new(path), &thresholds))
        .map_err(core_err_to_py)?;
    audit_report_to_dict(py, Some(path), &rep)
}

/// Audits an in-memory NumPy `ndarray` or PyTorch `Tensor` for audio quality defects.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    bits_per_sample = 32,
    channels_first = false,
    clip_threshold = 0.9999,
    max_tp_dbtp = -1.0,
    max_dc_offset = 0.005,
    silence_rms_db = -60.0,
    min_lufs = None,
    max_lufs = None
))]
#[allow(clippy::too_many_arguments)]
fn audit_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    bits_per_sample: u32,
    channels_first: bool,
    clip_threshold: f64,
    max_tp_dbtp: f64,
    max_dc_offset: f64,
    silence_rms_db: f64,
    min_lufs: Option<f64>,
    max_lufs: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if !clip_threshold.is_finite() || clip_threshold <= 0.0 {
        return Err(PyValueError::new_err(
            "clip_threshold must be finite and > 0",
        ));
    }
    if !max_dc_offset.is_finite() || max_dc_offset < 0.0 {
        return Err(PyValueError::new_err(
            "max_dc_offset must be finite and >= 0",
        ));
    }
    let buffer = py_array_to_buffer(py, samples, sample_rate, channels_first)?;
    let thresholds = AuditThresholds {
        clip_sample_threshold: clip_threshold,
        max_true_peak_dbtp: max_tp_dbtp,
        max_dc_offset,
        silence_rms_db,
        min_lufs,
        max_lufs,
    };
    let rep = py.allow_threads(|| audit_buffer(&buffer, bits_per_sample, &thresholds));
    audit_report_to_dict(py, None, &rep)
}

fn py_array_to_mono_f32(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    channels_first: bool,
) -> PyResult<Vec<f32>> {
    let np = import_numpy(py)?;
    let array_like =
        if samples.hasattr("detach")? && samples.hasattr("cpu")? && samples.hasattr("numpy")? {
            samples
                .call_method0("detach")?
                .call_method0("cpu")?
                .call_method0("numpy")?
        } else {
            samples.clone()
        };

    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "<f4")?;
    let contiguous = np.call_method("ascontiguousarray", (array_like,), Some(&kwargs))?;
    let shape: Vec<usize> = contiguous.getattr("shape")?.extract()?;
    let bytes_obj = contiguous.call_method0("tobytes")?;
    let raw: &[u8] = bytes_obj.extract()?;

    match shape.as_slice() {
        [n] => {
            let mut out = Vec::with_capacity(*n);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        [d0, d1] => {
            let (frames, ch) = if channels_first {
                (*d1, *d0)
            } else {
                (*d0, *d1)
            };
            if ch == 0 {
                return Ok(Vec::new());
            }
            let inv_ch = 1.0_f32 / (ch as f32);
            let mut out = vec![0.0_f32; frames];
            if channels_first {
                for c in 0..ch {
                    let base = c * frames * 4;
                    for (f, dst) in out.iter_mut().enumerate() {
                        let off = base + f * 4;
                        let v = f32::from_le_bytes([
                            raw[off],
                            raw[off + 1],
                            raw[off + 2],
                            raw[off + 3],
                        ]);
                        *dst += v * inv_ch;
                    }
                }
            } else {
                for (f, dst) in out.iter_mut().enumerate() {
                    let base = f * ch * 4;
                    let mut sum = 0.0_f32;
                    for c in 0..ch {
                        let off = base + c * 4;
                        sum += f32::from_le_bytes([
                            raw[off],
                            raw[off + 1],
                            raw[off + 2],
                            raw[off + 3],
                        ]);
                    }
                    *dst = sum * inv_ch;
                }
            }
            Ok(out)
        }
        other => Err(PyValueError::new_err(format!(
            "expected 1D (frames,) or 2D audio array, got shape {other:?}"
        ))),
    }
}

fn mel_to_numpy<'py>(
    py: Python<'py>,
    data: &[f32],
    n_mels: usize,
    n_frames: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    let byte_len = data.len().saturating_mul(4);
    let py_buf = PyByteArray::new_with(py, byte_len, |dst: &mut [u8]| -> PyResult<()> {
        for (chunk, &v) in dst.chunks_exact_mut(4).zip(data.iter()) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    })?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "<f4")?;
    let flat = np.call_method("frombuffer", (py_buf,), Some(&kwargs))?;
    let shape = PyTuple::new(py, [n_mels, n_frames])?;
    flat.call_method1("reshape", (shape,))
}

fn decode_mono_f32_for_feature(
    path: &str,
    sr: Option<u32>,
    offset: f64,
    duration: Option<f64>,
) -> std::result::Result<(AudioFormat, Vec<f32>), CoreError> {
    let (mut fmt, mut samples) =
        if let Some((f, s)) = decode_fast_f32_slice(Path::new(path), offset, duration, true)? {
            (f, s)
        } else {
            let (_, buf) = decode_file_slice(
                Path::new(path),
                &FileFormatOptions::default(),
                offset,
                duration,
            )?;
            let buf = apply_post_format_overrides(buf, None, Some(1))?;
            let f = buf.format();
            let s: Vec<f32> = buf.samples().iter().map(|&v| v as f32).collect();
            (f, s)
        };

    if let Some(target_sr) = sr {
        if target_sr != fmt.sample_rate {
            samples = resample_interleaved_f32(&samples, 1, fmt.sample_rate, target_sr)?;
            fmt.sample_rate = target_sr;
        }
    }
    Ok((fmt, samples))
}

/// Computes a Mel spectrogram (or log-Mel dB spectrogram) directly from an audio file
/// in one GIL-released Rust pass (decode -> mono -> resample -> STFT -> sparse Mel filterbank).
///
/// Defaults match OpenAI Whisper (`sr=16000, n_fft=400, hop_length=160, n_mels=80`).
/// Returns a float32 NumPy array (or PyTorch `Tensor` when `as_torch=True`) of shape `(n_mels, n_frames)`.
#[pyfunction]
#[pyo3(signature = (
    path,
    sr = Some(16000),
    n_fft = 400,
    hop_length = 160,
    n_mels = 80,
    fmin = 0.0,
    fmax = None,
    power = 2.0,
    center = true,
    htk = false,
    log_mel = false,
    top_db = None,
    offset = 0.0,
    duration = None,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn mel_spectrogram<'py>(
    py: Python<'py>,
    path: &str,
    sr: Option<u32>,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    power: f32,
    center: bool,
    htk: bool,
    log_mel: bool,
    top_db: Option<f32>,
    offset: f64,
    duration: Option<f64>,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = import_numpy(py)?;
    let cfg = MelConfig {
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        power,
        center,
        htk,
        log_mel,
        top_db,
    };

    let mel = py
        .allow_threads(|| -> std::result::Result<_, CoreError> {
            let (fmt, samples) = decode_mono_f32_for_feature(path, sr, offset, duration)?;
            mel_spectrogram_f32(&samples, fmt.sample_rate, &cfg)
        })
        .map_err(core_err_to_py)?;

    let arr = mel_to_numpy(py, &mel.data, mel.n_mels, mel.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

/// Computes a Mel spectrogram (or log-Mel dB spectrogram) from an in-memory NumPy `ndarray`
/// or PyTorch `Tensor` with GIL released. Returns float32 array of shape `(n_mels, n_frames)`.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    n_fft = 400,
    hop_length = 160,
    n_mels = 80,
    fmin = 0.0,
    fmax = None,
    power = 2.0,
    center = true,
    htk = false,
    log_mel = false,
    top_db = None,
    channels_first = false,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn mel_spectrogram_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    power: f32,
    center: bool,
    htk: bool,
    log_mel: bool,
    top_db: Option<f32>,
    channels_first: bool,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mono = py_array_to_mono_f32(py, samples, channels_first)?;
    let cfg = MelConfig {
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        power,
        center,
        htk,
        log_mel,
        top_db,
    };
    let mel = py
        .allow_threads(|| mel_spectrogram_f32(&mono, sample_rate, &cfg))
        .map_err(core_err_to_py)?;
    let arr = mel_to_numpy(py, &mel.data, mel.n_mels, mel.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

fn complex_to_numpy<'py>(
    py: Python<'py>,
    re: &[f32],
    im: &[f32],
    n_bins: usize,
    n_frames: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    let total = n_bins
        .checked_mul(n_frames)
        .ok_or_else(|| PyValueError::new_err("complex spectrogram dimensions overflow"))?;
    let n_bytes = total
        .checked_mul(8)
        .ok_or_else(|| PyValueError::new_err("complex spectrogram byte size overflow"))?;
    let py_ba = PyByteArray::new_with(py, n_bytes, |dst| {
        for i in 0..total {
            let off = i * 8;
            dst[off..off + 4].copy_from_slice(&re[i].to_ne_bytes());
            dst[off + 4..off + 8].copy_from_slice(&im[i].to_ne_bytes());
        }
        Ok(())
    })?;
    let arr = np.call_method1("frombuffer", (py_ba, "complex64"))?;
    arr.call_method1("reshape", ((n_bins, n_frames),))
}

/// Computes an STFT magnitude (`power=1.0`), power (`power=2.0`), or complex (`return_complex=True`)
/// spectrogram directly from an audio file in one GIL-released Rust pass.
#[pyfunction]
#[pyo3(signature = (
    path,
    sr = None,
    n_fft = 2048,
    hop_length = 512,
    power = 1.0,
    center = true,
    offset = 0.0,
    duration = None,
    return_complex = false,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn stft<'py>(
    py: Python<'py>,
    path: &str,
    sr: Option<u32>,
    n_fft: usize,
    hop_length: usize,
    power: f32,
    center: bool,
    offset: f64,
    duration: Option<f64>,
    return_complex: bool,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = import_numpy(py)?;
    if return_complex {
        let spec = py
            .allow_threads(|| -> std::result::Result<_, CoreError> {
                let (fmt, samples) = decode_mono_f32_for_feature(path, sr, offset, duration)?;
                stft_complex_f32(&samples, fmt.sample_rate, n_fft, hop_length, center)
            })
            .map_err(core_err_to_py)?;
        let arr = complex_to_numpy(py, &spec.re, &spec.im, spec.n_bins, spec.n_frames)?;
        return maybe_to_torch(py, arr, as_torch);
    }
    let cfg = StftConfig {
        n_fft,
        hop_length,
        power,
        center,
    };
    let spec = py
        .allow_threads(|| -> std::result::Result<_, CoreError> {
            let (fmt, samples) = decode_mono_f32_for_feature(path, sr, offset, duration)?;
            stft_f32(&samples, fmt.sample_rate, &cfg)
        })
        .map_err(core_err_to_py)?;
    let arr = mel_to_numpy(py, &spec.data, spec.n_bins, spec.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

/// Computes an STFT magnitude/power or complex spectrogram from an in-memory array or Tensor.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    n_fft = 2048,
    hop_length = 512,
    power = 1.0,
    center = true,
    channels_first = false,
    return_complex = false,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn stft_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    power: f32,
    center: bool,
    channels_first: bool,
    return_complex: bool,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mono = py_array_to_mono_f32(py, samples, channels_first)?;
    if return_complex {
        let spec = py
            .allow_threads(|| stft_complex_f32(&mono, sample_rate, n_fft, hop_length, center))
            .map_err(core_err_to_py)?;
        let arr = complex_to_numpy(py, &spec.re, &spec.im, spec.n_bins, spec.n_frames)?;
        return maybe_to_torch(py, arr, as_torch);
    }
    let cfg = StftConfig {
        n_fft,
        hop_length,
        power,
        center,
    };
    let spec = py
        .allow_threads(|| stft_f32(&mono, sample_rate, &cfg))
        .map_err(core_err_to_py)?;
    let arr = mel_to_numpy(py, &spec.data, spec.n_bins, spec.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

/// Inverse STFT reconstructing a 1D `float32` waveform from a complex `[n_bins, n_frames]` array/Tensor.
#[pyfunction]
#[pyo3(signature = (stft_matrix, hop_length = None, center = true, length = None, as_torch = false))]
fn istft<'py>(
    py: Python<'py>,
    stft_matrix: &Bound<'py, PyAny>,
    hop_length: Option<usize>,
    center: bool,
    length: Option<usize>,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = import_numpy(py)?;
    let mut obj = stft_matrix.clone();
    if obj.hasattr("detach")? && obj.hasattr("cpu")? && obj.hasattr("numpy")? {
        obj = obj
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("numpy")?;
    }
    let arr = np.call_method1("ascontiguousarray", (obj, "complex64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err(
            "istft expects a 2D complex array of shape (n_bins, n_frames)",
        ));
    }
    let (n_bins, n_frames) = (shape[0], shape[1]);
    let n_fft = n_bins.saturating_sub(1).saturating_mul(2);
    let hop = hop_length.unwrap_or((n_fft / 4).max(1));
    let raw_bytes: Vec<u8> = arr.call_method0("tobytes")?.extract()?;
    let total = n_bins.saturating_mul(n_frames);
    if raw_bytes.len() != total.saturating_mul(8) {
        return Err(PyValueError::new_err("unexpected complex64 buffer size"));
    }
    let mut re = Vec::with_capacity(total);
    let mut im = Vec::with_capacity(total);
    for chunk in raw_bytes.chunks_exact(8) {
        re.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        im.push(f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
    }
    let waveform = py
        .allow_threads(|| istft_f32(&re, &im, n_bins, n_frames, hop, center, length))
        .map_err(core_err_to_py)?;
    let out_arr = f32_slice_to_numpy(py, &waveform, waveform.len(), 1, false)?;
    maybe_to_torch(py, out_arr, as_torch)
}

/// Computes MFCCs directly from an audio file in one GIL-released Rust pass,
/// matching `librosa.feature.mfcc(..., dct_type=2, norm='ortho')`.
#[pyfunction]
#[pyo3(signature = (
    path,
    sr = Some(16000),
    n_mfcc = 20,
    n_fft = 2048,
    hop_length = 512,
    n_mels = 128,
    fmin = 0.0,
    fmax = None,
    center = true,
    htk = false,
    top_db = Some(80.0),
    offset = 0.0,
    duration = None,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn mfcc<'py>(
    py: Python<'py>,
    path: &str,
    sr: Option<u32>,
    n_mfcc: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    center: bool,
    htk: bool,
    top_db: Option<f32>,
    offset: f64,
    duration: Option<f64>,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = import_numpy(py)?;
    let cfg = MfccConfig {
        n_mfcc,
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        center,
        htk,
        top_db,
    };
    let out = py
        .allow_threads(|| -> std::result::Result<_, CoreError> {
            let (fmt, samples) = decode_mono_f32_for_feature(path, sr, offset, duration)?;
            mfcc_f32(&samples, fmt.sample_rate, &cfg)
        })
        .map_err(core_err_to_py)?;
    let arr = mel_to_numpy(py, &out.data, out.n_mfcc, out.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

/// Computes MFCCs from an in-memory NumPy `ndarray` or PyTorch `Tensor`.
#[pyfunction]
#[pyo3(signature = (
    samples,
    sample_rate,
    n_mfcc = 20,
    n_fft = 2048,
    hop_length = 512,
    n_mels = 128,
    fmin = 0.0,
    fmax = None,
    center = true,
    htk = false,
    top_db = Some(80.0),
    channels_first = false,
    as_torch = false
))]
#[allow(clippy::too_many_arguments)]
fn mfcc_array<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    n_mfcc: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    center: bool,
    htk: bool,
    top_db: Option<f32>,
    channels_first: bool,
    as_torch: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mono = py_array_to_mono_f32(py, samples, channels_first)?;
    let cfg = MfccConfig {
        n_mfcc,
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        center,
        htk,
        top_db,
    };
    let out = py
        .allow_threads(|| mfcc_f32(&mono, sample_rate, &cfg))
        .map_err(core_err_to_py)?;
    let arr = mel_to_numpy(py, &out.data, out.n_mfcc, out.n_frames)?;
    maybe_to_torch(py, arr, as_torch)
}

/// Constant-memory streaming audio chunk iterator (`with unsetsox.iter_chunks(...) as reader:`).
#[pyclass]
struct AudioChunkIterator {
    reader: Mutex<Option<AudioChunkReader>>,
    out_format: AudioFormat,
    channels_first: bool,
    as_torch: bool,
}

#[pymethods]
impl AudioChunkIterator {
    #[getter]
    fn sample_rate(&self) -> u32 {
        self.out_format.sample_rate
    }

    #[getter]
    fn channels(&self) -> u32 {
        self.out_format.channels
    }

    fn close(&self) {
        if let Ok(mut guard) = self.reader.lock() {
            *guard = None;
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_val = None, _exc_tb = None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close();
        false
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<(Bound<'py, PyAny>, u32)>> {
        let next_chunk = py
            .allow_threads(
                || -> std::result::Result<Option<(Vec<f32>, usize)>, CoreError> {
                    let mut guard = self.reader.lock().map_err(|_| {
                        CoreError::InvalidInput("chunk reader lock poisoned".to_string())
                    })?;
                    match guard.as_mut() {
                        Some(reader) => reader.next_chunk(),
                        None => Ok(None),
                    }
                },
            )
            .map_err(core_err_to_py)?;

        let Some((samples, frames)) = next_chunk else {
            return Ok(None);
        };
        let arr = f32_slice_to_numpy(
            py,
            &samples,
            frames,
            self.out_format.channels,
            self.channels_first,
        )?;
        let out_arr = maybe_to_torch(py, arr, self.as_torch)?;
        Ok(Some((out_arr, self.out_format.sample_rate)))
    }
}

/// Opens an audio file as a constant-memory streaming chunk iterator yielding `(chunk, sample_rate)`.
#[pyfunction]
#[pyo3(signature = (
    path,
    chunk_frames = 65536,
    sr = None,
    mono = false,
    channels_first = false,
    as_torch = false
))]
fn iter_chunks(
    py: Python<'_>,
    path: &str,
    chunk_frames: usize,
    sr: Option<u32>,
    mono: bool,
    channels_first: bool,
    as_torch: bool,
) -> PyResult<AudioChunkIterator> {
    let _ = import_numpy(py)?;
    let reader = py
        .allow_threads(|| AudioChunkReader::open(Path::new(path), chunk_frames, sr, mono))
        .map_err(core_err_to_py)?;
    let out_format = reader.output_format();
    Ok(AudioChunkIterator {
        reader: Mutex::new(Some(reader)),
        out_format,
        channels_first,
        as_torch,
    })
}

#[pymodule]
fn unsetsox(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AudioChunkIterator>()?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(info_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(process_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(loudnorm, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(load_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(load_batch, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(process_array, m)?)?;
    m.add_function(wrap_pyfunction!(py_split_silence, m)?)?;
    m.add_function(wrap_pyfunction!(split_silence_array, m)?)?;
    m.add_function(wrap_pyfunction!(audit, m)?)?;
    m.add_function(wrap_pyfunction!(audit_array, m)?)?;
    m.add_function(wrap_pyfunction!(mel_spectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(mel_spectrogram_array, m)?)?;
    m.add_function(wrap_pyfunction!(stft, m)?)?;
    m.add_function(wrap_pyfunction!(stft_array, m)?)?;
    m.add_function(wrap_pyfunction!(istft, m)?)?;
    m.add_function(wrap_pyfunction!(mfcc, m)?)?;
    m.add_function(wrap_pyfunction!(mfcc_array, m)?)?;
    m.add_function(wrap_pyfunction!(iter_chunks, m)?)?;
    Ok(())
}
