//! Python bindings for `unsetsox-core` via PyO3 + maturin.
//!
//! Exposes three zero-system-dependency entry points:
//! - `info(path)` -> structured audio metadata `dict`
//! - `convert(input_path, output_path, ...)` -> decode, apply effects, encode atomically
//! - `loudnorm(input_path, output_path=None, target_lufs=-14.0, max_tp_dbtp=-1.0)` -> ITU-R BS.1770-4 / EBU R128 measure & normalize

use std::path::Path;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use unsetsox_core::{
    build_effect, decode_file, encode_file, inspect_file, measure_loudness, CoreError, EffectChain,
    FileFormat, FileFormatOptions,
};

fn core_err_to_py(err: CoreError) -> PyErr {
    match err {
        CoreError::InvalidInput(msg) | CoreError::Unsupported(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Inspects an audio file and returns a metadata dictionary matching `unsetsoxi --json`.
#[pyfunction]
fn info<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let meta =
        inspect_file(Path::new(path), &FileFormatOptions::default()).map_err(core_err_to_py)?;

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
    dict.set_item("path", path)?;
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
    effects: Option<Vec<Vec<String>>>,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    bits_per_sample: Option<u32>,
    format: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (in_meta, buffer) = decode_file(Path::new(input_path), &FileFormatOptions::default())
        .map_err(core_err_to_py)?;

    let mut chain = EffectChain::new();
    if let Some(effect_specs) = effects {
        for spec in effect_specs {
            let Some((name, args)) = spec.split_first() else {
                return Err(PyValueError::new_err(
                    "each effect entry must be a non-empty list [name, ...args]",
                ));
            };
            let eff = build_effect(name, args).map_err(core_err_to_py)?;
            chain.push(eff);
        }
    }

    if let Some(sr) = sample_rate {
        if sr != buffer.format().sample_rate {
            let eff = build_effect("rate", &[sr.to_string()]).map_err(core_err_to_py)?;
            chain.push(eff);
        }
    }
    if let Some(ch) = channels {
        if ch != buffer.format().channels {
            let eff = build_effect("channels", &[ch.to_string()]).map_err(core_err_to_py)?;
            chain.push(eff);
        }
    }

    let processed = chain.process_all(buffer).map_err(core_err_to_py)?;

    if output_path != "-n" {
        let mut out_opts = FileFormatOptions::default();
        if let Some(fmt_name) = format {
            out_opts.file_format =
                Some(FileFormat::from_sox_name(&fmt_name).map_err(core_err_to_py)?);
        }
        out_opts.bits_per_sample = Some(bits_per_sample.unwrap_or(match in_meta.bits_per_sample {
            16 | 24 | 32 => in_meta.bits_per_sample,
            _ => 16,
        }));
        out_opts.metadata_annotations = in_meta.annotations;
        out_opts.aiff_extra_chunks = in_meta.aiff_extra_chunks;

        encode_file(Path::new(output_path), &processed, &out_opts).map_err(core_err_to_py)?;
    }

    let fmt = processed.format();
    let frames = processed.frames();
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
    let (in_meta, buffer) = decode_file(Path::new(input_path), &FileFormatOptions::default())
        .map_err(core_err_to_py)?;
    let in_report = measure_loudness(&buffer);

    let dict = PyDict::new(py);
    dict.set_item("input_lufs", in_report.integrated_lufs)?;
    dict.set_item("input_true_peak_dbtp", in_report.true_peak_dbtp)?;
    dict.set_item("input_true_peak_linear", in_report.true_peak_linear)?;

    if let Some(out_p) = output_path {
        let mut chain = EffectChain::new();
        let eff = build_effect(
            "loudnorm",
            &[target_lufs.to_string(), max_tp_dbtp.to_string()],
        )
        .map_err(core_err_to_py)?;
        chain.push(eff);
        let processed = chain.process_all(buffer).map_err(core_err_to_py)?;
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
        encode_file(Path::new(out_p), &processed, &out_opts).map_err(core_err_to_py)?;

        dict.set_item("output_path", out_p)?;
        dict.set_item("target_lufs", target_lufs)?;
        dict.set_item("max_tp_dbtp", max_tp_dbtp)?;
        dict.set_item("output_lufs", out_report.integrated_lufs)?;
        dict.set_item("output_true_peak_dbtp", out_report.true_peak_dbtp)?;
    }

    Ok(dict)
}

#[pymodule]
fn unsetsox(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(loudnorm, m)?)?;
    Ok(())
}
