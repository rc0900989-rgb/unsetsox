# unsetsox

**Pure-Rust, zero-C-dependency audio engine for AI pipelines, Python, and the CLI** — a memory-safe (`#![forbid(unsafe_code)]`) rewrite of core `sox` / `soxi` plus a fast NumPy/PyTorch audio loader, batch loader, Whisper Log-Mel spectrogram engine, slicer, silence splitter, and quality auditor.

No `libsox`, `libsndfile`, `libFLAC`, `soxr`, `ffmpeg`, or system shared libraries required. One `pip install` or single static binary works identically on Windows, macOS, and Linux (including slim Docker containers and serverless runtimes).

## Why `unsetsox`?

- **Beats `librosa` and C-backed `soundfile` across WAV & AI pipelines**: **`1.36x` faster** than `librosa` (`1.32x` vs `soundfile`) on full WAV loads, **`2.66x–3.04x` faster** & up to **`12.7x` less Python memory** on Whisper loading, O(1) slicing, and silence splitting, **`2.54x` faster & `24.5x` less Python memory** on end-to-end File -> Whisper Log-Mel `[80, 3001]`, **`9.91x` faster** on batch dataset loading (`unsetsox.load_batch`), and **`3.9x` faster cold-start `import`** than `soundfile` (`57.9 ms` vs `223.2 ms`).
- **Zero system dependencies**: pure Rust (`#![forbid(unsafe_code)]`), prebuilt `abi3` wheels (`Python >= 3.9`, NumPy 1.x & 2.x compatible), and bundled `.pyi` type stubs.
- **Exact `float32` numerical parity**: `1.000000` Pearson correlation (`1.74e-07` max relative error) against `librosa.feature.melspectrogram` and `85.25 dB` SNR (`r = 1.000000`) against `librosa` resampling.
- **All-in-one offline audio toolkit**: O(1) WAV seek-slicing, native multi-threaded `load_batch`, `mel_spectrogram`, RMS `split_silence`, EBU R128 / ITU-R BS.1770-4 loudness normalization, batch presets (`whisper` / `broadcast` / `sample`), and dataset quality auditing (`clipping`, `True Peak`, `DC offset`, `silence`, `LUFS`).
- **Battle-tested**: differentially tested against `SoX 14.4.2` across 1,085 cases ([`ORACLE_REPORT.md`](ORACLE_REPORT.md)) with Kani header proofs ([`KANI_REPORT.md`](KANI_REPORT.md)) and malformed-input regressions (`corpus/cve/`).

## Benchmarks (Python / AI Workload)

![unsetsox vs librosa Python/AI audio benchmarks](docs/benchmark_chart.svg)

Full survey & methodology: **[`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md)** | Reproducible script: [`scripts/bench_python_ai.py`](scripts/bench_python_ai.py)
Environment: Python 3.12.10, Windows 11 (x64, 32 logical CPUs), `numpy 2.5.5`, `soundfile 0.14.0`, `librosa 1.0.1` (median of 5 runs; memory = Python `tracemalloc` peak):

| Task | `unsetsox` (time / Python mem) | `soundfile` | `librosa` | vs `librosa` |
| --- | ---: | ---: | ---: | ---: |
| Full load WAV (30s 48k stereo -> `f32`) | **5.0 ms / 11.0 MiB** | 6.6 ms / 11.0 MiB | 6.8 ms / 11.0 MiB | **1.36x faster** (`1.32x` vs `soundfile`) |
| Full load FLAC (30s 48k stereo -> `f32`) | 39.4 ms / 11.0 MiB | **22.7 ms / 11.0 MiB** | **20.2 ms / 11.0 MiB** | `0.51x` (pure Rust vs C `libFLAC`) |
| Whisper prep (30s 48k stereo -> 16k mono) | **9.8 ms / 1.8 MiB** | — | 26.1 ms / 22.1 MiB | **2.66x faster, 12.3x less mem** |
| Slice 5s @ 150s (55 MiB WAV -> 16k mono) | **1.7 ms / 0.3 MiB** | 1.4 ms* / 1.8 MiB | 4.8 ms / 3.8 MiB | **2.77x faster, 12.7x less mem** |
| Silence split (30s -> segments + audio) | **9.8 ms / 9.3 MiB** | — | 29.7 ms / 33.0 MiB | **3.04x faster, 3.5x less mem** |
| Batch Whisper prep (16 x 30s -> 16k mono) | **42.7 ms / 29.3 MiB** | — | 423.1 ms / 49.6 MiB | **9.91x faster, 1.7x less mem** |
| E2E Whisper Log-Mel (30s WAV -> `[80, 3001]`) | **13.7 ms / 0.9 MiB** | — | 34.7 ms / 22.1 MiB | **2.54x faster, 24.5x less mem** |
| Mel spectrogram array (30s 16k -> `[80, 3001]`) | **3.8 ms / 1.8 MiB** | — | 6.1 ms / 6.9 MiB | **1.60x faster, 3.8x less mem** |

*\*`soundfile` slice does not resample or downmix.*
**Cold-start `import` latency** (median of 5 fresh Python processes): `unsetsox` **`57.9 ms`** vs `soundfile` `223.2 ms` (**`3.9x` faster**) vs `librosa` `80.7 ms` (**`1.4x` faster**).
**Fidelity vs `librosa`**: Resample SNR = `85.25 dB` (`r = 1.000000`) | Mel Spectrogram `r = 1.000000` (max rel err `1.74e-07`).

Run it yourself:

```bash
python scripts/bench_python_ai.py --repeats 5 --long-secs 300
```

## Install

**Python** (prebuilt `abi3` wheels for macOS arm64/x86_64, Linux x86_64, Windows x64):

```bash
pip install unsetsox
```

**Rust / CLI**:

```bash
cargo install unsetsox
```

Prebuilt standalone binaries (`unsetsox`, `unsetsoxi`) and `SHA256SUMS.txt` are on the [Releases](https://github.com/rc0900989-rgb/unsetsox/releases) page.

## Python API

```python
import unsetsox

# 1. End-to-end File -> Whisper Log-Mel Spectrogram in one GIL-released Rust call
mel = unsetsox.mel_spectrogram(
    "speech.wav", sr=16000, n_fft=400, hop_length=160, n_mels=80, log_mel=True, top_db=80.0
)  # shape: (80, n_frames), dtype: float32

# 2. Zero-temp-file NumPy / PyTorch AI loader (O(1) WAV seek + GIL released)
y, sr = unsetsox.load("long.wav", sr=16000, mono=True, offset=150.0, duration=5.0)
y_clean, sr = unsetsox.process_array(y, sr, effects=["highpass 80", "loudnorm -14 -1"])
unsetsox.save("clean.flac", y_clean, sr)  # accepts NumPy ndarray or PyTorch Tensor

# 3. Native Rust multi-threaded batch loader (13x faster than sequential librosa)
batch = unsetsox.load_batch(["a.wav", "b.m4a", "c.mp3"], sr=16000, mono=True)

# 4. Automatic RMS silence segmentation (timestamps + optional arrays / exported files)
segments = unsetsox.split_silence(
    "podcast.wav",
    threshold_db=-40.0,
    min_silence_secs=0.3,
    min_speech_secs=0.25,
    include_audio=True,
    out_dir="./chunks",
)

# 5. Dataset / mastering audio quality audit (clipping, True Peak, DC offset, silence, LUFS)
report = unsetsox.audit("clean.flac")
if not report["passed"]:
    print("Issues:", report["issues"])
arr_report = unsetsox.audit_array(y_clean, sr)

# 6. File & in-memory bytes conversion / loudness normalization
meta = unsetsox.info("in.wav")
unsetsox.convert("in.wav", "out.flac", effects=["rate 48000", "gain -3"])
unsetsox.loudnorm("in.wav", "out.wav", target_lufs=-14.0, max_tp_dbtp=-1.0)

with open("in.wav", "rb") as f:
    raw = f.read()
out_bytes = unsetsox.process_bytes(raw, effects=["trim 0 5", "norm"], out_format="flac")
```

## CLI examples

```bash
# Inspect metadata (supports soxi flags + structured JSON)
unsetsoxi file.wav
unsetsoxi --json a.wav b.flac

# Convert, resample, and apply effects using SoX positional syntax
unsetsox in.wav out.flac rate 48000 gain -3 highpass 80
unsetsox in.wav out.wav loudnorm -14.0 -1.0
unsetsox in.wav -n stats

# Multi-threaded directory batch processing (with built-in presets & resume)
unsetsox --batch ./in_dir ./out_dir --jobs 4 -t flac loudnorm -14.0 -1.0
unsetsox --batch ./raw_voice ./whisper_ready --preset whisper --skip-existing
unsetsox --batch ./raw_samples ./clean_pack --preset sample

# Multi-threaded audio quality audit (clipping, True Peak, DC offset, silence, LUFS)
unsetsox audit ./clean_pack --json --strict

# Zero-temp-file stdin/stdout pipes
unsetsox -t wav - -t wav - gain -3 < in.wav > out.wav
```

## What it does

- **Formats**:
  - Read / Write: `WAV` / `RF64` (8/16/24/32-bit PCM, 32/64-bit float), `FLAC`, `AIFF`, `RAW`
  - Decode only: `MP3`, `OGG` (Vorbis), `M4A` / `MP4` (AAC & ALAC)
- **Effects**: `trim`, `pad`, `channels`, `remix`, `gain`, `vol`, `norm`, `loudnorm` (EBU R128 / ITU-R BS.1770-4), `fade`, `highpass`, `lowpass`, `equalizer`, `silence`, `rate`, `speed`, `tempo`, `pitch`, `reverse`, `dither`, `dcshift`, `compand`, `spectrogram`, `stats`
- **AI & Batch Extras**: `mel_spectrogram` / `mel_spectrogram_array` (Whisper & librosa compatible), O(1) WAV slicing, native multi-threaded `load_batch`, RMS `split_silence`, `audit` / `audit_array`, `--json` metadata, multi-threaded `--batch` with `--preset whisper|broadcast|sample` and `--skip-existing`, in-memory pipes, and zero-temp-file Python NumPy/PyTorch API.

## Scope & non-goals

`unsetsox` is **not** a 100% drop-in replacement for every flag and obscure codec in legacy SoX or FFmpeg.

- No live audio device playback or recording (`play` / `rec`)
- No MP3/OGG/Opus/AAC encoding (decode-only for MP3, OGG, and M4A/MP4 AAC & ALAC)
- No GPU/CUDA neural models (use PyTorch/torchaudio on GPU once `unsetsox` loads and extracts Mel features on CPU)

It is a focused, solo MIT project built to make offline audio loading, Mel feature extraction, preprocessing, auditing, and DSP fast, memory-safe, and effortless to ship in Python and Rust.

## Testing & safety

- Differentially tested against `SoX 14.4.2` across 1,085 test cases ([`ORACLE_REPORT.md`](ORACLE_REPORT.md)).
- Header parsers and core format math checked with Kani ([`KANI_REPORT.md`](KANI_REPORT.md)), plus malformed-input regression tests (`corpus/cve/`).
- CLI / mastering DSP runs internally in `f64` and quantizes only at codec boundaries; Python `float32` WAV loading & Mel spectrogram extraction use dedicated SIMD-friendly `f32` fast paths for AI preprocessing.

## License

MIT
