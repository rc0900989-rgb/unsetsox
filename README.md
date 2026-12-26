# unsetsox

**Pure-Rust, zero-C-dependency audio engine for AI pipelines, Python, and the CLI** — a memory-safe (`#![forbid(unsafe_code)]`) rewrite of core `sox` / `soxi` plus a fast NumPy/PyTorch audio loader, batch loader, slicer, silence splitter, and quality auditor.

No `libsox`, `libsndfile`, `libFLAC`, `soxr`, `ffmpeg`, or system shared libraries required. One `pip install` or single static binary works identically on Windows, macOS, and Linux (including slim Docker containers and serverless runtimes).

## Why `unsetsox`?

- **Faster than both `librosa` and C-backed `soundfile`**: `1.51x` faster than `soundfile` on full WAV loads, `2.82x` faster & `12.3x` less Python memory than `librosa` on Whisper preprocessing, `3.08x` faster on silence splitting, and **`10.17x` faster** on batch dataset loading via `unsetsox.load_batch`.
- **Zero system dependencies**: pure Rust (`#![forbid(unsafe_code)]`), prebuilt `abi3` wheels (`Python >= 3.9`, NumPy 1.x & 2.x compatible), and bundled `.pyi` type stubs.
- **True Python multithreading**: releases the Python GIL during decode, resampling, DSP, silence splitting, and auditing, plus native Rust multi-threaded `load_batch`.
- **All-in-one offline audio toolkit**: O(1) WAV seek-slicing, RMS silence segmentation, EBU R128 / ITU-R BS.1770-4 loudness normalization, batch presets (`whisper` / `broadcast` / `sample`), and dataset quality auditing (`clipping`, `True Peak`, `DC offset`, `silence`, `LUFS`).
- **Battle-tested**: differentially tested against `SoX 14.4.2` across 1,085 cases ([`ORACLE_REPORT.md`](ORACLE_REPORT.md)) with Kani header proofs ([`KANI_REPORT.md`](KANI_REPORT.md)) and malformed-input regressions (`corpus/cve/`).

## Benchmarks (Python / AI Workload)

Full survey & methodology: **[`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md)** | Reproducible script: [`scripts/bench_python_ai.py`](scripts/bench_python_ai.py)
Environment: Python 3.12.10, Windows 11 (x64), `numpy 2.5.5`, `soundfile 0.14.0`, `librosa 1.0.1` (median of 5 runs; memory = Python `tracemalloc` peak):

| Task | `unsetsox` (time / Python mem) | `soundfile` | `librosa` | vs `librosa` |
| --- | ---: | ---: | ---: | ---: |
| Full load (30s 48k stereo -> `f32`) | **7.1 ms / 11.0 MiB** | 10.7 ms / 11.0 MiB | 10.2 ms / 11.0 MiB | **1.45x faster** (`1.51x` vs `soundfile`) |
| Whisper prep (30s 48k stereo -> 16k mono) | **12.5 ms / 1.8 MiB** | — | 35.2 ms / 22.1 MiB | **2.82x faster, 12.3x less mem** |
| Slice 5s @ 150s (55 MiB WAV -> 16k mono) | **2.3 ms / 0.3 MiB** | 2.0 ms* / 1.8 MiB | 6.3 ms / 3.8 MiB | **2.77x faster, 12.7x less mem** |
| Silence split (30s -> segments + audio) | **12.3 ms / 9.3 MiB** | — | 37.9 ms / 33.0 MiB | **3.08x faster, 3.5x less mem** |
| Batch Whisper prep (16 x 30s -> 16k mono) | **52.4 ms / 29.3 MiB** | — | 533.5 ms / 49.6 MiB | **10.17x faster, 1.7x less mem** |

*\*`soundfile` slice does not resample or downmix.*
**Resample fidelity vs `librosa` (`soxr_hq`)**: SNR = `85.25 dB`, Pearson `r = 1.000000`.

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

# 1. Zero-temp-file NumPy / PyTorch AI loader (O(1) WAV seek + GIL released)
y, sr = unsetsox.load("long.wav", sr=16000, mono=True, offset=150.0, duration=5.0)
y_clean, sr = unsetsox.process_array(y, sr, effects=["highpass 80", "loudnorm -14 -1"])
unsetsox.save("clean.flac", y_clean, sr)  # accepts NumPy ndarray or PyTorch Tensor

# 2. Native Rust multi-threaded batch loader (10x faster than sequential librosa)
batch = unsetsox.load_batch(["a.wav", "b.m4a", "c.mp3"], sr=16000, mono=True)

# 3. Automatic RMS silence segmentation (timestamps + optional arrays / exported files)
segments = unsetsox.split_silence(
    "podcast.wav",
    threshold_db=-40.0,
    min_silence_secs=0.3,
    min_speech_secs=0.25,
    include_audio=True,
    out_dir="./chunks",
)

# 4. Dataset / mastering audio quality audit (clipping, True Peak, DC offset, silence, LUFS)
report = unsetsox.audit("clean.flac")
if not report["passed"]:
    print("Issues:", report["issues"])

# Also works directly on in-memory NumPy arrays / PyTorch Tensors
arr_report = unsetsox.audit_array(y_clean, sr)

# 5. File & in-memory bytes conversion / loudness normalization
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
- **AI & Batch Extras**: O(1) WAV slicing, native multi-threaded `load_batch`, RMS `split_silence`, `audit` / `audit_array`, `--json` metadata, multi-threaded `--batch` with `--preset whisper|broadcast|sample` and `--skip-existing`, in-memory pipes, and zero-temp-file Python NumPy/PyTorch API.

## Scope & non-goals

`unsetsox` is **not** a 100% drop-in replacement for every flag and obscure codec in legacy SoX or FFmpeg.

- No live audio device playback or recording (`play` / `rec`)
- No MP3/OGG/Opus/AAC encoding (decode-only for MP3, OGG, and M4A/MP4 AAC & ALAC)
- No GPU/CUDA audio transforms or neural-network feature extractors (use PyTorch/torchaudio on GPU once `unsetsox` loads and preprocesses the audio)

It is a focused, solo MIT project built to make offline audio loading, preprocessing, auditing, and DSP fast, memory-safe, and effortless to ship in Python and Rust.

## Testing & safety

- Differentially tested against `SoX 14.4.2` across 1,085 test cases ([`ORACLE_REPORT.md`](ORACLE_REPORT.md)).
- Header parsers and core format math checked with Kani ([`KANI_REPORT.md`](KANI_REPORT.md)), plus malformed-input regression tests (`corpus/cve/`).
- CLI / mastering DSP runs internally in `f64` and quantizes only at codec boundaries; Python `float32` WAV loading uses a dedicated SIMD-friendly `f32` fast path for AI preprocessing.

## License

MIT
