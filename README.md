# unsetsox

**Pure-Rust, zero-C-dependency audio engine for AI pipelines, Python, and the CLI** — a memory-safe (`#![forbid(unsafe_code)]`) rewrite of core `sox` / `soxi` plus a fast NumPy/PyTorch audio loader, batch loader, Whisper Log-Mel spectrogram engine, slicer, silence splitter, and quality auditor.

No `libsox`, `libsndfile`, `libFLAC`, `soxr`, `ffmpeg`, or system shared libraries required. One `pip install` or single static binary works identically on Windows, macOS, and Linux (including slim Docker containers and serverless runtimes).

## Why `unsetsox`?

- **Beats Spotify `pedalboard` (C++), `soundfile` (C `libsndfile`/`libFLAC`), and `librosa` across WAV, FLAC & AI pipelines**: **`5.96x` faster** than `pedalboard` (`10.9 ms` vs `65.2 ms`) and **`2.17x` faster** than C `libFLAC` (`soundfile`, `23.7 ms`) on **pure-Rust parallel FLAC**, **`1.95x` faster** than `pedalboard` on WAV (`6.4 ms` vs `12.5 ms`), **`6.55x` faster** than `pedalboard` (`2.46x` vs `librosa`) on Whisper 16k mono prep, **`8.00x` faster** than `pedalboard` on O(1) mid-file slicing (`1.8 ms / 0.3 MiB`), **`25.71x` faster** than `pedalboard` (`9.42x` vs `librosa`) on 16-file batch loading (`unsetsox.load_batch`), **`2.46x` faster & `24.5x` less Python memory** than `librosa` on end-to-end Whisper Log-Mel `[80, 3001]`, and **`3.3x` faster cold-start `import`** than `pedalboard`.
- **Zero system dependencies**: pure Rust (`#![forbid(unsafe_code)]`), prebuilt `abi3` wheels (`Python >= 3.9`, NumPy 1.x & 2.x compatible, all 5 major platforms including Linux `aarch64`), optional zero-copy PyTorch output (`as_torch=True`), and bundled `.pyi` type stubs.
- **Exact numerical & codec parity**: `1.000000` Pearson correlation (`1.74e-07` max relative error) against `librosa.feature.melspectrogram`, `>100 dB` SNR on complex `stft` -> `istft` round-trip, `85.25 dB` SNR (`r = 1.000000`) against `librosa` resampling, and **33 / 33 PASS with 0 frame diff** against `ffmpeg` across all 23 valid formats AND all 6 streaming codecs (WAV, FLAC, MP3, OGG, M4A AAC `elst`, M4A ALAC).
- **All-in-one offline audio toolkit**: O(1) WAV seek-slicing, constant-memory `iter_chunks` streaming across **WAV/RF64, FLAC, MP3, OGG, and M4A** (`0.2 MiB` peak heap), native multi-threaded `load_batch` (with `pad=True` + lengths), `mel_spectrogram`, `stft` (magnitude/power/complex), `istft`, `mfcc`, RMS `split_silence`, EBU R128 / ITU-R BS.1770-4 loudness normalization, batch presets (`whisper` / `broadcast` / `sample`), and dataset quality auditing (`clipping`, `True Peak`, `DC offset`, `silence`, `LUFS`).
- **Battle-tested**: differentially tested against `SoX 14.4.2` across 1,085 cases ([`ORACLE_REPORT.md`](ORACLE_REPORT.md)), verified against `ffmpeg` across 33 real-world format, streaming & corrupt-file cases ([`WILD_CORPUS_REPORT.md`](WILD_CORPUS_REPORT.md)), fuzzed across 1,200+ random/mutation/container-bomb inputs with upstream decoder panic guards (`fuzz_stress.rs`), and formally checked with Kani header proofs ([`KANI_REPORT.md`](KANI_REPORT.md)).

## Benchmarks (Python / AI Workload)

![unsetsox vs librosa Python/AI audio benchmarks](docs/benchmark_chart.svg)

Full survey & methodology: **[`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md)** | Reproducible script: [`scripts/bench_python_ai.py`](scripts/bench_python_ai.py)
Environment: Python 3.12.10, Windows 11 (x64, 32 logical CPUs), `numpy 2.5.5`, Spotify `pedalboard 0.9.26`, `soundfile 0.14.0`, `librosa 1.0.1` (median of 5 runs; memory = Python `tracemalloc` peak):

| Task | `unsetsox` (time / Python mem) | `pedalboard 0.9.26` | `soundfile 0.14.0` | `librosa 1.0.1` | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full load WAV (30s 48k stereo -> `f32`) | **6.4 ms / 11.0 MiB** | 12.5 ms / 11.0 MiB | 8.5 ms / 11.0 MiB | 6.8 ms / 11.0 MiB | **1.95x** vs `pedalboard` |
| Full load FLAC (30s 48k stereo -> `f32`) | **10.9 ms / 11.0 MiB** | 65.2 ms / 11.0 MiB | 23.7 ms / 11.0 MiB | 20.2 ms / 11.0 MiB | **5.96x** vs `pedalboard` (**2.17x** vs `libFLAC`) |
| Whisper prep (30s 48k stereo -> 16k mono) | **10.6 ms / 1.8 MiB** | 69.3 ms / 5.6 MiB | — | 26.1 ms / 22.1 MiB | **6.55x** vs `pedalboard`, **2.46x** vs `librosa` |
| Slice 5s @ 150s (55 MiB WAV -> 16k mono) | **1.8 ms / 0.3 MiB** | 14.8 ms / 1.0 MiB | 1.4 ms* / 1.8 MiB | 4.8 ms / 3.8 MiB | **8.00x** vs `pedalboard`, **2.67x** vs `librosa` |
| Silence split (30s -> segments + audio) | **9.8 ms / 9.3 MiB** | — | — | 29.7 ms / 33.0 MiB | **3.03x** vs `librosa`, **3.5x** less mem |
| Batch Whisper prep (16 x 30s -> 16k mono) | **44.9 ms / 29.3 MiB** | 1153.3 ms / 33.1 MiB | — | 423.1 ms / 49.6 MiB | **25.71x** vs `pedalboard`, **9.42x** vs `librosa` |
| E2E Whisper Log-Mel (30s WAV -> `[80, 3001]`) | **14.1 ms / 0.9 MiB** | — | — | 34.7 ms / 22.1 MiB | **2.46x** vs `librosa`, **24.5x** less mem |
| Mel / STFT / MFCC array (30s 16k) | **4.0 / 6.2 / 4.8 ms** | — | — | 6.1 ms (Mel) | **1.53x** faster (Mel), **3.8x** less mem |
| Stream chunks (55 MiB WAV -> 16k mono) | **79.5 ms / 0.2 MiB** | — | — | — | Constant O(1) memory (`0.2 MiB` peak) |

*\*`soundfile` slice does not resample or downmix.*
**Cold-start `import` latency**: `unsetsox` **`78.9 ms`** vs `pedalboard` `261.1 ms` (**`3.3x` faster**) vs `soundfile` `245.4 ms` (**`3.1x` faster**).
**CLI 60s stereo `rate` (48 kHz -> 44.1 kHz)**: `unsetsox` **`105.9 ms`** vs `ffmpeg` `107.9 ms`.
**Fidelity**: Resample SNR = `85.25 dB` (`r = 1.000000`) | Mel Spectrogram `r = 1.000000` (max rel err `1.74e-07`) | Complex STFT -> ISTFT `>100 dB` SNR | Wild Corpus + Streaming Parity vs `ffmpeg`: **33/33 PASS (0 frame diff)**.

Run it yourself:

```bash
python scripts/bench_python_ai.py --repeats 5 --long-secs 300
```

## Install

**Python** (prebuilt `abi3` wheels for macOS arm64/x86_64, Linux x86_64/aarch64, Windows x64):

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

# 1. End-to-end File -> Whisper Log-Mel / Complex STFT / ISTFT / MFCC in one GIL-released Rust call
mel = unsetsox.mel_spectrogram(
    "speech.wav", sr=16000, n_fft=400, hop_length=160, n_mels=80, log_mel=True, top_db=80.0
)  # shape: (80, n_frames), dtype: float32 (add as_torch=True for zero-copy torch.Tensor)
spec = unsetsox.stft("speech.flac", sr=16000, n_fft=512, hop_length=128, return_complex=True)
waveform = unsetsox.istft(spec, hop_length=128)  # exact overlap-add reconstruction (>100 dB SNR)
mfcc = unsetsox.mfcc("speech.flac", sr=16000, n_mfcc=20, n_fft=400, hop_length=160, n_mels=80)

# 2. Zero-temp-file NumPy / PyTorch AI loader (O(1) WAV seek + parallel FLAC + GIL released)
y, sr = unsetsox.load("long.wav", sr=16000, mono=True, offset=150.0, duration=5.0)
y_clean, sr = unsetsox.process_array(y, sr, effects=["highpass 80", "loudnorm -14 -1"])
unsetsox.save("clean.flac", y_clean, sr)  # accepts NumPy ndarray or PyTorch Tensor

# 3. Native Rust multi-threaded batch loader (~9x faster than sequential librosa; optional zero-padding)
batch, lengths, sr = unsetsox.load_batch(["a.wav", "b.m4a", "c.mp3"], sr=16000, mono=True, pad=True)

# 4. Constant-memory streaming reader for multi-hour WAV & FLAC files (0.2 MiB peak Python heap)
with unsetsox.iter_chunks("long.wav", chunk_frames=65536, sr=16000, mono=True) as reader:
    for chunk, sr in reader:
        pass  # chunk: float32 array (or torch.Tensor with as_torch=True)

# 5. Automatic RMS silence segmentation (timestamps + optional arrays / exported files)
segments = unsetsox.split_silence(
    "podcast.wav",
    threshold_db=-40.0,
    min_silence_secs=0.3,
    min_speech_secs=0.25,
    include_audio=True,
    out_dir="./chunks",
)

# 6. Dataset / mastering audio quality audit (clipping, True Peak, DC offset, silence, LUFS)
report = unsetsox.audit("clean.flac")
if not report["passed"]:
    print("Issues:", report["issues"])
arr_report = unsetsox.audit_array(y_clean, sr)

# 7. File & in-memory bytes conversion / loudness normalization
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
