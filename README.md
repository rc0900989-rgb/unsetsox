# unsetsox

A pure-Rust, zero-C-dependency rewrite of the core `sox` / `soxi` audio CLI, with prebuilt Python wheels.

`#![forbid(unsafe_code)]`. No `libsox`, `libsndfile`, `libFLAC`, `ffmpeg`, or system shared libraries required.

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

## Python API

```python
import unsetsox

meta = unsetsox.info("in.wav")
unsetsox.convert("in.wav", "out.flac", effects=["rate 48000", "gain -3"])
unsetsox.loudnorm("in.wav", "out.wav", target_lufs=-14.0, max_tp_dbtp=-1.0)

# In-memory bytes API (no temp files)
with open("in.wav", "rb") as f:
    raw = f.read()

meta = unsetsox.info_bytes(raw)
out_bytes = unsetsox.process_bytes(raw, effects=["trim 0 5", "norm"], out_format="flac")

# Zero-temp-file NumPy / AI pipeline API (O(1) WAV seek + GIL released)
y, sr = unsetsox.load("long.wav", sr=16000, mono=True, offset=12.5, duration=5.0)
y_clean, sr = unsetsox.process_array(y, sr, effects=["highpass 80", "loudnorm -14 -1"])
unsetsox.save("clean.flac", y_clean, sr)

# Automatic RMS silence segmentation (timestamps + optional arrays / exported files)
segments = unsetsox.split_silence(
    "podcast.wav",
    threshold_db=-40.0,
    min_silence_secs=0.3,
    min_speech_secs=0.25,
    include_audio=True,
    out_dir="./chunks",
)
```

## What it does

- **Formats**:
  - Read / Write: `WAV` (8/16/24/32-bit PCM, 32/64-bit float), `FLAC`, `AIFF`, `RAW`
  - Decode only: `MP3`, `OGG` (Vorbis)
- **Effects**: `trim`, `pad`, `channels`, `remix`, `gain`, `vol`, `norm`, `loudnorm` (EBU R128 / ITU-R BS.1770-4), `fade`, `highpass`, `lowpass`, `equalizer`, `silence`, `rate`, `speed`, `tempo`, `pitch`, `reverse`, `dither`, `dcshift`, `compand`, `spectrogram`, `stats`
- **Extras**: `--json` metadata output, native `--batch` directory processing, and in-memory pipes / Python `bytes` API.

## Scope & non-goals

`unsetsox` is **not** a 100% drop-in replacement for every flag and obscure codec in legacy SoX.

- No live audio device playback or recording (`play` / `rec`)
- No MP3/OGG/Opus/AAC encoding (decode-only for MP3 and OGG)
- No plans to wrap C libraries or grow into an FFmpeg clone

It is a solo MIT project focused on keeping common offline audio conversion, metadata inspection, and DSP fast, memory-safe, and easy to ship in Rust or Python.

## Testing & safety

- Tested differentially against `SoX 14.4.2` across 1,085 test cases (see [`ORACLE_REPORT.md`](ORACLE_REPORT.md)).
- Header parsers and core format math checked with Kani (`KANI_REPORT.md`), plus malformed-input regression tests (`corpus/cve/`).
- All processing runs internally in `f64` and quantizes only at codec boundaries.

## License

MIT
