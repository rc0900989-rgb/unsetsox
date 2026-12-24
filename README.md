# unsetsox (v0.1)

Pure-Rust, zero-C-dependency, `#![forbid(unsafe_code)]` rewrite of the classic `SoX` (`sox` / `soxi`) audio CLI on the core v0.1 surface.

## Highlights

- **Memory-safe & zero C audio libs**: `#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!` on production paths, zero `libsox`/`libsndfile`/`libFLAC`/`libmad`/`libvorbis`/`ffmpeg` dependencies.
- **Unified `f64` pipeline**: All codecs decode into `[-1.0, 1.0]` `f64` samples; integer quantization happens strictly at codec boundaries.
- **Position-sensitive SoX CLI**: Hand-written state machine supporting `[global-opts] [in-opts] infile [out-opts] outfile [effect args...]`, `-n` null output, and `-` stdin/stdout pipes.
- **Differential verification**: Validated against real `SoX v14.4.2` across 1,082 cases in [`ORACLE_REPORT.md`](ORACLE_REPORT.md).

## Supported v0.1 Surface

- **Binaries**: `unsetsox`, `unsetsoxi`
- **Formats**:
  - Read / Write: `WAV` (8/16/24/32 PCM, 32/64 float), `FLAC` (zero-dep pure Rust), `AIFF`, `RAW`
  - Read-Only Decode: `MP3`, `OGG` (Vorbis, via pure-Rust `symphonia`)
- **Effects**: `trim`, `pad`, `channels`, `remix`, `gain`, `norm`, `fade` (`t`/`q`/`h`/`l`/`p`), `highpass` (1/2-pole), `lowpass` (1/2-pole), `equalizer`, `silence`, `rate` (linear-phase Kaiser-windowed sinc), `stats`

## Usage

```bash
# Inspect metadata (full soxi flag parity)
unsetsoxi file.wav
unsetsoxi -r -c file.flac

# Process audio with SoX positional grammar
unsetsox in.wav out.flac rate 48000 gain -3 highpass 80
unsetsox in.wav -n stats

# Stdin / stdout pipe
unsetsox -t wav - -t wav - gain -3 < in.wav > out.wav
```

## Verification Summary (`ORACLE_REPORT.md`)

- **Differential suite vs `SoX v14.4.2`**: **1,081 / 1,082 (99.91%)** passed (M1+M2 1,040/1,040, M3 DSP + OGG + negative encode 24/25, M4 CVE 16/16, M4 stdin/stdout pipe 1/1; the single remaining delta is `libmad`'s dropped final 1,152-sample MPEG frame vs `symphonia`/`soxi -s`, with `126.58 dB` SNR on decoded audio).
- **1,000-file batch benchmark (Linux release vs `sox v14.4.2`)**: `unsetsox` **1.85s (541.6 files/s, 4.62 MiB Peak RSS)** vs `sox` **2.31s (433.2 files/s, 4.62 MiB Peak RSS)** — **1.25x faster**.
- **CVE crash-free regression (`corpus/cve/`)**: **16 / 16 PASS** (0 panics, bounded memory, clean non-zero exits).

## Build & Test

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
cargo build --release --workspace
```
