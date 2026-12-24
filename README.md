# unsetsox (v0.1)

Pure-Rust, zero-C-dependency, `#![forbid(unsafe_code)]` rewrite of the classic `SoX` (`sox` / `soxi`) audio CLI on the core v0.1 surface.

## Highlights

- **Memory-safe & zero C audio libs**: `#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!` on production paths, zero `libsox`/`libsndfile`/`libFLAC`/`libmad`/`libvorbis`/`ffmpeg` dependencies.
- **Unified `f64` pipeline**: All codecs decode into `[-1.0, 1.0]` `f64` samples; integer quantization happens strictly at codec boundaries.
- **Position-sensitive SoX CLI**: Hand-written state machine supporting `[global-opts] [in-opts] infile [out-opts] outfile [effect args...]`, `-n` null output, and `-` stdin/stdout pipes.
- **Differential verification**: Validated against real `SoX v14.4.2` across **1,085 / 1,085 (100.00% GREEN)** cases in [`ORACLE_REPORT.md`](ORACLE_REPORT.md).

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

- **Differential suite vs `SoX v14.4.2`**: **1,085 / 1,085 (100.00%, `GREEN`)** passed (M1+M2 `1,040/1,040`, M3 DSP + MP3/OGG + negative encode `25/25`, M4 CVE `19/19`, M4 stdin/stdout pipe `1/1`). On MP3 decode, `unsetsox` matches `soxi -s` (`49,536` frames) and overlapping `sox` audio at `126.58 dB` SNR (`0.00000 dB` RMS/peak diff), while intentionally not replicating `libmad`'s dropped final 1,152-sample EOF frame (`PLAN.md` §2.2).
- **1,000-file batch benchmark (Linux release vs `sox v14.4.2`)**: `unsetsox` **1.54s (647.7 files/s, 4.62 MiB Peak RSS)** vs `sox` **2.05s (488.1 files/s, 4.62 MiB Peak RSS)** — **1.33x faster**.
- **CVE crash-free regression (`corpus/cve/`)**: **19 / 19 PASS** (0 panics, bounded memory, clean non-zero exits; includes 3 real malformed WAV/AIFF reproducers that trigger `SIGFPE` crashes on `SoX v14.4.2` while `unsetsox` exits cleanly with code `2`).
- **Formal verification ([`KANI_REPORT.md`](KANI_REPORT.md))**: **10 / 10 Kani proof harnesses verified** (`Kani 0.69.0` / `CBMC 6.11.0`, **4,163 checks, 0 failures**) proving 0 panic, 0 integer overflow, 0 div-by-zero, and 0 out-of-bounds access across WAV/AIFF/FLAC header parsers, `AudioFormat`, and PCM quantization.
- **Atomic persistence, fault injection & branch coverage ([`FAULT_INJECTION_AND_COVERAGE.md`](FAULT_INJECTION_AND_COVERAGE.md))**: Sibling-temp + `sync_all` + atomic `rename` with RAII rollback; **11 / 11 fault-injection tests PASS** (`ENOSPC` / `/dev/full`, `EPIPE` broken pipes, `EIO` & byte-offset truncation sweep across all codecs — 0 panics, 0 half-written dirty files, 0 leaked temps); **74.87% lines / 74.26% regions / 63.60% branches** verified via LLVM branch coverage.
- **Zero-alloc DSP hot paths & `ffmpeg` comparison ([`BENCHMARK_VS_FFMPEG.md`](BENCHMARK_VS_FFMPEG.md))**: `GlobalAlloc` counting tests assert **0 heap allocations / 0 B** across `PolyphaseResampler`, `biquad_process_in_place`, `gain_process_in_place`, and PCM quantization; beats single-thread `ffmpeg` on 60s stereo `highpass + gain` (**1.09x**) and 100-file batch (**44.82x**).
- **International standards compliance ([`STANDARDS_COMPLIANCE.md`](STANDARDS_COMPLIANCE.md))**: **64 / 64 (100.00% bit-exact)** on official IETF RFC 9639 / Xiph `flac-test-files/subset/` (+ 11/11 `faulty/` with 0 panics); `rate -v` achieves **178.03–179.51 dB stopband attenuation** and **`< 0.000001 dB` passband ripple** on 64-bit float FFT/sine metrology.
- **Bit-for-bit reproducible builds & CI ([`REPRODUCIBLE_BUILD.md`](REPRODUCIBLE_BUILD.md), [`.github/workflows/ci.yml`](.github/workflows/ci.yml))**: Cross-directory release builds produce **100% identical SHA-256 digests** for both `unsetsox` and `unsetsoxi` (`./scripts/verify_reproducible.sh`), enforced in GitHub Actions alongside `fmt`, `clippy -D warnings`, fault-injection, zero-alloc DSP assertions, IETF RFC 9639 FLAC compliance, and Kani formal verification.

## Benchmarks

Reproduce the 1,000-file batch throughput & Peak RSS comparison after building release binaries (`cargo build --release --workspace`):

```bash
# Linux / macOS
./benches/bench_1000.sh
```

```powershell
# Windows (PowerShell)
.\benches\bench_1000.ps1
```

## Build & Test

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
cargo build --release --workspace
```

## License

Licensed under the [MIT License](LICENSE).
