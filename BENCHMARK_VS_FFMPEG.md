# BENCHMARK_VS_FFMPEG.md — Zero-Alloc DSP Hot Paths & `unsetsox` vs `ffmpeg` vs `sox`

## 1. Zero-Heap-Allocation DSP Hot-Path Assertions

Verified via a custom `#[global_allocator]` counting harness (`crates/unsetsox-core/tests/zero_alloc_hotpath.rs`, while `unsetsox-core` itself remains strictly `#![forbid(unsafe_code)]`):

| Hot-Path Kernel | Tested Configurations | Heap Allocs | Bytes Allocated | Status |
| --- | --- | ---: | ---: | --- |
| `PolyphaseResampler::process_into` | Stereo `48k -> 44.1k` (147-phase exact), mono `48k -> 16k`, 6ch `44.1k -> 48k`, stereo `48k -> 44,101 Hz` (1024-phase interpolated) | **0** | **0 B** | **PASS** |
| `biquad_process_in_place` | Mono, stereo, and 6-channel biquad filter loops (stack state `[f64; MAX_CHANNELS]`) | **0** | **0 B** | **PASS** |
| `gain_process_in_place` | 96,000-sample linear gain scaling (auto-vectorized) | **0** | **0 B** | **PASS** |
| `f64_to_signed_pcm` / `signed_pcm_to_f64` | 8 / 16 / 24 / 32-bit PCM quantization round-trip | **0** | **0 B** | **PASS** |

## 2. Single-Thread Linux Benchmark: `unsetsox` vs `ffmpeg` vs `sox`

- **CPU**: Intel Xeon Platinum 8481C (x86_64, AVX2/AVX-512)
- **Binaries**: `unsetsox v0.1` (`--release`, `#![forbid(unsafe_code)]`, atomic `fsync` enabled), `SoX v14.4.2`, `FFmpeg 5.1.9-0+deb12u1` (`-threads 1`)
- **Methodology**: 1 warmup run + median of 5 timed runs per workload (`python3 benches/bench_vs_ffmpeg.py`).

| Workload | `unsetsox` (Safe Rust) | `sox v14.4.2` (C) | `ffmpeg 5.1.9` (C/ASM) | `unsetsox` vs `ffmpeg` | `unsetsox` vs `sox` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A. 60s Stereo 48 kHz WAV: `highpass 80 gain -3`** | **113.49 ms** | 86.46 ms | 124.22 ms | **1.09x faster** | 0.76x |
| **B. 60s Stereo 48 kHz WAV: `rate 44100`** (281-tap `f64` polyphase Kaiser) | **366.30 ms** | 193.33 ms | 118.21 ms (`swr`) / 147.65 ms (`soxr`) | 0.32x / 0.40x | 0.53x |
| **C. 60s Stereo 48 kHz WAV -> FLAC encode** | **314.60 ms** | 289.60 ms | 159.37 ms | 0.51x | 0.92x |
| **D. 100-File Batch (0.5s stereo WAV, `gain -3`)** | **141.41 ms (707.2 files/s)** | 236.44 ms (422.9 files/s) | 6,338.15 ms (15.8 files/s) | **44.82x faster** | **1.67x faster** |

### Notes on Trade-offs
- **Batch / CLI startup**: `unsetsox` has zero dynamic C audio library loading (`libsox`/`libavcodec`/`libavfilter`), making small-file batch pipelines **1.67x faster than `sox`** and **44.82x faster than `ffmpeg`**.
- **Streaming biquad + gain**: Safe-Rust stack-state stereo biquad + auto-vectorized gain beats single-thread `ffmpeg` (**113.49 ms vs 124.22 ms**) even while paying real `fsync` + atomic rename durability overhead.
- **Resampling & FLAC**: Upgrading `RateEffect` to a 4-way FMA-unrolled zero-alloc polyphase Kaiser filter bank cut 60s stereo resampling by >50x down to **366.30 ms** while keeping 100% `ORACLE_REPORT.md` **1,085 / 1,085 GREEN** parity; remaining gap vs `ffmpeg`/`soxr` comes from single-stage 281-tap `f64` convolution (vs multi-stage FFT/halfband C/AVX2) and `fsync` atomic persistence.

## 3. Native Multi-Threaded `--batch` Benchmark (1,000 Files, v0.2)

Workload: 1,000 × 0.25s 48 kHz mono 16-bit WAV files across 10 nested subdirectories (`dir_00`..`dir_09`), applying `gain -3` with full directory-tree preservation and atomic `sync_all` + `rename` persistence (`Linux x86_64`, 2 vCPU):

| Runner | Wall Time (1,000 files) | Throughput | Speedup vs `sox` | Speedup vs `ffmpeg` |
| --- | ---: | ---: | ---: | ---: |
| **`unsetsox --batch --jobs 1`** (single-process in-memory pool) | **0.176 s** | **5,672.4 files/s** | **10.05x faster** | **397.77x faster** |
| **`unsetsox --batch`** (auto multi-core, `jobs=2`) | **0.189 s** | **5,303.9 files/s** | **9.38x faster** | **371.32x faster** |
| `sox v14.4.2` (1,000 sequential CLI runs) | 1.768 s | 565.6 files/s | 1.00x | 39.60x |
| `ffmpeg 5.1.9` (1,000 sequential CLI runs) | 70.008 s | 14.3 files/s | 0.03x | 1.00x |

*(On tiny 24 KB files, per-file atomic `fsync` + filesystem metadata overhead dominates 2-vCPU thread contention; eliminating 1,000 OS process spawns alone yields **9.4–10.0x** over `sox` and **371–398x** over `ffmpeg`.)*

## 4. Reproduce

```bash
# Zero-allocation DSP hot-path assertions
cargo test -p unsetsox-core --test zero_alloc_hotpath

# Head-to-head benchmark (requires release build, sox, and ffmpeg)
cargo build --release --workspace
python3 benches/bench_vs_ffmpeg.py

# Native multi-threaded batch mode
./target/release/unsetsox --batch ./in_dir ./out_dir --jobs 4 -t flac loudnorm -14 -1.0
```
