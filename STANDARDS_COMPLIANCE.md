# STANDARDS_COMPLIANCE.md — IETF RFC 9639 FLAC & Mastering-Grade Resampler Metrology

Verified on `unsetsox v0.1` (`#![forbid(unsafe_code)]`, zero C/C++ audio libraries, pure-Rust zero-dependency FLAC decoder and `f64` polyphase Kaiser-windowed sinc resampler).

> **IETF RFC 9639 FLAC `subset/`: 64 / 64 (100.00% BIT-EXACT)**
> **IETF RFC 9639 FLAC `faulty/`: 11 / 11 (0 panics, 0 crashes)**
> **Resampler `rate -v` Acoustics: 178.03–179.51 dB stopband attenuation · `< 0.000001 dB` passband ripple**

## 1. IETF RFC 9639 (Xiph Official `flac-test-files`) Bit-Exact Compliance

Every official test vector from [`ietf-wg-cellar/flac-test-files`](https://github.com/ietf-wg-cellar/flac-test-files) was decoded with `unsetsox` to lossless 32-bit signed little-endian PCM (`-t raw -e signed-integer -b 32 -L`) and compared **byte-for-byte** against reference `ffmpeg` FLAC decoding:

| Official Suite | Streams | Result | Notes |
| --- | ---: | --- | --- |
| **`subset/`** (RFC 9639 core compliance) | 64 | **64 / 64 BIT-EXACT (100.00%)** | Covers blocksizes 16–4608, partition order 8, QLP precision 2–15 bit, wasted bits, verbatim/constant/fixed/LPC subframes, Rice & Rice2, mid/left/right-side stereo, 1–8 channels, 8/12/16/20/24-bit, variable blocksize, ID3v2 prefix |
| **`faulty/`** (malformed/non-compliant) | 11 | **11 / 11 SAFE (0 panics)** | Zero panics, zero hangs, bounded memory |
| **`uncommon/`** (non-subset edge streams) | 11 | **4 / 11 BIT-EXACT, 0 panics** | Bit-exact on `06 - samplerate 768kHz`, `07 - 15 bit per sample`, `08 - blocksize 65535`, `09 - Rice partition order 15`; mid-stream channel-count changes and headerless raw-frame streams cleanly rejected (`exit 2`) with 0 panics |

## 2. Mastering-Grade Resampler Frequency Response (`rate` / `rate -v`)

Measured end-to-end on 64-bit IEEE float WAV (`-e floating-point -b 64`) using both steady-state stepped-sine sweeps (passband `100 Hz` to `0.90 × Nyquist_out`; stopband `1.08 ×` to `1.85 × Nyquist_out`) and 65,536-point FFT impulse-response analysis:

| Mode | Conversion | Kaiser $\beta$ / Half-Taps | Passband Ripple (Sine) | Passband Ripple (65k FFT) | Stopband Attenuation | Target |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `rate` (default `-h`) | `48 kHz -> 24 kHz` | $\beta = 13.0$, $H = 256$ | `0.000004 dB` | `0.000004 dB` | **139.01 dB** | — |
| `rate -v` (mastering) | `48 kHz -> 24 kHz` | $\beta = 17.5$, $H = 448$ | **`< 0.000001 dB`** | **`< 0.000001 dB`** | **179.51 dB** | ≥ 150 dB / < 0.001 dB (**PASS**) |
| `rate` (default `-h`) | `48 kHz -> 44.1 kHz` | $\beta = 13.0$, $H = 140$ | `0.000004 dB` | `0.000006 dB` | **142.49 dB** | — |
| `rate -v` (mastering) | `48 kHz -> 44.1 kHz` | $\beta = 17.5$, $H = 244$ | **`< 0.000001 dB`** | **`< 0.000001 dB`** | **178.03 dB** | ≥ 150 dB / < 0.001 dB (**PASS**) |

Both `rate` and `rate -v` use strictly linear-phase symmetric Kaiser-windowed sinc kernels (zero phase distortion) and execute their inner convolution loop with **0 heap allocations** (`crates/unsetsox-core/tests/zero_alloc_hotpath.rs`), while preserving **1,085 / 1,085 (100.00% GREEN)** on `ORACLE_REPORT.md`.

## 3. ITU-R BS.1770-4 / EBU R128 Loudness Normalization (`loudnorm`) vs `ffmpeg -af ebur128`

Pure-Rust, zero-dependency implementation (`crates/unsetsox-core/src/loudnorm.rs`) with two-stage K-weighting (exact BS.1770-4 coefficients at 48 kHz + bilinear-transformed analog prototype for arbitrary sample rates), 400 ms gating blocks (75% overlap), `-70 LUFS` absolute gate, `-10 LU` relative gate, and 4x oversampled True Peak (ITU-R BS.1770-4 Annex 2 48-tap polyphase FIR).

Differential verification against reference `ffmpeg -filter_complex ebur128=peak=true` on 24-bit PCM WAV signals:

| Test Signal & Normalization Command | Input (`ffmpeg ebur128`) | Output (`ffmpeg ebur128`) | Target | `|Error|` |
| --- | --- | --- | --- | ---: |
| 1 kHz `-23 dBFS` stereo sine (`48 kHz`) → `loudnorm -23.0 -1.0` | `-23.00 LUFS` / `-23.00 dBTP` | **`-23.00 LUFS`** / `-23.00 dBTP` | `-23.0 LUFS` | **`0.00 LU`** |
| 1 kHz `-23 dBFS` stereo sine (`44.1 kHz`) → `loudnorm -14.0 -1.0` | `-23.00 LUFS` / `-23.00 dBTP` | **`-14.00 LUFS`** / `-14.00 dBTP` | `-14.0 LUFS` | **`0.00 LU`** |
| 6s dynamic gated multi-tone (`48 kHz`, silence + quiet + burst) → `loudnorm -16.0 -1.0` | `-15.20 LUFS` / `-9.30 dBTP` | **`-16.00 LUFS`** / `-10.10 dBTP` | `-16.0 LUFS` | **`0.00 LU`** |
| 6s dynamic gated multi-tone (`48 kHz`) → `loudnorm -14.0 -2.0` | `-15.20 LUFS` / `-9.30 dBTP` | **`-14.00 LUFS`** / `-8.10 dBTP` | `-14.0 LUFS` | **`0.00 LU`** |

All 4 cases match `ffmpeg -af ebur128` to **`0.00 LU`** (well within the `< 0.1 LU` target).

## 4. Reproduce

```bash
# 1. IETF RFC 9639 FLAC subset bit-exact compliance
git clone --depth 1 https://github.com/ietf-wg-cellar/flac-test-files.git /tmp/flac-test-files
for f in /tmp/flac-test-files/subset/*.flac; do
  ./target/release/unsetsox "$f" -t raw -e signed-integer -b 32 -L /tmp/u.raw
  ffmpeg -y -v error -i "$f" -f s32le -acodec pcm_s32le /tmp/f.raw
  cmp -s /tmp/u.raw /tmp/f.raw || echo "MISMATCH: $f"
done

# 2. ITU-R BS.1770-4 / EBU R128 loudness normalization
./target/release/unsetsox in.wav out.wav loudnorm -14.0 -1.0
ffmpeg -nostats -i out.wav -filter_complex ebur128=peak=true -f null -
```
