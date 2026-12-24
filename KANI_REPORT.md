# KANI_REPORT.md — Formal Verification of `unsetsox-core`

Generated using **Kani Rust Verifier 0.69.0** (`CBMC 6.11.0`, `CaDiCaL 3.0.0`, `rustc 1.102.0-beta.1`) on `unsetsox-core` (`#![forbid(unsafe_code)]`).

> **Formal Verification Status: 10 / 10 VERIFIED (4,163 CBMC checks, 0 failures)**

## Reproduce

```bash
cargo kani -Z stubbing -p unsetsox-core --output-format terse
```

(`std::fmt::format` is stubbed during symbolic execution so CBMC verifies 100% of parser control flow, bounds checks, and arithmetic without unwinding `std::fmt`'s decimal formatter.)

## Verified Proof Harnesses

| # | Harness | Input Domain (Exhaustive Symbolic) | Proven Properties | CBMC Checks | Time | Status |
|---|---|---|---|---:|---:|---|
| 1 | `format::kani_proofs::verify_audio_format_bounds` | All `(u32, u32)` sample rate × channels ($2^{64}$) | 0 panic/overflow; `1 <= sr <= MAX_SAMPLE_RATE`, `1 <= ch <= MAX_CHANNELS`, `ch * 8 <= u16::MAX` (rules out `wBlockAlign` wrap-to-0) | 236 | 1.08s | **SUCCESSFUL** |
| 2 | `wav::kani_proofs::verify_wav_parse_fmt_16b_arbitrary` | All `[u8; 16]` WAV `fmt ` chunks ($2^{128}$) | 0 panic/overflow/div-by-0/OOB; `block_align > 0` and `block_align == ch * (bps / 8)` | 485 | 5.12s | **SUCCESSFUL** |
| 3 | `wav::kani_proofs::verify_wav_parse_fmt_40b_extensible_arbitrary` | All `[u8; 40]` `WAVE_FORMAT_EXTENSIBLE` chunks ($2^{320}$) | 0 panic/overflow/div-by-0/OOB; `block_align > 0`, `precision_bits <= bits_per_sample` | 479 | 5.69s | **SUCCESSFUL** |
| 4 | `wav::kani_proofs::verify_wav_parse_fmt_truncated_arbitrary` | All truncated `fmt ` slices `0..=15` bytes | Always returns `Err`; 0 panic/OOB | 488 | 10.18s | **SUCCESSFUL** |
| 5 | `aiff::kani_proofs::verify_aiff_decode_f80_be_arbitrary` | All `[u8; 10]` IEEE 754 80-bit extended floats ($2^{80}$, incl. NaN/±Inf/subnormal) | 0 panic/overflow/div-by-0/NaN; every `Ok(sr)` guarantees `sr >= 1` | 479 | 1.77s | **SUCCESSFUL** |
| 6 | `aiff::kani_proofs::verify_aiff_encode_f80_be_bounded` | All `rate in 0..=MAX_SAMPLE_RATE` | Bounded termination (`unwind(66)`), 0 panic/overflow, exact round-trip `decode_f80_be(&encode_f80_be(rate)) == Ok(rate)` for all `rate >= 1` | 554 | 3.32s | **SUCCESSFUL** |
| 7 | `flac::kani_proofs::verify_flac_parse_streaminfo_arbitrary` | All `[u8; 34]` FLAC `STREAMINFO` blocks ($2^{272}$) | 0 panic/overflow/OOB; `1 <= sr <= MAX_SAMPLE_RATE`, `1 <= ch <= MAX_CHANNELS`, `4 <= bps <= 32` | 436 | 2.05s | **SUCCESSFUL** |
| 8 | `flac::kani_proofs::verify_flac_parse_streaminfo_truncated` | All truncated `STREAMINFO` slices `0..=33` bytes | Always returns `Err`; 0 panic/OOB | 452 | 1.85s | **SUCCESSFUL** |
| 9 | `flac::kani_proofs::verify_flac_bitreader_utf8_arbitrary` | All `[u8; 0..=7]` FLAC UTF-8 coded frame/sample numbers | 0 panic/overflow/shift-OOB/slice-OOB | 535 | 17.07s | **SUCCESSFUL** |
| 10 | `pipeline::kani_proofs::verify_pcm_quantization_bounds` | All `f64` (incl. NaN/±Inf) × all `u32` bit depths | 0 panic/overflow/div-by-0; finite inputs at 8/16/24/32-bit map strictly into `[-1.0, 1.0]` | 19 | 2.75s | **SUCCESSFUL** |

## Real Bugs Caught & Fixed by Kani

Running Kani on the existing v0.1 codebase caught **2 real edge-case bugs** in `crates/unsetsox-core/src/aiff.rs::decode_f80_be`:

1. **Floating-point division NaN**: `(mantissa as f64) / 2.0_f64.powi(-shift)` could trigger a NaN division on extreme 80-bit extended exponents.
2. **Sub-1 Hz rounding to `Ok(0)`**: Positive values in `(0.0, 0.5)` passed `val > 0.0` and rounded to `Ok(0)` instead of returning `Err`.

**Fix**: Replaced `decode_f80_be` with exact, NaN-free integer normalization and bit-shift rounding (`exp == 0x7FFF` rejected explicitly; unbiased exponent strictly bounded to `-1..=31`), then proved both `verify_aiff_decode_f80_be_arbitrary` (0 of 479 failed) and full round-trip `decode_f80_be(&encode_f80_be(rate)) == Ok(rate)` (0 of 554 failed), while keeping `unsetsox-oracle` at **1,085 / 1,085 (100.00% GREEN)**.
