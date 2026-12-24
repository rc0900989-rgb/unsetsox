# FAULT_INJECTION_AND_COVERAGE.md — Atomic Persistence, Fault Injection & Branch Coverage

Verified on `unsetsox` (`#![forbid(unsafe_code)]`, zero C/C++ FFI) using LLVM source-based branch coverage (`-C instrument-coverage -Z coverage-options=branch`, `llvm-cov --show-branch-summary`) across `cargo test --workspace` + the full 1,085-case `unsetsox-oracle` + 19-CVE regression suite.

> **Fault Injection Status: 11 / 11 PASS (0 panics, 0 half-written dirty files, 0 leaked temp files)**
> **LLVM Coverage (`unsetsox-core` + `unsetsox-cli`): 74.87% Lines · 74.26% Regions · 63.60% Branches**

## 1. Atomic Persistence Guarantee (`unsetsox_core::atomic::write_atomic_with`)

Every regular output file written by `encode_file()` follows a strict SQLite-inspired atomic persistence protocol:

1. **Pre-flight format validation** occurs before touching the filesystem (unsupported formats like `.mp3`/`.ogg` never create temp files or touch existing targets).
2. **Same-directory sibling temp file** (`.unsetsox-tmp-<pid>-<seq>.tmp` opened with `create_new(true)`) guarded by an RAII `AtomicTempGuard`.
3. **Full write + `sync_all()`** before commit; any `ENOSPC`, `EIO`, or codec error triggers `Drop` on `AtomicTempGuard`, removing the temporary file and leaving any pre-existing destination byte-for-byte intact.
4. **Atomic `fs::rename()`** onto the destination path, disarming the guard only after rename succeeds.
5. **Special device pass-through** (`/dev/null`, `/dev/full`, FIFOs, Windows `NUL`) bypasses sibling-rename so real device semantics (`ENOSPC` on `/dev/full`) work as expected.

## 2. Fault Injection Test Matrix

| Suite | Test | Fault / Scenario | Verified Invariants |
| --- | --- | --- | --- |
| `unsetsox-core` | `atomic_write_preserves_existing_file_on_enospc` | Injected `ErrorKind::StorageFull` (`ENOSPC`) mid-write | Returns `Err(Io(StorageFull))`; existing destination bytes 100% intact; 0 leftover temp files |
| `unsetsox-core` | `atomic_write_leaves_no_dirty_file_on_eio` | Injected `EIO` after partial WAV header write | Returns `Err`; destination file does **not** exist; 0 leftover temp files |
| `unsetsox-core` | `atomic_write_commits_cleanly_and_replaces_existing_file` | Full atomic overwrite of stale destination | Valid WAV decoded back; 0 leftover temp files |
| `unsetsox-core` | `encode_file_unsupported_format_never_clobbers_existing_target` | Unsupported `.mp3`/`.ogg`/`.xyz` output targets | Returns `Err(Unsupported)`; existing sentinel bytes untouched; 0 temp files |
| `unsetsox-core` | `truncated_byte_offset_eio_sweep_across_all_codecs` | Byte-by-byte truncation (`0..=64` + mid-payload) across WAV 16/f32, AIFF 24, FLAC 16/24, RAW s16 | **414+ truncated fixtures**: 0 panics across `inspect_file` and `decode_file` |
| `unsetsox-core` | `dsp_effects_and_codec_variants_comprehensive_branch_exercise` | All 13 DSP effects (valid + malformed args) + 8 PCM/float/endian codec variants | 0 panics; every malformed effect arg cleanly rejected |
| `unsetsox-cli` | `cli_epipe_broken_stdout_pipe_zero_panic` | Real OS `EPIPE` on `unsetsox ... -t wav -` (>384 KiB stdout severed after 32 B) | 0 panic (`stderr` free of `panicked at`); 0 leaked temp files |
| `unsetsox-cli` | `cli_soxi_epipe_broken_stdout_pipe_zero_panic` | Real OS `EPIPE` on `unsetsoxi` (400-file stdout closed immediately) | 0 panic; clean broken-pipe exit |
| `unsetsox-cli` | `cli_real_linux_dev_full_enospc_zero_panic` | Real Linux kernel `ENOSPC` writing directly to `/dev/full` | Clean `exit 2`; 0 panic |
| `unsetsox-cli` | `cli_corrupt_input_preserves_existing_output_and_leaves_zero_dirty_files` | Corrupt WAV input targeting existing & fresh output paths | Clean `exit 2`; existing file untouched; fresh file not created; 0 temp files |
| `unsetsox-cli` | `cli_stdin_pipe_and_soxi_flags_end_to_end` | `stdin` (`-`) -> atomic FLAC, `-n` null output, `--help`, all `unsetsoxi` flags | All exit 0; 0 leftover temp files |

## 3. LLVM Branch & Line Coverage Report

Measured with `RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C instrument-coverage -Z coverage-options=branch"` combining `cargo test --workspace` + `unsetsox-oracle` (`1,085 / 1,085 GREEN`):

| File | Regions | Cover | Lines | Cover | Branches | Cover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unsetsox-cli/src/bin/unsetsox.rs` | 123 | 75.61% | 103 | 79.61% | 30 | 66.67% |
| `unsetsox-cli/src/bin/unsetsoxi.rs` | 4 | 100.00% | 4 | 100.00% | 0 | - |
| `unsetsox-cli/src/parser.rs` | 191 | 70.16% | 168 | 76.79% | 78 | 65.38% |
| `unsetsox-cli/src/soxi.rs` | 312 | 76.92% | 247 | 78.95% | 76 | 63.16% |
| `unsetsox-core/src/aiff.rs` | 434 | 70.97% | 327 | 72.17% | 58 | 63.79% |
| `unsetsox-core/src/atomic.rs` | 72 | 73.61% | 70 | 77.14% | 18 | 66.67% |
| `unsetsox-core/src/codec.rs` | 66 | 92.42% | 60 | 85.00% | 6 | 83.33% |
| `unsetsox-core/src/dsp.rs` | 716 | 78.91% | 604 | 80.63% | 130 | 65.38% |
| `unsetsox-core/src/effect.rs` | 393 | 70.23% | 347 | 67.44% | 56 | 62.50% |
| `unsetsox-core/src/error.rs` | 26 | 57.69% | 16 | 56.25% | 0 | - |
| `unsetsox-core/src/flac.rs` | 1000 | 83.80% | 747 | 82.60% | 174 | 67.82% |
| `unsetsox-core/src/format.rs` | 58 | 74.14% | 65 | 70.77% | 8 | 87.50% |
| `unsetsox-core/src/mp3_ogg.rs` | 170 | 65.29% | 175 | 68.57% | 20 | 45.00% |
| `unsetsox-core/src/pipeline.rs` | 84 | 64.29% | 79 | 62.03% | 10 | 50.00% |
| `unsetsox-core/src/raw.rs` | 244 | 56.15% | 151 | 59.60% | 16 | 62.50% |
| `unsetsox-core/src/wav.rs` | 494 | 65.99% | 403 | 66.25% | 70 | 50.00% |
| **TOTAL** | **4,387** | **74.26%** | **3,566** | **74.87%** | **750** | **63.60%** |

## 4. Reproduce

```bash
# Run all fault-injection & unit tests
cargo test --workspace

# Generate LLVM branch coverage report (requires llvm-tools-preview)
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C instrument-coverage -Z coverage-options=branch" \
  LLVM_PROFILE_FILE="cov-%p-%m.profraw" CARGO_TARGET_DIR=target/cov \
  cargo test --workspace
```
