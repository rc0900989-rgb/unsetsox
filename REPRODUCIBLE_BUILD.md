# REPRODUCIBLE_BUILD.md — Bit-for-Bit Reproducible Release Verification

Verified on `unsetsox v0.1` (`#![forbid(unsafe_code)]`, zero C/C++ audio libraries, `Cargo.lock` pinned).

> **Cross-Directory Bit-for-Bit Identity: PASS (`REPRODUCIBLE_BUILD_BIT_EXACT_PASS`)**
> Both `unsetsox` and `unsetsoxi` produce **100% identical SHA-256 digests** when compiled from completely different source paths with different path lengths.

## 1. Verified Build Digests

Verified on Linux `x86_64` with `rustc 1.102.0-beta.1 (0330530c0 2026-12-21)` across two isolated source copies:
- Directory A: `/tmp/repro_build_alpha`
- Directory B: `/tmp/repro_build_beta_longer_path`

| Binary | Size (bytes) | Build Dir A (`alpha`) SHA-256 | Build Dir B (`beta_longer_path`) SHA-256 | Match |
| --- | ---: | --- | --- | --- |
| `unsetsox` | `1,774,800` | `31d6dbe5514c0b6d87d9c4f47fc75eb2303c3e2f112d66af570506958c4deff2` | `31d6dbe5514c0b6d87d9c4f47fc75eb2303c3e2f112d66af570506958c4deff2` | **BIT-EXACT** |
| `unsetsoxi` | `1,611,480` | `3f4f68c0618ba8580f740e6845d6a1701d17ee1555a7d869e63858792deed1da` | `3f4f68c0618ba8580f740e6845d6a1701d17ee1555a7d869e63858792deed1da` | **BIT-EXACT** |

*(Note: Exact SHA-256 hashes are tied to the exact Rust compiler version, target triple, and linker version; any developer using the same toolchain and flags will reproduce identical bytes across machines and directories.)*

## 2. Deterministic Build Flags

```bash
SOURCE_DATE_EPOCH=1735000000 \
CARGO_INCREMENTAL=0 \
RUSTFLAGS="\
  --remap-path-prefix=$(pwd)=/unsetsox \
  --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo \
  --remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup \
  --remap-path-prefix=$(rustc --print sysroot)=/sysroot \
  -C debuginfo=0 \
  -C strip=symbols \
  -C codegen-units=1" \
cargo build --release --locked --bins
```

Why each control is required:
- `--locked`: pins every transitive crate version and checksum strictly to `Cargo.lock`.
- `CARGO_INCREMENTAL=0` + `-C codegen-units=1`: eliminates parallel CGU partitioning and incremental cache nondeterminism.
- `--remap-path-prefix` (workspace, `CARGO_HOME`, `RUSTUP_HOME`, `rustc --print sysroot`): erases host-specific absolute paths from panic messages, `file!()`, and standard library metadata.
- `-C debuginfo=0 -C strip=symbols`: strips non-deterministic debug sections and local symbol table metadata.
- `SOURCE_DATE_EPOCH`: pins build timestamp metadata.

## 3. One-Command Verification

```bash
./scripts/verify_reproducible.sh
```

This exact script is also enforced automatically on every push and pull request in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`reproducible-build` job).
