#!/usr/bin/env bash
set -euo pipefail

# Cross-directory bit-for-bit reproducible build verifier for unsetsox & unsetsoxi.
# Builds the exact same source tree from two directories with different path lengths
# and verifies identical SHA-256 digests for both release binaries.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_BASE="$(mktemp -d "${TMPDIR:-/tmp}/unsetsox-repro.XXXXXX")"
DIR_A="${TMP_BASE}/repro_build_alpha"
DIR_B="${TMP_BASE}/repro_build_beta_longer_path"

cleanup() {
  rm -rf "${TMP_BASE}"
}
trap cleanup EXIT

CARGO_H="${CARGO_HOME:-$HOME/.cargo}"
RUSTUP_H="${RUSTUP_HOME:-$HOME/.rustup}"
SYSROOT="$(rustc --print sysroot)"

copy_source_tree() {
  local dest="$1"
  mkdir -p "${dest}"
  tar -C "${REPO_ROOT}" \
    --exclude='./target' \
    --exclude='./.git' \
    --exclude='./.tools' \
    --exclude='./Microsoft' \
    -cf - . | tar -C "${dest}" -xf -
}

build_deterministic() {
  local dir="$1"
  (
    cd "${dir}"
    SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1735000000}" \
    CARGO_INCREMENTAL=0 \
    RUSTFLAGS="--remap-path-prefix=${dir}=/unsetsox --remap-path-prefix=${CARGO_H}=/cargo --remap-path-prefix=${RUSTUP_H}=/rustup --remap-path-prefix=${SYSROOT}=/sysroot -C debuginfo=0 -C strip=symbols -C codegen-units=1" \
    cargo build --release --locked --bins
  )
}

echo "Toolchain: $(rustc --version)"
echo "Preparing independent build directories..."
copy_source_tree "${DIR_A}"
copy_source_tree "${DIR_B}"

echo "Building in ${DIR_A}..."
build_deterministic "${DIR_A}"

echo "Building in ${DIR_B}..."
build_deterministic "${DIR_B}"

FAILED=0
for bin in unsetsox unsetsoxi; do
  A_PATH="${DIR_A}/target/release/${bin}"
  B_PATH="${DIR_B}/target/release/${bin}"
  HASH_A="$(sha256sum "${A_PATH}" | awk '{print $1}')"
  HASH_B="$(sha256sum "${B_PATH}" | awk '{print $1}')"
  SIZE_A="$(wc -c < "${A_PATH}" | tr -d ' ')"
  SIZE_B="$(wc -c < "${B_PATH}" | tr -d ' ')"
  echo "${bin}:"
  echo "  alpha (${SIZE_A} B): ${HASH_A}"
  echo "  beta  (${SIZE_B} B): ${HASH_B}"
  if [[ "${HASH_A}" != "${HASH_B}" || "${SIZE_A}" != "${SIZE_B}" ]]; then
    echo "ERROR: ${bin} build is NOT bit-for-bit reproducible!" >&2
    FAILED=1
  fi
done

if [[ "${FAILED}" -ne 0 ]]; then
  exit 1
fi

echo "REPRODUCIBLE_BUILD_BIT_EXACT_PASS"
