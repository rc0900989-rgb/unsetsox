#!/usr/bin/env bash
# benches/bench_1000.sh — 1,000-file batch throughput & peak RSS benchmark (Linux / macOS)
set -euo pipefail

COUNT="${COUNT:-1000}"
UNSETSOX="${UNSETSOX:-./target/release/unsetsox}"
SYSTEM_SOX="${SYSTEM_SOX:-$(command -v sox || true)}"

if [[ ! -x "$UNSETSOX" ]]; then
  echo "error: release binary not found at '$UNSETSOX'. Run 'cargo build --release --workspace' first." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/unsetsox_bench.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

SEED="$TMP_DIR/seed.wav"
OUT="$TMP_DIR/out.wav"

# Generate 100ms 48kHz stereo 16-bit PCM WAV seed (identical to benches/bench_1000.ps1)
python3 - "$SEED" <<'PYEOF'
import math, struct, sys, wave

out_path = sys.argv[1]
sr, ch, frames = 48000, 2, 4800
buf = bytearray(frames * ch * 2)
for n in range(frames):
    t = n / float(sr)
    s0 = int(round(16000.0 * math.sin(2.0 * math.pi * 440.0 * t)))
    s1 = int(round(14000.0 * math.sin(2.0 * math.pi * 880.0 * t)))
    struct.pack_into("<hh", buf, n * 4, s0, s1)

with wave.open(out_path, "wb") as w:
    w.setnchannels(ch)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes(buf)
PYEOF

measure_rss() {
  if [[ -x /usr/bin/time ]] && /usr/bin/time -v true >/dev/null 2>&1; then
    local rss_kb
    rss_kb="$(/usr/bin/time -v "$@" 2>&1 | awk -F': ' '/Maximum resident set size/ {print $2; exit}')"
    if [[ -n "$rss_kb" ]]; then
      awk -v kb="$rss_kb" 'BEGIN { printf "%.2f MiB (%d KiB)", kb / 1024.0, kb }'
      return
    fi
  elif [[ -x /usr/bin/time ]] && /usr/bin/time -l true >/dev/null 2>&1; then
    local rss_b
    rss_b="$(/usr/bin/time -l "$@" 2>&1 | awk '/maximum resident set size/ {print $1; exit}')"
    if [[ -n "$rss_b" ]]; then
      awk -v b="$rss_b" 'BEGIN { printf "%.2f MiB (%d KiB)", b / 1048576.0, b / 1024 }'
      return
    fi
  fi
  python3 - "$@" <<'PYEOF'
import resource, subprocess, sys
subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
kb = rss // 1024 if sys.platform == "darwin" else rss
print(f"{kb / 1024.0:.2f} MiB ({kb} KiB)")
PYEOF
}

now_sec() {
  python3 -c 'import time; print(f"{time.perf_counter():.6f}")'
}

T0="$(now_sec)"
for ((i = 0; i < COUNT; i++)); do
  "$UNSETSOX" "$SEED" "$OUT" gain -3 highpass 200 fade t 0.01 0 0.01 >/dev/null 2>&1
done
T1="$(now_sec)"

UNSET_RSS="$(measure_rss "$UNSETSOX" "$SEED" "$OUT" gain -3 highpass 200 fade t 0.01 0 0.01)"
UNSET_SEC="$(awk -v a="$T0" -v b="$T1" 'BEGIN { printf "%.2f", b - a }')"
UNSET_FPS="$(awk -v c="$COUNT" -v a="$T0" -v b="$T1" 'BEGIN { printf "%.1f", c / (b - a) }')"
echo "unsetsox (release): ${COUNT} files in ${UNSET_SEC}s (${UNSET_FPS} files/s), Peak RSS: ${UNSET_RSS}"

if [[ -n "$SYSTEM_SOX" && -x "$SYSTEM_SOX" ]]; then
  T2="$(now_sec)"
  for ((i = 0; i < COUNT; i++)); do
    "$SYSTEM_SOX" -D "$SEED" "$OUT" gain -3 highpass 200 fade t 0.01 0 0.01 >/dev/null 2>&1
  done
  T3="$(now_sec)"

  SOX_RSS="$(measure_rss "$SYSTEM_SOX" -D "$SEED" "$OUT" gain -3 highpass 200 fade t 0.01 0 0.01)"
  SOX_SEC="$(awk -v a="$T2" -v b="$T3" 'BEGIN { printf "%.2f", b - a }')"
  SOX_FPS="$(awk -v c="$COUNT" -v a="$T2" -v b="$T3" 'BEGIN { printf "%.1f", c / (b - a) }')"
  RATIO="$(awk -v a="$T0" -v b="$T1" -v c="$T2" -v d="$T3" 'BEGIN { printf "%.2f", (d - c) / (b - a) }')"
  echo "sox               : ${COUNT} files in ${SOX_SEC}s (${SOX_FPS} files/s), Peak RSS: ${SOX_RSS}"
  echo "Speedup (unsetsox vs sox): ${RATIO}x"
else
  echo "note: system 'sox' not found in PATH; skipped baseline comparison."
fi
