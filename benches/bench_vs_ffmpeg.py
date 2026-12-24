#!/usr/bin/env python3
"""Reproducible single-thread head-to-head benchmark: unsetsox vs sox vs ffmpeg."""

import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time


def write_wav(path: str, sr: int, ch: int, seconds: float) -> None:
    frames = int(sr * seconds)
    data = bytearray(frames * ch * 2)
    step = 2.0 * math.pi * 440.0 / sr
    step2 = 2.0 * math.pi * 1000.0 / sr
    idx = 0
    for i in range(frames):
        s1 = int(12000.0 * math.sin(i * step) + 4000.0 * math.sin(i * step2))
        s2 = int(-11000.0 * math.sin(i * step * 1.25))
        struct.pack_into("<hh", data, idx, s1, s2)
        idx += 4
    with open(path, "wb") as f:
        data_len = len(data)
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_len))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, ch, sr, sr * ch * 2, ch * 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_len))
        f.write(data)


def bench_cmd(cmd: list[str], runs: int = 5) -> float:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main() -> int:
    unsetsox = os.path.abspath("target/release/unsetsox" + (".exe" if os.name == "nt" else ""))
    sox = shutil.which("sox")
    ffmpeg = shutil.which("ffmpeg")
    if not os.path.exists(unsetsox):
        print(f"error: build release binary first ({unsetsox} missing)", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="unsetsox_vs_ffmpeg_") as tmp:
        in60 = os.path.join(tmp, "in60.wav")
        write_wav(in60, 48000, 2, 60.0)
        out_wav = os.path.join(tmp, "out.wav")
        out_flac = os.path.join(tmp, "out.flac")

        workloads = [
            ("A. 60s Stereo WAV: highpass 80 + gain -3", [
                ("unsetsox", [unsetsox, in60, out_wav, "highpass", "80", "gain", "-3"]),
                ("sox", [sox, in60, out_wav, "highpass", "80", "gain", "-3"] if sox else None),
                ("ffmpeg", [ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", in60, "-af", "highpass=f=80,volume=-3dB", out_wav] if ffmpeg else None),
            ]),
            ("B. 60s Stereo WAV: resample 48k -> 44.1k", [
                ("unsetsox", [unsetsox, in60, out_wav, "rate", "44100"]),
                ("sox", [sox, in60, out_wav, "rate", "44100"] if sox else None),
                ("ffmpeg(swr)", [ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", in60, "-ar", "44100", out_wav] if ffmpeg else None),
                ("ffmpeg(soxr)", [ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", in60, "-af", "aresample=44100:resampler=soxr", out_wav] if ffmpeg else None),
            ]),
            ("C. 60s Stereo WAV -> FLAC encode", [
                ("unsetsox", [unsetsox, in60, out_flac]),
                ("sox", [sox, in60, out_flac] if sox else None),
                ("ffmpeg", [ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", in60, out_flac] if ffmpeg else None),
            ]),
        ]

        for title, items in workloads:
            print(f"\n=== {title} ===")
            res = {}
            for name, cmd in items:
                if cmd is None:
                    continue
                ms = bench_cmd(cmd, runs=5)
                res[name] = ms
                print(f"  {name:14s}: {ms:7.2f} ms")
            u = res["unsetsox"]
            for name, ms in res.items():
                if name != "unsetsox":
                    print(f"    -> unsetsox vs {name}: {ms / u:.2f}x")

        in_small = os.path.join(tmp, "small.wav")
        write_wav(in_small, 48000, 2, 0.5)
        print("\n=== D. 100-File Batch (0.5s stereo WAV, gain -3) ===")
        for name, cmd in [
            ("unsetsox", [unsetsox, in_small, out_wav, "gain", "-3"]),
            ("sox", [sox, in_small, out_wav, "gain", "-3"] if sox else None),
            ("ffmpeg", [ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", in_small, "-af", "volume=-3dB", out_wav] if ffmpeg else None),
        ]:
            if cmd is None:
                continue
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t0 = time.perf_counter()
            for _ in range(100):
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"  {name:14s}: {ms:7.2f} ms ({100.0 / (ms / 1000.0):6.1f} files/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
