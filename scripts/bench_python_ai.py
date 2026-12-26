#!/usr/bin/env python3
"""Reproducible benchmark comparing `unsetsox` against `soundfile` and `librosa`.

Measures median wall-clock latency (ms) and peak Python heap allocation (`tracemalloc`, MiB)
across common AI/speech/audio workloads:
  1. Full decode (48 kHz stereo WAV -> float32 NumPy array)
  2. Whisper-style prep (48 kHz stereo -> 16 kHz mono float32)
  3. Mid-file slice load (5.0 s from the middle of a long WAV -> 16 kHz mono)
  4. Silence segmentation (30 s multi-utterance WAV)
  5. Multi-threaded scaling (4 threads in ThreadPoolExecutor — verifies GIL release)

Usage:
    python scripts/bench_python_ai.py
    python scripts/bench_python_ai.py --repeats 5 --long-secs 300 --json bench.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import unsetsox

try:
    import soundfile as sf  # type: ignore[import-untyped]
except ImportError:
    sf = None

try:
    import librosa  # type: ignore[import-untyped]
except ImportError:
    librosa = None

try:
    import pedalboard.io as pb_io  # type: ignore[import-untyped]
except ImportError:
    pb_io = None

try:
    from torchcodec.decoders import AudioDecoder as TorchCodecAudioDecoder  # type: ignore[import-untyped]
except ImportError:
    TorchCodecAudioDecoder = None


def _write_segmented_wav(path: Path, sr: int = 48_000, channels: int = 2, total_secs: float = 30.0) -> None:
    """Synthesizes deterministic speech-like bursts separated by 0.5 s silence gaps."""
    total_frames = int(round(sr * total_secs))
    t = np.arange(total_frames, dtype=np.float64) / sr
    # Multi-harmonic tone modulated into 2.0 s active bursts + 0.5 s silence (2.5 s cycle)
    cycle = np.mod(t, 2.5)
    active = (cycle >= 0.25) & (cycle < 2.25)
    sig = (
        0.35 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 880.0 * t)
    ) * active
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)

    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _write_long_wav(path: Path, sr: int = 48_000, channels: int = 2, total_secs: float = 300.0) -> None:
    """Writes a large WAV quickly by repeating a 5-second PCM block."""
    block_secs = 5.0
    block_frames = int(round(sr * block_secs))
    t = np.arange(block_frames, dtype=np.float64) / sr
    sig = 0.4 * np.sin(2.0 * math.pi * 440.0 * t)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    block_bytes = pcm.tobytes()

    repeats = max(1, int(round(total_secs / block_secs)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        for _ in range(repeats):
            w.writeframes(block_bytes)


def _measure(fn: Callable[[], Any], repeats: int) -> dict[str, float]:
    """Runs 1 warmup + `repeats` timed iterations and captures peak Python heap (MiB)."""
    _ = fn()
    gc.collect()

    times_ms: list[float] = []
    peak_mib = 0.0
    for i in range(repeats):
        if i == 0:
            tracemalloc.start()
        t0 = time.perf_counter()
        _ = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i == 0:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mib = peak_bytes / (1024.0 * 1024.0)
        times_ms.append(dt_ms)

    return {
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "peak_py_mib": peak_mib,
    }


def _fmt_ratio(base_ms: Optional[float], other_ms: Optional[float]) -> str:
    if base_ms is None or other_ms is None or base_ms <= 0.0:
        return "—"
    return f"{other_ms / base_ms:.2f}x"


def run_benchmarks(repeats: int, long_secs: float, threads: int, keep_fixtures: bool) -> dict[str, Any]:
    tmp_ctx = tempfile.TemporaryDirectory(prefix="unsetsox_bench_")
    tmp_dir = Path(tmp_ctx.name)
    if keep_fixtures:
        tmp_dir = Path(tempfile.mkdtemp(prefix="unsetsox_bench_"))
        tmp_ctx.cleanup()

    try:
        clip_path = tmp_dir / "clip_30s_48k_stereo.wav"
        clip_flac = tmp_dir / "clip_30s_48k_stereo.flac"
        long_path = tmp_dir / f"long_{int(long_secs)}s_48k_stereo.wav"

        print(f"Generating fixtures in {tmp_dir} ...", file=sys.stderr)
        _write_segmented_wav(clip_path, sr=48_000, channels=2, total_secs=30.0)
        unsetsox.convert(str(clip_path), str(clip_flac))
        _write_long_wav(long_path, sr=48_000, channels=2, total_secs=long_secs)

        long_mb = long_path.stat().st_size / (1024.0 * 1024.0)
        mid_offset = long_secs / 2.0
        results: list[dict[str, Any]] = []

        def _pb_read(p: Path) -> Any:
            with pb_io.AudioFile(str(p)) as f:
                return f.read(f.frames)

        def _tc_read(p: Path) -> Any:
            dec = TorchCodecAudioDecoder(str(p))
            return dec.get_all_samples().data

        # 1. Full Load WAV (48 kHz stereo -> float32)
        row1: dict[str, Any] = {"task": "Full load WAV (30s 48k stereo -> f32)"}
        row1["unsetsox"] = _measure(lambda: unsetsox.load(str(clip_path), dtype="float32"), repeats)
        if sf is not None:
            row1["soundfile"] = _measure(lambda: sf.read(str(clip_path), dtype="float32"), repeats)
        if librosa is not None:
            row1["librosa"] = _measure(lambda: librosa.load(str(clip_path), sr=None, mono=False), repeats)
        if pb_io is not None:
            row1["pedalboard"] = _measure(lambda: _pb_read(clip_path), repeats)
        if TorchCodecAudioDecoder is not None:
            row1["torchcodec"] = _measure(lambda: _tc_read(clip_path), repeats)
        results.append(row1)

        # 1b. Full Load FLAC (compressed 30s 48 kHz stereo -> float32)
        row1b: dict[str, Any] = {"task": "Full load FLAC (30s 48k stereo -> f32)"}
        row1b["unsetsox"] = _measure(lambda: unsetsox.load(str(clip_flac), dtype="float32"), repeats)
        if sf is not None:
            row1b["soundfile"] = _measure(lambda: sf.read(str(clip_flac), dtype="float32"), repeats)
        if librosa is not None:
            row1b["librosa"] = _measure(lambda: librosa.load(str(clip_flac), sr=None, mono=False), repeats)
        if pb_io is not None:
            row1b["pedalboard"] = _measure(lambda: _pb_read(clip_flac), repeats)
        if TorchCodecAudioDecoder is not None:
            row1b["torchcodec"] = _measure(lambda: _tc_read(clip_flac), repeats)
        results.append(row1b)

        # 2. Whisper Prep (48 kHz stereo -> 16 kHz mono f32)
        row2: dict[str, Any] = {"task": "Whisper prep (30s 48k stereo -> 16k mono)"}
        row2["unsetsox"] = _measure(
            lambda: unsetsox.load(str(clip_path), sr=16_000, mono=True, dtype="float32"), repeats
        )
        if pb_io is not None:
            def _pb_whisper(p: Path) -> Any:
                with pb_io.AudioFile(str(p)).resampled_to(16_000) as f:
                    arr = f.read(f.frames)
                    return arr.mean(axis=0)
            row2["pedalboard"] = _measure(lambda: _pb_whisper(clip_path), repeats)
        if librosa is not None:
            row2["librosa"] = _measure(
                lambda: librosa.load(str(clip_path), sr=16_000, mono=True), repeats
            )
        results.append(row2)

        # 3. O(1) Mid-File Slice (5s from middle of long WAV)
        row3: dict[str, Any] = {
            "task": f"Slice 5s @ {mid_offset:.0f}s ({long_mb:.0f} MiB WAV -> 16k mono)"
        }
        row3["unsetsox"] = _measure(
            lambda: unsetsox.load(
                str(long_path), sr=16_000, mono=True, offset=mid_offset, duration=5.0, dtype="float32"
            ),
            repeats,
        )
        if sf is not None:
            start_frame = int(round(mid_offset * 48_000))
            n_frames = int(round(5.0 * 48_000))
            row3["soundfile (no resample)"] = _measure(
                lambda: sf.read(str(long_path), start=start_frame, frames=n_frames, dtype="float32"),
                repeats,
            )
        if pb_io is not None:
            def _pb_slice() -> Any:
                with pb_io.AudioFile(str(long_path)).resampled_to(16_000) as f:
                    f.seek(int(round(mid_offset * 16_000)))
                    return f.read(int(round(5.0 * 16_000))).mean(axis=0)
            row3["pedalboard"] = _measure(_pb_slice, repeats)
        if librosa is not None:
            row3["librosa"] = _measure(
                lambda: librosa.load(
                    str(long_path), sr=16_000, mono=True, offset=mid_offset, duration=5.0
                ),
                repeats,
            )
        results.append(row3)

        # 4. Silence Segmentation (30s multi-utterance clip)
        row4: dict[str, Any] = {"task": "Silence split (30s, ~12 bursts -> segments + audio)"}
        row4["unsetsox"] = _measure(
            lambda: unsetsox.split_silence(
                str(clip_path),
                threshold_db=-35.0,
                min_silence_secs=0.3,
                min_speech_secs=0.2,
                include_audio=True,
            ),
            repeats,
        )
        if librosa is not None:
            def _librosa_e2e_split() -> list[Any]:
                y, _ = librosa.load(str(clip_path), sr=None, mono=True)
                intervals = librosa.effects.split(y, top_db=35)
                return [y[s:e] for s, e in intervals]

            row4["librosa (load+split)"] = _measure(_librosa_e2e_split, repeats)
        results.append(row4)

        # 5. Native Rust Parallel Batch Loader (16 x 30s WAV -> 16k mono Whisper prep)
        batch_paths = [str(clip_path)] * 16
        row5: dict[str, Any] = {"task": "Batch Whisper prep (16 x 30s -> 16k mono)"}
        row5["unsetsox"] = _measure(
            lambda: unsetsox.load_batch(batch_paths, sr=16_000, mono=True, dtype="float32"),
            max(2, repeats // 2),
        )
        if pb_io is not None:
            def _pb_batch() -> list[Any]:
                out = []
                for p in batch_paths:
                    with pb_io.AudioFile(p).resampled_to(16_000) as f:
                        out.append(f.read(f.frames).mean(axis=0))
                return out
            row5["pedalboard"] = _measure(_pb_batch, max(2, repeats // 2))
        if librosa is not None:
            row5["librosa"] = _measure(
                lambda: [librosa.load(p, sr=16_000, mono=True) for p in batch_paths],
                max(2, repeats // 2),
            )
        results.append(row5)

        # 6. End-to-End File -> Whisper Log-Mel Spectrogram (30s 48k stereo -> [80, 3001] f32)
        row6: dict[str, Any] = {"task": "E2E Whisper Log-Mel (30s WAV -> [80, 3001])"}
        row6["unsetsox"] = _measure(
            lambda: unsetsox.mel_spectrogram(
                str(clip_path),
                sr=16_000,
                n_fft=400,
                hop_length=160,
                n_mels=80,
                log_mel=True,
                top_db=80.0,
            ),
            repeats,
        )
        if librosa is not None:
            def _librosa_e2e_mel() -> Any:
                y, _ = librosa.load(str(clip_path), sr=16_000, mono=True)
                s = librosa.feature.melspectrogram(
                    y=y, sr=16_000, n_fft=400, hop_length=160, n_mels=80
                )
                return librosa.power_to_db(s, top_db=80.0)

            row6["librosa"] = _measure(_librosa_e2e_mel, repeats)
        results.append(row6)

        # 7. Pure Mel Spectrogram from in-memory 30s 16k array
        y16_ref, _ = unsetsox.load(str(clip_path), sr=16_000, mono=True, dtype="float32")
        row7: dict[str, Any] = {"task": "Mel spectrogram array (30s 16k -> [80, 3001])"}
        row7["unsetsox"] = _measure(
            lambda: unsetsox.mel_spectrogram_array(
                y16_ref, 16_000, n_fft=400, hop_length=160, n_mels=80
            ),
            repeats,
        )
        if librosa is not None:
            row7["librosa"] = _measure(
                lambda: librosa.feature.melspectrogram(
                    y=y16_ref, sr=16_000, n_fft=400, hop_length=160, n_mels=80
                ),
                repeats,
            )
        results.append(row7)

        # 8. Padded Batch Loader (16 x 30s WAV -> padded [16, 480000] f32 + lengths)
        row8: dict[str, Any] = {"task": "Padded batch Whisper (16 x 30s -> [16, 480000])"}
        row8["unsetsox"] = _measure(
            lambda: unsetsox.load_batch(batch_paths, sr=16_000, mono=True, pad=True, dtype="float32"),
            max(2, repeats // 2),
        )
        results.append(row8)

        # 9. STFT magnitude from in-memory 30s 16k array
        row9: dict[str, Any] = {"task": "STFT magnitude array (30s 16k, n_fft=512)"}
        row9["unsetsox"] = _measure(
            lambda: unsetsox.stft_array(y16_ref, 16_000, n_fft=512, hop_length=160, power=1.0),
            repeats,
        )
        if librosa is not None:
            row9["librosa"] = _measure(
                lambda: np.abs(librosa.stft(y16_ref, n_fft=512, hop_length=160)),
                repeats,
            )
        results.append(row9)

        # 10. MFCC from in-memory 30s 16k array
        row10: dict[str, Any] = {"task": "MFCC array (30s 16k, 20 coeffs)"}
        row10["unsetsox"] = _measure(
            lambda: unsetsox.mfcc_array(y16_ref, 16_000, n_mfcc=20, n_fft=400, hop_length=160, n_mels=80),
            repeats,
        )
        if librosa is not None:
            row10["librosa"] = _measure(
                lambda: librosa.feature.mfcc(y=y16_ref, sr=16_000, n_mfcc=20, n_fft=400, hop_length=160, n_mels=80),
                repeats,
            )
        results.append(row10)

        # 11. Constant-memory streaming over long WAV (65536-frame chunks -> 16k mono)
        def _stream_long() -> int:
            total = 0
            with unsetsox.iter_chunks(str(long_path), chunk_frames=65536, sr=16_000, mono=True) as r:
                for ch, _ in r:
                    total += ch.shape[0]
            return total

        row11: dict[str, Any] = {
            "task": f"Stream chunks ({long_mb:.0f} MiB WAV -> 16k mono, 65k-frame chunks)"
        }
        row11["unsetsox"] = _measure(_stream_long, max(2, repeats // 2))
        results.append(row11)

        # 12. Multi-threaded GIL-release scaling + Audio Quality SNR check
        n_jobs = threads * 2

        def _serial_batch() -> None:
            for _ in range(n_jobs):
                unsetsox.load(str(clip_path), sr=16_000, mono=True)

        def _threaded_batch() -> None:
            with ThreadPoolExecutor(max_workers=threads) as ex:
                futs = [
                    ex.submit(unsetsox.load, str(clip_path), 16_000, True)
                    for _ in range(n_jobs)
                ]
                for f in futs:
                    f.result()

        serial_m = _measure(_serial_batch, max(2, repeats // 2))
        threaded_m = _measure(_threaded_batch, max(2, repeats // 2))
        scaling: dict[str, Any] = {
            "threads": threads,
            "jobs": n_jobs,
            "serial_median_ms": serial_m["median_ms"],
            "threaded_median_ms": threaded_m["median_ms"],
            "speedup": serial_m["median_ms"] / threaded_m["median_ms"]
            if threaded_m["median_ms"] > 0
            else 0.0,
        }

        if librosa is not None:
            y_u, _ = unsetsox.load(str(clip_path), sr=16_000, mono=True, dtype="float32")
            y_l, _ = librosa.load(str(clip_path), sr=16_000, mono=True)
            n = min(len(y_u), len(y_l))
            # Skip tiny edge transient (64 samples) when measuring steady-state SNR.
            u_mid = y_u[64 : n - 64].astype(np.float64)
            l_mid = y_l[64 : n - 64].astype(np.float64)
            sig_pow = float(np.mean(l_mid * l_mid))
            err_pow = float(np.mean((u_mid - l_mid) ** 2))
            snr_db = 10.0 * math.log10(sig_pow / err_pow) if err_pow > 0 else float("inf")
            corr = float(np.corrcoef(u_mid, l_mid)[0, 1])
            scaling["resample_snr_vs_librosa_db"] = round(snr_db, 2)
            scaling["resample_corr_vs_librosa"] = round(corr, 6)

            m_u = unsetsox.mel_spectrogram_array(
                y16_ref, 16_000, n_fft=400, hop_length=160, n_mels=80
            )
            m_l = librosa.feature.melspectrogram(
                y=y16_ref, sr=16_000, n_fft=400, hop_length=160, n_mels=80
            )
            mel_corr = float(np.corrcoef(m_u.ravel(), m_l.ravel())[0, 1])
            mel_max_rel = float(
                np.max(np.abs(m_u - m_l)) / max(float(np.max(np.abs(m_l))), 1e-12)
            )
            scaling["mel_corr_vs_librosa"] = round(mel_corr, 6)
            scaling["mel_max_rel_err"] = mel_max_rel

        # 8. Cold-start import latency (fresh Python subprocesses)
        def _measure_import(mod: str) -> float:
            samples_ms: list[float] = []
            for _ in range(max(3, repeats)):
                t0 = time.perf_counter()
                subprocess.run(
                    [sys.executable, "-c", f"import {mod}"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
            return round(statistics.median(samples_ms), 1)

        cold_start: dict[str, float] = {"unsetsox_ms": _measure_import("unsetsox")}
        if sf is not None:
            cold_start["soundfile_ms"] = _measure_import("soundfile")
        if pb_io is not None:
            cold_start["pedalboard_ms"] = _measure_import("pedalboard")
        if librosa is not None:
            cold_start["librosa_ms"] = _measure_import("librosa")
        scaling["cold_start"] = cold_start

        pb_mod = sys.modules.get("pedalboard")
        env_info = {
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count": os.cpu_count(),
            "numpy": getattr(np, "__version__", "unknown"),
            "soundfile": getattr(sf, "__version__", None) if sf is not None else None,
            "pedalboard": getattr(pb_mod, "__version__", None) if pb_mod is not None else None,
            "librosa": getattr(librosa, "__version__", None) if librosa is not None else None,
            "repeats": repeats,
            "long_wav_secs": long_secs,
            "long_wav_mib": round(long_mb, 1),
        }

        return {"env": env_info, "benchmarks": results, "gil_scaling": scaling}
    finally:
        if not keep_fixtures:
            tmp_ctx.cleanup()


def _print_markdown(report: dict[str, Any]) -> None:
    env = report["env"]
    print(f"### Environment")
    print(
        f"- Python {env['python']} | {env['os']} | {env['cpu_count']} logical CPUs | "
        f"numpy {env['numpy']} | soundfile {env['soundfile'] or 'not installed'} | "
        f"pedalboard {env.get('pedalboard') or 'not installed'} | "
        f"librosa {env['librosa'] or 'not installed'} | repeats={env['repeats']}"
    )
    print()
    print("| Task | unsetsox (ms / MiB) | pedalboard (ms / MiB) | soundfile (ms / MiB) | librosa (ms / MiB) | vs pedalboard |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")

    for row in report["benchmarks"]:
        u = row["unsetsox"]
        u_str = f"{u['median_ms']:.1f} ms / {u['peak_py_mib']:.1f} MiB"

        pb_entry = row.get("pedalboard")
        pb_str = (
            f"{pb_entry['median_ms']:.1f} ms / {pb_entry['peak_py_mib']:.1f} MiB"
            if pb_entry
            else "—"
        )

        sf_entry = row.get("soundfile") or row.get("soundfile (no resample)")
        sf_str = (
            f"{sf_entry['median_ms']:.1f} ms / {sf_entry['peak_py_mib']:.1f} MiB"
            if sf_entry
            else "—"
        )

        lib_entry = row.get("librosa") or row.get("librosa (load+split)")
        lib_str = (
            f"{lib_entry['median_ms']:.1f} ms / {lib_entry['peak_py_mib']:.1f} MiB"
            if lib_entry
            else "—"
        )
        vs_pb = _fmt_ratio(u["median_ms"], pb_entry["median_ms"] if pb_entry else None)
        print(f"| {row['task']} | {u_str} | {pb_str} | {sf_str} | {lib_str} | {vs_pb} |")

    g = report["gil_scaling"]
    print()
    print(
        f"**GIL-release scaling** ({g['jobs']} x Whisper-prep jobs, {g['threads']} threads): "
        f"1 thread = `{g['serial_median_ms']:.1f} ms` vs {g['threads']} threads = "
        f"`{g['threaded_median_ms']:.1f} ms` (**{g['speedup']:.2f}x**)"
    )
    if "resample_snr_vs_librosa_db" in g:
        print(
            f"**Resample fidelity vs librosa (`soxr_hq`)**: "
            f"SNR = `{g['resample_snr_vs_librosa_db']:.2f} dB`, "
            f"Pearson r = `{g['resample_corr_vs_librosa']:.6f}`"
        )
    if "mel_corr_vs_librosa" in g:
        print(
            f"**Mel spectrogram fidelity vs librosa**: "
            f"Pearson r = `{g['mel_corr_vs_librosa']:.6f}`, "
            f"max rel err = `{g['mel_max_rel_err']:.2e}`"
        )
    if "cold_start" in g:
        cs = g["cold_start"]
        parts = [f"unsetsox = `{cs['unsetsox_ms']:.1f} ms`"]
        if "pedalboard_ms" in cs:
            ratio = cs["pedalboard_ms"] / cs["unsetsox_ms"] if cs["unsetsox_ms"] > 0 else 0.0
            parts.append(f"pedalboard = `{cs['pedalboard_ms']:.1f} ms` (**{ratio:.1f}x faster**)")
        if "soundfile_ms" in cs:
            parts.append(f"soundfile = `{cs['soundfile_ms']:.1f} ms`")
        if "librosa_ms" in cs:
            ratio = cs["librosa_ms"] / cs["unsetsox_ms"] if cs["unsetsox_ms"] > 0 else 0.0
            parts.append(f"librosa = `{cs['librosa_ms']:.1f} ms` (**{ratio:.1f}x faster**)")
        print("**Cold-start `import` latency**: " + " | ".join(parts))

    if sf is None or librosa is None:
        missing = [name for name, mod in [("soundfile", sf), ("librosa", librosa)] if mod is None]
        print()
        print(f"> Tip: install optional baselines with `pip install {' '.join(missing)}` to populate all columns.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark unsetsox vs soundfile and librosa.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed iterations per task (default: 5)")
    parser.add_argument("--long-secs", type=float, default=300.0, help="Duration of long WAV fixture in seconds (default: 300)")
    parser.add_argument("--threads", type=int, default=4, help="Worker threads for GIL scaling test (default: 4)")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to save structured JSON results")
    parser.add_argument("--keep-fixtures", action="store_true", help="Keep generated WAV fixtures on disk")
    args = parser.parse_args()

    # Touch struct to ensure standard library availability is obvious for static checkers
    _ = struct.calcsize("<h")

    report = run_benchmarks(
        repeats=max(1, args.repeats),
        long_secs=max(30.0, args.long_secs),
        threads=max(2, args.threads),
        keep_fixtures=args.keep_fixtures,
    )
    _print_markdown(report)

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
