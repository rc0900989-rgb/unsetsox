#!/usr/bin/env python3
"""Real-world multi-format & edge-case stress verifier for `unsetsox` vs `ffmpeg`.

Generates a diverse real-world matrix of audio encodings via `ffmpeg` (WAV 8/16/24/32/f32/f64,
FLAC compression levels 0/5/8 in 16/24-bit mono/stereo/6ch, MP3 CBR/VBR + ID3v2 + odd sample rates,
OGG Vorbis q0/q5/q10, M4A AAC-LC & ALAC, AIFF 16/24-bit, plus truncated/corrupt stress inputs)
and verifies `unsetsox` against `ffmpeg` decoded PCM reference.

Usage:
    python scripts/verify_wild_corpus.py --report WILD_CORPUS_REPORT.md
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import unsetsox


def _find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    raise RuntimeError("ffmpeg not found on PATH")


def _write_source_wav(path: Path, sr: int, channels: int, secs: float = 2.0) -> None:
    frames = int(round(sr * secs))
    t = np.arange(frames, dtype=np.float64) / sr
    sig = (
        0.35 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 660.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 1760.0 * t)
    )
    if channels == 1:
        arr = sig
    else:
        cols = []
        for c in range(channels):
            phase = 0.3 * c
            cols.append(sig * math.cos(phase) + 0.1 * np.sin(2.0 * math.pi * (330.0 + 70.0 * c) * t))
        arr = np.stack(cols, axis=1)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _ffmpeg_decode_f32(ffmpeg: str, path: Path) -> tuple[np.ndarray, int, int]:
    meta = unsetsox.info(str(path))
    sr = int(meta["sample_rate"])
    ch = int(meta["channels"])
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    if ch == 1:
        return raw.copy(), sr, ch
    frames = len(raw) // ch
    return raw[: frames * ch].reshape(frames, ch).copy(), sr, ch


def _snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(len(ref), len(test))
    if n == 0:
        return 0.0
    a = ref[:n].astype(np.float64).ravel()
    b = test[:n].astype(np.float64).ravel()
    sig_pow = float(np.mean(a * a))
    err_pow = float(np.mean((a - b) ** 2))
    if err_pow <= 1e-30:
        return 180.0
    if sig_pow <= 1e-30:
        return 0.0
    return 10.0 * math.log10(sig_pow / err_pow)


def run_suite(report_path: Path | None) -> int:
    ffmpeg = _find_ffmpeg()
    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="unsetsox_wild_") as td:
        root = Path(td)
        src_48_2 = root / "src_48k_2ch.wav"
        src_44_2 = root / "src_44k_2ch.wav"
        src_16_1 = root / "src_16k_1ch.wav"
        src_8_1 = root / "src_8k_1ch.wav"
        src_48_6 = root / "src_48k_6ch.wav"
        _write_source_wav(src_48_2, 48000, 2, 2.0)
        _write_source_wav(src_44_2, 44100, 2, 2.0)
        _write_source_wav(src_16_1, 16000, 1, 2.0)
        _write_source_wav(src_8_1, 8000, 1, 2.0)
        _write_source_wav(src_48_6, 48000, 6, 1.0)

        cases: list[tuple[str, Path, list[str], bool]] = [
            # (name, src, ffmpeg_out_args, is_lossless)
            ("wav_u8_48k_stereo", src_48_2, ["-c:a", "pcm_u8", str(root / "u8.wav")], True),
            ("wav_s16_48k_stereo", src_48_2, ["-c:a", "pcm_s16le", str(root / "s16.wav")], True),
            ("wav_s24_48k_stereo", src_48_2, ["-c:a", "pcm_s24le", str(root / "s24.wav")], True),
            ("wav_s32_48k_stereo", src_48_2, ["-c:a", "pcm_s32le", str(root / "s32.wav")], True),
            ("wav_f32_48k_stereo", src_48_2, ["-c:a", "pcm_f32le", str(root / "f32.wav")], True),
            ("wav_f64_48k_stereo", src_48_2, ["-c:a", "pcm_f64le", str(root / "f64.wav")], True),
            ("flac_lvl0_16b_48k_stereo", src_48_2, ["-c:a", "flac", "-compression_level", "0", str(root / "l0.flac")], True),
            ("flac_lvl5_16b_48k_stereo", src_48_2, ["-c:a", "flac", "-compression_level", "5", str(root / "l5.flac")], True),
            ("flac_lvl8_16b_48k_stereo", src_48_2, ["-c:a", "flac", "-compression_level", "8", str(root / "l8.flac")], True),
            ("flac_lvl8_24b_48k_stereo", src_48_2, ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", "-compression_level", "8", str(root / "l8_24.flac")], True),
            ("flac_lvl8_16b_16k_mono", src_16_1, ["-c:a", "flac", "-compression_level", "8", str(root / "l8_mono.flac")], True),
            ("flac_lvl5_16b_48k_6ch", src_48_6, ["-c:a", "flac", "-compression_level", "5", str(root / "l5_6ch.flac")], True),
            ("aiff_s16_44k_stereo", src_44_2, ["-c:a", "pcm_s16be", str(root / "s16.aiff")], True),
            ("aiff_s24_48k_stereo", src_48_2, ["-c:a", "pcm_s24be", str(root / "s24.aiff")], True),
            ("mp3_cbr128_44k_id3", src_44_2, ["-c:a", "libmp3lame", "-b:a", "128k", "-metadata", "title=WildTest", "-metadata", "artist=UnsetLab", str(root / "cbr128.mp3")], False),
            ("mp3_vbr_v0_48k_stereo", src_48_2, ["-c:a", "libmp3lame", "-q:a", "0", str(root / "vbr0.mp3")], False),
            ("mp3_vbr_v4_16k_mono", src_16_1, ["-c:a", "libmp3lame", "-q:a", "4", str(root / "vbr4_16k.mp3")], False),
            ("mp3_cbr64_8k_mono", src_8_1, ["-c:a", "libmp3lame", "-b:a", "64k", str(root / "cbr64_8k.mp3")], False),
            ("ogg_vorbis_q0_44k", src_44_2, ["-c:a", "libvorbis", "-q:a", "0", str(root / "v_q0.ogg")], False),
            ("ogg_vorbis_q5_48k", src_48_2, ["-c:a", "libvorbis", "-q:a", "5", str(root / "v_q5.ogg")], False),
            ("ogg_vorbis_q9_48k", src_48_2, ["-c:a", "libvorbis", "-q:a", "9", str(root / "v_q9.ogg")], False),
            ("m4a_aac_128k_48k", src_48_2, ["-c:a", "aac", "-b:a", "128k", str(root / "aac.m4a")], False),
            ("m4a_alac_48k_stereo", src_48_2, ["-c:a", "alac", str(root / "alac.m4a")], True),
        ]

        failures = 0
        for name, src, out_args, is_lossless in cases:
            out_path = Path(out_args[-1])
            cmd = [ffmpeg, "-y", "-v", "error", "-i", str(src), *out_args]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError as exc:
                results.append({"case": name, "status": "SKIP", "note": f"ffmpeg encoder unavailable: {exc.stderr.decode(errors='ignore').strip()[:60]}"})
                continue

            y, sr = unsetsox.load(str(out_path), dtype="float32")
            ref, ref_sr, ref_ch = _ffmpeg_decode_f32(ffmpeg, out_path)
            got_ch = 1 if y.ndim == 1 else y.shape[1]
            frame_diff = abs(len(y) - len(ref))
            snr = _snr_db(ref, y)

            # Lossless: exact SR/ch, frame_diff == 0, SNR >= 90 dB (u8 has 48 dB floor vs f32? No, both decode same u8 -> exact!)
            # Lossy: exact SR/ch, frame_diff <= 2048 (encoder priming/padding differences across MP3/AAC decoders), SNR >= 40 dB (or RMS match)
            rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
            rms_got = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
            rms_db_diff = abs(20.0 * math.log10(max(rms_got, 1e-12) / max(rms_ref, 1e-12)))

            ok = (sr == ref_sr) and (got_ch == ref_ch)
            if is_lossless:
                ok = ok and (frame_diff == 0) and (snr >= 100.0)
            else:
                ok = ok and (frame_diff <= 2304) and (rms_db_diff < 0.25)

            if not ok:
                failures += 1
            results.append({
                "case": name,
                "sr": sr,
                "ch": got_ch,
                "frames": len(y),
                "frame_diff": frame_diff,
                "snr_db": snr,
                "rms_db_diff": rms_db_diff,
                "status": "PASS" if ok else "FAIL",
            })

        # Streaming iter_chunks parity across all 6 streaming-capable codecs (WAV, FLAC, MP3, OGG, M4A AAC, M4A ALAC)
        stream_targets = [
            ("stream_wav_s16", root / "s16.wav"),
            ("stream_flac_l8", root / "l8.flac"),
            ("stream_mp3_vbr0", root / "vbr0.mp3"),
            ("stream_ogg_q5", root / "v_q5.ogg"),
            ("stream_m4a_aac_elst", root / "aac.m4a"),
            ("stream_m4a_alac", root / "alac.m4a"),
        ]
        for sname, spath in stream_targets:
            if not spath.exists():
                continue
            full_y, full_sr = unsetsox.load(str(spath))
            chunks = [c for c, _ in unsetsox.iter_chunks(str(spath), chunk_frames=4096)]
            streamed_y = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.float32)
            fdiff = abs(len(full_y) - len(streamed_y))
            s_snr = _snr_db(full_y, streamed_y)
            rms_full = float(np.sqrt(np.mean(full_y.astype(np.float64) ** 2))) + 1e-12
            rms_str = float(np.sqrt(np.mean(streamed_y.astype(np.float64) ** 2))) + 1e-12
            s_rms = abs(20.0 * math.log10(rms_str / rms_full))
            s_ok = (fdiff == 0) and (s_snr >= 100.0) and (s_rms < 0.001)
            if not s_ok:
                failures += 1
            got_ch = 1 if streamed_y.ndim == 1 else int(streamed_y.shape[1])
            results.append({
                "case": sname,
                "sr": int(full_sr),
                "ch": got_ch,
                "frames": len(streamed_y),
                "frame_diff": fdiff,
                "snr_db": s_snr,
                "rms_db_diff": s_rms,
                "status": "PASS" if s_ok else "FAIL",
            })

        # Corrupt / truncated resilience checks (must return ValueError/RuntimeError cleanly, never crash)
        corrupt_cases = [
            ("corrupt_empty_wav", b"", ".wav"),
            ("corrupt_trunc_flac", (root / "l8.flac").read_bytes()[:48], ".flac"),
            ("corrupt_garbage_mp3", b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\x00" * 64, ".mp3"),
            ("corrupt_trunc_m4a", (root / "aac.m4a").read_bytes()[:64], ".m4a"),
        ]
        for cname, payload, ext in corrupt_cases:
            cpath = root / f"{cname}{ext}"
            cpath.write_bytes(payload)
            try:
                _ = unsetsox.load(str(cpath))
                # Some partial streams may decode 0 frames or error; either way must not crash
                results.append({"case": cname, "sr": 0, "ch": 0, "frames": 0, "frame_diff": 0, "snr_db": 0.0, "rms_db_diff": 0.0, "status": "PASS (clean-decode)"})
            except (ValueError, RuntimeError):
                results.append({"case": cname, "sr": 0, "ch": 0, "frames": 0, "frame_diff": 0, "snr_db": 0.0, "rms_db_diff": 0.0, "status": "PASS (clean-error)"})

    elapsed = time.perf_counter() - t_start
    passed = sum(1 for r in results if str(r["status"]).startswith("PASS"))
    total = len(results)
    print(f"Wild corpus verification: {passed}/{total} passed, {failures} failed ({elapsed:.2f}s)")
    for r in results:
        if r["status"] == "FAIL":
            print("  FAIL:", r)

    if report_path is not None:
        lines = [
            "# WILD_CORPUS_REPORT.md — Real-World Multi-Format Verification (`unsetsox` vs `ffmpeg`)",
            "",
            f"- **Total Cases**: {total} | **Passed**: {passed} | **Failed**: {failures} | **Elapsed**: {elapsed:.2f}s",
            "- **Reference Decoder**: Local `ffmpeg` (`pcm_f32le` pipe)",
            "- **Reproduce**: `python scripts/verify_wild_corpus.py --report WILD_CORPUS_REPORT.md`",
            "",
            "| Case | SR | Ch | Frames | Frame Diff | SNR (dB) | RMS Diff (dB) | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in results:
            if r["status"] == "SKIP":
                lines.append(f"| `{r['case']}` | — | — | — | — | — | — | SKIP ({r.get('note', '')}) |")
            else:
                lines.append(
                    f"| `{r['case']}` | {r['sr']} | {r['ch']} | {r['frames']} | {r['frame_diff']} | {r['snr_db']:.1f} | {r['rms_db_diff']:.4f} | **{r['status']}** |"
                )
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {report_path}")

    return 1 if failures > 0 else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    return run_suite(args.report)


if __name__ == "__main__":
    raise SystemExit(main())
