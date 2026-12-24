import io
import math
import struct
import wave
from pathlib import Path

import pytest
import unsetsox


def _make_sine_wav_bytes(
    sr: int = 48000,
    channels: int = 2,
    secs: float = 1.5,
    freq: float = 1000.0,
    rms_db: float = -23.0,
) -> bytes:
    rms_amp = 10.0 ** (rms_db / 20.0)
    peak = min(0.9999, rms_amp * math.sqrt(2.0))
    n = int(sr * secs)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(round(peak * math.sin(2.0 * math.pi * freq * i / sr) * 32767.0))
            for _ in range(channels):
                frames.extend(struct.pack("<h", v))
        w.writeframes(bytes(frames))
    return buf.getvalue()


def _write_sine_wav(
    path: Path,
    sr: int = 48000,
    channels: int = 2,
    secs: float = 1.5,
    freq: float = 1000.0,
    rms_db: float = -23.0,
) -> None:
    path.write_bytes(_make_sine_wav_bytes(sr=sr, channels=channels, secs=secs, freq=freq, rms_db=rms_db))


def test_info_returns_metadata_dict(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    _write_sine_wav(wav_path, sr=48000, channels=2, secs=1.0)

    meta = unsetsox.info(str(wav_path))
    assert meta["format"] == "wav"
    assert meta["sample_rate"] == 48000
    assert meta["channels"] == 2
    assert meta["bits_per_sample"] == 16
    assert meta["samples"] == 48000
    assert abs(meta["duration_secs"] - 1.0) < 1e-6
    assert abs(meta["bitrate"] - 48000 * 2 * 16) < 1000

    with pytest.raises((ValueError, RuntimeError)):
        unsetsox.info(str(tmp_path / "missing.wav"))


def test_convert_wav_to_flac_and_spectrogram(tmp_path: Path) -> None:
    in_wav = tmp_path / "in.wav"
    out_flac = tmp_path / "out.flac"
    out_png = tmp_path / "spec.png"
    _write_sine_wav(in_wav, sr=48000, channels=2, secs=0.5, freq=4000.0, rms_db=-12.0)

    res = unsetsox.convert(
        str(in_wav),
        str(out_flac),
        effects=[["gain", "-3"], ["highpass", "120"], ["dither", "-p", "16"]],
    )
    assert out_flac.exists()
    assert res["sample_rate"] == 48000
    assert res["channels"] == 2
    flac_meta = unsetsox.info(str(out_flac))
    assert flac_meta["format"] == "flac"
    assert flac_meta["samples"] == 24000

    # Render spectrogram PNG via null output ("-n")
    unsetsox.convert(
        str(in_wav),
        "-n",
        effects=[["spectrogram", "-o", str(out_png), "-x", "128", "-y", "129"]],
    )
    png_bytes = out_png.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_bytes[-8:-4] == b"IEND"


def test_loudnorm_measure_and_normalize(tmp_path: Path) -> None:
    in_wav = tmp_path / "sine_m23_mono.wav"
    out_wav = tmp_path / "norm_m14_mono.wav"
    _write_sine_wav(in_wav, sr=48000, channels=1, secs=2.0, freq=1000.0, rms_db=-23.0)

    # ITU-R BS.1770-4 reference: 1 kHz mono -23 dBFS RMS sine measures -23.0 +/- 0.1 LUFS
    m = unsetsox.loudnorm(str(in_wav))
    assert abs(m["input_lufs"] - (-23.0)) < 0.15
    assert m["input_true_peak_linear"] > 0.0

    # Normalize to -14.0 LUFS with -1.0 dBTP cap
    res = unsetsox.loudnorm(
        str(in_wav),
        output_path=str(out_wav),
        target_lufs=-14.0,
        max_tp_dbtp=-1.0,
    )
    assert out_wav.exists()
    assert abs(res["output_lufs"] - (-14.0)) < 0.15
    assert res["output_true_peak_dbtp"] <= -0.95


def test_info_bytes_and_process_bytes() -> None:
    raw_wav = _make_sine_wav_bytes(sr=48000, channels=2, secs=0.5, freq=440.0, rms_db=-12.0)

    meta = unsetsox.info_bytes(raw_wav)
    assert meta["format"] == "wav"
    assert meta["sample_rate"] == 48000
    assert meta["channels"] == 2
    assert meta["samples"] == 24000

    # Zero-temp-file in-memory processing with flat token list -> FLAC bytes
    out_flac = unsetsox.process_bytes(
        raw_wav,
        effects=["vol", "0.5", "reverse"],
        out_format="flac",
    )
    assert isinstance(out_flac, bytes)
    assert out_flac[:4] == b"fLaC"
    flac_meta = unsetsox.info_bytes(out_flac)
    assert flac_meta["format"] == "flac"
    assert flac_meta["samples"] == 24000

    # Space-separated effect strings + speed/tempo/pitch
    fast_wav = unsetsox.process_bytes(raw_wav, effects=["speed 2.0"], out_format="wav")
    assert unsetsox.info_bytes(fast_wav)["samples"] == 12000

    tempo_wav = unsetsox.process_bytes(raw_wav, effects=["tempo 2.0"], out_format="wav")
    assert unsetsox.info_bytes(tempo_wav)["samples"] == 12000

    pitch_wav = unsetsox.process_bytes(raw_wav, effects=["pitch 1200"], out_format="wav")
    assert abs(unsetsox.info_bytes(pitch_wav)["samples"] - 24000) <= 4
