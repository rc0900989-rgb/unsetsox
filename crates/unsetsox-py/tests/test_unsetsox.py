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


def test_convert_accepts_flat_effect_strings(tmp_path: Path) -> None:
    in_wav = tmp_path / "in.wav"
    out_flac = tmp_path / "out.flac"
    _write_sine_wav(in_wav, sr=48000, channels=2, secs=0.25, freq=440.0, rms_db=-12.0)

    res = unsetsox.convert(
        str(in_wav),
        str(out_flac),
        effects=["rate 16000", "gain -3"],
    )
    assert out_flac.exists()
    assert res["sample_rate"] == 16000
    assert res["channels"] == 2


def test_numpy_load_slice_save_and_process_array(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")

    in_wav = tmp_path / "stereo_48k.wav"
    _write_sine_wav(in_wav, sr=48000, channels=2, secs=1.0, freq=440.0, rms_db=-12.0)

    # 1. Exact O(1) WAV slice + resample + mono downmix -> 1D float32
    y, sr = unsetsox.load(str(in_wav), sr=16000, mono=True, offset=0.25, duration=0.5)
    assert sr == 16000
    assert y.dtype == np.float32
    assert y.ndim == 1
    assert abs(y.shape[0] - 8000) <= 4

    # 2. Stereo channels_first=True (torchaudio layout)
    y_cf, sr_cf = unsetsox.load(str(in_wav), channels_first=True, offset=0.1, duration=0.2)
    assert sr_cf == 48000
    assert y_cf.shape == (2, 9600)

    # 3. load_bytes with offset/duration
    raw_bytes = in_wav.read_bytes()
    y_mem, sr_mem = unsetsox.load_bytes(raw_bytes, mono=True, offset=0.2, duration=0.3, dtype="float64")
    assert sr_mem == 48000
    assert y_mem.dtype == np.float64
    assert y_mem.shape == (14400,)

    # 4. process_array in memory (no temp files)
    y_proc, sr_proc = unsetsox.process_array(
        y_cf,
        48000,
        effects=["gain -6", "reverse"],
        target_sr=24000,
        mono=True,
        channels_first=True,
    )
    assert sr_proc == 24000
    assert y_proc.shape[0] == 1
    assert abs(y_proc.shape[1] - 4800) <= 4

    # 5. save() round-trip to FLAC
    out_flac = tmp_path / "saved.flac"
    saved = unsetsox.save(str(out_flac), y, sr, bits_per_sample=16)
    assert out_flac.exists()
    assert saved["sample_rate"] == 16000
    assert saved["channels"] == 1
    assert unsetsox.info(str(out_flac))["format"] == "flac"

    # 6. load_batch() parallel multi-file loader preserves order
    batch = unsetsox.load_batch([str(in_wav), str(out_flac)], sr=16000, mono=True, jobs=2)
    assert len(batch) == 2
    assert batch[0][1] == 16000 and batch[1][1] == 16000
    assert batch[0][0].dtype == np.float32 and batch[1][0].dtype == np.float32


def test_split_silence_file_and_array(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")

    sr = 16000
    t_tone = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_tone)).astype(np.float32)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    signal = np.concatenate([silence, tone, silence, tone, silence])

    wav_path = tmp_path / "two_utterances.wav"
    unsetsox.save(str(wav_path), signal, sr)

    seg_dir = tmp_path / "segments"
    segs = unsetsox.split_silence(
        str(wav_path),
        threshold_db=-35.0,
        min_silence_secs=0.3,
        min_speech_secs=0.2,
        keep_silence_secs=0.05,
        include_audio=True,
        out_dir=str(seg_dir),
    )
    assert len(segs) == 2
    assert abs(segs[0]["start_secs"] - 0.45) < 0.05
    assert abs(segs[0]["end_secs"] - 1.15) < 0.05
    assert isinstance(segs[0]["audio"], np.ndarray)
    assert Path(segs[0]["path"]).exists()
    assert Path(segs[1]["path"]).exists()

    arr_segs = unsetsox.split_silence_array(
        signal,
        sr,
        threshold_db=-35.0,
        min_silence_secs=0.3,
        min_speech_secs=0.2,
        keep_silence_secs=0.05,
        include_audio=True,
    )
    assert len(arr_segs) == 2
    assert arr_segs[0]["audio"].ndim == 1


def test_audit_file_and_array(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    clean = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    clipped = np.clip(1.25 * np.sin(2.0 * np.pi * 1000.0 * t), -1.0, 1.0).astype(np.float32)
    dc_biased = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.06).astype(np.float32)
    silent = np.zeros(sr // 2, dtype=np.float32)

    clean_path = tmp_path / "clean.wav"
    unsetsox.save(str(clean_path), clean, sr, bits_per_sample=24)

    rep_clean = unsetsox.audit(str(clean_path))
    assert rep_clean["passed"] is True
    assert rep_clean["issues"] == []
    assert rep_clean["clipped_samples"] == 0

    rep_clip = unsetsox.audit_array(clipped, sr)
    assert rep_clip["passed"] is False
    assert "clipped" in rep_clip["issues"]
    assert "true_peak_exceeded" in rep_clip["issues"]
    assert rep_clip["clipped_samples"] > 0

    rep_dc = unsetsox.audit_array(dc_biased, sr)
    assert "dc_offset" in rep_dc["issues"]

    rep_sil = unsetsox.audit_array(silent, sr)
    assert "silent" in rep_sil["issues"]


def test_mel_spectrogram_file_and_array(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    wav_path = tmp_path / "tone_1k.wav"
    unsetsox.save(str(wav_path), tone, sr, bits_per_sample=24)

    mel_file = unsetsox.mel_spectrogram(str(wav_path), sr=16000, n_fft=400, hop_length=160, n_mels=80, log_mel=True, top_db=80.0)
    assert mel_file.dtype == np.float32
    assert mel_file.shape == (80, 101)

    mel_arr = unsetsox.mel_spectrogram_array(tone, sr, n_fft=400, hop_length=160, n_mels=80, log_mel=True, top_db=80.0)
    assert mel_arr.shape == (80, 101)
    assert np.allclose(mel_file, mel_arr, atol=1e-2)


def test_stft_mfcc_flac_fast_path_and_streaming(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone * 0.5], axis=1)
    wav_path = tmp_path / "stereo_2s.wav"
    flac_path = tmp_path / "stereo_2s.flac"
    unsetsox.save(str(wav_path), stereo, sr, bits_per_sample=16)
    unsetsox.save(str(flac_path), stereo, sr, bits_per_sample=16)

    # FLAC fast-path decode + mono downmix + offset/duration slice matches WAV
    y_wav, sr_w = unsetsox.load(str(wav_path), mono=True, offset=0.25, duration=0.5)
    y_flac, sr_f = unsetsox.load(str(flac_path), mono=True, offset=0.25, duration=0.5)
    assert sr_w == sr_f == sr
    assert y_wav.shape == y_flac.shape == (8000,)
    assert np.allclose(y_wav, y_flac, atol=1e-4)

    # STFT file vs array + complex STFT -> ISTFT exact reconstruction
    s_file = unsetsox.stft(str(flac_path), sr=16000, n_fft=512, hop_length=160, power=1.0)
    s_arr = unsetsox.stft_array(y_flac, sr, n_fft=512, hop_length=160, power=1.0)
    assert s_file.dtype == np.float32
    assert s_file.shape == (257, 201)
    assert s_arr.shape == (257, 51)
    # 1000 Hz at sr=16000, n_fft=512 -> bin 32
    assert int(np.argmax(s_file[:, 100])) == 32

    s_cplx = unsetsox.stft_array(tone, sr, n_fft=512, hop_length=128, return_complex=True)
    assert s_cplx.dtype == np.complex64
    reconstructed = unsetsox.istft(s_cplx, hop_length=128, center=True, length=tone.shape[0])
    assert reconstructed.dtype == np.float32
    assert reconstructed.shape == tone.shape
    assert np.allclose(tone, reconstructed, atol=1e-4)

    # MFCC file vs array
    m_file = unsetsox.mfcc(str(flac_path), sr=16000, n_mfcc=20, n_fft=400, hop_length=160, n_mels=80)
    assert m_file.dtype == np.float32
    assert m_file.shape == (20, 201)
    assert np.all(np.isfinite(m_file))
    m_arr = unsetsox.mfcc_array(tone, sr, n_mfcc=20, n_fft=400, hop_length=160, n_mels=80)
    assert m_arr.shape == (20, 201)

    # Padded load_batch returns (batch, lengths, sr)
    short_wav = tmp_path / "short.wav"
    unsetsox.save(str(short_wav), tone[: sr // 2], sr, bits_per_sample=16)
    batch_arr, lengths, batch_sr = unsetsox.load_batch(
        [str(short_wav), str(flac_path)], sr=16000, mono=True, pad=True
    )
    assert batch_sr == 16000
    assert batch_arr.dtype == np.float32
    assert batch_arr.shape == (2, sr * 2)
    assert lengths.dtype == np.int64
    assert lengths.tolist() == [sr // 2, sr * 2]
    assert np.all(batch_arr[0, sr // 2 :] == 0.0)

    # Constant-memory streaming chunk reader (WAV + FLAC)
    wav_chunks = []
    with unsetsox.iter_chunks(str(wav_path), chunk_frames=9600, mono=True) as reader:
        assert reader.sample_rate == sr
        assert reader.channels == 1
        for chunk, c_sr in reader:
            assert c_sr == sr
            wav_chunks.append(chunk)
    assert len(wav_chunks) == 4
    rebuilt_wav = np.concatenate(wav_chunks)
    assert rebuilt_wav.shape == (sr * 2,)

    flac_chunks = [c for c, _ in unsetsox.iter_chunks(str(flac_path), chunk_frames=12000, mono=True)]
    rebuilt_flac = np.concatenate(flac_chunks)
    assert rebuilt_flac.shape == (sr * 2,)
    assert np.allclose(rebuilt_wav, rebuilt_flac, atol=1e-4)

    # as_torch=True: zero-copy Tensor if torch installed, otherwise clean ImportError
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        with pytest.raises(ImportError):
            unsetsox.load(str(wav_path), mono=True, as_torch=True)
    else:
        t_audio, t_sr = unsetsox.load(str(wav_path), mono=True, as_torch=True)
        assert isinstance(t_audio, torch.Tensor)
        assert t_sr == sr


def test_as_torch_zero_copy_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    np = pytest.importorskip("numpy")

    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "torch_contract.wav"
    unsetsox.save(str(wav_path), tone, sr, bits_per_sample=16)

    seen_ptrs: list[int] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            assert arr.flags["C_CONTIGUOUS"]
            self.arr = arr
            seen_ptrs.append(int(arr.ctypes.data))

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    t_audio, t_sr = unsetsox.load(str(wav_path), mono=True, as_torch=True)
    assert isinstance(t_audio, _FakeTensor)
    assert t_sr == sr
    assert t_audio.arr.dtype == np.float32
    assert t_audio.arr.shape == (sr // 2,)

    t_batch, t_lens, b_sr = unsetsox.load_batch(
        [str(wav_path), str(wav_path)], sr=sr, mono=True, pad=True, as_torch=True
    )
    assert isinstance(t_batch, _FakeTensor)
    assert isinstance(t_lens, _FakeTensor)
    assert b_sr == sr
    assert t_batch.arr.shape == (2, sr // 2)
    assert t_lens.arr.dtype == np.int64
    assert t_lens.arr.tolist() == [sr // 2, sr // 2]
    assert len(seen_ptrs) == 3
