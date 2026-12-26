"""Type stubs for `unsetsox`: pure-Rust, zero-C-dependency audio engine for Python."""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Tuple, TypedDict, Union

EffectsSpec = Union[Sequence[str], Sequence[Sequence[str]]]
DtypeSpec = Literal["float32", "float64", "f32", "f64", "<f4", "<f8"]
OutputFormat = Literal["wav", "flac", "aiff", "raw"]
AuditIssueCode = Literal[
    "clipped",
    "true_peak_exceeded",
    "dc_offset",
    "silent",
    "loudness_too_low",
    "loudness_too_high",
]

class AudioInfo(TypedDict, total=False):
    path: str
    format: str
    sample_rate: int
    channels: int
    bits_per_sample: int
    samples: int
    duration_secs: float
    bitrate: int
    encoding: str

class ConvertResult(TypedDict):
    input_path: str
    output_path: str
    sample_rate: int
    channels: int
    frames: int
    duration_secs: float

class SaveResult(TypedDict):
    path: str
    sample_rate: int
    channels: int
    frames: int
    duration_secs: float

class LoudnormResult(TypedDict, total=False):
    input_lufs: float
    input_true_peak_dbtp: float
    input_true_peak_linear: float
    output_path: str
    target_lufs: float
    max_tp_dbtp: float
    output_lufs: float
    output_true_peak_dbtp: float

class SilenceSegment(TypedDict, total=False):
    index: int
    start_frame: int
    end_frame: int
    start_secs: float
    end_secs: float
    duration_secs: float
    peak_db: float
    rms_db: float
    sample_rate: int
    channels: int
    audio: Any
    path: str

class AuditReport(TypedDict, total=False):
    path: str
    passed: bool
    sample_rate: int
    channels: int
    bits_per_sample: int
    frames: int
    duration_secs: float
    peak_linear: float
    peak_db: float
    rms_db: float
    true_peak_dbtp: float
    integrated_lufs: float
    dc_offset: float
    clipped_samples: int
    issues: list[AuditIssueCode]

def info(path: str) -> AudioInfo:
    """Inspect an audio file and return structured metadata matching `unsetsoxi --json`."""
    ...

def info_bytes(data: bytes) -> AudioInfo:
    """Inspect in-memory audio bytes with zero temporary files."""
    ...

def process_bytes(
    data: bytes,
    effects: Optional[EffectsSpec] = None,
    out_format: str = "wav",
) -> bytes:
    """Process in-memory audio bytes through a SoX effect chain and return encoded bytes."""
    ...

def convert(
    input_path: str,
    output_path: str,
    effects: Optional[EffectsSpec] = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    bits_per_sample: Optional[int] = None,
    format: Optional[str] = None,
) -> ConvertResult:
    """Decode, apply optional SoX effects and format overrides, and atomically write an audio file."""
    ...

def loudnorm(
    input_path: str,
    output_path: Optional[str] = None,
    target_lufs: float = -14.0,
    max_tp_dbtp: float = -1.0,
) -> LoudnormResult:
    """Measure ITU-R BS.1770-4 / EBU R128 integrated LUFS & 4x True Peak, and optionally normalize."""
    ...

def load(
    path: str,
    sr: Optional[int] = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: Optional[float] = None,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
    effects: Optional[EffectsSpec] = None,
    as_torch: bool = False,
) -> Tuple[Any, int]:
    """Load an audio file directly into a NumPy `ndarray` (or PyTorch `Tensor` when `as_torch=True`)
    with O(1) WAV seek, fast `f32` WAV/FLAC decode, and GIL released.

    Returns `(samples, sample_rate)`. Mono arrays have shape `(frames,)` when `channels_first=False`;
    multi-channel arrays have shape `(frames, channels)` or `(channels, frames)` when `channels_first=True`.
    """
    ...

def load_bytes(
    data: bytes,
    sr: Optional[int] = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: Optional[float] = None,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
    effects: Optional[EffectsSpec] = None,
    as_torch: bool = False,
) -> Tuple[Any, int]:
    """Load in-memory audio bytes directly into a NumPy `ndarray` (or PyTorch `Tensor`) with zero temporary files."""
    ...

def load_batch(
    paths: Sequence[str],
    sr: Optional[int] = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: Optional[float] = None,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
    jobs: Optional[int] = None,
    pad: bool = False,
    as_torch: bool = False,
) -> Any:
    """Load a batch of audio files in parallel across native Rust threads (GIL released), preserving order.

    When `pad=False`, returns `list[tuple[ndarray | Tensor, int]]`.
    When `pad=True`, returns `(batch_array, lengths_int64, sample_rate)`.
    """
    ...

def save(
    path: str,
    samples: Any,
    sample_rate: int,
    bits_per_sample: int = 16,
    format: Optional[str] = None,
    channels_first: bool = False,
) -> SaveResult:
    """Save a NumPy `ndarray` or PyTorch `Tensor` atomically to WAV, FLAC, AIFF, or RAW."""
    ...

def process_array(
    samples: Any,
    sample_rate: int,
    effects: Optional[EffectsSpec] = None,
    target_sr: Optional[int] = None,
    mono: bool = False,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
) -> Tuple[Any, int]:
    """Run a SoX DSP effect chain directly on an in-memory NumPy `ndarray` or PyTorch `Tensor`."""
    ...

def split_silence(
    path: str,
    threshold_db: float = -40.0,
    min_silence_secs: float = 0.3,
    min_speech_secs: float = 0.25,
    keep_silence_secs: float = 0.05,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    sr: Optional[int] = None,
    mono: bool = False,
    include_audio: bool = False,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
    out_dir: Optional[str] = None,
    out_format: str = "wav",
) -> list[SilenceSegment]:
    """Split an audio file into non-silent segments using windowed RMS energy detection."""
    ...

def split_silence_array(
    samples: Any,
    sample_rate: int,
    threshold_db: float = -40.0,
    min_silence_secs: float = 0.3,
    min_speech_secs: float = 0.25,
    keep_silence_secs: float = 0.05,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    include_audio: bool = False,
    dtype: DtypeSpec = "float32",
    channels_first: bool = False,
) -> list[SilenceSegment]:
    """Split an in-memory NumPy `ndarray` or PyTorch `Tensor` into non-silent segments."""
    ...

def audit(
    path: str,
    clip_threshold: float = 0.9999,
    max_tp_dbtp: float = -1.0,
    max_dc_offset: float = 0.005,
    silence_rms_db: float = -60.0,
    min_lufs: Optional[float] = None,
    max_lufs: Optional[float] = None,
) -> AuditReport:
    """Audit an audio file for clipping, True Peak exceedance, DC offset, silence, and LUFS bounds."""
    ...

def audit_array(
    samples: Any,
    sample_rate: int,
    bits_per_sample: int = 32,
    channels_first: bool = False,
    clip_threshold: float = 0.9999,
    max_tp_dbtp: float = -1.0,
    max_dc_offset: float = 0.005,
    silence_rms_db: float = -60.0,
    min_lufs: Optional[float] = None,
    max_lufs: Optional[float] = None,
) -> AuditReport:
    """Audit an in-memory NumPy `ndarray` or PyTorch `Tensor` for audio quality defects."""
    ...

def mel_spectrogram(
    path: str,
    sr: Optional[int] = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    power: float = 2.0,
    center: bool = True,
    htk: bool = False,
    log_mel: bool = False,
    top_db: Optional[float] = None,
    offset: float = 0.0,
    duration: Optional[float] = None,
    as_torch: bool = False,
) -> Any:
    """Compute a Mel or log-Mel dB spectrogram directly from an audio file in one GIL-released Rust pass.

    Defaults match OpenAI Whisper (`sr=16000, n_fft=400, hop_length=160, n_mels=80`).
    Returns a float32 NumPy array (or zero-copy `torch.Tensor` when `as_torch=True`) of shape `(n_mels, n_frames)`.
    """
    ...

def mel_spectrogram_array(
    samples: Any,
    sample_rate: int,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    power: float = 2.0,
    center: bool = True,
    htk: bool = False,
    log_mel: bool = False,
    top_db: Optional[float] = None,
    channels_first: bool = False,
    as_torch: bool = False,
) -> Any:
    """Compute a Mel or log-Mel dB spectrogram from an in-memory NumPy `ndarray` or PyTorch `Tensor`."""
    ...

def stft(
    path: str,
    sr: Optional[int] = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    power: float = 1.0,
    center: bool = True,
    offset: float = 0.0,
    duration: Optional[float] = None,
    return_complex: bool = False,
    as_torch: bool = False,
) -> Any:
    """Compute an STFT magnitude (`power=1.0`), power (`power=2.0`), or complex (`return_complex=True`) spectrogram.

    Returns shape `(n_fft // 2 + 1, n_frames)` as `float32` (or `complex64` when `return_complex=True`).
    """
    ...

def stft_array(
    samples: Any,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    power: float = 1.0,
    center: bool = True,
    channels_first: bool = False,
    return_complex: bool = False,
    as_torch: bool = False,
) -> Any:
    """Compute an STFT magnitude/power or complex spectrogram from an in-memory NumPy `ndarray` or PyTorch `Tensor`."""
    ...

def istft(
    stft_matrix: Any,
    hop_length: Optional[int] = None,
    center: bool = True,
    length: Optional[int] = None,
    as_torch: bool = False,
) -> Any:
    """Inverse STFT reconstructing a 1D `float32` waveform from a complex `(n_bins, n_frames)` spectrogram."""
    ...

def mfcc(
    path: str,
    sr: Optional[int] = 16000,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    center: bool = True,
    htk: bool = False,
    top_db: Optional[float] = 80.0,
    offset: float = 0.0,
    duration: Optional[float] = None,
    as_torch: bool = False,
) -> Any:
    """Compute MFCCs (orthonormal DCT-II on log-Mel dB) directly from an audio file in one GIL-released Rust pass.

    Returns a float32 NumPy array (or zero-copy `torch.Tensor` when `as_torch=True`) of shape `(n_mfcc, n_frames)`.
    """
    ...

def mfcc_array(
    samples: Any,
    sample_rate: int,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    center: bool = True,
    htk: bool = False,
    top_db: Optional[float] = 80.0,
    channels_first: bool = False,
    as_torch: bool = False,
) -> Any:
    """Compute MFCCs from an in-memory NumPy `ndarray` or PyTorch `Tensor`."""
    ...

class AudioChunkIterator:
    """Constant-memory streaming audio chunk iterator returned by `iter_chunks`."""

    @property
    def sample_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    def close(self) -> None: ...
    def __iter__(self) -> "AudioChunkIterator": ...
    def __next__(self) -> Tuple[Any, int]: ...
    def __enter__(self) -> "AudioChunkIterator": ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...

def iter_chunks(
    path: str,
    chunk_frames: int = 65536,
    sr: Optional[int] = None,
    mono: bool = False,
    channels_first: bool = False,
    as_torch: bool = False,
) -> AudioChunkIterator:
    """Stream an audio file in fixed-frame chunks with constant O(1) memory for WAV/RF64."""
    ...
