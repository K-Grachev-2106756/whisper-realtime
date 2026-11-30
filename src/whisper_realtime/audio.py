"""Waveform helpers used before the timed region of the benchmark."""

import wave
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16_000


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Collapse a waveform to a 1-D float32 array.

    Floating PCM is expected in roughly ``[-1, 1]``. Integer WAV decoding
    scales samples before they reach this function.
    """
    audio = np.asarray(samples)
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    if audio.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D waveform, got shape {audio.shape}")
    # Channel-first layouts used by decoders have a small leading dimension.
    if audio.shape[0] <= 8 and audio.shape[0] < audio.shape[1]:
        mono = audio.mean(axis=0)
    else:
        mono = audio.mean(axis=1)
    return np.asarray(mono, dtype=np.float32)


def resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono waveform with linear interpolation.

    LibriSpeech loaded through Hugging Face is resampled by that library.
    This path is the fallback for local files that are not 16 kHz.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("sample rates must be positive")
    audio = np.asarray(samples, dtype=np.float32)
    if orig_sr == target_sr:
        return audio
    if audio.size == 0:
        return audio
    target_len = int(round(audio.size * target_sr / orig_sr))
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size == 1 or target_len == 1:
        return np.full(target_len, float(audio[0]), dtype=np.float32)
    origin = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    target = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(target, origin, audio).astype(np.float32)


def prepare_waveform(
    samples: np.ndarray,
    sample_rate: int,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Return contiguous mono float32 audio at ``target_rate``.

    Call this while loading data. The timed region assumes the work is done.
    """
    source = np.asarray(samples)
    if source.dtype.kind == "f" and not np.isfinite(source).all():
        raise ValueError("audio contains NaN or Inf")
    mono = to_mono(source)
    resampled = resample_linear(mono, sample_rate, target_rate)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def iter_chunks(samples: np.ndarray, sample_rate: int, chunk_s: float) -> list[np.ndarray]:
    """Split one utterance into successive portions.

    Portions are contiguous slices, not a batch. The last portion keeps the
    remainder when the duration is not a multiple of ``chunk_s``.
    """
    if chunk_s <= 0:
        raise ValueError("chunk_s must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    audio = np.asarray(samples)
    if audio.size == 0:
        return []
    size = max(1, int(round(chunk_s * sample_rate)))
    return [audio[start : start + size] for start in range(0, audio.size, size)]


def decode_audio_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode encoded audio bytes such as WAV or FLAC to mono float32 PCM."""
    import io

    if payload[:4] == b"RIFF":
        with wave.open(io.BytesIO(payload), "rb") as handle:
            return _read_wave(handle)
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "FLAC decoding needs the data extra: pip install -e '.[data]'"
        ) from exc
    data, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    return to_mono(np.asarray(data)), int(sample_rate)


def read_audio_file(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a local audio file as mono float32 PCM and its sample rate."""
    audio_path = Path(path)
    if audio_path.suffix.lower() == ".wav":
        try:
            return _read_wav(audio_path)
        except (wave.Error, EOFError, RuntimeError):
            pass
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "Cannot decode this audio file. WAV PCM is read by the standard library; "
            "other formats need the data extra: pip install -e '.[data]'"
        ) from exc
    data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    return to_mono(np.asarray(data)), int(sample_rate)


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        return _read_wave(handle)


def _read_wave(handle: wave.Wave_read) -> tuple[np.ndarray, int]:
    channels = handle.getnchannels()
    sample_width = handle.getsampwidth()
    sample_rate = handle.getframerate()
    frame_count = handle.getnframes()
    raw = handle.readframes(frame_count)
    audio = _pcm_to_float(raw, sample_width)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.float32)
    return audio, int(sample_rate)


def _pcm_to_float(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        return data / np.float32(32768.0)
    if sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        return data / np.float32(2147483648.0)
    raise RuntimeError(f"unsupported WAV sample width: {sample_width}")
