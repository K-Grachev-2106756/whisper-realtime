import numpy as np
import pytest

from whisper_realtime.audio import (
    iter_chunks,
    prepare_waveform,
    read_audio_file,
    resample_linear,
    to_mono,
)
from tests.support import write_wav


def test_chunks_keep_every_sample():
    audio = np.arange(25, dtype=np.float32)
    chunks = iter_chunks(audio, sample_rate=10, chunk_s=1.0)
    assert [len(chunk) for chunk in chunks] == [10, 10, 5]
    assert sum(len(chunk) for chunk in chunks) == 25


def test_chunks_reject_non_positive_duration():
    with pytest.raises(ValueError):
        iter_chunks(np.zeros(4, dtype=np.float32), sample_rate=16_000, chunk_s=0)


def test_resample_constant_signal_keeps_level_and_duration():
    audio = np.ones(8_000, dtype=np.float32)
    up = resample_linear(audio, 8_000, 16_000)
    down = resample_linear(np.ones(16_000, dtype=np.float32), 16_000, 8_000)
    assert len(up) == 16_000
    assert len(down) == 8_000
    assert np.allclose(up, 1.0)
    assert np.allclose(down, 1.0)


def test_same_rate_resample_preserves_values():
    audio = np.array([0.25, -0.5], dtype=np.float32)
    assert np.shares_memory(resample_linear(audio, 16_000, 16_000), audio) or np.array_equal(
        resample_linear(audio, 16_000, 16_000), audio
    )


def test_to_mono_accepts_channel_first_and_channel_last():
    channel_first = np.array([[1.0, 3.0, 5.0], [3.0, 5.0, 7.0]], dtype=np.float32)
    channel_last = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0], [6.0, 8.0]], dtype=np.float32)
    np.testing.assert_allclose(to_mono(channel_first), np.array([2.0, 4.0, 6.0]))
    np.testing.assert_allclose(to_mono(channel_last), np.array([1.0, 3.0, 5.0, 7.0]))


def test_prepare_waveform_rejects_non_finite_audio():
    with pytest.raises(ValueError):
        prepare_waveform(np.array([0.0, np.nan], dtype=np.float32), 16_000)


def test_wav_roundtrip(tmp_path):
    original = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
    path = tmp_path / "tone.wav"
    write_wav(path, original, 16_000)
    loaded, sample_rate = read_audio_file(path)
    assert sample_rate == 16_000
    assert len(loaded) == len(original)
    np.testing.assert_allclose(loaded, original, atol=1e-3)
