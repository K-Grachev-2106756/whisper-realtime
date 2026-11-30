import io
import wave

import numpy as np
import pytest

from whisper_realtime.data.librispeech import coerce_audio, parquet_files_for_split


def test_requested_split_excludes_train_files():
    files = [
        "README.md",
        "clean/test/0000.parquet",
        "clean/train.100/0000.parquet",
        "clean/train.100/0001.parquet",
        "clean/train.360/0000.parquet",
        "clean/validation/0000.parquet",
        "other/test/0000.parquet",
    ]
    assert parquet_files_for_split(files, "clean", "test") == ["clean/test/0000.parquet"]


def test_unknown_split_is_rejected_before_download():
    with pytest.raises(ValueError, match="train.100"):
        parquet_files_for_split(["clean/test/0000.parquet"], "clean", "train")


def test_coerce_audio_accepts_a_decoded_dict():
    samples, sample_rate = coerce_audio(
        {"array": np.ones((2, 4), dtype=np.float32), "sampling_rate": 8_000}
    )
    assert sample_rate == 8_000
    assert samples.shape == (4,)
    assert samples.dtype == np.float32


def test_coerce_audio_decodes_wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes((np.zeros(32, dtype="<i2")).tobytes())
    samples, sample_rate = coerce_audio({"bytes": buffer.getvalue(), "path": None})
    assert sample_rate == 16_000
    assert samples.shape == (32,)


def test_coerce_audio_accepts_a_decoder_object():
    class Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.ones((1, 6), dtype=np.float32)

    class Decoded:
        data = Tensor()
        sample_rate = 16_000

    class Decoder:
        def get_all_samples(self):
            return Decoded()

    samples, sample_rate = coerce_audio(Decoder())
    assert sample_rate == 16_000
    assert samples.shape == (6,)
