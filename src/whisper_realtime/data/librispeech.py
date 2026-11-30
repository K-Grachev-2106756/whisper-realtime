"""LibriSpeech evaluation splits.

The benchmark default is test-clean: one 350 MB parquet file, 2620 English
utterances. Training splits stay on the Hub unless a caller names them.
"""

from typing import Any

import numpy as np

from whisper_realtime.audio import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes,
    prepare_waveform,
    read_audio_file,
    to_mono,
)
from whisper_realtime.data.samples import Utterance

LIBRISPEECH_DATASET = "openslr/librispeech_asr"

# ``load_dataset(repo, "clean", split="test")`` still prepares every split of the
# config. On the Hub that is train.100 (~6 GB), train.360 (~22 GB), validation
# and test together, about 28 GB. The benchmark only needs the requested split.
_SPLIT_PREFIXES = {
    "clean": ("test", "validation", "train.100", "train.360"),
    "other": ("test", "validation", "train.500"),
}


def parquet_files_for_split(repo_files: list[str], subset: str, split: str) -> list[str]:
    """Return parquet paths for one split, leaving every other split out."""
    allowed = _SPLIT_PREFIXES.get(subset)
    if allowed is None or split not in allowed:
        choices = ", ".join(
            f"{name}/{item}" for name, items in _SPLIT_PREFIXES.items() for item in items
        )
        raise ValueError(f"unknown LibriSpeech split {subset}/{split}. Known splits: {choices}")
    prefix = f"{subset}/{split}/"
    paths = sorted(
        path for path in repo_files if path.startswith(prefix) and path.endswith(".parquet")
    )
    if not paths:
        raise FileNotFoundError(f"no parquet files for {subset}/{split} in {LIBRISPEECH_DATASET}")
    return paths


def load_librispeech(
    *,
    subset: str = "clean",
    split: str = "test",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
) -> list[Utterance]:
    """Load English LibriSpeech utterances as 16 kHz mono waveforms.

    ``subset="clean"`` and ``split="test"`` is the default quality set.
    ``limit`` keeps the first N rows after an optional shuffle. Audio is
    decoded and resampled here so the timed region does not include I/O.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    try:
        from datasets import Audio, load_dataset
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise ImportError(
            "LibriSpeech loading needs the data extra: pip install -e '.[data]'"
        ) from exc

    paths = parquet_files_for_split(
        list_repo_files(LIBRISPEECH_DATASET, repo_type="dataset"),
        subset,
        split,
    )
    local_files = [
        hf_hub_download(LIBRISPEECH_DATASET, filename=path, repo_type="dataset")
        for path in paths
    ]
    # The inner name is fixed so a split id like "train.100" is not parsed as a slice.
    dataset = load_dataset("parquet", data_files={"split": local_files}, split="split")
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    # Keep the embedded FLAC bytes. datasets.Audio(decode=True) requires torchcodec.
    dataset = dataset.cast_column("audio", Audio(decode=False))

    missing = {"audio", "text"} - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"{LIBRISPEECH_DATASET} is missing columns: {', '.join(sorted(missing))}"
        )

    utterances: list[Utterance] = []
    for index, row in enumerate(dataset):
        samples, sample_rate = coerce_audio(row["audio"])
        waveform = prepare_waveform(samples, sample_rate)
        utt_id = _utterance_id(row, index)
        utterances.append(
            Utterance(
                id=utt_id,
                samples=np.array(waveform, dtype=np.float32, copy=True),
                sample_rate=TARGET_SAMPLE_RATE,
                text=str(row["text"]),
            )
        )
    return utterances


def _utterance_id(row: Any, index: int) -> str:
    for key in ("id", "file"):
        try:
            value = row[key]
        except (KeyError, TypeError):
            continue
        if value is not None and str(value) != "":
            return str(value)
    return str(index)


def coerce_audio(audio: Any) -> tuple[np.ndarray, int]:
    """Normalize a datasets audio cell to mono float32 and a sample rate.

    Supports a decoded array, embedded WAV/FLAC bytes, a file path, and decoder
    objects that expose ``get_all_samples()`` or ``array``.
    """
    if isinstance(audio, dict):
        array = audio.get("array")
        sample_rate = audio.get("sampling_rate")
        if array is not None and sample_rate is not None:
            return to_mono(np.asarray(array)), int(sample_rate)
        payload = audio.get("bytes")
        if payload:
            return decode_audio_bytes(payload)
        path = audio.get("path")
        if path:
            return read_audio_file(path)
        raise RuntimeError(
            "LibriSpeech audio was not decoded. Install the data extra "
            "(pip install -e '.[data]') and retry."
        )

    sample_rate = getattr(audio, "sampling_rate", None)
    array = getattr(audio, "array", None)
    if array is not None and sample_rate is not None:
        return to_mono(np.asarray(array)), int(sample_rate)

    get_all_samples = getattr(audio, "get_all_samples", None)
    if callable(get_all_samples):
        decoded = get_all_samples()
        data = decoded.data
        if hasattr(data, "detach"):
            data = data.detach()
        if hasattr(data, "cpu"):
            data = data.cpu()
        if hasattr(data, "numpy"):
            data = data.numpy()
        return to_mono(np.asarray(data)), int(decoded.sample_rate)

    raise TypeError(f"unsupported audio object: {type(audio)!r}")
