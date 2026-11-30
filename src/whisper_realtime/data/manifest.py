"""Local JSONL corpora.

Each line is one utterance::

    {"id": "utt-1", "audio": "utt-1.wav", "text": "hello world"}

``audio`` is resolved relative to the manifest file. ``id`` is optional and
falls back to the file stem.
"""

import json
from pathlib import Path

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE, prepare_waveform, read_audio_file
from whisper_realtime.data.samples import Utterance


def load_manifest(path: str | Path) -> list[Utterance]:
    """Load a JSONL manifest of English audio and reference text."""
    manifest = Path(path)
    utterances: list[Utterance] = []
    with manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = _read_row(manifest, line_number, line)
            audio_path = _audio_path(manifest, line_number, row)
            samples, sample_rate = read_audio_file(audio_path)
            waveform = prepare_waveform(samples, sample_rate)
            utt_id = str(row.get("id") or audio_path.stem)
            utterances.append(
                Utterance(
                    id=utt_id,
                    samples=np.array(waveform, dtype=np.float32, copy=True),
                    sample_rate=TARGET_SAMPLE_RATE,
                    text=str(row["text"]),
                )
            )
    if not utterances:
        raise ValueError(f"{manifest} does not contain any utterances")
    return utterances


def _read_row(manifest: Path, line_number: int, line: str) -> dict:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{manifest}: line {line_number} is not valid JSON") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{manifest}: line {line_number} must be a JSON object")
    missing = [key for key in ("audio", "text") if key not in row]
    if missing:
        raise ValueError(
            f"{manifest}: line {line_number} is missing {', '.join(missing)}"
        )
    return row


def _audio_path(manifest: Path, line_number: int, row: dict) -> Path:
    audio_path = Path(str(row["audio"]))
    if not audio_path.is_absolute():
        audio_path = manifest.parent / audio_path
    if not audio_path.is_file():
        raise FileNotFoundError(
            f"{manifest}: line {line_number} audio not found: {audio_path}"
        )
    return audio_path
