import json

import numpy as np
import pytest

from whisper_realtime.data.manifest import load_manifest
from tests.support import write_wav


def test_manifest_loads_relative_audio_and_text(tmp_path):
    write_wav(tmp_path / "a.wav", np.linspace(-0.2, 0.2, 160, dtype=np.float32))
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "utt-1", "audio": "a.wav", "text": "hello world"}) + "\n",
        encoding="utf-8",
    )
    utterances = load_manifest(manifest)
    assert len(utterances) == 1
    assert utterances[0].id == "utt-1"
    assert utterances[0].text == "hello world"
    assert utterances[0].sample_rate == 16_000
    assert len(utterances[0].samples) == 160


def test_manifest_reports_the_line_of_invalid_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_manifest(path)


def test_manifest_reports_a_missing_field(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"audio": "a.wav"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_manifest(path)


def test_manifest_reports_a_missing_file(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"id": "x", "audio": "missing.wav", "text": "hello"}\n',
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="line 1"):
        load_manifest(path)
