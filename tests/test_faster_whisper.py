import sys
from types import SimpleNamespace

import numpy as np

from whisper_realtime.cli import build_engine, build_parser


def test_faster_whisper_uses_cpu_options_and_consumes_all_segments(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, name, **options):
            calls.append((name, options))

        def transcribe(self, audio, **options):
            calls.append(options)
            return (SimpleNamespace(text=word) for word in [" hello", " world"]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    args = build_parser().parse_args(["--engine", "faster-whisper", "--threads", "4", "--compute-type", "int8"])
    engine = build_engine(args)
    assert engine.transcribe(np.zeros(16000, dtype=np.float32), 16000) == "hello world"
    assert calls[0][1]["compute_type"] == "int8"
    assert calls[0][1]["cpu_threads"] == 4
    assert calls[1]["beam_size"] == 1
    assert calls[1]["vad_filter"] is False
