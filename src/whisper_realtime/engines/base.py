"""Contracts the benchmark depends on.

The runner never imports openai-whisper, ONNX Runtime, or a quantized module.
An experiment is a new object that satisfies these methods, not a fork of the runner.

``AsrEngine`` is stateless full-buffer transcription. ``transcribe`` receives one
mono waveform and returns the transcript of that waveform. It finishes using
``samples`` before it returns and does not keep text or audio context for the
next call. Dynamic quantization and ``torch.compile`` usually stay behind this
contract: load the modified module and pass it to ``OpenAIWhisperEngine``.

A streaming session receives sequential portions, never a batch. ``push`` is one
portion and returns the hypothesis so far. ``finish`` flushes a tail. ``reset``
drops every bit of utterance state.

``open_stream`` is optional. A model whose runtime no longer matches
``whisper.transcribe`` (an ONNX decoder with its own cache, a traced encoder
tied to a fixed mel length) implements ``open_stream()`` and returns a fresh
session. The runner uses that session for the streaming pass and still calls
``transcribe`` for the offline pass. An object that only implements
``transcribe`` is wrapped with ``StreamingSession`` and the strategy from
``BenchmarkConfig``.
"""

from typing import Protocol

import numpy as np


class AsrEngine(Protocol):
    """Full-utterance recognizer.

    Implementations are interchangeable: the benchmark binds to this protocol,
    so a quantized, compiled, or ONNX engine replaces Whisper without changes
    to metrics, dataset loading, or the streaming loop.
    """

    @property
    def name(self) -> str:
        """Short stable name recorded in the report."""

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        """Transcribe one mono waveform.

        ``samples`` is valid only until this method returns. ``sample_rate``
        for the stock benchmark is 16 kHz. The return value is the transcript
        of this waveform alone.
        """


def engine_details(engine: AsrEngine) -> dict:
    """Read optional ``describe()`` metadata without requiring every engine to implement it."""
    describe = getattr(engine, "describe", None)
    if not callable(describe):
        return {}
    details = describe()
    if not isinstance(details, dict):
        raise TypeError("describe() must return a dict")
    return dict(details)
