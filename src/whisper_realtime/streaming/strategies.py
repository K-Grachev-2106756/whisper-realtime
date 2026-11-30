"""Sequential chunk policies for engines that only accept a full waveform."""

from typing import Protocol

import numpy as np

from whisper_realtime.engines.base import AsrEngine


class StreamingStrategy(Protocol):
    """Turns successive portions into a transcript via a stateless engine.

    ``feed`` is invoked once per portion, in order, and the next portion is
    not started until it returns. ``finish`` may flush buffered audio.
    """

    name: str
    max_window_s: float | None

    def reset(self) -> None:
        """Drop utterance state."""

    def feed(self, samples: np.ndarray, sample_rate: int, engine: AsrEngine) -> str:
        """Accept the next portion and return the hypothesis so far."""

    def finish(self, engine: AsrEngine) -> str:
        """Return the final hypothesis for the utterance."""


class IndependentChunks:
    """Decode each portion on its own and concatenate the texts.

    The engine never sees audio from a previous portion. This is the
    realtime-shaped policy: every sample is transcribed once.
    """

    name = "independent"
    max_window_s = None

    def __init__(self) -> None:
        self._parts: list[str] = []

    def reset(self) -> None:
        self._parts.clear()

    def feed(self, samples: np.ndarray, sample_rate: int, engine: AsrEngine) -> str:
        if len(samples) == 0:
            return self.hypothesis
        text = engine.transcribe(samples, sample_rate).strip()
        if text:
            self._parts.append(text)
        return self.hypothesis

    def finish(self, engine: AsrEngine) -> str:
        del engine
        return self.hypothesis

    @property
    def hypothesis(self) -> str:
        return " ".join(self._parts)


class GrowingBuffer:
    """Re-decode the buffered utterance after every portion.

    With ``max_window_s=None`` the last call sees the entire utterance, so the
    final text is a full-buffer transcript. Earlier calls still spend compute,
    and that cost shows up in RTF and simulated lag. With ``max_window_s`` set,
    only the tail of the buffer is transcribed and the final text is that tail.
    """

    name = "growing-buffer"

    def __init__(self, max_window_s: float | None = None) -> None:
        if max_window_s is not None and max_window_s <= 0:
            raise ValueError("max_window_s must be positive")
        self.max_window_s = max_window_s
        self._parts: list[np.ndarray] = []
        self._sample_rate: int | None = None
        self._hypothesis = ""

    def reset(self) -> None:
        self._parts.clear()
        self._sample_rate = None
        self._hypothesis = ""

    def feed(self, samples: np.ndarray, sample_rate: int, engine: AsrEngine) -> str:
        if len(samples) == 0:
            return self._hypothesis
        if self._sample_rate is None:
            self._sample_rate = int(sample_rate)
        elif int(sample_rate) != self._sample_rate:
            raise ValueError("sample rate changed inside one utterance")
        self._parts.append(np.array(samples, dtype=np.float32, copy=True))
        self._hypothesis = engine.transcribe(self._window(), self._sample_rate).strip()
        return self._hypothesis

    def finish(self, engine: AsrEngine) -> str:
        del engine
        return self._hypothesis

    def _window(self) -> np.ndarray:
        audio = self._parts[0] if len(self._parts) == 1 else np.concatenate(self._parts)
        if self.max_window_s is None or self._sample_rate is None:
            return audio
        keep = max(1, int(round(self.max_window_s * self._sample_rate)))
        if audio.size <= keep:
            return audio
        return np.ascontiguousarray(audio[-keep:])


def create_strategy(name: str, *, max_window_s: float | None = None) -> StreamingStrategy:
    """Build a stock streaming policy by name."""
    if name == "independent":
        if max_window_s is not None:
            raise ValueError("max_window_s is only used by the growing-buffer strategy")
        return IndependentChunks()
    if name == "growing-buffer":
        return GrowingBuffer(max_window_s=max_window_s)
    raise KeyError(
        f"unknown streaming strategy {name!r}; known strategies: independent, growing-buffer"
    )
