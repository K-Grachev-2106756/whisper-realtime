"""Session that feeds one audio portion at a time to a streaming strategy."""

from typing import Any

import numpy as np

from whisper_realtime.engines.base import AsrEngine
from whisper_realtime.streaming.strategies import StreamingStrategy, create_strategy


class StreamingSession:
    """Sequential adapter over a stateless ``AsrEngine``.

    One ``push`` is one portion. The call returns only after that portion has
    been transcribed, so the benchmark can time portions one by one.
    """

    def __init__(self, engine: AsrEngine, strategy: StreamingStrategy) -> None:
        self._engine = engine
        self._strategy = strategy
        self._hypothesis = ""
        self._sample_rate: int | None = None
        self._strategy.reset()

    @property
    def strategy_name(self) -> str:
        return self._strategy.name

    @property
    def max_window_s(self) -> float | None:
        return self._strategy.max_window_s

    def reset(self) -> None:
        self._strategy.reset()
        self._hypothesis = ""
        self._sample_rate = None

    def push(self, samples: np.ndarray, sample_rate: int) -> str:
        audio = np.asarray(samples)
        if audio.ndim != 1:
            raise ValueError("push expects a mono 1-D waveform")
        rate = int(sample_rate)
        if self._sample_rate is None:
            self._sample_rate = rate
        elif rate != self._sample_rate:
            raise ValueError("sample rate changed inside one utterance")
        self._hypothesis = self._require_text(self._strategy.feed(audio, rate, self._engine))
        return self._hypothesis

    def finish(self) -> str:
        self._hypothesis = self._require_text(self._strategy.finish(self._engine))
        return self._hypothesis

    @staticmethod
    def _require_text(value: object) -> str:
        if not isinstance(value, str):
            raise TypeError(f"streaming strategy returned {type(value).__name__}, expected str")
        return value


def open_session(
    recognizer: Any,
    *,
    strategy: str,
    max_window_s: float | None,
) -> Any:
    """Open the streaming session the benchmark will drive.

    A recognizer with ``open_stream`` owns its session. That is the extension
    point for runtimes that cannot be expressed as repeated full-buffer calls.
    Every other object is treated as an ``AsrEngine`` and wrapped with
    ``strategy``.
    """
    opener = getattr(recognizer, "open_stream", None)
    if callable(opener):
        session = opener()
    else:
        session = StreamingSession(
            recognizer,
            create_strategy(strategy, max_window_s=max_window_s),
        )
    for method in ("reset", "push", "finish"):
        if not callable(getattr(session, method, None)):
            raise TypeError(f"streaming session is missing {method}()")
    if not hasattr(session, "strategy_name"):
        raise TypeError("streaming session is missing strategy_name")
    return session
