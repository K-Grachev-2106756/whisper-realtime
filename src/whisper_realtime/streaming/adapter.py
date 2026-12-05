"""Adapter that gives a full-buffer engine a streaming session."""

from typing import Any

import numpy as np

from whisper_realtime.engines.base import AsrEngine
from whisper_realtime.streaming.session import StreamingSession
from whisper_realtime.streaming.strategies import create_strategy


class StreamingAdapter:
    """Bind a stateless engine to one streaming policy.

    Pass the adapter to ``run_benchmark`` when the policy is part of the
    experiment object. The runner then uses ``open_stream`` and leaves
    ``BenchmarkConfig.streaming_strategy`` unused. Engines that only implement
    ``transcribe`` can skip this class: the runner wraps them itself.
    """

    def __init__(
        self,
        engine: AsrEngine,
        strategy: str = "independent",
        max_window_s: float | None = None,
    ) -> None:
        create_strategy(strategy, max_window_s=max_window_s)
        self._engine = engine
        self._strategy = strategy
        self._max_window_s = max_window_s

    @property
    def name(self) -> str:
        return self._engine.name

    def describe(self) -> dict[str, Any]:
        inner = getattr(self._engine, "describe", None)
        info = dict(inner()) if callable(inner) else {}
        info["streaming_adapter"] = {
            "strategy": self._strategy,
            "max_window_s": self._max_window_s,
        }
        return info

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        return self._engine.transcribe(samples, sample_rate)

    def open_stream(self) -> StreamingSession:
        return StreamingSession(
            self._engine,
            create_strategy(self._strategy, max_window_s=self._max_window_s),
        )
