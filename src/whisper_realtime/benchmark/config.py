"""Knobs for one benchmark run."""

from dataclasses import dataclass

_MODES = frozenset({"offline", "streaming"})


@dataclass(frozen=True)
class BenchmarkConfig:
    """What to measure on a recognizer that is already loaded.

    ``chunk_s`` is the portion size for the streaming pass. Portions are
    transcribed one after another. ``streaming_strategy`` selects the stock
    wrapper used when the recognizer has no ``open_stream`` method.
    """

    modes: tuple[str, ...] = ("offline", "streaming")
    chunk_s: float = 5.0
    streaming_strategy: str = "independent"
    max_window_s: float | None = None
    warmup: bool = True

    def __post_init__(self) -> None:
        normalized: list[str] = []
        for mode in self.modes:
            if mode not in _MODES:
                raise ValueError(f"unknown benchmark mode {mode!r}")
            if mode not in normalized:
                normalized.append(mode)
        if not normalized:
            raise ValueError("select at least one benchmark mode")
        if self.chunk_s <= 0:
            raise ValueError("chunk_s must be positive")
        if self.max_window_s is not None and self.max_window_s <= 0:
            raise ValueError("max_window_s must be positive")
        object.__setattr__(self, "modes", tuple(normalized))
