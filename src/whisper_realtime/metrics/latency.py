"""Latency summaries and the simulated realtime schedule.

Chunks are processed strictly one after another. A chunk becomes available
when its last sample has arrived. If the CPU is still busy, the chunk waits.
``simulated_lag_s`` is how long after the end of the utterance the final
hypothesis is ready under that schedule. A deadline miss is a chunk whose
compute time is longer than the audio it contains.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Distribution:
    mean: float
    p50: float
    p90: float
    p99: float
    max: float

    @classmethod
    def from_values(cls, values: Sequence[float]) -> "Distribution":
        if not values:
            return cls(mean=0.0, p50=0.0, p90=0.0, p99=0.0, max=0.0)
        ordered = sorted(float(value) for value in values)
        return cls(
            mean=sum(ordered) / len(ordered),
            p50=_percentile(ordered, 0.50),
            p90=_percentile(ordered, 0.90),
            p99=_percentile(ordered, 0.99),
            max=ordered[-1],
        )


@dataclass(frozen=True)
class SequentialLag:
    total_compute_s: float
    simulated_lag_s: float
    deadline_misses: int
    chunk_lag_s: tuple[float, ...]


def simulate_sequential_lag(
    chunk_audio_s: Sequence[float],
    chunk_compute_s: Sequence[float],
) -> SequentialLag:
    """Simulate single-CPU processing of chunks that arrive in real time."""
    if len(chunk_audio_s) != len(chunk_compute_s):
        raise ValueError("chunk audio and compute sequences must have the same length")
    cpu_free_at = 0.0
    audio_end = 0.0
    misses = 0
    lags: list[float] = []
    for audio_s, compute_s in zip(chunk_audio_s, chunk_compute_s):
        if audio_s < 0 or compute_s < 0:
            raise ValueError("durations must be non-negative")
        if compute_s > audio_s:
            misses += 1
        audio_end += audio_s
        start = max(cpu_free_at, audio_end)
        finish = start + compute_s
        lags.append(finish - audio_end)
        cpu_free_at = finish
    simulated_lag = cpu_free_at - audio_end if chunk_audio_s else 0.0
    return SequentialLag(
        total_compute_s=float(sum(chunk_compute_s)),
        simulated_lag_s=float(simulated_lag),
        deadline_misses=misses,
        chunk_lag_s=tuple(lags),
    )


def _percentile(ordered: list[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
