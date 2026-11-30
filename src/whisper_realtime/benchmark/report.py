"""Benchmark report and its text summary."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.metrics.energy import sum_energy
from whisper_realtime.metrics.latency import Distribution
from whisper_realtime.metrics.scoring import ErrorRate, PairScore, summarize_errors

DEFINITIONS = {
    "wer.micro": (
        "Corpus word error rate, (substitutions + deletions + insertions) / reference words, "
        "after text normalization."
    ),
    "wer.macro": "Unweighted mean of per-utterance word error rates.",
    "cer.micro": (
        "Corpus character error rate after the same normalization. Spaces count as characters."
    ),
    "latency_s": (
        "Wall-clock time of one full-utterance transcribe call. Loading and resampling "
        "are excluded."
    ),
    "rtf_corpus": (
        "Total compute time divided by total audio duration. Values below 1 are faster "
        "than realtime."
    ),
    "simulated_lag_s": (
        "How late the final hypothesis is versus the end of the utterance when each chunk "
        "arrives in real time and chunks are processed one by one on a single CPU."
    ),
    "deadline_miss_rate": "Fraction of chunks whose compute time exceeds the chunk's audio duration.",
    "chunk_latency_s": "Wall-clock time of each sequential chunk transcription.",
    "energy_j": (
        "Energy in joules for the timed transcription calls. CUDA devices use the NVML "
        "energy counter. CPU devices use the RAPL package counter, or a TDP estimate "
        "when the kernel does not expose RAPL. Loading and resampling are excluded."
    ),
    "energy_j_per_audio_s": "Total transcription energy divided by total audio duration.",
    "peak_process_rss_mib": "Peak resident memory of this process through scoring, including data and warmup, in MiB.",
    "peak_cuda_allocated_mib": "Peak memory allocated by PyTorch on the selected CUDA device in this process, in MiB.",
    "energy_source": "rapl, cpu-tdp, nvml, nvml-power, or unavailable.",
}


@dataclass(frozen=True)
class OfflineUtterance:
    id: str
    reference: str
    hypothesis: str
    audio_s: float
    latency_s: float
    rtf: float
    energy_j: float | None
    wer: float
    cer: float


@dataclass(frozen=True)
class StreamingUtterance:
    id: str
    reference: str
    hypothesis: str
    audio_s: float
    total_compute_s: float
    flush_s: float
    rtf: float
    energy_j: float | None
    simulated_lag_s: float
    deadline_misses: int
    chunks: int
    wer: float
    cer: float
    chunk_audio_s: tuple[float, ...]
    chunk_latency_s: tuple[float, ...]


@dataclass(frozen=True)
class OfflineReport:
    wer: ErrorRate
    cer: ErrorRate
    rtf_corpus: float
    rtf: Distribution
    latency_s: Distribution
    audio_s_total: float
    compute_s_total: float
    energy_j_total: float | None
    energy_j_per_audio_s: float | None
    energy_source: str
    utterances_scored: int
    utterances: tuple[OfflineUtterance, ...]


@dataclass(frozen=True)
class StreamingReport:
    strategy: str
    requested_strategy: str
    chunk_s: float
    max_window_s: float | None
    wer: ErrorRate
    cer: ErrorRate
    rtf_corpus: float
    rtf: Distribution
    simulated_lag_s: Distribution
    chunk_latency_s: Distribution
    deadline_misses: int
    deadline_miss_rate: float
    chunks: int
    audio_s_total: float
    compute_s_total: float
    energy_j_total: float | None
    energy_j_per_audio_s: float | None
    energy_source: str
    utterances_scored: int
    utterances: tuple[StreamingUtterance, ...]


@dataclass(frozen=True)
class EnvironmentInfo:
    python: str
    platform: str
    numpy: str
    jiwer: str
    torch: str | None
    whisper: str | None


@dataclass(frozen=True)
class BenchmarkReport:
    created_at: str
    engine: str
    dataset: str
    normalizer: str
    num_utterances: int
    energy_device: str
    energy_source: str
    energy_note: str | None
    offline: OfflineReport | None
    streaming: StreamingReport | None
    config: BenchmarkConfig
    engine_info: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    environment: EnvironmentInfo | None = None
    definitions: dict[str, str] = field(default_factory=lambda: dict(DEFINITIONS))

    peak_process_rss_mib: float | None = None
    peak_cuda_allocated_mib: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_offline_report(
    rows: Sequence[OfflineUtterance],
    scores: Sequence[PairScore],
    *,
    energy_source: str,
) -> OfflineReport:
    wer, cer = summarize_errors(scores)
    audio = sum(row.audio_s for row in rows)
    compute = sum(row.latency_s for row in rows)
    energy = sum_energy([row.energy_j for row in rows])
    return OfflineReport(
        wer=wer,
        cer=cer,
        rtf_corpus=(compute / audio) if audio else 0.0,
        rtf=Distribution.from_values([row.rtf for row in rows]),
        latency_s=Distribution.from_values([row.latency_s for row in rows]),
        audio_s_total=audio,
        compute_s_total=compute,
        energy_j_total=energy,
        energy_j_per_audio_s=_energy_rate(energy, audio),
        energy_source=energy_source,
        utterances_scored=sum(score.scored for score in scores),
        utterances=tuple(rows),
    )


def build_streaming_report(
    rows: Sequence[StreamingUtterance],
    scores: Sequence[PairScore],
    *,
    strategy: str,
    requested_strategy: str,
    chunk_s: float,
    max_window_s: float | None,
    energy_source: str,
) -> StreamingReport:
    wer, cer = summarize_errors(scores)
    audio = sum(row.audio_s for row in rows)
    compute = sum(row.total_compute_s for row in rows)
    energy = sum_energy([row.energy_j for row in rows])
    chunk_latencies = [latency for row in rows for latency in row.chunk_latency_s]
    chunks = sum(row.chunks for row in rows)
    misses = sum(row.deadline_misses for row in rows)
    return StreamingReport(
        strategy=strategy,
        requested_strategy=requested_strategy,
        chunk_s=chunk_s,
        max_window_s=max_window_s,
        wer=wer,
        cer=cer,
        rtf_corpus=(compute / audio) if audio else 0.0,
        rtf=Distribution.from_values([row.rtf for row in rows]),
        simulated_lag_s=Distribution.from_values([row.simulated_lag_s for row in rows]),
        chunk_latency_s=Distribution.from_values(chunk_latencies),
        deadline_misses=misses,
        deadline_miss_rate=(misses / chunks) if chunks else 0.0,
        chunks=chunks,
        audio_s_total=audio,
        compute_s_total=compute,
        energy_j_total=energy,
        energy_j_per_audio_s=_energy_rate(energy, audio),
        energy_source=energy_source,
        utterances_scored=sum(score.scored for score in scores),
        utterances=tuple(rows),
    )


def format_summary(report: BenchmarkReport) -> str:
    """One screen of headline numbers."""
    lines = [
        f"engine: {report.engine}",
        f"data: {report.dataset}",
        f"utterances: {report.num_utterances}",
        f"normalizer: {report.normalizer}",
    ]
    if report.offline is not None:
        offline = report.offline
        lines.append(
            "offline: "
            f"WER {_pct(offline.wer.micro)}  CER {_pct(offline.cer.micro)}  "
            f"RTF {offline.rtf_corpus:.3f}  "
            f"latency p50 {offline.latency_s.p50:.3f}s  p90 {offline.latency_s.p90:.3f}s  "
            f"{_energy_text(offline.energy_j_total, offline.energy_j_per_audio_s, offline.energy_source)}"
        )
    if report.streaming is not None:
        streaming = report.streaming
        strategy = streaming.strategy
        if streaming.strategy != streaming.requested_strategy:
            strategy = f"{streaming.strategy}, requested {streaming.requested_strategy}"
        lines.append(
            f"streaming [{strategy} chunk {streaming.chunk_s:.3f}s]: "
            f"WER {_pct(streaming.wer.micro)}  CER {_pct(streaming.cer.micro)}  "
            f"RTF {streaming.rtf_corpus:.3f}  "
            f"lag p50 {streaming.simulated_lag_s.p50:.3f}s  "
            f"p90 {streaming.simulated_lag_s.p90:.3f}s  "
            f"chunk p50 {streaming.chunk_latency_s.p50:.3f}s  "
            f"deadline misses {_pct(streaming.deadline_miss_rate)}  "
            f"{_energy_text(streaming.energy_j_total, streaming.energy_j_per_audio_s, streaming.energy_source)}"
        )
    return "\n".join(lines)


def collect_environment() -> EnvironmentInfo:
    import importlib.metadata
    import platform

    import numpy

    def version(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    jiwer_version = version("jiwer")
    return EnvironmentInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=numpy.__version__,
        jiwer=jiwer_version or "",
        torch=version("torch"),
        whisper=version("openai-whisper"),
    )


def _pct(rate: float) -> str:
    return f"{rate * 100:.2f}%"


def _energy_rate(joules: float | None, audio_s: float) -> float | None:
    if joules is None or audio_s <= 0:
        return None
    return joules / audio_s


def _energy_text(joules: float | None, per_audio_s: float | None, source: str) -> str:
    if joules is None:
        return f"energy n/a ({source})"
    rate = "" if per_audio_s is None else f"  {per_audio_s:.3f} J/s"
    return f"energy {joules:.3f} J{rate} ({source})"
