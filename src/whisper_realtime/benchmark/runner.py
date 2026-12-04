"""Run offline and streaming evaluation against one recognizer.

Chunks are fed strictly in order. The next portion starts only after the
current ``push`` returns, so the timing matches a single CPU consuming a
realtime stream. Dataset decoding and resampling happen before the timer.
"""

import resource
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE, iter_chunks, prepare_waveform
from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.report import (
    BenchmarkReport,
    OfflineUtterance,
    StreamingUtterance,
    build_offline_report,
    build_streaming_report,
    collect_environment,
)
from whisper_realtime.data.samples import Utterance
from whisper_realtime.engines.base import engine_details
from whisper_realtime.metrics.energy import accelerator, device_name, open_energy_meter, sum_energy
from whisper_realtime.metrics.scoring import PairScore, score_pair
from whisper_realtime.metrics.text import resolve_normalizer
from whisper_realtime.metrics.latency import simulate_sequential_lag
from whisper_realtime.streaming.session import open_session

Progress = Callable[[str], None] | None


def run_benchmark(
    recognizer: Any,
    utterances: Sequence[Utterance],
    config: BenchmarkConfig | None = None,
    *,
    normalizer: Any = None,
    dataset: str = "custom",
    metadata: dict[str, Any] | None = None,
    progress: Progress = None,
    energy_meter: Any = None,
) -> BenchmarkReport:
    """Evaluate ``recognizer`` and return WER, CER, latency, and energy.

    ``recognizer`` must implement ``transcribe``. When it also implements
    ``open_stream``, the streaming pass uses that session. Otherwise each
    portion is handed to a stock strategy, which calls ``transcribe``.
    """
    if not utterances:
        raise ValueError("benchmark dataset is empty")
    config = config or BenchmarkConfig()
    normalizer = normalizer or resolve_normalizer()
    meter = energy_meter if energy_meter is not None else open_energy_meter(recognizer)
    prepared = [_prepare(utterance) for utterance in utterances]
    if config.warmup:
        _log(progress, "warmup")
        _warmup(recognizer, config)

    offline = None
    streaming = None
    if "offline" in config.modes:
        offline = _run_offline(recognizer, prepared, normalizer, meter, progress)
    if "streaming" in config.modes:
        streaming = _run_streaming(recognizer, prepared, config, normalizer, meter, progress)

    return BenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        engine=str(recognizer.name),
        dataset=dataset,
        normalizer=str(getattr(normalizer, "name", normalizer.__class__.__name__)),
        num_utterances=len(prepared),
        energy_device=accelerator(recognizer),
        energy_source=str(getattr(meter, "source", "unavailable")),
        energy_note=getattr(meter, "note", None),
        offline=offline,
        streaming=streaming,
        config=config,
        engine_info=engine_details(recognizer),
        metadata=dict(metadata or {}),
        environment=collect_environment(),
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024 ** 2 if sys.platform == "darwin" else 1024),
        peak_cuda_allocated_mib=_peak_cuda_allocated_mib(recognizer),
    )


def _peak_cuda_allocated_mib(recognizer: Any) -> float | None:
    device = device_name(recognizer)
    if not device.startswith("cuda") or not getattr(recognizer, "uses_torch_cuda_allocator", False):
        return None
    import torch

    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def _prepare(utterance: Utterance) -> Utterance:
    samples = prepare_waveform(utterance.samples, utterance.sample_rate)
    if samples is utterance.samples and utterance.sample_rate == TARGET_SAMPLE_RATE:
        return utterance
    return Utterance(utterance.id, samples, TARGET_SAMPLE_RATE, utterance.text)


def _warmup(recognizer: Any, config: BenchmarkConfig) -> None:
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    recognizer.transcribe(silence, TARGET_SAMPLE_RATE)
    if "streaming" in config.modes:
        session = open_session(
            recognizer,
            strategy=config.streaming_strategy,
            max_window_s=config.max_window_s,
        )
        session.reset()
        session.push(silence, TARGET_SAMPLE_RATE)
        session.finish()


def _run_offline(recognizer: Any, utterances: Sequence[Utterance], normalizer: Any, meter: Any, progress: Progress):
    _log(progress, f"offline: {len(utterances)} utterances")
    rows: list[OfflineUtterance] = []
    scores: list[PairScore] = []
    total = len(utterances)
    for index, utterance in enumerate(utterances, start=1):
        _log(progress, f"offline {index}/{total} {utterance.id}")
        hypothesis, latency_s, energy_j = _transcribe_full(recognizer, utterance, meter)
        score = score_pair(utterance.text, hypothesis, normalizer)
        scores.append(score)
        audio_s = utterance.duration_s
        rows.append(
            OfflineUtterance(
                id=utterance.id,
                reference=utterance.text,
                hypothesis=hypothesis,
                audio_s=audio_s,
                latency_s=latency_s,
                rtf=(latency_s / audio_s) if audio_s else 0.0,
                energy_j=energy_j,
                wer=score.wer,
                cer=score.cer,
            )
        )
    return build_offline_report(rows, scores, energy_source=str(getattr(meter, "source", "unavailable")))


def _run_streaming(
    recognizer: Any,
    utterances: Sequence[Utterance],
    config: BenchmarkConfig,
    normalizer: Any,
    meter: Any,
    progress: Progress,
):
    _log(progress, f"streaming: {len(utterances)} utterances, chunk {config.chunk_s:.3f}s")
    rows: list[StreamingUtterance] = []
    scores: list[PairScore] = []
    strategy_name: str | None = None
    max_window_s: float | None = None
    total = len(utterances)
    for index, utterance in enumerate(utterances, start=1):
        _log(progress, f"streaming {index}/{total} {utterance.id}")
        session = open_session(
            recognizer,
            strategy=config.streaming_strategy,
            max_window_s=config.max_window_s,
        )
        session.reset()
        if strategy_name is None:
            strategy_name = str(getattr(session, "strategy_name", "custom"))
            max_window_s = getattr(session, "max_window_s", None)
        row = _stream_utterance(session, utterance, config.chunk_s, normalizer, meter)
        rows.append(row.utterance)
        scores.append(row.score)
    return build_streaming_report(
        rows,
        scores,
        strategy=strategy_name or config.streaming_strategy,
        requested_strategy=config.streaming_strategy,
        chunk_s=config.chunk_s,
        max_window_s=max_window_s,
        energy_source=str(getattr(meter, "source", "unavailable")),
    )


class _Streamed:
    def __init__(self, utterance: StreamingUtterance, score: PairScore) -> None:
        self.utterance = utterance
        self.score = score


def _stream_utterance(session: Any, utterance: Utterance, chunk_s: float, normalizer: Any, meter: Any) -> _Streamed:
    chunk_audio: list[float] = []
    chunk_latency: list[float] = []
    energies: list[float | None] = []
    if utterance.samples.size:
        for chunk in iter_chunks(utterance.samples, utterance.sample_rate, chunk_s):
            try:
                _, latency_s, energy_j = _measure(
                    meter,
                    lambda samples=chunk: session.push(samples, utterance.sample_rate),
                )
            except Exception as exc:
                raise RuntimeError(f"streaming failed for utterance {utterance.id}") from exc
            chunk_audio.append(len(chunk) / float(utterance.sample_rate))
            chunk_latency.append(latency_s)
            energies.append(energy_j)
    try:
        hypothesis, flush_s, flush_j = _measure(meter, session.finish)
    except Exception as exc:
        raise RuntimeError(f"streaming failed for utterance {utterance.id}") from exc
    energies.append(flush_j)
    hypothesis = _as_text(hypothesis, utterance.id)
    schedule = simulate_sequential_lag(chunk_audio, chunk_latency)
    audio_s = utterance.duration_s
    total_compute_s = schedule.total_compute_s + flush_s
    score = score_pair(utterance.text, hypothesis, normalizer)
    return _Streamed(
        StreamingUtterance(
            id=utterance.id,
            reference=utterance.text,
            hypothesis=hypothesis,
            audio_s=audio_s,
            total_compute_s=total_compute_s,
            flush_s=flush_s,
            rtf=(total_compute_s / audio_s) if audio_s else 0.0,
            energy_j=sum_energy(energies),
            simulated_lag_s=schedule.simulated_lag_s + flush_s,
            deadline_misses=schedule.deadline_misses,
            chunks=len(chunk_latency),
            wer=score.wer,
            cer=score.cer,
            chunk_audio_s=tuple(chunk_audio),
            chunk_latency_s=tuple(chunk_latency),
        ),
        score,
    )


def _transcribe_full(recognizer: Any, utterance: Utterance, meter: Any) -> tuple[str, float, float | None]:
    if utterance.samples.size == 0:
        return "", 0.0, 0.0
    try:
        hypothesis, latency_s, energy_j = _measure(
            meter,
            lambda: recognizer.transcribe(utterance.samples, utterance.sample_rate),
        )
    except Exception as exc:
        raise RuntimeError(f"transcription failed for utterance {utterance.id}") from exc
    return _as_text(hypothesis, utterance.id), latency_s, energy_j


def _measure(meter: Any, call: Callable[[], Any]) -> tuple[Any, float, float | None]:
    with meter.measure() as capture:
        start = time.perf_counter()
        value = call()
        latency_s = time.perf_counter() - start
    return value, latency_s, capture.joules


def _as_text(value: object, utterance_id: str) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"utterance {utterance_id}: transcript must be str, got {type(value).__name__}"
        )
    return value


def _log(progress: Progress, message: str) -> None:
    if progress is not None:
        progress(message)
