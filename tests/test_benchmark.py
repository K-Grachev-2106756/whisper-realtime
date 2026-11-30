import numpy as np
import pytest

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.runner import run_benchmark
from whisper_realtime.data.samples import Utterance
from whisper_realtime.metrics.text import BasicEnglishNormalizer
from whisper_realtime.streaming.adapter import StreamingAdapter


class Repeat:
    name = "repeat"

    def __init__(self):
        self.lengths: list[int] = []

    def transcribe(self, samples, sample_rate):
        self.lengths.append(len(samples))
        return "hello"


class Native:
    name = "native"

    def __init__(self):
        self.full = 0
        self.pushes = 0

    def transcribe(self, samples, sample_rate):
        self.full += 1
        return "full"

    def open_stream(self):
        parent = self

        class Session:
            strategy_name = "native-decoder"
            max_window_s = None

            def reset(self):
                return None

            def push(self, samples, sample_rate):
                parent.pushes += 1
                return "stream"

            def finish(self):
                return "stream"

        return Session()


class Lengths:
    name = "lengths"

    def __init__(self):
        self.seen: list[int] = []

    def transcribe(self, samples, sample_rate):
        self.seen.append(len(samples))
        return str(len(samples))


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        run_benchmark(Repeat(), [], BenchmarkConfig(warmup=False))


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="chunk_s"):
        BenchmarkConfig(chunk_s=0)


def test_offline_and_streaming_use_the_same_engine_contract():
    engine = Repeat()
    utterance = Utterance(
        "a",
        np.zeros(3 * 16_000, dtype=np.float32),
        16_000,
        "Hello Hello Hello",
    )
    report = run_benchmark(
        engine,
        [utterance],
        BenchmarkConfig(chunk_s=1.0, warmup=False),
        normalizer=BasicEnglishNormalizer(),
        dataset="toy",
    )
    assert engine.lengths == [48_000, 16_000, 16_000, 16_000]
    assert report.offline is not None
    assert report.streaming is not None
    assert report.offline.wer.micro == pytest.approx(2 / 3)
    assert report.streaming.wer.micro == pytest.approx(0.0)
    assert report.streaming.chunks == 3
    assert report.streaming.strategy == "independent"
    assert report.streaming.utterances[0].hypothesis == "hello hello hello"
    assert report.normalizer == "basic-english"


def test_open_stream_replaces_the_stock_strategy():
    native = Native()
    utterance = Utterance("u", np.zeros(16_000, dtype=np.float32), 16_000, "Stream")
    report = run_benchmark(
        native,
        [utterance],
        BenchmarkConfig(
            chunk_s=0.5,
            streaming_strategy="growing-buffer",
            warmup=False,
        ),
        normalizer=BasicEnglishNormalizer(),
    )
    assert native.full == 1
    assert native.pushes == 2
    assert report.streaming is not None
    assert report.streaming.strategy == "native-decoder"
    assert report.streaming.requested_strategy == "growing-buffer"
    assert report.streaming.utterances[0].hypothesis == "stream"
    assert report.offline is not None
    assert report.offline.utterances[0].hypothesis == "full"
    assert report.streaming.wer.micro == pytest.approx(0.0)
    assert report.offline.wer.micro == pytest.approx(1.0)


def test_streaming_adapter_keeps_its_own_strategy():
    engine = Lengths()
    adapter = StreamingAdapter(engine, strategy="independent")
    utterance = Utterance("u", np.zeros(4, dtype=np.float32), 16_000, "2 2")
    report = run_benchmark(
        adapter,
        [utterance],
        BenchmarkConfig(
            modes=("streaming",),
            chunk_s=2 / 16_000,
            streaming_strategy="growing-buffer",
            warmup=False,
        ),
        normalizer=BasicEnglishNormalizer(),
    )
    assert engine.seen == [2, 2]
    assert report.offline is None
    assert report.streaming is not None
    assert report.streaming.strategy == "independent"
    assert report.streaming.utterances[0].hypothesis == "2 2"
    assert report.streaming.wer.micro == pytest.approx(0.0)
