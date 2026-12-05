import numpy as np
import pytest

from whisper_realtime.streaming.session import StreamingSession
from whisper_realtime.streaming.strategies import (
    GrowingBuffer,
    IndependentChunks,
    create_strategy,
)


class Recorder:
    name = "recorder"

    def __init__(self):
        self.seen: list[np.ndarray] = []

    def transcribe(self, samples, sample_rate):
        self.seen.append(np.array(samples, copy=True))
        return f"n{len(samples)}"


def test_independent_chunks_concatenate_text_and_reset():
    engine = Recorder()
    strategy = IndependentChunks()
    first = strategy.feed(np.array([1, 1], dtype=np.float32), 16_000, engine)
    second = strategy.feed(np.array([2, 2], dtype=np.float32), 16_000, engine)
    assert first == "n2"
    assert second == "n2 n2"
    assert strategy.finish(engine) == "n2 n2"
    assert [len(item) for item in engine.seen] == [2, 2]
    strategy.reset()
    assert strategy.finish(engine) == ""


def test_growing_buffer_redecodes_the_whole_utterance():
    engine = Recorder()
    strategy = GrowingBuffer()
    strategy.feed(np.array([1, 2], dtype=np.float32), 16_000, engine)
    hypothesis = strategy.feed(np.array([3, 4], dtype=np.float32), 16_000, engine)
    assert hypothesis == "n4"
    np.testing.assert_array_equal(engine.seen[1], np.array([1, 2, 3, 4], dtype=np.float32))


def test_growing_buffer_can_keep_only_the_tail():
    engine = Recorder()
    strategy = GrowingBuffer(max_window_s=4.0)
    strategy.feed(np.array([1, 1, 1], dtype=np.float32), 1, engine)
    strategy.feed(np.array([2, 2, 2], dtype=np.float32), 1, engine)
    np.testing.assert_array_equal(engine.seen[0], np.array([1, 1, 1], dtype=np.float32))
    np.testing.assert_array_equal(engine.seen[1], np.array([1, 2, 2, 2], dtype=np.float32))


def test_session_rejects_a_sample_rate_change():
    session = StreamingSession(Recorder(), IndependentChunks())
    session.push(np.zeros(4, dtype=np.float32), 16_000)
    with pytest.raises(ValueError, match="sample rate"):
        session.push(np.zeros(4, dtype=np.float32), 8_000)


def test_session_reset_drops_the_previous_hypothesis():
    session = StreamingSession(Recorder(), IndependentChunks())
    session.push(np.ones(4, dtype=np.float32), 16_000)
    session.reset()
    assert session.finish() == ""


def test_max_window_is_rejected_for_independent_chunks():
    with pytest.raises(ValueError, match="growing-buffer"):
        create_strategy("independent", max_window_s=5.0)
