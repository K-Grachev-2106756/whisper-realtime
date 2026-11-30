import pytest

from whisper_realtime.metrics.latency import Distribution, simulate_sequential_lag
from whisper_realtime.metrics.scoring import score_pair, summarize_errors
from whisper_realtime.metrics.text import BasicEnglishNormalizer


def identity(text: str) -> str:
    return text


def test_corpus_wer_is_micro_averaged():
    first = score_pair("a b c", "a x c", identity)
    second = score_pair("a b", "a b", identity)
    wer, cer = summarize_errors([first, second])
    assert first.wer == pytest.approx(1 / 3)
    assert wer.micro == pytest.approx(0.2)
    assert wer.macro == pytest.approx((1 / 3) / 2)
    assert wer.hits == 4
    assert wer.substitutions == 1
    assert cer.micro == pytest.approx(1 / 8)


def test_empty_reference_stays_out_of_the_corpus_rate():
    scored = score_pair("a b", "a b", identity)
    blank = score_pair("", "hallucination", identity)
    empty = score_pair("", "", identity)
    wer, _cer = summarize_errors([scored, blank, empty])
    assert blank.scored is False
    assert blank.wer == 1.0
    assert empty.wer == 0.0
    assert wer.micro == 0.0
    assert wer.reference_count == 2


def test_missing_normalizer_still_ignores_case_and_outer_space():
    score = score_pair("  Hello World  ", "hello world")
    assert score.wer == 0.0
    assert score.cer == 0.0


def test_basic_normalizer_makes_punctuation_and_case_match():
    normalizer = BasicEnglishNormalizer()
    assert normalizer("Hello, World!") == "hello world"
    score = score_pair("Hello, World!", "hello world", normalizer)
    assert score.wer == 0.0
    assert score.cer == 0.0


def test_percentile_uses_linear_rank():
    summary = Distribution.from_values([1, 2, 3, 4])
    assert summary.mean == pytest.approx(2.5)
    assert summary.p50 == pytest.approx(2.5)
    assert summary.p90 == pytest.approx(3.7)
    assert summary.max == pytest.approx(4)


def test_simulated_lag_includes_backlog():
    caught_up = simulate_sequential_lag([1.0, 1.0], [0.4, 1.5])
    assert caught_up.simulated_lag_s == pytest.approx(1.5)
    assert caught_up.deadline_misses == 1
    assert caught_up.chunk_lag_s == pytest.approx((0.4, 1.5))
    assert caught_up.total_compute_s == pytest.approx(1.9)

    backlog = simulate_sequential_lag([1.0, 1.0], [2.0, 0.1])
    assert backlog.simulated_lag_s == pytest.approx(1.1)
    assert backlog.deadline_misses == 1
    assert backlog.chunk_lag_s == pytest.approx((2.0, 1.1))
    assert backlog.total_compute_s == pytest.approx(2.1)


def test_simulated_lag_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        simulate_sequential_lag([1.0], [0.2, 0.2])
