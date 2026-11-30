"""WER and CER.

The headline rate is micro-averaged over the corpus: total edits divided by
the total number of reference words or characters. The macro rate is the
unweighted mean of the per-utterance rates. Empty references are reported on
the utterance and left out of both aggregates, so a hallucination on a blank
reference cannot dominate the corpus number.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jiwer

Normalizer = Callable[[str], str]

_WORDS = jiwer.Compose([jiwer.ReduceToListOfListOfWords()])
_CHARS = jiwer.Compose([jiwer.ReduceToListOfListOfChars()])


@dataclass(frozen=True)
class AlignmentCounts:
    hits: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def reference_count(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def add(self, other: "AlignmentCounts") -> "AlignmentCounts":
        return AlignmentCounts(
            hits=self.hits + other.hits,
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
        )


@dataclass(frozen=True)
class ErrorRate:
    micro: float
    macro: float
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    reference_count: int

    @classmethod
    def from_counts(cls, counts: AlignmentCounts, rates: Sequence[float]) -> "ErrorRate":
        micro = counts.edits / counts.reference_count if counts.reference_count else 0.0
        macro = sum(rates) / len(rates) if rates else 0.0
        return cls(
            micro=float(micro),
            macro=float(macro),
            hits=counts.hits,
            substitutions=counts.substitutions,
            deletions=counts.deletions,
            insertions=counts.insertions,
            reference_count=counts.reference_count,
        )


@dataclass(frozen=True)
class PairScore:
    wer: float
    cer: float
    scored: bool
    words: AlignmentCounts
    chars: AlignmentCounts


def score_pair(
    reference: str,
    hypothesis: str,
    normalizer: Normalizer | None = None,
) -> PairScore:
    """Score one reference/hypothesis pair after normalization.

    A missing normalizer still lowercases and strips both strings. A provided
    normalizer runs first; lowercase and strip stay as the floor.
    """
    normalize = normalizer or (lambda text: text)
    reference_n = normalize(reference).lower().strip()
    hypothesis_n = normalize(hypothesis).lower().strip()
    if reference_n == "":
        rate = 0.0 if hypothesis_n == "" else 1.0
        empty = AlignmentCounts()
        return PairScore(wer=rate, cer=rate, scored=False, words=empty, chars=empty)

    words_out = jiwer.process_words(
        reference_n,
        hypothesis_n,
        reference_transform=_WORDS,
        hypothesis_transform=_WORDS,
    )
    chars_out = jiwer.process_characters(
        reference_n,
        hypothesis_n,
        reference_transform=_CHARS,
        hypothesis_transform=_CHARS,
    )
    return PairScore(
        wer=float(words_out.wer),
        cer=float(chars_out.cer),
        scored=True,
        words=_counts(words_out),
        chars=_counts(chars_out),
    )


def summarize_errors(scores: Sequence[PairScore]) -> tuple[ErrorRate, ErrorRate]:
    """Aggregate per-utterance scores into corpus WER and CER."""
    scored = [score for score in scores if score.scored]
    words = AlignmentCounts()
    chars = AlignmentCounts()
    for score in scored:
        words = words.add(score.words)
        chars = chars.add(score.chars)
    return (
        ErrorRate.from_counts(words, [score.wer for score in scored]),
        ErrorRate.from_counts(chars, [score.cer for score in scored]),
    )


def _counts(output: object) -> AlignmentCounts:
    return AlignmentCounts(
        hits=int(getattr(output, "hits")),
        substitutions=int(getattr(output, "substitutions")),
        deletions=int(getattr(output, "deletions")),
        insertions=int(getattr(output, "insertions")),
    )
