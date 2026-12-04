"""Text normalization applied before WER and CER.

Published Whisper numbers use ``EnglishTextNormalizer``. It is selected when
openai-whisper is installed. Otherwise a smaller English normalizer is used,
and the report records which one ran so the two are not mixed up later.
"""

import re
from typing import Protocol

_PUNCTUATION = re.compile(r"[^a-z0-9'\s]+")
_SPACES = re.compile(r"\s+")


class TextNormalizer(Protocol):
    name: str

    def __call__(self, text: str) -> str:
        """Return the normalized transcript."""


class BasicEnglishNormalizer:
    """Lowercase English text and drop punctuation outside apostrophes."""

    name = "basic-english"

    def __call__(self, text: str) -> str:
        cleaned = text.lower().replace("’", "'")
        cleaned = _PUNCTUATION.sub(" ", cleaned)
        return _SPACES.sub(" ", cleaned).strip()


class WhisperEnglishNormalizer:
    """Official Whisper English normalizer."""

    name = "whisper-english"

    def __init__(self) -> None:
        from whisper.normalizers import EnglishTextNormalizer

        self._normalize = EnglishTextNormalizer()

    def __call__(self, text: str) -> str:
        return self._normalize(text)


def resolve_normalizer() -> TextNormalizer:
    """Prefer Whisper's normalizer so WER stays comparable with published numbers."""
    try:
        return WhisperEnglishNormalizer()
    except ImportError:
        return BasicEnglishNormalizer()
