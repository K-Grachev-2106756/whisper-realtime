"""One labeled utterance ready for the benchmark."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Utterance:
    id: str
    samples: np.ndarray
    sample_rate: int
    text: str

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        audio = np.asarray(self.samples)
        if audio.ndim != 1:
            raise ValueError("Utterance.samples must be a mono 1-D array")
        if audio.dtype != np.float32 or not audio.flags.c_contiguous:
            audio = np.ascontiguousarray(audio, dtype=np.float32)
            object.__setattr__(self, "samples", audio)

    @property
    def duration_s(self) -> float:
        return len(self.samples) / float(self.sample_rate)
