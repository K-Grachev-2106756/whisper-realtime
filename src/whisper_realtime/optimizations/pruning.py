"""Modular structured attention-head pruning step."""

from dataclasses import dataclass

from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    pruning_strategy,
)
from whisper_realtime.optimizations.base import OptimizationStep


@dataclass(frozen=True)
class HeadPruning(OptimizationStep):
    """Prune Whisper attention heads before Torch, OpenVINO, or ONNX execution."""

    strategy: str = "custom"
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO
    decoder_keep_ratio: float = DECODER_KEEP_RATIO

    def __post_init__(self) -> None:
        resolved = pruning_strategy(self.strategy)
        if resolved is None:
            raise ValueError("HeadPruning requires a valid pruning strategy")
        if not (0.0 < self.encoder_keep_ratio <= 1.0):
            raise ValueError(f"encoder_keep_ratio must be in (0, 1], got {self.encoder_keep_ratio}")
        if not (0.0 < self.decoder_keep_ratio <= 1.0):
            raise ValueError(f"decoder_keep_ratio must be in (0, 1], got {self.decoder_keep_ratio}")
        object.__setattr__(self, "strategy", resolved)
        object.__setattr__(self, "name", f"prune-{resolved}")
        object.__setattr__(self, "category", "pruning")
