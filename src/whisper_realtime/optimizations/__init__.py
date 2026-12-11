"""Modular Whisper optimization steps and composable pipeline."""

from whisper_realtime.optimizations.base import (
    OptimizationStep,
    PipelineOptions,
    PipelineResult,
)
from whisper_realtime.optimizations.onnx_ops import OnnxBackend, OnnxQuantization
from whisper_realtime.optimizations.openvino_ops import (
    OpenVINOBackend,
    OpenVINOGeluFusion,
    OpenVINOQuantization,
)
from whisper_realtime.optimizations.pipeline import (
    KNOWN_STEP_NAMES,
    OptimizationPipeline,
    parse_steps,
)
from whisper_realtime.optimizations.pruning import HeadPruning
from whisper_realtime.optimizations.torch_ops import (
    DEFAULT_WINDOW_MARGIN_S,
    DEFAULT_WINDOW_OVERLAP_S,
    ENCODER_WINDOWS,
    EncoderWindow,
    EncoderWindowEngine,
    TorchBackend,
    TorchCompile,
    TorchQuantization,
    merge_overlapped_texts,
)

__all__ = [
    "DEFAULT_WINDOW_MARGIN_S",
    "DEFAULT_WINDOW_OVERLAP_S",
    "ENCODER_WINDOWS",
    "EncoderWindow",
    "EncoderWindowEngine",
    "merge_overlapped_texts",
    "HeadPruning",
    "KNOWN_STEP_NAMES",
    "OnnxBackend",
    "OnnxQuantization",
    "OpenVINOBackend",
    "OpenVINOGeluFusion",
    "OpenVINOQuantization",
    "OptimizationPipeline",
    "OptimizationStep",
    "PipelineOptions",
    "PipelineResult",
    "TorchBackend",
    "TorchCompile",
    "TorchQuantization",
    "parse_steps",
]
