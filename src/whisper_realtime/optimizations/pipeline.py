"""Composable ``OptimizationPipeline`` and step-name parser."""

from collections.abc import Sequence
from typing import Any

from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    PRUNING_STRATEGIES,
)
from whisper_realtime.optimizations.base import OptimizationStep, PipelineOptions, PipelineResult
from whisper_realtime.optimizations.onnx_ops import (
    OnnxBackend,
    OnnxQuantization,
    build_onnx_pipeline,
)
from whisper_realtime.optimizations.openvino_ops import (
    OpenVINOBackend,
    OpenVINOGeluFusion,
    OpenVINOQuantization,
    build_openvino_pipeline,
)
from whisper_realtime.optimizations.pruning import HeadPruning
from whisper_realtime.optimizations.torch_ops import (
    DEFAULT_WINDOW_MARGIN_S,
    DEFAULT_WINDOW_OVERLAP_S,
    EncoderWindow,
    TorchBackend,
    TorchCompile,
    TorchQuantization,
    build_torch_pipeline,
)


class OptimizationPipeline:
    """Validate and execute a composable list of Whisper optimization modules."""

    def __init__(self, steps: Sequence[OptimizationStep]) -> None:
        self.steps: tuple[OptimizationStep, ...] = tuple(steps)
        self._resolved = _validate_and_group(self.steps)

    @property
    def backend(self) -> OptimizationStep:
        return self._resolved["backend"]

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend.name,
            "steps": [step.describe() for step in self.steps],
        }

    def build(self, options: PipelineOptions | None = None, **kwargs: Any) -> PipelineResult:
        opts = options if options is not None else PipelineOptions(**kwargs)
        recipe = self.describe()
        backend = self._resolved["backend"]
        pruning = self._resolved["pruning"]

        if isinstance(backend, TorchBackend):
            return build_torch_pipeline(
                opts,
                backend=backend,
                pruning=pruning,
                quantization=self._resolved["torch_quantization"],
                compile_step=self._resolved["torch_compile"],
                window=self._resolved["encoder_window"],
                recipe=recipe,
            )
        if isinstance(backend, OpenVINOBackend):
            return build_openvino_pipeline(
                opts,
                backend=backend,
                pruning=pruning,
                quantization=self._resolved["openvino_quantization"],
                gelu_fusion=self._resolved["openvino_gelu_fusion"],
                window=self._resolved["encoder_window"],
                recipe=recipe,
            )
        if isinstance(backend, OnnxBackend):
            return build_onnx_pipeline(
                opts,
                backend=backend,
                pruning=pruning,
                quantization=self._resolved["onnx_quantization"],
                window=self._resolved["encoder_window"],
                recipe=recipe,
            )
        raise TypeError(f"Unsupported backend step: {backend!r}")


def _validate_and_group(steps: tuple[OptimizationStep, ...]) -> dict[str, Any]:
    grouped: dict[str, Any] = {
        "backend": None,
        "pruning": None,
        "torch_quantization": None,
        "torch_compile": None,
        "encoder_window": None,
        "openvino_quantization": None,
        "openvino_gelu_fusion": None,
        "onnx_quantization": None,
    }
    for step in steps:
        if not isinstance(step, OptimizationStep):
            raise TypeError(f"Expected OptimizationStep, got {type(step).__name__}")
        category = step.category
        if category not in grouped:
            raise ValueError(f"Unknown optimization step category: {category!r}")
        if grouped[category] is not None:
            raise ValueError(
                f"Duplicate {category} steps: {grouped[category].name} and {step.name}"
            )
        grouped[category] = step

    backend = grouped["backend"]
    if backend is None:
        if grouped["openvino_quantization"] is not None or grouped["openvino_gelu_fusion"] is not None:
            backend = OpenVINOBackend()
        elif grouped["onnx_quantization"] is not None:
            backend = OnnxBackend(dtype="fp32")
        else:
            backend = TorchBackend()
        grouped["backend"] = backend

    if isinstance(backend, TorchBackend):
        if (
            grouped["openvino_quantization"] is not None
            or grouped["openvino_gelu_fusion"] is not None
            or grouped["onnx_quantization"] is not None
        ):
            raise ValueError("OpenVINO and ONNX optimization steps require their matching backend")
    elif isinstance(backend, OpenVINOBackend):
        for forbidden in ("torch_quantization", "torch_compile", "onnx_quantization"):
            if grouped[forbidden] is not None:
                raise ValueError(
                    f"{grouped[forbidden].name} cannot be combined with OpenVINOBackend"
                )
        if grouped["encoder_window"] is not None and grouped["encoder_window"].window == "adaptive":
            raise ValueError(
                "window-adaptive cannot be combined with OpenVINOBackend (use window-20 or window-30)"
            )
    elif isinstance(backend, OnnxBackend):
        for forbidden in (
            "torch_quantization",
            "torch_compile",
            "openvino_quantization",
            "openvino_gelu_fusion",
        ):
            if grouped[forbidden] is not None:
                raise ValueError(
                    f"{grouped[forbidden].name} cannot be combined with OnnxBackend"
                )
        if grouped["encoder_window"] is not None and grouped["encoder_window"].window == "adaptive":
            raise ValueError(
                "window-adaptive cannot be combined with OnnxBackend (use window-20 or window-30)"
            )
    return grouped


KNOWN_STEP_NAMES = (
    "torch",
    "torch-fp16",
    "torch-precast-fp16",
    "torch-int8",
    "torch-int4",
    "torch-dynamic-int8",
    "torch-encoder-int8",
    "torch-decoder-int8",
    "compile",
    "no-compile",
    "window-30",
    "window-20",
    "window-adaptive",
    "prune",
    *(f"prune-{s}" for s in PRUNING_STRATEGIES),
    "openvino",
    "openvino-fp32",
    "openvino-fp16",
    "ov-int8",
    "ov-int4",
    "ov-int8-int4",
    "ov-int4-int8",
    "gelu-fuse",
    "onnx",
    "onnx-fp32",
    "onnx-fp16",
    "onnx-bf16",
    "onnx-int8",
    "onnx-static-int8",
    "onnx-dynamic-int8",
)


def parse_steps(
    names: Sequence[str],
    *,
    prune_strategy: str = "custom",
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
    ov_scheme: str = "symmetric",
    window_overlap_s: float = DEFAULT_WINDOW_OVERLAP_S,
    window_margin_s: float = DEFAULT_WINDOW_MARGIN_S,
) -> list[OptimizationStep]:
    """Parse human-friendly step tokens into ``OptimizationStep`` instances."""
    tokens: list[str] = []
    for raw in names:
        for part in str(raw).split(","):
            token = part.strip().lower()
            if token:
                tokens.append(token)
    if not tokens:
        raise ValueError("Provide at least one optimization step")

    steps: list[OptimizationStep] = []
    for token in tokens:
        if token == "torch":
            steps.append(TorchBackend())
        elif token == "torch-fp16":
            steps.append(TorchBackend(fp16=True))
        elif token == "torch-precast-fp16":
            steps.append(TorchBackend(fp16=True, precast_fp16=True))
        elif token in ("torch-int8", "torch-static-int8"):
            steps.append(TorchQuantization("static-int8"))
        elif token in ("torch-int4", "torch-static-int4"):
            steps.append(TorchQuantization("static-int4"))
        elif token == "torch-dynamic-int8":
            steps.append(TorchQuantization("dynamic-int8"))
        elif token == "torch-encoder-int8":
            steps.append(TorchQuantization("encoder-static-int8"))
        elif token == "torch-decoder-int8":
            steps.append(TorchQuantization("decoder-static-int8"))
        elif token == "compile":
            steps.append(TorchCompile(True))
        elif token == "no-compile":
            steps.append(TorchCompile(False))
        elif token in ("window-30", "window-20", "window-adaptive"):
            steps.append(
                EncoderWindow(
                    token.removeprefix("window-"),
                    overlap_s=window_overlap_s,
                    margin_s=window_margin_s,
                )
            )
        elif token == "prune":
            steps.append(
                HeadPruning(
                    strategy=prune_strategy,
                    encoder_keep_ratio=encoder_keep_ratio,
                    decoder_keep_ratio=decoder_keep_ratio,
                )
            )
        elif token.startswith("prune-"):
            steps.append(
                HeadPruning(
                    strategy=token.removeprefix("prune-"),
                    encoder_keep_ratio=encoder_keep_ratio,
                    decoder_keep_ratio=decoder_keep_ratio,
                )
            )
        elif token == "openvino":
            steps.append(OpenVINOBackend(weight_format="fp16"))
        elif token in ("openvino-fp32", "openvino-fp16"):
            steps.append(OpenVINOBackend(weight_format=token.removeprefix("openvino-")))
        elif token == "ov-int8":
            steps.append(OpenVINOQuantization(encoder="int8", decoder="int8", scheme=ov_scheme))
        elif token == "ov-int4":
            steps.append(OpenVINOQuantization(encoder="int4", decoder="int4", scheme=ov_scheme))
        elif token == "ov-int8-int4":
            steps.append(OpenVINOQuantization(encoder="int8", decoder="int4", scheme=ov_scheme))
        elif token == "ov-int4-int8":
            steps.append(OpenVINOQuantization(encoder="int4", decoder="int8", scheme=ov_scheme))
        elif token in ("gelu-fuse", "gelu", "fuse-gelu"):
            steps.append(OpenVINOGeluFusion())
        elif token in ("onnx", "onnx-fp32"):
            steps.append(OnnxBackend(dtype="fp32"))
        elif token == "onnx-fp16":
            steps.append(OnnxBackend(dtype="fp16"))
        elif token == "onnx-bf16":
            steps.append(OnnxBackend(dtype="bf16"))
        elif token in ("onnx-int8", "onnx-static-int8"):
            steps.append(OnnxQuantization("static-int8"))
        elif token == "onnx-dynamic-int8":
            steps.append(OnnxQuantization("dynamic-int8"))
        else:
            known = ", ".join(KNOWN_STEP_NAMES)
            raise ValueError(f"Unknown optimization step {token!r}. Known steps: {known}")
    return steps
