"""Modular PyTorch Whisper backend and optimization steps."""

import gc
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines.base import engine_details
from whisper_realtime.engines.openai_whisper import (
    QUANTIZATION_TARGETS,
    OpenAIWhisperEngine,
)
from whisper_realtime.engines.quant_whisper import QuantizationWhisperEngine
from whisper_realtime.optimizations.base import OptimizationStep, PipelineOptions, PipelineResult
from whisper_realtime.optimizations.pruning import HeadPruning
from whisper_realtime.quant_models import (
    QUANT_SCHEMES,
    check_quantization,
    write_export_meta,
)
from whisper_realtime.static_quant import (
    linear_module_names,
    load_fp32_whisper,
    observe_linears,
    quantize_observed,
    save_quantized_weights,
    weights_path,
)
from whisper_realtime.torch_pruning import apply_pruned_heads, select_torch_heads

ALL_TORCH_QUANT_SCHEMES = tuple(QUANTIZATION_TARGETS) + QUANT_SCHEMES
ENCODER_WINDOWS = ("30", "20", "adaptive")
DEFAULT_WINDOW_OVERLAP_S = 2.0
DEFAULT_WINDOW_MARGIN_S = 3.0
_WHISPER_HOP_LENGTH = 160
_WORD_CLEAN_RE = re.compile(r"[^a-z0-9']+")


def _norm_word(token: str) -> str:
    return _WORD_CLEAN_RE.sub("", token.lower())


def merge_overlapped_texts(left: str, right: str, *, max_overlap_words: int = 12) -> str:
    """Merge two overlapped window transcripts by deduplicating their shared boundary words.

    Handles case/punctuation differences and recovers from a single clipped word
    at the very end of ``left`` or the very start of ``right``.
    """
    left_clean = left.strip()
    right_clean = right.strip()
    if not left_clean:
        return right_clean
    if not right_clean:
        return left_clean

    left_words = left_clean.split()
    right_words = right_clean.split()
    left_norm = [_norm_word(w) for w in left_words]
    right_norm = [_norm_word(w) for w in right_words]
    limit = min(len(left_words), len(right_words), max_overlap_words)

    # 1. Exact suffix/prefix match (prefer longest multi-word overlap)
    for k in range(limit, 0, -1):
        if left_norm[-k:] == right_norm[:k] and any(left_norm[-k:]):
            return " ".join(left_words + right_words[k:])

    # 2. Clipped last word in `left`: match left[:-1] suffix against right prefix (k >= 2)
    if len(left_words) >= 3 and len(right_words) >= 2:
        clipped_limit = min(len(left_words) - 1, len(right_words), max_overlap_words)
        for k in range(clipped_limit, 1, -1):
            if left_norm[-k - 1 : -1] == right_norm[:k] and any(right_norm[:k]):
                return " ".join(left_words[:-1] + right_words[k:])

    # 3. Clipped first word in `right`: match left suffix against right[1:] prefix (k >= 2)
    if len(left_words) >= 2 and len(right_words) >= 3:
        clipped_limit = min(len(left_words), len(right_words) - 1, max_overlap_words)
        for k in range(clipped_limit, 1, -1):
            if left_norm[-k:] == right_norm[1 : k + 1] and any(left_norm[-k:]):
                return " ".join(left_words + right_words[k + 1 :])

    return f"{left_clean} {right_clean}"


def iter_overlapped_segments(
    audio: np.ndarray,
    sample_rate: int,
    window_s: float,
    overlap_s: float,
):
    """Yield slices of ``audio`` up to ``window_s`` seconds with ``overlap_s`` overlap."""
    win_samples = int(round(window_s * sample_rate))
    overlap_samples = int(round(overlap_s * sample_rate))
    if win_samples <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    if overlap_samples < 0 or overlap_samples >= win_samples:
        raise ValueError(f"overlap_s must be in [0, {window_s:g}), got {overlap_s}")
    stride = win_samples - overlap_samples
    total = int(audio.size)
    offset = 0
    while offset < total:
        end = min(offset + win_samples, total)
        yield audio[offset:end]
        if end >= total:
            break
        offset += stride


@dataclass(frozen=True)
class TorchBackend(OptimizationStep):
    """Select the PyTorch OpenAI Whisper execution backend."""

    fp16: bool = False
    precast_fp16: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", "torch")
        object.__setattr__(self, "category", "backend")


@dataclass(frozen=True)
class TorchQuantization(OptimizationStep):
    """Quantize PyTorch Whisper linears (TorchAO static-int8/int4 or dynamic-int8)."""

    scheme: str = "static-int8"

    def __post_init__(self) -> None:
        if self.scheme not in ALL_TORCH_QUANT_SCHEMES:
            known = ", ".join(ALL_TORCH_QUANT_SCHEMES)
            raise ValueError(f"TorchQuantization scheme must be one of {known}, got {self.scheme!r}")
        object.__setattr__(self, "name", f"torch-{self.scheme}")
        object.__setattr__(self, "category", "torch_quantization")


@dataclass(frozen=True)
class TorchCompile(OptimizationStep):
    """Compile Whisper's encoder with ``torch.compile``."""

    enabled: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", "compile" if self.enabled else "no-compile")
        object.__setattr__(self, "category", "torch_compile")


@dataclass(frozen=True)
class EncoderWindow(OptimizationStep):
    """Trim Whisper's encoder mel window (30s, 20s, or adaptive 10/20/30s) with safe overlap.

    ``margin_s`` reserves trailing silence padding inside fixed encoder windows
    (e.g. max 17s speech inside a 20s encoder window when ``margin_s=3.0``) so
    greedy Whisper decoding sees end-of-speech silence instead of looping.
    """

    window: str = "20"
    overlap_s: float = DEFAULT_WINDOW_OVERLAP_S
    margin_s: float = DEFAULT_WINDOW_MARGIN_S

    def __post_init__(self) -> None:
        value = str(self.window).strip()
        if value not in ENCODER_WINDOWS:
            known = ", ".join(ENCODER_WINDOWS)
            raise ValueError(f"EncoderWindow must be one of {known}, got {self.window!r}")
        max_window = 20.0 if value == "20" else 30.0
        if self.margin_s < 0.0 or self.margin_s >= max_window:
            raise ValueError(
                f"margin_s must be in [0, {max_window:g}), got {self.margin_s}"
            )
        effective_chunk = max_window - float(self.margin_s)
        if self.overlap_s < 0.0 or self.overlap_s >= effective_chunk:
            raise ValueError(
                f"overlap_s must be in [0, {effective_chunk:g}), got {self.overlap_s}"
            )
        object.__setattr__(self, "window", value)
        object.__setattr__(self, "overlap_s", float(self.overlap_s))
        object.__setattr__(self, "margin_s", float(self.margin_s))
        object.__setattr__(self, "name", f"window-{value}")
        object.__setattr__(self, "category", "encoder_window")


class EncoderWindowEngine:
    """Wrap a Whisper engine for 20s/adaptive mel windows and overlapped multi-pass merging.

    When ``runtime_trim=True`` (PyTorch), ``window-20`` and ``window-adaptive``
    slice the encoder positional embedding and mel frames dynamically on each
    call. When ``runtime_trim=False`` (OpenVINO/ONNX exports whose encoder graph
    was already truncated to the target window), the wrapper only performs
    overlapped multi-pass segmentation and transcript merging.
    """

    def __init__(
        self,
        engine: Any,
        window: str = "20",
        *,
        overlap_s: float = DEFAULT_WINDOW_OVERLAP_S,
        margin_s: float = DEFAULT_WINDOW_MARGIN_S,
        runtime_trim: bool = True,
    ) -> None:
        value = str(window).strip()
        if value not in ENCODER_WINDOWS:
            known = ", ".join(ENCODER_WINDOWS)
            raise ValueError(f"encoder_window must be one of {known}, got {window!r}")
        if not runtime_trim and value == "adaptive":
            raise ValueError("window-adaptive requires runtime_trim=True (TorchBackend only)")
        max_window = 20.0 if value == "20" else 30.0
        if margin_s < 0.0 or margin_s >= max_window:
            raise ValueError(f"margin_s must be in [0, {max_window:g}), got {margin_s}")
        effective_chunk = max_window - float(margin_s)
        if overlap_s < 0.0 or overlap_s >= effective_chunk:
            raise ValueError(f"overlap_s must be in [0, {effective_chunk:g}), got {overlap_s}")
        self._engine = engine
        self.encoder_window = value
        self.overlap_s = float(overlap_s)
        self.margin_s = float(margin_s)
        self.runtime_trim = bool(runtime_trim)

    @property
    def name(self) -> str:
        if self.encoder_window == "30":
            return str(self._engine.name)
        return f"{self._engine.name}-window-{self.encoder_window}"

    @property
    def device(self) -> str:
        return str(getattr(self._engine, "device", "cpu"))

    @property
    def uses_torch_cuda_allocator(self) -> bool:
        return bool(getattr(self._engine, "uses_torch_cuda_allocator", False))

    def describe(self) -> dict[str, Any]:
        return {
            **engine_details(self._engine),
            "encoder_window": self.encoder_window,
            "window_overlap_s": self.overlap_s,
            "window_margin_s": self.margin_s,
        }

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0:
            return self._engine.transcribe(samples, sample_rate)
        if int(sample_rate) != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"EncoderWindowEngine expects {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate}"
            )
        if self.encoder_window == "30":
            chunk_s = 30.0 - self.margin_s
            if self.overlap_s > 0.0 and audio.size > int(round(chunk_s * TARGET_SAMPLE_RATE)):
                return self._transcribe_chunked(
                    audio, sample_rate, window_s=30, chunk_s=chunk_s, trim=False
                )
            return self._engine.transcribe(audio, sample_rate)
        if self.encoder_window == "adaptive":
            for seconds in (10, 20):
                if audio.size <= (seconds - 5) * TARGET_SAMPLE_RATE:
                    return self._transcribe_shortened(audio, sample_rate, seconds)
            chunk_s = 30.0 - self.margin_s
            if self.overlap_s > 0.0 and audio.size > int(round(chunk_s * TARGET_SAMPLE_RATE)):
                return self._transcribe_chunked(
                    audio, sample_rate, window_s=30, chunk_s=chunk_s, trim=False
                )
            return self._engine.transcribe(audio, sample_rate)
        return self._transcribe_chunked(
            audio,
            sample_rate,
            window_s=20,
            chunk_s=20.0 - self.margin_s,
            trim=self.runtime_trim,
        )

    def _transcribe_chunked(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        window_s: int,
        chunk_s: float,
        trim: bool,
    ) -> str:
        merged = ""
        for segment in iter_overlapped_segments(audio, sample_rate, chunk_s, self.overlap_s):
            piece = (
                self._transcribe_shortened(segment, sample_rate, window_s)
                if trim
                else self._engine.transcribe(segment, sample_rate)
            )
            if self.overlap_s > 0.0:
                merged = merge_overlapped_texts(merged, piece)
            else:
                piece_clean = piece.strip()
                if piece_clean:
                    merged = f"{merged} {piece_clean}".strip()
        return merged

    def _transcribe_shortened(self, audio: np.ndarray, sample_rate: int, seconds: int) -> str:
        model = self._engine._ensure_model()
        encoder = getattr(model, "encoder", None)
        if encoder is None:
            return self._engine.transcribe(audio, sample_rate)
        target = getattr(encoder, "_orig_mod", encoder)
        frames = seconds * TARGET_SAMPLE_RATE // _WHISPER_HOP_LENGTH
        positions = target.positional_embedding[: frames // 2]

        def trim_mel(module: Any, inputs: tuple) -> tuple:
            (mel,) = inputs
            return (mel[..., :frames],)

        with patch.object(target, "positional_embedding", positions):
            hook = target.register_forward_pre_hook(trim_mel)
            try:
                return self._engine.transcribe(audio, sample_rate)
            finally:
                hook.remove()


def wrap_encoder_window(
    engine: Any,
    window: EncoderWindow | None,
    *,
    runtime_trim: bool = True,
) -> Any:
    if window is None:
        return engine
    if window.window == "30" and window.overlap_s == 0.0:
        return engine
    return EncoderWindowEngine(
        engine,
        window.window,
        overlap_s=window.overlap_s,
        margin_s=window.margin_s,
        runtime_trim=runtime_trim,
    )


def update_window_configs(directory: Path, window_s: int) -> None:
    """Update Whisper JSON configs in ``directory`` for a truncated encoder window."""
    import json

    frames = int(window_s) * TARGET_SAMPLE_RATE // _WHISPER_HOP_LENGTH
    positions = frames // 2
    n_samples = int(window_s) * TARGET_SAMPLE_RATE

    cfg_path = directory / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["max_source_positions"] = positions
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    prep_path = directory / "preprocessor_config.json"
    if prep_path.is_file():
        prep = json.loads(prep_path.read_text(encoding="utf-8"))
        prep["chunk_length"] = int(window_s)
        prep["nb_max_frames"] = frames
        prep["n_samples"] = n_samples
        prep_path.write_text(json.dumps(prep, indent=2) + "\n", encoding="utf-8")

    for meta_name in ("whisper_openvino.json", "whisper_onnx.json"):
        meta_path = directory / meta_name
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["encoder_window"] = str(window_s)
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


_wrap_encoder_window = wrap_encoder_window


def _prepare_dir(destination: Path, force: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"export path is a file: {destination}")
    if destination.is_dir() and any(destination.iterdir()):
        if not force:
            raise FileExistsError(
                f"{destination} already exists. Pass --force to replace the exported model."
            )
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)


def _apply_torchao_dynamic_int8(model: Any, scheme: str) -> None:
    """Apply TorchAO dynamic W8A8 so dynamic-int8 also runs on CUDA."""
    import torchao.quantization as taq

    target_name = QUANTIZATION_TARGETS[scheme]
    target = getattr(model, target_name) if target_name else model
    taq.quantize_(
        target,
        taq.Int8DynamicActivationInt8WeightConfig(set_inductor_config=False),
    )


def build_torch_pipeline(
    options: PipelineOptions,
    *,
    backend: TorchBackend,
    pruning: HeadPruning | None,
    quantization: TorchQuantization | None,
    compile_step: TorchCompile | None,
    window: EncoderWindow | None,
    recipe: dict[str, Any],
) -> PipelineResult:
    """Execute a PyTorch-backed modular optimization pipeline on CPU or CUDA."""
    compile_encoder = bool(compile_step.enabled) if compile_step is not None else False
    scheme = quantization.scheme if quantization is not None else None
    is_static = scheme in QUANT_SCHEMES
    is_cuda = str(options.device).strip().lower().startswith("cuda")
    use_fp16 = bool(backend.fp16 or options.fp16 or options.dtype == "fp16")
    if use_fp16 and not is_cuda:
        raise ValueError("fp16 for PyTorch Whisper requires --device cuda")

    # CPU dynamic-int8 or plain unpruned Whisper can construct the engine directly.
    if not is_static and pruning is None and not (scheme in QUANTIZATION_TARGETS and is_cuda):
        engine = OpenAIWhisperEngine(
            model_name=options.model,
            device=options.device,
            download_root=options.download_root,
            num_threads=options.num_threads,
            language=options.language,
            task=options.task,
            fp16=use_fp16,
            precast_fp16=backend.precast_fp16,
            temperature=options.temperature,
            beam_size=options.beam_size,
            condition_on_previous_text=options.condition_on_previous_text,
            quantization=scheme,
            compile_encoder=compile_encoder,
        )
        return PipelineResult(
            engine=_wrap_encoder_window(engine, window),
            artifact_dir=None,
            recipe=recipe,
        )

    model = load_fp32_whisper(options.model, options.download_root)
    if is_cuda:
        prepare_cuda_runtime()
        model.to(options.device)
    calib_engine = OpenAIWhisperEngine(
        model=model,
        model_name=options.model,
        device=options.device,
        num_threads=options.num_threads,
        language=options.language,
        task=options.task,
        fp16=False,
        temperature=options.temperature,
        beam_size=options.beam_size,
        condition_on_previous_text=options.condition_on_previous_text,
    )

    pruned_heads: dict[str, Any] | None = None
    if pruning is not None:
        pruned_heads = select_torch_heads(
            model,
            pruning.strategy,
            utterances=options.utterances or (),
            engine=calib_engine,
            encoder_keep_ratio=pruning.encoder_keep_ratio,
            decoder_keep_ratio=pruning.decoder_keep_ratio,
            model_name=options.model,
        )
        apply_pruned_heads(model, pruned_heads)

    if not is_static:
        engine_quant = scheme
        if scheme in QUANTIZATION_TARGETS and is_cuda:
            _apply_torchao_dynamic_int8(model, scheme)
            engine_quant = None
        engine = OpenAIWhisperEngine(
            model=model,
            model_name=options.model,
            device=options.device,
            num_threads=options.num_threads,
            language=options.language,
            task=options.task,
            fp16=use_fp16,
            precast_fp16=backend.precast_fp16,
            temperature=options.temperature,
            beam_size=options.beam_size,
            condition_on_previous_text=options.condition_on_previous_text,
            quantization=engine_quant,
            compile_encoder=compile_encoder,
        )
        return PipelineResult(
            engine=_wrap_encoder_window(engine, window),
            artifact_dir=None,
            recipe=recipe,
        )

    assert scheme is not None
    check_quantization(scheme)
    utterances = options.utterances or []
    if not utterances or not any(len(item.samples) for item in utterances):
        raise ValueError(f"{scheme} requires calibration utterances")

    slug_parts = [options.model]
    if pruning is not None:
        slug_parts.append(f"prune-{pruning.strategy}")
    slug_parts.append(scheme)
    destination = (
        Path(options.output)
        if options.output is not None
        else Path("models") / "quant" / "-".join(slug_parts)
    )
    _prepare_dir(destination, options.force)

    names = linear_module_names(model, scheme)
    if not names:
        raise RuntimeError(f"{scheme} found no Linear layers")
    with observe_linears(model, names) as stats:
        for utterance in utterances:
            calib_engine.transcribe(utterance.samples, utterance.sample_rate)
    specs = quantize_observed(model, stats, scheme)
    save_quantized_weights(
        weights_path(destination),
        scheme,
        specs,
        pruned_heads=pruned_heads,
    )
    del model
    gc.collect()

    record = dict(options.calibration)
    record.update(
        utterances=len(utterances),
        language=options.language,
        temperature=options.temperature,
        beam_size=options.beam_size,
        condition_on_previous_text=options.condition_on_previous_text,
    )
    if pruning is not None:
        record["pruning"] = pruning.describe()
    write_export_meta(destination, options.model, scheme, layers=len(specs), calibration=record)

    engine = QuantizationWhisperEngine(
        model_name=options.model,
        model_dir=destination,
        device=options.device,
        quantization=scheme,
        download_root=options.download_root,
        num_threads=options.num_threads,
        language=options.language,
        task=options.task,
        fp16=use_fp16,
        temperature=options.temperature,
        beam_size=options.beam_size,
        condition_on_previous_text=options.condition_on_previous_text,
        compile_encoder=compile_encoder,
    )
    return PipelineResult(
        engine=_wrap_encoder_window(engine, window),
        artifact_dir=destination,
        recipe=recipe,
    )
