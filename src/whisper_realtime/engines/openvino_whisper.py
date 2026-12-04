"""OpenVINO Whisper behind the benchmark's engine contract.

``WhisperPipeline.generate`` consumes one mono 16 kHz waveform and returns
that waveform's transcript. The call does not keep text or audio for the next
utterance, so the stock streaming strategies can keep calling ``transcribe``.
Long files are split inside the pipeline; the benchmark still sees one call
per portion.
"""

from pathlib import Path
from typing import Any

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.engines.registry import register_engine
from whisper_realtime.openvino_models import (
    DEFAULT_WEIGHT_FORMAT,
    check_weight_format,
    default_export_dir,
    is_english_only,
    read_export_meta,
    resolve_model_dir,
    whisper_language_token,
)


def openvino_device(device: str) -> str:
    """Map a benchmark device string onto an OpenVINO plugin name."""
    text = device.strip()
    if not text:
        raise ValueError("device must be a non-empty string")
    lowered = text.lower()
    if lowered.startswith("cuda"):
        raise ValueError("OpenVINO does not run on CUDA. Use --device cpu.")
    if lowered in {"cpu", "gpu", "npu", "auto"}:
        return lowered.upper()
    return text


def pipeline_properties(num_threads: int | None, cache_dir: Path) -> dict[str, Any]:
    """Compile options for one in-flight utterance.

    ``LATENCY`` keeps a single stream on the CPU. ``CACHE_DIR`` stores the
    compiled graph so the next benchmark run skips that step. The first
    ``transcribe`` after an export still pays for compilation; warmup covers it.
    """
    properties: dict[str, Any] = {
        "PERFORMANCE_HINT": "LATENCY",
        "CACHE_DIR": str(cache_dir),
    }
    if num_threads is not None:
        properties["INFERENCE_NUM_THREADS"] = num_threads
    return properties


def transcript_text(result: Any) -> str:
    """Take the best hypothesis from a ``WhisperDecodedResults`` value."""
    texts = getattr(result, "texts", None)
    if texts:
        return str(texts[0]).strip()
    return str(result).strip()


def load_whisper_pipeline(model_dir: Path, device: str, properties: dict[str, Any]) -> Any:
    try:
        import openvino_genai
    except ImportError as exc:
        raise ImportError(
            "openvino-genai is not installed. Install the openvino extra: "
            "pip install -e '.[openvino]'"
        ) from exc
    return openvino_genai.WhisperPipeline(str(model_dir), openvino_device(device), **properties)


@register_engine("openvino")
class OpenVINOWhisperEngine:
    """CPU OpenVINO Whisper. Decoding defaults match the stock benchmark: greedy English."""

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        weight_format: str = DEFAULT_WEIGHT_FORMAT,
        model_dir: str | Path | None = None,
        models_root: str | Path | None = None,
        num_threads: int | None = None,
        language: str | None = "en",
        task: str = "transcribe",
        temperature: float = 0.0,
        beam_size: int | None = None,
        pipeline: Any = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be a non-empty label")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if beam_size is not None and beam_size < 1:
            raise ValueError("beam_size must be >= 1")
        if num_threads is not None and num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.model_name = model_name
        self.device = device
        self.weight_format = check_weight_format(weight_format)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.models_root = Path(models_root) if models_root is not None else None
        self.num_threads = num_threads
        self.language = language
        self.task = task
        self.temperature = temperature
        self.beam_size = beam_size
        self.ov_device = openvino_device(device)
        self._pipeline = pipeline
        self._resolved_dir: Path | None = None
        self._meta_checked = False
        self._meta: dict | None = None

    @property
    def name(self) -> str:
        return f"openvino-{self.model_name}-{self.weight_format}-{self.device}"

    def describe(self) -> dict[str, Any]:
        details: dict[str, Any] = {
            "kind": "openvino",
            "model": self.model_name,
            "device": self.device,
            "openvino_device": self.ov_device,
            "weight_format": self.weight_format,
            "model_dir": str(self.intended_model_dir()),
            "language": self.language,
            "task": self.task,
            "temperature": self.temperature,
            "beam_size": self.beam_size,
            "num_threads": self.num_threads,
            "english_only": is_english_only(self._checkpoint_label()),
        }
        meta = self._export_meta()
        if meta is not None:
            details["exported_model"] = meta.get("model")
            details["exported_weight_format"] = meta.get("weight_format")
        return details

    def generation_kwargs(self) -> dict[str, Any]:
        """Kwargs applied on top of the exported ``generation_config.json``.

        Greedy decoding is the benchmark default. English-only graphs reject
        language and task tokens, so those fields stay out of the request.
        """
        kwargs: dict[str, Any] = {
            "return_timestamps": False,
            "num_beams": 1 if self.beam_size is None else self.beam_size,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            kwargs["temperature"] = self.temperature
        if not is_english_only(self._checkpoint_label()):
            if self.language:
                kwargs["language"] = whisper_language_token(self.language)
            if self.task:
                kwargs["task"] = self.task
        return kwargs

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        if int(sample_rate) != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"OpenVINO Whisper expects {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate}"
            )
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("OpenVINO Whisper expects a mono 1-D waveform")
        if audio.size == 0:
            return ""
        pipeline = self._ensure_pipeline()
        result = pipeline.generate(audio, **self.generation_kwargs())
        return transcript_text(result)

    def intended_model_dir(self) -> Path:
        if self.model_dir is not None:
            return self.model_dir
        candidate = Path(self.model_name)
        if candidate.is_dir():
            return candidate
        return default_export_dir(self.model_name, self.weight_format, self.models_root)

    def _checkpoint_label(self) -> str:
        meta = self._export_meta()
        if meta is not None and meta.get("model"):
            return str(meta["model"])
        return self.model_name

    def _export_meta(self) -> dict | None:
        if self._meta_checked:
            return self._meta
        directory = self._resolved_dir or self.model_dir
        if directory is None:
            intended = self.intended_model_dir()
            if not intended.is_dir():
                return None
            directory = intended
        self._meta_checked = True
        self._meta = read_export_meta(directory)
        return self._meta

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        model_dir = self._resolved_dir
        if model_dir is None:
            model_dir = resolve_model_dir(
                self.model_name,
                self.weight_format,
                root=self.models_root,
                model_dir=self.model_dir,
            )
            self._resolved_dir = model_dir
        self._pipeline = load_whisper_pipeline(
            model_dir,
            self.device,
            pipeline_properties(self.num_threads, model_dir / "cache"),
        )
        return self._pipeline
