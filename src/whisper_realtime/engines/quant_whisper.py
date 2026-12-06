"""INT4/INT8 Whisper loaded from a whisper-quant-export directory.

``transcribe`` is the stock Whisper call. Linear weights are loaded as integers.
CPU matmul uses the packed kernel; CUDA restores them once and uses the ordinary
GEMM. The benchmark does not calibrate again.
"""

from pathlib import Path
from typing import Any

from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines.openai_whisper import OpenAIWhisperEngine
from whisper_realtime.engines.registry import register_engine
from whisper_realtime.quant_models import (
    DEFAULT_QUANT_SCHEME,
    check_quantization,
    default_export_dir,
    read_export_meta,
    resolve_model_dir,
)
from whisper_realtime.static_quant import (
    install_quantized_linears,
    load_fp32_whisper,
    load_quantized_weights,
    weights_path,
)


def load_quantized_whisper(
    model_name: str,
    scheme: str,
    model_dir: Path,
    download_root: str | None,
    device: str = "cpu",
) -> tuple[Any, int]:
    """Load the fp32 checkpoint, swap in the saved integer linears, and place it."""
    scheme = check_quantization(scheme)
    saved_scheme, specs = load_quantized_weights(weights_path(model_dir))
    if saved_scheme != scheme:
        raise ValueError(f"{model_dir} holds {saved_scheme}, not {scheme}")
    meta = read_export_meta(model_dir)
    if meta is not None and meta.get("quantization") != scheme:
        raise ValueError(
            f"{model_dir} was exported as {meta.get('quantization')}, not {scheme}"
        )
    model = load_fp32_whisper(model_name, download_root)
    count = install_quantized_linears(model, scheme, specs)
    if str(device).startswith("cuda"):
        prepare_cuda_runtime()
        model.to(device)
    return model, count


@register_engine("quantization")
class QuantizationWhisperEngine(OpenAIWhisperEngine):
    """Whisper whose linear layers were calibrated and saved ahead of time."""

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        quantization: str = DEFAULT_QUANT_SCHEME,
        model_dir: str | Path | None = None,
        models_root: str | Path | None = None,
        model: Any = None,
        download_root: str | None = None,
        num_threads: int | None = None,
        language: str | None = "en",
        task: str = "transcribe",
        fp16: bool = False,
        temperature: float = 0.0,
        condition_on_previous_text: bool = False,
        beam_size: int | None = None,
        transcribe_options: dict[str, Any] | None = None,
    ) -> None:
        text = str(device).strip().lower()
        if not (text == "cpu" or text.startswith("cuda")):
            raise ValueError("quantized Whisper runs on cpu or cuda")
        if fp16 and not text.startswith("cuda"):
            raise ValueError("fp16 for the quantized engine requires cuda")
        scheme = check_quantization(quantization)
        super().__init__(
            model_name,
            device=device,
            model=model,
            download_root=download_root,
            num_threads=num_threads,
            language=language,
            task=task,
            fp16=fp16,
            temperature=temperature,
            condition_on_previous_text=condition_on_previous_text,
            beam_size=beam_size,
            quantization=None,
            transcribe_options=transcribe_options,
        )
        self.scheme = scheme
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.models_root = Path(models_root) if models_root is not None else None
        self._resolved_dir: Path | None = None
        self._weights_loaded = False
        self._meta_checked = False
        self._meta: dict | None = None

    @property
    def name(self) -> str:
        return f"quantization-{self.model_name}-{self.scheme}-{self.device}"

    def describe(self) -> dict[str, Any]:
        meta = self._export_meta()
        if self._weights_loaded:
            layers = self._quantized_layers
        elif meta is not None and meta.get("quantized_linear_layers") is not None:
            layers = meta.get("quantized_linear_layers")
        else:
            layers = 0
        details: dict[str, Any] = {
            "kind": "quantization",
            "model": self.model_name,
            "device": self.device,
            "quantization": self.scheme,
            "model_dir": str(self._resolved_dir or self.intended_model_dir()),
            "quantized_linear_layers": layers,
            "language": self.language,
            "task": self.task,
            "fp16": self.fp16,
            "temperature": self.temperature,
            "condition_on_previous_text": self.condition_on_previous_text,
            "beam_size": self.beam_size,
            "num_threads": self.num_threads,
        }
        if meta is not None:
            details["exported_model"] = meta.get("model")
            details["calibration"] = meta.get("calibration")
        return details

    def intended_model_dir(self) -> Path:
        if self.model_dir is not None:
            return self.model_dir
        candidate = Path(self.model_name)
        if candidate.is_dir():
            return candidate
        return default_export_dir(self.model_name, self.scheme, self.models_root)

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

    def _ensure_model(self) -> Any:
        if self._model is None:
            model_dir = resolve_model_dir(
                self.model_name,
                self.scheme,
                root=self.models_root,
                model_dir=self.model_dir,
            )
            self._resolved_dir = model_dir
            self._meta_checked = False
            self._model, self._quantized_layers = load_quantized_whisper(
                self.model_name,
                self.scheme,
                model_dir,
                self.download_root,
                device=self.device,
            )
            self._weights_loaded = True
        return super()._ensure_model()
