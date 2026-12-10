"""OpenAI Whisper behind the benchmark's engine contract.

``whisper.transcribe`` consumes a whole waveform. Each call builds a log-mel
spectrogram padded with silence to 30 seconds and runs the encoder on that
window, including when the portion itself is much shorter. Chunk latency has
to be read with that padding in mind.

``quantization="dynamic-int8"`` converts Linear layers to dynamic INT8 on CPU.
Other quantized or ``torch.compile``'d Whisper modules that still expose
``transcribe`` can be injected with ``model=``. ONNX and ``jit.trace`` replace
the call path and need their own ``AsrEngine``.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from whisper_realtime import static_quant
from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines.registry import register_engine


QUANTIZATION_TARGETS = {"dynamic-int8": None, "encoder-int8": "encoder", "decoder-int8": "decoder"}


@register_engine("whisper")
class OpenAIWhisperEngine:
    """CPU-first Whisper engine. Decoding defaults are greedy and English."""

    uses_torch_cuda_allocator = True

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        model: Any = None,
        download_root: str | None = None,
        num_threads: int | None = None,
        language: str | None = "en",
        task: str = "transcribe",
        fp16: bool = False,
        temperature: float = 0.0,
        condition_on_previous_text: bool = False,
        beam_size: int | None = None,
        quantization: str | None = None,
        transcribe_options: dict[str, Any] | None = None,
        precast_fp16: bool = False,
        compile_encoder: bool = False,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be a non-empty label")
        if not device:
            raise ValueError("device must be a non-empty string")
        if quantization is not None and quantization not in QUANTIZATION_TARGETS:
            raise ValueError(f"unknown quantization {quantization!r}. Choose from {tuple(QUANTIZATION_TARGETS)}")
        if quantization is not None and not str(device).startswith("cpu"):
            raise ValueError("dynamic INT8 quantization is supported only on CPU")
        if precast_fp16 and (not str(device).startswith("cuda") or not fp16):
            raise ValueError("precast_fp16 requires CUDA with fp16 enabled")
        if precast_fp16 and transcribe_options and transcribe_options.get("fp16", True) is not True:
            raise ValueError("precast_fp16 requires fp16 decoding")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if beam_size is not None and beam_size < 1:
            raise ValueError("beam_size must be >= 1")
        if num_threads is not None and num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.model_name = model_name
        self.device = device
        self.download_root = download_root
        self.num_threads = num_threads
        self.language = language
        self.task = task
        self.fp16 = fp16
        self.precast_fp16 = precast_fp16
        self._precast_ready = False
        self.compile_encoder = bool(compile_encoder)
        self._compiled_encoder = False
        self.temperature = temperature
        self.condition_on_previous_text = condition_on_previous_text
        self.beam_size = beam_size
        self.quantization = quantization
        self.transcribe_options = dict(transcribe_options or {})
        self._model = model
        self._threads_ready = False
        self._quantized_layers = 0

    @property
    def name(self) -> str:
        suffix = f"-{self.quantization}" if self.quantization else ""
        if self.precast_fp16:
            suffix = "-precast-fp16"
        if self.compile_encoder:
            suffix = f"{suffix}-compiled"
        return f"whisper-{self.model_name}-{self.device}{suffix}"

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "openai-whisper",
            "model": self.model_name,
            "device": self.device,
            "language": self.language,
            "task": self.task,
            "fp16": self.fp16,
            "temperature": self.temperature,
            "condition_on_previous_text": self.condition_on_previous_text,
            "beam_size": self.beam_size,
            "quantization": self.quantization,
            "quantized_linear_layers": self._quantized_layers,
            "num_threads": self.num_threads,
            "precast_fp16": self.precast_fp16,
            "compile_encoder": self.compile_encoder,
            "transcribe_options": dict(self.transcribe_options),
        }

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        if int(sample_rate) != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"OpenAI Whisper expects {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate}"
            )
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("OpenAI Whisper expects a mono 1-D waveform")
        if audio.size == 0:
            return ""
        model = self._ensure_model()
        options: dict[str, Any] = {
            "language": self.language,
            "task": self.task,
            "fp16": self.fp16,
            "temperature": self.temperature,
            "condition_on_previous_text": self.condition_on_previous_text,
            "verbose": None,
        }
        if self.beam_size is not None:
            options["beam_size"] = self.beam_size
        options.update(self.transcribe_options)
        with _cpu_without_cuda_probe(self.device):
            result = model.transcribe(audio, **options)
        if isinstance(result, dict):
            text = result.get("text")
        else:
            text = result
        if text is None:
            return ""
        return str(text).strip()

    def _ensure_model(self) -> Any:
        if str(self.device).startswith("cuda"):
            prepare_cuda_runtime()
        if self.num_threads is not None and not self._threads_ready:
            import torch

            torch.set_num_threads(self.num_threads)
            self._threads_ready = True
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise ImportError(
                    "openai-whisper is not installed. Install the whisper extra: "
                    "pip install -e '.[whisper]'"
                ) from exc
            self._model = whisper.load_model(
                self.model_name,
                device=self.device,
                download_root=self.download_root,
            )
        if self.precast_fp16 and not self._precast_ready:
            from whisper.model import Conv1d, Linear

            # Whisper normally casts these weights on every forward pass.
            for module in self._model.modules():
                if isinstance(module, (Linear, Conv1d)):
                    module.half()
            # The decoder also uses the embedding matrix as its output projection
            # and otherwise converts the entire vocabulary matrix for every token.
            self._model.decoder.token_embedding.half()
            self._precast_ready = True
        if self.quantization is not None and not self._quantized_layers:
            import torch
            from whisper.model import Linear as WhisperLinear

            target_name = QUANTIZATION_TARGETS[self.quantization]
            target = getattr(self._model, target_name) if target_name else self._model
            linear_modules = [
                module
                for module in target.modules()
                if isinstance(module, torch.nn.Linear)
            ]
            if not linear_modules:
                raise RuntimeError("dynamic INT8 quantization found no Linear layers")
            for parent in target.modules():
                for name, child in parent.named_children():
                    if type(child) is WhisperLinear:
                        setattr(parent, name, _as_torch_linear(child, torch))
            quantized_linear = torch.ao.nn.quantized.dynamic.Linear
            torch.ao.quantization.quantize_dynamic(
                target,
                {torch.nn.Linear},
                dtype=torch.qint8,
                inplace=True,
            )
            converted = sum(
                isinstance(module, quantized_linear) for module in target.modules()
            )
            if converted != len(linear_modules):
                raise RuntimeError(
                    f"dynamic INT8 quantization converted {converted}/{len(linear_modules)} Linear layers"
                )
            self._quantized_layers = converted
        if self.compile_encoder and not self._compiled_encoder:
            static_quant.compile_quantized_encoder(self._model)
            self._compiled_encoder = True
        return self._model


def _as_torch_linear(module: Any, torch: Any) -> Any:
    replacement = torch.nn.Linear(
        module.in_features,
        module.out_features,
        bias=module.bias is not None,
        device=module.weight.device,
        dtype=module.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.copy_(module.weight)
        if module.bias is not None:
            replacement.bias.copy_(module.bias)
    replacement.training = module.training
    return replacement


@contextmanager
def _cpu_without_cuda_probe(device: str) -> Iterator[None]:
    """Skip ``torch.cuda.is_available`` during a CPU transcription.

    Whisper calls it only to warn that a GPU is idle. On a CUDA build of
    PyTorch whose driver cannot initialize, that probe segfaults inside
    ``cuInit`` even though the model is running on CPU.
    """
    if not str(device).startswith("cpu"):
        yield
        return
    try:
        import torch
    except ImportError:
        yield
        return
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = original
