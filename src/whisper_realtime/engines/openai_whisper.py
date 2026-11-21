"""OpenAI Whisper behind the benchmark's engine contract.

``whisper.transcribe`` consumes a whole waveform. Each call builds a log-mel
spectrogram padded with silence to 30 seconds and runs the encoder on that
window, including when the portion itself is much shorter. Chunk latency has
to be read with that padding in mind.

Quantized or ``torch.compile``'d Whisper modules that still expose
``transcribe`` are injected with ``model=``. ONNX and ``jit.trace`` replace
the call path and need their own ``AsrEngine``.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines.registry import register_engine


@register_engine("whisper")
class OpenAIWhisperEngine:
    """CPU-first Whisper engine. Decoding defaults are greedy and English."""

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
        transcribe_options: dict[str, Any] | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be a non-empty label")
        if not device:
            raise ValueError("device must be a non-empty string")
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
        self.temperature = temperature
        self.condition_on_previous_text = condition_on_previous_text
        self.beam_size = beam_size
        self.transcribe_options = dict(transcribe_options or {})
        self._model = model
        self._threads_ready = False

    @property
    def name(self) -> str:
        return f"whisper-{self.model_name}-{self.device}"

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
            "num_threads": self.num_threads,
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
        if self._model is not None:
            return self._model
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
        return self._model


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
