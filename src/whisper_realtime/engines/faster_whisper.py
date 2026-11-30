"""CTranslate2 backend for CPU comparisons with OpenAI Whisper."""

from importlib.metadata import version

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.engines.registry import register_engine


@register_engine("faster-whisper")
class FasterWhisperEngine:
    def __init__(
        self, model_name: str = "tiny.en", *, compute_type: str = "float32",
        num_threads: int | None = None, language: str = "en", temperature: float = 0.0,
        beam_size: int | None = None, condition_on_previous_text: bool = False,
        download_root: str | None = None,
    ) -> None:
        if compute_type not in ("float32", "int8"):
            raise ValueError("CPU compute_type must be float32 or int8")
        if num_threads is not None and num_threads < 1:
            raise ValueError("num_threads must be positive")
        self.name = f"faster-whisper-{model_name}-cpu-{compute_type}"
        self.device = "cpu"
        self.model_name = model_name
        self.compute_type = compute_type
        self.num_threads = num_threads
        self.download_root = download_root
        self.options = dict(
            language=language, beam_size=beam_size or 1, best_of=1, temperature=temperature,
            condition_on_previous_text=condition_on_previous_text, vad_filter=False,
        )
        self._model = None

    def describe(self) -> dict:
        details = dict(
            kind="faster-whisper", model=self.model_name, device=self.device,
            compute_type=self.compute_type, num_threads=self.num_threads, **self.options,
        )
        if self._model is not None:
            details.update(actual_compute_type=self._model.model.compute_type,
                           ctranslate2_version=version("ctranslate2"),
                           faster_whisper_version=version("faster-whisper"))
        return details

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        if sample_rate != TARGET_SAMPLE_RATE or samples.ndim != 1:
            raise ValueError("faster-whisper expects mono 16000 Hz audio")
        if samples.size == 0:
            return ""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ImportError("Install the faster-whisper extra with pip install -e '.[faster]'") from exc
            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type,
                cpu_threads=self.num_threads or 0, download_root=self.download_root,
            )
        segments, _ = self._model.transcribe(np.ascontiguousarray(samples, dtype=np.float32), **self.options)
        return " ".join(segment.text.strip() for segment in segments).strip()
