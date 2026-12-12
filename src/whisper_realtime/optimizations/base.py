"""Core abstractions for composable Whisper optimization pipelines."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OptimizationStep:
    """Base class for a single modular optimization or backend step."""

    name: str = field(init=False)
    category: str = field(init=False)

    def describe(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["step"] = self.name
        payload["category"] = self.category
        return payload


@dataclass
class PipelineOptions:
    """Shared inputs passed when executing an ``OptimizationPipeline``."""

    model: str = "tiny.en"
    device: str = "cpu"
    dtype: str | None = None
    fp16: bool = False
    output: Path | None = None
    force: bool = False
    check: bool = False
    num_threads: int | None = None
    download_root: str | None = None
    language: str | None = "en"
    task: str = "transcribe"
    temperature: float = 0.0
    beam_size: int | None = None
    condition_on_previous_text: bool = False
    utterances: list[Any] | None = None
    calibration: dict[str, Any] = field(default_factory=dict)
    calibration_data: Path | None = None


@dataclass
class PipelineResult:
    """Built artifact directory (if exported), ready engine, and recipe metadata."""

    engine: Any
    artifact_dir: Path | None
    recipe: dict[str, Any]
