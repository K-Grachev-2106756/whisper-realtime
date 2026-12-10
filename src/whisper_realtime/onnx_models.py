"""Names and directories shared by the ONNX export and the benchmark engine.

The export writes ``models/onnx/<checkpoint>-<dtype>``. The engine reads that
directory, so ``whisper-bench --engine onnx --model tiny.en`` finds the graph
that ``whisper-export --model tiny.en --steps onnx`` produced.
"""

import json
from pathlib import Path

from whisper_realtime.openvino_models import checkpoint_name, huggingface_repo, is_english_only

ONNX_DTYPES = ("fp32", "fp16", "bf16")
DEFAULT_ONNX_DTYPE = "fp32"
DEFAULT_MODELS_ROOT = Path("models") / "onnx"
EXPORT_META_NAME = "whisper_onnx.json"

__all__ = [
    "DEFAULT_MODELS_ROOT",
    "DEFAULT_ONNX_DTYPE",
    "EXPORT_META_NAME",
    "ONNX_DTYPES",
    "check_dtype",
    "checkpoint_name",
    "default_export_dir",
    "huggingface_repo",
    "is_english_only",
    "read_export_meta",
    "resolve_model_dir",
    "write_export_meta",
]


def check_dtype(dtype: str) -> str:
    if dtype not in ONNX_DTYPES:
        known = ", ".join(ONNX_DTYPES)
        raise ValueError(f"dtype must be one of {known}, got {dtype!r}")
    return dtype


def default_export_dir(
    model: str,
    dtype: str = DEFAULT_ONNX_DTYPE,
    root: Path | None = None,
) -> Path:
    check_dtype(dtype)
    base = Path(root) if root is not None else DEFAULT_MODELS_ROOT
    return base / f"{checkpoint_name(model)}-{dtype}"


def write_export_meta(directory: Path, model: str, dtype: str, repo: str) -> Path:
    """Record which checkpoint produced this ONNX directory.

    The benchmark engine reads the file so a renamed folder still knows
    whether the graph is English-only.
    """
    payload = {
        "model": checkpoint_name(model),
        "dtype": check_dtype(dtype),
        "repo": repo,
    }
    path = directory / EXPORT_META_NAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_export_meta(directory: Path) -> dict | None:
    path = directory / EXPORT_META_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("model"):
        raise ValueError(f"{path} must contain a model name")
    return data


def resolve_model_dir(
    model: str,
    dtype: str = DEFAULT_ONNX_DTYPE,
    root: Path | None = None,
    model_dir: Path | None = None,
) -> Path:
    """Find an exported ONNX directory.

    An explicit directory wins. Otherwise a model name is looked up under
    ``models/onnx/<checkpoint>-<dtype>``.
    """
    if model_dir is not None:
        path = Path(model_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"ONNX model directory does not exist: {path}")
        return path
    candidate = Path(model)
    if candidate.is_dir():
        return candidate
    path = default_export_dir(model, dtype, root)
    if path.is_dir():
        return path
    checkpoint = checkpoint_name(model)
    raise FileNotFoundError(
        f"ONNX model not found at {path}. Export it with "
        f"whisper-export --model {checkpoint} --steps onnx-{dtype}"
    )
