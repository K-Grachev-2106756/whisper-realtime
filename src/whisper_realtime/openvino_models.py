"""Names and directories shared by the OpenVINO export and the benchmark engine.

The export writes ``models/openvino/<checkpoint>-<weight-format>``. The engine
reads that directory, so ``whisper-bench --model tiny.en`` finds the IR that
``whisper-openvino-export --model tiny.en`` produced.
"""

import json
from pathlib import Path

WEIGHT_FORMATS = ("fp32", "fp16", "int8", "int4")
DEFAULT_WEIGHT_FORMAT = "int8"
DEFAULT_MODELS_ROOT = Path("models") / "openvino"
EXPORT_META_NAME = "whisper_openvino.json"


def check_weight_format(weight_format: str) -> str:
    if weight_format not in WEIGHT_FORMATS:
        known = ", ".join(WEIGHT_FORMATS)
        raise ValueError(f"weight_format must be one of {known}, got {weight_format!r}")
    return weight_format


def huggingface_repo(model: str) -> str:
    """Map a Whisper size onto the Hugging Face repo Optimum exports from.

    ``tiny.en`` becomes ``openai/whisper-tiny.en``. A repo id or an existing
    directory is returned unchanged.
    """
    text = model.strip()
    if not text:
        raise ValueError("model must be a non-empty Whisper name")
    if "/" in text or Path(text).exists():
        return text
    if text.startswith("whisper-"):
        return f"openai/{text}"
    return f"openai/whisper-{text}"


def model_slug(model: str) -> str:
    """Last path segment, without a leading ``whisper-``."""
    text = model.strip().replace("\\", "/").rstrip("/")
    if not text:
        raise ValueError("model must be a non-empty Whisper name")
    leaf = text.split("/")[-1]
    if leaf.startswith("whisper-"):
        return leaf[len("whisper-") :]
    return leaf


def checkpoint_name(model: str) -> str:
    """Whisper size stored in a directory name.

    ``tiny.en-int8`` and ``openai/whisper-tiny.en`` both yield ``tiny.en``.
    """
    slug = model_slug(model)
    for weight_format in WEIGHT_FORMATS:
        suffix = f"-{weight_format}"
        if slug.endswith(suffix):
            return slug[: -len(suffix)]
    return slug


def is_english_only(model: str) -> bool:
    """English-only Whisper checkpoints are the ``*.en`` sizes.

    Those graphs have no language or task tokens. Passing either one makes
    the OpenVINO pipeline reject the generation config.
    """
    return checkpoint_name(model).endswith(".en")


def whisper_language_token(language: str) -> str:
    text = language.strip()
    if not text:
        raise ValueError("language must be a non-empty code")
    if text.startswith("<|") and text.endswith("|>"):
        return text
    return f"<|{text}|>"


def default_export_dir(
    model: str,
    weight_format: str = DEFAULT_WEIGHT_FORMAT,
    root: Path | None = None,
) -> Path:
    check_weight_format(weight_format)
    base = Path(root) if root is not None else DEFAULT_MODELS_ROOT
    return base / f"{checkpoint_name(model)}-{weight_format}"


def write_export_meta(directory: Path, model: str, weight_format: str, repo: str) -> Path:
    """Record which checkpoint produced this IR directory.

    The benchmark engine reads the file so a renamed folder still knows
    whether the graph is English-only.
    """
    payload = {
        "model": checkpoint_name(model),
        "weight_format": check_weight_format(weight_format),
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
    weight_format: str = DEFAULT_WEIGHT_FORMAT,
    root: Path | None = None,
    model_dir: Path | None = None,
) -> Path:
    """Find an exported IR directory.

    An explicit directory wins. Otherwise a model name is looked up under
    ``models/openvino/<checkpoint>-<weight-format>``.
    """
    if model_dir is not None:
        path = Path(model_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"OpenVINO model directory does not exist: {path}")
        return path
    candidate = Path(model)
    if candidate.is_dir():
        return candidate
    path = default_export_dir(model, weight_format, root)
    if path.is_dir():
        return path
    checkpoint = checkpoint_name(model)
    raise FileNotFoundError(
        f"OpenVINO model not found at {path}. Export it with "
        f"whisper-openvino-export --model {checkpoint} --weight-format {weight_format}"
    )
