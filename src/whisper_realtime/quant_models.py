"""Names and directories shared by TorchAO INT4/INT8 exports and the engine.

The export writes ``models/quant/<checkpoint>-<scheme>``. The engine reads that
directory, so ``whisper-bench --engine torch --model tiny.en`` finds the
weights that ``whisper-export --model tiny.en --steps torch-int8`` produced.
"""

import json
from pathlib import Path

from whisper_realtime.openvino_models import checkpoint_name

QUANT_SCHEMES = (
    "static-int8",
    "static-int4",
    "encoder-static-int8",
    "encoder-static-int4",
    "decoder-static-int8",
    "decoder-static-int4",
)
DEFAULT_QUANT_SCHEME = "static-int8"
DEFAULT_MODELS_ROOT = Path("models") / "quant"
EXPORT_META_NAME = "whisper_quant.json"
WEIGHTS_NAME = "weights.pt"

# ``encoder.blocks.0.attn.query`` is the Whisper name. The prefix keeps the
# other stack in fp32 when only one of them is quantized.
SCHEME_PREFIX = {
    "static-int8": None,
    "static-int4": None,
    "encoder-static-int8": "encoder.",
    "encoder-static-int4": "encoder.",
    "decoder-static-int8": "decoder.",
    "decoder-static-int4": "decoder.",
}


def check_quantization(scheme: str) -> str:
    if scheme not in QUANT_SCHEMES:
        known = ", ".join(QUANT_SCHEMES)
        raise ValueError(f"quantization must be one of {known}, got {scheme!r}")
    return scheme


def scheme_bits(scheme: str) -> int:
    """4 or 8, taken from the scheme name."""
    check_quantization(scheme)
    return 4 if scheme.endswith("int4") else 8


def default_export_dir(
    model: str,
    scheme: str = DEFAULT_QUANT_SCHEME,
    root: Path | None = None,
) -> Path:
    check_quantization(scheme)
    base = Path(root) if root is not None else DEFAULT_MODELS_ROOT
    return base / f"{checkpoint_name(model)}-{scheme}"


def write_export_meta(
    directory: Path,
    model: str,
    scheme: str,
    *,
    layers: int,
    calibration: dict,
) -> Path:
    """Record which checkpoint and which utterances produced this directory.

    The benchmark report copies ``calibration`` into ``engine_info``, so a run
    on ``test`` still shows that the scales came from another split.
    """
    payload = {
        "model": checkpoint_name(model),
        "quantization": check_quantization(scheme),
        "quantized_linear_layers": layers,
        "calibration": dict(calibration),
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
    if data.get("quantization") not in QUANT_SCHEMES:
        raise ValueError(f"{path} must name a quantization scheme")
    return data


def resolve_model_dir(
    model: str,
    scheme: str = DEFAULT_QUANT_SCHEME,
    root: Path | None = None,
    model_dir: Path | None = None,
) -> Path:
    """Find an exported quantization directory.

    An explicit directory wins. Otherwise a model name is looked up under
    ``models/quant/<checkpoint>-<scheme>``.
    """
    if model_dir is not None:
        path = Path(model_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"quantized model directory does not exist: {path}")
        return path
    candidate = Path(model)
    if candidate.is_dir():
        return candidate
    path = default_export_dir(model, scheme, root)
    if path.is_dir():
        return path
    checkpoint = checkpoint_name(model)
    raise FileNotFoundError(
        f"quantized model not found at {path}. Export it with "
        f"whisper-export --model {checkpoint} --steps torch-{scheme}"
    )
