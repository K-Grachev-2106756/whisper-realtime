"""Disk cache for structured attention-head pruning selections.

Avoids recomputing identical attention-head rankings across repeated PyTorch,
OpenVINO, and ONNX experiments that share the same model checkpoint, pruning
strategy, keep ratios, and calibration corpus.

Override the cache location with ``WHISPER_PRUNE_CACHE_DIR`` or disable caching
by setting ``WHISPER_PRUNE_CACHE_DIR=none`` (or ``0`` / empty string).
"""

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def default_prune_cache_dir() -> Path | None:
    """Return the pruning cache directory, or ``None`` if explicitly disabled."""
    raw = os.environ.get("WHISPER_PRUNE_CACHE_DIR")
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"0", "false", "no", "off", "none"}:
            return None
        return Path(cleaned)
    return Path.home() / ".cache" / "whisper-realtime" / "pruning"


def hash_bytes(chunks: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def utterances_fingerprint(utterances: Sequence[Any]) -> str:
    """Fast content fingerprint of in-memory calibration utterances."""
    digest = hashlib.sha256()
    digest.update(f"count={len(utterances)}\n".encode("utf-8"))
    for idx, utt in enumerate(utterances):
        samples = np.asarray(utt.samples, dtype=np.float32).reshape(-1)
        utt_id = str(getattr(utt, "id", idx))
        sr = int(getattr(utt, "sample_rate", 16000))
        digest.update(f"{utt_id}|{sr}|{samples.size}|".encode("utf-8"))
        if samples.size <= 512:
            digest.update(samples.tobytes())
        else:
            digest.update(samples[:256].tobytes())
            digest.update(samples[-256:].tobytes())
    return digest.hexdigest()


def calibration_reference_fingerprint(reference: dict[str, Any] | None) -> str:
    """Fingerprint an OpenVINO calibration corpus reference dict."""
    if reference is None:
        return "none"
    payload = json.dumps(reference, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_cache_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:24]


def load_cached_pruning(
    cache_dir: Path | None,
    namespace: str,
    key: str,
) -> dict[str, Any] | None:
    """Load cached pruning data if present and valid, otherwise return ``None``."""
    if cache_dir is None:
        return None
    path = cache_dir / f"{namespace}_{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "result" not in data:
        return None
    print(f"prune-cache: hit ({namespace}) -> {path}", file=sys.stderr, flush=True)
    return data["result"]


def save_cached_pruning(
    cache_dir: Path | None,
    namespace: str,
    key: str,
    result: dict[str, Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Path | None:
    """Atomically persist pruning head selections into ``cache_dir``."""
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{namespace}_{key}.json"
    tmp = cache_dir / f".{namespace}_{key}.{os.getpid()}.tmp"
    payload = {"meta": meta or {}, "result": result}
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"prune-cache: saved ({namespace}) -> {path}", file=sys.stderr, flush=True)
    return path
