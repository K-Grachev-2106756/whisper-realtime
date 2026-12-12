"""ONNX Runtime dynamic and static QDQ INT8 quantization for exported Whisper graphs."""

import gc
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from whisper_realtime.onnx_export import exported_onnx

ONNX_QUANT_SCHEMES = ("dynamic-int8", "static-int8")
QUANTIZED_OP_TYPES = ("MatMul", "Gemm")
_EXTERNAL_DATA_THRESHOLD_BYTES = 1024 * 1024 * 1024


def check_onnx_quantization(scheme: str) -> str:
    if scheme not in ONNX_QUANT_SCHEMES:
        known = ", ".join(ONNX_QUANT_SCHEMES)
        raise ValueError(f"ONNX quantization must be one of {known}, got {scheme!r}")
    return scheme


def _graphs_to_quantize(directory: Path) -> list[Path]:
    files = {path.name: path for path in exported_onnx(directory)}
    ordered = (
        "encoder_model.onnx",
        "decoder_model.onnx",
        "decoder_with_past_model.onnx",
        "decoder_model_merged.onnx",
    )
    selected = [files[name] for name in ordered if name in files]
    return selected or exported_onnx(directory)


def _needs_external_data(path: Path) -> bool:
    total = path.stat().st_size if path.is_file() else 0
    for suffix in (f"{path.name}_data", f"{path.stem}.onnx.data"):
        extra = path.parent / suffix
        if extra.is_file():
            total += extra.stat().st_size
    return total >= _EXTERNAL_DATA_THRESHOLD_BYTES


def _copy_non_graph_assets(source: Path, destination: Path, graph_names: set[str]) -> None:
    skip = set(graph_names)
    for name in graph_names:
        skip.add(f"{name}_data")
        skip.add(f"{Path(name).stem}.onnx.data")
    for path in source.iterdir():
        if path.is_file() and path.name not in skip:
            shutil.copyfile(path, destination / path.name)


def _collect_ort_sessions(model: Any) -> dict[str, Any]:
    """Find the underlying ``ort.InferenceSession`` objects on an Optimum or pruned ONNX model."""
    sessions: dict[str, Any] = {}
    # Optimum ORTModelForSpeechSeq2Seq exposes .encoder.session, .decoder.session, .decoder_with_past.session
    for attr, filename in (
        ("encoder", "encoder_model.onnx"),
        ("decoder", "decoder_model.onnx"),
        ("decoder_with_past", "decoder_with_past_model.onnx"),
    ):
        part = getattr(model, attr, None)
        session = getattr(part, "session", None)
        if session is not None:
            sessions[filename] = session
    # Pruned IR-to-ONNX wrapper exposes ._ort_sessions
    extra = getattr(model, "_ort_sessions", None)
    if isinstance(extra, dict):
        sessions.update(extra)
    return sessions


def collect_onnx_calibration_feeds(
    source_dir: Path,
    utterances: Sequence[Any],
    *,
    model_name: str,
    language: str | None = "en",
    num_threads: int | None = None,
    max_samples_per_graph: int = 64,
) -> dict[str, list[dict[str, np.ndarray]]]:
    """Run FP32 ONNX transcription on ``utterances`` and record per-graph input feeds."""
    if not utterances or not any(len(item.samples) for item in utterances):
        raise ValueError("ONNX static-int8 quantization requires at least one calibration utterance")

    from whisper_realtime.engines.onnx_whisper import OnnxWhisperEngine

    engine = OnnxWhisperEngine(
        model_name=model_name,
        model_dir=source_dir,
        dtype="fp32",
        device="cpu",
        num_threads=num_threads,
        language=language,
    )
    model, _ = engine._ensure_runtime()
    sessions = _collect_ort_sessions(model)
    if not sessions:
        raise RuntimeError(f"Could not locate ONNX Runtime sessions for calibration in {source_dir}")

    feeds: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in sessions}
    originals: list[tuple[Any, Any]] = []

    def wrap_run(graph_name: str, orig_run: Any):
        def wrapped(output_names, input_feed, run_options=None):
            bucket = feeds[graph_name]
            if len(bucket) < max_samples_per_graph:
                bucket.append({k: np.array(v, copy=True) for k, v in input_feed.items()})
            return orig_run(output_names, input_feed, run_options)

        return wrapped

    try:
        for graph_name, session in sessions.items():
            orig = session.run
            originals.append((session, orig))
            session.run = wrap_run(graph_name, orig)
        for utterance in utterances:
            engine.transcribe(utterance.samples, utterance.sample_rate)
    finally:
        for session, orig in originals:
            session.run = orig
    del engine, model, sessions
    gc.collect()
    return feeds


def quantize_onnx_directory(
    source_dir: Path,
    destination: Path,
    *,
    scheme: str = "static-int8",
    device: str = "cpu",
    utterances: Sequence[Any] | None = None,
    model_name: str = "tiny.en",
    language: str | None = "en",
    num_threads: int | None = None,
    per_channel: bool = True,
    max_calibration_samples: int = 64,
) -> dict[str, Any]:
    """Quantize exported FP32 Whisper ONNX graphs into ``destination``."""
    scheme = check_onnx_quantization(scheme)
    is_cuda = str(device).strip().lower().startswith("cuda")
    if scheme == "dynamic-int8" and is_cuda:
        raise ValueError(
            "ONNX dynamic-int8 uses DynamicQuantizeLinear/MatMulInteger (CPU only). "
            "Use onnx-static-int8 (QDQ) for CUDA."
        )

    try:
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_dynamic,
            quantize_static,
        )
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for ONNX quantization. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc

    class _FeedReader(CalibrationDataReader):
        def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
            self._samples = samples
            self._index = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._index >= len(self._samples):
                return None
            item = self._samples[self._index]
            self._index += 1
            return item

        def rewind(self) -> None:
            self._index = 0

    graphs = _graphs_to_quantize(source_dir)
    if not graphs:
        raise FileNotFoundError(f"No .onnx files found in {source_dir}")

    feeds: dict[str, list[dict[str, np.ndarray]]] = {}
    if scheme == "static-int8":
        feeds = collect_onnx_calibration_feeds(
            source_dir,
            utterances or (),
            model_name=model_name,
            language=language,
            num_threads=num_threads,
            max_samples_per_graph=max_calibration_samples,
        )

    in_place = source_dir.resolve() == destination.resolve()
    with TemporaryDirectory(dir=destination.parent, prefix=".onnx-quant-") as tmp:
        work = Path(tmp)
        _copy_non_graph_assets(source_dir, work, {p.name for p in graphs})

        quantized_files: list[str] = []
        for graph_path in graphs:
            out_path = work / graph_path.name
            use_ext = _needs_external_data(graph_path)
            if scheme == "dynamic-int8":
                quantize_dynamic(
                    model_input=str(graph_path),
                    model_output=str(out_path),
                    op_types_to_quantize=list(QUANTIZED_OP_TYPES),
                    per_channel=per_channel,
                    weight_type=QuantType.QInt8,
                    use_external_data_format=use_ext,
                )
            else:
                graph_feeds = feeds.get(graph_path.name)
                if not graph_feeds:
                    # Copy graphs untouched if calibration never invoked them (e.g. unused branch).
                    shutil.copyfile(graph_path, out_path)
                    for suffix in (f"{graph_path.name}_data", f"{graph_path.stem}.onnx.data"):
                        extra = graph_path.parent / suffix
                        if extra.is_file():
                            shutil.copyfile(extra, work / extra.name)
                    continue
                act_type = QuantType.QInt8 if is_cuda else QuantType.QUInt8
                quantize_static(
                    model_input=str(graph_path),
                    model_output=str(out_path),
                    calibration_data_reader=_FeedReader(graph_feeds),
                    quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=list(QUANTIZED_OP_TYPES),
                    per_channel=per_channel,
                    activation_type=act_type,
                    weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options={
                        "ActivationSymmetric": is_cuda,
                        "WeightSymmetric": True,
                    },
                )
            quantized_files.append(graph_path.name)
            gc.collect()

        if in_place:
            shutil.rmtree(destination)
        elif destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(work, destination)

    meta = {
        "scheme": scheme,
        "format": "QDQ" if scheme == "static-int8" else "dynamic",
        "activation_type": ("int8" if is_cuda else "uint8") if scheme == "static-int8" else "dynamic-uint8",
        "weight_type": "int8",
        "per_channel": bool(per_channel),
        "op_types": list(QUANTIZED_OP_TYPES),
        "quantized_graphs": quantized_files,
        "target_device": device,
    }
    meta_path = destination / "whisper_onnx.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        existing["quantization"] = meta
        meta_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return meta
