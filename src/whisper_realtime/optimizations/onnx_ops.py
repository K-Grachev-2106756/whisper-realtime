"""Modular ONNX Runtime backend and quantization steps (plain or pruned, CPU or CUDA)."""

import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from whisper_realtime.engines.onnx_whisper import OnnxWhisperEngine
from whisper_realtime.onnx_export import (
    _external_data_files,
    _replace_onnx,
    cast_graphs_to_fp16,
    export_model as export_onnx_model,
    save_processor,
)
from whisper_realtime.onnx_models import (
    DEFAULT_ONNX_DTYPE,
    check_dtype,
    checkpoint_name,
    huggingface_repo,
    write_export_meta,
)
from whisper_realtime.onnx_quant import check_onnx_quantization, quantize_onnx_directory
from whisper_realtime.openvino_compression import optimize_ir
from whisper_realtime.openvino_export import export_model as export_openvino_model
from whisper_realtime.optimizations.base import OptimizationStep, PipelineOptions, PipelineResult
from whisper_realtime.optimizations.openvino_ops import (
    materialize_calibration_corpus,
    truncate_openvino_encoder_window,
)
from whisper_realtime.optimizations.pruning import HeadPruning
from whisper_realtime.optimizations.torch_ops import (
    EncoderWindow,
    update_window_configs,
    wrap_encoder_window,
)


@dataclass(frozen=True)
class OnnxBackend(OptimizationStep):
    """Export and run Whisper on ONNX Runtime."""

    dtype: str = DEFAULT_ONNX_DTYPE

    def __post_init__(self) -> None:
        checked = check_dtype(self.dtype)
        object.__setattr__(self, "dtype", checked)
        object.__setattr__(self, "name", f"onnx-{checked}")
        object.__setattr__(self, "category", "backend")


@dataclass(frozen=True)
class OnnxQuantization(OptimizationStep):
    """Quantize ONNX Whisper graphs using ONNX Runtime (dynamic-int8 or static QDQ INT8)."""

    scheme: str = "static-int8"
    per_channel: bool = True
    max_calibration_samples: int = 64

    def __post_init__(self) -> None:
        checked = check_onnx_quantization(self.scheme)
        if self.max_calibration_samples < 1:
            raise ValueError("max_calibration_samples must be >= 1")
        object.__setattr__(self, "scheme", checked)
        object.__setattr__(self, "name", f"onnx-{checked}")
        object.__setattr__(self, "category", "onnx_quantization")


def convert_ir_to_onnx(source: Path, destination: Path) -> None:
    from whisper_realtime.onnx_ir import convert_ir_to_onnx as _convert

    _convert(source, destination)


def _prepare_dir(destination: Path, force: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"export path is a file: {destination}")
    if destination.is_dir() and any(destination.iterdir()):
        if not force:
            raise FileExistsError(
                f"{destination} already exists. Pass --force to replace the exported model."
            )
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)


def truncate_onnx_encoder_window(directory: Path, window_s: int) -> None:
    """Truncate an ONNX Whisper encoder graph and its configs to ``window_s`` seconds."""
    if int(window_s) == 30:
        return
    import onnx
    from onnx import TensorProto, numpy_helper

    encoder_path = directory / "encoder_model.onnx"
    new_frames = int(window_s) * 100
    new_pos = new_frames // 2

    previous_data = _external_data_files(encoder_path)
    model = onnx.load(str(encoder_path), load_external_data=True)
    graph = model.graph

    old_frames = 3000
    if graph.input:
        dims = graph.input[0].type.tensor_type.shape.dim
        if len(dims) >= 3 and dims[2].dim_value:
            old_frames = int(dims[2].dim_value)
    old_pos = old_frames // 2

    if old_frames != new_frames:
        for idx, init in enumerate(list(graph.initializer)):
            if len(init.dims) == 2 and init.dims[0] == old_pos:
                sliced = np.array(numpy_helper.to_array(init)[:new_pos], copy=True)
                graph.initializer[idx].CopyFrom(numpy_helper.from_array(sliced, name=init.name))
            elif (
                init.data_type in (TensorProto.INT32, TensorProto.INT64)
                and len(init.dims) == 1
                and init.dims[0] <= 8
            ):
                arr = numpy_helper.to_array(init)
                vals = arr.tolist()
                if old_pos in vals:
                    updated = np.array(
                        [new_pos if v == old_pos else v for v in vals],
                        dtype=arr.dtype,
                    )
                    graph.initializer[idx].CopyFrom(
                        numpy_helper.from_array(updated, name=init.name)
                    )

        for node in graph.node:
            if node.op_type != "Constant":
                continue
            for attr in node.attribute:
                if attr.name != "value":
                    continue
                tensor = attr.t
                if (
                    tensor.data_type in (TensorProto.INT32, TensorProto.INT64)
                    and len(tensor.dims) == 1
                    and tensor.dims[0] <= 8
                ):
                    arr = numpy_helper.to_array(tensor)
                    vals = arr.tolist()
                    if old_pos in vals:
                        updated = np.array(
                            [new_pos if v == old_pos else v for v in vals],
                            dtype=arr.dtype,
                        )
                        tensor.CopyFrom(numpy_helper.from_array(updated, name=tensor.name))

        if graph.input:
            dims = graph.input[0].type.tensor_type.shape.dim
            if len(dims) >= 3 and dims[2].dim_value == old_frames:
                dims[2].dim_value = new_frames
        if graph.output:
            dims = graph.output[0].type.tensor_type.shape.dim
            if len(dims) >= 2 and dims[1].dim_value == old_pos:
                dims[1].dim_value = new_pos

        if previous_data or model.ByteSize() >= 1024 * 1024 * 1024:
            data_name = f"{encoder_path.name}_data"
            _replace_onnx(model, encoder_path, data_name)
            data_path = encoder_path.parent / data_name
            for leftover in previous_data:
                if leftover.resolve() != data_path.resolve() and leftover.is_file():
                    leftover.unlink()
        else:
            onnx.save_model(model, str(encoder_path))
        del model
        gc.collect()

    update_window_configs(directory, int(window_s))


def build_onnx_pipeline(
    options: PipelineOptions,
    *,
    backend: OnnxBackend,
    pruning: HeadPruning | None,
    quantization: OnnxQuantization | None = None,
    window: EncoderWindow | None = None,
    recipe: dict[str, Any],
) -> PipelineResult:
    """Execute an ONNX-backed modular optimization pipeline on CPU or CUDA."""
    dtype = check_dtype(options.dtype) if options.dtype is not None else (
        "fp16" if options.fp16 else backend.dtype
    )
    if quantization is not None and dtype != "fp32":
        raise ValueError(
            f"ONNX {quantization.scheme} requires an fp32 base graph, got dtype={dtype!r}"
        )
    window_s = int(window.window) if window is not None else 30

    slug_parts = [checkpoint_name(options.model)]
    if pruning is not None:
        slug_parts.append(f"prune-{pruning.strategy}")
    slug_parts.append(quantization.scheme if quantization is not None else dtype)
    if window_s != 30:
        slug_parts.append(f"window-{window_s}")
    default_dest = Path("models") / "onnx" / "-".join(slug_parts)
    destination = Path(options.output) if options.output is not None else default_dest

    if pruning is None:
        destination = export_onnx_model(
            options.model,
            dtype=dtype,
            output=destination,
            force=options.force,
            check=options.check if (quantization is None and window_s == 30) else False,
            device=options.device,
            num_threads=options.num_threads,
        )
        if window_s != 30:
            truncate_onnx_encoder_window(destination, window_s)
    else:
        _prepare_dir(destination, options.force)
        repo = huggingface_repo(options.model)
        with TemporaryDirectory(prefix="whisper-onnx-pruned-") as tmp, materialize_calibration_corpus(
            options
        ) as calib_path:
            root = Path(tmp)
            fp16_dir = root / "fp16"
            pruned_ir = root / "pruned_ir"
            export_openvino_model(
                options.model,
                weight_format="fp16",
                output=fp16_dir,
                force=True,
                check=False,
                device="cpu",
                num_threads=options.num_threads,
            )
            optimize_ir(
                fp16_dir,
                pruned_ir,
                source=fp16_dir,
                encoder="fp16",
                decoder="fp16",
                scheme="symmetric",
                fuse_gelu=False,
                prune=pruning.strategy,
                calibration_data=calib_path,
                encoder_keep_ratio=pruning.encoder_keep_ratio,
                decoder_keep_ratio=pruning.decoder_keep_ratio,
                model_name=options.model,
            )
            if window_s != 30:
                truncate_openvino_encoder_window(pruned_ir, window_s)
            convert_ir_to_onnx(pruned_ir, destination)
            for asset in ("config.json", "generation_config.json"):
                src = pruned_ir / asset
                if src.is_file():
                    shutil.copyfile(src, destination / asset)
            if dtype == "fp16":
                cast_graphs_to_fp16(destination)
            save_processor(repo, destination)
            write_export_meta(destination, options.model, dtype, repo)
            if window_s != 30:
                update_window_configs(destination, window_s)

    if quantization is not None:
        quantize_onnx_directory(
            destination,
            destination,
            scheme=quantization.scheme,
            device=options.device,
            utterances=options.utterances,
            model_name=options.model,
            language=options.language,
            num_threads=options.num_threads,
            per_channel=quantization.per_channel,
            max_calibration_samples=quantization.max_calibration_samples,
        )

    base_engine = OnnxWhisperEngine(
        model_name=options.model,
        model_dir=destination,
        dtype=dtype,
        device=options.device,
        num_threads=options.num_threads,
        language=options.language,
        task=options.task,
        temperature=options.temperature,
        beam_size=options.beam_size,
        condition_on_previous_text=options.condition_on_previous_text,
    )
    engine = wrap_encoder_window(base_engine, window, runtime_trim=False)
    if (pruning is not None or quantization is not None or window_s != 30) and options.check:
        from whisper_realtime.audio import TARGET_SAMPLE_RATE

        engine.transcribe(np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)
    return PipelineResult(engine=engine, artifact_dir=destination, recipe=recipe)
