"""Export a Whisper checkpoint to ONNX for the benchmark engine.

Optimum performs the conversion. This module chooses the checkpoint, the
floating-point dtype, and the directory the engine already knows how to load.
A one-second silence clip then goes through that engine, so a failed graph is
reported before a benchmark run.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.onnx_models import (
    DEFAULT_ONNX_DTYPE,
    ONNX_DTYPES,
    check_dtype,
    default_export_dir,
    huggingface_repo,
    write_export_meta,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-onnx-export",
        description="Convert a Whisper checkpoint to ONNX for ONNX Runtime.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  whisper-onnx-export --model tiny.en\n"
            "  whisper-onnx-export --model base.en --dtype fp16\n"
            "  whisper-onnx-export --model openai/whisper-small --dtype fp32\n"
        ),
    )
    parser.add_argument(
        "--model",
        default="tiny.en",
        help=(
            "Whisper size (tiny, tiny.en, base, base.en, small, small.en, "
            "medium, medium.en, large-v3, turbo) or a Hugging Face repo id. "
            "Default: tiny.en"
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=ONNX_DTYPES,
        default=DEFAULT_ONNX_DTYPE,
        help="Floating-point precision of the exported graph. Default: fp32.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="ONNX directory. Default: models/onnx/<model>-<dtype>.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing export directory.",
    )
    parser.add_argument(
        "--check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load the graph and transcribe one second of silence. Default: on.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used by the check: cpu or cuda. Default: cpu.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="intra_op_num_threads for the check.",
    )
    return parser


def optimum_dtype(dtype: str) -> str:
    """Precision passed to Optimum.

    Tracing Whisper directly in fp16 emits ``LayerNormalization`` nodes whose
    inputs are a mix of float32 and float16. ONNX Runtime refuses to load that
    graph. fp16 is traced in fp32 and cast afterwards.
    """
    check_dtype(dtype)
    if dtype == "fp16":
        return "fp32"
    return dtype


# The past-key decoder is the third graph. Optimum's post-process merges it
# with the plain decoder into one protobuf. large-v3 is past the 2 GB protobuf
# limit, so that merge aborts the export. The runtime loads the three files.
ONNX_EXPORT_TASK = "automatic-speech-recognition-with-past"


def optimum_export_args(repo: str, output: Path, dtype: str) -> list[str]:
    """Arguments for ``optimum-cli export onnx``.

    The task writes the encoder, the decoder, and the past-key decoder.
    ``--no-post-process`` keeps those three files: the merged decoder does not
    fit in one protobuf for large-v3. ``--dtype`` is the graph precision
    passed to Optimum.
    """
    return [
        "export",
        "onnx",
        "--model",
        repo,
        "--task",
        ONNX_EXPORT_TASK,
        "--dtype",
        dtype,
        "--no-post-process",
        str(output),
    ]


def _load_optimum_main():
    try:
        importlib.import_module("optimum.onnxruntime")
        from optimum.commands.optimum_cli import main as optimum_main
    except ImportError as exc:
        raise ImportError(
            "optimum-onnx is not installed. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc
    return optimum_main


def run_optimum_export(arguments: list[str]) -> None:
    # Optimum imports Transformers models that call torch.cuda.is_available.
    # On WSL that probe segfaults inside cuInit unless the matching NVIDIA
    # PTX library is loaded first. The benchmark uses the same guard.
    from whisper_realtime.cuda_runtime import prepare_cuda_runtime

    prepare_cuda_runtime()
    optimum_main = _load_optimum_main()
    previous = sys.argv
    try:
        sys.argv = ["optimum-cli", *arguments]
        optimum_main()
    except SystemExit as exc:
        code = exc.code
        if code not in (0, None):
            raise SystemExit(code if isinstance(code, int) else 1) from exc
    finally:
        sys.argv = previous


def exported_onnx(output: Path) -> list[Path]:
    return sorted(path for path in output.rglob("*.onnx") if path.is_file())


def _graphs_to_cast(directory: Path) -> list[Path]:
    """Encoder, decoder, past-key decoder, and the merged decoder when present."""
    files = {path.name: path for path in exported_onnx(directory)}
    names = (
        "encoder_model.onnx",
        "decoder_model.onnx",
        "decoder_with_past_model.onnx",
        "decoder_model_merged.onnx",
    )
    selected = [files[name] for name in names if name in files]
    return selected or exported_onnx(directory)


def repair_fp16_layernorm(model) -> int:
    """Put fp16 activations through a blocked fp32 LayerNormalization.

    The fp16 converter keeps the scale and bias in float32, but without shape
    information it never inserts the casts around the node. ONNX Runtime then
    refuses the graph. Returns how many LayerNormalization nodes were patched.
    """
    from onnx import NodeProto, TensorProto, helper

    graph = model.graph
    # Hold every node for the whole rewrite. A bare iteration of a large
    # GraphProto recycles protobuf wrappers, so ids and stored nodes would alias.
    nodes = list(graph.node)
    init_type = {tensor.name: tensor.data_type for tensor in graph.initializer}

    def cast_target(node) -> int | None:
        if node.op_type != "Cast":
            return None
        for attr in node.attribute:
            if attr.name == "to":
                return int(attr.i)
        return None

    produced_by = {}
    for node in nodes:
        for output in node.output:
            produced_by[output] = node
    consumers: dict[str, list[tuple]] = {}
    for node in nodes:
        for index, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, index))

    extra_before: dict[int, list] = {}
    extra_after: dict[int, list] = {}
    patched = 0
    for node in nodes:
        if node.op_type != "LayerNormalization" or len(node.input) < 2:
            continue
        if init_type.get(node.input[1]) != TensorProto.FLOAT:
            continue
        changed = False
        activation = node.input[0]
        producer = produced_by.get(activation)
        if producer is None or cast_target(producer) != TensorProto.FLOAT:
            cast_name = f"{activation}/to_ln_fp32"
            extra_before.setdefault(id(node), []).append(
                helper.make_node("Cast", [activation], [cast_name], to=TensorProto.FLOAT, name=cast_name)
            )
            node.input[0] = cast_name
            changed = True
        for output in list(node.output):
            if not output:
                continue
            users = consumers.get(output, [])
            if not users or all(cast_target(user) == TensorProto.FLOAT16 for user, _ in users):
                continue
            cast_name = f"{output}/to_fp16"
            extra_after.setdefault(id(node), []).append(
                helper.make_node("Cast", [output], [cast_name], to=TensorProto.FLOAT16, name=cast_name)
            )
            for user, index in users:
                user.input[index] = cast_name
            changed = True
        if changed:
            patched += 1
    if patched == 0:
        return 0
    rebuilt = []
    for node in nodes:
        rebuilt.extend(extra_before.get(id(node), []))
        copied = NodeProto()
        copied.CopyFrom(node)
        rebuilt.append(copied)
        rebuilt.extend(extra_after.get(id(node), []))
    del graph.node[:]
    graph.node.extend(rebuilt)
    return patched


def drop_duplicate_node_names(model) -> int:
    """Keep the first node of each name.

    A second fp16 pass appends another ``graph_input_cast`` / ``graph_output_cast``
    with the same name. ONNX Runtime rejects the graph. Returns how many nodes
    were removed.
    """
    from onnx import NodeProto

    graph = model.graph
    nodes = list(graph.node)
    seen: set[str] = set()
    kept = []
    removed = 0
    for node in nodes:
        if node.name and node.name in seen:
            removed += 1
            continue
        if node.name:
            seen.add(node.name)
        copied = NodeProto()
        copied.CopyFrom(node)
        kept.append(copied)
    if removed == 0:
        return 0
    del graph.node[:]
    graph.node.extend(kept)
    return removed


def cast_graphs_to_fp16(directory: Path) -> None:
    """Cast exported graphs to fp16 and leave LayerNormalization in fp32.

    The cast inserts conversions around the blocked nodes, so every
    LayerNormalization input stays float32. Graph inputs and outputs stay
    float32 as well: the benchmark feeds a float32 mel and reads float logits.
    """
    try:
        import onnx
        from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
    except ImportError as exc:
        raise ImportError(
            "onnx and onnxruntime are required to cast an export to fp16. "
            "Install the onnx extra: pip install -e '.[onnx]'"
        ) from exc

    import gc

    paths = _graphs_to_cast(directory)
    block = list(DEFAULT_OP_BLOCK_LIST) + ["LayerNormalization"]
    for path in paths:
        _stderr(f"fp16: casting {path.name}; LayerNormalization stays fp32")
        previous_data = _external_data_files(path)
        model = _load_onnx(path)
        converted = convert_float_to_float16(
            model,
            keep_io_types=True,
            disable_shape_infer=True,
            op_block_list=block,
        )
        patched = repair_fp16_layernorm(converted)
        if patched:
            _stderr(f"fp16: inserted casts around {patched} LayerNormalization nodes in {path.name}")
        removed = drop_duplicate_node_names(converted)
        if removed:
            _stderr(f"fp16: removed {removed} duplicate nodes from {path.name}")
        del model
        data_name = f"{path.name}_data"
        _replace_onnx(converted, path, data_name)
        del converted
        gc.collect()
        data_path = path.parent / data_name
        for leftover in previous_data:
            if leftover.resolve() != data_path.resolve() and leftover.is_file():
                leftover.unlink()


def _load_onnx(path: Path):
    import onnx

    # Shape inference loads a second copy of the weights. On a multi-gigabyte
    # Whisper graph that second copy is what pushes a 16 GB WSL over the edge.
    if _weight_bytes(path) > 512 * 1024 * 1024:
        return onnx.load(str(path), load_external_data=True)
    inferred = path.with_name(f".{path.name}.shapes")
    try:
        onnx.shape_inference.infer_shapes_path(str(path), str(inferred), data_prop=True)
        return onnx.load(str(inferred), load_external_data=True)
    finally:
        inferred.unlink(missing_ok=True)
        for extra in path.parent.glob(f".{path.name}.shapes*"):
            if extra.is_file():
                extra.unlink()


def _weight_bytes(path: Path) -> int:
    total = path.stat().st_size if path.is_file() else 0
    for extra in _external_data_files(path):
        if extra.is_file():
            total += extra.stat().st_size
    return total


def _external_data_files(path: Path) -> list[Path]:
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(path), load_external_data=False)
    files: list[Path] = []
    for tensor in model.graph.initializer:
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        for entry in tensor.external_data:
            if entry.key == "location":
                files.append(path.parent / entry.value)
    return files


def _replace_onnx(model, path: Path, data_name: str) -> None:
    import onnx

    work = path.parent / f".{path.name}.fp16"
    work.mkdir(parents=True, exist_ok=True)
    temporary = work / path.name
    onnx.save_model(
        model,
        str(temporary),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
    )
    temporary.replace(path)
    produced = work / data_name
    if produced.is_file():
        produced.replace(path.parent / data_name)
    work.rmdir()


def save_processor(repo: str, destination: Path) -> None:
    """Copy the tokenizer and feature extractor next to the ONNX files.

    The benchmark engine loads both from the export directory and does not go
    back to the Hub at transcription time.
    """
    from whisper_realtime.cuda_runtime import prepare_cuda_runtime

    prepare_cuda_runtime()
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "transformers is not installed. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc
    AutoProcessor.from_pretrained(repo).save_pretrained(destination)


def verify_exported_model(
    model_dir: Path,
    *,
    model_name: str,
    dtype: str,
    device: str,
    num_threads: int | None,
) -> str:
    """Run the benchmark engine on silence so load failures show up here."""
    from whisper_realtime.engines.onnx_whisper import OnnxWhisperEngine

    engine = OnnxWhisperEngine(
        model_name=model_name,
        model_dir=model_dir,
        dtype=dtype,
        device=device,
        num_threads=num_threads,
        language="en",
    )
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    return engine.transcribe(silence, TARGET_SAMPLE_RATE)


def export_model(
    model: str,
    *,
    dtype: str = DEFAULT_ONNX_DTYPE,
    output: Path | None = None,
    force: bool = False,
    check: bool = True,
    device: str = "cpu",
    num_threads: int | None = None,
) -> Path:
    """Convert ``model`` and write the ONNX directory the engine loads."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty Whisper name")
    if num_threads is not None and num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    dtype = check_dtype(dtype)
    destination = Path(output) if output is not None else default_export_dir(model, dtype)
    _prepare_destination(destination, force)
    repo = huggingface_repo(model)
    arguments = optimum_export_args(repo, destination, optimum_dtype(dtype))
    _stderr("export: " + " ".join(arguments))
    run_optimum_export(arguments)
    if not exported_onnx(destination):
        raise RuntimeError(f"ONNX export finished without an .onnx file in {destination}")
    if dtype == "fp16":
        cast_graphs_to_fp16(destination)
    save_processor(repo, destination)
    write_export_meta(destination, model, dtype, repo)
    if check:
        _stderr(f"check: loading {destination} on {device}")
        text = verify_exported_model(
            destination,
            model_name=model,
            dtype=dtype,
            device=device,
            num_threads=num_threads,
        )
        _stderr(f"check transcript: {text!r}")
    return destination


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads is not None and args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    destination = export_model(
        args.model,
        dtype=args.dtype,
        output=args.output,
        force=args.force,
        check=args.check,
        device=args.device,
        num_threads=args.threads,
    )
    print(f"model: {destination}")
    print(
        "bench: whisper-bench --engine onnx "
        f"--model {args.model} --dtype {args.dtype} --device {args.device}"
    )
    return 0


def _prepare_destination(destination: Path, force: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"export path is a file: {destination}")
    if destination.is_dir() and any(destination.iterdir()):
        if not force:
            raise FileExistsError(
                f"{destination} already exists. Pass --force to replace the exported model."
            )
        import shutil

        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
