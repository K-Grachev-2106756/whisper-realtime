"""Export a Whisper checkpoint to an OpenVINO IR and compress its weights.

Optimum performs the conversion and NNCF weight compression. This module only
chooses the checkpoint, the weight format, and the directory the benchmark
engine already knows how to load. A one-second silence clip then goes through
that engine, so a failed IR is reported before a benchmark run.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.openvino_models import (
    DEFAULT_WEIGHT_FORMAT,
    WEIGHT_FORMATS,
    check_weight_format,
    default_export_dir,
    huggingface_repo,
    write_export_meta,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-openvino-export",
        description="Convert a Whisper checkpoint to OpenVINO IR and compress its weights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  whisper-openvino-export --model tiny.en\n"
            "  whisper-openvino-export --model base.en --weight-format fp16\n"
            "  whisper-openvino-export --model openai/whisper-small --weight-format int8\n"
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
        "--weight-format",
        choices=WEIGHT_FORMATS,
        default=DEFAULT_WEIGHT_FORMAT,
        help="Weight compression applied while the graph is converted. Default: int8.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="IR directory. Default: models/openvino/<model>-<weight-format>.",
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
        help="Compile the IR and transcribe one second of silence. Default: on.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="OpenVINO device used by the check. Default: cpu.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="INFERENCE_NUM_THREADS for the check.",
    )
    return parser


def optimum_export_args(repo: str, output: Path, weight_format: str) -> list[str]:
    """Arguments for ``optimum-cli export openvino``.

    The flags match the OpenVINO GenAI Whisper export: stateful IR, converted
    tokenizer, and NNCF weight compression via ``--weight-format``.
    """
    return [
        "export",
        "openvino",
        "--trust-remote-code",
        "--model",
        repo,
        "--weight-format",
        weight_format,
        str(output),
    ]


def _load_optimum_main():
    try:
        importlib.import_module("optimum.intel")
        from optimum.commands.optimum_cli import main as optimum_main
    except ImportError as exc:
        raise ImportError(
            "optimum-intel is not installed. Install the openvino extra: "
            "pip install -e '.[openvino]'"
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


def exported_ir(output: Path) -> list[Path]:
    return sorted(output.glob("*.xml"))


def verify_exported_model(
    model_dir: Path,
    *,
    model_name: str,
    device: str,
    num_threads: int | None,
) -> str:
    """Run the benchmark engine on silence so compilation failures show up here."""
    from whisper_realtime.engines.openvino_whisper import OpenVINOWhisperEngine

    engine = OpenVINOWhisperEngine(
        model_name=model_name,
        model_dir=model_dir,
        device=device,
        num_threads=num_threads,
        language="en",
    )
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    return engine.transcribe(silence, TARGET_SAMPLE_RATE)


def export_model(
    model: str,
    *,
    weight_format: str = DEFAULT_WEIGHT_FORMAT,
    output: Path | None = None,
    force: bool = False,
    check: bool = True,
    device: str = "cpu",
    num_threads: int | None = None,
) -> Path:
    """Convert ``model`` and write the IR directory the engine loads."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty Whisper name")
    if num_threads is not None and num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    weight_format = check_weight_format(weight_format)
    destination = Path(output) if output is not None else default_export_dir(model, weight_format)
    _prepare_destination(destination, force)
    repo = huggingface_repo(model)
    arguments = optimum_export_args(repo, destination, weight_format)
    _stderr("export: " + " ".join(arguments))
    run_optimum_export(arguments)
    if not exported_ir(destination):
        raise RuntimeError(f"OpenVINO export finished without an IR .xml file in {destination}")
    write_export_meta(destination, model, weight_format, repo)
    if check:
        _stderr(f"check: compiling {destination} on {device}")
        text = verify_exported_model(
            destination,
            model_name=model,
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
        weight_format=args.weight_format,
        output=args.output,
        force=args.force,
        check=args.check,
        device=args.device,
        num_threads=args.threads,
    )
    print(f"model: {destination}")
    print(
        "bench: whisper-bench --engine openvino "
        f"--model {args.model} --weight-format {args.weight_format}"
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
