"""Calibrate Whisper on one split and save static INT8 linear weights.

The benchmark engine loads the directory later. Calibration audio is not the
audio the benchmark scores: pass ``--split validation`` here and ``--split test``
to ``whisper-bench --engine quantization``.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.data.librispeech import load_librispeech
from whisper_realtime.data.manifest import load_manifest
from whisper_realtime.engines.openai_whisper import OpenAIWhisperEngine
from whisper_realtime.quant_models import (
    DEFAULT_QUANT_SCHEME,
    QUANT_SCHEMES,
    check_quantization,
    default_export_dir,
    write_export_meta,
)
from whisper_realtime.static_quant import (
    linear_module_names,
    load_fp32_whisper,
    observe_linears,
    quantize_observed,
    save_quantized_weights,
    weights_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-quant-export",
        description=(
            "Calibrate INT4 or INT8 Whisper weights on a LibriSpeech split and save them."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  whisper-quant-export --model tiny.en --quantization static-int8 "
            "--split validation --limit 20\n"
            "  whisper-quant-export --model large-v3 --quantization static-int4 "
            "--subset clean --split validation --limit 100\n"
            "  whisper-quant-export --model base.en --quantization encoder-static-int8 "
            "--manifest data/calib.jsonl\n"
        ),
    )
    parser.add_argument(
        "--model",
        default="tiny.en",
        help="Whisper checkpoint. Default: tiny.en",
    )
    parser.add_argument(
        "--quantization",
        choices=QUANT_SCHEMES,
        default=DEFAULT_QUANT_SCHEME,
        help=(
            "Which linear layers to calibrate and save, and at which width. "
            "static-int8 and static-int4 cover the whole model. "
            "Default: static-int8."
        ),
    )
    parser.add_argument("--subset", default="clean", choices=("clean", "other"))
    parser.add_argument(
        "--split",
        default="validation",
        help=(
            "LibriSpeech split used only to collect activation ranges. "
            "Default: validation, leaving test for the benchmark."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Keep the first N utterances.")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest", type=Path, help="JSONL corpus used instead of LibriSpeech.")
    parser.add_argument("--language", default="en")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--condition-on-previous-text", action="store_true")
    parser.add_argument("--download-root", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Weight directory. Default: models/quant/<model>-<quantization>.",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing export directory.")
    parser.add_argument(
        "--check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load the saved weights and transcribe one second of silence. Default: on.",
    )
    parser.add_argument("--threads", type=int, default=None, help="torch threads for calibration.")
    return parser


def calibrate_and_save(model, scheme: str, utterances, options: dict, weights_file: Path) -> int:
    """Transcribe ``utterances`` in fp32, then write INT8 specs for ``scheme``."""
    names = linear_module_names(model, scheme)
    if not names:
        raise RuntimeError(f"{scheme} found no Linear layers")
    engine = OpenAIWhisperEngine(
        model=model,
        model_name=str(options["model_name"]),
        device="cpu",
        num_threads=options.get("num_threads"),
        language=options.get("language", "en"),
        temperature=float(options.get("temperature", 0.0)),
        beam_size=options.get("beam_size"),
        condition_on_previous_text=bool(options.get("condition_on_previous_text", False)),
        fp16=False,
    )
    with observe_linears(model, names) as ranges:
        total = len(utterances)
        for index, utterance in enumerate(utterances, start=1):
            _stderr(f"calibrate {index}/{total} {utterance.id}")
            engine.transcribe(utterance.samples, utterance.sample_rate)
    specs = quantize_observed(model, ranges, scheme)
    save_quantized_weights(weights_file, scheme, specs)
    return len(specs)


def verify_exported_model(
    model_dir: Path,
    *,
    model_name: str,
    scheme: str,
    num_threads: int | None,
) -> str:
    """Load through the benchmark engine so a bad weight file fails here."""
    from whisper_realtime.engines.quant_whisper import QuantizationWhisperEngine

    engine = QuantizationWhisperEngine(
        model_name=model_name,
        model_dir=model_dir,
        quantization=scheme,
        num_threads=num_threads,
        language="en",
    )
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    return engine.transcribe(silence, TARGET_SAMPLE_RATE)


def export_model(
    model: str,
    *,
    quantization: str = DEFAULT_QUANT_SCHEME,
    utterances,
    calibration: dict,
    output: Path | None = None,
    force: bool = False,
    check: bool = True,
    num_threads: int | None = None,
    download_root: str | None = None,
    language: str = "en",
    temperature: float = 0.0,
    beam_size: int | None = None,
    condition_on_previous_text: bool = False,
) -> Path:
    """Calibrate ``model`` on ``utterances`` and write the engine directory."""
    if not model or not str(model).strip():
        raise ValueError("model must be a non-empty Whisper name")
    if num_threads is not None and num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if beam_size is not None and beam_size < 1:
        raise ValueError("beam_size must be >= 1")
    scheme = check_quantization(quantization)
    if not utterances or not any(len(item.samples) for item in utterances):
        raise ValueError("calibration needs at least one non-empty utterance")
    destination = Path(output) if output is not None else default_export_dir(model, scheme)
    _prepare_destination(destination, force)
    loaded = load_fp32_whisper(model, download_root)
    options = {
        "model_name": model,
        "language": language,
        "temperature": temperature,
        "beam_size": beam_size,
        "condition_on_previous_text": condition_on_previous_text,
        "num_threads": num_threads,
    }
    count = calibrate_and_save(loaded, scheme, utterances, options, weights_path(destination))
    del loaded
    import gc

    gc.collect()
    record = dict(calibration)
    record.update(
        utterances=len(utterances),
        language=language,
        temperature=temperature,
        beam_size=beam_size,
        condition_on_previous_text=condition_on_previous_text,
    )
    write_export_meta(destination, model, scheme, layers=count, calibration=record)
    if check:
        _stderr(f"check: loading {destination}")
        text = verify_exported_model(
            destination,
            model_name=model,
            scheme=scheme,
            num_threads=num_threads,
        )
        _stderr(f"check transcript: {text!r}")
    return destination


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads is not None and args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if args.beam_size is not None and args.beam_size < 1:
        raise SystemExit("--beam-size must be >= 1")
    utterances, calibration = _load_calibration(args)
    destination = export_model(
        args.model,
        quantization=args.quantization,
        utterances=utterances,
        calibration=calibration,
        output=args.output,
        force=args.force,
        check=args.check,
        num_threads=args.threads,
        download_root=str(args.download_root) if args.download_root else None,
        language=args.language,
        temperature=args.temperature,
        beam_size=args.beam_size,
        condition_on_previous_text=args.condition_on_previous_text,
    )
    print(f"model: {destination}")
    print(
        "bench: whisper-bench --engine quantization "
        f"--model {args.model} --quantization {args.quantization} --dtype fp16 --device cuda"
    )
    return 0


def _load_calibration(args: argparse.Namespace):
    if args.manifest is not None:
        path = args.manifest.resolve()
        utterances = load_manifest(path)
        if args.shuffle:
            random.Random(args.seed).shuffle(utterances)
        if args.limit is not None:
            utterances = utterances[: args.limit]
        return utterances, {
            "manifest": str(path),
            "limit": args.limit,
            "shuffle": args.shuffle,
            "seed": args.seed,
        }
    utterances = load_librispeech(
        subset=args.subset,
        split=args.split,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    return utterances, {
        "subset": args.subset,
        "split": args.split,
        "limit": args.limit,
        "shuffle": args.shuffle,
        "seed": args.seed,
    }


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
