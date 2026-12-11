"""Unified CLI for composing, building, and benchmarking modular Whisper optimizations."""

import argparse
import json
import random
import sys
from pathlib import Path

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.report import format_summary
from whisper_realtime.benchmark.runner import run_benchmark
from whisper_realtime.data.librispeech import load_librispeech
from whisper_realtime.data.manifest import load_manifest
from whisper_realtime.metrics.text import resolve_normalizer
from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    PRUNING_STRATEGIES,
)
from whisper_realtime.optimizations.base import PipelineOptions
from whisper_realtime.optimizations.pipeline import (
    KNOWN_STEP_NAMES,
    OptimizationPipeline,
    parse_steps,
)
from whisper_realtime.optimizations.torch_ops import (
    DEFAULT_WINDOW_MARGIN_S,
    DEFAULT_WINDOW_OVERLAP_S,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-export",
        description="Compose modular Whisper optimizations (pruning, TorchAO INT8/INT4, compile, OpenVINO, GELU fusion, ONNX).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  whisper-export --model tiny.en --steps torch-int8 --split validation --limit 20\n"
            "  whisper-export --model tiny.en --steps torch-int8,compile --split validation --limit 20 --bench\n"
            "  whisper-export --model tiny.en --steps prune,torch-int8,compile --split validation --limit 20\n"
            "  whisper-export --model tiny.en --steps openvino\n"
            "  whisper-export --model tiny.en --steps openvino,ov-int8-int4\n"
            "  whisper-export --model tiny.en --steps openvino,gelu-fuse,ov-int8-int4 --calibration-data data/calib.jsonl\n"
            "  whisper-export --model tiny.en --steps prune,openvino,ov-int8-int4 --calibration-data data/calib.jsonl\n"
            "  whisper-export --model tiny.en --steps onnx\n"
            "  whisper-export --model tiny.en --steps onnx,onnx-dynamic-int8\n"
            "  whisper-export --model tiny.en --steps onnx,onnx-static-int8 --device cuda --split validation --limit 20\n"
            "  whisper-export --model tiny.en --steps prune,onnx --calibration-data data/calib.jsonl\n"
            f"\nknown steps:\n  {', '.join(KNOWN_STEP_NAMES)}\n"
        ),
    )
    parser.add_argument("--model", default="tiny.en", help="Whisper checkpoint. Default: tiny.en")
    parser.add_argument(
        "--steps",
        nargs="+",
        required=True,
        help="Comma- or space-separated optimization modules to compose.",
    )
    parser.add_argument("--device", default="cpu", help="Target device: cpu or cuda (cuda:N). Default: cpu.")
    parser.add_argument(
        "--dtype",
        choices=("fp32", "fp16", "bf16"),
        default=None,
        help="Floating-point precision for Torch (fp32/fp16 on CUDA) or ONNX (fp32/fp16/bf16).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Run PyTorch/ONNX floating-point parts in fp16 (requires --device cuda for PyTorch).",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--language", default="en")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--condition-on-previous-text", action="store_true")
    parser.add_argument("--download-root", type=Path, default=None)
    parser.add_argument(
        "--prune-strategy",
        choices=PRUNING_STRATEGIES,
        default="custom",
        help="Pruning strategy used when step 'prune' is selected. Default: custom.",
    )
    parser.add_argument("--encoder-keep-ratio", type=float, default=ENCODER_KEEP_RATIO)
    parser.add_argument("--decoder-keep-ratio", type=float, default=DECODER_KEEP_RATIO)
    parser.add_argument(
        "--ov-scheme",
        choices=("symmetric", "asymmetric"),
        default="symmetric",
        help="OpenVINO NNCF compression scheme. Default: symmetric.",
    )
    parser.add_argument(
        "--window-overlap",
        type=float,
        default=DEFAULT_WINDOW_OVERLAP_S,
        help=(
            "Overlap in seconds when an utterance exceeds the active chunk length "
            "(applies to window-20, window-30, and long window-adaptive clips). Default: 2.0."
        ),
    )
    parser.add_argument(
        "--window-margin",
        type=float,
        default=DEFAULT_WINDOW_MARGIN_S,
        help=(
            "Trailing silence margin in seconds reserved inside fixed encoder windows "
            "(e.g. 3.0s caps window-20 audio chunks to 17s so greedy decoding does not loop). "
            "Default: 3.0."
        ),
    )
    parser.add_argument("--calibration-data", type=Path, default=None, help="Audio dir or JSONL manifest for calibration.")
    parser.add_argument("--subset", default="clean", choices=("clean", "other"))
    parser.add_argument("--split", default=None, help="LibriSpeech calibration split (e.g. validation).")
    parser.add_argument("--limit", type=int, default=None, help="Max calibration utterances.")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None, help="Artifact output directory.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing artifact directory.")
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bench", action="store_true", help="Immediately benchmark the resulting engine.")
    parser.add_argument("--bench-split", default="test", help="LibriSpeech split for --bench. Default: test.")
    parser.add_argument("--bench-manifest", type=Path, default=None, help="JSONL manifest for --bench.")
    parser.add_argument("--bench-limit", type=int, default=20, help="Utterance limit for --bench.")
    parser.add_argument("--bench-mode", nargs="+", choices=("offline", "streaming"), default=("offline",))
    parser.add_argument("--bench-strategy", choices=("independent", "growing-buffer"), default="independent")
    parser.add_argument("--bench-chunk-s", type=float, default=5.0)
    parser.add_argument("--bench-shuffle", action="store_true")
    parser.add_argument("--bench-seed", type=int, default=0)
    parser.add_argument("--bench-output", type=Path, default=None, help="JSON report output for --bench.")
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _load_calibration_utterances(args: argparse.Namespace):
    if args.calibration_data is not None and args.calibration_data.is_file():
        utterances = load_manifest(args.calibration_data)
        if args.shuffle:
            random.Random(args.seed).shuffle(utterances)
        if args.limit is not None:
            utterances = utterances[: args.limit]
        return utterances, {"manifest": str(args.calibration_data.resolve()), "limit": args.limit}
    if args.split is not None:
        utterances = load_librispeech(
            subset=args.subset,
            split=args.split,
            limit=args.limit,
            shuffle=args.shuffle,
            seed=args.seed,
        )
        return utterances, {"subset": args.subset, "split": args.split, "limit": args.limit}
    return None, {}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = parse_steps(
        args.steps,
        prune_strategy=args.prune_strategy,
        encoder_keep_ratio=args.encoder_keep_ratio,
        decoder_keep_ratio=args.decoder_keep_ratio,
        ov_scheme=args.ov_scheme,
        window_overlap_s=args.window_overlap,
        window_margin_s=args.window_margin,
    )
    pipeline = OptimizationPipeline(steps)
    utterances, calibration = _load_calibration_utterances(args)
    options = PipelineOptions(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        fp16=args.fp16,
        output=args.output,
        force=args.force,
        check=args.check,
        num_threads=args.threads,
        download_root=str(args.download_root) if args.download_root else None,
        language=args.language,
        temperature=args.temperature,
        beam_size=args.beam_size,
        condition_on_previous_text=args.condition_on_previous_text,
        utterances=utterances,
        calibration=calibration,
        calibration_data=args.calibration_data,
    )
    result = pipeline.build(options)
    if result.artifact_dir is not None:
        print(f"artifact: {result.artifact_dir}", flush=True)
    print(f"engine: {result.engine.name}", flush=True)
    print(f"recipe: {json.dumps(result.recipe)}", flush=True)

    if args.bench:
        if args.bench_manifest is not None:
            data = load_manifest(args.bench_manifest)
            if args.bench_shuffle:
                random.Random(args.bench_seed).shuffle(data)
            if args.bench_limit is not None:
                data = data[: args.bench_limit]
            dataset_name = f"manifest:{args.bench_manifest.resolve()}"
        else:
            data = load_librispeech(
                subset=args.subset,
                split=args.bench_split,
                limit=args.bench_limit,
                shuffle=args.bench_shuffle,
                seed=args.bench_seed,
            )
            dataset_name = f"openslr/librispeech_asr/{args.subset}/{args.bench_split}"
        config = BenchmarkConfig(
            modes=tuple(args.bench_mode),
            chunk_s=args.bench_chunk_s,
            streaming_strategy=args.bench_strategy,
            warmup=args.warmup,
        )
        report = run_benchmark(
            result.engine,
            data,
            config,
            normalizer=resolve_normalizer(),
            dataset=dataset_name,
            metadata={"recipe": result.recipe},
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
        print(format_summary(report), flush=True)
        if args.bench_output is not None:
            args.bench_output.parent.mkdir(parents=True, exist_ok=True)
            args.bench_output.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(f"report: {args.bench_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
