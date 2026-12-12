"""Command line entry for the Whisper CPU benchmark."""

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.report import format_summary
from whisper_realtime.benchmark.runner import run_benchmark
from whisper_realtime.data.librispeech import LIBRISPEECH_DATASET, load_librispeech
from whisper_realtime.data.manifest import load_manifest
from whisper_realtime.engines import available_engines, create_engine
from whisper_realtime.engines.openai_whisper import QUANTIZATION_TARGETS
from whisper_realtime.metrics.text import resolve_normalizer
from whisper_realtime.onnx_models import DEFAULT_ONNX_DTYPE, ONNX_DTYPES
from whisper_realtime.openvino_models import DEFAULT_WEIGHT_FORMAT, WEIGHT_FORMATS
from whisper_realtime.quant_models import DEFAULT_QUANT_SCHEME, QUANT_SCHEMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-bench",
        description=(
            "Measure WER, CER, latency, and energy for a Whisper-compatible engine on English speech."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  whisper-bench --limit 20 --output results/tiny.json\n"
            "  whisper-bench --mode offline --model base.en --subset other --limit 50\n"
            "  whisper-bench --manifest data/sample.jsonl --mode streaming "
            "--strategy growing-buffer\n"
            "  whisper-bench --model tiny.en --device cpu --quantization dynamic-int8 "
            "--limit 20 --output results/tiny-int8.json\n"
            "  whisper-bench --engine ctranslate2 --model tiny.en --compute-type int8 "
            "--threads 8\n"
            "  whisper-bench --engine openvino --model tiny.en --weight-format int8 "
            "--limit 20 --output results/tiny-openvino.json\n"
            "  whisper-bench --engine onnx --model tiny.en --dtype fp16 --device cuda "
            "--limit 20 --output results/tiny-onnx.json\n"
            "  whisper-bench --engine torch --model tiny.en --quantization static-int4 "
            "--dtype fp16 --device cuda --limit 20 --output results/tiny-int4-cuda.json\n"
        ),
    )
    parser.add_argument("--engine", default="whisper", choices=available_engines())
    parser.add_argument("--model", default="tiny.en", help="Whisper checkpoint. Default: tiny.en")
    parser.add_argument(
        "--weight-format",
        choices=WEIGHT_FORMATS,
        default=DEFAULT_WEIGHT_FORMAT,
        help=(
            "OpenVINO weight format. Selects models/openvino/<model>-<format> "
            "produced by whisper-export. Default: int8."
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=ONNX_DTYPES,
        default=DEFAULT_ONNX_DTYPE,
        help=(
            "Floating-point width. ONNX selects models/onnx/<model>-<dtype> "
            "produced by whisper-export. torch runs the floating-point "
            "part of Whisper at this width; fp16 requires CUDA. Default: fp32."
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help=(
            "Thread count. Whisper and the torch engine set torch threads; "
            "OpenVINO sets INFERENCE_NUM_THREADS; ONNX sets intra_op_num_threads; "
            "ctranslate2 sets cpu_threads."
        ),
    )
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help=(
            "Request fp16 from openai-whisper. CPU runs stay on fp32. "
            "OpenVINO precision is --weight-format. ONNX and torch use --dtype."
        ),
    )
    parser.add_argument(
        "--quantization",
        choices=tuple(QUANTIZATION_TARGETS) + QUANT_SCHEMES,
        default=None,
        help=(
            "INT4 or INT8 linear layers. whisper: dynamic-int8, encoder-int8, decoder-int8, "
            "applied when the model loads and only on CPU. torch: static-int8, "
            "static-int4, encoder-static-int8, encoder-static-int4, decoder-static-int8, "
            "decoder-static-int4, loaded from whisper-export on CPU or CUDA. "
            "Default for --engine torch: static-int8."
        ),
    )
    parser.add_argument(
        "--precast-fp16",
        action="store_true",
        help="Precast CUDA projections, convolutions and token embeddings once. Requires --fp16.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compile Whisper's encoder with torch.compile as a separate step "
            "(supported by --engine whisper and --engine torch). Default: off."
        ),
    )
    parser.add_argument(
        "--compute-type",
        choices=("float32", "int8"),
        help="CPU precision for ctranslate2.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--beam-size", type=int, default=None, help="Default is greedy decoding.")
    parser.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        help="Enable Whisper's previous-window prompt. The benchmark default is off.",
    )
    parser.add_argument("--download-root", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        default="librispeech",
        choices=("librispeech",),
        help="Used when --manifest is omitted. clean/test is LibriSpeech test-clean.",
    )
    parser.add_argument("--subset", default="clean", choices=("clean", "other"))
    parser.add_argument(
        "--split",
        default="test",
        help=(
            "LibriSpeech split. Default test is one 350 MB file. "
            "train.100 and train.360 are the training sets and are downloaded only when named here."
        ),
    )
    parser.add_argument("--manifest", type=Path, help="JSONL corpus. Selects the local files.")
    parser.add_argument("--limit", type=int, default=None, help="Keep the first N utterances.")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=("offline", "streaming"),
        default=("offline", "streaming"),
        help="offline transcribes the whole utterance. streaming feeds sequential portions.",
    )
    parser.add_argument(
        "--strategy",
        choices=("independent", "growing-buffer"),
        default="independent",
        help="Wrapper used when the engine has no open_stream method.",
    )
    parser.add_argument(
        "--chunk-s",
        type=float,
        default=5.0,
        help="Streaming portion length in seconds. Portions are processed one by one.",
    )
    parser.add_argument(
        "--max-window-s",
        type=float,
        default=None,
        help="Tail window for the growing-buffer strategy.",
    )
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=None, help="JSON report path.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Drop per-utterance records from the JSON.",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide per-utterance progress.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate(args)
    utterances, dataset_name, metadata = _load_corpus(args)
    if args.shuffle and args.manifest is not None:
        random.Random(args.seed).shuffle(utterances)
    if args.limit is not None and args.manifest is not None:
        utterances = utterances[: args.limit]
    config = BenchmarkConfig(
        modes=tuple(args.mode),
        chunk_s=args.chunk_s,
        streaming_strategy=args.strategy,
        max_window_s=args.max_window_s,
        warmup=args.warmup,
    )
    normalizer = resolve_normalizer()
    progress = None if args.quiet else _stderr
    if normalizer.name != "whisper-english":
        _stderr(
            "normalizer: basic-english. Install openai-whisper to score with EnglishTextNormalizer."
        )
    engine = build_engine(args)
    report = run_benchmark(
        engine,
        utterances,
        config,
        normalizer=normalizer,
        dataset=dataset_name,
        metadata=metadata,
        progress=progress,
    )
    payload = report.to_dict()
    if args.summary_only:
        for mode in ("offline", "streaming"):
            section = payload.get(mode)
            if section is not None:
                section["utterances"] = []
    output = args.output or _default_output(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(format_summary(report))
    print(f"report: {output}")
    return 0


def build_engine(args: argparse.Namespace):
    """Construct the selected engine.

    The CLI knows how to build the stock Whisper, OpenVINO, ONNX, and
    ctranslate2 engines. Other registered engines are constructed with no
    extra arguments; pass a ready object to ``run_benchmark`` when the
    constructor needs experiment-specific settings.
    """
    if args.engine == "whisper":
        return create_engine(
            "whisper",
            model_name=args.model,
            device=args.device,
            num_threads=args.threads,
            language=args.language,
            fp16=args.fp16,
            precast_fp16=args.precast_fp16,
            temperature=args.temperature,
            beam_size=args.beam_size,
            condition_on_previous_text=args.condition_on_previous_text,
            quantization=args.quantization,
            compile_encoder=args.compile,
            download_root=str(args.download_root) if args.download_root else None,
        )
    if args.engine == "openvino":
        return create_engine(
            "openvino",
            model_name=args.model,
            device=args.device,
            num_threads=args.threads,
            language=args.language,
            temperature=args.temperature,
            beam_size=args.beam_size,
            weight_format=args.weight_format,
        )
    if args.engine == "onnx":
        return create_engine(
            "onnx",
            model_name=args.model,
            device=args.device,
            num_threads=args.threads,
            language=args.language,
            temperature=args.temperature,
            beam_size=args.beam_size,
            condition_on_previous_text=args.condition_on_previous_text,
            dtype=args.dtype,
        )
    if args.engine == "torch":
        return create_engine(
            "torch",
            model_name=args.model,
            device=args.device,
            num_threads=args.threads,
            language=args.language,
            temperature=args.temperature,
            beam_size=args.beam_size,
            condition_on_previous_text=args.condition_on_previous_text,
            quantization=args.quantization or DEFAULT_QUANT_SCHEME,
            fp16=args.fp16 or args.dtype == "fp16",
            compile_encoder=args.compile,
            download_root=str(args.download_root) if args.download_root else None,
        )
    if args.engine == "ctranslate2":
        return create_engine(
            "ctranslate2",
            model_name=args.model,
            compute_type=args.compute_type or "float32",
            num_threads=args.threads,
            language=args.language,
            temperature=args.temperature,
            beam_size=args.beam_size,
            condition_on_previous_text=args.condition_on_previous_text,
            download_root=str(args.download_root) if args.download_root else None,
        )
    return create_engine(args.engine)


def _load_corpus(args: argparse.Namespace):
    if args.manifest is not None:
        path = args.manifest.resolve()
        return (
            load_manifest(path),
            f"manifest:{path}",
            {
                "manifest": str(path),
                "limit": args.limit,
                "shuffle": args.shuffle,
                "seed": args.seed,
            },
        )
    if args.dataset != "librispeech":
        raise SystemExit(f"unsupported dataset {args.dataset}")
    utterances = load_librispeech(
        subset=args.subset,
        split=args.split,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    return (
        utterances,
        f"{LIBRISPEECH_DATASET}/{args.subset}/{args.split}",
        {
            "subset": args.subset,
            "split": args.split,
            "limit": args.limit,
            "shuffle": args.shuffle,
            "seed": args.seed,
        },
    )


def _validate(args: argparse.Namespace) -> None:
    if args.compile and args.engine not in ("whisper", "torch"):
        raise SystemExit("--compile requires --engine whisper or --engine torch")
    if args.compute_type and args.engine != "ctranslate2":
        raise SystemExit("--compute-type requires --engine ctranslate2")
    if args.engine == "whisper" and args.quantization in QUANT_SCHEMES:
        raise SystemExit(
            f"{args.quantization} is a saved model. "
            "Run whisper-export --steps torch-int8, then whisper-bench --engine torch."
        )
    if args.engine == "torch":
        scheme = args.quantization or DEFAULT_QUANT_SCHEME
        if scheme not in QUANT_SCHEMES:
            known = ", ".join(QUANT_SCHEMES)
            raise SystemExit(
                "--engine torch loads a whisper-export export directory. "
                f"Choose --quantization from {known}."
            )
        device = str(args.device).strip().lower()
        if not (device == "cpu" or device.startswith("cuda")):
            raise SystemExit("--engine torch supports cpu and cuda")
        if args.dtype == "bf16":
            raise SystemExit("--dtype bf16 is not used by --engine torch. Choose fp32 or fp16.")
        if (args.fp16 or args.dtype == "fp16") and not device.startswith("cuda"):
            raise SystemExit("--dtype fp16 with --engine torch requires --device cuda")
        if args.precast_fp16:
            raise SystemExit("--precast-fp16 does not apply to --engine torch")
    if args.engine == "ctranslate2" and (
        args.device != "cpu" or args.quantization or args.fp16 or args.precast_fp16
    ):
        raise SystemExit(
            "ctranslate2 CPU comparisons use --device cpu and --compute-type float32 or int8"
        )
    if args.precast_fp16 and (not args.fp16 or not args.device.startswith("cuda")):
        raise SystemExit("--precast-fp16 requires --device cuda and --fp16")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.chunk_s <= 0:
        raise SystemExit("--chunk-s must be positive")
    if args.max_window_s is not None and args.max_window_s <= 0:
        raise SystemExit("--max-window-s must be positive")
    if args.threads is not None and args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if args.beam_size is not None and args.beam_size < 1:
        raise SystemExit("--beam-size must be >= 1")
    if args.strategy == "independent" and args.max_window_s is not None:
        raise SystemExit("--max-window-s is used with --strategy growing-buffer")


def _default_output(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.engine == "openvino":
        label = f"{args.model}-{args.weight_format}"
    elif args.engine == "onnx":
        label = f"{args.model}-{args.dtype}"
    elif args.engine == "ctranslate2":
        label = f"{args.model}-{args.compute_type or 'float32'}"
    elif args.engine == "torch":
        label = f"{args.model}-{args.quantization or DEFAULT_QUANT_SCHEME}"
    elif args.engine == "whisper":
        label = args.model
    else:
        label = args.engine
    if args.quantization and args.engine != "torch":
        label = f"{label}-{args.quantization}"
    if args.compile:
        label = f"{label}-compiled"
    return Path("results") / f"{args.engine}-{label}-{stamp}.json"


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
