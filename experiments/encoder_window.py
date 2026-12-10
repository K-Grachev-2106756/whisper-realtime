"""Run Whisper encoder-window benchmarks via ``whisper-export``.

Install the repository with ``.[whisper,data]``, then run from the repo root:
  python experiments/encoder_window.py --window 20 --mode streaming
  python experiments/encoder_window.py --window adaptive --mode offline --model tiny.en --device cuda --fp16
  python experiments/encoder_window.py --window 20 --mode streaming --quantization static-int8 --compile

Or invoke ``whisper-export --steps ...,window-20 --bench`` directly.
"""

import argparse
from pathlib import Path

from whisper_realtime.optimizations import DEFAULT_WINDOW_OVERLAP_S, ENCODER_WINDOWS
from whisper_realtime.optimizations import cli as optimize_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=ENCODER_WINDOWS, required=True)
    parser.add_argument("--window-overlap", type=float, default=DEFAULT_WINDOW_OVERLAP_S)
    parser.add_argument("--mode", nargs="+", choices=("offline", "streaming"), required=True)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--quantization",
        default=None,
        help="Quantization step (dynamic-int8, static-int8, static-int4, or 'none'). Default: dynamic-int8 on cpu.",
    )
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--precast-fp16", action="store_true")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--subset", default="clean", choices=("clean", "other"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=524)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategy", choices=("independent", "growing-buffer"), default="independent")
    parser.add_argument("--chunk-s", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def build_optimize_argv(args: argparse.Namespace) -> list[str]:
    mode_slug = "-".join(args.mode)
    output = args.output or Path(f"results/{args.model}/window-{args.window}-{mode_slug}.json")

    steps: list[str] = []
    if args.precast_fp16:
        steps.append("torch-precast-fp16")
    elif args.fp16 or args.dtype == "fp16":
        steps.append("torch-fp16")
    else:
        steps.append("torch")

    quantization = args.quantization
    if quantization is None and args.device == "cpu":
        quantization = "dynamic-int8"
    if quantization is not None and quantization.lower() != "none":
        steps.append(f"torch-{quantization}")
    if args.compile:
        steps.append("compile")
    steps.append(f"window-{args.window}")

    argv = [
        "--model",
        args.model,
        "--steps",
        ",".join(steps),
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--window-overlap",
        str(args.window_overlap),
        "--bench",
        "--bench-mode",
        *args.mode,
        "--bench-strategy",
        args.strategy,
        "--bench-chunk-s",
        str(args.chunk_s),
        "--bench-output",
        str(output),
    ]
    if args.manifest is not None:
        argv.extend(["--bench-manifest", str(args.manifest)])
    else:
        argv.extend(["--subset", args.subset, "--bench-split", args.split])
    if args.limit is not None:
        argv.extend(["--bench-limit", str(args.limit)])
    if args.shuffle:
        argv.extend(["--bench-shuffle", "--bench-seed", str(args.seed)])
    if args.dtype is not None:
        argv.extend(["--dtype", args.dtype])
    if args.fp16:
        argv.append("--fp16")
    return argv


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return optimize_cli.main(build_optimize_argv(args))


if __name__ == "__main__":
    raise SystemExit(main())
