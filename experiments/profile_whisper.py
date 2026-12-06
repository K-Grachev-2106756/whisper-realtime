"""Profile one warmed-up offline transcription and export a trace for Perfetto."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

from whisper_realtime.audio import prepare_waveform, read_audio_file
from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines import create_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--quantization",
        choices=("dynamic-int8", "encoder-int8", "decoder-int8", "static-int8", "static-int4"),
    )
    parser.add_argument("--model-dir", type=Path, help="Precalibrated static weights")
    parser.add_argument("--precast-fp16", action="store_true", help="Precast stock CUDA FP16 weights once")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for one run")
    args = parser.parse_args()
    if args.device == "cuda":
        prepare_cuda_runtime()
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    wave, rate = read_audio_file(args.audio)
    audio = prepare_waveform(wave, rate)
    static = args.quantization in ("static-int8", "static-int4")
    options = dict(model_name=args.model, device=args.device, num_threads=args.threads,
                   fp16=args.device == "cuda", quantization=args.quantization)
    if static:
        options["model_dir"] = args.model_dir
    if args.precast_fp16:
        if args.device != "cuda" or static:
            parser.error("--precast-fp16 requires the stock CUDA engine")
        options["precast_fp16"] = True
    engine = create_engine("quantization" if static else "whisper", **options)
    activities = [ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    engine.transcribe(audio, 16000)

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    synchronize()
    start = perf_counter()
    reference = engine.transcribe(audio, 16000)
    synchronize()
    elapsed = perf_counter() - start

    def mark(module, name, handles):
        ranges = []

        def enter(*_):
            scope = record_function(name)
            scope.__enter__()
            ranges.append(scope)

        def leave(*_):
            ranges.pop().__exit__(None, None, None)

        handles.callback(module.register_forward_pre_hook(enter).remove)
        handles.callback(module.register_forward_hook(leave, always_call=True).remove)

    model = engine._ensure_model()
    with ExitStack() as handles:
        for stage in ("encoder", "decoder"):
            stack = getattr(model, stage)
            mark(stack, stage, handles)
            for index, block in enumerate(stack.blocks):
                label = f"{stage}.blocks.{index}"
                mark(block, label, handles)
                for part in ("attn", "cross_attn", "mlp"):
                    child = getattr(block, part)
                    if child is not None:
                        mark(child, f"{label}.{part}", handles)
        with profile(activities=activities) as prof:
            with record_function("whisper.transcribe"):
                hypothesis = engine.transcribe(audio, 16000)
                synchronize()

    if hypothesis != reference:
        raise RuntimeError("Transcript changed between the timed and profiled passes")
    args.output.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(args.output / "trace.json.gz"))
    summary = dict(engine=engine.describe(), audio=args.audio.name, audio_s=len(audio)/16000,
                   torch_version=torch.__version__, elapsed_s=elapsed, hypothesis=hypothesis,
                   gpu=torch.cuda.get_device_name() if args.device == "cuda" else None)
    summary["events"] = [
        dict(name=e.key, calls=e.count, cpu_ms=e.cpu_time_total / 1000,
             self_cpu_ms=e.self_cpu_time_total / 1000, device_ms=e.device_time_total / 1000,
             self_device_ms=e.self_device_time_total / 1000)
        for e in prof.key_averages()
    ]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(args.output, elapsed, hypothesis, flush=True)


if __name__ == "__main__":
    main()
