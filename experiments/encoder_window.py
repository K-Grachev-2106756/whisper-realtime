"""Reproduce the CPU INT8 encoder-window benchmarks on LibriSpeech test-clean.

Install the repository with .[whisper,data], then run from the repository root:
python experiments/encoder_window.py --window 20 --mode streaming
Use --window 30 for the baseline or --window adaptive for the 10/20/30s policy.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

from whisper.audio import HOP_LENGTH, SAMPLE_RATE
from whisper_realtime import cli
from whisper_realtime.engines.openai_whisper import OpenAIWhisperEngine


class WindowEngine(OpenAIWhisperEngine):
    def __init__(self, *, window, **kwargs):
        super().__init__(**kwargs)
        self.window = window

    def describe(self):
        return {**super().describe(), "encoder_window": self.window}

    def transcribe(self, samples, sample_rate):
        if not len(samples) or self.window == "30":
            return super().transcribe(samples, sample_rate)
        if self.window == "adaptive":
            for seconds in (10, 20):
                if len(samples) <= (seconds - 5) * sample_rate:
                    return self._shortened(samples, sample_rate, seconds)
            return super().transcribe(samples, sample_rate)
        # Keep the entire utterance, including any tail beyond 20 seconds.
        step = 20 * sample_rate
        texts = (self._shortened(samples[i:i + step], sample_rate, 20)
                 for i in range(0, len(samples), step))
        return " ".join(text for text in texts if text)

    def _shortened(self, samples, sample_rate, seconds):
        encoder = self._ensure_model().encoder
        frames = seconds * SAMPLE_RATE // HOP_LENGTH
        positions = encoder.positional_embedding[:frames // 2]

        def trim_mel(module, inputs):
            mel, = inputs
            return (mel[..., :frames],)

        with patch.object(encoder, "positional_embedding", positions):
            hook = encoder.register_forward_pre_hook(trim_mel)
            try:
                return super().transcribe(samples, sample_rate)
            finally:
                hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=("30", "20", "adaptive"), required=True)
    parser.add_argument("--mode", choices=("offline", "streaming"), required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=524)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"results/large-v3/window-{args.window}-{args.mode}.json")

    def build(name, **kwargs):
        return WindowEngine(window=args.window, **kwargs)

    with patch.object(cli, "create_engine", build):
        return cli.main([
            "--engine", "whisper", "--model", "large-v3", "--device", "cpu",
            "--quantization", "dynamic-int8", "--threads", str(args.threads),
            "--subset", "clean", "--split", "test", "--shuffle", "--seed", "42",
            "--limit", str(args.limit), "--mode", args.mode, "--strategy", "independent",
            "--chunk-s", "5", "--output", str(output),
        ])


if __name__ == "__main__":
    raise SystemExit(main())
