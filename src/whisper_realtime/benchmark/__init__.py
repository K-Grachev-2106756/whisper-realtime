"""Report types and summary formatting."""

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.report import BenchmarkReport, format_summary
from whisper_realtime.benchmark.runner import run_benchmark

__all__ = [
    "BenchmarkConfig",
    "BenchmarkReport",
    "format_summary",
    "run_benchmark",
]
