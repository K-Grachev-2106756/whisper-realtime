import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from whisper_realtime.benchmark.config import BenchmarkConfig
from whisper_realtime.benchmark.runner import run_benchmark
from whisper_realtime.data.samples import Utterance
from whisper_realtime.metrics.energy import (
    CpuTdpMeter,
    NvmlEnergyMeter,
    RaplEnergyMeter,
    counter_delta,
    cpu_identity,
    estimate_cpu_joules,
    integrate_power_j,
    lookup_tdp_w,
    millijoules_to_joules,
    open_energy_meter,
)
from whisper_realtime.metrics.text import BasicEnglishNormalizer


class _Fixed:
    source = "fixed"
    note = None

    def __init__(self, joules: float) -> None:
        self._joules = joules

    @contextmanager
    def measure(self):
        class Capture:
            joules = self._joules

        yield Capture()


class _Repeat:
    name = "repeat"

    def transcribe(self, samples, sample_rate):
        return "hello"


def _domain(root: Path, name: str, dirname: str, energy_uj: int, span_uj: int | None = None) -> None:
    path = root / dirname
    path.mkdir()
    (path / "name").write_text(name + "\n", encoding="utf-8")
    (path / "energy_uj").write_text(str(energy_uj) + "\n", encoding="utf-8")
    if span_uj is not None:
        (path / "max_energy_range_uj").write_text(str(span_uj) + "\n", encoding="utf-8")


def test_counter_delta_wraps_once():
    assert counter_delta(1_000, 2_500) == 1_500
    assert counter_delta(9_000_000, 1_000_000, 10_000_000) == 2_000_000
    assert counter_delta(9_000_000, 1_000_000) is None
    assert millijoules_to_joules(1_000, 3_500) == pytest.approx(2.5)


def test_power_integral_and_tdp_estimate():
    assert integrate_power_j(10.0, 30.0, 2.0) == pytest.approx(40.0)
    assert estimate_cpu_joules(4.0, 120.0, 8) == pytest.approx(60.0)
    assert lookup_tdp_w("AMD Ryzen 7 7800X3D 8-Core Processor") == 120.0
    assert lookup_tdp_w("AMD Ryzen 7 5800X 8-Core Processor") == 105.0
    assert lookup_tdp_w("AMD Ryzen 7 5800XT 8-Core Processor") is None
    assert lookup_tdp_w("unknown") is None


def test_cpuinfo_identity_uses_physical_cores():
    model, cores = cpu_identity(
        "model name\t: AMD Ryzen 7 7800X3D 8-Core Processor\ncpu cores\t: 8\nsiblings\t: 16\n"
    )
    assert model == "AMD Ryzen 7 7800X3D 8-Core Processor"
    assert cores == 8


def test_rapl_sums_packages_and_ignores_subdomains(tmp_path: Path):
    _domain(tmp_path, "package-0", "intel-rapl:0", 1_000_000, 10_000_000)
    _domain(tmp_path, "core", "intel-rapl:0:0", 9_000_000, 10_000_000)
    _domain(tmp_path, "package-1", "intel-rapl:1", 2_000_000, 10_000_000)
    meter = RaplEnergyMeter(tmp_path)
    assert meter.available
    with meter.measure() as capture:
        (tmp_path / "intel-rapl:0" / "energy_uj").write_text("2500000\n", encoding="utf-8")
        (tmp_path / "intel-rapl:1" / "energy_uj").write_text("500000\n", encoding="utf-8")
    # package-0 grows by 1.5 J. package-1 wraps by (0.5 + 10 - 2) = 8.5 J. Core is ignored.
    assert capture.joules == pytest.approx(10.0)


def test_cpu_tdp_meter_uses_process_time():
    clock = {"t": 1.0}

    def cpu_time() -> float:
        return clock["t"]

    meter = CpuTdpMeter(120.0, 8, "AMD Ryzen 7 7800X3D", cpu_time_s=cpu_time)
    with meter.measure() as capture:
        clock["t"] = 5.0
    assert capture.joules == pytest.approx(60.0)
    assert meter.source == "cpu-tdp"
    assert "120" in meter.note


def test_nvml_counter_and_power_fallback():
    class Counter:
        def __init__(self):
            self.values = iter([0, 1_000, 3_500])

        def energy_mj(self):
            return next(self.values)

        def power_w(self):
            return None

    meter = NvmlEnergyMeter(backend=Counter())
    assert meter.source == "nvml"
    with meter.measure() as capture:
        pass
    assert capture.joules == pytest.approx(2.5)

    class Power:
        def energy_mj(self):
            return None

        def power_w(self):
            return 10.0

    power = NvmlEnergyMeter(backend=Power())
    assert power.source == "nvml-power"
    ticks = iter([0.0, 2.0])
    monkey = pytest.MonkeyPatch()
    monkey.setattr(time, "perf_counter", lambda: next(ticks))
    try:
        with power.measure() as capture:
            pass
        assert capture.joules == pytest.approx(20.0)
    finally:
        monkey.undo()


def test_open_energy_meter_follows_the_device(tmp_path: Path, monkeypatch):
    class CpuEngine:
        name = "cpu"
        device = "cpu"

    class CudaEngine:
        name = "gpu"
        device = "cuda:1"

    cpuinfo = "model name : AMD Ryzen 7 7800X3D 8-Core Processor\ncpu cores : 8\n"
    cpu_meter = open_energy_meter(CpuEngine(), powercap=tmp_path, cpuinfo=cpuinfo)
    assert cpu_meter.source == "cpu-tdp"

    created = {}

    class Marker:
        source = "nvml"
        note = None

    def fake_nvml(index: int, backend=None):
        created["index"] = index
        return Marker()

    monkeypatch.setattr("whisper_realtime.metrics.energy.NvmlEnergyMeter", fake_nvml)
    cuda_meter = open_energy_meter(CudaEngine())
    assert created["index"] == 1
    assert cuda_meter.source == "nvml"


def test_benchmark_records_energy_for_offline_and_streaming():
    utterance = Utterance("a", np.zeros(3 * 16_000, dtype=np.float32), 16_000, "hello hello hello")
    report = run_benchmark(
        _Repeat(),
        [utterance],
        BenchmarkConfig(chunk_s=1.0, warmup=False),
        normalizer=BasicEnglishNormalizer(),
        energy_meter=_Fixed(1.5),
    )
    assert report.energy_device == "cpu"
    assert report.energy_source == "fixed"
    assert report.offline is not None
    assert report.streaming is not None
    assert report.offline.energy_j_total == pytest.approx(1.5)
    assert report.offline.energy_j_per_audio_s == pytest.approx(0.5)
    assert report.offline.utterances[0].energy_j == pytest.approx(1.5)
    # Three chunks plus the flush.
    assert report.streaming.energy_j_total == pytest.approx(6.0)
    assert report.streaming.utterances[0].energy_j == pytest.approx(6.0)
