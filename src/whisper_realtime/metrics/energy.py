"""Energy of a timed transcription call.

CUDA runs read the NVML energy counter, in joules. CPU runs read the RAPL
package counter. When the kernel does not expose RAPL, CPU energy is estimated
from the manufacturer's TDP and the process CPU time. The report records which
of those sources produced the number.
"""

import ctypes
import os
import resource
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from whisper_realtime.engines.base import engine_details

# Manufacturer TDP in watts. Used only when RAPL is absent.
_TDP_W = {
    "amd ryzen 7 5800x": 105.0,
    "amd ryzen 7 7800x3d": 120.0,
}


@dataclass
class EnergyCapture:
    joules: float | None = None


class UnavailableEnergyMeter:
    source = "unavailable"

    def __init__(self, note: str) -> None:
        self.note = note

    @contextmanager
    def measure(self) -> Iterator[EnergyCapture]:
        yield EnergyCapture(None)


@dataclass(frozen=True)
class _RaplDomain:
    path: Path
    span_uj: int | None


class RaplEnergyMeter:
    """Package energy from the Linux powercap RAPL files."""

    source = "rapl"
    note = None

    def __init__(self, root: Path | None = None) -> None:
        self._domains = package_domains(root or Path("/sys/class/powercap"))

    @property
    def available(self) -> bool:
        return bool(self._domains)

    @contextmanager
    def measure(self) -> Iterator[EnergyCapture]:
        capture = EnergyCapture()
        start = self._snapshot()
        try:
            yield capture
        finally:
            capture.joules = self._delta(start)

    def _snapshot(self) -> list[int | None]:
        return [_read_int(domain.path) for domain in self._domains]

    def _delta(self, start: Sequence[int | None]) -> float | None:
        if not self._domains:
            return None
        total_uj = 0
        for domain, before in zip(self._domains, start):
            after = _read_int(domain.path)
            if before is None or after is None:
                return None
            delta = counter_delta(before, after, domain.span_uj)
            if delta is None:
                return None
            total_uj += delta
        return total_uj / 1_000_000.0


class CpuTdpMeter:
    """Estimate package joules when RAPL is not exposed.

    One fully busy core for one second costs ``tdp_w / cores`` joules.
    Process CPU time counts every thread, so a busy machine is charged more
    than a single Whisper thread.
    """

    source = "cpu-tdp"

    def __init__(
        self,
        tdp_w: float,
        cores: int,
        cpu_model: str,
        cpu_time_s: Callable[[], float] | None = None,
    ) -> None:
        if tdp_w <= 0:
            raise ValueError("tdp_w must be positive")
        if cores < 1:
            raise ValueError("cores must be >= 1")
        self._tdp_w = float(tdp_w)
        self._cores = int(cores)
        self._cpu_time_s = cpu_time_s or process_cpu_time_s
        self.note = (
            f"estimated as TDP {self._tdp_w:g} W * process CPU time / {self._cores} cores "
            f"({cpu_model}); RAPL is not available"
        )

    @contextmanager
    def measure(self) -> Iterator[EnergyCapture]:
        capture = EnergyCapture()
        start = self._cpu_time_s()
        try:
            yield capture
        finally:
            elapsed = max(0.0, self._cpu_time_s() - start)
            capture.joules = estimate_cpu_joules(elapsed, self._tdp_w, self._cores)


class NvmlEnergyMeter:
    """Board energy from NVML. The cumulative counter is preferred over power samples."""

    def __init__(self, index: int = 0, backend: Any | None = None) -> None:
        self._backend = backend or _Nvml(index)
        sample = self._backend.energy_mj()
        self._counter = sample is not None
        if not self._counter and self._backend.power_w() is None:
            raise RuntimeError("NVML exposes neither an energy counter nor power draw")
        if self._counter:
            self.source = "nvml"
            self.note = None
        else:
            self.source = "nvml-power"
            self.note = "integrated NVML power samples; the energy counter is missing"

    @contextmanager
    def measure(self) -> Iterator[EnergyCapture]:
        capture = EnergyCapture()
        if self._counter:
            start = self._backend.energy_mj()
            try:
                yield capture
            finally:
                end = self._backend.energy_mj()
                capture.joules = None if start is None or end is None else millijoules_to_joules(start, end)
            return
        start_w = self._backend.power_w()
        started = time.perf_counter()
        try:
            yield capture
        finally:
            end_w = self._backend.power_w()
            seconds = time.perf_counter() - started
            if start_w is None or end_w is None:
                capture.joules = None
            else:
                capture.joules = integrate_power_j(start_w, end_w, seconds)


class _Nvml:
    def __init__(self, index: int) -> None:
        if index < 0:
            raise ValueError("CUDA device index must be >= 0")
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        lib.nvmlInit_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulonglong),
        ]
        lib.nvmlDeviceGetTotalEnergyConsumption.restype = ctypes.c_int
        lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        if lib.nvmlInit_v2() != 0:
            raise RuntimeError("NVML init failed")
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
            raise RuntimeError(f"NVML device {index} is not available")
        self._lib = lib
        self._handle = handle

    def energy_mj(self) -> int | None:
        value = ctypes.c_ulonglong()
        rc = self._lib.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(value))
        if rc != 0:
            return None
        return int(value.value)

    def power_w(self) -> float | None:
        value = ctypes.c_uint()
        rc = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(value))
        if rc != 0:
            return None
        return int(value.value) / 1000.0


def open_energy_meter(recognizer: Any, *, powercap: Path | None = None, cpuinfo: str | None = None):
    """Pick the meter for the engine device.

    ``cuda`` uses NVML. Anything else uses RAPL, then the TDP estimate.
    """
    device = device_name(recognizer)
    if device.lower().startswith("cuda"):
        try:
            return NvmlEnergyMeter(cuda_index(device))
        except (OSError, RuntimeError, ValueError) as exc:
            return UnavailableEnergyMeter(f"NVML is not available: {exc}")
    rapl = RaplEnergyMeter(powercap)
    if rapl.available:
        return rapl
    model, cores = cpu_identity(cpuinfo if cpuinfo is not None else _read_cpuinfo())
    tdp_w = lookup_tdp_w(model)
    core_count = cores or os.cpu_count() or 1
    if tdp_w is None:
        return UnavailableEnergyMeter("RAPL package counter is not available")
    return CpuTdpMeter(tdp_w, core_count, model or "unknown cpu")


def device_name(recognizer: Any) -> str:
    device = getattr(recognizer, "device", None)
    if isinstance(device, str) and device.strip():
        return device.strip()
    details = engine_details(recognizer)
    value = details.get("device")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "cpu"


def cuda_index(device: str) -> int:
    _, separator, suffix = device.partition(":")
    if separator == "":
        return 0
    index = int(suffix.strip())
    if index < 0:
        raise ValueError("CUDA device index must be >= 0")
    return index


def accelerator(recognizer: Any) -> str:
    return "cuda" if device_name(recognizer).lower().startswith("cuda") else "cpu"


def package_domains(root: Path) -> tuple[_RaplDomain, ...]:
    if not root.is_dir():
        return ()
    found: list[_RaplDomain] = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path.name.count(":") > 1:
            continue
        name_path = path / "name"
        energy_path = path / "energy_uj"
        if not name_path.is_file() or not energy_path.is_file():
            continue
        try:
            name = name_path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if not name.startswith("package"):
            continue
        found.append(_RaplDomain(energy_path, _read_int(path / "max_energy_range_uj")))
    return tuple(found)


def counter_delta(start: int, end: int, span: int | None = None) -> int | None:
    """Difference of a monotonic counter, including one wrap at ``span``."""
    if end >= start:
        return end - start
    if span is None or span <= start:
        return None
    return end + span - start


def millijoules_to_joules(start_mj: int, end_mj: int) -> float | None:
    delta = counter_delta(start_mj, end_mj)
    if delta is None:
        return None
    return delta / 1000.0


def integrate_power_j(start_w: float, end_w: float, seconds: float) -> float:
    if seconds < 0:
        raise ValueError("seconds must be >= 0")
    return 0.5 * (start_w + end_w) * seconds


def estimate_cpu_joules(cpu_seconds: float, tdp_w: float, cores: int) -> float:
    if cpu_seconds < 0:
        raise ValueError("cpu_seconds must be >= 0")
    if tdp_w <= 0 or cores < 1:
        raise ValueError("tdp_w must be positive and cores must be >= 1")
    return tdp_w * cpu_seconds / cores


def lookup_tdp_w(model_name: str) -> float | None:
    key = " ".join(model_name.lower().split())
    for name, watts in _TDP_W.items():
        if f" {name} " in f" {key} ":
            return watts
    return None


def cpu_identity(text: str) -> tuple[str, int | None]:
    model = ""
    cores: int | None = None
    for line in text.splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        elif line.startswith("cpu cores") and cores is None:
            try:
                cores = int(line.split(":", 1)[1].strip())
            except ValueError:
                cores = None
        if model and cores is not None:
            break
    return model, cores


def sum_energy(values: Sequence[float | None]) -> float | None:
    if any(value is None for value in values):
        return None
    return float(sum(values))


def process_cpu_time_s() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _read_cpuinfo() -> str:
    try:
        return Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return ""


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
