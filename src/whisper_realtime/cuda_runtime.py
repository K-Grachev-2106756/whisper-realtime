"""Make PyTorch's CUDA init survive WSL's mixed driver libraries.

WSL mounts the Windows NVIDIA driver under ``/usr/lib/wsl/drivers``. PyTorch
loads that ``libcuda``, which needs the matching ``libnvidia-ptxjitcompiler``.
The copy in ``/lib/x86_64-linux-gnu`` can be an older userspace package. Its
init then segfaults inside ``cuInit``, including ``torch.cuda.is_available``.
Loading the driver compiler first puts the right symbols in the process.
"""

import ctypes
from pathlib import Path

_WSL_DRIVERS = Path("/usr/lib/wsl/drivers")
_PTX_NAME = "libnvidia-ptxjitcompiler.so.1"
_ready = False


def prepare_cuda_runtime(drivers: Path | None = None) -> Path | None:
    """Load the WSL driver PTX compiler once. No-op outside WSL."""
    global _ready
    if _ready:
        return None
    path = wsl_ptx_compiler(drivers if drivers is not None else _WSL_DRIVERS)
    _ready = True
    if path is None:
        return None
    try:
        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise RuntimeError(
            f"Could not load the WSL NVIDIA PTX library {path}. "
            "CUDA initialization would crash."
        ) from exc
    return path


def wsl_ptx_compiler(drivers: Path) -> Path | None:
    if not drivers.is_dir():
        return None
    matches = [path for path in drivers.glob(f"*/{_PTX_NAME}") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def reset_cuda_runtime_for_tests() -> None:
    global _ready
    _ready = False
