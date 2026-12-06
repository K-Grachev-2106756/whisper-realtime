"""Weight-only INT4 and INT8 linears for the saved Whisper engine.

Calibration records the root-mean-square of each input channel. Those scales
rebalance the weight matrix before it is rounded, so a different split stores
different integers. On CPU the matmul is the PyTorch weight-only kernel. On CUDA that kernel is
much slower than cuBLAS for Whisper's encoder shapes, so the integers are
restored to the activation dtype once and reused by the ordinary GEMM. The
rest of Whisper stays in floating point.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from whisper_realtime.quant_models import (
    SCHEME_PREFIX,
    WEIGHTS_NAME,
    check_quantization,
    scheme_bits,
)

INT4_GROUP = 32
_FLOAT_DTYPES = None


def _float_dtypes():
    global _FLOAT_DTYPES
    if _FLOAT_DTYPES is None:
        import torch

        _FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
    return _FLOAT_DTYPES


def linear_module_names(model: Any, scheme: str) -> list[str]:
    """Fully qualified ``nn.Linear`` names selected by ``scheme``."""
    import torch

    prefix = SCHEME_PREFIX[check_quantization(scheme)]
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if prefix is not None and not name.startswith(prefix):
            continue
        names.append(name)
    return names


class ActivationStats:
    """Per-input-channel energy accumulated over the calibration forwards."""

    def __init__(self, widths: dict[str, int]) -> None:
        import torch

        self.energy = {name: torch.zeros(width, dtype=torch.float64) for name, width in widths.items()}
        self.count = {name: 0 for name in widths}
        self._seen: set[str] = set()

    def update(self, name: str, inputs: tuple, output: Any) -> None:
        import torch

        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        values = inputs[0].detach()
        if values.ndim == 0 or values.numel() == 0:
            return
        flat = values.reshape(-1, values.shape[-1]).float()
        if flat.shape[-1] != self.energy[name].numel():
            raise RuntimeError(
                f"Linear layer {name} expected {self.energy[name].numel()} inputs, got {flat.shape[-1]}"
            )
        self.energy[name] += flat.pow(2).sum(dim=0).double().cpu()
        self.count[name] += int(flat.shape[0])
        self._seen.add(name)

    def seen(self, name: str) -> bool:
        return name in self._seen and self.count[name] > 0

    def act_scale(self, name: str):
        if not self.seen(name):
            raise RuntimeError(f"calibration did not reach Linear layer {name}")
        rms = (self.energy[name] / self.count[name]).sqrt().clamp(min=1e-5)
        return (rms / rms.mean()).float()


@contextmanager
def observe_linears(model: Any, names: list[str]) -> Iterator[ActivationStats]:
    """Record input energy during the fp32 forwards inside the ``with`` block."""
    import torch

    modules = dict(model.named_modules())
    missing = [name for name in names if name not in modules]
    if missing:
        raise KeyError(f"missing Linear layers: {', '.join(missing)}")
    widths = {}
    for name in names:
        module = modules[name]
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"{name} is not a Linear layer")
        widths[name] = int(module.in_features)
    stats = ActivationStats(widths)
    hooks = []

    def make_hook(layer_name: str):
        def hook(module: Any, inputs: tuple, output: Any) -> None:
            stats.update(layer_name, inputs, output)

        return hook

    try:
        for name in names:
            hooks.append(modules[name].register_forward_hook(make_hook(name)))
        yield stats
    finally:
        for hook in hooks:
            hook.remove()


def quantize_weight(weight, act_scale, bits: int):
    """Round a balanced weight matrix to signed INT8 or INT4.

    ``weight`` is ``[out, in]``. ``act_scale`` is one positive value per input
    channel. The returned integers represent ``weight * act_scale``.
    """
    import torch

    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    balanced = weight.detach().float().cpu() * act_scale.view(1, -1)
    out_features, in_features = balanced.shape
    if bits == 8:
        channel_max = balanced.abs().amax(dim=1).clamp(min=1e-8)
        scale = channel_max / 127
        quantized = torch.round(balanced / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return quantized, scale, 0
    if in_features % INT4_GROUP != 0:
        channel_max = balanced.abs().amax(dim=1).clamp(min=1e-8)
        scale = channel_max / 7
        quantized = torch.round(balanced / scale.unsqueeze(1)).clamp(-8, 7).to(torch.int8)
        return quantized, scale, 0
    grouped = balanced.view(out_features, in_features // INT4_GROUP, INT4_GROUP)
    channel_max = grouped.abs().amax(dim=-1).clamp(min=1e-8)
    scale = channel_max / 7
    quantized = torch.round(grouped / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
    return quantized.view(out_features, in_features), scale, INT4_GROUP


def spec_from_linear(module: Any, act_scale, bits: int) -> dict:
    weight, scale, group_size = quantize_weight(module.weight, act_scale, bits)
    spec = {
        "weight": weight,
        "scale": scale,
        "act_scale": act_scale.float().cpu(),
        "bits": bits,
        "group_size": group_size,
    }
    if module.bias is not None:
        spec["bias"] = module.bias.detach().float().cpu()
    return spec


def quantize_observed(model: Any, stats: ActivationStats, scheme: str) -> dict[str, dict]:
    """Build portable layer specs from a finished calibration."""
    bits = scheme_bits(scheme)
    modules = dict(model.named_modules())
    specs = {}
    for name in stats.energy:
        if not stats.seen(name):
            raise RuntimeError(f"calibration did not reach Linear layer {name}")
        specs[name] = spec_from_linear(modules[name], stats.act_scale(name), bits)
    return specs


def _linear_type():
    cached = getattr(_linear_type, "cls", None)
    if cached is not None:
        return cached

    import torch
    from torch import nn

    class WeightOnlyLinear(nn.Module):
        """Integer weights. CPU uses the packed kernel; CUDA reuses a restored GEMM."""

        def __init__(self, spec: dict) -> None:
            super().__init__()
            self.bits = int(spec["bits"])
            self.group_size = int(spec["group_size"])
            self.register_buffer("qweight", spec["weight"].contiguous())
            self.register_buffer("scale", spec["scale"].float().contiguous())
            self.register_buffer("act_scale", spec["act_scale"].float().contiguous())
            bias = spec.get("bias")
            if bias is None:
                self.register_buffer("bias", None)
            else:
                self.register_buffer("bias", bias.float().contiguous())
            self._pack_key = None
            self._packed = None
            self._scale_zeros = None
            self._cuda_key = None
            self._cuda_weight = None

        def forward(self, values):
            leading = values.shape[:-1]
            smoothed = values / self.act_scale.to(dtype=values.dtype)
            if smoothed.is_cuda:
                produced = nn.functional.linear(smoothed, self._cached_cuda_weight(smoothed))
            else:
                flat = smoothed.reshape(-1, self.qweight.shape[1])
                if self.bits == 8:
                    produced = self._int8(flat)
                elif self.group_size == INT4_GROUP and flat.shape[1] % INT4_GROUP == 0:
                    produced = self._int4(flat)
                else:
                    produced = self._dequantized(flat)
            if self.bias is not None:
                produced = produced + self.bias.to(dtype=produced.dtype)
            return produced.reshape(*leading, self.qweight.shape[0]).to(dtype=values.dtype)

        def _cached_cuda_weight(self, reference):
            key = (str(reference.device), reference.dtype)
            if self._cuda_key == key:
                return self._cuda_weight
            weight = self._dequant_matrix().to(device=reference.device, dtype=reference.dtype)
            self._cuda_weight = weight
            self._cuda_key = key
            return weight

        def _dequant_matrix(self):
            integers = self.qweight.float()
            if self.scale.ndim == 1:
                return integers * self.scale.unsqueeze(1)
            group = integers.shape[1] // self.scale.shape[1]
            restored = integers.view(integers.shape[0], self.scale.shape[1], group) * self.scale.unsqueeze(-1)
            return restored.reshape(integers.shape)

        def _int8(self, flat):
            compute = flat if flat.dtype in _float_dtypes() else flat.float()
            compute = compute.contiguous()
            return torch.ops.aten._weight_int8pack_mm(
                compute,
                self.qweight,
                self.scale.to(dtype=compute.dtype),
            )

        def _int4(self, flat):
            compute_dtype = torch.bfloat16 if flat.is_cuda else (
                flat.dtype if flat.dtype in _float_dtypes() else torch.float32
            )
            packed, scale_zeros = self._int4_pack(flat.device, compute_dtype)
            compute = flat.to(dtype=compute_dtype).contiguous()
            if flat.is_cuda:
                produced = torch.ops.aten._weight_int4pack_mm(compute, packed, INT4_GROUP, scale_zeros)
            else:
                produced = torch.ops.aten._weight_int4pack_mm_for_cpu(
                    compute, packed, INT4_GROUP, scale_zeros
                )
            return produced

        def _int4_pack(self, device, dtype):
            key = (str(device), dtype)
            if self._pack_key == key:
                return self._packed, self._scale_zeros
            stored = (self.qweight.to(torch.int32) + 8).clamp(0, 15)
            if device.type == "cuda":
                even = stored[:, 0::2]
                odd = stored[:, 1::2]
                raw = (odd | (even << 4)).to(torch.uint8).contiguous()
                packed = torch.ops.aten._convert_weight_to_int4pack(raw.to(device), 2)
            else:
                packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(stored.cpu().contiguous(), 2)
            groups = self.scale.shape[1]
            scale_zeros = torch.zeros(groups, self.scale.shape[0], 2, dtype=dtype, device=packed.device)
            scale_zeros[..., 0] = self.scale.transpose(0, 1).to(dtype=dtype, device=packed.device)
            self._packed = packed
            self._scale_zeros = scale_zeros
            self._pack_key = key
            return packed, scale_zeros

        def _dequantized(self, flat):
            return nn.functional.linear(flat, self._dequant_matrix().to(dtype=flat.dtype))

    _linear_type.cls = WeightOnlyLinear
    return WeightOnlyLinear


def install_quantized_linears(model: Any, scheme: str, specs: dict[str, dict]) -> int:
    """Replace the fp32 linears named in ``specs``."""
    bits = scheme_bits(scheme)
    expected = set(linear_module_names(model, scheme))
    saved = set(specs)
    if expected != saved:
        missing = sorted(expected - saved)
        extra = sorted(saved - expected)
        raise RuntimeError(
            f"{scheme} weight file does not match the checkpoint linears. "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    mismatched = [name for name, spec in specs.items() if int(spec.get("bits", -1)) != bits]
    if mismatched:
        raise RuntimeError(f"{scheme} weight file stores a different width in {mismatched[:3]}")
    modules = dict(model.named_modules())
    linear = _linear_type()
    for name, spec in specs.items():
        parent_name, _, attr = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, attr, linear(spec))
    return len(specs)


def save_quantized_weights(path: Path, scheme: str, specs: dict[str, dict]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scheme": check_quantization(scheme), "layers": specs}, path)


def load_quantized_weights(path: Path) -> tuple[str, dict[str, dict]]:
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"quantized weights not found: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not isinstance(data.get("layers"), dict):
        raise ValueError(f"{path} is not a quantized Whisper weight file")
    if not data["layers"]:
        raise ValueError(f"{path} contains no quantized layers")
    return check_quantization(str(data.get("scheme", ""))), data["layers"]


def load_fp32_whisper(model: str, download_root: str | None = None) -> Any:
    """Load the official checkpoint on CPU. The caller replaces its linears."""
    try:
        import whisper
    except ImportError as exc:
        raise ImportError(
            "openai-whisper is not installed. Install the whisper extra: "
            "pip install -e '.[whisper]'"
        ) from exc
    return whisper.load_model(model, device="cpu", download_root=download_root)


def weights_path(directory: Path) -> Path:
    return directory / WEIGHTS_NAME
