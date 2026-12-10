"""TorchAO INT8 (W8A8) and INT4 linear quantization for the saved Whisper engine.

Calibration records each Linear layer's per-input-channel RMS (for SmoothQuant
rebalancing) and per-channel absmax (for static per-tensor INT8 activation
scales). Those scales are stored directly inside TorchAO quantized weight
tensors (``Int8Tensor`` for INT8 W8A8 and ``IntxUnpackedToInt8Tensor`` for
INT4), so Whisper's native ``nn.Linear`` layers quantize their inputs and run
INT8 matmuls directly on both CPU and CUDA without custom linear wrappers.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torchao.quantization as taq
import whisper
from torchao.quantization.granularity import PerAxis, PerGroup, PerRow, PerTensor
from torchao.quantization.quant_primitives import MappingType

from whisper_realtime.quant_models import (
    SCHEME_PREFIX,
    WEIGHTS_NAME,
    check_quantization,
    scheme_bits,
)

INT4_GROUP = 32


def linear_module_names(model: Any, scheme: str) -> list[str]:
    """Fully qualified ``nn.Linear`` names selected by ``scheme``."""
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
    """Per-input-channel RMS and absmax accumulated over calibration forwards."""

    def __init__(self, widths: dict[str, int]) -> None:
        self.energy = {
            name: torch.zeros(width, dtype=torch.float64) for name, width in widths.items()
        }
        self.channel_absmax = {
            name: torch.zeros(width, dtype=torch.float64) for name, width in widths.items()
        }
        self.count = {name: 0 for name in widths}
        self.input_ndim = {name: 2 for name in widths}
        self._seen: set[str] = set()

    def update(self, name: str, inputs: tuple, output: Any) -> None:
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
        batch_absmax = flat.abs().amax(dim=0).double().cpu()
        self.channel_absmax[name] = torch.maximum(self.channel_absmax[name], batch_absmax)
        self.count[name] += int(flat.shape[0])
        self.input_ndim[name] = max(2, int(values.ndim))
        self._seen.add(name)

    def seen(self, name: str) -> bool:
        return name in self._seen and self.count[name] > 0

    def act_scale(self, name: str):
        """Per-input-channel SmoothQuant rebalancing factor."""
        if not self.seen(name):
            raise RuntimeError(f"calibration did not reach Linear layer {name}")
        rms = (self.energy[name] / self.count[name]).sqrt().clamp(min=1e-5)
        return (rms / rms.mean()).float()

    def act_quant_scale(self, name: str):
        """Static per-tensor INT8 activation scale for the smoothed input."""
        scale = self.act_scale(name)
        smoothed_max = (self.channel_absmax[name] / scale.double()).amax().clamp(min=1e-5)
        qscale = (smoothed_max / 127.0).float()
        return qscale.reshape((1,) * self.input_ndim[name])


@contextmanager
def observe_linears(model: Any, names: list[str]) -> Iterator[ActivationStats]:
    """Record input statistics during the fp32 forwards inside the ``with`` block."""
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


def quantize_weight(weight, act_scale, bits: int, *, act_quant_scale=None):
    """Build a TorchAO quantized weight tensor for INT8 (W8A8) or INT4.

    For INT8, returns a TorchAO ``Int8Tensor`` carrying per-row INT8 weights,
    the SmoothQuant ``act_pre_scale`` (``1 / act_scale``), and the static
    per-tensor ``act_quant_scale`` so ``F.linear`` quantizes inputs to INT8 and
    executes an INT8xINT8 matmul directly inside ``nn.Linear``.

    For INT4, returns a TorchAO ``IntxUnpackedToInt8Tensor`` configured with
    INT8 dynamic per-token activations and group-32 (or per-axis) INT4 weights.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")

    raw_weight = weight.detach().float().cpu()
    act_scale_cpu = act_scale.detach().float().cpu()

    if bits == 8:
        balanced = raw_weight * act_scale_cpu.view(1, -1)
        if act_quant_scale is None:
            qscale = torch.tensor([[1.0 / 127.0]], dtype=torch.float32)
        else:
            qscale = act_quant_scale.detach().float().cpu()
        config = taq.Int8StaticActivationInt8WeightConfig(
            act_quant_scale=qscale,
            granularity=[PerTensor(), PerRow()],
            act_mapping_type=MappingType.SYMMETRIC,
            set_inductor_config=False,
        )
        qweight = taq.Int8Tensor.from_hp(
            balanced,
            granularity=PerRow(),
            act_quant_kwargs=config.get_act_quant_kwargs(),
            act_quant_scale=qscale,
            act_pre_scale=(1.0 / act_scale_cpu).contiguous(),
        )
        return qweight, 0

    out_features, in_features = raw_weight.shape
    group_size = INT4_GROUP if in_features % INT4_GROUP == 0 else 0
    granularity = PerGroup(INT4_GROUP) if group_size else PerAxis(0)
    holder = torch.nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        holder.weight.copy_(raw_weight)
    config = taq.Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int4,
        weight_granularity=granularity,
    )
    taq.quantize_(holder, config)
    return holder.weight.detach(), group_size


def spec_from_linear(module: Any, act_scale, bits: int, *, act_quant_scale=None) -> dict:
    qweight, group_size = quantize_weight(
        module.weight, act_scale, bits, act_quant_scale=act_quant_scale
    )
    spec: dict[str, Any] = {
        "weight": qweight,
        "act_scale": act_scale.detach().float().cpu(),
        "bits": bits,
        "group_size": group_size,
    }
    if act_quant_scale is not None:
        spec["act_quant_scale"] = act_quant_scale.detach().float().cpu()
    if module.bias is not None:
        spec["bias"] = module.bias.detach().float().cpu()
    return spec


def quantize_observed(model: Any, stats: ActivationStats, scheme: str) -> dict[str, dict]:
    """Build TorchAO quantized layer specs from a finished calibration."""
    bits = scheme_bits(scheme)
    modules = dict(model.named_modules())
    specs = {}
    for name in stats.energy:
        if not stats.seen(name):
            raise RuntimeError(f"calibration did not reach Linear layer {name}")
        specs[name] = spec_from_linear(
            modules[name],
            stats.act_scale(name),
            bits,
            act_quant_scale=stats.act_quant_scale(name) if bits == 8 else None,
        )
    return specs


def install_quantized_linears(model: Any, scheme: str, specs: dict[str, dict]) -> int:
    """Install saved TorchAO quantized weight tensors onto the selected linears."""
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

    expected_type = taq.Int8Tensor if bits == 8 else taq.IntxUnpackedToInt8Tensor
    modules = dict(model.named_modules())
    for name, spec in specs.items():
        qweight = spec.get("weight")
        if not isinstance(qweight, expected_type):
            raise ValueError(
                f"{scheme} layer {name} holds {type(qweight).__name__}, expected "
                f"{expected_type.__name__}. Re-export weights with whisper-export --force."
            )
        module = modules[name]
        module.weight = torch.nn.Parameter(qweight, requires_grad=False)
        bias = spec.get("bias")
        if bias is not None:
            module.bias = torch.nn.Parameter(bias.float().contiguous(), requires_grad=False)
    return len(specs)


def compile_quantized_encoder(model: Any, scheme: str | None = None) -> bool:
    """Compile ``model.encoder`` with Inductor to fuse TorchAO INT8 quant/dequant ops."""
    if scheme is not None:
        check_quantization(scheme)
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return False
    inductor = getattr(torch, "_inductor", None)
    if inductor is not None and hasattr(inductor, "config"):
        inductor.config.force_fuse_int_mm_with_mul = True
        inductor.config.fx_graph_cache = True
    model.encoder = torch.compile(encoder)
    return True


def save_quantized_weights(
    path: Path,
    scheme: str,
    specs: dict[str, dict],
    *,
    pruned_heads: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"scheme": check_quantization(scheme), "layers": specs}
    if pruned_heads is not None:
        payload["pruned_heads"] = pruned_heads
    torch.save(payload, path)


def load_quantized_checkpoint(path: Path) -> tuple[str, dict[str, dict], dict[str, Any] | None]:
    if not path.is_file():
        raise FileNotFoundError(f"quantized weights not found: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not isinstance(data.get("layers"), dict):
        raise ValueError(f"{path} is not a quantized Whisper weight file")
    if not data["layers"]:
        raise ValueError(f"{path} contains no quantized layers")
    return check_quantization(str(data.get("scheme", ""))), data["layers"], data.get("pruned_heads")


def load_quantized_weights(path: Path) -> tuple[str, dict[str, dict]]:
    scheme, layers, _ = load_quantized_checkpoint(path)
    return scheme, layers


def load_fp32_whisper(model: str, download_root: str | None = None) -> Any:
    """Load the official checkpoint on CPU. The caller installs quantized weights."""
    return whisper.load_model(model, device="cpu", download_root=download_root)


def weights_path(directory: Path) -> Path:
    return directory / WEIGHTS_NAME
