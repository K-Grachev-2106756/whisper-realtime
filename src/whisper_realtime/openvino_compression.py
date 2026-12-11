"""Compress, fuse GELU, and/or prune an exported Whisper FP16 OpenVINO IR."""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    pruning_strategy,
)

ENCODER = "openvino_encoder_model.xml"
DECODER = "openvino_decoder_model.xml"
CPU_PROPERTIES = {
    "PERFORMANCE_HINT": "LATENCY",
    "DYNAMIC_QUANTIZATION_GROUP_SIZE": "128",
    "INFERENCE_PRECISION_HINT": "f32",
}
CALIBRATION_PROPERTIES = {**CPU_PROPERTIES, "INFERENCE_NUM_THREADS": "2", "NUM_STREAMS": "1"}
_WEIGHT_ONLY_PRUNE_STRATEGIES = {"nni-l1", "nni-l2"}


def compress(graph, precision, scheme, group=None):
    import nncf

    if precision in ("fp16", "fp32"):
        return graph
    suffix = "SYM" if scheme == "symmetric" else "ASYM"
    mode = nncf.CompressWeightsMode[f"{precision.upper()}_{suffix}"]
    options = dict(group_size=group, ratio=1.0, all_layers=True) if precision == "int4" else {}
    return nncf.compress_weights(graph, mode=mode, **options)


def group_size(config, part, attention_width=None):
    return math.gcd(
        128, config["d_model"], config[f"{part}_ffn_dim"], attention_width or config["d_model"]
    )


def _verify_weights(path, part, config, precision, scheme):
    """Verify the saved projections, including every encoder/decoder attention branch."""
    import openvino as ov

    graph = ov.Core().read_model(path)
    prefix = "self.layers" if part == "encoder" else "self.model.decoder.layers"
    branches = ["self_attn"] if part == "encoder" else ["self_attn", "encoder_attn"]
    names = ["fc1", "fc2"] + [
        f"{branch}.{proj}"
        for branch in branches
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj")
    ]
    nodes = {op.friendly_name: op for op in graph.get_ordered_ops()}
    if precision == "fp16":
        expected = ov.Type.f16
    elif precision == "fp32":
        expected = ov.Type.f32
    else:
        expected = getattr(ov.Type, ("i" if scheme == "symmetric" else "u") + precision[3:])
    for layer in range(config[f"{part}_layers"]):
        for name in names:
            param = f"{prefix}.{layer}.{name}._openvino_orig_weight"
            node = nodes.get(param)
            if node is None or node.get_output_element_type(0) != expected:
                raise ValueError(f"Expected {expected} at saved {param}")
    return config[f"{part}_layers"] * len(names)


def _copy_assets(source, destination):
    graph_files = {
        Path(name).with_suffix(ext).name for name in (ENCODER, DECODER) for ext in (".xml", ".bin")
    }
    for path in source.iterdir():
        if path.is_file() and path.name not in graph_files:
            shutil.copyfile(path, destination / path.name)


def optimize_ir(
    fp16: Path,
    destination: Path,
    *,
    source: Path,
    encoder: str = "fp16",
    decoder: str = "fp16",
    scheme: str = "symmetric",
    fuse_gelu: bool = False,
    prune: bool | str | None = None,
    calibration_data: Path | None = None,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
    model_name: str | None = None,
) -> dict:
    """Write verified OpenVINO graphs and inference assets to ``destination``.

    ``fuse_gelu``, ``prune``, and per-part ``encoder``/``decoder`` precisions
    are independent and can be enabled in any combination.
    """
    strategy = pruning_strategy(prune)
    if fp16.resolve() == destination.resolve():
        raise ValueError("Optimized graphs require a separate destination directory")
    if any(p not in ("fp32", "fp16", "int8", "int4") for p in (encoder, decoder)):
        raise ValueError("OpenVINO component precision must be fp32, fp16, int8, or int4")
    if scheme not in ("symmetric", "asymmetric"):
        raise ValueError("Choose symmetric or asymmetric weight compression")
    needs_calibration = fuse_gelu or (
        strategy is not None and strategy not in _WEIGHT_ONLY_PRUNE_STRATEGIES
    )
    if needs_calibration and calibration_data is None:
        raise ValueError(
            "Calibration audio (--calibration-data) is required for GELU fusion "
            "or activation-based pruning strategies."
        )

    import openvino as ov

    destination.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("model_type") != "whisper":
        raise ValueError("Expected a Whisper checkpoint")
    metadata: dict = dict(
        encoder=encoder,
        decoder=decoder,
        scheme=None,
        fuse_gelu=bool(fuse_gelu),
        pruning_strategy=strategy,
        openvino=ov.__version__,
    )
    if encoder in ("int8", "int4") or decoder in ("int8", "int4"):
        import nncf

        metadata.update(scheme=scheme, nncf=nncf.__version__)
    _copy_assets(fp16, destination)
    components = (("encoder", ENCODER, encoder), ("decoder", DECODER, decoder))

    if fuse_gelu or strategy is not None:
        from whisper_realtime.openvino_calibration import calibrated_export, load_features

        calibration = load_features(source, calibration_data) if calibration_data is not None else None
        with TemporaryDirectory(dir=destination.parent) as tmp:
            metadata.update(
                calibrated_export(
                    fp16,
                    destination,
                    Path(tmp),
                    cfg,
                    calibration,
                    scheme,
                    strategy,
                    source=source,
                    encoder_precision=encoder,
                    decoder_precision=decoder,
                    fuse_gelu=fuse_gelu,
                    encoder_keep_ratio=encoder_keep_ratio,
                    decoder_keep_ratio=decoder_keep_ratio,
                    model_name=model_name,
                )
            )
    else:
        for part, file, precision in components:
            if precision in ("fp16", "fp32"):
                for ext in (".xml", ".bin"):
                    src = (fp16 / file).with_suffix(ext)
                    shutil.copyfile(src, destination / src.name)
                continue
            graph = ov.Core().read_model(fp16 / file)
            group = group_size(cfg, part) if precision == "int4" else None
            ov.save_model(compress(graph, precision, scheme, group), destination / file)
            if group:
                metadata[f"{part}_group_size"] = group
            del graph

    metadata["verified_projections"] = {
        part: _verify_weights(destination / file, part, cfg, precision, scheme)
        for part, file, precision in components
    }
    return metadata
