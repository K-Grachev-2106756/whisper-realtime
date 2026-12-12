"""Modular OpenVINO backend, quantization, and GELU fusion steps."""

import gc
import json
import shutil
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.engines.openvino_whisper import OpenVINOWhisperEngine
from whisper_realtime.openvino_compression import ENCODER, optimize_ir
from whisper_realtime.openvino_export import export_model as export_openvino_model
from whisper_realtime.openvino_models import (
    check_weight_format,
    checkpoint_name,
    huggingface_repo,
    write_export_meta,
)
from whisper_realtime.optimizations.base import OptimizationStep, PipelineOptions, PipelineResult
from whisper_realtime.optimizations.pruning import HeadPruning
from whisper_realtime.optimizations.torch_ops import (
    EncoderWindow,
    update_window_configs,
    wrap_encoder_window,
)


@dataclass(frozen=True)
class OpenVINOBackend(OptimizationStep):
    """Export and run Whisper on OpenVINO."""

    weight_format: str = "fp16"

    def __post_init__(self) -> None:
        fmt = check_weight_format(self.weight_format)
        object.__setattr__(self, "weight_format", fmt)
        object.__setattr__(self, "name", "openvino")
        object.__setattr__(self, "category", "backend")


@dataclass(frozen=True)
class OpenVINOQuantization(OptimizationStep):
    """Per-part OpenVINO NNCF weight compression (fp16, int8, int4)."""

    encoder: str = "int8"
    decoder: str = "int8"
    scheme: str = "symmetric"

    def __post_init__(self) -> None:
        enc = check_weight_format(self.encoder)
        dec = check_weight_format(self.decoder)
        if self.scheme not in ("symmetric", "asymmetric"):
            raise ValueError(f"scheme must be symmetric or asymmetric, got {self.scheme!r}")
        label = enc if enc == dec else f"{enc}-{dec}"
        object.__setattr__(self, "encoder", enc)
        object.__setattr__(self, "decoder", dec)
        object.__setattr__(self, "name", f"ov-{label}")
        object.__setattr__(self, "category", "openvino_quantization")


@dataclass(frozen=True)
class OpenVINOGeluFusion(OptimizationStep):
    """Enable calibrated static FFN input quantization to fuse FC1 + GELU on OpenVINO CPU."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", "gelu-fuse")
        object.__setattr__(self, "category", "openvino_gelu_fusion")


@contextmanager
def materialize_calibration_corpus(options: PipelineOptions):
    """Yield a calibration corpus Path from ``calibration_data`` or in-memory ``utterances``."""
    if options.calibration_data is not None:
        yield Path(options.calibration_data)
        return
    if not options.utterances:
        yield None
        return
    with TemporaryDirectory(prefix="whisper-calib-") as tmp:
        root = Path(tmp)
        lines = []
        for idx, utt in enumerate(options.utterances):
            wav_name = f"utt_{idx:04d}.wav"
            wav_path = root / wav_name
            pcm = np.clip(np.asarray(utt.samples, dtype=np.float32), -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype("<i2")
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(int(getattr(utt, "sample_rate", TARGET_SAMPLE_RATE)))
                handle.writeframes(pcm16.tobytes())
            lines.append(
                json.dumps(
                    {
                        "id": str(getattr(utt, "id", f"utt-{idx}")),
                        "audio": wav_name,
                        "text": str(getattr(utt, "text", "")),
                    }
                )
            )
        manifest = root / "calibration.jsonl"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        yield manifest


def _prepare_dir(destination: Path, force: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"export path is a file: {destination}")
    if destination.is_dir() and any(destination.iterdir()):
        if not force:
            raise FileExistsError(
                f"{destination} already exists. Pass --force to replace the exported model."
            )
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)


def truncate_openvino_encoder_window(directory: Path, window_s: int) -> None:
    """Truncate an OpenVINO Whisper encoder IR and its configs to ``window_s`` seconds."""
    if int(window_s) == 30:
        return
    import openvino as ov
    from openvino import opset13 as ops

    encoder_xml = directory / ENCODER
    new_frames = int(window_s) * 100
    new_pos = new_frames // 2

    model = ov.Core().read_model(encoder_xml)
    param = model.input(0).get_node()
    ps = param.get_partial_shape()
    old_frames = ps[2].get_length() if ps[2].is_static else 3000
    old_pos = old_frames // 2

    if old_frames != new_frames:
        for op in list(model.get_ordered_ops()):
            if op.get_type_name() != "Constant":
                continue
            shp = list(op.get_shape())
            if len(shp) == 2 and shp[0] == old_pos:
                sliced = np.array(op.data[:new_pos], copy=True)
                new_const = ops.constant(sliced, op.get_element_type(), name=op.friendly_name)
                op.output(0).replace(new_const.output(0))
            elif op.get_element_type().is_integral() and op.data.ndim == 1 and op.data.size <= 8:
                vals = op.data.tolist()
                if old_pos in vals:
                    updated = np.array(
                        [new_pos if v == old_pos else v for v in vals],
                        dtype=op.data.dtype,
                    )
                    new_const = ops.constant(updated, op.get_element_type(), name=op.friendly_name)
                    op.output(0).replace(new_const.output(0))
        param.set_partial_shape(ov.PartialShape([ps[0], ps[1], new_frames]))
        model.validate_nodes_and_infer_types()

        tmp_xml = directory / f".window-{window_s}-{ENCODER}"
        tmp_bin = tmp_xml.with_suffix(".bin")
        ov.save_model(model, tmp_xml)
        del model
        gc.collect()
        tmp_xml.replace(encoder_xml)
        if tmp_bin.is_file():
            tmp_bin.replace(encoder_xml.with_suffix(".bin"))

    update_window_configs(directory, int(window_s))


def build_openvino_pipeline(
    options: PipelineOptions,
    *,
    backend: OpenVINOBackend,
    pruning: HeadPruning | None,
    quantization: OpenVINOQuantization | None,
    gelu_fusion: OpenVINOGeluFusion | None,
    window: EncoderWindow | None = None,
    recipe: dict[str, Any],
) -> PipelineResult:
    """Execute an OpenVINO-backed modular optimization pipeline."""
    enc_prec = quantization.encoder if quantization is not None else backend.weight_format
    dec_prec = quantization.decoder if quantization is not None else backend.weight_format
    scheme = quantization.scheme if quantization is not None else "symmetric"
    fuse_gelu = gelu_fusion is not None
    prune_strat = pruning.strategy if pruning is not None else None
    window_s = int(window.window) if window is not None else 30

    parts = [checkpoint_name(options.model)]
    if prune_strat is not None:
        parts.append(f"prune-{prune_strat}")
    if fuse_gelu:
        parts.append("gelu")
    prec_label = enc_prec if enc_prec == dec_prec else f"{enc_prec}-{dec_prec}"
    parts.append(prec_label)
    if window_s != 30:
        parts.append(f"window-{window_s}")
    destination = (
        Path(options.output)
        if options.output is not None
        else Path("models") / "openvino" / "-".join(parts)
    )

    simple_export = (
        prune_strat is None
        and not fuse_gelu
        and enc_prec == dec_prec
        and scheme == "symmetric"
    )
    if simple_export:
        destination = export_openvino_model(
            options.model,
            weight_format=enc_prec,
            output=destination,
            force=options.force,
            check=options.check if window_s == 30 else False,
            device=options.device,
            num_threads=options.num_threads,
        )
    else:
        _prepare_dir(destination, options.force)
        repo = huggingface_repo(options.model)
        with TemporaryDirectory(prefix="whisper-ov-fp16-") as tmp, materialize_calibration_corpus(
            options
        ) as calib_path:
            fp16_dir = Path(tmp) / "fp16"
            export_openvino_model(
                options.model,
                weight_format="fp16",
                output=fp16_dir,
                force=True,
                check=False,
                device=options.device,
                num_threads=options.num_threads,
            )
            compression = optimize_ir(
                fp16_dir,
                destination,
                source=fp16_dir,
                encoder=enc_prec,
                decoder=dec_prec,
                scheme=scheme,
                fuse_gelu=fuse_gelu,
                prune=prune_strat,
                calibration_data=calib_path,
                encoder_keep_ratio=pruning.encoder_keep_ratio if pruning else 1.0,
                decoder_keep_ratio=pruning.decoder_keep_ratio if pruning else 1.0,
                model_name=options.model,
            )
            write_export_meta(
                destination,
                options.model,
                enc_prec,
                repo,
                compression=compression,
            )

    if window_s != 30:
        truncate_openvino_encoder_window(destination, window_s)

    base_engine = OpenVINOWhisperEngine(
        model_name=options.model,
        model_dir=destination,
        weight_format=enc_prec,
        device=options.device,
        num_threads=options.num_threads,
        language=options.language,
        task=options.task,
        temperature=options.temperature,
        beam_size=options.beam_size,
    )
    engine = wrap_encoder_window(base_engine, window, runtime_trim=False)
    if window_s != 30 and options.check:
        engine.transcribe(np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)
    return PipelineResult(engine=engine, artifact_dir=destination, recipe=recipe)
