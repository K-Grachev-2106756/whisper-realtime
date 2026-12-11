"""Calibrated feed-forward GELU fusion and structured head pruning for OpenVINO IR."""

import os
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from whisper_realtime.audio import TARGET_SAMPLE_RATE, prepare_waveform
from whisper_realtime.data.manifest import iter_calibration_audio
from whisper_realtime.openvino_compression import (
    CALIBRATION_PROPERTIES,
    CPU_PROPERTIES,
    DECODER,
    ENCODER,
    _copy_assets,
    compress,
    group_size,
)
from whisper_realtime.openvino_heads import BRANCHES, slice_heads, update_metadata
from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    read_export_meta,
    retained_head_count,
)
from whisper_realtime.pruning_cache import (
    calibration_reference_fingerprint,
    default_prune_cache_dir,
    hash_bytes,
    load_cached_pruning,
    make_cache_key,
    save_cached_pruning,
    shared_calib_fingerprint_from_reference,
    shared_pruning_payload,
)


def _ir_weight_signature(model, preferred_name: str) -> str:
    fallback = None
    for op in model.get_ordered_ops():
        if op.get_type_name() != "Constant":
            continue
        if op.friendly_name == preferred_name:
            return hash_bytes([np.ascontiguousarray(op.data).tobytes()])
        if fallback is None and op.data.size >= 64:
            fallback = op
    if fallback is not None:
        return hash_bytes([np.ascontiguousarray(fallback.data).tobytes()])
    return "empty"


class _CalibrationFeatures:
    """Replay the same audio windows for each pass while holding one window in memory."""

    def __init__(self, windows, processor):
        self.windows = windows
        self.processor = processor

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        import soundfile as sf

        path, start, frames = self.windows[index]
        with sf.SoundFile(path) as audio:
            audio.seek(start)
            samples = audio.read(frames, dtype="float32", always_2d=True)
            if len(samples) != frames:
                raise ValueError(f"Calibration audio changed during export: {path}")
            mono = samples.mean(axis=1)
            clip = prepare_waveform(mono, audio.samplerate)
        if not clip.size:
            clip = mono[:1]
        return self.processor(
            clip,
            sampling_rate=TARGET_SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )


def load_features(source, corpus):
    import soundfile as sf
    from transformers import WhisperProcessor

    corpus = Path(corpus)
    processor = WhisperProcessor.from_pretrained(source, local_files_only=True)
    seconds = processor.feature_extractor.chunk_length
    base = corpus if corpus.is_dir() else corpus.parent
    clips, windows = [], []
    for row, path in iter_calibration_audio(corpus):
        try:
            info = sf.info(path)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot read calibration audio {path}: {exc}") from exc
        if info.frames <= 0:
            raise ValueError(f"Empty calibration recording: {path}")
        window_size = round(seconds * info.samplerate)
        starts = range(0, info.frames, window_size)
        windows.extend((path, start, min(window_size, info.frames - start)) for start in starts)
        clips.append(
            {
                "id": str(row.get("id") or path.stem),
                "audio": os.path.relpath(path, base),
                "sample_rate": info.samplerate,
                "frames": info.frames,
                "windows": len(starts),
            }
        )
    if not windows:
        raise ValueError(f"No calibration audio recordings found in {corpus}")
    return (
        {"clips": clips, "window_seconds": seconds, "windows": len(windows)},
        _CalibrationFeatures(windows, processor),
    )


def _ffn_nodes(graph, layers):
    ops_by_name = {node.friendly_name: node for node in graph.get_ordered_ops()}
    return [
        ops_by_name[f"__module.layers.{i}.{fc}/ov_ext::linear/MatMul"]
        for i in range(layers)
        for fc in ("fc1", "fc2")
    ]


def _measure(graph, output, features, frame_mask=None):
    """Yield the graph statistic and the number of unpadded encoder frames in each window."""
    graph.reshape(list(features[0].input_features.shape))
    if frame_mask is not None:
        graph.add_parameters([frame_mask])
    graph.add_outputs([output.output(0)])
    request = ov.Core().compile_model(graph, "CPU", CALIBRATION_PROPERTIES).create_infer_request()
    for feat in features:
        inputs = [feat.input_features.numpy()]
        count = 0
        if frame_mask is not None:
            valid = np.asarray(feat.attention_mask, dtype=bool)[:, ::2, None]
            inputs.append(np.ascontiguousarray(valid))
            count = np.count_nonzero(valid)
        request.infer(inputs)
        yield request.get_output_tensor(1).data.copy(), count


def _collect_ranges(graph, cfg, features):
    nodes = _ffn_nodes(graph, cfg["encoder_layers"])
    limits = []
    for node in nodes:
        value = node.input_value(0)
        for reduction in (ops.reduce_min, ops.reduce_max):
            limits.append(ops.unsqueeze(reduction(value, np.array([0, 1, 2]), False), np.int64(0)))
    minima = np.zeros(len(nodes), dtype=np.float32)
    maxima = np.zeros_like(minima)
    for measured, _ in _measure(graph, ops.concat(limits, 0), features):
        np.minimum(minima, measured[0::2], out=minima)
        np.maximum(maxima, measured[1::2], out=maxima)
    return {node.friendly_name: [float(lo), float(hi)] for node, lo, hi in zip(nodes, minima, maxima)}


def _quantize_activations(graph, cfg, ranges):
    for i, node in enumerate(_ffn_nodes(graph, cfg["encoder_layers"])):
        low, high = ranges[node.friendly_name]
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError(f"Invalid calibrated range {low}, {high} at {node.friendly_name}")
        scale = (high - low) / 255
        zp = int(np.clip(np.rint(-low / scale), 0, 255))
        lo = ops.constant(np.float32(-zp * scale))
        hi = ops.constant(np.float32((255 - zp) * scale))
        quant = ops.fake_quantize(
            node.input_value(0),
            lo,
            hi,
            lo,
            hi,
            256,
            name=f"ffn_static_u8_input_{i // 2}_{i % 2 + 1}",
        )
        node.input(0).replace_source_output(quant.output(0))
    graph.validate_nodes_and_infer_types()


def _contribution(nodes, base):
    """Return activation channels and squared column norms of the INT8 reference."""
    src = nodes[f"__module.{base}/ov_ext::linear/MatMul"].input_value(0)
    weights = nodes[f"self.{base}._openvino_orig_weight"].data.astype(np.float32)
    scale = nodes[f"self.{base}._openvino_orig_weight/scale"].data.astype(np.float32)
    weights *= scale
    return src, np.einsum("ij,ij->j", weights, weights)


def _select(moments, norms, heads, ratio):
    layers, width = norms.shape
    scores = (moments * norms).reshape(layers, heads, width // heads).sum(axis=-1)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores.sum(axis=-1) <= 0).any():
        raise ValueError("Invalid attention-head contribution scores")
    keep = retained_head_count(heads, ratio)
    return np.sort(np.argsort(-scores, axis=1, kind="stable")[:, :keep], axis=1)


def _encoder_selection(graph, cfg, features, ranges, *, keep_ratio=ENCODER_KEEP_RATIO):
    if ranges is not None:
        _quantize_activations(graph, cfg, ranges)
    nodes = {op.friendly_name: op for op in graph.get_ordered_ops()}
    mask = ops.parameter([1, cfg["max_source_positions"], 1], np.bool_, name="calibration_frame_mask")
    rows, norms = [], []
    for layer in range(cfg["encoder_layers"]):
        src, norm = _contribution(nodes, f"layers.{layer}.self_attn.out_proj")
        values = ops.convert(src, "f32")
        energy = ops.select(mask, ops.multiply(values, values), np.float32(0))
        total = ops.reduce_sum(energy, np.array([0, 1]), False)
        rows.append(ops.unsqueeze(total, np.int64(0)))
        norms.append(norm)
    norms = np.stack(norms)
    sums = np.zeros_like(norms, dtype=np.float64)
    frames = 0
    for measured, count in _measure(graph, ops.concat(rows, 0), features, mask):
        sums += measured
        frames += count
    if frames == 0:
        raise ValueError("Calibration clips contain no encoder frames")
    return _select(sums / frames, norms, cfg["encoder_attention_heads"], keep_ratio)


class _DecoderMoments:
    """Collect the added decoder output after every completed prompt/token inference."""

    def __init__(self, request, shape):
        self.request = request
        self.sums = np.zeros(shape, np.float64)
        self.tokens = 0

    def __getattr__(self, key):
        return getattr(self.request, key)

    def start_async(self, inputs, **kwargs):
        self.tokens += int(np.prod(inputs["input_ids"].shape))
        return self.request.start_async(inputs, **kwargs)

    def wait(self):
        result = self.request.wait()
        self.sums += self.request.get_tensor("decoder_head_calibration_sums").data
        return result


def _decoder_selection(directory, cfg, features, *, keep_ratio=DECODER_KEEP_RATIO):
    import torch
    from optimum.intel import OVModelForSpeechSeq2Seq

    model = OVModelForSpeechSeq2Seq.from_pretrained(
        str(directory),
        device="CPU",
        ov_config=CALIBRATION_PROPERTIES,
        compile=False,
        local_files_only=True,
    )
    if not model.decoder.stateful or model.decoder_with_past is not None:
        raise ValueError("Pruning requires a stateful Whisper decoder")
    model.encoder.model.reshape(list(features[0].input_features.shape))
    model.encoder.compile()
    graph = model.decoder.model
    nodes = {op.friendly_name: op for op in graph.get_ordered_ops()}
    rows, norms = [], []
    for module in BRANCHES.values():
        for layer in range(cfg["decoder_layers"]):
            src, norm = _contribution(nodes, f"model.decoder.layers.{layer}.{module}.out_proj")
            summed = ops.reduce_sum(ops.multiply(src, src), np.array([0, 1]), False)
            rows.append(ops.unsqueeze(summed, np.int64(0)))
            norms.append(norm)
    output = ops.concat(rows, 0).output(0)
    output.get_tensor().set_names({"decoder_head_calibration_sums"})
    graph.add_outputs([output])
    model.decoder.compile()
    norms = np.stack(norms)
    collector = _DecoderMoments(model.decoder.request, norms.shape)
    model.decoder.request = collector
    decode = dict(return_timestamps=True, num_beams=1, do_sample=False)
    with torch.inference_mode():
        for feat in features:
            model.generate(**feat, **decode)
    if collector.tokens == 0:
        raise ValueError("Decoder calibration did not collect any token activations")
    selections = _select(
        collector.sums / collector.tokens, norms, cfg["decoder_attention_heads"], keep_ratio
    )
    return dict(zip(BRANCHES, np.split(selections, 2)))


def _verify_fusion(path, part, cfg, feature_shape):
    graph = ov.Core().read_model(path)
    if part == "encoder":
        graph.reshape(feature_shape)
    compiled = ov.Core().compile_model(graph, "CPU", CALIBRATION_PROPERTIES)
    prefix = "__module.layers" if part == "encoder" else "__module.model.decoder.layers"
    layers = cfg[f"{part}_layers"]
    fused = set()
    for op in compiled.get_runtime_model().get_ordered_ops():
        info = op.get_rt_info()
        if "layerType" not in info or info["layerType"].value != "FullyConnected":
            continue
        origins = str(info["originalLayersNames"].value).split(",")
        for i in range(layers):
            if (
                f"{prefix}.{i}.activation_fn/aten::gelu/Gelu" in origins
                and any(name.startswith(f"{prefix}.{i}.fc1/ov_ext::linear/") for name in origins)
            ):
                fused.add(i)
    if len(fused) != layers:
        raise ValueError(f"CPU fused FC1 + GELU in {len(fused)}/{layers} {part} layers")
    return len(fused)


def calibrated_export(
    fp16,
    destination,
    work,
    cfg,
    calibration,
    scheme,
    strategy,
    *,
    source,
    encoder_precision: str = "int8",
    decoder_precision: str = "int4",
    fuse_gelu: bool = True,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
    model_name: str | None = None,
):
    reference, features = calibration if calibration is not None else (None, None)
    core = ov.Core()
    read = core.read_model
    contribution = strategy == "custom"
    cache_dir = default_prune_cache_dir()
    arch = [
        int(cfg["encoder_layers"]),
        int(cfg["encoder_attention_heads"]),
        int(cfg["d_model"]),
        int(cfg["decoder_layers"]),
        int(cfg["decoder_attention_heads"]),
        int(cfg["d_model"]),
    ]
    calib_sig = calibration_reference_fingerprint(reference)
    resolved_model = model_name
    if not resolved_model and source is not None:
        meta = read_export_meta(Path(source))
        if meta and meta.get("model"):
            resolved_model = str(meta["model"])

    encoder = read(fp16 / ENCODER)
    enc_sig = _ir_weight_signature(encoder, "self.layers.0.self_attn.out_proj._openvino_orig_weight")

    encoder_heads = decoder_heads = None
    shared_meta = None
    shared_key = None
    if strategy and resolved_model:
        shared_calib = (
            "weight-only"
            if strategy in ("nni-l1", "nni-l2")
            else shared_calib_fingerprint_from_reference(reference)
        )
        shared_meta = shared_pruning_payload(
            model_name=resolved_model,
            arch=arch,
            strategy=strategy,
            encoder_keep_ratio=encoder_keep_ratio,
            decoder_keep_ratio=decoder_keep_ratio,
            calib_sig=shared_calib,
        )
        shared_key = make_cache_key(shared_meta)
        cached_shared = load_cached_pruning(cache_dir, f"shared_{strategy}", shared_key)
        if cached_shared is not None:
            encoder_heads = np.asarray(cached_shared["encoder"], dtype=np.int64)
            decoder_heads = {
                k: np.asarray(v, dtype=np.int64) for k, v in cached_shared["decoder"].items()
            }

    if strategy and not contribution and encoder_heads is None:
        nni_calib = "weight-only" if strategy in ("nni-l1", "nni-l2") else calib_sig
        nni_meta = {
            "version": 1,
            "backend": "openvino",
            "strategy": strategy,
            "arch": arch,
            "enc_sig": enc_sig,
            "encoder_keep_ratio": round(float(encoder_keep_ratio), 6),
            "decoder_keep_ratio": round(float(decoder_keep_ratio), 6),
            "calib_sig": nni_calib,
        }
        nni_key = make_cache_key(nni_meta)
        cached = load_cached_pruning(cache_dir, f"ov_{strategy}", nni_key)
        if cached is not None:
            encoder_heads = np.asarray(cached["encoder"], dtype=np.int64)
            decoder_heads = {
                k: np.asarray(v, dtype=np.int64) for k, v in cached["decoder"].items()
            }
        else:
            from whisper_realtime.nni_heads import nni_head_selections

            encoder_heads, decoder_heads = nni_head_selections(
                source,
                features,
                strategy,
                encoder_keep_ratio=encoder_keep_ratio,
                decoder_keep_ratio=decoder_keep_ratio,
            )
            save_cached_pruning(
                cache_dir,
                f"ov_{strategy}",
                nni_key,
                {
                    "encoder": encoder_heads.tolist(),
                    "decoder": {k: v.tolist() for k, v in decoder_heads.items()},
                },
                meta=nni_meta,
            )

    details: dict = {}
    if contribution and encoder_heads is None:
        enc_meta = {
            "version": 1,
            "backend": "openvino",
            "part": "encoder",
            "strategy": "custom",
            "arch": arch,
            "enc_sig": enc_sig,
            "fuse_gelu": bool(fuse_gelu),
            "encoder_keep_ratio": round(float(encoder_keep_ratio), 6),
            "calib_sig": calib_sig,
        }
        enc_key = make_cache_key(enc_meta)
        cached_enc = load_cached_pruning(cache_dir, "ov_custom_encoder", enc_key)
        if cached_enc is not None:
            encoder_heads = np.asarray(cached_enc["encoder"], dtype=np.int64)
        else:
            ref_path = work / "encoder-ref-int8.xml"
            ov.save_model(compress(read(fp16 / ENCODER), "int8", "symmetric"), ref_path)
            ref_ranges = _collect_ranges(read(ref_path), cfg, features) if fuse_gelu else None
            encoder_heads = _encoder_selection(
                read(ref_path), cfg, features, ref_ranges, keep_ratio=encoder_keep_ratio
            )
            save_cached_pruning(
                cache_dir,
                "ov_custom_encoder",
                enc_key,
                {"encoder": encoder_heads.tolist()},
                meta=enc_meta,
            )

    enc_width = cfg["d_model"]
    if encoder_heads is not None:
        slice_heads(encoder, cfg, "encoder", {"self": encoder_heads})
        enc_width = encoder_heads.shape[1] * (cfg["d_model"] // cfg["encoder_attention_heads"])

    enc_group = group_size(cfg, "encoder", enc_width) if encoder_precision == "int4" else None
    encoder = compress(encoder, encoder_precision, scheme, enc_group)
    if enc_group:
        details["encoder_group_size"] = enc_group

    ranges = None
    if fuse_gelu:
        ranges = _collect_ranges(encoder.clone(), cfg, features)
        _quantize_activations(encoder, cfg, ranges)
        details["encoder_ffn_ranges"] = ranges

    ov.serialize(encoder, str(destination / ENCODER))
    del encoder

    decoder = read(fp16 / DECODER)
    dec_width = cfg["d_model"]
    if contribution and decoder_heads is None:
        dec_sig = _ir_weight_signature(
            decoder, "self.model.decoder.layers.0.self_attn.out_proj._openvino_orig_weight"
        )
        dec_meta = {
            "version": 1,
            "backend": "openvino",
            "part": "decoder",
            "strategy": "custom",
            "arch": arch,
            "enc_sig": enc_sig,
            "dec_sig": dec_sig,
            "encoder_heads": encoder_heads.tolist() if encoder_heads is not None else None,
            "encoder_precision": encoder_precision,
            "scheme": scheme,
            "fuse_gelu": bool(fuse_gelu),
            "decoder_keep_ratio": round(float(decoder_keep_ratio), 6),
            "calib_sig": calib_sig,
        }
        dec_key = make_cache_key(dec_meta)
        cached_dec = load_cached_pruning(cache_dir, "ov_custom_decoder", dec_key)
        if cached_dec is not None:
            decoder_heads = {
                k: np.asarray(v, dtype=np.int64) for k, v in cached_dec["decoder"].items()
            }
        else:
            calibration_dir = work / "calibration"
            calibration_dir.mkdir()
            _copy_assets(fp16, calibration_dir)
            for ext in (".xml", ".bin"):
                src = (destination / ENCODER).with_suffix(ext)
                os.link(src, calibration_dir / src.name)
            ov.save_model(
                compress(decoder.clone(), "int8", "symmetric"), calibration_dir / DECODER
            )
            decoder_heads = _decoder_selection(
                calibration_dir, cfg, features, keep_ratio=decoder_keep_ratio
            )
            save_cached_pruning(
                cache_dir,
                "ov_custom_decoder",
                dec_key,
                {"decoder": {k: v.tolist() for k, v in decoder_heads.items()}},
                meta=dec_meta,
            )
    if decoder_heads is not None:
        if shared_key is not None and encoder_heads is not None:
            shared_path = (
                cache_dir / f"shared_{strategy}_{shared_key}.json"
                if cache_dir is not None
                else None
            )
            if shared_path is not None and not shared_path.is_file():
                save_cached_pruning(
                    cache_dir,
                    f"shared_{strategy}",
                    shared_key,
                    {
                        "encoder": encoder_heads.tolist(),
                        "decoder": {k: v.tolist() for k, v in decoder_heads.items()},
                    },
                    meta=shared_meta,
                )
        slice_heads(decoder, cfg, "decoder", decoder_heads)
        dec_width = decoder_heads["self"].shape[1] * (
            cfg["d_model"] // cfg["decoder_attention_heads"]
        )
        update_metadata(destination, cfg, encoder_heads, decoder_heads)
        details.update(
            pruning_strategy=strategy,
            retained_encoder_heads=encoder_heads.tolist(),
            retained_decoder_heads={key: ids.tolist() for key, ids in decoder_heads.items()},
        )

    dec_group = group_size(cfg, "decoder", dec_width) if decoder_precision == "int4" else None
    ov.save_model(compress(decoder, decoder_precision, scheme, dec_group), destination / DECODER)
    if dec_group:
        details["decoder_group_size"] = dec_group
    del decoder

    if fuse_gelu:
        fused = {
            part: _verify_fusion(
                destination / file, part, cfg, list(features[0].input_features.shape)
            )
            for part, file in (("encoder", ENCODER), ("decoder", DECODER))
        }
        details["fused_gelu_layers"] = fused
        details["cpu_properties"] = CPU_PROPERTIES
    if reference is not None:
        details["calibration"] = reference
    return details
