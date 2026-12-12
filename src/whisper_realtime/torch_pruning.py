"""Structured attention-head pruning for PyTorch OpenAI Whisper models.

Supports the custom activation-weighted ``contribution`` criterion (ported from
the OpenVINO calibration pipeline, zero extra dependencies) and all four NNI
``TransformerHeadPruner`` criteria (``nni-l1``, ``nni-l2``,
``nni-l1-activation``, ``nni-l2-activation``).

Sliced ``MultiHeadAttention`` modules keep ``head_dim`` unchanged and update
``attn.n_head``, so the pruned model works directly with TorchAO INT8/INT4
quantization, ``torch.compile``, and stock ``whisper.transcribe``.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from whisper_realtime.nni_heads import load_nni_pruner
from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    NNI_CRITERIA,
    pruning_strategy,
    retained_head_count,
)
from whisper_realtime.pruning_cache import (
    default_prune_cache_dir,
    hash_bytes,
    load_cached_pruning,
    make_cache_key,
    save_cached_pruning,
    shared_calib_fingerprint_from_utterances,
    shared_pruning_payload,
    utterances_fingerprint,
)

_UNSET = object()


def _attention_modules(model: Any) -> tuple[list[Any], list[Any], list[Any]]:
    encoder = [block.attn for block in model.encoder.blocks]
    dec_self = [block.attn for block in model.decoder.blocks]
    dec_cross = [block.cross_attn for block in model.decoder.blocks]
    return encoder, dec_self, dec_cross


def _select_by_score(scores: np.ndarray, heads: int, ratio: float) -> np.ndarray:
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores.sum(axis=-1) <= 0).any():
        raise ValueError("Invalid attention-head contribution scores")
    keep = retained_head_count(heads, ratio)
    return np.sort(np.argsort(-scores, axis=1, kind="stable")[:, :keep], axis=1)


def _contribution_head_selections(
    model: Any,
    utterances: Sequence[Any],
    engine: Any,
    *,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
) -> dict[str, Any]:
    """Rank heads by E[x^2] * ||W_out_col||_2^2 summed over each head's channels."""
    if not utterances:
        raise ValueError("contribution head pruning requires at least one calibration utterance")
    enc_attns, dec_self, dec_cross = _attention_modules(model)
    tracked = (
        [("encoder", i, attn) for i, attn in enumerate(enc_attns)]
        + [("self", i, attn) for i, attn in enumerate(dec_self)]
        + [("cross", i, attn) for i, attn in enumerate(dec_cross)]
    )
    sums: dict[tuple[str, int], torch.Tensor] = {}
    counts: dict[tuple[str, int], int] = {}
    hooks = []

    def make_hook(key: tuple[str, int]):
        def hook(module: Any, inputs: tuple, output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            values = inputs[0].detach()
            if values.ndim == 0 or values.numel() == 0:
                return
            flat = values.reshape(-1, values.shape[-1]).float()
            energy = flat.pow(2).sum(dim=0).double().cpu()
            sums[key] = sums[key] + energy if key in sums else energy
            counts[key] = counts.get(key, 0) + int(flat.shape[0])

        return hook

    try:
        for group, idx, attn in tracked:
            hooks.append(attn.out.register_forward_hook(make_hook((group, idx))))
        with torch.no_grad():
            for utt in utterances:
                engine.transcribe(utt.samples, utt.sample_rate)
    finally:
        for hook in hooks:
            hook.remove()

    def rank_group(group: str, attns: list[Any], ratio: float) -> list[list[int]]:
        heads = int(attns[0].n_head)
        width = int(attns[0].out.in_features)
        head_dim = width // heads
        moments = np.zeros((len(attns), width), dtype=np.float64)
        norms = np.zeros((len(attns), width), dtype=np.float64)
        for idx, attn in enumerate(attns):
            key = (group, idx)
            if counts.get(key, 0) == 0:
                raise RuntimeError(f"calibration did not reach {group} attention layer {idx}")
            moments[idx] = (sums[key] / counts[key]).numpy()
            w = attn.out.weight.detach().float().cpu().numpy()
            norms[idx] = np.einsum("ij,ij->j", w, w)
        scores = (moments * norms).reshape(len(attns), heads, head_dim).sum(axis=-1)
        return _select_by_score(scores, heads, ratio).tolist()

    return {
        "encoder": rank_group("encoder", enc_attns, encoder_keep_ratio),
        "decoder": {
            "self": rank_group("self", dec_self, decoder_keep_ratio),
            "cross": rank_group("cross", dec_cross, decoder_keep_ratio),
        },
    }


def _nni_torch_head_selections(
    model: Any,
    utterances: Sequence[Any],
    engine: Any,
    strategy: str,
    *,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
) -> dict[str, Any]:
    """Use NNI's TransformerHeadPruner directly on an OpenAI Whisper model."""
    pruner_class = load_nni_pruner()
    criterion = NNI_CRITERIA[strategy]
    enc_attns, dec_self, dec_cross = _attention_modules(model)
    needs_forward = criterion.endswith("_activation")
    if needs_forward and not utterances:
        raise ValueError(f"{strategy} pruning requires at least one calibration utterance")

    def _run_part(prefixes: list[str], heads: int, width: int, ratio: float) -> list[list[int]]:
        head_dim = width // heads
        keep = retained_head_count(heads, ratio)
        if keep == heads:
            return [list(range(heads)) for _ in prefixes]
        groups = [
            [f"{prefix}.{proj}" for proj in ("query", "key", "value", "out")]
            for prefix in prefixes
        ]
        sparsity = (heads - keep + 0.5) / heads
        names = [name for group in groups for name in group]

        def forward_runner(_model):
            if not needs_forward:
                return
            with torch.no_grad():
                for utt in utterances:
                    engine.transcribe(utt.samples, utt.sample_rate)

        pruner = pruner_class(
            model,
            [{"op_names": names, "sparsity": sparsity}],
            head_dim,
            attention_name_groups=groups,
            ranking_criterion=criterion,
            forward_runner=forward_runner,
        )
        wrappers = {wrapper.name: wrapper for wrapper in pruner.get_modules_wrapper()}
        pruner.masking_groups = [[wrappers[name] for name in group] for group in groups]
        try:
            pruner.compress()
            retained = [
                [head for head in range(heads) if head not in pruner.pruned_heads[i]]
                for i in range(len(groups))
            ]
        finally:
            pruner._unwrap_model()
        if any(len(row) != keep for row in retained):
            raise ValueError(f"NNI did not retain the requested {keep} attention heads per layer")
        return retained

    enc_prefixes = [f"encoder.blocks.{i}.attn" for i in range(len(enc_attns))]
    dec_self_prefixes = [f"decoder.blocks.{i}.attn" for i in range(len(dec_self))]
    dec_cross_prefixes = [f"decoder.blocks.{i}.cross_attn" for i in range(len(dec_cross))]
    enc_heads = int(enc_attns[0].n_head)
    enc_width = int(enc_attns[0].out.in_features)
    dec_heads = int(dec_self[0].n_head)
    dec_width = int(dec_self[0].out.in_features)

    return {
        "encoder": _run_part(enc_prefixes, enc_heads, enc_width, encoder_keep_ratio),
        "decoder": {
            "self": _run_part(dec_self_prefixes, dec_heads, dec_width, decoder_keep_ratio),
            "cross": _run_part(dec_cross_prefixes, dec_heads, dec_width, decoder_keep_ratio),
        },
    }


def _torch_cache_payload(
    model: Any,
    strategy: str,
    utterances: Sequence[Any],
    *,
    model_name: str | None,
    encoder_keep_ratio: float,
    decoder_keep_ratio: float,
) -> dict[str, Any]:
    enc_attns, dec_self, _ = _attention_modules(model)
    arch = [
        len(enc_attns),
        int(enc_attns[0].n_head),
        int(enc_attns[0].out.in_features),
        len(dec_self),
        int(dec_self[0].n_head),
        int(dec_self[0].out.in_features),
    ]
    weight_sig = hash_bytes(
        [
            enc_attns[0].out.weight.detach().float().cpu().numpy().tobytes(),
            dec_self[0].out.weight.detach().float().cpu().numpy().tobytes(),
        ]
    )
    needs_calib = strategy == "custom" or NNI_CRITERIA.get(strategy, "").endswith("_activation")
    calib_sig = utterances_fingerprint(utterances) if needs_calib else "weight-only"
    return {
        "version": 1,
        "backend": "torch",
        "model": model_name or "unknown",
        "strategy": strategy,
        "encoder_keep_ratio": round(float(encoder_keep_ratio), 6),
        "decoder_keep_ratio": round(float(decoder_keep_ratio), 6),
        "arch": arch,
        "weight_sig": weight_sig,
        "calib_sig": calib_sig,
    }


def select_torch_heads(
    model: Any,
    strategy: str,
    *,
    utterances: Sequence[Any] = (),
    engine: Any = None,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
    model_name: str | None = None,
    cache_dir: Any = _UNSET,
) -> dict[str, Any]:
    """Compute (or load cached) retained attention head indices for a PyTorch Whisper model."""
    resolved = pruning_strategy(strategy)
    if resolved is None:
        raise ValueError("strategy must name a pruning strategy")
    if resolved == "custom":
        if engine is None:
            raise ValueError("contribution head pruning requires an engine for calibration")
        if not utterances:
            raise ValueError("contribution head pruning requires at least one calibration utterance")
    elif NNI_CRITERIA[resolved].endswith("_activation") and not utterances:
        raise ValueError(f"{resolved} pruning requires at least one calibration utterance")

    resolved_cache = default_prune_cache_dir() if cache_dir is _UNSET else (
        Path(cache_dir) if cache_dir is not None else None
    )
    payload = _torch_cache_payload(
        model,
        resolved,
        utterances,
        model_name=model_name,
        encoder_keep_ratio=encoder_keep_ratio,
        decoder_keep_ratio=decoder_keep_ratio,
    )
    key = make_cache_key(payload)
    namespace = f"torch_{resolved}"
    cached = load_cached_pruning(resolved_cache, namespace, key)
    if cached is not None:
        return cached

    if resolved == "custom":
        selected = _contribution_head_selections(
            model,
            utterances,
            engine,
            encoder_keep_ratio=encoder_keep_ratio,
            decoder_keep_ratio=decoder_keep_ratio,
        )
    else:
        selected = _nni_torch_head_selections(
            model,
            utterances,
            engine,
            resolved,
            encoder_keep_ratio=encoder_keep_ratio,
            decoder_keep_ratio=decoder_keep_ratio,
        )
    save_cached_pruning(resolved_cache, namespace, key, selected, meta=payload)
    if model_name:
        needs_calib = resolved == "custom" or NNI_CRITERIA.get(resolved, "").endswith("_activation")
        shared_calib = (
            shared_calib_fingerprint_from_utterances(utterances) if needs_calib else "weight-only"
        )
        shared_meta = shared_pruning_payload(
            model_name=model_name,
            arch=payload["arch"],
            strategy=resolved,
            encoder_keep_ratio=encoder_keep_ratio,
            decoder_keep_ratio=decoder_keep_ratio,
            calib_sig=shared_calib,
        )
        save_cached_pruning(
            resolved_cache,
            f"shared_{resolved}",
            make_cache_key(shared_meta),
            selected,
            meta=shared_meta,
        )
    return selected


def _slice_linear(module: torch.nn.Linear, *, row_idx=None, col_idx=None) -> torch.nn.Linear:
    weight = module.weight.detach()
    if row_idx is not None:
        weight = weight[row_idx]
    if col_idx is not None:
        weight = weight[:, col_idx]
    bias = module.bias.detach() if module.bias is not None else None
    if bias is not None and row_idx is not None:
        bias = bias[row_idx]
    out_features, in_features = weight.shape
    cls = type(module)
    replacement = cls(
        in_features,
        out_features,
        bias=bias is not None,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.copy_(weight.contiguous())
        if bias is not None:
            replacement.bias.copy_(bias.contiguous())
    replacement.training = module.training
    return replacement


def _slice_attention(attn: Any, keep_heads: Sequence[int]) -> None:
    heads = int(attn.n_head)
    width = int(attn.out.in_features)
    head_dim = width // heads
    keep = [int(h) for h in keep_heads]
    if not keep or any(h < 0 or h >= heads for h in keep):
        raise ValueError(f"Invalid retained head indices {keep} for {heads} heads")
    if keep == list(range(heads)):
        return
    channels = torch.tensor(
        [h * head_dim + d for h in keep for d in range(head_dim)],
        dtype=torch.long,
        device=attn.query.weight.device,
    )
    attn.query = _slice_linear(attn.query, row_idx=channels)
    attn.key = _slice_linear(attn.key, row_idx=channels)
    attn.value = _slice_linear(attn.value, row_idx=channels)
    attn.out = _slice_linear(attn.out, col_idx=channels)
    attn.n_head = len(keep)


def apply_pruned_heads(model: Any, pruned_heads: dict[str, Any]) -> int:
    """Physically slice attention projections on ``model`` according to ``pruned_heads``."""
    enc_attns, dec_self, dec_cross = _attention_modules(model)
    enc_sel = pruned_heads.get("encoder")
    dec_sel = pruned_heads.get("decoder", {})
    if enc_sel is not None:
        if len(enc_sel) != len(enc_attns):
            raise ValueError(
                f"Expected {len(enc_attns)} encoder head lists, got {len(enc_sel)}"
            )
        for attn, keep in zip(enc_attns, enc_sel):
            _slice_attention(attn, keep)
    for key, attns in (("self", dec_self), ("cross", dec_cross)):
        sel = dec_sel.get(key)
        if sel is None:
            continue
        if len(sel) != len(attns):
            raise ValueError(f"Expected {len(attns)} decoder {key} head lists, got {len(sel)}")
        for attn, keep in zip(attns, sel):
            _slice_attention(attn, keep)
    return len(enc_attns) + len(dec_self) + len(dec_cross)
