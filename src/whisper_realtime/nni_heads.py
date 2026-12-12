"""Use NNI's transformer-head pruner to select Whisper attention heads."""

import gc

import numpy as np

from whisper_realtime.openvino_models import (
    DECODER_KEEP_RATIO,
    ENCODER_KEEP_RATIO,
    NNI_CRITERIA,
    retained_head_count,
)


def _prune_part(pruner_class, model, prefixes, heads, keep_ratio, criterion, forward_runner):
    head_dim = model.config.d_model // heads
    keep = retained_head_count(heads, keep_ratio)
    if keep == heads:
        return np.tile(np.arange(heads), (len(prefixes), 1))

    groups = [
        [f"{prefix}.{projection}" for projection in ("q_proj", "k_proj", "v_proj", "out_proj")]
        for prefix in prefixes
    ]
    # NNI floors heads * sparsity. Choose the middle of the requested integer bin.
    sparsity = (heads - keep + 0.5) / heads
    names = [name for group in groups for name in group]
    pruner = pruner_class(
        model,
        [{"op_names": names, "sparsity": sparsity}],
        head_dim,
        attention_name_groups=groups,
        ranking_criterion=criterion,
        forward_runner=lambda whisper: forward_runner(whisper, pruner.collected_activation),
    )
    # NNI traverses modules in registration order. Whisper registers the bias-free
    # key first, while NNI uses the first projection's bias as its mask template.
    wrappers = {wrapper.name: wrapper for wrapper in pruner.get_modules_wrapper()}
    pruner.masking_groups = [[wrappers[name] for name in group] for group in groups]
    pruner.compress()
    retained = [
        [head for head in range(heads) if head not in pruner.pruned_heads[i]]
        for i in range(len(groups))
    ]
    if any(len(row) != keep for row in retained):
        raise ValueError(f"NNI did not retain the requested {keep} attention heads per layer")
    return np.asarray(retained, dtype=np.int64)


def _accumulate(activations):
    # Both NNI activation criteria sum the vectors saved by their hooks. Retain one
    # running vector per layer between clips, including for autoregressive decoding.
    for chunks in activations.values():
        if len(chunks) > 1:
            total = chunks[0]
            for value in chunks[1:]:
                total.add_(value)
            chunks[:] = [total]


def _calibrate_encoder(encoder, features, activations):
    import torch

    class MeasuredProjection(torch.nn.Module):
        """Forward audio frames through the NNI collector and padded frames through the same Linear."""

        def __init__(self, wrapper):
            super().__init__()
            self.wrapper = wrapper

        def forward(self, x):
            actual = self.wrapper(x[:, :frames])
            if frames >= x.shape[1]:
                return actual
            return torch.cat((actual, self.wrapper.module(x[:, frames:])), dim=1)

    # Whisper requires full-size padded inputs. Routing at each output projection keeps
    # the complete encoder forward intact while NNI measures only the selected audio.
    projections = [(layer.self_attn, layer.self_attn.out_proj) for layer in encoder.layers]
    stride = encoder.conv1.stride[0] * encoder.conv2.stride[0]
    try:
        for attention, wrapper in projections:
            attention.out_proj = MeasuredProjection(wrapper)
        for clip in features:
            frames = (int(clip.attention_mask.sum()) + stride - 1) // stride
            encoder(clip.input_features)
            _accumulate(activations)
    finally:
        for attention, wrapper in projections:
            attention.out_proj = wrapper


def load_nni_pruner():
    from whisper_realtime.cuda_runtime import prepare_cuda_runtime

    prepare_cuda_runtime()
    try:
        from nni.algorithms.compression.pytorch.pruning import TransformerHeadPruner
    except ImportError as exc:
        raise ImportError(
            "NNI transformer pruning requires pip install -e '.[openvino,nni]'"
        ) from exc
    return TransformerHeadPruner


def nni_head_selections(
    source,
    features,
    strategy,
    *,
    encoder_keep_ratio: float = ENCODER_KEEP_RATIO,
    decoder_keep_ratio: float = DECODER_KEEP_RATIO,
):
    """Return original head IDs from NNI's per-layer QKV-weight or activation criterion."""
    pruner_class = load_nni_pruner()
    import torch
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(
        source, local_files_only=True
    ).float().eval()
    cfg = model.config
    criterion = NNI_CRITERIA[strategy]

    def run_decoder(whisper, activations):
        if features is None:
            return
        for clip in features:
            whisper.generate(**clip, return_timestamps=True, do_sample=False, num_beams=1)
            _accumulate(activations)

    def run_encoder(whisper, stats):
        if features is None:
            return
        _calibrate_encoder(whisper.model.encoder, features, stats)

    encoder_names = [f"model.encoder.layers.{i}.self_attn" for i in range(cfg.encoder_layers)]
    decoder_names = [
        f"model.decoder.layers.{i}.{branch}"
        for branch in ("self_attn", "encoder_attn")
        for i in range(cfg.decoder_layers)
    ]
    with torch.inference_mode():
        encoder = _prune_part(
            pruner_class,
            model,
            encoder_names,
            cfg.encoder_attention_heads,
            encoder_keep_ratio,
            criterion,
            run_encoder,
        )
        decoder = _prune_part(
            pruner_class,
            model,
            decoder_names,
            cfg.decoder_attention_heads,
            decoder_keep_ratio,
            criterion,
            run_decoder,
        )
    del model
    gc.collect()
    self_attention, cross_attention = np.split(decoder, 2)
    return encoder, {"self": self_attention, "cross": cross_attention}
