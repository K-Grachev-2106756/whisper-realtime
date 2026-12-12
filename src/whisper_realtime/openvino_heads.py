"""Slice Whisper attention heads and update the stateful OpenVINO decoder cache."""

import json

import numpy as np
import openvino as ov
from openvino import opset13 as ops


BRANCHES = {"self": "self_attn", "cross": "encoder_attn"}


def _replace_constant(node, value):
    if node.get_type_name() != "Constant" or len(node.output(0).get_target_inputs()) != 1:
        raise ValueError(f"Expected a single-use constant at {node.friendly_name}")
    new = ops.constant(np.ascontiguousarray(value), name=node.friendly_name)
    new.output(0).set_names(node.output(0).get_names())
    for key, item in node.get_rt_info().items():
        new.set_rt_info(item, key)
    node.output(0).replace(new.output(0))


def _pattern(op, port, before, after):
    node = op.input_value(port).get_node()
    if node.get_type_name() != "Constant" or list(node.data) != before:
        raise ValueError(f"Unexpected shape constant at {op.friendly_name}")
    _replace_constant(node, np.asarray(after, dtype=node.data.dtype))


def _update_cache(variables, reads, layer, original_heads, keep, dim):
    for kind in ("key", "value"):
        key = f"past_key_values.{layer}.decoder.{kind}present.{layer}.decoder.{kind}"
        variable = variables[key]
        info = variable.get_info()
        if info.data_shape != ov.PartialShape([-1, original_heads, -1, dim]):
            raise ValueError(f"Unexpected state shape at {key}")
        initial = reads[key].input_value(0).get_node()
        if initial.get_type_name() != "Broadcast":
            raise ValueError(f"Unexpected state initializer at {key}")
        shape = initial.input_value(1).get_node()
        if shape.get_type_name() != "Concat" or shape.get_input_size() != 4:
            raise ValueError(f"Unexpected initializer shape at {key}")
        _pattern(shape, 1, [original_heads], [keep])
        info.data_shape = ov.PartialShape([-1, keep, -1, dim])
        variable.update(info)


def _slice_projections(nodes, prefix, channels, width):
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        weight_name = f"{prefix}.{name}._openvino_orig_weight"
        weight = nodes[weight_name]
        if weight.data.shape != (width, width) or weight.data.dtype not in (np.int8, np.float16):
            raise ValueError(f"Expected a dense FP16 or symmetric INT8 matrix at {weight_name}")
        if name == "out_proj":
            _replace_constant(weight, weight.data[:, channels])
            continue
        _replace_constant(weight, weight.data[channels])
        for parameter in (weight_name + "/scale", f"{prefix}.{name}._openvino_orig_bias"):
            if parameter in nodes:
                _replace_constant(nodes[parameter], nodes[parameter].data[channels])


def slice_heads(graph, config, part, selections):
    """Keep ordered original head indices. Encoder selections have a self branch only."""
    nodes = {op.friendly_name: op for op in graph.get_ordered_ops()}
    variables = {var.get_info().variable_id: var for var in graph.get_variables()}
    reads = {op.get_variable_id(): op for op in nodes.values() if op.get_type_name() == "ReadValue"}
    width = config["d_model"]
    heads = config[f"{part}_attention_heads"]
    dim = width // heads
    seq = config["max_source_positions"] if part == "encoder" else 0
    layers = "layers" if part == "encoder" else "model.decoder.layers"
    expected = []
    for branch, rows in selections.items():
        for layer, kept in enumerate(rows):
            count = len(kept)
            path = f"{layers}.{layer}.{BRANCHES[branch]}"
            opbase = "__module." + path
            expected.append((opbase, count))
            if count == heads:
                continue
            channels = (kept[:, None] * dim + np.arange(dim)).ravel()
            _slice_projections(nodes, "self." + path, channels, width)
            for suffix in ("", "_1", "_2"):
                _pattern(nodes[opbase + "/aten::view/Reshape" + suffix], 1,
                         [0, seq, heads, dim], [0, seq, count, dim])
            _pattern(nodes[opbase + "/aten::reshape/Reshape"], 1,
                     [0, seq, width], [0, seq, count * dim])
            if part == "decoder" and branch == "self":
                _update_cache(variables, reads, layer, heads, count, dim)
    graph.validate_nodes_and_infer_types()
    for opbase, count in expected:
        attention = nodes[opbase + "/aten::scaled_dot_product_attention/ScaledDotProductAttention"]
        for port in (*attention.input_values()[:3], attention.output(0)):
            shape = port.get_partial_shape()
            if (shape[1].get_length(), shape[3].get_length()) != (count, dim):
                raise ValueError(f"Unexpected retained attention dimensions at {opbase}")


def update_metadata(directory, config, encoder, decoder):
    updated = dict(config)
    for part, count in (("encoder", len(encoder[0])), ("decoder", len(decoder["self"][0]))):
        updated[f"{part}_attention_head_dim"] = config["d_model"] // config[f"{part}_attention_heads"]
        updated[f"{part}_attention_heads"] = count
    updated["decoder_cross_attention_heads"] = len(decoder["cross"][0])
    (directory / "config.json").write_text(json.dumps(updated, indent=2) + "\n")
    path = directory / "generation_config.json"
    generation = json.loads(path.read_text())
    if generation.get("alignment_heads") is not None:
        kept = decoder["cross"].tolist()
        generation["alignment_heads"] = [[i, kept[i].index(h)] for i, h in generation["alignment_heads"] if h in kept[i]]
        path.write_text(json.dumps(generation, indent=2) + "\n")
