"""Connect the Whisper encoder and decoder with explicit attention-cache tensors."""

import re


_SELF_CACHE = re.compile(r"past_key_values\.(\d+)\.decoder\.(key|value)present\.\1\.decoder\.\2")
_CROSS_ATTENTION = re.compile(r"\.layers\.(\d+)\.encoder_attn/")


def prepare_encoder_decoder(encoder, model):
    """Expose the self cache and compute invariant cross-attention projections once per recording."""
    import openvino as ov
    from openvino import opset13 as ops

    beam = model.input("beam_idx")
    hidden = model.input("encoder_hidden_states")
    parameters = [p for p in model.get_parameters() if p not in (beam.get_node(), hidden.get_node())]
    results = model.get_results()
    reads = {op.get_variable_id(): op for op in model.get_ops() if op.get_type_name() == "ReadValue"}
    caches = {}
    for write in model.get_sinks():
        if write.get_type_name() != "Assign" or write.get_variable_id() not in reads:
            raise ValueError(f"Unrecognized decoder state at {write.get_friendly_name()}")
        name = write.get_variable_id()
        read = reads.pop(name)
        match = _SELF_CACHE.fullmatch(name)
        if match is None:
            # Optimum memoizes cross-attention K/V projections of encoder_hidden_states.
            if read.get_input_size() != 1 or write.input_value(0) != read.output(0):
                raise ValueError(f"Unsupported decoder state update for {name}")
            read.output(0).replace(read.input_value(0))
            continue

        layer, kind = match.groups()
        before = f"past_key_values.{layer}.decoder.{kind}"
        after = f"present.{layer}.decoder.{kind}"
        parameter = ops.parameter(model.get_variable_by_id(name).get_info().data_shape,
                                  read.get_output_element_type(0), name=before)
        parameter.output(0).set_names({before})
        # The caller supplies cache rows in the current beam order.
        for use in read.output(0).get_target_inputs():
            reorder = use.get_node()
            if (use.get_index() == 0 and reorder.get_type_name() == "Gather"
                    and reorder.input_value(1) == beam):
                reorder.output(0).replace(parameter.output(0))
            else:
                use.replace_source_output(parameter.output(0))
        value = write.input_value(0)
        value.set_names({after})
        result = ops.result(value, name=after)
        result.output(0).set_names({after})
        caches[int(layer), kind] = parameter, result

    if reads or not caches:
        raise ValueError("Expected paired decoder key/value cache variables in the OpenVINO graph")

    cross = {}
    for node in model.get_ops():
        if node.get_type_name() != "ScaledDotProductAttention":
            continue
        match = _CROSS_ATTENTION.search(node.get_friendly_name())
        if match is None:
            continue
        layer = int(match.group(1))
        for port, kind in ((1, "key"), (2, "value")):
            name = f"cross.{layer}.encoder.{kind}"
            value = node.input_value(port)
            parameter = ops.parameter(value.partial_shape, value.element_type, name=name)
            parameter.output(0).set_names({name})
            node.input(port).replace_source_output(parameter.output(0))
            value.set_names({name})
            result = ops.result(value, name=name)
            result.output(0).set_names({name})
            cross[layer, kind] = parameter, result
    if not cross or set(cross) != set(caches):
        raise ValueError("Expected self- and cross-attention key/value pairs for every Whisper decoder layer")

    encoder_results = encoder.get_results()
    encoded = encoder_results[0].input_value(0)
    # Cross projection subgraphs now belong to the encoder; their weights still
    # come from the original pruned decoder, including its compression scales.
    for use in hidden.get_target_inputs():
        use.replace_source_output(encoded)
    for key in sorted(caches):
        parameter, result = caches[key]
        parameters.append(parameter)
        results.append(result)
        cross_parameter, cross_result = cross[key]
        parameters.append(cross_parameter)
        encoder_results.append(cross_result)
    return (ov.Model(encoder_results, encoder.get_parameters(), "Whisper encoder"),
            ov.Model(results, parameters, "Whisper decoder"))
