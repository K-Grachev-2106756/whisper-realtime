"""Translate the exported Whisper IR, including its quantizers and packed weights, to ONNX."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from whisper_realtime.openvino_compression import DECODER, ENCODER


_TYPES = {
    "boolean": TensorProto.BOOL, "f16": TensorProto.FLOAT16, "f32": TensorProto.FLOAT,
    "f64": TensorProto.DOUBLE, "bf16": TensorProto.BFLOAT16,
    "i4": TensorProto.INT4, "u4": TensorProto.UINT4, "i8": TensorProto.INT8, "u8": TensorProto.UINT8,
    "i16": TensorProto.INT16, "u16": TensorProto.UINT16, "i32": TensorProto.INT32, "i64": TensorProto.INT64,
}
_ELEMENTWISE = {
    "Add": "Add", "Subtract": "Sub", "Multiply": "Mul", "Divide": "Div", "Select": "Where",
    "LessEqual": "LessOrEqual", "Less": "Less", "Greater": "Greater", "Equal": "Equal",
}


def _type(port):
    kind = port.get_element_type().get_type_name()
    if kind not in _TYPES:
        raise ValueError(f"Unsupported Whisper IR tensor type {kind}")
    return _TYPES[kind]


def _info(port):
    dims = [d.get_length() if d.is_static else None for d in port.get_partial_shape()]
    return helper.make_tensor_value_info(port.get_any_name(), _type(port), dims)


def _constant(node, index):
    source = node.input_value(index).get_node()
    if source.get_type_name() != "Constant":
        raise ValueError(f"Expected a constant input {index} at {node.friendly_name}")
    return source.data


class _WhisperGraph:
    def __init__(self, data_file):
        self.data_file = data_file
        self.nodes = []
        self.initializers = []
        self.names = {}

    def emit(self, op, *inputs, **attributes):
        name = f"v{len(self.nodes)}"
        self.nodes.append(helper.make_node(op, inputs, [name], name=name, **attributes))
        return name

    def literal(self, value):
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def weight(self, node):
        # OpenVINO and ONNX both pack the first INT4/UINT4 element in the low nibble.
        # Stream big tensors directly so the protobuf stays small even past 2 GiB.
        name = f"c{len(self.initializers)}/{node.friendly_name}"
        tensor = TensorProto(name=name, data_type=_type(node.output(0)), dims=list(node.get_shape()))
        raw = memoryview(np.ascontiguousarray(node.data)).cast("B")
        if len(raw) >= 1024:
            offset = self.data_file.tell()
            self.data_file.write(raw)
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in (("location", Path(self.data_file.name).name), ("offset", str(offset)),
                               ("length", str(len(raw)))):
                tensor.external_data.add(key=key, value=value)
        else:
            tensor.raw_data = bytes(raw)
        self.initializers.append(tensor)
        return name

    def transpose_last_two(self, value, port):
        perm = list(range(len(port.get_partial_shape())))
        perm[-2], perm[-1] = perm[-1], perm[-2]
        return self.emit("Transpose", value, perm=perm)

    def attention(self, node, inputs):
        if node.get_attributes()["causal"]:
            raise ValueError(f"Expected Whisper's explicit causal mask at {node.friendly_name}")
        query, key, value = inputs[:3]
        key = self.transpose_last_two(key, node.input_value(1))
        depth = node.input_value(0).get_partial_shape()[-1].get_length()
        dtype = helper.tensor_dtype_to_np_dtype(_type(node.input_value(0)))
        scale = inputs[4] if len(inputs) > 4 else self.literal(np.array(depth ** -0.5, dtype))
        scores = self.emit("Mul", self.emit("MatMul", query, key), scale)
        if len(inputs) > 3:
            mask = inputs[3]
            if _type(node.input_value(3)) == TensorProto.BOOL:
                scores = self.emit("Where", mask, scores, self.literal(np.array(-np.inf, dtype)))
            else:
                scores = self.emit("Add", scores, mask)
        return self.emit("MatMul", self.emit("Softmax", scores, axis=-1), value)

    def fake_quantize(self, node, value):
        # The calibrated FFN uses scalar U8 ranges with an integer zero point.
        limits = [float(_constant(node, i).item()) for i in range(1, 5)]
        low, high, out_low, out_high = limits
        if node.get_attributes()["levels"] != 256 or (low, high) != (out_low, out_high) or low >= high:
            raise ValueError(f"Unsupported activation quantizer at {node.friendly_name}")
        step = np.float32((high - low) / 255)
        zero = -low / float(step)
        if not (0 <= round(zero) <= 255 and np.isclose(zero, round(zero), atol=1e-4, rtol=0)):
            raise ValueError(f"Expected a zero-aligned U8 range at {node.friendly_name}")
        scale, zp = self.literal(step), self.literal(np.uint8(round(zero)))
        return self.emit("DequantizeLinear", self.emit("QuantizeLinear", value, scale, zp), scale, zp)

    def lower(self, node, inputs):
        kind, attrs = node.get_type_name(), node.get_attributes()
        if kind in _ELEMENTWISE:
            return self.emit(_ELEMENTWISE[kind], *inputs)
        if kind == "Convert":
            dtype = _type(node.output(0))
            source_type = _type(node.input_value(0))
            if source_type in (TensorProto.INT4, TensorProto.UINT4) and dtype in (
                    TensorProto.FLOAT16, TensorProto.FLOAT):
                # Dequantizing at unit scale converts packed nibbles exactly, including
                # on CPU runtimes that support INT4 DequantizeLinear before INT4 Cast.
                unit = np.array(1, dtype=helper.tensor_dtype_to_np_dtype(dtype))
                zero = f"c{len(self.initializers)}"
                self.initializers.append(TensorProto(name=zero, data_type=source_type, dims=[], raw_data=b"\0"))
                return self.emit("DequantizeLinear", inputs[0], self.literal(unit), zero)
            return self.emit("Cast", *inputs, to=dtype)
        if kind == "Convolution" and attrs["auto_pad"] == "explicit":
            return self.emit("Conv", *inputs, pads=attrs["pads_begin"] + attrs["pads_end"],
                             strides=attrs["strides"], dilations=attrs["dilations"])
        if kind == "MVN" and attrs["normalize_variance"] and attrs["eps_mode"].upper() == "INSIDE_SQRT":
            shape = node.input_value(0).get_partial_shape()
            axis = _constant(node, 1).tolist()
            if axis in ([-1], [len(shape) - 1]):
                dtype = helper.tensor_dtype_to_np_dtype(_type(node.input_value(0)))
                scale = self.literal(np.ones(shape[-1].get_length(), dtype))
                return self.emit("LayerNormalization", inputs[0], scale, axis=-1, epsilon=attrs["eps"])
        if kind == "Gelu":
            mode = {"ERF": "none", "TANH": "tanh"}[attrs["approximation_mode"].upper()]
            return self.emit("Gelu", *inputs, approximate=mode)
        if kind == "ScaledDotProductAttention":
            return self.attention(node, inputs)
        if kind == "FakeQuantize":
            return self.fake_quantize(node, inputs[0])
        if kind == "MatMul":
            for i, flag in enumerate(("transpose_a", "transpose_b")):
                if attrs[flag] and len(node.input_value(i).get_partial_shape()) > 1:
                    inputs[i] = self.transpose_last_two(inputs[i], node.input_value(i))
            return self.emit("MatMul", *inputs)
        if kind == "Transpose":
            return self.emit("Transpose", inputs[0], perm=_constant(node, 1).tolist())
        if kind == "Gather" and not attrs["batch_dims"]:
            return self.emit("Gather", *inputs[:2], axis=int(_constant(node, 2).item()))
        if kind == "Concat":
            return self.emit("Concat", *inputs, axis=attrs["axis"])
        if kind == "ShapeOf":
            shape = self.emit("Shape", *inputs)
            dtype = _type(node.output(0))
            return shape if dtype == TensorProto.INT64 else self.emit("Cast", shape, to=dtype)
        if kind == "Range":
            dtype = _type(node.output(0))
            values = [value if _type(node.input_value(i)) == dtype else self.emit("Cast", value, to=dtype)
                      for i, value in enumerate(inputs)]
            return self.emit("Range", *values)
        if kind in ("Squeeze", "Unsqueeze", "Reshape", "Tile", "Broadcast"):
            if len(inputs) >= 2 and _type(node.input_value(1)) != TensorProto.INT64:
                inputs[1] = self.emit("Cast", inputs[1], to=TensorProto.INT64)
            if kind in ("Squeeze", "Unsqueeze") and len(inputs) == 2 and len(node.input_value(1).get_partial_shape()) == 0:
                # OV accepts a scalar axis. ONNX requires a one-dimensional list.
                inputs[1] = self.emit("Reshape", inputs[1], self.literal(np.array([1], dtype=np.int64)))
            if kind == "Broadcast" and attrs["mode"] in ("numpy", "bidirectional"):
                return self.emit("Expand", *inputs)
            if kind == "Reshape":
                return self.emit("Reshape", *inputs, allowzero=int(not attrs["special_zero"]))
            if kind in ("Squeeze", "Unsqueeze", "Tile"):
                return self.emit(kind, *inputs)
        raise ValueError(f"Unsupported Whisper IR operation {kind} at {node.friendly_name}")

    def build(self, model, name):
        for node in model.get_ordered_ops():
            kind = node.get_type_name()
            if kind == "Result":
                continue
            if kind == "Parameter":
                value = node.output(0).get_any_name()
            elif kind == "Constant":
                value = self.weight(node)
            else:
                inputs = [self.names[port.get_node().get_instance_id()] for port in node.input_values()]
                value = self.lower(node, inputs)
            self.names[node.get_instance_id()] = value
        for result, port in zip(model.get_results(), model.outputs):
            value = self.names[result.input_value(0).get_node().get_instance_id()]
            self.nodes.append(helper.make_node("Identity", [value], [port.get_any_name()]))
        used = {value for node in self.nodes for value in node.input}
        return helper.make_graph(self.nodes, name, [_info(p) for p in model.inputs], [_info(p) for p in model.outputs],
                                 initializer=[tensor for tensor in self.initializers if tensor.name in used])


def _save_graph(model, path):
    with path.with_suffix(".onnx.data").open("wb") as data:
        graph = _WhisperGraph(data).build(model, path.stem)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
                              producer_name="whisper-realtime")
    onnx.save_model(proto, str(path))
    onnx.checker.check_model(str(path))


def convert_ir_to_onnx(source: Path, destination: Path) -> None:
    """Export both graphs from a Whisper IR directory with the actual saved weights."""
    import openvino as ov
    from whisper_realtime.onnx_decoder import prepare_encoder_decoder

    core = ov.Core()
    encoder, decoder = prepare_encoder_decoder(core.read_model(source / ENCODER), core.read_model(source / DECODER))
    _save_graph(encoder, destination / "encoder_model.onnx")
    _save_graph(decoder, destination / "decoder_model.onnx")
