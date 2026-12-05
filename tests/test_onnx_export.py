import importlib.util
from pathlib import Path

import numpy as np
import pytest

from whisper_realtime.onnx_export import (
    _graphs_to_cast,
    cast_graphs_to_fp16,
    drop_duplicate_node_names,
    export_model,
    main,
    optimum_dtype,
    optimum_export_args,
    repair_fp16_layernorm,
    run_optimum_export,
)
from whisper_realtime.onnx_models import default_export_dir, huggingface_repo, is_english_only


def test_checkpoint_names_map_onto_huggingface_and_the_export_directory(tmp_path):
    assert huggingface_repo("tiny.en") == "openai/whisper-tiny.en"
    assert huggingface_repo("whisper-small") == "openai/whisper-small"
    assert default_export_dir("openai/whisper-tiny.en", "fp16", tmp_path) == tmp_path / "tiny.en-fp16"
    assert is_english_only("models/onnx/tiny.en-fp32")
    assert not is_english_only("large-v3")
    with pytest.raises(ValueError, match="dtype"):
        default_export_dir("tiny.en", "int8", tmp_path)


def test_export_prepares_cuda_before_optimum_imports(monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(
        "whisper_realtime.cuda_runtime.prepare_cuda_runtime",
        lambda: order.append("cuda"),
    )

    def load_optimum():
        order.append("load")

        def optimum_main():
            order.append("optimum")

        return optimum_main

    monkeypatch.setattr("whisper_realtime.onnx_export._load_optimum_main", load_optimum)
    run_optimum_export(["export", "onnx"])
    assert order == ["cuda", "load", "optimum"]


def test_optimum_args_request_the_asr_graph(tmp_path):
    args = optimum_export_args("openai/whisper-tiny.en", tmp_path / "out", "fp16")
    assert args[:2] == ["export", "onnx"]
    assert args[args.index("--model") + 1] == "openai/whisper-tiny.en"
    assert args[args.index("--task") + 1] == "automatic-speech-recognition-with-past"
    assert "--no-post-process" in args
    assert args[args.index("--dtype") + 1] == "fp16"
    assert args[-1] == str(tmp_path / "out")
    assert optimum_dtype("fp16") == "fp32"
    assert optimum_dtype("fp32") == "fp32"


def test_export_invokes_optimum_saves_the_processor_and_checks_the_engine(tmp_path, monkeypatch):
    seen = {}

    def fake_optimum(arguments):
        seen["arguments"] = arguments
        destination = Path(arguments[-1])
        (destination / "encoder_model.onnx").write_bytes(b"onnx")

    def fake_processor(repo, destination):
        seen["processor"] = (repo, destination)

    def fake_verify(model_dir, *, model_name, dtype, device, num_threads):
        seen["verify"] = (model_dir, model_name, dtype, device, num_threads)
        return ""

    def fake_cast(directory):
        seen["cast"] = directory

    monkeypatch.setattr("whisper_realtime.onnx_export.run_optimum_export", fake_optimum)
    monkeypatch.setattr("whisper_realtime.onnx_export.save_processor", fake_processor)
    monkeypatch.setattr("whisper_realtime.onnx_export.verify_exported_model", fake_verify)
    monkeypatch.setattr("whisper_realtime.onnx_export.cast_graphs_to_fp16", fake_cast)
    destination = export_model(
        "base.en",
        dtype="fp16",
        output=tmp_path / "base.en-fp16",
        device="cuda",
        num_threads=4,
    )
    assert destination == tmp_path / "base.en-fp16"
    assert seen["arguments"] == optimum_export_args("openai/whisper-base.en", destination, "fp32")
    assert seen["cast"] == destination
    assert seen["processor"] == ("openai/whisper-base.en", destination)
    assert seen["verify"] == (destination, "base.en", "fp16", "cuda", 4)
    meta = (destination / "whisper_onnx.json").read_text(encoding="utf-8")
    assert '"model": "base.en"' in meta
    assert '"dtype": "fp16"' in meta


def test_export_can_skip_the_load_check(tmp_path, monkeypatch):
    def fake_optimum(arguments):
        Path(arguments[-1], "model.onnx").write_bytes(b"onnx")

    def fail_verify(*args, **kwargs):
        raise AssertionError("check should be skipped")

    monkeypatch.setattr("whisper_realtime.onnx_export.run_optimum_export", fake_optimum)
    monkeypatch.setattr("whisper_realtime.onnx_export.save_processor", lambda *args, **kwargs: None)
    monkeypatch.setattr("whisper_realtime.onnx_export.verify_exported_model", fail_verify)
    export_model("tiny.en", output=tmp_path / "out", check=False)


def test_export_refuses_to_overwrite_and_force_replaces(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    marker = output / "keep.onnx"
    marker.write_bytes(b"old")

    def fail_optimum(arguments):
        raise AssertionError("optimum should not run")

    monkeypatch.setattr("whisper_realtime.onnx_export.run_optimum_export", fail_optimum)
    with pytest.raises(FileExistsError, match="--force"):
        export_model("tiny.en", output=output, check=False)

    def fake_optimum(arguments):
        Path(arguments[-1], "model.onnx").write_bytes(b"onnx")

    monkeypatch.setattr("whisper_realtime.onnx_export.run_optimum_export", fake_optimum)
    monkeypatch.setattr("whisper_realtime.onnx_export.save_processor", lambda *args, **kwargs: None)
    export_model("tiny.en", output=output, force=True, check=False)
    assert not marker.exists()
    assert (output / "model.onnx").is_file()


def test_export_reports_a_missing_graph(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_realtime.onnx_export.run_optimum_export", lambda arguments: None)
    with pytest.raises(RuntimeError, match="onnx"):
        export_model("tiny.en", output=tmp_path / "out", check=False)


def test_export_cli_passes_the_model_version(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_export(model, **kwargs):
        seen["model"] = model
        seen["kwargs"] = kwargs
        return tmp_path / "tiny.en-fp16"

    monkeypatch.setattr("whisper_realtime.onnx_export.export_model", fake_export)
    assert main(["--model", "small.en", "--dtype", "fp16", "--device", "cuda", "--no-check", "--threads", "2"]) == 0
    assert seen["model"] == "small.en"
    assert seen["kwargs"]["dtype"] == "fp16"
    assert seen["kwargs"]["device"] == "cuda"
    assert seen["kwargs"]["check"] is False
    assert seen["kwargs"]["num_threads"] == 2
    assert "whisper-bench --engine onnx --model small.en --dtype fp16 --device cuda" in capsys.readouterr().out


def test_fp16_cast_includes_the_past_decoder(tmp_path):
    for name in (
        "encoder_model.onnx",
        "decoder_model.onnx",
        "decoder_with_past_model.onnx",
        "decoder_model_merged.onnx",
        "notes.onnx",
    ):
        (tmp_path / name).write_bytes(b"onnx")
    assert [path.name for path in _graphs_to_cast(tmp_path)] == [
        "encoder_model.onnx",
        "decoder_model.onnx",
        "decoder_with_past_model.onnx",
        "decoder_model_merged.onnx",
    ]


def test_fp16_cast_keeps_layer_norm_in_fp32_and_loads(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    scale = numpy_helper.from_array(np.ones((4,), dtype=np.float32), "scale")
    bias = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "bias")
    weight = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), "weight")
    graph = helper.make_graph(
        [
            helper.make_node("LayerNormalization", ["features", "scale", "bias"], ["normalized"], axis=-1),
            helper.make_node("MatMul", ["normalized", "weight"], ["logits"]),
        ],
        "whisper-fragment",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
        [scale, bias, weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = tmp_path / "decoder_model.onnx"
    onnx.save(model, path)

    cast_graphs_to_fp16(tmp_path)

    loaded = onnx.load(path, load_external_data=True)
    initializers = {tensor.name: tensor.data_type for tensor in loaded.graph.initializer}
    assert initializers["scale"] == TensorProto.FLOAT
    assert initializers["bias"] == TensorProto.FLOAT
    assert initializers["weight"] == TensorProto.FLOAT16
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"features": np.ones((1, 4), dtype=np.float32)})
    assert result[0].shape == (1, 4)


def test_repair_inserts_casts_around_a_blocked_layer_norm(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    scale = numpy_helper.from_array(np.ones((4,), dtype=np.float32), "scale")
    bias = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "bias")
    weight = numpy_helper.from_array(np.ones((4, 4), dtype=np.float16), "weight")
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["features"], ["features_fp16"], to=TensorProto.FLOAT16),
            helper.make_node(
                "LayerNormalization",
                ["features_fp16", "scale", "bias"],
                ["normalized"],
                axis=-1,
            ),
            helper.make_node("MatMul", ["normalized", "weight"], ["logits_fp16"]),
            helper.make_node("Cast", ["logits_fp16"], ["logits"], to=TensorProto.FLOAT),
        ],
        "broken-layernorm",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
        [scale, bias, weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    assert repair_fp16_layernorm(model) == 1
    path = tmp_path / "encoder_model.onnx"
    onnx.save(model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"features": np.ones((1, 4), dtype=np.float32)})
    assert result[0].shape == (1, 4)
    assert repair_fp16_layernorm(model) == 0


def test_duplicate_cast_names_are_removed(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["features"], ["hidden"], name="keep"),
            helper.make_node("Identity", ["features"], ["hidden"], name="keep"),
            helper.make_node("Identity", ["hidden"], ["logits"], name="out"),
        ],
        "duplicates",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    assert drop_duplicate_node_names(model) == 1
    assert [node.name for node in model.graph.node] == ["keep", "out"]
    path = tmp_path / "encoder_model.onnx"
    onnx.save(model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"features": np.ones((1, 4), dtype=np.float32)})
    assert result[0].shape == (1, 4)


def test_export_cli_rejects_zero_threads():
    with pytest.raises(SystemExit, match="threads"):
        main(["--threads", "0"])


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(_importable("optimum.onnxruntime"), reason="optimum-onnx is installed")
def test_missing_optimum_has_an_install_hint(tmp_path):
    with pytest.raises(ImportError, match="optimum-onnx"):
        run_optimum_export(optimum_export_args("openai/whisper-tiny.en", tmp_path, "fp32"))
