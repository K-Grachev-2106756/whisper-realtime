import importlib.util
from pathlib import Path

import pytest

from whisper_realtime.openvino_export import (
    export_model,
    main,
    optimum_export_args,
    run_optimum_export,
)
from whisper_realtime.openvino_models import (
    default_export_dir,
    huggingface_repo,
    is_english_only,
)


def test_checkpoint_names_map_onto_huggingface_and_the_export_directory(tmp_path):
    assert huggingface_repo("tiny.en") == "openai/whisper-tiny.en"
    assert huggingface_repo("whisper-small") == "openai/whisper-small"
    assert huggingface_repo("openai/whisper-base") == "openai/whisper-base"
    assert default_export_dir("openai/whisper-tiny.en", "fp16", tmp_path) == tmp_path / "tiny.en-fp16"
    assert is_english_only("models/openvino/tiny.en-int8")
    assert not is_english_only("large-v3")
    with pytest.raises(ValueError, match="weight_format"):
        default_export_dir("tiny.en", "bf16", tmp_path)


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

    monkeypatch.setattr("whisper_realtime.openvino_export._load_optimum_main", load_optimum)
    run_optimum_export(["export", "openvino"])
    assert order == ["cuda", "load", "optimum"]


def test_optimum_args_request_weight_compression(tmp_path):
    args = optimum_export_args("openai/whisper-tiny.en", tmp_path / "out", "int8")
    assert args[:2] == ["export", "openvino"]
    assert args[args.index("--model") + 1] == "openai/whisper-tiny.en"
    assert args[args.index("--weight-format") + 1] == "int8"
    assert args[-1] == str(tmp_path / "out")


def test_export_invokes_optimum_and_checks_the_engine(tmp_path, monkeypatch):
    seen = {}

    def fake_optimum(arguments):
        seen["arguments"] = arguments
        destination = Path(arguments[-1])
        (destination / "openvino_encoder_model.xml").write_text("<net/>", encoding="utf-8")

    def fake_verify(model_dir, *, model_name, device, num_threads):
        seen["verify"] = (model_dir, model_name, device, num_threads)
        return ""

    monkeypatch.setattr("whisper_realtime.openvino_export.run_optimum_export", fake_optimum)
    monkeypatch.setattr("whisper_realtime.openvino_export.verify_exported_model", fake_verify)
    destination = export_model(
        "base.en",
        weight_format="int8",
        output=tmp_path / "base.en-int8",
        device="cpu",
        num_threads=4,
    )
    assert destination == tmp_path / "base.en-int8"
    assert seen["arguments"] == optimum_export_args(
        "openai/whisper-base.en", destination, "int8"
    )
    assert seen["verify"] == (destination, "base.en", "cpu", 4)
    meta = (destination / "whisper_openvino.json").read_text(encoding="utf-8")
    assert '"model": "base.en"' in meta
    assert '"weight_format": "int8"' in meta


def test_export_can_skip_the_compile_check(tmp_path, monkeypatch):
    def fake_optimum(arguments):
        Path(arguments[-1], "openvino_model.xml").write_text("<net/>", encoding="utf-8")

    def fail_verify(*args, **kwargs):
        raise AssertionError("check should be skipped")

    monkeypatch.setattr("whisper_realtime.openvino_export.run_optimum_export", fake_optimum)
    monkeypatch.setattr("whisper_realtime.openvino_export.verify_exported_model", fail_verify)
    export_model("tiny.en", output=tmp_path / "out", check=False)


def test_export_refuses_to_overwrite_and_force_replaces(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    marker = output / "keep.xml"
    marker.write_text("old", encoding="utf-8")

    def fail_optimum(arguments):
        raise AssertionError("optimum should not run")

    monkeypatch.setattr("whisper_realtime.openvino_export.run_optimum_export", fail_optimum)
    with pytest.raises(FileExistsError, match="--force"):
        export_model("tiny.en", output=output, check=False)

    def fake_optimum(arguments):
        Path(arguments[-1], "openvino_model.xml").write_text("<net/>", encoding="utf-8")

    monkeypatch.setattr("whisper_realtime.openvino_export.run_optimum_export", fake_optimum)
    export_model("tiny.en", output=output, force=True, check=False)
    assert not marker.exists()
    assert (output / "openvino_model.xml").is_file()


def test_export_reports_a_missing_ir(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_realtime.openvino_export.run_optimum_export", lambda arguments: None)
    with pytest.raises(RuntimeError, match="xml"):
        export_model("tiny.en", output=tmp_path / "out", check=False)


def test_export_cli_passes_the_model_version(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_export(model, **kwargs):
        seen["model"] = model
        seen["kwargs"] = kwargs
        return tmp_path / "tiny.en-fp16"

    monkeypatch.setattr("whisper_realtime.openvino_export.export_model", fake_export)
    assert main(["--model", "small.en", "--weight-format", "fp16", "--no-check", "--threads", "2"]) == 0
    assert seen["model"] == "small.en"
    assert seen["kwargs"]["weight_format"] == "fp16"
    assert seen["kwargs"]["check"] is False
    assert seen["kwargs"]["num_threads"] == 2
    assert "whisper-bench --engine openvino --model small.en --weight-format fp16" in capsys.readouterr().out


def test_export_cli_rejects_zero_threads():
    with pytest.raises(SystemExit, match="threads"):
        main(["--threads", "0"])


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(_importable("optimum.intel"), reason="optimum-intel is installed")
def test_missing_optimum_has_an_install_hint(tmp_path):
    with pytest.raises(ImportError, match="optimum-intel"):
        run_optimum_export(optimum_export_args("openai/whisper-tiny.en", tmp_path, "int8"))
