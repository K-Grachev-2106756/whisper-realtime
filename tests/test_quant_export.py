import json
from pathlib import Path

import numpy as np
import pytest

from whisper_realtime.data.samples import Utterance
from whisper_realtime.quant_export import export_model, main
from whisper_realtime.quant_models import (
    default_export_dir,
    read_export_meta,
)
from whisper_realtime.static_quant import weights_path


def test_default_directory_uses_the_scheme(tmp_path):
    assert default_export_dir("openai/whisper-tiny.en", "static-int8", tmp_path) == (
        tmp_path / "tiny.en-static-int8"
    )
    with pytest.raises(ValueError, match="quantization"):
        default_export_dir("tiny.en", "dynamic-int8", tmp_path)


def test_export_calibrates_the_given_utterances_and_writes_meta(tmp_path, monkeypatch):
    seen = {}

    def fake_load(model, download_root=None):
        seen["model"] = model
        seen["download_root"] = download_root
        return object()

    def fake_calibrate(model, scheme, utterances, options, weights_file):
        seen["scheme"] = scheme
        seen["ids"] = [item.id for item in utterances]
        seen["options"] = options
        weights_file.write_bytes(b"weights")
        return 6

    def fake_verify(model_dir, *, model_name, scheme, num_threads):
        seen["verify"] = (model_dir, model_name, scheme, num_threads)
        return ""

    monkeypatch.setattr("whisper_realtime.quant_export.load_fp32_whisper", fake_load)
    monkeypatch.setattr("whisper_realtime.quant_export.calibrate_and_save", fake_calibrate)
    monkeypatch.setattr("whisper_realtime.quant_export.verify_exported_model", fake_verify)
    utterances = [
        Utterance("utt-a", np.zeros(16, dtype=np.float32), 16_000, "a"),
        Utterance("utt-b", np.zeros(16, dtype=np.float32), 16_000, "b"),
    ]
    destination = export_model(
        "base.en",
        quantization="encoder-static-int8",
        utterances=utterances,
        calibration={"subset": "clean", "split": "validation", "limit": 2},
        output=tmp_path / "out",
        num_threads=4,
        download_root="/cache",
        language="en",
    )
    assert destination == tmp_path / "out"
    assert seen["model"] == "base.en"
    assert seen["download_root"] == "/cache"
    assert seen["scheme"] == "encoder-static-int8"
    assert seen["ids"] == ["utt-a", "utt-b"]
    assert seen["options"]["num_threads"] == 4
    assert seen["options"]["language"] == "en"
    assert seen["verify"] == (destination, "base.en", "encoder-static-int8", 4)
    meta = read_export_meta(destination)
    assert meta["model"] == "base.en"
    assert meta["quantization"] == "encoder-static-int8"
    assert meta["quantized_linear_layers"] == 6
    assert meta["calibration"]["split"] == "validation"
    assert meta["calibration"]["utterances"] == 2
    assert weights_path(destination).is_file()


def test_export_can_skip_the_load_check(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_realtime.quant_export.load_fp32_whisper", lambda *args, **kwargs: object())

    def fake_calibrate(model, scheme, utterances, options, weights_file):
        weights_file.write_bytes(b"weights")
        return 1

    def fail_verify(*args, **kwargs):
        raise AssertionError("check should be skipped")

    monkeypatch.setattr("whisper_realtime.quant_export.calibrate_and_save", fake_calibrate)
    monkeypatch.setattr("whisper_realtime.quant_export.verify_exported_model", fail_verify)
    utterances = [Utterance("a", np.zeros(8, dtype=np.float32), 16_000, "")]
    export_model("tiny.en", utterances=utterances, calibration={"split": "validation"}, output=tmp_path / "out", check=False)


def test_export_refuses_empty_audio_and_an_existing_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "whisper_realtime.quant_export.load_fp32_whisper",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("load should not run")),
    )
    empty = [Utterance("a", np.zeros(0, dtype=np.float32), 16_000, "")]
    with pytest.raises(ValueError, match="non-empty"):
        export_model("tiny.en", utterances=empty, calibration={}, output=tmp_path / "out", check=False)

    output = tmp_path / "kept"
    output.mkdir()
    (output / "keep.txt").write_text("old", encoding="utf-8")
    utterances = [Utterance("a", np.zeros(4, dtype=np.float32), 16_000, "")]
    with pytest.raises(FileExistsError, match="--force"):
        export_model("tiny.en", utterances=utterances, calibration={}, output=output, check=False)


def test_export_cli_passes_the_calibration_split(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_export(model, **kwargs):
        seen["model"] = model
        seen["kwargs"] = kwargs
        return tmp_path / "tiny.en-static-int8"

    monkeypatch.setattr("whisper_realtime.quant_export.export_model", fake_export)
    monkeypatch.setattr(
        "whisper_realtime.quant_export._load_calibration",
        lambda args: (
            [Utterance("a", np.zeros(4, dtype=np.float32), 16_000, "")],
            {"subset": "other", "split": "validation", "limit": 5},
        ),
    )
    assert main(
        [
            "--model",
            "small.en",
            "--quantization",
            "static-int8",
            "--subset",
            "other",
            "--split",
            "validation",
            "--limit",
            "5",
            "--no-check",
            "--threads",
            "2",
        ]
    ) == 0
    assert seen["model"] == "small.en"
    assert seen["kwargs"]["quantization"] == "static-int8"
    assert seen["kwargs"]["calibration"]["split"] == "validation"
    assert seen["kwargs"]["calibration"]["subset"] == "other"
    assert seen["kwargs"]["check"] is False
    assert seen["kwargs"]["num_threads"] == 2
    text = capsys.readouterr().out
    assert "whisper-bench --engine quantization --model small.en --quantization static-int8" in text


def test_export_cli_rejects_zero_threads():
    with pytest.raises(SystemExit, match="threads"):
        main(["--threads", "0"])


def test_saved_meta_is_json(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_realtime.quant_export.load_fp32_whisper", lambda *args, **kwargs: object())

    def fake_calibrate(model, scheme, utterances, options, weights_file):
        weights_file.write_bytes(b"weights")
        return 2

    monkeypatch.setattr("whisper_realtime.quant_export.calibrate_and_save", fake_calibrate)
    monkeypatch.setattr("whisper_realtime.quant_export.verify_exported_model", lambda *args, **kwargs: "")
    destination = export_model(
        "tiny.en",
        utterances=[Utterance("a", np.ones(4, dtype=np.float32), 16_000, "hi")],
        calibration={"subset": "clean", "split": "validation"},
        output=tmp_path / "tiny.en-static-int8",
        beam_size=None,
    )
    payload = json.loads((destination / "whisper_quant.json").read_text(encoding="utf-8"))
    assert payload["calibration"]["beam_size"] is None
    assert payload["calibration"]["split"] == "validation"
    assert Path(destination).is_dir()


@pytest.mark.skipif(
    not Path.home().joinpath(".cache/whisper/tiny.en.pt").is_file(),
    reason="tiny.en checkpoint is not cached",
)
def test_tiny_en_calibration_roundtrip(tmp_path):
    audio = np.linspace(-0.2, 0.2, 16_000, dtype=np.float32)
    destination = export_model(
        "tiny.en",
        utterances=[Utterance("calib", audio, 16_000, "")],
        calibration={"subset": "clean", "split": "validation", "limit": 1},
        output=tmp_path / "tiny.en-static-int8",
        check=True,
        num_threads=1,
    )
    meta = read_export_meta(destination)
    assert meta["quantization"] == "static-int8"
    assert meta["quantized_linear_layers"] > 0
    assert meta["calibration"]["split"] == "validation"
    assert meta["calibration"]["utterances"] == 1
