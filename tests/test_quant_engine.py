import numpy as np
import pytest

from whisper_realtime.engines import available_engines, create_engine
from whisper_realtime.engines.quant_whisper import QuantizationWhisperEngine
from whisper_realtime.quant_models import write_export_meta


class FakeModel:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        self.calls += 1
        self.audio = audio
        self.kwargs = kwargs
        return {"text": " Hello there "}


def test_quantization_engine_is_registered():
    assert "quantization" in available_engines()
    engine = create_engine("quantization", model_name="tiny.en", model=FakeModel())
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "Hello there"


def test_transcribe_uses_the_saved_model_and_reports_calibration(tmp_path):
    folder = tmp_path / "tiny.en-static-int8"
    folder.mkdir()
    write_export_meta(
        folder,
        "tiny.en",
        "static-int8",
        layers=64,
        calibration={"subset": "clean", "split": "validation", "utterances": 20},
    )
    model = FakeModel()
    engine = QuantizationWhisperEngine(model_name="tiny.en", model_dir=folder, model=model)
    assert engine.transcribe(np.zeros(160, dtype=np.float32), 16_000) == "Hello there"
    assert engine.name == "quantization-tiny.en-static-int8-cpu"
    assert model.kwargs["fp16"] is False
    assert model.kwargs["language"] == "en"
    assert model.kwargs["temperature"] == 0.0
    details = engine.describe()
    assert details["kind"] == "quantization"
    assert details["calibration"]["split"] == "validation"
    assert details["exported_model"] == "tiny.en"
    assert details["quantized_linear_layers"] == 64
    assert model.calls == 1


def test_loaded_layer_count_replaces_the_meta_count(tmp_path, monkeypatch):
    folder = tmp_path / "weights"
    folder.mkdir()
    write_export_meta(
        folder,
        "base.en",
        "encoder-static-int8",
        layers=10,
        calibration={"split": "validation"},
    )

    def fake_load(model_name, scheme, model_dir, download_root, device="cpu"):
        assert model_name == "base.en"
        assert scheme == "encoder-static-int8"
        assert model_dir == folder
        assert device == "cpu"
        return FakeModel(), 7

    monkeypatch.setattr(
        "whisper_realtime.engines.quant_whisper.load_quantized_whisper",
        fake_load,
    )
    engine = QuantizationWhisperEngine(
        model_name="base.en",
        model_dir=folder,
        quantization="encoder-static-int8",
        num_threads=3,
    )
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "Hello there"
    assert engine.describe()["quantized_linear_layers"] == 7
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "Hello there"
    assert engine._model.calls == 2


def test_missing_directory_names_the_export_command(tmp_path):
    engine = QuantizationWhisperEngine(model_name="tiny.en", models_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="whisper-quant-export"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)


def test_engine_accepts_cuda_and_rejects_an_unknown_scheme():
    engine = QuantizationWhisperEngine(model_name="tiny.en", device="cuda", model=FakeModel(), fp16=True)
    assert engine.name == "quantization-tiny.en-static-int8-cuda"
    assert engine.fp16 is True
    with pytest.raises(ValueError, match="quantization"):
        QuantizationWhisperEngine(model_name="tiny.en", quantization="dynamic-int8")
    with pytest.raises(ValueError, match="cuda"):
        QuantizationWhisperEngine(model_name="tiny.en", device="cpu", fp16=True)


def test_empty_audio_does_not_load_weights(monkeypatch):
    def fail_load(*args, **kwargs):
        raise AssertionError("weights should stay on disk")

    monkeypatch.setattr(
        "whisper_realtime.engines.quant_whisper.load_quantized_whisper",
        fail_load,
    )
    engine = QuantizationWhisperEngine(model_name="tiny.en")
    assert engine.transcribe(np.zeros(0, dtype=np.float32), 16_000) == ""
