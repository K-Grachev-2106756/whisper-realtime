import importlib.util

import numpy as np
import pytest

from whisper_realtime.engines import available_engines, create_engine, register_engine
from whisper_realtime.engines.openai_whisper import OpenAIWhisperEngine


class FakeModel:
    def __init__(self):
        self.kwargs = None
        self.audio = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        self.audio = audio
        return {"text": " Hello there "}


def test_injected_model_keeps_the_cpu_benchmark_defaults():
    model = FakeModel()
    engine = OpenAIWhisperEngine(model=model, model_name="tiny.en")
    audio = np.zeros(160, dtype=np.float32)
    assert engine.transcribe(audio, 16_000) == "Hello there"
    assert engine.name == "whisper-tiny.en-cpu"
    assert model.kwargs["fp16"] is False
    assert model.kwargs["language"] == "en"
    assert model.kwargs["temperature"] == 0.0
    assert model.kwargs["condition_on_previous_text"] is False
    assert model.kwargs["task"] == "transcribe"
    assert "beam_size" not in model.kwargs
    assert model.audio.dtype == np.float32
    assert engine.describe()["model"] == "tiny.en"


def test_transcribe_options_override_defaults():
    model = FakeModel()
    engine = OpenAIWhisperEngine(
        model=model,
        model_name="tiny.en-int8",
        beam_size=5,
        transcribe_options={"temperature": 0.2, "initial_prompt": "LibriSpeech"},
    )
    engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)
    assert model.kwargs["temperature"] == 0.2
    assert model.kwargs["beam_size"] == 5
    assert model.kwargs["initial_prompt"] == "LibriSpeech"


def test_cpu_transcribe_does_not_probe_cuda(monkeypatch):
    import sys
    import types

    calls: list[str] = []

    def boom():
        calls.append("probe")
        raise AssertionError("cuda probe")

    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=boom)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    engine = OpenAIWhisperEngine(model=FakeModel(), model_name="tiny.en", device="cpu")
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "Hello there"
    assert calls == []
    assert torch_mod.cuda.is_available is boom


def test_engine_rejects_the_wrong_sample_rate_and_shape():
    engine = OpenAIWhisperEngine(model=FakeModel(), model_name="tiny.en")
    with pytest.raises(ValueError, match="16000"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 8_000)
    with pytest.raises(ValueError, match="mono"):
        engine.transcribe(np.zeros((2, 8), dtype=np.float32), 16_000)


def test_empty_audio_does_not_call_the_model():
    class Boom:
        def transcribe(self, audio, **kwargs):
            raise AssertionError("model should not be called")

    engine = OpenAIWhisperEngine(model=Boom(), model_name="tiny.en")
    assert engine.transcribe(np.zeros(0, dtype=np.float32), 16_000) == ""


@pytest.mark.skipif(
    importlib.util.find_spec("whisper") is not None,
    reason="openai-whisper is installed and would load a checkpoint",
)
def test_missing_whisper_package_has_an_install_hint():
    engine = OpenAIWhisperEngine(model_name="tiny.en")
    with pytest.raises(ImportError, match="openai-whisper"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)


def test_whisper_engine_is_registered():
    assert "whisper" in available_engines()


def test_unknown_engine_names_the_known_ones():
    with pytest.raises(KeyError, match="unknown engine"):
        create_engine("does-not-exist")


def test_custom_engine_can_be_registered():
    name = "echo-contract"

    class Echo:
        def __init__(self):
            self.name = name

        def transcribe(self, samples, sample_rate):
            return "echo"

    if name not in available_engines():
        register_engine(name)(Echo)
    assert create_engine(name).transcribe(np.zeros(4, dtype=np.float32), 16_000) == "echo"


def test_duplicate_registration_is_rejected():
    name = "dup-engine"

    class Echo:
        def __init__(self):
            self.name = name

        def transcribe(self, samples, sample_rate):
            return ""

    if name not in available_engines():
        register_engine(name)(Echo)
    with pytest.raises(ValueError, match="already registered"):
        register_engine(name)(Echo)


def test_cuda_device_prepares_the_runtime_before_transcribe(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        "whisper_realtime.engines.openai_whisper.prepare_cuda_runtime",
        lambda: calls.append("prep"),
    )
    engine = OpenAIWhisperEngine(model=FakeModel(), model_name="tiny.en", device="cuda")
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "Hello there"
    assert calls == ["prep"]
