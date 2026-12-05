import importlib.util

import numpy as np
import pytest

from whisper_realtime.engines import available_engines, create_engine
from whisper_realtime.engines.onnx_whisper import (
    OnnxWhisperEngine,
    inference_session_options,
    load_onnx_model,
    mel_features,
    onnx_generation_options,
    onnx_provider,
    place_on_provider,
    provider_options_for,
    require_provider,
    transcript_text,
)
from whisper_realtime.onnx_models import resolve_model_dir, write_export_meta


class FakeModel:
    def __init__(self, tokens):
        self.tokens = tokens
        self.inputs = None
        self.kwargs = None

    def generate(self, input_features=None, **kwargs):
        self.inputs = input_features
        self.kwargs = kwargs
        return self.tokens


class FakeExtractor:
    def __init__(self):
        self.audio = None
        self.sampling_rate = None
        self.return_tensors = None

    def __call__(self, audio, sampling_rate=None, return_tensors=None, **kwargs):
        self.audio = audio
        self.sampling_rate = sampling_rate
        self.return_tensors = return_tensors
        self.kwargs = kwargs
        features = {"input_features": "mel"}
        if kwargs.get("return_attention_mask"):
            features["attention_mask"] = "mask"
        return type("Features", (), features)()


class FakeTokenizer:
    def __init__(self, text):
        self.text = text
        self.sequences = None
        self.skip_special_tokens = None

    def batch_decode(self, sequences, skip_special_tokens=False):
        self.sequences = sequences
        self.skip_special_tokens = skip_special_tokens
        return [self.text]


def _engine(tokens, text="ok", **kwargs):
    tokenizer = FakeTokenizer(text)
    processor = type("Processor", (), {"feature_extractor": FakeExtractor(), "tokenizer": tokenizer})()
    model = FakeModel(tokens)
    engine = OnnxWhisperEngine(model=model, processor=processor, **kwargs)
    return engine, model, processor


def test_onnx_engine_is_registered():
    assert "onnx" in available_engines()
    engine, _, _ = _engine([[1, 2]])
    assert create_engine("onnx", model_name="tiny.en", model=engine._model, processor=engine._processor)
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "ok"


def test_transcribe_uses_greedy_decoding_for_english_checkpoints(tmp_path):
    engine, model, processor = _engine(
        [[7, 8]],
        text=" Hello there ",
        model_name="tiny.en",
        models_root=tmp_path,
    )
    audio = np.zeros(160, dtype=np.float32)
    assert engine.transcribe(audio, 16_000) == "Hello there"
    assert engine.name == "onnx-tiny.en-fp32-cpu"
    assert model.inputs == "mel"
    assert processor.feature_extractor.audio.dtype == np.float32
    assert processor.feature_extractor.sampling_rate == 16_000
    assert processor.feature_extractor.return_tensors == "pt"
    assert processor.tokenizer.skip_special_tokens is True
    assert model.kwargs["num_beams"] == 1
    assert model.kwargs["do_sample"] is False
    assert model.kwargs["return_timestamps"] is False
    assert "condition_on_prev_tokens" not in model.kwargs
    assert processor.feature_extractor.kwargs["truncation"] is True
    assert "language" not in model.kwargs
    assert "task" not in model.kwargs
    assert "temperature" not in model.kwargs
    assert engine.describe()["kind"] == "onnx"
    assert engine.describe()["provider"] == "CPUExecutionProvider"
    assert engine.describe()["english_only"] is True


def test_multilingual_checkpoint_receives_language_task_and_sampling(tmp_path):
    engine, model, _ = _engine(
        [[1]],
        text="best",
        model_name="base",
        models_root=tmp_path,
        beam_size=4,
        temperature=0.2,
        num_threads=2,
        condition_on_previous_text=True,
    )
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "best"
    assert model.kwargs["language"] == "en"
    assert model.kwargs["task"] == "transcribe"
    assert model.kwargs["num_beams"] == 4
    assert model.kwargs["do_sample"] is True
    assert model.kwargs["temperature"] == 0.2
    assert "condition_on_prev_tokens" not in model.kwargs


def test_export_meta_decides_whether_the_graph_is_english_only(tmp_path):
    folder = tmp_path / "renamed"
    folder.mkdir()
    write_export_meta(folder, "tiny.en", "fp16", "openai/whisper-tiny.en")
    engine, model, _ = _engine(
        [[1]],
        text="",
        model_name="renamed",
        model_dir=folder,
        dtype="fp16",
    )
    engine.transcribe(np.zeros(8, dtype=np.float32), 16_000)
    assert "language" not in model.kwargs
    assert engine.describe()["exported_model"] == "tiny.en"
    assert engine.describe()["exported_dtype"] == "fp16"


def test_generate_output_sequences_are_decoded():
    class Tokens:
        sequences = [[3]]

    engine, _, processor = _engine(Tokens(), text=" fallback ")
    assert engine.transcribe(np.zeros(4, dtype=np.float32), 16_000) == "fallback"
    assert processor.tokenizer.sequences is Tokens.sequences
    assert transcript_text(Tokens(), processor.tokenizer) == "fallback"


def test_mel_features_accept_a_bare_tensor():
    seen = {}

    def extractor(audio, **kwargs):
        seen.update(kwargs)
        return "bare"

    assert mel_features(extractor, np.zeros(4, dtype=np.float32), long_form=False) == "bare"
    assert seen["truncation"] is True
    assert seen["return_tensors"] == "pt"


def test_long_audio_keeps_the_tail_and_requests_timestamps():
    engine, model, processor = _engine([[1]], text="long", condition_on_previous_text=True)
    audio = np.zeros(30 * 16_000 + 16, dtype=np.float32)
    assert engine.transcribe(audio, 16_000) == "long"
    assert processor.feature_extractor.kwargs["truncation"] is False
    assert processor.feature_extractor.kwargs["return_attention_mask"] is True
    assert model.kwargs["return_timestamps"] is True
    assert model.kwargs["condition_on_prev_tokens"] is True
    assert model.kwargs["attention_mask"] == "mask"


def test_empty_audio_does_not_call_the_model():
    engine, model, processor = _engine([[1]], text="nope")
    assert engine.transcribe(np.zeros(0, dtype=np.float32), 16_000) == ""
    assert model.inputs is None
    assert processor.feature_extractor.audio is None


def test_engine_rejects_the_wrong_sample_rate_shape_and_device():
    engine, _, _ = _engine([[1]])
    with pytest.raises(ValueError, match="16000"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 8_000)
    with pytest.raises(ValueError, match="mono"):
        engine.transcribe(np.zeros((2, 8), dtype=np.float32), 16_000)
    with pytest.raises(ValueError, match="device"):
        OnnxWhisperEngine(model_name="tiny.en", device="gpu")
    with pytest.raises(ValueError, match="index"):
        OnnxWhisperEngine(model_name="tiny.en", device="cuda:-1")


def test_cuda_features_are_moved_before_generate():
    class Mel:
        def to(self, device):
            self.device = device
            return self

    mel = Mel()
    mask = Mel()

    class Extractor(FakeExtractor):
        def __call__(self, audio, sampling_rate=None, return_tensors=None, **kwargs):
            features = {"input_features": mel}
            if kwargs.get("return_attention_mask"):
                features["attention_mask"] = mask
            return type("Features", (), features)()

    processor = type("Processor", (), {"feature_extractor": Extractor(), "tokenizer": FakeTokenizer("ok")})()
    model = FakeModel([[1]])
    engine = OnnxWhisperEngine(model=model, processor=processor, device="cuda:1", model_name="tiny.en")
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "ok"
    assert model.inputs is mel
    assert str(mel.device) == "cuda:1"

    long_audio = np.zeros(30 * 16_000 + 1, dtype=np.float32)
    engine.transcribe(long_audio, 16_000)
    assert model.kwargs["attention_mask"] is mask
    assert str(mask.device) == "cuda:1"


def test_device_provider_and_thread_options(monkeypatch):
    assert onnx_provider("cpu") == "CPUExecutionProvider"
    assert onnx_provider("cuda") == "CUDAExecutionProvider"
    assert onnx_provider("CUDA:1") == "CUDAExecutionProvider"
    assert provider_options_for("cpu") is None
    assert provider_options_for("cuda:1") == {"device_id": 1}
    assert inference_session_options(None) is None

    created = {}

    class FakeOptions:
        intra_op_num_threads = None
        inter_op_num_threads = None

    class FakeOrt:
        def SessionOptions(self):
            options = FakeOptions()
            created["options"] = options
            return options

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", FakeOrt())
    options = inference_session_options(4)
    assert options is created["options"]
    assert options.intra_op_num_threads == 4
    assert options.inter_op_num_threads == 1


def test_missing_provider_names_the_gpu_install(monkeypatch):
    monkeypatch.setattr(
        "whisper_realtime.engines.onnx_whisper.available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        require_provider("CUDAExecutionProvider")


def test_the_past_decoder_is_loaded_with_the_other_graphs(tmp_path):
    for name in (
        "encoder_model.onnx",
        "decoder_model.onnx",
        "decoder_with_past_model.onnx",
        "decoder_model_merged.onnx",
    ):
        (tmp_path / name).write_bytes(b"x")
    assert onnx_generation_options(tmp_path) == {
        "use_merged": False,
        "use_cache": True,
    }


def test_merged_decoder_is_used_when_the_past_file_is_absent(tmp_path):
    (tmp_path / "encoder_model.onnx").write_bytes(b"x")
    (tmp_path / "decoder_model_merged.onnx").write_bytes(b"x")
    assert onnx_generation_options(tmp_path) == {
        "use_merged": True,
        "use_cache": True,
    }


def test_cache_stays_off_without_a_past_decoder(tmp_path):
    (tmp_path / "encoder_model.onnx").write_bytes(b"x")
    (tmp_path / "decoder_model.onnx").write_bytes(b"x")
    assert onnx_generation_options(tmp_path) == {
        "use_merged": False,
        "use_cache": False,
    }


def test_missing_export_names_the_export_command(tmp_path):
    engine = OnnxWhisperEngine(model_name="tiny.en", models_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="whisper-onnx-export"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)
    with pytest.raises(FileNotFoundError, match="whisper-onnx-export"):
        resolve_model_dir("base.en", "fp16", root=tmp_path)


def test_load_prepares_cuda_then_checks_the_provider(tmp_path, monkeypatch):
    folder = tmp_path / "tiny.en-fp32"
    folder.mkdir()
    (folder / "model.onnx").write_text("onnx", encoding="utf-8")
    order: list[str] = []
    monkeypatch.setattr(
        "whisper_realtime.engines.onnx_whisper.prepare_cuda_runtime",
        lambda: order.append("cuda"),
    )

    def require(provider):
        order.append(provider)
        raise RuntimeError("stop")

    monkeypatch.setattr("whisper_realtime.engines.onnx_whisper.require_provider", require)
    engine = OnnxWhisperEngine(model_name="tiny.en", model_dir=folder, device="cuda")
    with pytest.raises(RuntimeError, match="stop"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)
    assert order == ["cuda", "CUDAExecutionProvider"]


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(_importable("optimum.onnxruntime"), reason="optimum-onnx is installed")
def test_missing_optimum_has_an_install_hint(tmp_path):
    with pytest.raises(ImportError, match="optimum-onnx"):
        load_onnx_model(
            tmp_path,
            provider="CPUExecutionProvider",
            provider_options=None,
            session_options=None,
        )
