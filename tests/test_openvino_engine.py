import importlib.util

import numpy as np
import pytest

from whisper_realtime.engines import available_engines, create_engine
from whisper_realtime.engines.openvino_whisper import (
    OpenVINOWhisperEngine,
    load_whisper_pipeline,
    openvino_device,
    pipeline_properties,
    transcript_text,
)
from whisper_realtime.openvino_models import resolve_model_dir, write_export_meta


class FakePipeline:
    def __init__(self, result):
        self.result = result
        self.audio = None
        self.kwargs = None

    def generate(self, audio, **kwargs):
        self.audio = audio
        self.kwargs = kwargs
        return self.result


class TextResult:
    def __init__(self, texts):
        self.texts = texts


def test_openvino_engine_is_registered():
    assert "openvino" in available_engines()
    engine = create_engine("openvino", model_name="tiny.en", pipeline=FakePipeline(TextResult(["ok"])))
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "ok"


def test_transcribe_uses_greedy_decoding_for_english_checkpoints(tmp_path):
    pipeline = FakePipeline(TextResult([" Hello there "]))
    engine = OpenVINOWhisperEngine(model_name="tiny.en", models_root=tmp_path, pipeline=pipeline)
    audio = np.zeros(160, dtype=np.float32)
    assert engine.transcribe(audio, 16_000) == "Hello there"
    assert engine.name == "openvino-tiny.en-int8-cpu"
    assert pipeline.audio.dtype == np.float32
    assert pipeline.kwargs["num_beams"] == 1
    assert pipeline.kwargs["do_sample"] is False
    assert pipeline.kwargs["return_timestamps"] is False
    assert "language" not in pipeline.kwargs
    assert "task" not in pipeline.kwargs
    assert "temperature" not in pipeline.kwargs
    assert engine.describe()["kind"] == "openvino"
    assert engine.describe()["english_only"] is True


def test_multilingual_checkpoint_receives_language_task_and_sampling(tmp_path):
    pipeline = FakePipeline(TextResult(["best", "other"]))
    engine = OpenVINOWhisperEngine(
        model_name="base",
        models_root=tmp_path,
        pipeline=pipeline,
        beam_size=4,
        temperature=0.2,
        num_threads=2,
    )
    assert engine.transcribe(np.zeros(16, dtype=np.float32), 16_000) == "best"
    assert pipeline.kwargs["language"] == "<|en|>"
    assert pipeline.kwargs["task"] == "transcribe"
    assert pipeline.kwargs["num_beams"] == 4
    assert pipeline.kwargs["do_sample"] is True
    assert pipeline.kwargs["temperature"] == 0.2


def test_export_meta_decides_whether_the_graph_is_english_only(tmp_path):
    folder = tmp_path / "renamed"
    folder.mkdir()
    write_export_meta(folder, "tiny.en", "fp16", "openai/whisper-tiny.en")
    pipeline = FakePipeline(TextResult([""]))
    engine = OpenVINOWhisperEngine(
        model_name="renamed",
        model_dir=folder,
        weight_format="fp16",
        pipeline=pipeline,
    )
    engine.transcribe(np.zeros(8, dtype=np.float32), 16_000)
    assert "language" not in pipeline.kwargs
    assert engine.describe()["exported_model"] == "tiny.en"
    assert engine.describe()["exported_weight_format"] == "fp16"


def test_string_result_is_stripped():
    class Result:
        def __str__(self):
            return " fallback "

    pipeline = FakePipeline(Result())
    engine = OpenVINOWhisperEngine(model_name="tiny.en", pipeline=pipeline)
    assert engine.transcribe(np.zeros(4, dtype=np.float32), 16_000) == "fallback"
    assert transcript_text(TextResult(["  hi  "])) == "hi"


def test_empty_audio_does_not_call_the_pipeline():
    pipeline = FakePipeline(TextResult(["nope"]))
    engine = OpenVINOWhisperEngine(model_name="tiny.en", pipeline=pipeline)
    assert engine.transcribe(np.zeros(0, dtype=np.float32), 16_000) == ""
    assert pipeline.audio is None


def test_engine_rejects_the_wrong_sample_rate_shape_and_cuda():
    engine = OpenVINOWhisperEngine(model_name="tiny.en", pipeline=FakePipeline(TextResult([""])))
    with pytest.raises(ValueError, match="16000"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 8_000)
    with pytest.raises(ValueError, match="mono"):
        engine.transcribe(np.zeros((2, 8), dtype=np.float32), 16_000)
    with pytest.raises(ValueError, match="CUDA"):
        OpenVINOWhisperEngine(model_name="tiny.en", device="cuda")


def test_device_and_thread_properties(tmp_path):
    assert openvino_device("cpu") == "CPU"
    assert openvino_device("GPU") == "GPU"
    properties = pipeline_properties(4, tmp_path / "cache")
    assert properties["PERFORMANCE_HINT"] == "LATENCY"
    assert properties["INFERENCE_NUM_THREADS"] == 4
    assert properties["CACHE_DIR"] == str(tmp_path / "cache")
    assert "INFERENCE_NUM_THREADS" not in pipeline_properties(None, tmp_path)


def test_missing_export_names_the_export_command(tmp_path):
    engine = OpenVINOWhisperEngine(model_name="tiny.en", models_root=tmp_path, pipeline=None)
    with pytest.raises(FileNotFoundError, match="whisper-openvino-export"):
        engine.transcribe(np.zeros(16, dtype=np.float32), 16_000)
    with pytest.raises(FileNotFoundError, match="whisper-openvino-export"):
        resolve_model_dir("base.en", "fp16", root=tmp_path)


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(_importable("openvino_genai"), reason="openvino-genai is installed")
def test_missing_genai_has_an_install_hint(tmp_path):
    with pytest.raises(ImportError, match="openvino-genai"):
        load_whisper_pipeline(tmp_path, "cpu", {})
