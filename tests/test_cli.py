import json

import numpy as np
import pytest

from whisper_realtime.cli import build_engine, build_parser, main
from tests.support import write_wav


def test_openvino_engine_receives_benchmark_options(tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav", np.zeros(16_000, dtype=np.float32))
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "audio": "a.wav", "text": "hello"}) + "\n",
        encoding="utf-8",
    )
    seen = {}

    class Fake:
        name = "openvino-fake"

        def transcribe(self, samples, sample_rate):
            return "hello"

        def describe(self):
            return {"kind": "openvino"}

    def capture(name, **kwargs):
        seen["name"] = name
        seen["kwargs"] = kwargs
        return Fake()

    monkeypatch.setattr("whisper_realtime.cli.create_engine", capture)
    exit_code = main(
        [
            "--engine",
            "openvino",
            "--model",
            "base.en",
            "--weight-format",
            "fp16",
            "--threads",
            "4",
            "--beam-size",
            "2",
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out.json"),
            "--mode",
            "offline",
            "--no-warmup",
            "--quiet",
        ]
    )
    assert exit_code == 0
    assert seen["name"] == "openvino"
    assert seen["kwargs"]["model_name"] == "base.en"
    assert seen["kwargs"]["weight_format"] == "fp16"
    assert seen["kwargs"]["num_threads"] == 4
    assert seen["kwargs"]["beam_size"] == 2
    assert seen["kwargs"]["device"] == "cpu"
    assert seen["kwargs"]["language"] == "en"


def test_onnx_engine_receives_benchmark_options(tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav", np.zeros(16_000, dtype=np.float32))
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "audio": "a.wav", "text": "hello"}) + "\n",
        encoding="utf-8",
    )
    seen = {}

    class Fake:
        name = "onnx-fake"

        def transcribe(self, samples, sample_rate):
            return "hello"

        def describe(self):
            return {"kind": "onnx"}

    def capture(name, **kwargs):
        seen["name"] = name
        seen["kwargs"] = kwargs
        return Fake()

    monkeypatch.setattr("whisper_realtime.cli.create_engine", capture)
    exit_code = main(
        [
            "--engine",
            "onnx",
            "--model",
            "base.en",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--threads",
            "4",
            "--beam-size",
            "2",
            "--condition-on-previous-text",
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out.json"),
            "--mode",
            "offline",
            "--no-warmup",
            "--quiet",
        ]
    )
    assert exit_code == 0
    assert seen["name"] == "onnx"
    assert seen["kwargs"]["model_name"] == "base.en"
    assert seen["kwargs"]["dtype"] == "fp16"
    assert seen["kwargs"]["device"] == "cuda"
    assert seen["kwargs"]["num_threads"] == 4
    assert seen["kwargs"]["beam_size"] == 2
    assert seen["kwargs"]["condition_on_previous_text"] is True
    assert seen["kwargs"]["language"] == "en"


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_quantization_engine_receives_benchmark_options(tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav", np.zeros(16_000, dtype=np.float32))
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "audio": "a.wav", "text": "hello"}) + "\n",
        encoding="utf-8",
    )
    seen = {}

    class Fake:
        name = "quantization-fake"

        def transcribe(self, samples, sample_rate):
            return "hello"

        def describe(self):
            return {"kind": "quantization"}

    def capture(name, **kwargs):
        seen["name"] = name
        seen["kwargs"] = kwargs
        return Fake()

    monkeypatch.setattr("whisper_realtime.cli.create_engine", capture)
    exit_code = main(
        [
            "--engine",
            "quantization",
            "--model",
            "base.en",
            "--quantization",
            "encoder-static-int8",
            "--threads",
            "4",
            "--beam-size",
            "2",
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out.json"),
            "--mode",
            "offline",
            "--no-warmup",
            "--quiet",
        ]
    )
    assert exit_code == 0
    assert seen["name"] == "quantization"
    assert seen["kwargs"]["model_name"] == "base.en"
    assert seen["kwargs"]["quantization"] == "encoder-static-int8"
    assert seen["kwargs"]["num_threads"] == 4
    assert seen["kwargs"]["beam_size"] == 2
    assert seen["kwargs"]["device"] == "cpu"


def test_static_quantization_is_not_run_inside_the_whisper_engine():
    with pytest.raises(SystemExit, match="whisper-quant-export"):
        main(["--quantization", "static-int8"])


def test_quantization_engine_rejects_dynamic_int8_and_fp16_on_cpu():
    with pytest.raises(SystemExit, match="static-int8"):
        main(["--engine", "quantization", "--quantization", "dynamic-int8"])
    with pytest.raises(SystemExit, match="cuda"):
        main(["--engine", "quantization", "--fp16"])
    with pytest.raises(SystemExit, match="cuda"):
        main(["--engine", "quantization", "--dtype", "fp16"])
    with pytest.raises(SystemExit, match="bf16"):
        main(["--engine", "quantization", "--device", "cuda", "--dtype", "bf16"])


def test_quantization_dtype_fp16_is_forwarded(monkeypatch):
    calls = []

    def create(name, **kwargs):
        calls.append((name, kwargs))
        return object()

    monkeypatch.setattr("whisper_realtime.cli.create_engine", create)
    args = build_parser().parse_args(
        ["--engine", "quantization", "--device", "cuda", "--dtype", "fp16", "--quantization", "static-int8"]
    )
    build_engine(args)
    assert calls[0][0] == "quantization"
    assert calls[0][1]["fp16"] is True


def test_cli_forwards_dynamic_quantization_to_whisper(monkeypatch):
    calls = []

    def create(name, **kwargs):
        calls.append((name, kwargs))
        return object()

    monkeypatch.setattr("whisper_realtime.cli.create_engine", create)
    args = build_parser().parse_args(["--quantization", "dynamic-int8"])
    build_engine(args)
    assert calls[0][0] == "whisper"
    assert calls[0][1]["quantization"] == "dynamic-int8"


def test_cli_runs_a_manifest_through_both_modes(tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav", np.zeros(48_000, dtype=np.float32))
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "audio": "a.wav", "text": "Hello Hello Hello"}) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "out.json"

    class Fake:
        name = "fake"

        def __init__(self):
            self.lengths: list[int] = []

        def transcribe(self, samples, sample_rate):
            self.lengths.append(len(samples))
            return "hello"

        def describe(self):
            return {"kind": "fake"}

    fake = Fake()
    monkeypatch.setattr("whisper_realtime.cli.create_engine", lambda *args, **kwargs: fake)
    exit_code = main(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--no-warmup",
            "--chunk-s",
            "1",
            "--quiet",
        ]
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert fake.lengths == [48_000, 16_000, 16_000, 16_000]
    assert payload["engine"] == "fake"
    assert payload["normalizer"] in {"basic-english", "whisper-english"}
    assert payload["offline"]["wer"]["micro"] == pytest.approx(2 / 3)
    assert payload["streaming"]["wer"]["micro"] == pytest.approx(0.0)
    assert payload["streaming"]["chunks"] == 3
    assert payload["streaming"]["utterances"][0]["hypothesis"] == "hello hello hello"
    assert payload["engine_info"]["kind"] == "fake"
    assert payload["peak_process_rss_mib"] > 0
    assert payload["peak_cuda_allocated_mib"] is None
