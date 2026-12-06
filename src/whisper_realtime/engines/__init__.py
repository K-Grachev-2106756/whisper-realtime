"""Built-in engines.

Importing this package registers the in-tree engines. A new in-tree engine is
a new module plus one import below; the runner stays as it is. Out-of-tree
engines call ``register_engine`` and then ``run_benchmark`` directly.
"""

from whisper_realtime.engines.base import AsrEngine
from whisper_realtime.engines.faster_whisper import FasterWhisperEngine
from whisper_realtime.engines.onnx_whisper import OnnxWhisperEngine
from whisper_realtime.engines.openai_whisper import OpenAIWhisperEngine
from whisper_realtime.engines.openvino_whisper import OpenVINOWhisperEngine
from whisper_realtime.engines.quant_whisper import QuantizationWhisperEngine
from whisper_realtime.engines.registry import available_engines, create_engine, register_engine

__all__ = [
    "AsrEngine",
    "FasterWhisperEngine",
    "OnnxWhisperEngine",
    "OpenAIWhisperEngine",
    "OpenVINOWhisperEngine",
    "QuantizationWhisperEngine",
    "available_engines",
    "create_engine",
    "register_engine",
]
