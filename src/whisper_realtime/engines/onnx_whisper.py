"""ONNX Runtime Whisper behind the benchmark's engine contract.

``ORTModelForSpeechSeq2Seq.generate`` consumes one log-mel window and returns
token ids for that waveform. The call does not keep text or audio for the next
utterance, so the stock streaming strategies can keep calling ``transcribe``.
Whisper's own generate splits audio longer than 30 seconds; the benchmark
still sees one call per portion.
"""

from pathlib import Path
from typing import Any

import numpy as np

from whisper_realtime.audio import TARGET_SAMPLE_RATE
from whisper_realtime.cuda_runtime import prepare_cuda_runtime
from whisper_realtime.engines.registry import register_engine
from whisper_realtime.onnx_models import (
    DEFAULT_ONNX_DTYPE,
    check_dtype,
    default_export_dir,
    is_english_only,
    read_export_meta,
    resolve_model_dir,
)


def cuda_index(device: str) -> int:
    _, separator, suffix = device.partition(":")
    if separator == "":
        return 0
    index = int(suffix.strip())
    if index < 0:
        raise ValueError("CUDA device index must be >= 0")
    return index


def onnx_provider(device: str) -> str:
    """Map a benchmark device string onto an ONNX Runtime execution provider."""
    text = device.strip()
    if not text:
        raise ValueError("device must be a non-empty string")
    lowered = text.lower()
    if lowered == "cpu":
        return "CPUExecutionProvider"
    if lowered.startswith("cuda"):
        cuda_index(text)
        return "CUDAExecutionProvider"
    if text.endswith("ExecutionProvider"):
        return text
    raise ValueError(f"unsupported ONNX device {device!r}. Use cpu or cuda.")


def provider_options_for(device: str) -> dict[str, Any] | None:
    """CUDA provider options. CPU sessions keep ONNX Runtime's own defaults."""
    if not device.strip().lower().startswith("cuda"):
        return None
    return {"device_id": cuda_index(device)}


def place_on_provider(value: Any, device: str, provider: str) -> Any:
    """Move a feature tensor onto the CUDA device the session binds.

    Optimum's CUDA IO binding reads ``data_ptr()`` and tells the runtime that
    pointer is already on the GPU. A CPU tensor then makes the first convolution
    fault. CPU sessions keep the tensor where the feature extractor left it.
    """
    if provider != "CUDAExecutionProvider" or not hasattr(value, "to"):
        return value
    text = device.strip().lower()
    target = "cuda" if text == "cuda" else f"cuda:{cuda_index(device)}"
    return value.to(target)


def available_providers() -> list[str]:
    try:
        import onnxruntime
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is not installed. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc
    return list(onnxruntime.get_available_providers())


def require_provider(provider: str) -> None:
    installed = available_providers()
    if provider in installed:
        return
    hint = ""
    if provider == "CUDAExecutionProvider":
        hint = (
            " CUDA needs the GPU build: pip uninstall -y onnxruntime && "
            "pip install --upgrade-strategy eager 'optimum[onnxruntime-gpu]'."
        )
    names = ", ".join(installed) or "(none)"
    raise RuntimeError(
        f"ONNX Runtime provider {provider} is not available. Installed providers: {names}.{hint}"
    )


def inference_session_options(num_threads: int | None) -> Any:
    """One in-flight utterance.

    ``inter_op_num_threads=1`` keeps the session on a single stream.
    ``intra_op_num_threads`` is the benchmark ``--threads`` value. ``None``
    leaves ONNX Runtime's default thread pool in place.
    """
    if num_threads is None:
        return None
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    return options


def onnx_generation_options(model_dir: Path) -> dict[str, bool]:
    """Load every decoder graph the export wrote.

    The returned flags are passed to ``ORTModelForSpeechSeq2Seq.from_pretrained``.
    ``decoder_with_past_model.onnx`` is the third graph: the encoder, the plain
    decoder, and this cache decoder are loaded together. A merged decoder is
    used only when the separate past-key file is absent.
    """
    if (model_dir / "decoder_with_past_model.onnx").is_file():
        return {"use_merged": False, "use_cache": True}
    if (model_dir / "decoder_model_merged.onnx").is_file():
        return {"use_merged": True, "use_cache": True}
    return {"use_merged": False, "use_cache": False}


_ORT_TO_TORCH_DTYPE = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(bfloat16)": "bfloat16",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(bool)": "bool",
}
_TORCH_TO_NP_DTYPE = {
    "torch.float32": np.float32,
    "torch.float16": np.float16,
    "torch.int64": np.int64,
    "torch.int32": np.int32,
    "torch.bool": np.bool_,
}


def _ort_dtype(type_str: str, torch_mod: Any):
    attr = _ORT_TO_TORCH_DTYPE.get(type_str, "float32")
    return getattr(torch_mod, attr)


def _run_ort_session(
    session: Any,
    output_names: list[str],
    inputs: dict[str, Any],
    *,
    provider: str,
    device_id: int,
    torch_device: Any,
    torch_mod: Any,
) -> list[Any]:
    """Execute an ORT session on CPU or via CUDA IO Binding on GPU."""
    if provider != "CUDAExecutionProvider":
        np_inputs = {k: v.detach().cpu().numpy() for k, v in inputs.items()}
        return [torch_mod.from_numpy(out) for out in session.run(output_names, np_inputs)]

    io_binding = session.io_binding()
    kept_refs: list[Any] = []
    for name, tensor in inputs.items():
        gpu_tensor = tensor.to(device=torch_device).contiguous()
        kept_refs.append(gpu_tensor)
        np_dtype = _TORCH_TO_NP_DTYPE.get(str(gpu_tensor.dtype), np.float32)
        io_binding.bind_input(
            name=name,
            device_type="cuda",
            device_id=device_id,
            element_type=np_dtype,
            shape=tuple(gpu_tensor.shape),
            buffer_ptr=gpu_tensor.data_ptr(),
        )
    for name in output_names:
        io_binding.bind_output(name, device_type="cuda", device_id=device_id)
    session.run_with_iobinding(io_binding)
    results: list[Any] = []
    for ort_val in io_binding.get_outputs():
        if hasattr(ort_val, "__dlpack__"):
            results.append(torch_mod.from_dlpack(ort_val))
        else:
            results.append(torch_mod.from_numpy(ort_val.numpy()).to(device=torch_device))
    del kept_refs
    return results


def _load_ir_onnx_model(
    model_dir: Path,
    *,
    provider: str,
    provider_options: dict[str, Any] | None,
    session_options: Any,
) -> Any | None:
    """Load a pruned/IR-exported ONNX pair (encoder + explicit-cache decoder) if present."""
    if (model_dir / "decoder_with_past_model.onnx").is_file() or (
        model_dir / "decoder_model_merged.onnx"
    ).is_file():
        return None
    enc_path = model_dir / "encoder_model.onnx"
    dec_path = model_dir / "decoder_model.onnx"
    if not (enc_path.is_file() and dec_path.is_file()):
        return None
    import onnxruntime as ort

    providers: list[Any] = [(provider, provider_options)] if provider_options else [provider]
    opts = session_options if session_options is not None else ort.SessionOptions()
    decoder = ort.InferenceSession(str(dec_path), opts, providers=providers)
    cross_inputs = [arg.name for arg in decoder.get_inputs() if arg.name.startswith("cross.")]
    if not cross_inputs:
        return None
    encoder = ort.InferenceSession(str(enc_path), opts, providers=providers)

    from types import SimpleNamespace
    import torch
    from transformers import DynamicCache, EncoderDecoderCache, GenerationConfig, WhisperConfig
    from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput
    from transformers.models.whisper.modeling_whisper import (
        WhisperForConditionalGeneration,
        WhisperPreTrainedModel,
    )

    device_id = int((provider_options or {}).get("device_id", 0))
    torch_device = (
        torch.device(f"cuda:{device_id}")
        if provider == "CUDAExecutionProvider"
        else torch.device("cpu")
    )
    input_dtypes = {arg.name: _ort_dtype(arg.type, torch) for arg in decoder.get_inputs()}
    enc_input_dtype = _ort_dtype(encoder.get_inputs()[0].type, torch)
    cache_shapes = {
        arg.name: arg.shape
        for arg in decoder.get_inputs()
        if arg.name.startswith("past_key_values.")
    }

    class _Encoder(torch.nn.Module):
        main_input_name = "input_features"
        conv1 = SimpleNamespace(stride=(1,))
        conv2 = SimpleNamespace(stride=(2,))

        def forward(self, input_features, **kwargs):
            names = [output.name for output in encoder.get_outputs()]
            outputs = _run_ort_session(
                encoder,
                names,
                {"input_features": input_features.to(dtype=enc_input_dtype)},
                provider=provider,
                device_id=device_id,
                torch_device=torch_device,
                torch_mod=torch,
            )
            hidden, *cross_cache = outputs
            result = BaseModelOutput(last_hidden_state=hidden)
            for name, value in zip(names[1:], cross_cache):
                result[name] = value
            return result

    class _PrunedOnnxWhisper(WhisperForConditionalGeneration):
        def __init__(self, config):
            WhisperPreTrainedModel.__init__(self, config)
            self.model = torch.nn.Module()
            self.model.encoder = _Encoder()
            self.max_target_positions = config.max_target_positions
            self.device_anchor = torch.nn.Parameter(
                torch.empty(0, device=torch_device), requires_grad=False
            )

        def get_encoder(self):
            return self.model.encoder

        def forward(
            self,
            input_features=None,
            decoder_input_ids=None,
            encoder_outputs=None,
            past_key_values=None,
            attention_mask=None,
            use_cache=True,
            **kwargs,
        ):
            if encoder_outputs is None:
                encoder_outputs = self.get_encoder()(input_features)
            inputs: dict[str, Any] = {
                "input_ids": decoder_input_ids.to(dtype=input_dtypes.get("input_ids", torch.int64))
            }
            for name in cross_inputs:
                inputs[name] = encoder_outputs[name].to(dtype=input_dtypes[name])
            cached = past_key_values is not None and past_key_values.get_seq_length() > 0
            names = ["logits"]
            for layer in range(self.config.decoder_layers):
                for kind in ("key", "value"):
                    name = f"past_key_values.{layer}.decoder.{kind}"
                    if cached:
                        state = past_key_values.self_attention_cache.layers[layer]
                        tensor = state.keys if kind == "key" else state.values
                        inputs[name] = tensor.to(dtype=input_dtypes[name])
                    else:
                        _, heads, _, head_width = cache_shapes[name]
                        inputs[name] = torch.empty(
                            (decoder_input_ids.shape[0], heads, 0, head_width),
                            dtype=input_dtypes[name],
                            device=torch_device,
                        )
                    names.append(f"present.{layer}.decoder.{kind}")
            logits, *states = _run_ort_session(
                decoder,
                names,
                inputs,
                provider=provider,
                device_id=device_id,
                torch_device=torch_device,
                torch_mod=torch,
            )
            cache = None
            if use_cache:
                pairs = [(k, v) for k, v in zip(states[::2], states[1::2])]
                cache = EncoderDecoderCache(DynamicCache(pairs), DynamicCache())
            return Seq2SeqLMOutput(logits=logits, past_key_values=cache)

    model = _PrunedOnnxWhisper(WhisperConfig.from_pretrained(model_dir, local_files_only=True))
    model.generation_config = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
    model._ort_sessions = {"encoder_model.onnx": encoder, "decoder_model.onnx": decoder}
    return model.eval()


def load_onnx_model(
    model_dir: Path,
    *,
    provider: str,
    provider_options: dict[str, Any] | None,
    session_options: Any,
    generation: dict[str, bool] | None = None,
) -> Any:
    pruned = _load_ir_onnx_model(
        model_dir,
        provider=provider,
        provider_options=provider_options,
        session_options=session_options,
    )
    if pruned is not None:
        return pruned
    try:
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    except ImportError as exc:
        raise ImportError(
            "optimum-onnx is not installed. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc
    kwargs: dict[str, Any] = {"provider": provider}
    if provider_options:
        kwargs["provider_options"] = provider_options
    if session_options is not None:
        kwargs["session_options"] = session_options
    if generation:
        kwargs.update(generation)
    return ORTModelForSpeechSeq2Seq.from_pretrained(model_dir, **kwargs)


def load_processor(model_dir: Path) -> Any:
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "transformers is not installed. Install the onnx extra: "
            "pip install -e '.[onnx]'"
        ) from exc
    return AutoProcessor.from_pretrained(model_dir)


def is_long_form(samples: np.ndarray, *, max_samples: int = 30 * TARGET_SAMPLE_RATE) -> bool:
    """Whisper's encoder window is 30 seconds by default (or 20s when truncated)."""
    return int(samples.shape[0]) > int(max_samples)


def mel_features(extractor: Any, audio: np.ndarray, *, long_form: bool) -> Any:
    """Log-mel features for one waveform.

    A short waveform is padded to 30 seconds, the same window ``whisper.transcribe``
    feeds the encoder. A longer waveform is kept whole so generate can walk it in
    30-second segments instead of dropping the tail.
    """
    kwargs: dict[str, Any] = {
        "sampling_rate": TARGET_SAMPLE_RATE,
        "return_tensors": "pt",
        "truncation": not long_form,
    }
    if long_form:
        kwargs["padding"] = "longest"
        kwargs["return_attention_mask"] = True
    return extractor(audio, **kwargs)


def transcript_text(tokens: Any, tokenizer: Any) -> str:
    """Decode the first hypothesis and drop Whisper special tokens."""
    sequences = getattr(tokens, "sequences", tokens)
    texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    if not texts:
        return ""
    return str(texts[0]).strip()


@register_engine("onnx")
class OnnxWhisperEngine:
    """ONNX Runtime Whisper. Decoding defaults match the stock benchmark: greedy English."""

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        dtype: str = DEFAULT_ONNX_DTYPE,
        model_dir: str | Path | None = None,
        models_root: str | Path | None = None,
        num_threads: int | None = None,
        language: str | None = "en",
        task: str = "transcribe",
        temperature: float = 0.0,
        beam_size: int | None = None,
        condition_on_previous_text: bool = False,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be a non-empty label")
        if not device:
            raise ValueError("device must be a non-empty string")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if beam_size is not None and beam_size < 1:
            raise ValueError("beam_size must be >= 1")
        if num_threads is not None and num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.model_name = model_name
        self.device = device
        self.dtype = check_dtype(dtype)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.models_root = Path(models_root) if models_root is not None else None
        self.num_threads = num_threads
        self.language = language
        self.task = task
        self.temperature = temperature
        self.beam_size = beam_size
        self.condition_on_previous_text = condition_on_previous_text
        self.provider = onnx_provider(device)
        self._model = model
        self._processor = processor
        self._resolved_dir: Path | None = None
        self._meta_checked = False
        self._meta: dict | None = None

    @property
    def name(self) -> str:
        return f"onnx-{self.model_name}-{self.dtype}-{self.device}"

    def describe(self) -> dict[str, Any]:
        details: dict[str, Any] = {
            "kind": "onnx",
            "model": self.model_name,
            "device": self.device,
            "provider": self.provider,
            "dtype": self.dtype,
            "model_dir": str(self.intended_model_dir()),
            "language": self.language,
            "task": self.task,
            "temperature": self.temperature,
            "beam_size": self.beam_size,
            "condition_on_previous_text": self.condition_on_previous_text,
            "num_threads": self.num_threads,
            "english_only": is_english_only(self._checkpoint_label()),
        }
        options = provider_options_for(self.device)
        if options is not None:
            details["provider_options"] = options
        meta = self._export_meta()
        if meta is not None:
            details["exported_model"] = meta.get("model")
            details["exported_dtype"] = meta.get("dtype")
        return details

    def generation_kwargs(self, *, long_form: bool) -> dict[str, Any]:
        """Kwargs for ``WhisperGenerationMixin.generate``.

        Greedy decoding is the benchmark default. English-only graphs reject
        language and task, so those fields stay out of the request. Timestamps
        are required only for audio longer than 30 seconds; on a short clip
        they stay off, and ``condition_on_prev_tokens`` is omitted because
        Transformers warns that the flag does not apply there.
        """
        kwargs: dict[str, Any] = {
            "num_beams": 1 if self.beam_size is None else self.beam_size,
            "do_sample": self.temperature > 0,
            "return_timestamps": long_form,
        }
        if long_form:
            kwargs["condition_on_prev_tokens"] = self.condition_on_previous_text
        if self.temperature > 0:
            kwargs["temperature"] = self.temperature
        if not is_english_only(self._checkpoint_label()):
            if self.language:
                kwargs["language"] = self.language.strip()
            if self.task:
                kwargs["task"] = self.task
        return kwargs

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        if int(sample_rate) != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"ONNX Whisper expects {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate}"
            )
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("ONNX Whisper expects a mono 1-D waveform")
        if audio.size == 0:
            return ""
        model, processor = self._ensure_runtime()
        max_samples = int(
            getattr(processor.feature_extractor, "n_samples", 30 * TARGET_SAMPLE_RATE)
        )
        long_form = is_long_form(audio, max_samples=max_samples)
        features = mel_features(processor.feature_extractor, audio, long_form=long_form)
        input_features = place_on_provider(
            getattr(features, "input_features", features),
            self.device,
            self.provider,
        )
        call: dict[str, Any] = {
            "input_features": input_features,
            **self.generation_kwargs(long_form=long_form),
        }
        attention_mask = getattr(features, "attention_mask", None)
        if attention_mask is not None:
            call["attention_mask"] = place_on_provider(attention_mask, self.device, self.provider)
        tokens = model.generate(**call)
        return transcript_text(tokens, processor.tokenizer)

    def intended_model_dir(self) -> Path:
        if self.model_dir is not None:
            return self.model_dir
        candidate = Path(self.model_name)
        if candidate.is_dir():
            return candidate
        return default_export_dir(self.model_name, self.dtype, self.models_root)

    def _checkpoint_label(self) -> str:
        meta = self._export_meta()
        if meta is not None and meta.get("model"):
            return str(meta["model"])
        return self.model_name

    def _export_meta(self) -> dict | None:
        if self._meta_checked:
            return self._meta
        directory = self._resolved_dir or self.model_dir
        if directory is None:
            intended = self.intended_model_dir()
            if not intended.is_dir():
                return None
            directory = intended
        self._meta_checked = True
        self._meta = read_export_meta(directory)
        return self._meta

    def _ensure_runtime(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        model_dir = self._resolved_dir
        if model_dir is None:
            model_dir = resolve_model_dir(
                self.model_name,
                self.dtype,
                root=self.models_root,
                model_dir=self.model_dir,
            )
            self._resolved_dir = model_dir
        # Optimum and Transformers import PyTorch, which calls cuInit. On WSL
        # that probe segfaults unless the matching NVIDIA PTX library is loaded.
        prepare_cuda_runtime()
        require_provider(self.provider)
        if self._model is None:
            self._model = load_onnx_model(
                model_dir,
                provider=self.provider,
                provider_options=provider_options_for(self.device),
                session_options=inference_session_options(self.num_threads),
                generation=onnx_generation_options(model_dir),
            )
        if self._processor is None:
            self._processor = load_processor(model_dir)
        return self._model, self._processor
