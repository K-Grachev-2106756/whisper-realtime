# Бенчмарк Whisper для realtime на CPU

Репозиторий измеряет, как оптимизации модели влияют на качество и скорость распознавания английской речи на CPU. В прогон подставляется объект с одним контрактом: квантизация, ONNX и `torch.compile` / `jit.trace` не требуют переписывать метрики и цикл по датасету.

## Датасет

Основной корпус — **LibriSpeech test-clean**:

- Hugging Face: `openslr/librispeech_asr`, файл `clean/test/0000.parquet`
- около 2620 фраз, 5.4 часа, **350 МБ**

У корпуса проверенные тексты, по этому сплиту публикуют WER для Whisper, а длина фраз позволяет нарезать их на порции. Более трудное условие — `other/test` (test-other), тоже около 350 МБ. `validation` — dev того же размера.

Весь LibriSpeech — это около 1000 часов обучающей речи. Конфиг `clean` на Hugging Face весит **28 ГБ**: `train.100` около 6 ГБ и `train.360` около 22 ГБ. Эти части нужны, чтобы учить модель, и в бенчмарк не входят. Загрузчик берёт только parquet запрошенного сплита. `load_dataset(..., split="test")` так не умеет: библиотека сначала готовит все сплиты конфига, и train начинает качаться вместе с тестом.

Свой английский корпус подключается JSONL-манифестом. Каждая строка:

```json
{"id": "utt-1", "audio": "utt-1.wav", "text": "hello world"}
```

`audio` ищется относительно файла манифеста.

## Метрики

Нормализация текста берётся из `whisper.normalizers.EnglishTextNormalizer`, когда установлен `openai-whisper`. Это та же нормализация, которой Whisper считает WER. Декодирование в бенчмарке жадное: temperature 0, без beam search и без `condition_on_previous_text`, чтобы прогон повторялся. Эти настройки меняются флагами CLI. Без пакета `openai-whisper` используется упрощённый английский нормализатор, и отчёт пишет его имя (`basic-english`).

Заголовочное качество — **micro WER / CER**: сумма вставок, удалений и замен, делённая на число слов или символов во всех эталонах. Macro — среднее по фразам, оно тоже есть в JSON. Пробел входит в CER как символ. В отчёте лежат исходные строки, а ошибка считается по нормализованным: регистр и крайние пробелы снимаются всегда.

Скорость:

| Поле | Смысл |
| --- | --- |
| `latency_s` | Время одного `transcribe` на целой фразе. Чтение датасета и ресемплинг в это время не входят. |
| `rtf_corpus` | Суммарное время счёта / суммарная длительность аудио. Значение ниже 1 означает, что счёт быстрее реального времени. |
| `chunk_latency_s` | Время каждой последовательной порции. |
| `simulated_lag_s` | Насколько финальная гипотеза опаздывает к концу фразы, если порции приходят в реальном времени и обрабатываются по одной на одном CPU. |
| `deadline_miss_rate` | Доля порций, у которых время счёта больше длительности самой порции. |
| `energy_j` | Энергия счёта в джоулях, у фразы `energy_j`, по корпусу `energy_j_total`. Чтение датасета и ресемплинг не входят. `--device cuda` читает счётчик NVML (`nvml`). `--device cpu` читает RAPL пакета (`rapl`). Если RAPL нет, известный CPU оценивается как `TDP × время CPU процесса / число ядер` (`cpu-tdp`; сейчас это Ryzen 7 7800X3D, 120 Вт). Для остальных CPU поле пустое, источник `unavailable`. |
| `energy_j_per_audio_s` | Суммарная энергия / суммарная длительность аудио. |

`whisper.transcribe` дополняет лог-мел тишиной до 30 секунд и гоняет энкодер по этому окну. Короткая порция на CPU стоит почти как 30 секунд аудио, поэтому RTF порции растёт при уменьшении `--chunk-s`. Длину порции имеет смысл перебирать, а не фиксировать один раз.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[whisper,data,dev]"
```

Проверка логики без модели и без скачивания LibriSpeech:

```bash
pytest
```

## Запуск

Короткий прогон tiny.en на первых 20 фразах test-clean. Без `--mode` считаются оба прохода, offline и streaming. Веса модели и аудио скачиваются при первом запуске.

```bash
whisper-bench --model tiny.en --subset clean --split test --limit 20 --output results/tiny.json
```

Только полные фразы, более тяжёлая модель, test-other:

```bash
whisper-bench --mode offline --model base.en --subset other --limit 50 --output results/base-other.json
```

Потоковые порции по 5 секунд. Порции идут строго по одной, без батча:

```bash
whisper-bench --mode streaming --strategy independent --chunk-s 5 --limit 20 --output results/stream.json
```

`--strategy growing-buffer` после каждой порции заново распознаёт весь накопленный буфер. Последний вызов видит фразу целиком, поэтому финальный WER близок к offline, а RTF и simulated lag показывают цену повторных проходов. `--max-window-s` оставляет модели только хвост буфера.

`--strategy independent` распознаёт каждую порцию отдельно и склеивает тексты. Каждый сэмпл проходит через модель один раз. Это политика, на которой имеет смысл смотреть, укладывается ли CPU в реальное время.

Полезные флаги: `--threads`, `--device cpu`, `--device cuda`, `--beam-size` (по умолчанию жадный декодинг), `--temperature 0`, `--no-warmup`, `--summary-only`, `--quantization`, `--precast-fp16`, `--compute-type`. По умолчанию `fp16` выключен, `condition_on_previous_text` тоже выключен: фразы независимы, прогон воспроизводим. На WSL перед инициализацией CUDA подгружается `libnvidia-ptxjitcompiler` из каталога драйвера Windows, иначе `cuInit` падает из-за более старой библиотеки в `/lib`.

Перебор длины порции из Python:

```python
from whisper_realtime import (
    BenchmarkConfig,
    OpenAIWhisperEngine,
    load_librispeech,
    run_benchmark,
)

engine = OpenAIWhisperEngine(model_name="tiny.en", device="cpu", fp16=False)
data = load_librispeech(subset="clean", split="test", limit=20)
for chunk_s in (2.0, 5.0, 10.0, 30.0):
    report = run_benchmark(
        engine,
        data,
        BenchmarkConfig(modes=("streaming",), chunk_s=chunk_s, warmup=False),
    )
    print(chunk_s, report.streaming.rtf_corpus, report.streaming.wer.micro)
```

## OpenVINO

Экспорт конвертирует чекпоинт Whisper в OpenVINO IR и сжимает веса через NNCF. Имя модели то же, что у обычного прогона: `tiny.en`, `base`, `small.en` или полный id `openai/whisper-tiny.en`. По умолчанию веса INT8, каталог `models/openvino/<модель>-<формат>`.

```bash
pip install --upgrade-strategy eager -e ".[openvino]"
whisper-export --model tiny.en --steps openvino,ov-int8
whisper-export --model base.en --steps openvino
```

Если команда `whisper-export` ещё не видна в окружении, тот же вход: `python -m whisper_realtime.optimizations.cli`.

После экспорта тот же `whisper-bench` меряет скорость. Движок `openvino` отдаёт текст через `transcribe`, поэтому метрики, порции и отчёт остаются прежними.

```bash
whisper-bench --engine openvino --model tiny.en --weight-format int8 --limit 20 --output results/tiny-openvino.json
```

`--weight-format` — `fp32`, `fp16`, `int8` или `int4`. `--threads` задаёт `INFERENCE_NUM_THREADS`, `--device cpu` запускает плагин OpenVINO `CPU`. На Ryzen 7 7800X3D доступен этот плагин; `GPU` и `NPU` относятся к графике и NPU Intel. Первая секунда тишины в конце экспорта компилирует граф. Повторный бенчмарк берёт кэш из каталога модели. `--no-check` этот прогон пропускает.

## ONNX

Экспорт конвертирует чекпоинт Whisper в ONNX через Optimum. Имя модели то же: `tiny.en`, `base`, `small.en` или полный id `openai/whisper-tiny.en`. По умолчанию граф fp32, каталог `models/onnx/<модель>-<dtype>`. Рядом с графом лежат токенайзер и feature extractor, поэтому прогон больше не ходит на Hub.

```bash
pip install --upgrade-strategy eager -e ".[onnx]"
whisper-export --model tiny.en --steps onnx
whisper-export --model base.en --steps onnx-fp16
```

Если команда `whisper-export` ещё не видна в окружении, тот же вход: `python -m whisper_realtime.optimizations.cli`.

Движок `onnx` отдаёт текст через `transcribe`, поэтому метрики, порции и отчёт те же, что у обычного Whisper и у OpenVINO.

```bash
whisper-bench --engine onnx --model tiny.en --dtype fp32 --device cpu --limit 20 --output results/tiny-onnx.json
whisper-bench --engine onnx --model tiny.en --dtype fp16 --device cuda --limit 20 --output results/tiny-onnx-cuda.json
```

`--dtype` — `fp32`, `fp16` или `bf16`. fp16 сначала экспортируется как fp32 и затем сжимается до fp16; `LayerNormalization` остаётся в fp32, иначе ONNX Runtime не открывает граф Whisper. Экспорт пишет три графа: энкодер, декодер и декодер с кэшем ключей. Бенчмарк грузит все три, кэш включён. `--device cpu` берёт `CPUExecutionProvider`, `--device cuda` — `CUDAExecutionProvider`. Короткая фраза дополняется тишиной до 30 секунд, как у обычного Whisper. Фраза длиннее 30 секунд идёт целиком: `generate` режет её на окна сам, хвост не отбрасывается. Extra `onnx` ставит CPU-сборку ONNX Runtime. Для GPU её нужно заменить: пакеты `onnxruntime` и `onnxruntime-gpu` вместе не ставятся.

```bash
pip uninstall -y onnxruntime
pip install --upgrade-strategy eager "optimum[onnxruntime-gpu]"
```

`--threads` задаёт `intra_op_num_threads`. Первая секунда тишины в конце экспорта грузит граф. `--no-check` этот прогон пропускает. `--fp16` на этот движок не действует: точность графа уже выбрана при экспорте.

## Контракт движка

Раннер зависит от протокола, а не от `whisper.Whisper`.

```python
class AsrEngine:
    name: str

    def transcribe(self, samples, sample_rate) -> str:
        """Одна моно-волна -> текст этой волны. Без памяти между вызовами."""
```

Объект с методом `open_stream()` сам управляет потоковой сессией. Сессия принимает порции по одной:

```python
session.reset()
session.push(chunk, sample_rate)  # гипотеза на текущий момент
session.finish()                   # финальный текст
```

Если `open_stream` нет, раннер оборачивает `transcribe` стратегией из конфига. `StreamingAdapter` нужен, когда политика порций — часть объекта эксперимента: раннер тогда берёт сессию адаптера и не подменяет стратегию.

```python
from whisper_realtime import StreamingAdapter, run_benchmark

run_benchmark(StreamingAdapter(engine, strategy="independent"), data, config)
```

Состояние потока живёт в сессии. Движок между вызовами `transcribe` контекст не хранит.

## Куда встают оптимизации

Динамическая INT8-квантизация линейных слоёв встроена в CPU-движок. Для сравнения нужны два прогона с одинаковыми данными и настройками декодирования:

```bash
whisper-bench --model tiny.en --device cpu --limit 20 --output results/tiny-fp32.json
whisper-bench --model tiny.en --device cpu --quantization dynamic-int8 --limit 20 --output results/tiny-int8.json
```

Квантизуются веса `torch.nn.Linear` и `whisper.model.Linear`; последний сначала преобразуется в базовый `torch.nn.Linear` с теми же параметрами, как того требует API PyTorch. Входы и выходы слоёв остаются с плавающей точкой, а свёртки, embeddings и LayerNorm не меняются. Квантизация выполняется один раз при загрузке модели, до warmup и измеряемых вызовов. Движок проверяет, что все найденные линейные слои действительно заменены на INT8. В JSON её название попадает в `engine` и `engine_info.quantization`.

Для частичной квантизации используйте `--quantization encoder-int8` или `--quantization decoder-int8`. Отчёт записывает число переведённых слоёв в `engine_info.quantized_linear_layers`. Для сравнения числа потоков меняйте `--threads`, оставляя модель, набор записей и настройки декодирования одинаковыми.

## Статическая INT4/INT8-квантизация

Экспорт прогоняет fp32 Whisper по калибровочному сплиту и сохраняет квантованные веса линейных слоёв через `torchao` (`Int8Tensor` со статическим W8A8 и шкалами внутри `nn.Linear.weight` для INT8, `IntxUnpackedToInt8Tensor` для INT4): `models/quant/<модель>-<схема>`. Бенчмарк читает каталог движком `torch` на CPU или CUDA и калибровку не повторяет. Отдельным шагом можно включить или выключить `torch.compile` для энкодера флагами `--compile` / `--no-compile` (по умолчанию выключено; также работает с `--engine whisper`). Сплит калибровки попадает в `engine_info.calibration`.

```bash
whisper-export --model tiny.en --steps torch-int4 --subset clean --split validation --limit 20
whisper-bench --engine torch --model tiny.en --quantization static-int4 --dtype fp16 --device cuda --subset clean --split test --limit 20 --output results/tiny-int4-cuda.json
```

`--quantization` — `static-int8`, `static-int4`, и те же ширины только для энкодера или декодера: `encoder-static-int8`, `encoder-static-int4`, `decoder-static-int8`, `decoder-static-int4`. По умолчанию `static-int8`, сплит калибровки `validation`. `--device cuda` гоняет матрицы квантованных слоёв на GPU. `--dtype fp16` на CUDA считает плавающую часть Whisper в fp16, как у ONNX; без этого флага она остаётся fp32. На CPU доступен только `--dtype fp32`. Если `whisper-export` ещё не видна в окружении, тот же вход: `python -m whisper_realtime.optimizations.cli`.

Для сравнения с CTranslate2 установите `pip install -e ".[whisper,data,faster]"`. Запуск на CPU с жадным декодированием:

```bash
whisper-bench --engine ctranslate2 --model tiny.en --compute-type int8 --threads 8
```

На GPU сравните обычный `--device cuda --fp16` с теми же флагами и `--precast-fp16`. Последний заранее переводит веса линейных и свёрточных слоёв Whisper и матрицу словаря декодера в FP16, чтобы убрать их повторное преобразование при декодировании.

Для сравнения памяти запускайте каждый вариант отдельным процессом. `peak_process_rss_mib` включает корпус, загрузку весов и прогрев. `peak_cuda_allocated_mib` показывает пик выделенной PyTorch памяти на выбранном GPU. Для CPU проверяйте `energy_source`: `cpu-tdp` обозначает расчётную оценку, `rapl` — показание аппаратного счётчика.

Квантизация и `torch.compile`, если у модуля остаётся `transcribe`, подставляются в готовый движок:

```python
import torch
import whisper
from whisper_realtime import OpenAIWhisperEngine, run_benchmark

model = whisper.load_model("tiny.en", device="cpu")
# Например: динамическая квантизация Linear или compile энкодера и декодера.
engine = OpenAIWhisperEngine(model=model, model_name="tiny.en-experiment")
report = run_benchmark(engine, data, config)
```

`model_name` здесь подпись в отчёте. Имеет смысл компилировать `model.encoder` и `model.decoder`: у `transcribe` много питоновского управления, и `torch.compile` всего модуля часто распадается на граф-брейки.

Готовый ONNX-рантайм — движок `onnx` из раздела выше. `torch.jit.trace` меняет сам вызов: трассированный энкодер ждёт мел фиксированной формы. Для такого рантайма пишется новый класс с `transcribe` и, если у декодера есть свой кэш, с `open_stream`. Регистрация:

```python
from whisper_realtime import register_engine, run_benchmark

@register_engine("traced")
class TracedWhisperEngine:
    def __init__(self, session):
        self._session = session
        self.name = "whisper-traced"

    def transcribe(self, samples, sample_rate) -> str:
        ...
        return text

    def describe(self) -> dict:
        return {"kind": "traced"}
```

После импорта модуля движок доступен раннеру. Метрики, нарезка порций и отчёт остаются теми же. Для движка внутри репозитория добавьте импорт в `src/whisper_realtime/engines/__init__.py`.
