# Установка

Библиотеку и CLI `stt-ru` можно установить с помощью `pip` или из репозитория проекта через `git`. Готовый Docker-образ описан на странице [Docker](docker.md).

## Зависимости

*   `python` - от 3.11 до 3.14: для 3.15 у ONNX Runtime пока нет сборок
*   [`onnx-asr`](https://github.com/istupakov/onnx-asr) - 0.13, с ONNX Runtime для CPU и загрузкой моделей с Hugging Face
*   `numpy`
*   `soundfile`

На Intel Mac и macOS старше 14 у ONNX Runtime есть сборки только до 1.23 и только для Python 3.11-3.13: Python 3.14 там не поддерживается, вместо него подойдет [Docker-образ](docker.md).

## Установка с помощью `pip`

``` bash
pip install stt-ru
```

Дополнительные возможности ставятся дополнениями:

| Дополнение | Что добавляет | Пакеты |
| :--------- | :------------ | :----- |
| `ffmpeg` | Форматы M4A, AAC, AMR, WMA, звук из видео и смену частоты без установленного ffmpeg | `imageio-ffmpeg` |
| `service` | [Веб-интерфейс и REST API](service.md): команда `stt-ru serve` | `fastapi`, `uvicorn`, `python-multipart` |
| `eval` | [Оценку качества](evaluation.md): команда `stt-ru evaluate` | `jiwer` |

``` bash
pip install "stt-ru[ffmpeg,service,eval]"
```

Или с помощью [uv](https://docs.astral.sh/uv/):

``` bash
uv add "stt-ru[ffmpeg]"
```

Если uv берет Python 3.15, выберите версию явно: `uv init --python 3.14` для нового проекта, `uvx --python 3.14 stt-ru` для запуска без установки.

!!! tip "ffmpeg"
    WAV, FLAC, OGG (в том числе Opus), MP3, AIFF, AU, CAF и W64 читает библиотека soundfile. M4A, AAC, AMR, WMA, звуку из видео, записям с частотой, которую модель не принимает, и файлам без длины записи в заголовке нужен ffmpeg. stt-ru ищет его в `PATH`, затем в пакете `imageio-ffmpeg` из дополнения `ffmpeg`; путь можно задать параметром `--ffmpeg`. Если ffmpeg нужен, но не найден, файл не распознается, а в сообщении будет подсказка, что установить.

## Модели { #models }

Модель скачивается с Hugging Face при первом распознавании и хранится в его кэше: модель по умолчанию `gigaam-v4-e2e-rnnt` в квантизации int8 вместе с Silero VAD занимает около 255 МБ, в fp16 для NVIDIA GPU - около 485 МБ, модели [разделения говорящих](models.md#diarization) - еще около 35 МБ при первом использовании. Кэш лежит в `~/.cache/huggingface`, другой каталог задает переменная окружения `HF_HOME`:

``` bash
export HF_HOME=/data/models
```

Модель из кэша работает без сети. Для компьютера без интернета скопируйте на него весь каталог кэша - в нем и модель, и Silero VAD - и укажите его в `HF_HOME` (см. также [Модели](models.md#local)). Чтобы в кэше были и модели разделения говорящих, перед копированием один раз запустите распознавание с `--diarize`. На компьютере без интернета задайте `HF_HUB_OFFLINE=1`: если файлов не хватает, ошибка появится сразу, без попыток их скачать. Веса в кэше должны подходить устройству, на котором пойдет распознавание: для NVIDIA GPU на компьютере без GPU скачайте их с `--quantization fp16` (модели не из `gigaam-v4-*` - с `none`), а кэш с весами int8 на GPU используйте с `--quantization int8`. После обновления stt-ru скопируйте кэш заново: новой версии могут понадобиться другие файлы моделей.

stt-ru выключает телеметрию ONNX Runtime: идентификатор устройства не сохраняется, сведения об устройстве никуда не отправляются. Если в своей программе `onnxruntime` импортируется раньше `stt_ru`, задайте `ORT_DISABLE_TELEMETRY=1` сами.

## GPU и другие устройства { #devices }

По умолчанию модель работает на CPU через пакет `onnxruntime`. Для других устройств его заменяют другой сборкой ONNX Runtime: для NVIDIA GPU - той же версии, для DirectML - последней (onnx-asr работает с ONNX Runtime 1.18.1 и новее):

| Устройство | `--device` | Пакет | Условия |
| :--------- | :--------- | :---- | :------ |
| NVIDIA GPU | `cuda` | `onnxruntime-gpu` | CUDA 13 и cuDNN 9 для ONNX Runtime 1.31 и 1.32 |
| DirectML (Windows) | `directml` | `onnxruntime-directml` | Windows 10 и новее |
| Apple CoreML | `coreml` | `onnxruntime` для macOS | только явно: на этих моделях CoreML медленнее CPU |

Замена для NVIDIA GPU:

``` bash
pip show onnxruntime | grep Version    # версия, например 1.32.0
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.32.0
```

У моделей `nemo-parakeet-tdt-0.6b-v3` и `onnx-community/whisper-large-v3-turbo` исходные веса лежат в отдельном файле, и сборка ONNX Runtime для NVIDIA GPU не загружает его из кэша Hugging Face. Такую модель скачайте в каталог, повторные запуски берут ее оттуда:

``` bash
stt-ru transcribe call.wav -m nemo-parakeet-tdt-0.6b-v3 --model-dir models/parakeet
```

Установка или обновление stt-ru и его дополнений (`pip install "stt-ru[service]"`, `pip install -U stt-ru`) снова ставит `onnxruntime` поверх GPU-сборки, и распознавание молча переходит на CPU. Ставьте дополнения до замены и повторяйте замену после каждого обновления.

Требования сборок ONNX Runtime к драйверам и библиотекам - в [документации ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/). По умолчанию (`--device auto`) stt-ru берет доступные устройства в порядке приоритета ONNX Runtime - GPU раньше CPU, - кроме CoreML и TensorRT; недоступное устройство, указанное явно, - ошибка с подсказкой, какой пакет поставить. На выбранном устройстве работает модель распознавания, а поиск речи и разделение говорящих - на процессоре. Для NVIDIA GPU есть готовый [Docker-образ](docker.md#gpu).

## Установка с помощью `git`

Последняя версия из репозитория проекта:

``` bash
git clone https://github.com/SergeyShk/Speech-to-Text-Russian.git
cd Speech-to-Text-Russian
pip install ".[ffmpeg,service,eval]"
```

Для разработки удобнее [uv](https://docs.astral.sh/uv/): он создаст окружение со всеми зависимостями и инструментами разработки.

``` bash
uv sync --all-groups --no-group notebooks --all-extras
```

Порядок работы и проверки перед пул-реквестом описаны в [CONTRIBUTING.md](https://github.com/SergeyShk/Speech-to-Text-Russian/blob/master/CONTRIBUTING.md).
