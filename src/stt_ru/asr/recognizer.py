import contextlib
import os
import socket
import ssl
import sys
import threading
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast, get_args

import numpy as np
import onnx_asr
import onnxruntime as rt
from huggingface_hub.errors import LocalEntryNotFoundError
from onnx_asr.adapters import TextResultsAsrAdapter, TimestampedSegmentResult, VadAdapter
from onnx_asr.asr import Asr
from onnx_asr.model_specs import create_asr_resolver
from onnx_asr.utils import ModelFileNotFoundError, SampleRates

from ..audio.loader import Samples
from ..exceptions import AudioError, ModelError
from ..vad import VadOptions
from .padding import PaddedAsr

DEFAULT_MODEL = "gigaam-v4-e2e-rnnt"
GIGAAM_PREFIX = "gigaam-v4-"
DEFAULT_QUANTIZATION = "auto"
QUANTIZATIONS = ("auto", "int8", "fp16")
SAMPLE_RATES: tuple[int, ...] = get_args(SampleRates)
# Silero VAD нужно 36 мс; более короткие записи распознаются как пустые
MIN_DURATION = 0.05
# CoreML на моделях onnx-asr медленнее CPU и держит в памяти в разы больше; TensorRT из
# onnxruntime-gpu требует отдельно установленный TensorRT и долго собирает движки
EXCLUDED_PROVIDERS = (
    "CoreMLExecutionProvider",
    "AzureExecutionProvider",
    "TensorrtExecutionProvider",
    "NvTensorRTRTXExecutionProvider",
)
# У этих моделей нет весов int8: попытка их найти ходила бы в сеть при каждой загрузке
WITHOUT_INT8 = frozenset({"t-tech/t-one"})
# У этих моделей есть только int8, и onnx-asr загружает их вместо исходных весов
ONLY_INT8 = frozenset({"oruk/orukeet"})
# Файлы на Hugging Face обновляются: без ревизии результат зависел бы от даты загрузки
GIGAAM_REVISION = "8dc5855a691fb7f77081a46bf74c33980647c137"
VAD_REVISION = "4eb445749f1adca3812a6a971e870c7d344d733d"
CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
GPU_BATCH_SIZE = 4
# Короткое «угу» GigaAM принимает за английское «mm-hmm»; в шуме помогает только от 2 с
GIGAAM_MIN_DURATION = 2.0

# Имя провайдера ONNX Runtime или имя с параметрами: ("CUDAExecutionProvider", {"device_id": 1})
Provider = str | tuple[str, dict[str, Any]]
Found = list[tuple[float, float, str]]
Word = tuple[float, float, str]


_STDOUT_LOCK = threading.Lock()


@contextlib.contextmanager
def stdout_to_stderr() -> Iterator[None]:
    """
    Вывод stdout в stderr на время загрузки моделей

    Описание:
        redirect_stdout меняет sys.stdout на весь процесс, поэтому одновременные загрузки ждут
        друг друга: иначе последняя оставила бы его подмененным. Вывод других потоков на это
        время тоже уходит в stderr
    """
    with _STDOUT_LOCK, contextlib.redirect_stdout(sys.stderr):
        yield


def default_providers() -> list[str]:
    """
    Провайдеры ONNX Runtime по умолчанию

    Вывод:
        list[str]: Доступные провайдеры по приоритету, кроме CoreML, Azure и TensorRT
    """
    return [name for name in rt.get_available_providers() if name not in EXCLUDED_PROVIDERS]


def choose_quantization(model: str, providers: Sequence[Provider]) -> str | None:
    """
    Квантизация весов, подходящая устройству

    Аргументы:
        model (str): Имя модели onnx-asr
        providers (list[str | tuple[str, dict]]): Провайдеры ONNX Runtime по приоритету

    Вывод:
        str: Если первый провайдер - CUDA, "fp16" для моделей gigaam-v4-* и None (исходные веса)
            для остальных; для других провайдеров и моделей, у которых есть только int8, - "int8"

    Пример использования:
        >>> from stt_ru.asr.recognizer import choose_quantization
        >>> choose_quantization("gigaam-v4-e2e-rnnt", ["CPUExecutionProvider"])
        'int8'
        >>> choose_quantization("gigaam-v4-e2e-rnnt", ["CUDAExecutionProvider"])
        'fp16'
        >>> choose_quantization("t-tech/t-one", ["CUDAExecutionProvider"]) is None
        True
    """
    # Энкодер int8 на CUDA в 15-20 раз медленнее исходного
    first = providers[0] if providers else CPU_PROVIDER
    name = first if isinstance(first, str) else first[0]
    if name != CUDA_PROVIDER or model in ONLY_INT8:
        return "int8"
    return "fp16" if model.startswith(GIGAAM_PREFIX) else None


def model_revision(model: str) -> str | None:
    """
    Ревизия файлов модели на Hugging Face

    Аргументы:
        model (str): Имя модели onnx-asr

    Вывод:
        str: Хеш коммита для моделей gigaam-v4-*; None - последняя ревизия

    Пример использования:
        >>> from stt_ru.asr.recognizer import model_revision
        >>> model_revision("gigaam-v4-e2e-rnnt")
        '8dc5855a691fb7f77081a46bf74c33980647c137'
        >>> model_revision("t-tech/t-one") is None
        True
    """
    return GIGAAM_REVISION if model.startswith(GIGAAM_PREFIX) else None


def is_unavailable(error: BaseException | None) -> bool:
    """
    Не нашлись ли файлы модели из-за сети: в кэше их нет, а скачать не удалось

    Аргументы:
        error (Exception): Ошибка загрузки модели

    Вывод:
        bool: True, если среди причин ошибки есть сбой сети или нехватка файлов в кэше
    """
    # TransportError - общий предок сетевых ошибок httpx и httpx2, а какая из них установлена,
    # зависит от версии huggingface_hub. hf_xet сообщает об обрыве обычным RuntimeError
    network = (
        LocalEntryNotFoundError,
        ConnectionError,
        TimeoutError,
        socket.gaierror,
        ssl.SSLError,
    )
    while error is not None:
        names = [cls.__name__ for cls in type(error).__mro__]
        if isinstance(error, network) or "TransportError" in names:
            return True
        if isinstance(error, RuntimeError) and "CAS Client Error" in str(error):
            return True
        cause = error.__cause__
        # Сетевая библиотека может оставить системную ошибку только в контексте. Но там же
        # бывает прошлая попытка onnx-asr - поиск в кэше, и о сети она ничего не говорит
        if cause is None and not isinstance(error.__context__, ModelFileNotFoundError):
            cause = error.__context__
        error = cause
    return False


def load_failure(error: Exception) -> str:
    """
    Причина, по которой не загрузилась модель

    Аргументы:
        error (Exception): Ошибка загрузки модели

    Вывод:
        str: Текст ошибки с пояснениями onnx-asr, без точки в конце; если дело в сети,
            то и об этом
    """
    # onnx-asr сообщает о пустом кэше как об отсутствующем файле, а саму ошибку оставляет причиной
    cause = error.__cause__
    reason = cause if isinstance(cause, LocalEntryNotFoundError) else error
    text = " ".join([str(reason), *getattr(error, "__notes__", [])])
    text = text.replace("\n", " ").removesuffix(".")
    if is_unavailable(error):
        return f"файлов нет в кэше, а скачать их не удалось: {text}"
    return text


class Recognizer:
    """
    Распознавание речи моделью onnx-asr с поиском речи Silero VAD

    Описание:
        Модель задается именем onnx-asr: gigaam-v4-e2e-rnnt (по умолчанию), gigaam-v4-rnnt,
        t-tech/t-one, alphacep/vosk-model-ru, onnx-community/whisper-large-v3-turbo и другие.
        При первом использовании модель скачивается с Hugging Face в его кэш, дальше
        загружается из кэша. Ревизия файлов GigaAM и Silero VAD закреплена (см. model_revision).
        Если весов int8 нет у модели или в каталоге model_dir, загружаются исходные веса
        с предупреждением.
        Silero VAD на любом устройстве работает на процессоре

    Аргументы:
        model (str): Имя модели onnx-asr
        quantization (str): Квантизация весов: "int8", "fp16", None - исходные веса
            или "auto" (см. choose_quantization)
        model_dir (str): Каталог с файлами модели; если каталога нет, модель скачивается в него
        providers (list[str | tuple[str, dict]]): Провайдеры ONNX Runtime по приоритету, например
            ["CUDAExecutionProvider"] или с параметрами [("CUDAExecutionProvider",
            {"device_id": 1})]; None - default_providers()
        vad (VadOptions): Параметры поиска речи; None - значения по умолчанию

    Исключения:
        ModelError: Если модель не поддерживается, ее файлы повреждены
            или ее не удалось скачать

    Атрибуты:
        model (str): Имя модели
        quantization (str): Квантизация загруженных весов; None - исходные веса
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        quantization: str | None = DEFAULT_QUANTIZATION,
        model_dir: str | os.PathLike[str] | None = None,
        providers: Sequence[Provider] | None = None,
        vad: VadOptions | None = None,
    ) -> None:
        self.model = model
        self._model_dir = None if model_dir is None else Path(model_dir)
        # onnx-asr сам создает каталог при загрузке, а из готового читает без сети
        self._local = self._model_dir is not None and self._model_dir.is_dir()
        self._providers: list[Provider] = [
            *(default_providers() if providers is None else providers)
        ]
        if quantization == DEFAULT_QUANTIZATION:
            quantization = choose_quantization(model, self._providers)
        elif quantization is None and model in ONLY_INT8:
            quantization = "int8"
        self.quantization = quantization
        self._options = rt.SessionOptions()
        # Без этого ONNX Runtime пишет в stderr предупреждения о разбиении графа по провайдерам
        self._options.log_severity_level = 3
        # ONNX Runtime печатает в stdout ошибку провайдера, если переходит на запасной,
        # а stdout - для результата распознавания
        with stdout_to_stderr():
            asr, silero = self._load_all(quantization)
        # Диапазон int8 считается по всей пачке: рядом с длинным фрагментом короткий
        # распознается пустым. На CPU пачка к тому же медленнее
        single = self.quantization == "int8" or _runs_on_cpu(asr.asr)
        self._batch_size = 1 if single else GPU_BATCH_SIZE
        if model.startswith(GIGAAM_PREFIX):
            asr.asr = PaddedAsr(asr.asr, GIGAAM_MIN_DURATION)
        self._asr = asr.with_vad(silero, **(vad or VadOptions()).as_kwargs())

    def _load_all(self, quantization: str | None) -> tuple[TextResultsAsrAdapter, VadAdapter]:
        try:
            asr = self._load_weights(quantization)
        except Exception as error:
            variant = f" с квантизацией {self.quantization}" if self.quantization else ""
            raise ModelError(
                f"Не удалось загрузить модель {self.model}{variant}: "
                f"{load_failure(error)}{self._hint(error)}"
            ) from error
        try:
            # Вызов на каждые 32 мс записи: на GPU он вдвое дольше, чем на CPU
            silero = onnx_asr.load_vad(
                "silero",
                revision=VAD_REVISION,
                sess_options=self._options,
                providers=[CPU_PROVIDER],
            )
        except Exception as error:
            raise ModelError(f"Не удалось загрузить Silero VAD: {load_failure(error)}") from error
        return asr, silero

    def _hint(self, error: Exception) -> str:
        if is_unavailable(error):
            if self._model_dir is not None:
                return ""
            return ". Если в кэше есть веса с другой квантизацией, укажите ее"
        if not isinstance(error, ModelFileNotFoundError):
            return ""
        if self._model_dir is not None:
            return (
                ". Проверьте модель и квантизацию; если загрузка в каталог прервалась, удалите его"
            )
        return ". Таких весов у модели нет, или в кэше не все ее файлы и нужна сеть"

    def _load_weights(self, quantization: str | None) -> TextResultsAsrAdapter:
        if quantization != "int8":
            return self._load(quantization)
        if self.model in WITHOUT_INT8:
            self._use_original(f"У модели {self.model}")
            return self._load(None)
        try:
            return self._load(quantization)
        except ModelFileNotFoundError as error:
            # Без сети неизвестно, есть ли у модели int8
            if is_unavailable(error):
                raise
            self.quantization = None
            try:
                asr = self._load_original()
            except ModelFileNotFoundError:
                # Исходных весов тоже нет: дело не в int8, а в неполном кэше
                self.quantization = quantization
                raise error from None
        self._use_original(
            f"В каталоге {self._model_dir}" if self._local else f"У модели {self.model}"
        )
        return asr

    def _load_original(self) -> TextResultsAsrAdapter:
        if self._model_dir is not None and not self._local:
            # Каталог уже создан попыткой загрузить int8, и onnx-asr больше не скачивал бы в него
            create_asr_resolver(
                self.model,
                local_dir=self._model_dir,
                revision=model_revision(self.model),
                offline=False,
            ).resolve_model()
        return self._load(None)

    def _use_original(self, place: str) -> None:
        warnings.warn(f"{place} нет весов int8, загружаются исходные веса", stacklevel=5)
        self.quantization = None

    def _load(self, quantization: str | None) -> TextResultsAsrAdapter:
        return onnx_asr.load_model(
            self.model,
            self._model_dir,
            revision=model_revision(self.model),
            quantization=quantization,
            sess_options=self._options,
            providers=self._providers,
        )

    def recognize(self, waveforms: Sequence[Samples], sample_rate: int) -> list[Found]:
        """
        Распознавание одноканальных записей одной частоты

        Аргументы:
            waveforms (list[numpy.ndarray]): Одномерные массивы отсчетов float32
            sample_rate (int): Частота дискретизации, Гц, одна из SAMPLE_RATES

        Вывод:
            list[list[tuple[float, float, str]]]: Для каждой записи фрагменты речи:
                начало и конец в секундах и текст; записи короче MIN_DURATION - без фрагментов

        Исключения:
            AudioError: Если модель не принимает такую частоту дискретизации
        """
        return [
            [(segment.start, segment.end, segment.text) for segment in result]
            for result in self._run(self._asr, waveforms, sample_rate)
        ]

    def recognize_words(
        self, waveforms: Sequence[Samples], sample_rate: int
    ) -> list[list[tuple[float, float, str, list[Word] | None]]]:
        """
        Распознавание со временем слов

        Описание:
            Как recognize, но у каждого фрагмента есть еще его слова. Слова не отличаются от текста
            фрагмента, кроме лишних пробелов. Конец слова - начало следующего, у последнего -
            конец фрагмента

        Аргументы:
            waveforms (list[numpy.ndarray]): Одномерные массивы отсчетов float32
            sample_rate (int): Частота дискретизации, Гц, одна из SAMPLE_RATES

        Вывод:
            list[list[tuple]]: Для каждой записи фрагменты речи: начало и конец в секундах, текст
                и список слов (начало, конец, слово); вместо списка None, если модель
                не сообщает время слов

        Исключения:
            AudioError: Если модель не принимает такую частоту дискретизации
        """
        return [
            [(segment.start, segment.end, segment.text, _words(segment)) for segment in result]
            for result in self._run(self._asr.with_timestamps(), waveforms, sample_rate)
        ]

    def _run(
        self, adapter: Any, waveforms: Sequence[Samples], sample_rate: int
    ) -> list[list[Any]]:
        if sample_rate not in SAMPLE_RATES:
            raise AudioError(
                f"Частота {sample_rate} Гц не поддерживается, допустимые: "
                + ", ".join(map(str, SAMPLE_RATES))
            )
        found: list[list[Any]] = [[] for _ in waveforms]
        # Один NaN или inf превращает в <unk> текст всей пачки фрагментов
        waveforms = [
            waveform
            if np.isfinite(waveform).all()
            else np.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0)
            for waveform in waveforms
        ]
        audible = [
            index
            for index, waveform in enumerate(waveforms)
            if len(waveform) >= MIN_DURATION * sample_rate
        ]
        if audible:
            results = adapter.recognize(
                [waveforms[index] for index in audible],
                sample_rate=cast(SampleRates, sample_rate),
                batch_size=self._batch_size,
            )
            for position, segment in results:
                found[audible[position]].append(segment)
        return found


def _runs_on_cpu(asr: Asr) -> bool:
    # Если запрошенное устройство не запустилось, ONNX Runtime переходит на процессор
    sessions = [item for item in vars(asr).values() if isinstance(item, rt.InferenceSession)]
    return all(session.get_providers()[0] == CPU_PROVIDER for session in sessions)


def _words(segment: TimestampedSegmentResult) -> list[Word] | None:
    if not segment.tokens or not segment.timestamps:
        return None
    letters = [
        (letter, moment)
        for token, moment in zip(segment.tokens, segment.timestamps, strict=True)
        for letter in token
        if not letter.isspace()
    ]
    # onnx-asr убирает пробел перед знаками препинания: границы слов берутся из текста
    words = segment.text.split()
    if not words or "".join(letter for letter, _ in letters) != "".join(words):
        return None
    moments = []
    position = 0
    for word in words:
        moments.append(segment.start + letters[position][1])
        position += len(word)
    ends = [*moments[1:], segment.end]
    return [
        (min(begin, segment.end), min(finish, segment.end), word)
        for begin, finish, word in zip(moments, ends, words, strict=True)
    ]
