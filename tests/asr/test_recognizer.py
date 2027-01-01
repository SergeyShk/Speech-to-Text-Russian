import re
import socket
import ssl

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from onnx_asr.adapters import SegmentResult, TimestampedSegmentResult
from onnx_asr.utils import ModelFileNotFoundError, ModelNotSupportedError

from stt_ru.asr import DEFAULT_MODEL, SAMPLE_RATES, Recognizer, recognizer
from stt_ru.asr.padding import PaddedAsr
from stt_ru.exceptions import AudioError, ModelError
from stt_ru.vad import VadOptions


class FakeSession:
    def __init__(self, provider):
        self.providers = [provider, "CPUExecutionProvider"]

    def get_providers(self):
        return self.providers


class FakeModel:
    def __init__(self):
        self._encoder = FakeSession("CPUExecutionProvider")
        self._decoder = FakeSession("CPUExecutionProvider")

    def _get_sample_rate(self):
        return 16_000


class FakeAdapter:
    def __init__(self):
        self.asr = FakeModel()
        self.vad = None
        self.vad_options = None
        self.calls = []
        self.batch_sizes = []
        self.timed = []

    def with_vad(self, vad, **options):
        self.vad = vad
        self.vad_options = options
        return self

    def with_timestamps(self):
        adapter = FakeAdapter()
        adapter.recognize = lambda waveforms, *, sample_rate, batch_size: (
            (index, segment) for index in range(len(waveforms)) for segment in self.timed
        )
        return adapter

    def recognize(self, waveforms, *, sample_rate, batch_size):
        self.calls.append((waveforms, sample_rate))
        self.batch_sizes.append(batch_size)
        return (
            (index, segment)
            for index, w in enumerate(waveforms)
            for segment in (
                SegmentResult(0.5, 1.25, f"Алло {len(w)}."),
                SegmentResult(2.0, 2.5, ""),
            )
        )


@pytest.fixture
def fake(monkeypatch):
    adapter = FakeAdapter()
    loads = {"model": []}

    def load_model(model, path=None, **kwargs):
        loads["model"].append((model, path, kwargs))
        return adapter

    def load_vad(model="silero", **kwargs):
        loads["vad"] = (model, kwargs)
        return "silero"

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    monkeypatch.setattr(recognizer.onnx_asr, "load_vad", load_vad)
    monkeypatch.setattr(
        recognizer.rt,
        "get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "NvTensorRTRTXExecutionProvider",
            "CoreMLExecutionProvider",
            "AzureExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    return adapter, loads


def test_defaults(fake):
    adapter, loads = fake
    asr = Recognizer()
    ((model, path, kwargs),) = loads["model"]
    assert (asr.model, model, path) == (DEFAULT_MODEL, "gigaam-v4-e2e-rnnt", None)
    assert asr.quantization == kwargs["quantization"] == "fp16"
    assert kwargs["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert kwargs["sess_options"].log_severity_level == 3
    assert loads["vad"][0] == "silero"
    assert loads["vad"][1]["providers"] == ["CPUExecutionProvider"]
    assert kwargs["revision"] == recognizer.model_revision(DEFAULT_MODEL)
    assert loads["vad"][1]["revision"] == recognizer.VAD_REVISION
    assert adapter.vad == "silero"
    assert adapter.vad_options == VadOptions().as_kwargs()


@pytest.mark.parametrize("model", ["gigaam-v4-e2e-rnnt", "gigaam-v4-ctc"])
def test_pinned_revision(fake, model):
    _, loads = fake
    Recognizer(model)
    ((_, _, kwargs),) = loads["model"]
    assert re.fullmatch("[0-9a-f]{40}", kwargs["revision"])


@pytest.mark.parametrize("model", ["org/model", "istupakov/gigaam-v4-onnx", "gigaam-v2-ctc"])
def test_latest_revision(fake, model):
    _, loads = fake
    Recognizer(model)
    ((_, _, kwargs),) = loads["model"]
    assert kwargs["revision"] is None


@pytest.mark.parametrize(
    ("model", "padded"),
    [
        ("gigaam-v4-e2e-rnnt", True),
        ("gigaam-v4-ctc", True),
        ("gigaam-v2-ctc", False),
        ("t-tech/t-one", False),
    ],
)
def test_short_fragments_padded(fake, model, padded):
    """Короткие фрагменты дополняются тишиной только для моделей gigaam-v4-*"""
    adapter, _ = fake
    Recognizer(model)
    assert isinstance(adapter.asr, PaddedAsr) is padded


def test_default_providers(fake):
    assert recognizer.default_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_load_output_goes_to_stderr(fake, monkeypatch, capsys):
    adapter, _ = fake

    def load_model(model, path=None, **kwargs):
        print("EP Error: libnvinfer.so.10: cannot open shared object file")
        return adapter

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    Recognizer()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "EP Error" in captured.err


def test_arguments(fake, tmp_path):
    adapter, loads = fake
    vad = VadOptions(min_silence_duration_ms=300)
    Recognizer(
        "t-tech/t-one",
        quantization=None,
        model_dir=str(tmp_path),
        providers=["CoreMLExecutionProvider"],
        vad=vad,
    )
    ((model, path, kwargs),) = loads["model"]
    assert (model, path, kwargs["quantization"]) == ("t-tech/t-one", tmp_path, None)
    assert kwargs["providers"] == ["CoreMLExecutionProvider"]
    assert loads["vad"][1]["providers"] == ["CPUExecutionProvider"]
    assert adapter.vad_options["min_silence_duration_ms"] == 300


@pytest.mark.parametrize(
    ("model", "provider", "quantization"),
    [
        ("gigaam-v4-e2e-rnnt", "CPUExecutionProvider", "int8"),
        ("gigaam-v4-e2e-rnnt", "CUDAExecutionProvider", "fp16"),
        ("gigaam-v4-ctc", "CUDAExecutionProvider", "fp16"),
        ("gigaam-v2-ctc", "CUDAExecutionProvider", None),
        ("t-tech/t-one", "CUDAExecutionProvider", None),
        ("oruk/orukeet", "CUDAExecutionProvider", "int8"),
        ("org/model", "DmlExecutionProvider", "int8"),
        ("gigaam-v4-ctc", ("CUDAExecutionProvider", {"device_id": 1}), "fp16"),
        ("gigaam-v4-ctc", ("CoreMLExecutionProvider", {}), "int8"),
    ],
)
def test_quantization_by_device(fake, recwarn, model, provider, quantization):
    """Веса по умолчанию зависят от первого провайдера"""
    _, loads = fake
    asr = Recognizer(model, providers=[provider, "CPUExecutionProvider"])
    ((_, _, kwargs),) = loads["model"]
    assert asr.quantization == kwargs["quantization"] == quantization
    assert not recwarn.list


@pytest.mark.parametrize("quantization", ["int8", "fp16", None])
def test_explicit_quantization_on_gpu(fake, quantization):
    _, loads = fake
    asr = Recognizer(quantization=quantization, providers=["CUDAExecutionProvider"])
    ((_, _, kwargs),) = loads["model"]
    assert asr.quantization == kwargs["quantization"] == quantization


def test_only_int8(fake):
    """onnx-asr вместо исходных весов загружает int8, если других у модели нет"""
    _, loads = fake
    asr = Recognizer("oruk/orukeet", quantization=None, providers=["CUDAExecutionProvider"])
    ((_, _, kwargs),) = loads["model"]
    assert asr.quantization == kwargs["quantization"] == "int8"
    assert asr._batch_size == 1


def test_quantization_fallback(fake, monkeypatch):
    _, loads = fake
    load = recognizer.onnx_asr.load_model

    def load_model(model, path=None, **kwargs):
        if kwargs["quantization"] == "int8":
            raise ModelFileNotFoundError("model?int8.onnx", "/cache")
        return load(model, path, **kwargs)

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.warns(UserWarning, match="У модели org/model нет весов int8") as caught:
        asr = Recognizer("org/model", providers=["CPUExecutionProvider"])
    assert caught[0].filename == __file__
    assert asr.quantization is None
    assert [kwargs["quantization"] for _, _, kwargs in loads["model"]] == [None]


def test_quantization_fallback_after_cache_miss(fake, monkeypatch):
    """Сначала onnx-asr ищет int8 в кэше: промах кэша не говорит, что нет сети"""

    def load_model(model, path=None, **kwargs):
        if kwargs["quantization"] != "int8":
            return fake[0]
        try:
            raise unavailable()
        except ModelFileNotFoundError:
            raise ModelFileNotFoundError("model?int8.onnx", "/cache")  # noqa: B904

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.warns(UserWarning, match="нет весов int8"):
        assert Recognizer("org/model", providers=["CPUExecutionProvider"]).quantization is None


def test_quantization_fallback_to_new_directory(fake, monkeypatch, tmp_path):
    """Каталог создает попытка загрузить int8: исходные веса все равно скачиваются"""
    directory = tmp_path / "model"
    downloads = []

    class Resolver:
        def __init__(self, model, **kwargs):
            downloads.append((model, kwargs))

        def resolve_model(self):
            (directory / "model.onnx").touch()

    def load_model(model, path=None, **kwargs):
        path.mkdir(exist_ok=True)
        if kwargs["quantization"] == "int8" or not (path / "model.onnx").exists():
            raise ModelFileNotFoundError("model.onnx", path)
        return fake[0]

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    monkeypatch.setattr(recognizer, "create_asr_resolver", Resolver)
    with pytest.warns(UserWarning, match="У модели org/model нет весов int8"):
        asr = Recognizer("org/model", model_dir=directory, providers=["CPUExecutionProvider"])
    assert asr.quantization is None
    assert downloads == [
        ("org/model", {"local_dir": directory, "revision": None, "offline": False})
    ]
    with pytest.warns(UserWarning, match=f"В каталоге {re.escape(str(directory))} нет весов int8"):
        asr = Recognizer("org/model", model_dir=directory, providers=["CPUExecutionProvider"])
    assert asr.quantization is None
    assert len(downloads) == 1


def test_broken_original_weights(fake, monkeypatch, recwarn):
    """Не загрузились исходные веса: об int8, которых у модели нет, ошибка не говорит"""

    def load_model(model, path=None, **kwargs):
        if kwargs["quantization"] == "int8":
            raise ModelFileNotFoundError("model?int8.onnx", "/cache")
        raise BrokenModelFileError("Protobuf parsing failed.")

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=r"модель org/model: Protobuf parsing failed$"):
        Recognizer("org/model", providers=["CPUExecutionProvider"])
    assert not recwarn.list


def test_incomplete_cache(fake, monkeypatch, recwarn):
    """Без сети в кэше нет ни int8, ни исходных весов: это не отсутствие int8 у модели"""
    quantizations = []

    def load_model(model, path=None, **kwargs):
        quantizations.append(kwargs["quantization"])
        raise ModelFileNotFoundError(f"encoder {kwargs['quantization']}", "/cache")

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(
        ModelError,
        match=r"с квантизацией int8: File 'encoder int8' not found in path '/cache'\. "
        r"Таких весов у модели нет, или в кэше не все ее файлы и нужна сеть$",
    ):
        Recognizer(providers=["CPUExecutionProvider"])
    assert quantizations == ["int8", None]
    assert not recwarn.list


def unavailable():
    error = ModelFileNotFoundError("<missing files in local snapshot>", "org/model")
    error.__cause__ = LocalEntryNotFoundError("сеть недоступна")
    return error


def test_no_fallback_without_network(fake, monkeypatch, recwarn):
    """Сбой сети не принимается за отсутствие весов int8"""
    quantizations = []

    def load_model(model, path=None, **kwargs):
        quantizations.append(kwargs["quantization"])
        raise unavailable()

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(
        ModelError,
        match=r"модель org/model с квантизацией int8: файлов нет в кэше, а скачать их "
        r"не удалось: сеть недоступна\. Если в кэше есть веса с другой квантизацией, укажите ее$",
    ):
        Recognizer("org/model", providers=["CPUExecutionProvider"])
    assert quantizations == ["int8"]
    assert not recwarn.list


def test_model_without_int8_not_searched(fake):
    _, loads = fake
    with pytest.warns(UserWarning, match="У модели t-tech/t-one нет весов int8"):
        asr = Recognizer("t-tech/t-one", providers=["CPUExecutionProvider"])
    assert asr.quantization is None
    assert [kwargs["quantization"] for _, _, kwargs in loads["model"]] == [None]


def test_explicit_quantization_without_fallback(fake, monkeypatch):
    def load_model(model, path=None, **kwargs):
        raise ModelFileNotFoundError("model?fp16.onnx", "/cache")

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=r"модель m с квантизацией fp16: .*Таких весов"):
        Recognizer("m", quantization="fp16")


def test_model_dir_without_fallback(fake, monkeypatch, tmp_path, recwarn):
    def load_model(model, path=None, **kwargs):
        raise ModelFileNotFoundError("model?int8.onnx", path)

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(
        ModelError,
        match=r"с квантизацией int8: File 'model\?int8.onnx' .*'\. Проверьте модель и квантизацию",
    ):
        Recognizer("m", model_dir=tmp_path, providers=["CPUExecutionProvider"])
    assert not recwarn.list


def test_no_fallback_without_quantization(monkeypatch):
    def load_model(model, path=None, **kwargs):
        raise ModelFileNotFoundError("model.onnx", "/models")

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=r"модель m: File 'model.onnx' not found"):
        Recognizer("m", quantization=None)


def test_recognize(fake):
    adapter, _ = fake
    waveforms = [np.zeros(8000, dtype=np.float32), np.ones(4000, dtype=np.float32)]
    found = Recognizer().recognize(waveforms, 8000)
    assert found == [
        [(0.5, 1.25, "Алло 8000."), (2.0, 2.5, "")],
        [(0.5, 1.25, "Алло 4000."), (2.0, 2.5, "")],
    ]
    ((passed, rate),) = adapter.calls
    assert rate == 8000
    assert [w.tolist() for w in passed] == [w.tolist() for w in waveforms]


def test_recognize_replaces_non_finite_samples(fake):
    adapter, _ = fake
    waveform = np.zeros(8000, dtype=np.float32)
    waveform[1:4] = [np.nan, np.inf, -np.inf]
    Recognizer().recognize([waveform], 8000)
    ((passed, _),) = adapter.calls
    assert passed[0][:5].tolist() == [0.0, 0.0, 1.0, -1.0, 0.0]


def test_recognize_nothing(fake):
    adapter, _ = fake
    assert Recognizer().recognize([], 16000) == []
    assert adapter.calls == []


def test_short_waveforms(fake):
    adapter, _ = fake
    short = np.zeros(399, dtype=np.float32)
    long = np.zeros(400, dtype=np.float32)
    found = Recognizer().recognize([short, long, short], 8000)
    assert found == [[], [(0.5, 1.25, "Алло 400."), (2.0, 2.5, "")], []]
    ((passed, _),) = adapter.calls
    assert [len(w) for w in passed] == [400]


@pytest.mark.parametrize(
    ("quantization", "provider", "size"),
    [
        ("int8", "CPUExecutionProvider", 1),
        ("int8", "CUDAExecutionProvider", 1),
        (None, "CPUExecutionProvider", 1),
        (None, "CUDAExecutionProvider", 4),
        ("fp16", "CUDAExecutionProvider", 4),
    ],
)
def test_batch_size(fake, monkeypatch, quantization, provider, size):
    adapter, _ = fake
    monkeypatch.setattr(recognizer.rt, "InferenceSession", FakeSession)
    adapter.asr._encoder = FakeSession(provider)
    asr = Recognizer(quantization=quantization, providers=[provider, "CPUExecutionProvider"])
    asr.recognize([np.zeros(8000, dtype=np.float32)], 8000)
    assert adapter.batch_sizes == [size]


@pytest.mark.parametrize("quantization", ["auto", "fp16", None])
def test_batch_size_without_gpu(fake, monkeypatch, quantization):
    """Запрошена CUDA, но сессии работают на процессоре: фрагменты распознаются по одному"""
    adapter, _ = fake
    monkeypatch.setattr(recognizer.rt, "InferenceSession", FakeSession)
    asr = Recognizer(
        quantization=quantization, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    asr.recognize([np.zeros(8000, dtype=np.float32)], 8000)
    assert adapter.batch_sizes == [1]


def test_interleaved_results(fake, monkeypatch):
    adapter, _ = fake
    pairs = [(1, "б"), (0, "а"), (1, "в")]
    monkeypatch.setattr(
        adapter,
        "recognize",
        lambda waveforms, **kwargs: ((i, SegmentResult(0.0, 1.0, t)) for i, t in pairs),
    )
    short = np.zeros(1, dtype=np.float32)
    long = np.zeros(8000, dtype=np.float32)
    found = Recognizer().recognize([short, long, long], 8000)
    assert [[text for _, _, text in segments] for segments in found] == [[], ["а"], ["б", "в"]]


def test_only_short_waveforms(fake):
    adapter, _ = fake
    assert Recognizer().recognize([np.zeros(1, dtype=np.float32)], 16000) == [[]]
    assert adapter.calls == []


@pytest.mark.parametrize("rate", [12000, 96000])
def test_unsupported_sample_rate(fake, rate):
    with pytest.raises(AudioError, match=f"Частота {rate} Гц не поддерживается"):
        Recognizer().recognize([np.zeros(10, dtype=np.float32)], rate)


def test_sample_rates():
    assert 8000 in SAMPLE_RATES
    assert 16000 in SAMPLE_RATES


def test_unsupported_model(monkeypatch):
    def load_model(model, path=None, **kwargs):
        raise ModelNotSupportedError(model)

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(
        ModelError, match="Не удалось загрузить модель unknown с квантизацией int8"
    ):
        Recognizer("unknown")


class BrokenModelFileError(Exception):
    pass


@pytest.mark.parametrize(
    "error",
    [OSError("сеть недоступна"), ValueError("bad repo id"), BrokenModelFileError("protobuf")],
)
def test_load_errors(monkeypatch, error):
    def load_model(model, path=None, **kwargs):
        raise error

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=f"модель gigaam-v4-e2e-rnnt: {error}") as raised:
        Recognizer(quantization=None)
    assert raised.value.__cause__ is error


class WrappedNetworkError(Exception):
    """Ошибка сетевой библиотеки: системная - ее причина"""


@pytest.mark.parametrize(
    "cause",
    [
        ConnectionRefusedError(61, "Connection refused"),
        socket.gaierror(-3, "DNS"),
        TimeoutError("timed out"),
        ssl.SSLError("certificate verify failed"),
    ],
)
@pytest.mark.parametrize("hidden", [False, True])
def test_network_error(monkeypatch, cause, hidden):
    def load_model(model, path=None, **kwargs):
        try:
            raise cause
        except OSError as error:
            raise WrappedNetworkError("нет\nсоединения.") from None if hidden else error

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(
        ModelError, match=r"файлов нет в кэше, а скачать их не удалось: нет соединения\. Если"
    ):
        Recognizer(quantization="fp16")


class TransportError(Exception):
    """Общий предок сетевых ошибок httpx"""


class RemoteProtocolError(TransportError):
    pass


@pytest.mark.parametrize(
    ("error", "network"),
    [
        (RemoteProtocolError("Server disconnected"), True),
        (RuntimeError("Task error: CAS Client Error: error sending request"), True),
        (RuntimeError("Task error: No space left on device"), False),
    ],
)
def test_interrupted_download(monkeypatch, error, network):
    """При обрыве посреди загрузки системной ошибки среди причин нет"""

    def load_model(model, path=None, **kwargs):
        raise error

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError) as raised:
        Recognizer(quantization="fp16")
    assert ("скачать их не удалось" in str(raised.value)) is network
    assert ("Если в кэше есть веса с другой квантизацией" in str(raised.value)) is network


@pytest.mark.parametrize(
    ("error", "text"), [(ConnectionResetError("обрыв"), "обрыв"), (None, "сеть недоступна")]
)
def test_network_error_with_model_dir(monkeypatch, tmp_path, error, text):
    """Ни о весах в кэше, ни о повторной загрузке каталога при сбое сети не говорится"""

    def load_model(model, path=None, **kwargs):
        raise error or unavailable()

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=rf"скачать их не удалось: {text}$"):
        Recognizer(model_dir=tmp_path / "new")


def test_notes_shown(monkeypatch):
    """onnx-asr пишет в заметках, какая версия ONNX Runtime нужна"""

    def load_model(model, path=None, **kwargs):
        error = BrokenModelFileError("External data path validation failed")
        error.add_note("Try ONNX Runtime >=1.32.0.")
        raise error

    monkeypatch.setattr(recognizer.onnx_asr, "load_model", load_model)
    with pytest.raises(ModelError, match=r"validation failed Try ONNX Runtime >=1\.32\.0$"):
        Recognizer()


def test_vad_load_error(fake, monkeypatch):
    def load_vad(model="silero", **kwargs):
        raise OSError("нет сети")

    monkeypatch.setattr(recognizer.onnx_asr, "load_vad", load_vad)
    with pytest.raises(ModelError, match=r"Не удалось загрузить Silero VAD: нет сети$"):
        Recognizer()


def test_vad_not_in_cache(fake, monkeypatch):
    def load_vad(model="silero", **kwargs):
        raise unavailable()

    monkeypatch.setattr(recognizer.onnx_asr, "load_vad", load_vad)
    with pytest.raises(
        ModelError,
        match=r"Silero VAD: файлов нет в кэше, а скачать их не удалось: сеть недоступна$",
    ):
        Recognizer()


def timed(tokens, moments, text=None, start=1.0, end=3.0):
    text = "".join(tokens).strip() if text is None else text
    return TimestampedSegmentResult(start, end, text, moments, tokens)


class TestWords:
    def words(self, fake, *segments):
        adapter, _ = fake
        adapter.timed = list(segments)
        return Recognizer().recognize_words([np.zeros(8000, dtype=np.float32)], 8000)[0]

    def test_tokens_grouped(self, fake):
        tokens = [" На", "та", "лья", ",", " бла", "го", " ", "дарю"]
        moments = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        ((start, end, text, words),) = self.words(
            fake, timed(tokens, moments, "Наталья, благо дарю")
        )
        assert (start, end, text) == (1.0, 3.0, "Наталья, благо дарю")
        assert words == [(1.0, 1.4, "Наталья,"), (1.4, 1.7, "благо"), (1.7, 3.0, "дарю")]

    def test_space_before_sign_removed_from_text(self, fake):
        tokens = [" Он", " —", " вр", "ач."]
        ((_, _, text, words),) = self.words(fake, timed(tokens, [0.0, 0.5, 1.0, 1.5], "Он— врач."))
        assert text == "Он— врач."
        assert words == [(1.0, 2.0, "Он—"), (2.0, 3.0, "врач.")]

    def test_space_tokens(self, fake):
        ((_, _, _, words),) = self.words(
            fake, timed(["да", " ", "нет", " "], [0.0, 0.5, 1.0, 1.5], "да нет")
        )
        assert words == [(1.0, 2.0, "да"), (2.0, 3.0, "нет")]

    def test_clipped_to_fragment(self, fake):
        ((_, _, _, words),) = self.words(fake, timed([" да", " нет"], [0.0, 5.0], "да нет"))
        assert words == [(1.0, 3.0, "да"), (3.0, 3.0, "нет")]

    @pytest.mark.parametrize(
        ("tokens", "moments", "text"),
        [
            (None, None, "да"),
            ([" да"], None, "да"),
            ([], [], "да"),
            ([" да"], [0.0], "другое"),
            ([" "], [0.0], ""),
        ],
    )
    def test_without_times(self, fake, tokens, moments, text):
        ((_, _, found, words),) = self.words(
            fake, TimestampedSegmentResult(1.0, 3.0, text, moments, tokens)
        )
        assert (found, words) == (text, None)

    def test_rate_checked(self, fake):
        with pytest.raises(AudioError, match="Частота 7000 Гц"):
            Recognizer().recognize_words([np.zeros(8000, dtype=np.float32)], 7000)
