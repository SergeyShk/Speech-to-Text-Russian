import numpy as np
import pytest
from onnx_asr.vad import VadFrameChunk, segment_chunks

from stt_ru.exceptions import ParameterError
from stt_ru.vad import VadOptions


def test_defaults():
    assert VadOptions().as_kwargs() == {
        "threshold": 0.5,
        "neg_threshold": 0.35,
        "min_speech_duration_ms": 190,
        "max_speech_duration_s": 20,
        "min_silence_duration_ms": 100,
        "speech_pad_ms": 30,
    }


@pytest.mark.parametrize(
    ("threshold", "neg_threshold"), [(0.45, 0.3), (0.16, 0.01), (0.15, 0.01), (0.1, 0.01)]
)
def test_implicit_neg_threshold(threshold, neg_threshold):
    assert VadOptions(threshold=threshold).as_kwargs()["neg_threshold"] == neg_threshold


@pytest.mark.parametrize(
    ("speech", "pad", "expected"), [(250, 50, 150), (100, 50, 0), (40, 30, 0)]
)
def test_min_speech_without_padding(speech, pad, expected):
    options = VadOptions(min_speech_duration_ms=speech, speech_pad_ms=pad).as_kwargs()
    assert options["min_speech_duration_ms"] == expected


@pytest.mark.parametrize(("frames", "found"), [(7, True), (5, False)])
def test_short_word(frames, found):
    """Слово в 224 мс вместе с запасом длиннее 250 мс, слово в 160 мс - короче"""
    step = 512
    probabilities = np.zeros((1, 60), dtype=np.float32)
    probabilities[0, 20 : 20 + frames] = 1
    length = probabilities.shape[1] * step
    chunk = VadFrameChunk(0, step, probabilities, np.array([60]), np.array([length]))
    spans = list(segment_chunks([chunk], 16_000, batch_size=1, **VadOptions().as_kwargs()))
    assert bool(spans) is found


def test_explicit_neg_threshold():
    assert VadOptions(neg_threshold=0.2).as_kwargs()["neg_threshold"] == 0.2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"threshold": 0}, "threshold должен быть от 0 до 1"),
        ({"threshold": 1}, "threshold должен быть от 0 до 1"),
        ({"neg_threshold": 0.6}, "neg_threshold должен быть от 0 до threshold"),
        ({"neg_threshold": 0}, "neg_threshold должен быть от 0 до threshold"),
        ({"min_speech_duration_ms": -1}, "min_speech_duration_ms не может быть отрицательным"),
        ({"min_silence_duration_ms": -1}, "min_silence_duration_ms не может быть отрицательным"),
        ({"speech_pad_ms": -1}, "speech_pad_ms не может быть отрицательным"),
        ({"max_speech_duration_s": 0}, "хотя бы на 1 с больше двух speech_pad_ms"),
        (
            {"max_speech_duration_s": 1, "speech_pad_ms": 500},
            r"max_speech_duration_s \(1 с\) должен быть хотя бы на 1 с больше двух "
            r"speech_pad_ms \(500 мс\)",
        ),
        ({"max_speech_duration_s": 1, "speech_pad_ms": 499}, "хотя бы на 1 с больше"),
        ({"max_speech_duration_s": 1.05, "speech_pad_ms": 500}, "хотя бы на 1 с больше"),
        ({"max_speech_duration_s": 0.99, "speech_pad_ms": 0}, "хотя бы на 1 с больше"),
    ],
)
def test_wrong_values(options, message):
    with pytest.raises(ParameterError, match=message):
        VadOptions(**options)


@pytest.mark.parametrize(("seconds", "pad"), [(2, 500), (1, 0)])
def test_pad_at_limit(seconds, pad):
    assert VadOptions(max_speech_duration_s=seconds, speech_pad_ms=pad).speech_pad_ms == pad


def test_parameter_error_is_value_error():
    assert issubclass(ParameterError, ValueError)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "name", ["threshold", "min_speech_duration_ms", "max_speech_duration_s", "speech_pad_ms"]
)
def test_not_finite(name, value):
    with pytest.raises(ParameterError, match=f"{name} должен быть конечным числом"):
        VadOptions(**{name: value})
