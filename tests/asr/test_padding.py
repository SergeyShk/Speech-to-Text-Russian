import numpy as np
import pytest
from onnx_asr.asr import TimestampedResult

from stt_ru.asr.padding import PaddedAsr


class FakeModel:
    def __init__(self, *results, rate=16_000):
        self.results = results
        self.rate = rate
        self.calls = []

    def _get_sample_rate(self):
        return self.rate

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.calls.append((waveforms, waveforms_len, kwargs))
        return iter(self.results)


def recognize(model, waveforms, lengths, **kwargs):
    results = list(PaddedAsr(model, 0.8).recognize_batch(waveforms, np.array(lengths), **kwargs))
    ((padded, padded_len, passed),) = model.calls
    return results, padded, padded_len.tolist(), passed


def test_short_fragment_centered():
    """Короткий фрагмент дополняется тишиной поровну с двух сторон"""
    model = FakeModel(TimestampedResult("Угу."))
    ones = np.ones((1, 6400), dtype=np.float32)
    (result,), padded, lengths, kwargs = recognize(model, ones, [6400], language="ru")
    assert result.text == "Угу."
    assert (padded.shape, padded.dtype, lengths) == ((1, 12_800), np.float32, [12_800])
    assert np.flatnonzero(padded[0]).tolist() == list(range(3200, 9600))
    assert kwargs == {"language": "ru"}


def test_long_fragment_unchanged():
    model = FakeModel(TimestampedResult("Да.", [0.1], ["Да."], end_timestamps=[0.3]))
    waveforms = np.ones((1, 16_000), dtype=np.float32)
    (result,), padded, lengths, _ = recognize(model, waveforms, [16_000])
    assert result == model.results[0]
    assert np.array_equal(padded, waveforms)
    assert lengths == [16_000]


def test_mixed_batch():
    """В пачке дополняется только короткий фрагмент, порядок результатов сохраняется"""
    model = FakeModel(
        TimestampedResult("Угу.", [0.25], ["Угу."]), TimestampedResult("Да.", [0.25], ["Да."])
    )
    waveforms = np.ones((2, 16_000), dtype=np.float32)
    waveforms[0, 9600:] = 0
    results, padded, lengths, _ = recognize(model, waveforms, [9600, 16_000])
    assert padded.shape == (2, 16_000)
    assert lengths == [12_800, 16_000]
    assert np.flatnonzero(padded[0]).tolist() == list(range(1600, 11_200))
    assert padded[1].all()
    assert [result.text for result in results] == ["Угу.", "Да."]
    assert [result.timestamps for result in results] == [pytest.approx([0.15]), [0.25]]


@pytest.mark.parametrize("rate", [8_000, 16_000])
def test_times_from_fragment_start(rate):
    """Время токенов отсчитывается от начала исходного фрагмента и не бывает отрицательным"""
    model = FakeModel(
        TimestampedResult("угу", [0.1, 0.3], ["у", "гу"], end_timestamps=[0.3, 0.5]), rate=rate
    )
    waveforms = np.ones((1, rate * 4 // 10), dtype=np.float32)
    (result,), *_ = recognize(model, waveforms, [rate * 4 // 10])
    assert result.timestamps == pytest.approx([0.0, 0.1])
    assert result.end_timestamps == pytest.approx([0.1, 0.3])
    assert result.tokens == ["у", "гу"]


def test_without_times():
    model = FakeModel(TimestampedResult("угу"))
    (result,), *_ = recognize(model, np.ones((1, 100), dtype=np.float32), [100])
    assert (result.timestamps, result.end_timestamps) == (None, None)


def test_sample_rate():
    assert PaddedAsr(FakeModel(rate=8_000), 0.8)._get_sample_rate() == 8_000
