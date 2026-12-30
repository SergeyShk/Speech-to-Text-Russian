from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from onnx_asr.asr import Asr, TimestampedResult


class PaddedAsr(Asr):
    """
    Модель, которая получает короткие фрагменты дополненными тишиной

    Описание:
        Фрагмент короче наименьшей длительности дополняется тишиной поровну с двух сторон.
        Время токенов отсчитывается от начала исходного фрагмента

    Аргументы:
        asr (Asr): Модель onnx-asr
        min_duration (float): Наименьшая длительность, с
    """

    def __init__(self, asr: Asr, min_duration: float) -> None:
        self._asr = asr
        self._samples = int(min_duration * asr._get_sample_rate())

    def _get_sample_rate(self) -> Literal[8_000, 16_000]:  # type: ignore[override]
        return self._asr._get_sample_rate()

    def recognize_batch(
        self, waveforms: NDArray[np.float32], waveforms_len: NDArray[np.int64], /, **kwargs: Any
    ) -> Iterator[TimestampedResult]:
        """
        Распознавание пачки фрагментов

        Аргументы:
            waveforms (numpy.ndarray): Фрагменты по строкам, дополненные справа до общей длины
            waveforms_len (numpy.ndarray): Длины фрагментов в отсчетах
            **kwargs: Параметры модели

        Вывод:
            Iterator[TimestampedResult]: Результаты в порядке фрагментов
        """
        before = np.maximum(self._samples - waveforms_len, 0) // 2
        padded = np.zeros(
            (len(waveforms), max(waveforms.shape[1], self._samples)), dtype=waveforms.dtype
        )
        for row, waveform, start, length in zip(
            padded, waveforms, before, waveforms_len, strict=True
        ):
            row[start : start + length] = waveform[:length]
        results = self._asr.recognize_batch(
            padded, np.maximum(waveforms_len, self._samples), **kwargs
        )
        for result, start in zip(results, before, strict=True):
            shift = float(start) / self._get_sample_rate()
            yield replace(
                result,
                timestamps=_shifted(result.timestamps, shift),
                end_timestamps=_shifted(result.end_timestamps, shift),
            )


def _shifted(moments: list[float] | None, shift: float) -> list[float] | None:
    return None if moments is None else [max(moment - shift, 0.0) for moment in moments]
