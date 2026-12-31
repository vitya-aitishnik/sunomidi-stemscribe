"""Темп: доминирующая доля вместо медианы всех интервалов.

Повод — реальный случай: заготовка владельца из DAW (120 BPM) определялась
как 136.36, потому что в сетке рядом с долями 0.50 с стояли дубли по 0.08 с
и сдвинутая группа 0.42 с. Медиана по всей выборке попадала в 0.44 с.
"""

from __future__ import annotations

import pytest

from sunomidi_stemscribe.rhythm import (
    MIN_BEAT_INTERVAL,
    _bpm_from_beats,
    _clean_beats,
    _dominant_period,
)


def _grid(period: float, count: int, start: float = 0.0) -> list[float]:
    return [start + i * period for i in range(count)]


def test_clean_beats_drops_doubles() -> None:
    beats = [0.0, 0.08, 0.5, 0.58, 1.0, 1.5]
    assert _clean_beats(beats) == [0.0, 0.5, 1.0, 1.5]


def test_clean_beats_keeps_real_grid() -> None:
    grid = _grid(0.2, 10)  # 300 BPM — быстро, но это настоящие доли
    assert _clean_beats(grid) == pytest.approx(grid)


def test_dominant_period_ignores_minority_clusters() -> None:
    intervals = [0.5] * 84 + [0.42] * 35 + [0.58] * 33 + [0.08] * 60
    assert _dominant_period(intervals) == pytest.approx(0.5)


def test_bpm_survives_tracker_noise() -> None:
    """120 BPM, но трекер вставил дубли и сдвинутую группу — ответ должен быть 120."""
    beats = _grid(0.5, 60)
    noisy: list[float] = []
    for index, beat in enumerate(beats):
        noisy.append(beat)
        if index % 4 == 0:  # каждый четвёртый удар дал дребезг в 80 мс
            noisy.append(beat + 0.08)
    noisy = sorted(noisy)
    assert _bpm_from_beats(noisy) == pytest.approx(120.0, abs=0.01)


def test_bpm_of_fast_track_is_not_halved_by_short_cluster() -> None:
    """34 мс дубли не должны тянуть темп вниз: 174 BPM (драм-н-бейс)."""
    period = 60 / 174
    beats = _grid(period, 80)
    beats = sorted(beats + [b + MIN_BEAT_INTERVAL / 2 for b in beats[:20]])
    assert _bpm_from_beats(beats) == pytest.approx(174.0, abs=0.5)


def test_single_interval_still_works() -> None:
    assert _bpm_from_beats([0.0, 0.5]) == pytest.approx(120.0)


def test_one_beat_raises() -> None:
    from sunomidi_stemscribe.errors import AnalysisError

    with pytest.raises(AnalysisError):
        _bpm_from_beats([1.0])
