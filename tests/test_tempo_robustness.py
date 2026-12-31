"""Темп: доминирующая доля вместо медианы всех интервалов.

Повод — реальный случай: заготовка владельца из DAW (120 BPM) определялась
как 136.36, потому что в сетке рядом с долями 0.50 с стояли дубли по 0.08 с
и сдвинутая группа 0.42 с. Медиана по всей выборке попадала в 0.44 с.
"""

from __future__ import annotations

from pathlib import Path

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


# ---------- сверка с перкуссией ----------

def test_reconcile_agreement_prefers_percussion() -> None:
    from sunomidi_stemscribe.tempo_check import _reconcile_tempo

    bpm, source, note = _reconcile_tempo(120.4, 120.0)
    assert bpm == pytest.approx(120.0)
    assert source == "both"
    assert note == ""


def test_reconcile_disagreement_takes_percussion() -> None:
    """Реальный случай: микс 136.36, перкуссия 120 — верим перкуссии."""
    from sunomidi_stemscribe.tempo_check import _reconcile_tempo

    bpm, source, note = _reconcile_tempo(136.36, 120.0)
    assert bpm == pytest.approx(120.0)
    assert source == "percussion"
    assert "не совпали" in note


def test_reconcile_double_time_stays_in_range() -> None:
    """Микс 260 (вне разумного), перкуссия 130 — берём 130 и помечаем уровень."""
    from sunomidi_stemscribe.tempo_check import _reconcile_tempo

    bpm, source, note = _reconcile_tempo(260.0, 130.0)
    assert bpm == pytest.approx(130.0)
    assert source == "percussion"
    assert "double-time" in note


def test_reconcile_without_percussion_keeps_mix() -> None:
    from sunomidi_stemscribe.tempo_check import _reconcile_tempo

    bpm, source, note = _reconcile_tempo(95.0, 0.0)
    assert bpm == pytest.approx(95.0)
    assert source == "mix"
    assert note == ""


def test_percussive_pass_on_silence_is_empty() -> None:
    """Тишина не должна ломать анализ: возвращаются нули, темп остаётся по миксу."""
    import numpy as np

    from sunomidi_stemscribe.tempo_check import _percussive_pass

    samples = np.zeros(22050, dtype=np.float32)
    bpm, beats, downbeats = _percussive_pass(samples, 22050, "cpu", Path("/tmp"), None)
    assert bpm == 0.0
    assert beats == [] and downbeats == []
