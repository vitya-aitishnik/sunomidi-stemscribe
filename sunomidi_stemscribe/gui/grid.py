"""Сетка и привязка пианоролла: чистые функции без Qt.

Доля (beat) — четвертная нота, её длина ``60 / BPM`` секунд из ``meta.json``;
если BPM нет, берётся 120.  Шаг привязки выбирается по зуму: чем крупнее
масштаб (больше пикселей на долю), тем мельче шаг — 1/4, 1/8, 1/16 или 1/32.

Здесь только арифметика, поэтому шаг и привязку можно проверить тестами без
окна и без звука.
"""

from __future__ import annotations

from typing import Final

DEFAULT_BPM: Final[float] = 120.0

#: Делители доли, доступные привязке: 1/4 (целая доля) ... 1/32.
SNAP_DENOMINATORS: Final[tuple[int, ...]] = (4, 8, 16, 32)

#: Границы «пикселей на долю» между шагами привязки.
ZOOM_THRESHOLDS: Final[tuple[int, int, int]] = (24, 48, 96)

#: Минимальная длина ноты: короче не бывает ни одна половинка при делении.
MIN_NOTE_LENGTH: Final[float] = 0.01


def beat_seconds(bpm: float | None) -> float:
    """Длина одной доли в секундах; без BPM — 120."""
    try:
        value = float(bpm) if bpm is not None else DEFAULT_BPM
    except (TypeError, ValueError):
        value = DEFAULT_BPM
    if value <= 0:
        value = DEFAULT_BPM
    return 60.0 / value


def snap_seconds(bpm: float | None, denominator: int) -> float:
    """Шаг привязки в секундах для доли ``1/denominator``.

    Четвертная нота (``1/4``) равна одной доле; ``1/8`` — половине доли,
    ``1/16`` — четверти, ``1/32`` — восьмой.
    """
    den = max(int(denominator), 1)
    return beat_seconds(bpm) * 4.0 / den


def denominator_for_zoom(px_per_beat: float) -> int:
    """Шаг привязки по зуму: сколько пикселей приходится на одну долю."""
    first, second, third = ZOOM_THRESHOLDS
    if px_per_beat < first:
        return 4
    if px_per_beat < second:
        return 8
    if px_per_beat < third:
        return 16
    return 32


def snap_value(seconds: float, step: float) -> float:
    """Ближайшая линия сетки с шагом ``step``; без шага — как есть."""
    if step <= 0:
        return max(0.0, float(seconds))
    return round(round(float(seconds) / step) * step, 6)


def snap_floor(seconds: float, step: float) -> float:
    """Линия сетки не правее ``seconds``."""
    if step <= 0:
        return max(0.0, float(seconds))
    return round(int(float(seconds) / step + 1e-9) * step, 6)


def snap_ceil(seconds: float, step: float) -> float:
    """Линия сетки не левее ``seconds``."""
    if step <= 0:
        return max(0.0, float(seconds))
    ratio = float(seconds) / step
    whole = int(ratio)
    if ratio - whole > 1e-9:
        whole += 1
    return round(whole * step, 6)


def clamp(value: float, low: float, high: float) -> float:
    """Значение в отрезке; если отрезок пуст — нижняя граница."""
    if high < low:
        return low
    return max(low, min(high, float(value)))
