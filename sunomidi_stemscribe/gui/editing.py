"""Правка нот без Qt: разделить, удлинить с привязкой, сдвинуть.

Функции работают с любым dataclass-нотой, у которой есть ``start``, ``end``,
``pitch`` (``RollNote`` и тестовая заготовка подходят), и возвращают новые
объекты через ``dataclasses.replace`` — исходная нота не меняется.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TypeVar

from .grid import MIN_NOTE_LENGTH, clamp, snap_value

NoteT = TypeVar("NoteT")


def split_note(
    note: NoteT, cut: float, min_length: float = MIN_NOTE_LENGTH
) -> tuple[NoteT, NoteT] | None:
    """Разделить ноту на две в точке ``cut``; ``None``, если резать нечего.

    Обе половинки сохраняют высоту, velocity, дорожку и флаги; длина каждой
    не меньше ``min_length``, поэтому точка разреза прижимается внутрь ноты.
    """
    start = float(note.start)
    end = float(note.end)
    if end - start < 2 * min_length:
        return None
    cut = clamp(float(cut), start + min_length, end - min_length)
    cut = round(cut, 6)
    if cut <= start or cut >= end:
        return None
    left = replace(note, start=start, end=cut)
    right = replace(note, start=cut, end=end)
    return left, right


def resize_note(
    note: NoteT,
    new_end: float,
    *,
    step: float = 0.0,
    duration: float | None = None,
    min_length: float = MIN_NOTE_LENGTH,
) -> NoteT:
    """Нота с новым концом: с привязкой к шагу и не короче ``min_length``."""
    start = float(note.start)
    end = float(new_end)
    if step > 0:
        end = snap_value(end, step)
    end = max(end, start + min_length)
    if duration is not None:
        end = min(end, max(float(duration), start + min_length))
    return replace(note, end=round(end, 6))


def move_note(
    note: NoteT,
    new_start: float,
    *,
    step: float = 0.0,
    duration: float | None = None,
    min_length: float = MIN_NOTE_LENGTH,
) -> NoteT:
    """Сдвинуть ноту, сохранив длину; с привязкой старта к шагу."""
    length = max(float(note.end) - float(note.start), min_length)
    start = float(new_start)
    if step > 0:
        start = snap_value(start, step)
    if duration is not None:
        start = min(start, max(float(duration) - length, 0.0))
    start = max(0.0, start)
    return replace(note, start=round(start, 6), end=round(start + length, 6))
