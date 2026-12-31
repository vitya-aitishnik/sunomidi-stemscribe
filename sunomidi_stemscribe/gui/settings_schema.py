"""Список настроек, которые обязаны быть в интерфейсе.

Отдельный модуль без Qt: покрытие проверяется тестом, который идёт и на Linux, где
PySide6 не импортируется. Список — это ровно аргументы ``Settings.from_cli``; если в
конфиг добавят новый ключ, тест упадёт и напомнит про диалог, а не владелец, который
обнаружит «в exe работает иначе».
"""

from __future__ import annotations

from typing import Final

#: Аргументы ``Settings.from_cli``, которые видит владелец. ``out`` подставляет окно,
#: а не человек, поэтому его здесь нет.
SETTING_FIELDS: Final[tuple[str, ...]] = (
    "preset",
    "model",
    "device",
    "jobs",
    "segment",
    "force",
    "candidates",
    "play_speed",
    "quantize",
    "quantize_percussion",
    "key_filter",
    "key_from_stems",
    "key_override",
    "drop_short",
    "split_basis",
    "split_duration",
    "stem_policies",
    "vibrato_filter",
    "vibrato_ratio",
    "vibrato_overlap",
    "vibrato_max_short_ms",
)

#: Поля, которые диалог показывает группой «Разделение и анализ».
ANALYSIS_FIELDS: Final[tuple[str, ...]] = (
    "preset",
    "model",
    "device",
    "jobs",
    "segment",
    "force",
    "candidates",
)

#: Поля группы «Чистка нот».
CLEANUP_FIELDS: Final[tuple[str, ...]] = (
    "play_speed",
    "quantize",
    "quantize_percussion",
    "key_filter",
    "key_from_stems",
    "key_override",
    "drop_short",
    "split_basis",
    "split_duration",
    "stem_policies",
)

#: Поля группы «Вибрато».
VIBRATO_FIELDS: Final[tuple[str, ...]] = (
    "vibrato_filter",
    "vibrato_ratio",
    "vibrato_overlap",
    "vibrato_max_short_ms",
)
