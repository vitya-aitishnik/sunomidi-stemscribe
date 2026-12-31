"""Покрытие настроек интерфейсом: каждый ключ ``Settings.from_cli`` — в диалоге."""

from __future__ import annotations

import inspect

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.gui.settings_schema import (
    ANALYSIS_FIELDS,
    CLEANUP_FIELDS,
    SETTING_FIELDS,
    VIBRATO_FIELDS,
)


def _from_cli_keys() -> set[str]:
    parameters = inspect.signature(Settings.from_cli).parameters
    return {name for name in parameters if name not in {"cls", "out"}}


def test_every_cli_option_is_in_the_schema() -> None:
    missing = _from_cli_keys() - set(SETTING_FIELDS)
    assert not missing, f"в интерфейсе нет настроек: {sorted(missing)}"


def test_schema_has_no_ghost_options() -> None:
    extra = set(SETTING_FIELDS) - _from_cli_keys()
    assert not extra, f"диалог предлагает несуществующие настройки: {sorted(extra)}"


def test_groups_cover_the_schema() -> None:
    grouped = set(ANALYSIS_FIELDS) | set(CLEANUP_FIELDS) | set(VIBRATO_FIELDS)
    assert grouped == set(SETTING_FIELDS)
    assert not (set(ANALYSIS_FIELDS) & set(CLEANUP_FIELDS))
    assert not (set(CLEANUP_FIELDS) & set(VIBRATO_FIELDS))
    assert not (set(ANALYSIS_FIELDS) & set(VIBRATO_FIELDS))
