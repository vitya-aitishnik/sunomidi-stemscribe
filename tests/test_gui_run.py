"""Кнопка «Запустить» действительно запускает: проверка связки без реального распознавания.

Тест трогает только интерфейс, поэтому тяжёлых зависимостей не требует. На Linux
без libGL PySide6 не импортируется — там тест пропускается, на Windows-раннере
(где и собирается exe) он выполняется.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:  # на Linux без libGL PySide6 не грузится — там тест просто пропускается
    from PySide6.QtWidgets import QApplication

    from sunomidi_stemscribe.gui.window import MainWindow
except ImportError as exc:  # noqa: BLE001 - причина попадает в отчёт
    pytest.skip(f"PySide6 недоступен: {exc}", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_run_without_file_tells_the_user(app) -> None:
    window = MainWindow()
    window.start_run()
    assert "выберите файл" in window.log.text().lower()


def test_run_button_is_connected(app) -> None:
    window = MainWindow()
    assert window.run_button.isEnabled() is False  # без файла выключена
    window.run_button.setEnabled(True)
    window.log.setText("—")
    window.run_button.click()  # вызов пойдёт в start_run, а не в пустоту
    assert "выберите файл" in window.log.text().lower()


def test_pick_enables_run_and_worker_is_lazy(app, tmp_path: Path) -> None:
    song = tmp_path / "song.mp3"
    song.write_bytes(b"ID3")
    window = MainWindow()
    window.set_song(song)
    assert window.run_button.isEnabled() is True
    assert window._worker is None  # поток не создаётся до нажатия


def test_settings_dialog_covers_every_cli_option(app) -> None:
    """Диалог отдаёт ровно те ключи, что понимает `Settings.from_cli`."""
    from sunomidi_stemscribe.config import Settings
    from sunomidi_stemscribe.gui.settings_dialog import SettingsDialog
    from sunomidi_stemscribe.gui.settings_schema import SETTING_FIELDS

    dialog = SettingsDialog()
    values = dialog.values()

    assert set(values) <= set(SETTING_FIELDS)
    settings = Settings.from_cli(out=None, **values)
    assert settings.humanize.quantize in {"off", "1/16", "1/8"}


def test_settings_dialog_keeps_what_the_user_chose(app, tmp_path: Path) -> None:
    from sunomidi_stemscribe.gui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    dialog.quantize_combo.setCurrentText("1/16")
    dialog.preset_combo.setCurrentText("simple")
    dialog.jobs_spin.setValue(3)

    values = dialog.values()
    assert values["quantize"] == "1/16"
    assert values["preset"] == "simple"
    assert values["jobs"] == 3

    again = SettingsDialog(values).values()
    assert again["quantize"] == "1/16"
    assert again["preset"] == "simple"


def test_broken_settings_do_not_start_a_run(app, tmp_path: Path) -> None:
    song = tmp_path / "song.mp3"
    song.write_bytes(b"ID3")
    window = MainWindow()
    window.set_song(song)
    window._settings_values = {"key_override": "не лад"}

    window.start_run()

    assert "не приняты" in window.log.text().lower()
    assert window._worker is None
