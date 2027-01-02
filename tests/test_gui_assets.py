"""Иконка и логотип приложения: файлы на месте, читаются Qt и стоят в окне."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "sunomidi_stemscribe" / "gui" / "assets"


def test_asset_files_exist() -> None:
    for name in ("icon.ico", "icon.png", "logo.png"):
        path = ASSETS / name
        assert path.is_file(), path
        assert path.stat().st_size > 1000


def test_ico_has_expected_header_and_sizes() -> None:
    data = (ASSETS / "icon.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind) == (0, 1)
    assert count >= 5
    sizes = {data[6 + i * 16] or 256 for i in range(count)}
    assert {16, 32, 48, 256} <= sizes


def test_window_uses_icon_and_logo() -> None:
    try:
        from PySide6.QtWidgets import QApplication, QLabel
    except ImportError as exc:  # noqa: BLE001 - на Linux без libGL PySide6 не грузится
        pytest.skip(f"PySide6 недоступен: {exc}")

    from sunomidi_stemscribe.gui import theme
    from sunomidi_stemscribe.gui.window import MainWindow

    _app = QApplication.instance() or QApplication([])
    assert not theme.app_icon().isNull()
    pixmap = theme.logo_pixmap(34)
    assert pixmap is not None and pixmap.height() == 34

    window = MainWindow()
    try:
        assert not window.windowIcon().isNull()
        brand = window.findChild(QLabel, "brand")
        assert brand is not None
        shown = brand.pixmap()
        assert shown is not None and not shown.isNull()
    finally:
        window.close()
