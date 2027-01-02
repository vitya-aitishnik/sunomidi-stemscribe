"""Оформление окна: тёмная палитра, цвета дорожек и мелкие помощники.

Цвета взяты не на глаз: у каждой дорожки свой оттенок, чтобы на пианоролле
и в списке слева одна и та же дорожка читалась одинаково. Палитра тёмная —
окно живёт рядом с DAW, а не в офисе.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import QApplication

#: Логотип и иконка приложения лежат рядом с кодом окна (и попадают в exe как data).
ASSETS = Path(__file__).resolve().parent / "assets"

BACKGROUND = "#14161a"
PANEL = "#1b1e24"
PANEL_ALT = "#20242b"
BORDER = "#2b3038"
TEXT = "#e6e8ec"
TEXT_DIM = "#9aa1ad"
ACCENT = "#f08a3c"
ACCENT_DARK = "#c96f28"

#: Дорожка -> цвет. Порядок совпадает с порядком дорожек в файле.
TRACK_COLORS: dict[str, str] = {
    "drums": "#e3b341",
    "bass": "#5b9bd5",
    "guitar": "#7bc47f",
    "other.chords": "#b07cc6",
    "other.lead": "#d98cb3",
    "other.pad": "#8f86d8",
    "other": "#b07cc6",
    "piano": "#5fc6c2",
    "vocals": "#8b93a1",
}


def track_color(stem: str) -> QColor:
    """Цвет дорожки: у ``guitar.lead`` берётся от ``guitar``."""
    if stem in TRACK_COLORS:
        return QColor(TRACK_COLORS[stem])
    base = stem.split(".")[0]
    return QColor(TRACK_COLORS.get(base, "#8b93a1"))


def apply_theme(app: QApplication) -> None:
    """Тёмная тема целиком, без системных светлых вставок."""
    app.setStyle("Fusion")
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    app.setStyleSheet(
        f"""
        QWidget {{ background: {BACKGROUND}; color: {TEXT}; }}
        QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER};
                        border-radius: 10px; }}
        QLabel#title {{ font-size: 17px; font-weight: 600; }}
        QLabel#dim {{ color: {TEXT_DIM}; }}
        QLabel#badge {{ background: {PANEL_ALT}; border: 1px solid {BORDER};
                        border-radius: 8px; padding: 3px 9px; color: {TEXT}; }}
        QPushButton#primary {{ background: {ACCENT}; color: #1a1208; border: none;
                               border-radius: 8px; padding: 9px 20px;
                               font-weight: 600; }}
        QPushButton#primary:hover {{ background: #ffa45c; }}
        QPushButton#primary:disabled {{ background: #5a4634; color: #9a8b7c; }}
        QPushButton#trackbtn {{ background: {PANEL_ALT}; border: 1px solid {BORDER};
                                border-radius: 5px; padding: 0; color: {TEXT_DIM};
                                font-size: 10px; }}
        QPushButton#trackbtn:checked {{ background: {ACCENT}; border: 1px solid {ACCENT};
                                        color: #1a1208; font-weight: 600; }}
        QComboBox {{ background: {PANEL_ALT}; border: 1px solid {BORDER};
                     border-radius: 6px; padding: 2px 6px; color: {TEXT}; }}
        QComboBox:disabled {{ color: {TEXT_DIM}; }}
        QCheckBox {{ spacing: 7px; }}
        QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px;
                                border: 1px solid {BORDER};
                                background: {PANEL_ALT}; }}
        QCheckBox::indicator:checked {{ background: {ACCENT};
                                        border: 1px solid {ACCENT}; }}
        QProgressBar {{ background: {PANEL_ALT}; border: 1px solid {BORDER};
                        border-radius: 6px; height: 8px; text-align: center;
                        color: {TEXT_DIM}; }}
        QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
        QSlider::groove:horizontal {{ height: 4px; background: {BORDER};
                                      border-radius: 2px; }}
        QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px;
                                      background: {ACCENT}; }}
        QPlainTextEdit {{ background: {PANEL}; border: 1px solid {BORDER};
                          border-radius: 8px; color: {TEXT_DIM}; }}
        """
    )


def app_icon() -> QIcon:
    """Иконка приложения: ``icon.png`` для окна, ``icon.ico`` — для exe."""
    for name in ("icon.png", "icon.ico"):
        path = ASSETS / name
        if path.is_file():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return QIcon()


def logo_pixmap(height: int = 34) -> QPixmap | None:
    """Логотип sunomidi для верхней панели; ``None``, если файла нет."""
    path = ASSETS / "logo.png"
    if not path.is_file():
        return None
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return None
    return pixmap.scaledToHeight(height, Qt.TransformationMode.SmoothTransformation)
