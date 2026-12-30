"""Главное окно: верхняя полоса, список дорожек, пианоролл, прогресс и лог.

Раскладка повторяет выбранный макет: слева дорожки с галочками «оставить»,
в центре пианоролл, снизу прогресс. Кнопка запуска пока подключается к
конвейеру только через ``PipelineWorker`` — сама логика распознавания живёт
в :mod:`stemscribe.pipeline`, окно её не дублирует.
"""
from __future__ import annotations

from pathlib import Path

import pretty_midi
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .pianoroll import PianoRoll, RollNote
from .theme import ACCENT, BORDER, PANEL, TEXT_DIM, track_color


class ToggleDot(QCheckBox):
    """Галочка «оставить»: рисуем сами, чтобы был виден крестик, а не пустой квадрат."""

    def __init__(self, checked: bool = True) -> None:
        super().__init__()
        self.setChecked(checked)
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        from PySide6.QtGui import QColor, QPainter, QPen

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        on = self.isChecked()
        painter.setPen(QPen(QColor(ACCENT if on else BORDER), 1.2))
        painter.setBrush(QColor(ACCENT if on else "transparent"))
        painter.drawRoundedRect(1, 1, 13, 13, 3, 3)
        if on:
            painter.setPen(QPen(QColor("#1a1208"), 1.8))
            painter.drawLine(4, 8, 7, 11)
            painter.drawLine(7, 11, 12, 5)


class TrackRow(QWidget):
    """Строка дорожки: галочка «оставить», цветная точка, имя и число нот."""

    def __init__(self, stem: str, notes: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stem = stem
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(8)

        self.check = ToggleDot(True)
        dot = QLabel()
        dot.setFixedSize(9, 9)
        color = track_color(stem).name()
        dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        name = QLabel(stem)
        count = QLabel(str(notes))
        count.setStyleSheet(f"color: {TEXT_DIM};")
        layout.addWidget(self.check)
        layout.addWidget(dot)
        layout.addWidget(name, 1)
        layout.addWidget(count)


class MainWindow(QMainWindow):
    """Окно приложения: выбор файла, настройки, пианоролл, запуск и прогресс."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("stemscribe — песня в MIDI")
        self.resize(1280, 820)
        self._song: Path | None = None
        self._midi: Path | None = None
        self._rows: list[TrackRow] = []

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(12)
        outer.addWidget(self._build_topbar())
        outer.addWidget(self._build_body(), 1)
        outer.addWidget(self._build_bottom())

    # --- сборка ---------------------------------------------------------

    def _build_topbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        title = QLabel("Suno → MIDI")
        title.setObjectName("title")

        self.file_chip = QLabel("файл не выбран")
        self.file_chip.setObjectName("badge")
        self.bpm_chip = QLabel("BPM —")
        self.bpm_chip.setObjectName("badge")
        self.key_chip = QLabel("лад —")
        self.key_chip.setObjectName("badge")

        self.open_button = QPushButton("Выбрать файл")
        self.open_button.clicked.connect(self.pick_file)
        self.run_button = QPushButton("Запустить")
        self.run_button.setObjectName("primary")
        self.run_button.setEnabled(False)

        layout.addWidget(title)
        layout.addSpacing(6)
        layout.addWidget(self.file_chip)
        layout.addWidget(self.bpm_chip)
        layout.addWidget(self.key_chip)
        layout.addStretch(1)
        layout.addWidget(self.open_button)
        layout.addWidget(self.run_button)
        return bar

    def _build_body(self) -> QWidget:
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # левая колонка
        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(268)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 12, 10, 12)
        left_layout.setSpacing(6)
        heading = QLabel("Дорожки")
        heading.setStyleSheet("font-weight: 600;")
        left_layout.addWidget(heading)

        self.track_box = QVBoxLayout()
        self.track_box.setSpacing(2)
        left_layout.addLayout(self.track_box)
        left_layout.addSpacing(10)
        left_layout.addStretch(1)

        self.candidates_check = QCheckBox("Кандидатный файл")
        self.vibrato_label = QLabel("Вибрато 2.0×")
        self.vibrato_label.setStyleSheet(f"color: {TEXT_DIM};")
        self.vibrato_slider = QSlider(Qt.Orientation.Horizontal)
        self.vibrato_slider.setRange(10, 80)
        self.vibrato_slider.setValue(20)
        self.vibrato_slider.valueChanged.connect(
            lambda value: self.vibrato_label.setText(f"Вибрато {value / 10:.1f}×")
        )
        left_layout.addWidget(self.candidates_check)
        left_layout.addWidget(self.vibrato_label)
        left_layout.addWidget(self.vibrato_slider)

        right = QFrame()
        right.setObjectName("panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 10, 10, 10)
        self.roll = PianoRoll()
        self.roll.setStyleSheet(f"border: 1px solid {BORDER}; border-radius: 8px;")
        right_layout.addWidget(self.roll, 1)

        layout.addWidget(left)
        layout.addWidget(right, 1)
        return body

    def _build_bottom(self) -> QWidget:
        bottom = QWidget()
        layout = QHBoxLayout(bottom)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(320)
        self.log = QLabel("Готов к работе")
        self.log.setStyleSheet(f"color: {TEXT_DIM};")
        self.export_button = QPushButton("Открыть папку с MIDI")
        self.export_button.setEnabled(False)
        layout.addWidget(self.progress)
        layout.addWidget(self.log, 1)
        layout.addWidget(self.export_button)
        return bottom

    # --- данные ---------------------------------------------------------

    def pick_file(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "Выберите песню", "", "Аудио (*.mp3 *.wav *.flac *.ogg)"
        )
        if name:
            self.set_song(Path(name))

    def set_song(self, song: Path) -> None:
        self._song = song
        self.file_chip.setText(f"{song.name} · {song.stat().st_size / 1e6:.1f} МБ")
        self.run_button.setEnabled(True)
        self.log.setText(f"Выбран файл: {song.name}")

    def set_analysis(self, bpm: float, key: str) -> None:
        self.bpm_chip.setText(f"{bpm:.2f} BPM")
        self.key_chip.setText(key)

    def load_midi(self, path: Path) -> None:
        """Показать готовый MIDI: дорожки, ноты, длительность."""
        midi = pretty_midi.PrettyMIDI(str(path))
        notes: list[RollNote] = []
        counts: dict[str, int] = {}
        for instrument in midi.instruments:
            stem = instrument.name or "track"
            for note in instrument.notes:
                notes.append(RollNote(stem=stem, pitch=note.pitch,
                                      start=note.start, end=note.end,
                                      velocity=note.velocity))
            counts[stem] = len(instrument.notes)

        while self.track_box.count():
            item = self.track_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows = []
        for stem in sorted(counts):
            row = TrackRow(stem, counts[stem])
            self._rows.append(row)
            self.track_box.addWidget(row)

        self.roll.set_notes(notes, sorted(counts), midi.get_end_time())
        self.file_chip.setText(f"{path.name} · {len(notes)} нот")
        self._midi = path
        self.export_button.setEnabled(True)
        self.log.setText(f"{path.name}: {len(notes)} нот в {len(counts)} дорожках")

    def set_progress(self, value: int, message: str = "") -> None:
        self.progress.setValue(max(0, min(100, value)))
        if message:
            self.log.setText(message)
