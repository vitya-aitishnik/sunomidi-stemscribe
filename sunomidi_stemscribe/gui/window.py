"""Главное окно: верхняя полоса, дорожки, пианоролл, правка нот, экспорт.

Раскладка повторяет выбранный макет: слева дорожки с галочками «оставить»,
в центре пианоролл, снизу прогресс. Логика распознавания живёт в
:mod:`sunomidi_stemscribe.pipeline`, логика записи файла — в :mod:`sunomidi_stemscribe.gui.export`;
окно их только вызывает.
"""
from __future__ import annotations

import traceback
from pathlib import Path

import pretty_midi
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import export
from .pianoroll import PianoRoll, RollNote
from .settings_dialog import SettingsDialog
from .theme import ACCENT, BORDER, TEXT_DIM, track_color
from ..config import Settings
from ..runtime import log_line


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
        self.count = QLabel(str(notes))
        self.count.setStyleSheet(f"color: {TEXT_DIM};")
        layout.addWidget(self.check)
        layout.addWidget(dot)
        layout.addWidget(name, 1)
        layout.addWidget(self.count)


class RunWorker(QThread):
    """Пайплайн в отдельном потоке: окно не замирает, прогресс идёт в GUI.

    Тяжёлые стадии (Demucs, basic-pitch) занимают минуты, поэтому запуск из
    обработчика кнопки напрямую подвесил бы окно. Сигналы Qt доставляются в
    поток интерфейса, оттуда и обновляются полоса и подпись.
    """

    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, song: Path, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._song = song
        self._settings = settings

    def run(self) -> None:  # noqa: D401 - тело потока
        try:
            from ..pipeline import Pipeline

            pipeline = Pipeline(self._settings, progress=self.progress.emit)
            self.done.emit(pipeline.run(self._song))
        except BaseException:  # noqa: BLE001 - поток не должен молча умирать
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    """Окно приложения: выбор файла, настройки, пианоролл, правка и экспорт."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("sunomidi — песня в MIDI")
        self.resize(1280, 840)
        self._song: Path | None = None
        self._midi: Path | None = None
        self._rows: list[TrackRow] = []
        self._worker: RunWorker | None = None
        #: настройки, выбранные в диалоге: аргументы ``Settings.from_cli``.
        self._settings_values: dict = {}

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(12)
        outer.addWidget(self._build_topbar())
        outer.addWidget(self._build_body(), 1)
        outer.addWidget(self._build_bottom())

        self.roll.notes_changed.connect(self._refresh_stats)
        self.roll.selection_changed.connect(self._refresh_stats)

    # --- сборка ---------------------------------------------------------

    def _build_topbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        title = QLabel("sunomidi")
        title.setObjectName("title")

        self.file_chip = QLabel("файл не выбран")
        self.file_chip.setObjectName("badge")
        self.bpm_chip = QLabel("BPM —")
        self.bpm_chip.setObjectName("badge")
        self.key_chip = QLabel("лад —")
        self.key_chip.setObjectName("badge")

        self.open_button = QPushButton("Выбрать файл")
        self.open_button.clicked.connect(self.pick_file)
        self.settings_button = QPushButton("Настройки…")
        self.settings_button.setToolTip(
            "Все параметры распознавания: пресет, модель, чистка нот, деление стема, вибрато"
        )
        self.settings_button.clicked.connect(self.open_settings)
        self.run_button = QPushButton("Запустить")
        self.run_button.setObjectName("primary")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.start_run)

        layout.addWidget(title)
        layout.addSpacing(6)
        layout.addWidget(self.file_chip)
        layout.addWidget(self.bpm_chip)
        layout.addWidget(self.key_chip)
        layout.addStretch(1)
        layout.addWidget(self.settings_button)
        layout.addWidget(self.open_button)
        layout.addWidget(self.run_button)
        return bar

    def _build_body(self) -> QWidget:
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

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
        self.settings_summary = QLabel("пресет full · модель htdemucs_ft")
        self.settings_summary.setWordWrap(True)
        self.settings_summary.setStyleSheet(f"color: {TEXT_DIM};")
        self.settings_panel_button = QPushButton("Все настройки…")
        self.settings_panel_button.clicked.connect(self.open_settings)
        left_layout.addWidget(self.candidates_check)
        left_layout.addSpacing(6)
        left_layout.addWidget(self.settings_summary)
        left_layout.addWidget(self.settings_panel_button)

        right = QFrame()
        right.setObjectName("panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)
        right_layout.addWidget(self._build_toolbar())

        self.roll = PianoRoll()
        self.roll.setStyleSheet(f"border: 1px solid {BORDER}; border-radius: 8px;")
        right_layout.addWidget(self.roll, 1)

        layout.addWidget(left)
        layout.addWidget(right, 1)
        return body

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.status_label = QLabel("нот нет")
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")

        self.hide_button = QPushButton("Скрыть (H)")
        self.hide_button.setToolTip("Скрытая нота остаётся видимой, но не попадает в MIDI")
        self.hide_button.clicked.connect(self._on_hide)

        self.delete_button = QPushButton("Удалить (Del)")
        self.delete_button.clicked.connect(self._on_delete)

        self.undo_button = QPushButton("Отменить")
        self.undo_button.setToolTip("Ctrl+Z")
        self.undo_button.clicked.connect(lambda: self.roll.undo())

        self.save_button = QPushButton("Сохранить MIDI…")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save_midi)
        self.save_button.setEnabled(False)

        layout.addWidget(self.status_label, 1)
        layout.addWidget(self.hide_button)
        layout.addWidget(self.delete_button)
        layout.addWidget(self.undo_button)
        layout.addWidget(self.save_button)
        return bar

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
        layout.addWidget(self.progress)
        layout.addWidget(self.log, 1)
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
            row.check.stateChanged.connect(self._apply_muted)
            self._rows.append(row)
            self.track_box.addWidget(row)

        self.roll.set_notes(notes, sorted(counts), midi.get_end_time())
        self.file_chip.setText(f"{path.name} · {len(notes)} нот")
        self._midi = path
        self.save_button.setEnabled(True)
        self.log.setText(f"{path.name}: {len(notes)} нот в {len(counts)} дорожках")
        self._refresh_stats()

    def set_progress(self, value: int, message: str = "") -> None:
        self.progress.setValue(max(0, min(100, value)))
        if message:
            self.log.setText(message)

    # --- запуск распознавания -------------------------------------------

    def open_settings(self) -> None:
        """Открыть диалог со всеми настройками распознавания."""
        dialog = SettingsDialog(self._settings_values, self)
        if dialog.exec():
            self._settings_values = dialog.values()
            self.candidates_check.setChecked(bool(self._settings_values.get("candidates", False)))
            self.settings_summary.setText(dialog.summary())
            self.log.setText("Настройки применены")
            log_line(f"настройки: {dialog.summary()}")

    def start_run(self) -> None:
        """Погнали распознавание в отдельном потоке."""
        if self._song is None:
            self.set_progress(0, "Сначала выберите файл")
            return
        if self._worker is not None and self._worker.isRunning():
            return

        values = dict(self._settings_values)
        # Галочка на панели — быстрый доступ к тому же ключу, что и в диалоге.
        values["candidates"] = self.candidates_check.isChecked()
        try:
            settings = Settings.from_cli(
                out=self._song.parent / "sunomidi_stemscribe-out", **values
            )
        except ValueError as exc:
            # Кривое значение в диалоге не должно молча превращаться в прогон по умолчанию.
            self.set_progress(0, f"Настройки не приняты: {exc}")
            log_line(f"настройки отклонены: {exc}")
            return
        log_line(f"запуск: {self._song.name} -> {settings.out_dir}")
        self.run_button.setEnabled(False)
        self.progress.setRange(0, 0)  # бегущая полоса, пока стадия не отчиталась
        self.log.setText("Запускаю: загружаю модели, это самая долгая часть…")

        self._worker = RunWorker(self._song, settings, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, message: str) -> None:
        self.log.setText(message)
        log_line(f"стадия: {message}")

    def _on_done(self, report) -> None:
        self.progress.setRange(0, 100)
        self.run_button.setEnabled(True)
        analysis = getattr(report, "analysis", None)
        if analysis is not None:
            self.set_analysis(analysis.bpm, str(analysis.key))
        exported = getattr(report, "exported", None)
        midi_path = getattr(exported, "midi_path", None) if exported else None
        if midi_path is not None and Path(midi_path).is_file():
            self.load_midi(Path(midi_path))
            self._midi = Path(midi_path)
            self.set_progress(100, f"Готово за {report.elapsed_s:.0f} с: {Path(midi_path).name}")
        elif getattr(report, "blocked", None):
            self.set_progress(100, "Готово частично: " + ", ".join(sorted(report.blocked)))
        else:
            self.set_progress(100, f"Готово за {report.elapsed_s:.0f} с")
        log_line(f"готово: {getattr(report, 'out_dir', '')}")

    def _on_failed(self, detail: str) -> None:
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.run_button.setEnabled(True)
        last = detail.strip().splitlines()[-1] if detail.strip() else "неизвестная ошибка"
        self.set_progress(0, f"Ошибка: {last}")
        log_line("ОШИБКА ПАЙПЛАЙНА\n" + detail)

    # --- правка и экспорт ----------------------------------------------

    def muted_stems(self) -> set[str]:
        """Дорожки, с которых снята галочка: их ноты в файл не попадут."""
        return {row.stem for row in self._rows if not row.check.isChecked()}

    def _apply_muted(self) -> None:
        self.roll.set_muted(self.muted_stems())
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        stats = self.roll.stats()
        self.status_label.setText(
            f"всего {stats['всего']} · скрыто {stats['скрыто']} · выделено {stats['выделено']}"
        )

    def _on_hide(self) -> None:
        changed = self.roll.toggle_hidden_selected()
        if changed:
            self.log.setText(f"Скрыто нот: {changed} (клик по ноте — по одной)")
        else:
            self.log.setText("Сначала выделите ноты рамкой или кликните по одной")

    def _on_delete(self) -> None:
        deleted = self.roll.delete_selected()
        if deleted:
            self.log.setText(f"Удалено нот: {deleted}")
        else:
            self.log.setText("Нечего удалять: ноты не выделены")

    def export_notes(self) -> list[export.ExportNote]:
        return [export.ExportNote(stem=note.stem, pitch=note.pitch, start=note.start,
                                  end=note.end, velocity=note.velocity, hidden=note.hidden)
                for note in self.roll.notes()]

    def save_midi(self) -> None:
        """Записать MIDI: без скрытых нот и без дорожек со снятой галочкой."""
        if self._midi is None:
            return
        suggested = self._midi.with_name(f"{self._midi.stem}-edited.mid")
        name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить MIDI", str(suggested), "MIDI (*.mid)"
        )
        if not name:
            return
        counts = export.write_midi(Path(name), self.export_notes(), self.muted_stems())
        written = ", ".join(f"{stem} {count}" for stem, count in counts.items() if stem != "total")
        self.log.setText(f"Сохранено {counts['total']} нот: {written}")
