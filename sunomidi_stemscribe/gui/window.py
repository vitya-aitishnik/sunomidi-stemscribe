"""Главное окно: верхняя полоса, дорожки, транспорт, пианоролл, правка, экспорт.

Раскладка повторяет выбранный макет: слева дорожки с галочкой «оставить»,
кнопками M/S и выбором GM-инструмента, в центре транспорт и пианоролл, снизу
прогресс и лог.  Логика распознавания живёт в :mod:`sunomidi_stemscribe.pipeline`,
запись файлов — в :mod:`sunomidi_stemscribe.gui.export`, звук — в
:mod:`sunomidi_stemscribe.gui.playback`; окно их только связывает.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import pretty_midi
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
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

from . import export, playback
from .export_dialog import ExportDialog
from .grid import DEFAULT_BPM
from .pianoroll import PianoRoll, RollNote
from .settings_dialog import SettingsDialog
from .theme import ACCENT, BORDER, TEXT_DIM, app_icon, logo_pixmap, track_color
from ..config import Settings
from ..runtime import log_line


def project_of(path: Path) -> Path:
    """Каталог песни ``out/<song>`` по пути ``out/<song>/midi/<song>.mid``."""
    parent = Path(path).parent
    return parent.parent if parent.name == "midi" else parent


def read_meta_analysis(midi: Path) -> tuple[float, str] | None:
    """BPM и лад из ``meta.json`` каталога песни; ``None``, если нет/битый.

    Единственное место чтения анализа из ``meta.json``: окно берёт отсюда BPM,
    а ``__main__`` — пару BPM/лад для верхней панели.
    """
    meta = project_of(midi) / "meta.json"
    if not meta.is_file():
        return None
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
        bpm = float(payload["tempo"]["bpm"])
        key = payload.get("key")
        label = str(key.get("label") if isinstance(key, dict) and key.get("label") else "—")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return (bpm, label) if bpm > 0 else None


def ensure_midi_suffix(path: Path) -> Path:
    """Дописать ``.mid`` конкатенацией, не съедая точку в имени вроде ``v1.2``."""
    target = Path(path)
    if target.suffix.lower() == ".mid":
        return target
    return target.with_name(f"{target.name}.mid")


class ToggleDot(QCheckBox):
    """Галочка «оставить»: рисуем сами, чтобы был виден крестик, а не пустой квадрат."""

    def __init__(self, checked: bool = True) -> None:
        super().__init__()
        self.setChecked(checked)
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Оставить дорожку: снятая галочка = mute (не звучит и не в экспорт)")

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
    """Строка дорожки: «оставить»/M, цвет, имя, S, GM-программа, число нот.

    Mute один на всё окно: кнопка M — это та же галочка «оставить», только
    нагляднее; снятая галочка убирает дорожку и из звука, и из экспорта.
    Solo на экспорт не влияет — только на воспроизведение.
    """

    keep_changed = Signal(str, bool)
    solo_changed = Signal(str, bool)
    program_changed = Signal(str, int)

    def __init__(self, stem: str, notes: int, program: int = 0, is_drum: bool = False,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stem = stem
        self.is_drum = is_drum
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(5)

        self.check = ToggleDot(True)
        dot = QLabel()
        dot.setFixedSize(9, 9)
        color = track_color(stem).name()
        dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        name = QLabel(stem)
        name.setToolTip(stem)
        name.setMinimumWidth(52)
        self.count = QLabel(str(notes))
        self.count.setStyleSheet(f"color: {TEXT_DIM};")

        self.mute = QPushButton("M")
        self.mute.setObjectName("trackbtn")
        self.mute.setCheckable(True)
        self.mute.setFixedSize(22, 20)
        self.mute.setToolTip("Mute: не звучит и не попадает в экспорт (та же галочка «оставить»)")
        self.solo = QPushButton("S")
        self.solo.setObjectName("trackbtn")
        self.solo.setCheckable(True)
        self.solo.setFixedSize(22, 20)
        self.solo.setToolTip("Solo: слышны только соло-дорожки; на экспорт не влияет")

        self.program = QComboBox()
        self.program.setFixedWidth(148)
        for index in range(len(playback.GM_NAMES)):
            self.program.addItem(f"{index} · {playback.program_name(index)}")
        self.program.setCurrentIndex(max(0, min(127, int(program))))
        if is_drum:
            self.program.setEnabled(False)
            self.program.setToolTip("Ударные играют на канале 10; GM-программа не используется")
        else:
            self.program.setToolTip("GM-инструмент дорожки (0–127): влияет на звук и экспорт")

        layout.addWidget(self.check)
        layout.addWidget(dot)
        layout.addWidget(name, 1)
        layout.addWidget(self.mute)
        layout.addWidget(self.solo)
        layout.addWidget(self.program)
        layout.addWidget(self.count)

        self.check.stateChanged.connect(self._on_check)
        self.mute.clicked.connect(self._on_mute)
        self.solo.clicked.connect(self._on_solo)
        self.program.currentIndexChanged.connect(self._on_program)

    def is_muted(self) -> bool:
        """Дорожка выключена (та же галочка «оставить»)."""
        return not self.check.isChecked()

    def is_solo(self) -> bool:
        """Дорожка в solo."""
        return self.solo.isChecked()

    def _on_check(self, _state: int = 0) -> None:
        self.mute.blockSignals(True)
        self.mute.setChecked(self.is_muted())
        self.mute.blockSignals(False)
        self.keep_changed.emit(self.stem, self.check.isChecked())

    def _on_mute(self, checked: bool) -> None:
        if self.check.isChecked() == checked:
            self.check.setChecked(not checked)

    def _on_solo(self, checked: bool) -> None:
        self.solo_changed.emit(self.stem, checked)

    def _on_program(self, index: int) -> None:
        if index >= 0:
            self.program_changed.emit(self.stem, int(index))

    def set_program(self, program: int) -> None:
        """Выбрать программу без сигнала (при загрузке файла)."""
        self.program.blockSignals(True)
        self.program.setCurrentIndex(max(0, min(127, int(program))))
        self.program.blockSignals(False)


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
        self.setWindowIcon(app_icon())
        self.resize(1400, 880)
        self._song: Path | None = None
        self._midi: Path | None = None
        self._rows: list[TrackRow] = []
        self._worker: RunWorker | None = None
        #: настройки, выбранные в диалоге: аргументы ``Settings.from_cli``.
        self._settings_values: dict = {}
        self._programs: dict[str, int] = {}
        self._drum_stems: set[str] = set()
        self._project_dir: Path | None = None
        self._bpm: float = DEFAULT_BPM
        self._loop_a: float | None = None
        self._loop_b: float | None = None

        self.player = playback.Player()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)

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
        self.roll.position_changed.connect(self._on_roll_position)
        self.roll.loop_changed.connect(self._on_roll_loop)
        self.roll.zoom_changed.connect(self._refresh_snap)
        self._refresh_snap()
        self._update_position_label()

    # --- сборка ---------------------------------------------------------

    def _build_topbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        brand = QLabel()
        logo = logo_pixmap(34)
        if logo is not None:
            brand.setPixmap(logo)
            brand.setObjectName("brand")
            brand.setToolTip("sunomidi — песня в MIDI")
        else:
            brand.setText("sunomidi")
            brand.setObjectName("title")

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

        layout.addWidget(brand)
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
        left.setFixedWidth(392)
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
        right_layout.addWidget(self._build_transport())
        right_layout.addWidget(self._build_toolbar())

        self.roll = PianoRoll()
        self.roll.setStyleSheet(f"border: 1px solid {BORDER}; border-radius: 8px;")
        right_layout.addWidget(self.roll, 1)

        layout.addWidget(left)
        layout.addWidget(right, 1)
        return body

    def _build_transport(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.play_button = QPushButton("▶ Играть")
        self.play_button.setToolTip("Играть с позиции playhead (повторное нажатие — стоп)")
        self.play_button.clicked.connect(self.toggle_playback)
        self.position_label = QLabel("0:00.0 / 0:00.0")
        self.position_label.setStyleSheet(f"color: {TEXT_DIM};")
        self.snap_label = QLabel("шаг 1/4")
        self.snap_label.setObjectName("badge")
        self.snap_label.setToolTip("Шаг привязки к сетке; меняется с зумом колесика мыши")

        self.loop_check = QCheckBox("Цикл")
        self.loop_check.setToolTip("Повторять выбранный регион (A–B)")
        self.loop_check.toggled.connect(self._apply_loop)
        self.loop_a_button = QPushButton("A")
        self.loop_a_button.setFixedWidth(30)
        self.loop_a_button.setToolTip("Поставить начало цикла в позицию playhead")
        self.loop_a_button.clicked.connect(self._set_loop_a)
        self.loop_b_button = QPushButton("B")
        self.loop_b_button.setFixedWidth(30)
        self.loop_b_button.setToolTip("Поставить конец цикла в позицию playhead")
        self.loop_b_button.clicked.connect(self._set_loop_b)
        self.loop_label = QLabel("A — · B —")
        self.loop_label.setStyleSheet(f"color: {TEXT_DIM};")

        layout.addWidget(self.play_button)
        layout.addWidget(self.position_label)
        layout.addStretch(1)
        layout.addWidget(self.loop_check)
        layout.addWidget(self.loop_a_button)
        layout.addWidget(self.loop_b_button)
        layout.addWidget(self.loop_label)
        layout.addWidget(self.snap_label)
        return bar

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.status_label = QLabel("нот нет")
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")

        self.hide_button = QPushButton("Скрыть (H)")
        self.hide_button.setToolTip(
            "Скрытая нота остаётся видимой, но не звучит и не попадает в MIDI"
        )
        self.hide_button.clicked.connect(self._on_hide)

        self.delete_button = QPushButton("Удалить (Del)")
        self.delete_button.clicked.connect(self._on_delete)

        self.split_button = QPushButton("Разделить (D)")
        self.split_button.setToolTip(
            "Разделить выделенные ноты в позиции playhead; двойной клик по ноте — в точке клика"
        )
        self.split_button.clicked.connect(self._on_split)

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
        layout.addWidget(self.split_button)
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

    @staticmethod
    def _project_of(path: Path) -> Path:
        """Каталог песни ``out/<song>`` по пути ``out/<song>/midi/<song>.mid``."""
        return project_of(path)

    @staticmethod
    def _read_bpm(path: Path) -> float:
        """BPM из ``meta.json`` рядом с открытым MIDI; без него — 120."""
        analysis = read_meta_analysis(path)
        return analysis[0] if analysis is not None else DEFAULT_BPM

    def load_midi(self, path: Path) -> bool:
        """Показать готовый MIDI: дорожки, ноты, инструменты, длительность, сетку.

        Битый/недоступный файл не роняет окно: пишем понятную причину в лог и
        возвращаем ``False``, оставляя текущее состояние как было.
        """
        if self.player.is_playing():
            self.stop_playback()
        try:
            midi = pretty_midi.PrettyMIDI(str(path))
        except Exception as exc:  # noqa: BLE001 - любовь pretty_midi к битым файлам
            message = f"Не удалось открыть MIDI {Path(path).name}: {exc}"
            self.log.setText(message)
            log_line(message)
            return False
        notes: list[RollNote] = []
        counts: dict[str, int] = {}
        programs: dict[str, int] = {}
        drums: set[str] = set()
        for instrument in midi.instruments:
            stem = instrument.name or "track"
            is_drum = bool(instrument.is_drum)
            if is_drum:
                drums.add(stem)
            programs.setdefault(stem, int(instrument.program))
            for note in instrument.notes:
                notes.append(RollNote(stem=stem, pitch=note.pitch,
                                      start=note.start, end=note.end,
                                      velocity=note.velocity))
            counts[stem] = len(instrument.notes)

        self._programs = programs
        self._drum_stems = drums
        self._bpm = self._read_bpm(path)
        self._project_dir = self._project_of(path)

        while self.track_box.count():
            item = self.track_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows = []
        for stem in sorted(counts):
            row = TrackRow(stem, counts[stem], programs.get(stem, 0), stem in drums)
            row.keep_changed.connect(self._on_keep_changed)
            row.solo_changed.connect(self._on_solo_changed)
            row.program_changed.connect(self._on_program_changed)
            self._rows.append(row)
            self.track_box.addWidget(row)

        self.roll.set_tempo(self._bpm)
        self.roll.set_notes(notes, sorted(counts), midi.get_end_time())
        self._reset_loop()
        self.roll.set_position(0.0)
        self.player.stop()
        self._sync_player()
        self._update_position_label()
        self.file_chip.setText(f"{path.name} · {len(notes)} нот")
        self._midi = path
        self.save_button.setEnabled(True)
        self.bpm_chip.setText(f"{self._bpm:.2f} BPM")
        self.log.setText(f"{path.name}: {len(notes)} нот в {len(counts)} дорожках")
        self._refresh_stats()
        return True

    def set_progress(self, value: int, message: str = "") -> None:
        self.progress.setValue(max(0, min(100, value)))
        if message:
            self.log.setText(message)

    # --- транспорт и звук ----------------------------------------------

    def _sync_player(self) -> None:
        """Передать плееру текущие ноты, программы, mute/solo и loop."""
        self.player.set_notes(
            self.roll.notes(), self.roll.duration(),
            programs=self._programs, drums=self._drum_stems,
        )
        self.player.set_muted(self.muted_stems())
        self.player.set_solo(self.solo_stems())
        a, b = self._loop_a, self._loop_b
        enabled = self.loop_check.isChecked() and a is not None and b is not None and b > a
        self.player.set_loop(a if enabled else None, b if enabled else None, enabled)

    def toggle_playback(self) -> None:
        """Кнопка Play/Stop."""
        if self.player.is_playing():
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self) -> None:
        """Играть с текущей позиции playhead (с учётом loop, mute, solo)."""
        if not self.roll.notes():
            self.log.setText("Нет нот для воспроизведения")
            return
        self._sync_player()
        if not self.player.play(self.roll.position()):
            self.log.setText("Нет нот для воспроизведения")
            return
        self.play_button.setText("■ Стоп")
        self._timer.start()
        self.log.setText("Играю" + (" (цикл)" if self.player.loop()[2] else ""))

    def stop_playback(self) -> None:
        """Остановить звук, оставив playhead на месте остановки."""
        self._timer.stop()
        position = self.player.stop()
        self.roll.set_position(position)
        self._update_position_label()
        self.play_button.setText("▶ Играть")

    def _on_tick(self) -> None:
        position = self.player.tick()
        self.roll.set_position(position)
        self._update_position_label()
        if not self.player.is_playing():
            self._timer.stop()
            self.play_button.setText("▶ Играть")

    def _on_roll_position(self, seconds: float) -> None:
        """Клик по линейке/полю: переставить playhead и звук."""
        if self.player.is_playing():
            self._sync_player()
            self.player.set_position(seconds)
        else:
            self.player.set_position(seconds)
        self.roll.set_position(self.player.position())
        self._update_position_label()

    def _format_position(self, seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}"

    def _update_position_label(self) -> None:
        self.position_label.setText(
            f"{self._format_position(self.roll.position())} / "
            f"{self._format_position(self.roll.duration())}"
        )

    # --- loop -----------------------------------------------------------

    def _reset_loop(self) -> None:
        self._loop_a = None
        self._loop_b = None
        self.loop_check.blockSignals(True)
        self.loop_check.setChecked(False)
        self.loop_check.blockSignals(False)
        self.loop_label.setText("A — · B —")
        self.roll.set_loop(None, None, False)
        self.player.set_loop(None, None, False)

    def _set_loop_a(self) -> None:
        self._loop_a = self.roll.snap(self.roll.position())
        self._after_loop_points()

    def _set_loop_b(self) -> None:
        self._loop_b = self.roll.snap(self.roll.position())
        self._after_loop_points()

    def _after_loop_points(self) -> None:
        a, b = self._loop_a, self._loop_b
        label_a = self._format_position(a) if a is not None else "—"
        label_b = self._format_position(b) if b is not None else "—"
        self.loop_label.setText(f"A {label_a} · B {label_b}")
        if a is not None and b is not None:
            if b > a:
                self.loop_check.blockSignals(True)
                self.loop_check.setChecked(True)
                self.loop_check.blockSignals(False)
            else:
                self.log.setText("B должно быть правее A — регион не задан")
        self._apply_loop()

    def _on_roll_loop(self, start: float, end: float) -> None:
        """Loop-регион выделен протяжкой по линейке."""
        self._loop_a, self._loop_b = float(start), float(end)
        self.loop_check.blockSignals(True)
        self.loop_check.setChecked(True)
        self.loop_check.blockSignals(False)
        self._after_loop_points()
        self.log.setText(
            f"Цикл: {self._format_position(self._loop_a)} – {self._format_position(self._loop_b)}"
        )

    def _apply_loop(self, _checked: bool | None = None) -> None:
        a, b = self._loop_a, self._loop_b
        enabled = self.loop_check.isChecked()
        valid = a is not None and b is not None and b > a
        self.roll.set_loop(a if valid else None, b if valid else None, enabled and valid)
        if self.player.is_playing():
            self._sync_player()
            self.player.play(self.roll.position())
        else:
            self.player.set_loop(a if valid else None, b if valid else None, enabled and valid)

    def _refresh_snap(self) -> None:
        self.snap_label.setText(f"шаг {self.roll.snap_label()}")

    # --- дорожки: mute/solo/инструмент ---------------------------------

    def muted_stems(self) -> set[str]:
        """Дорожки, с которых снята галочка: не звучат и не попадут в файл."""
        return {row.stem for row in self._rows if not row.check.isChecked()}

    def solo_stems(self) -> set[str]:
        """Дорожки в solo: слышны только они; на экспорт не влияет."""
        return {row.stem for row in self._rows if row.solo.isChecked()}

    def _on_keep_changed(self, _stem: str, _kept: bool) -> None:
        self._apply_muted()

    def _on_solo_changed(self, _stem: str, _solo: bool) -> None:
        self._apply_solo()

    def _on_program_changed(self, stem: str, program: int) -> None:
        if stem in self._drum_stems:
            return
        self._programs[stem] = int(program)
        self.player.set_programs(self._programs)
        self.log.setText(f"{stem}: инструмент {program} · {playback.program_name(program)}")

    def _apply_muted(self) -> None:
        muted = self.muted_stems()
        self.roll.set_muted(muted)
        self.player.set_muted(muted)
        self._refresh_stats()

    def _apply_solo(self) -> None:
        solo = self.solo_stems()
        self.roll.set_solo(solo)
        self.player.set_solo(solo)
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

    def _on_split(self) -> None:
        split = self.roll.split_selected_at(self.roll.position())
        if split:
            self.log.setText(f"Разделено нот: {split}")
        else:
            self.log.setText(
                "Выделите ноту, в которую попадает playhead, или дважды кликните по ноте"
            )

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

    def export_notes(self) -> list[export.ExportNote]:
        return [export.ExportNote(stem=note.stem, pitch=note.pitch, start=note.start,
                                  end=note.end, velocity=note.velocity, hidden=note.hidden)
                for note in self.roll.notes()]

    def save_midi(self) -> None:
        """Спросить вариант сохранения и путь, затем записать набор файлов."""
        if self._midi is None:
            return
        dialog = ExportDialog(self)
        if not dialog.exec():
            return
        options = dialog.options()
        suggested = self._midi.with_name(f"{self._midi.stem}-edited.mid")
        name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить MIDI", str(suggested), "MIDI (*.mid)"
        )
        if not name:
            return
        target = ensure_midi_suffix(Path(name))
        self.save_bundle(options, target)

    def save_bundle(self, options: export.ExportOptions, target: Path) -> dict:
        """Записать выбранный набор файлов и показать отчёт в логе."""
        target = Path(target)
        result = export.export_bundle(
            target.parent,
            target.name,
            self.export_notes(),
            muted_stems=self.muted_stems(),
            tempo=self._bpm,
            programs=self._programs,
            drum_stems=self._drum_stems,
            source_project=self._project_dir,
            opened_midi=self._midi,
            options=options,
        )
        counts = result["counts"]
        tracks = ", ".join(f"{stem} {count}" for stem, count in counts.items() if stem != "total")
        message = f"Сохранено {result['total']} нот: {tracks} → {target.parent}"
        if result["skipped"]:
            message += " · пропущено: " + "; ".join(result["skipped"])
            log_line("экспорт, пропущено: " + "; ".join(result["skipped"]))
        self.log.setText(message)
        log_line(f"экспорт: {result['final']} ({len(result['written'])} файлов)")
        return result

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._timer.stop()
        self.player.stop()
        self.player.cleanup()
        super().closeEvent(event)
