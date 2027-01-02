"""Пианоролл: дорожки цветными полосами, ноты плашками, сетка, loop и правка.

Виджет рисует ноты и принимает мышь с клавиатурой, а что делать с правками
решает окно: оно вызывает :mod:`sunomidi_stemscribe.gui.export`, когда пора писать файл,
и :mod:`sunomidi_stemscribe.gui.playback`, когда пора играть.

Управление:
    клик по линейке      — поставить playhead (с привязкой к сетке)
    протяжка по линейке  — выделить loop-регион (с привязкой к сетке)
    клик по ноте         — скрыть/показать (скрытая нота не звучит и не в экспорте)
    протяжка ноты        — переместить выделенные ноты с привязкой к сетке
    тяга за правый край  — удлинить/укоротить ноту с привязкой к сетке
    двойной клик по ноте — разделить ноту на две в точке клика
    протяжка по пустому  — выделить рамкой
    Shift + протяжка     — добавить к выделению
    Delete               — удалить выделенное
    H                    — скрыть/показать выделенное
    D                    — разделить выделенные ноты в позиции playhead
    Ctrl+Z               — отменить последнюю правку
    ↑ ↓                  — сдвинуть выделенное на полутон
    ← →                  — сдвинуть на шаг сетки, с Shift — на четыре
    Ctrl+A               — выделить всё
    колесо мыши          — зум вокруг курсора (шаг привязки 1/4…1/32)
    Shift + колесо       — прокрутка по времени
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygon
from PySide6.QtWidgets import QWidget

from . import editing, grid
from .grid import MIN_NOTE_LENGTH, clamp
from .theme import BORDER, PANEL, TEXT_DIM, track_color

HEADER_HEIGHT = 22
MIN_LANE = 34
HISTORY_LIMIT = 30
CLICK_SLOP = 4
EDGE_PX = 6
WHEEL_STEP = 1.25
WHEEL_PAN = 0.12
MAX_ZOOM = 64.0


@dataclass(slots=True)
class RollNote:
    """Нота для рисования и экспорта: высота, время, длина и её дорожка."""

    stem: str
    pitch: int
    start: float
    end: float
    velocity: int = 100
    selected: bool = False
    hidden: bool = False


class PianoRoll(QWidget):
    """Полотно с дорожками и нотами; вертикальная линия — позиция прослушивания."""

    selection_changed = Signal()
    notes_changed = Signal()
    position_changed = Signal(float)
    loop_changed = Signal(float, float)
    zoom_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._notes: list[RollNote] = []
        self._stems: list[str] = []
        self._duration = 1.0
        self._position = 0.0
        self._bpm = grid.DEFAULT_BPM
        self._muted: set[str] = set()
        self._solo: set[str] = set()
        self._zoom = 1.0
        self._view_start = 0.0
        self._loop_start: float | None = None
        self._loop_end: float | None = None
        self._loop_enabled = False
        self._drag_start: QPoint | None = None
        self._drag_now: QPoint | None = None
        self._drag_mode: str | None = None
        self._drag_note: int | None = None
        self._drag_origin_time = 0.0
        self._drag_initial: dict[int, tuple[float, float]] = {}
        self._drag_changed = False
        self._drag_snapshot: list[RollNote] | None = None
        self._ruler_start_time: float | None = None
        self._last_click_toggle: tuple[int, bool] | None = None
        self._hover_stem: str | None = None
        self._history: list[list[RollNote]] = []

    # --- данные ---------------------------------------------------------

    def set_notes(self, notes: list[RollNote], stems: list[str], duration: float) -> None:
        self._notes = notes
        self._stems = stems or sorted({note.stem for note in notes})
        self._duration = max(duration, 0.001)
        self._history.clear()
        self._zoom = 1.0
        self._view_start = 0.0
        self._position = 0.0
        self._loop_start = None
        self._loop_end = None
        self._loop_enabled = False
        self._drag_mode = None
        self._drag_start = None
        self._drag_now = None
        self.update()
        self.zoom_changed.emit()

    def notes(self) -> list[RollNote]:
        return self._notes

    def stems(self) -> list[str]:
        return list(self._stems)

    def duration(self) -> float:
        return self._duration

    def set_muted(self, stems: set[str]) -> None:
        self._muted = set(stems)
        self.update()

    def set_solo(self, stems: set[str]) -> None:
        self._solo = set(stems)
        self.update()

    def set_tempo(self, bpm: float) -> None:
        """BPM для сетки и шага привязки; без BPM — 120."""
        value = float(bpm) if bpm else grid.DEFAULT_BPM
        if value <= 0:
            value = grid.DEFAULT_BPM
        self._bpm = value
        self.update()
        self.zoom_changed.emit()

    def tempo(self) -> float:
        return self._bpm

    def selected_notes(self) -> list[RollNote]:
        return [note for note in self._notes if note.selected]

    def clear_selection(self) -> None:
        for note in self._notes:
            note.selected = False
        self.selection_changed.emit()
        self.update()

    def stats(self) -> dict[str, int]:
        return {
            "всего": len(self._notes),
            "скрыто": sum(1 for note in self._notes if note.hidden),
            "выделено": sum(1 for note in self._notes if note.selected),
        }

    # --- позиция, зум, loop --------------------------------------------

    def position(self) -> float:
        return self._position

    def set_position(self, seconds: float) -> None:
        """Поставить playhead без сигнала (окно двигает его во время игры)."""
        self._position = clamp(float(seconds), 0.0, self._duration)
        self.update()

    def zoom(self) -> float:
        return self._zoom

    def _view_span(self) -> float:
        return self._duration / self._zoom

    def visible_range(self) -> tuple[float, float]:
        """Видимый отрезок времени ``(начало, конец)`` в секундах."""
        start = self._view_start
        return start, start + self._view_span()

    def _clamp_view(self) -> None:
        span = self._view_span()
        self._view_start = clamp(self._view_start, 0.0, max(0.0, self._duration - span))

    def zoom_by(self, factor: float, anchor_time: float | None = None) -> float:
        """Изменить зум в ``factor`` раз вокруг ``anchor_time`` (по умолчанию центра)."""
        if factor <= 0:
            return self._zoom
        if anchor_time is None:
            anchor_time = self._time_at_pixel(max(self.width(), 1) / 2.0)
        old_span = self._view_span()
        ratio = 0.0 if old_span <= 0 else (anchor_time - self._view_start) / old_span
        new_zoom = clamp(self._zoom * float(factor), 1.0, MAX_ZOOM)
        if abs(new_zoom - self._zoom) < 1e-9:
            return self._zoom
        self._zoom = new_zoom
        span = self._view_span()
        self._view_start = anchor_time - ratio * span
        self._clamp_view()
        self.zoom_changed.emit()
        self.update()
        return self._zoom

    def pan_by(self, fraction: float) -> None:
        """Прокрутить видимый отрезок на долю его ширины."""
        self._view_start += float(fraction) * self._view_span()
        self._clamp_view()
        self.update()

    def px_per_beat(self) -> float:
        beats = self._view_span() / grid.beat_seconds(self._bpm)
        return max(self.width(), 1) / max(beats, 1e-9)

    def snap_denominator(self) -> int:
        """Текущий шаг привязки: 4, 8, 16 или 32 (доля — четвертная)."""
        return grid.denominator_for_zoom(self.px_per_beat())

    def snap_step(self) -> float:
        """Шаг привязки в секундах."""
        return grid.snap_seconds(self._bpm, self.snap_denominator())

    def snap(self, seconds: float) -> float:
        """Привязать время к ближайшей линии сетки."""
        return grid.snap_value(seconds, self.snap_step())

    def snap_label(self) -> str:
        """Подпись шага для окна: ``1/4`` … ``1/32``."""
        return f"1/{self.snap_denominator()}"

    def loop(self) -> tuple[float, float, bool]:
        return (
            self._loop_start if self._loop_start is not None else 0.0,
            self._loop_end if self._loop_end is not None else 0.0,
            self._loop_enabled,
        )

    def set_loop(self, start: float | None, end: float | None, enabled: bool = True) -> None:
        """Задать loop-регион; невалидный (конец ≤ начала) снимает регион."""
        if start is None or end is None or float(end) <= float(start) + 1e-9:
            self._loop_start = None
            self._loop_end = None
            self._loop_enabled = False
        else:
            self._loop_start = clamp(float(start), 0.0, self._duration)
            self._loop_end = clamp(float(end), 0.0, self._duration)
            self._loop_enabled = bool(enabled) and self._loop_end > self._loop_start
        self.update()

    # --- правки ---------------------------------------------------------

    def _snapshot(self) -> None:
        self._history.append([replace(note) for note in self._notes])
        if len(self._history) > HISTORY_LIMIT:
            self._history.pop(0)

    def _push_snapshot(self, snapshot: list[RollNote]) -> None:
        self._history.append(snapshot)
        if len(self._history) > HISTORY_LIMIT:
            self._history.pop(0)

    def undo(self) -> bool:
        if not self._history:
            return False
        self._notes = self._history.pop()
        self.notes_changed.emit()
        self.selection_changed.emit()
        self.update()
        return True

    def toggle_hidden_at(self, position: QPoint) -> bool:
        """Клик по ноте скрывает её или возвращает; по пустому месту — ничего."""
        index = self._note_index_at(position)
        if index is None:
            return False
        self._snapshot()
        self._notes[index].hidden = not self._notes[index].hidden
        self.notes_changed.emit()
        self.update()
        return True

    def toggle_hidden_selected(self) -> int:
        selected = self.selected_notes()
        if not selected:
            return 0
        self._snapshot()
        target = not all(note.hidden for note in selected)
        for note in selected:
            note.hidden = target
        self.notes_changed.emit()
        self.update()
        return len(selected)

    def delete_selected(self) -> int:
        selected = [note for note in self._notes if note.selected]
        if not selected:
            return 0
        self._snapshot()
        self._notes = [note for note in self._notes if not note.selected]
        self.notes_changed.emit()
        self.selection_changed.emit()
        self.update()
        return len(selected)

    def move_selected(self, dt: float = 0.0, dpitch: int = 0) -> int:
        selected = self.selected_notes()
        if not selected or (dt == 0.0 and dpitch == 0):
            return 0
        self._snapshot()
        for note in selected:
            length = note.end - note.start
            start = max(0.0, min(note.start + dt, self._duration - length))
            note.start = start
            note.end = start + length
            note.pitch = max(0, min(127, note.pitch + dpitch))
        self.notes_changed.emit()
        self.update()
        return len(selected)

    def resize_note(self, index: int, new_end: float) -> bool:
        """Удлинить/укоротить ноту с привязкой к текущему шагу сетки."""
        if not (0 <= index < len(self._notes)):
            return False
        current = self._notes[index]
        updated = editing.resize_note(
            current, new_end, step=self.snap_step(), duration=self._duration
        )
        if abs(updated.end - current.end) < 1e-9:
            return False
        self._snapshot()
        self._notes[index].end = updated.end
        self.notes_changed.emit()
        self.update()
        return True

    def split_note_at(self, index: int, cut: float) -> bool:
        """Разделить ноту ``index`` в точке ``cut`` (с привязкой к сетке)."""
        if not (0 <= index < len(self._notes)):
            return False
        parts = editing.split_note(self._notes[index], self.snap(cut))
        if parts is None:
            return False
        self._snapshot()
        left, right = parts
        self._notes[index:index + 1] = [left, right]
        self.notes_changed.emit()
        self.selection_changed.emit()
        self.update()
        return True

    def split_selected_at(self, cut: float | None = None) -> int:
        """Разделить выделенные ноты в позиции ``cut`` (по умолчанию playhead).

        Делит только те ноты, в которые позиция попадает строго внутри
        (не ближе ``MIN_NOTE_LENGTH`` к краю); иначе нота остаётся целой.
        """
        at = self.snap(self._position if cut is None else cut)
        parts_by_note: list[tuple[int, RollNote, RollNote]] = []
        for index, note in enumerate(self._notes):
            if not note.selected:
                continue
            if not (note.start + MIN_NOTE_LENGTH <= at <= note.end - MIN_NOTE_LENGTH):
                continue
            parts = editing.split_note(note, at)
            if parts is not None:
                parts_by_note.append((index, parts[0], parts[1]))
        if not parts_by_note:
            return 0
        self._snapshot()
        for index, left, right in reversed(parts_by_note):
            self._notes[index:index + 1] = [left, right]
        self.notes_changed.emit()
        self.selection_changed.emit()
        self.update()
        return len(parts_by_note)

    # --- геометрия ------------------------------------------------------

    def _lane_height(self) -> float:
        """Дорожки делят высоту поровну: пустого места под нотами быть не должно."""
        if not self._stems:
            return MIN_LANE
        usable = max(self.height() - HEADER_HEIGHT, MIN_LANE * len(self._stems))
        return max(usable / len(self._stems), MIN_LANE)

    def _lane_top(self, stem: str) -> float:
        index = self._stems.index(stem) if stem in self._stems else 0
        return HEADER_HEIGHT + index * self._lane_height()

    def _x(self, seconds: float) -> float:
        span = self._view_span()
        return (seconds - self._view_start) / span * max(self.width() - 1, 1)

    def _time_at_pixel(self, x: float) -> float:
        span = self._view_span()
        ratio = x / max(self.width() - 1, 1)
        return self._view_start + ratio * span

    def _pitch_y(self, stem: str, pitch: int, low: int, high: int) -> float:
        top = self._lane_top(stem)
        height = self._lane_height()
        span = max(high - low, 1)
        ratio = (pitch - low) / span
        return top + height - 5 - ratio * (height - 14)

    def _ranges(self) -> dict[str, tuple[int, int]]:
        ranges: dict[str, tuple[int, int]] = {}
        for note in self._notes:
            low, high = ranges.get(note.stem, (note.pitch, note.pitch))
            ranges[note.stem] = (min(low, note.pitch), max(high, note.pitch))
        return ranges

    def _note_rect(self, note: RollNote, ranges: dict[str, tuple[int, int]]) -> QRectF:
        low, high = ranges.get(note.stem, (note.pitch, note.pitch))
        x1 = self._x(note.start)
        x2 = max(self._x(note.end), x1 + 3.0)
        y = self._pitch_y(note.stem, note.pitch, low, high)
        thickness = max(6.0, min(10.0, self._lane_height() / 6.0))
        return QRectF(x1, y - 2, x2 - x1, thickness)

    def _note_index_at(self, position: QPoint) -> int | None:
        ranges = self._ranges()
        for index, note in enumerate(self._notes):
            if self._note_rect(note, ranges).contains(position):
                return index
        return None

    def _beyond_slop(self, position: QPoint) -> bool:
        if self._drag_start is None:
            return False
        return (
            abs(position.x() - self._drag_start.x()) > CLICK_SLOP
            or abs(position.y() - self._drag_start.y()) > CLICK_SLOP
        )

    # --- рисование ------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(PANEL))

        if not self._stems:
            painter.setPen(QColor(TEXT_DIM))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Здесь появится пианоролл после распознавания")
            return

        self._draw_grid(painter)
        self._draw_loop(painter)
        self._draw_notes(painter)
        self._draw_playhead(painter)
        self._draw_drag(painter)

    def _draw_grid(self, painter: QPainter) -> None:
        width = self.width()
        for index, stem in enumerate(self._stems):
            height = self._lane_height()
            top = HEADER_HEIGHT + index * height
            if index % 2 == 1:
                painter.fillRect(QRectF(0, top, width, height), QColor("#191c22"))
            if stem == self._hover_stem:
                painter.fillRect(QRectF(0, top, width, height), QColor(255, 255, 255, 10))
            painter.setPen(QColor(TEXT_DIM))
            painter.drawText(10, int(top) + 15, stem)
            painter.setPen(QColor(BORDER))
            painter.drawLine(0, int(top), width, int(top))
        painter.setPen(QColor(BORDER))
        painter.drawLine(0, HEADER_HEIGHT, width, HEADER_HEIGHT)
        painter.drawLine(0, self.height() - 1, width, self.height() - 1)

        view_start, view_end = self.visible_range()
        beat = grid.beat_seconds(self._bpm)
        first_beat = max(0, int(view_start / beat) - 1)
        last_beat = int(view_end / beat) + 2
        for number in range(first_beat, last_beat):
            moment = number * beat
            if moment < view_start - 1e-9 or moment > view_end + 1e-9:
                continue
            x = self._x(moment)
            painter.setPen(QColor("#3a4250" if number % 4 == 0 else BORDER))
            painter.drawLine(int(x), HEADER_HEIGHT, int(x), self.height() - 1)

        step = self.snap_step()
        spacing = step / self._view_span() * max(width - 1, 1)
        if step < beat - 1e-9 and spacing >= 5.0:
            first_step = max(0, int(view_start / step) - 1)
            last_step = int(view_end / step) + 2
            for number in range(first_step, last_step):
                moment = number * step
                if moment < view_start - 1e-9 or moment > view_end + 1e-9:
                    continue
                if abs(moment / beat - round(moment / beat)) < 1e-6:
                    continue
                x = self._x(moment)
                painter.setPen(QColor("#23272f"))
                painter.drawLine(int(x), HEADER_HEIGHT, int(x), self.height() - 1)

        label_step = self._time_step()
        if label_step > 0:
            moment = int(view_start / label_step) * label_step
            while moment <= view_end + 1e-9:
                if moment >= view_start - 1e-9:
                    x = self._x(moment)
                    painter.setPen(QColor(TEXT_DIM))
                    painter.drawText(int(x) + 4, 14, self._format_time(moment))
                moment += label_step

    @staticmethod
    def _format_time(seconds: float) -> str:
        seconds = max(0.0, seconds)
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}"

    def _draw_loop(self, painter: QPainter) -> None:
        if self._loop_start is None or self._loop_end is None:
            return
        if self._loop_end <= self._loop_start:
            return
        width = self.width()
        x1 = clamp(self._x(self._loop_start), 0.0, float(width))
        x2 = clamp(self._x(self._loop_end), 0.0, float(width))
        if x2 <= x1:
            return
        alpha = 46 if self._loop_enabled else 18
        painter.fillRect(
            QRectF(x1, HEADER_HEIGHT, x2 - x1, self.height() - HEADER_HEIGHT),
            QColor(240, 138, 60, alpha),
        )
        painter.fillRect(QRectF(x1, 0, x2 - x1, HEADER_HEIGHT), QColor(240, 138, 60, alpha + 40))
        style = Qt.PenStyle.SolidLine if self._loop_enabled else Qt.PenStyle.DashLine
        painter.setPen(QPen(QColor("#f08a3c"), 1.2, style))
        painter.drawLine(int(x1), 0, int(x1), self.height() - 1)
        painter.drawLine(int(x2), 0, int(x2), self.height() - 1)
        painter.setPen(QColor("#f08a3c"))
        painter.drawText(int(x1) + 3, 15, "A")
        painter.drawText(int(x2) - 11, 15, "B")

    def _draw_notes(self, painter: QPainter) -> None:
        ranges = self._ranges()
        solo_active = bool(self._solo)
        for note in self._notes:
            if note.stem not in self._stems:
                continue
            rect = self._note_rect(note, ranges)
            if rect.right() < 0 or rect.left() > self.width():
                continue
            color = QColor(track_color(note.stem))
            if note.stem in self._muted or (solo_active and note.stem not in self._solo):
                color.setAlpha(40)
            elif note.hidden:
                color.setAlpha(55)
            else:
                color.setAlpha(235)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            painter.drawRoundedRect(rect, 2.0, 2.0)

            if note.hidden:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#e06c6c"), 1.0, Qt.PenStyle.DashLine))
                painter.drawRoundedRect(rect, 2.0, 2.0)
            if note.selected:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.drawRoundedRect(rect, 2.0, 2.0)

    def _time_step(self) -> float:
        """Шаг подписей времени: подпись не чаще, чем раз в ~70 пикселей."""
        span = self._view_span()
        if span <= 0:
            return 0.0
        target = span * 70.0 / max(self.width(), 1)
        steps = (0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300)
        return next((step for step in steps if step >= target), 300.0)

    def _draw_playhead(self, painter: QPainter) -> None:
        x = self._x(self._position)
        if x < 0 or x > self.width():
            return
        painter.setPen(QPen(QColor("#f08a3c"), 1.4))
        painter.drawLine(int(x), HEADER_HEIGHT, int(x), self.height() - 1)
        painter.setBrush(QColor("#f08a3c"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygon([
            QPoint(int(x) - 4, 0), QPoint(int(x) + 4, 0), QPoint(int(x), 7),
        ]))

    def _draw_drag(self, painter: QPainter) -> None:
        if self._drag_start is None or self._drag_now is None:
            return
        if self._drag_mode == "ruler":
            if self._ruler_start_time is None or not self._beyond_slop(self._drag_now):
                return
            start = self._x(self._ruler_start_time)
            end = self._x(self.snap(self._time_at_pixel(self._drag_now.x())))
            x1, x2 = sorted((start, end))
            painter.fillRect(QRectF(x1, 0, max(x2 - x1, 1.0), HEADER_HEIGHT),
                             QColor(240, 138, 60, 70))
            painter.setPen(QPen(QColor("#f08a3c"), 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(int(x1), 0, int(x1), self.height() - 1)
            painter.drawLine(int(x2), 0, int(x2), self.height() - 1)
            return
        if self._drag_mode != "select":
            return
        rect = QRectF(self._drag_start, self._drag_now).normalized()
        painter.setPen(QPen(QColor("#f08a3c"), 1.0, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(240, 138, 60, 40))
        painter.drawRect(rect)

    # --- мышь -----------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.position().toPoint()
        self._last_click_toggle = None
        if position.y() < HEADER_HEIGHT:
            self._drag_mode = "ruler"
            self._drag_start = position
            self._drag_now = position
            self._ruler_start_time = self.snap(self._time_at_pixel(position.x()))
            self.update()
            return
        index = self._note_index_at(position)
        if index is not None:
            note = self._notes[index]
            rect = self._note_rect(note, self._ranges())
            self._drag_note = index
            self._drag_start = position
            self._drag_now = position
            self._drag_origin_time = self._time_at_pixel(position.x())
            self._drag_changed = False
            self._drag_snapshot = [replace(item) for item in self._notes]
            if rect.right() - position.x() <= EDGE_PX and rect.width() >= EDGE_PX * 2:
                self._drag_mode = "resize"
                self._drag_initial = {index: (note.start, note.end)}
            else:
                self._drag_mode = "move"
                if not note.selected:
                    for other in self._notes:
                        other.selected = False
                    note.selected = True
                    self.selection_changed.emit()
                self._drag_initial = {
                    i: (item.start, item.end)
                    for i, item in enumerate(self._notes)
                    if item.selected
                }
            self.update()
            return
        self._drag_mode = "select"
        self._drag_note = None
        self._drag_start = position
        self._drag_now = position
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position().toPoint()
        lane = int((position.y() - HEADER_HEIGHT) // self._lane_height())
        stem = self._stems[lane] if 0 <= lane < len(self._stems) else None
        if stem != self._hover_stem:
            self._hover_stem = stem
            self.update()
        if self._drag_start is None:
            return
        self._drag_now = position
        if self._drag_mode in ("move", "resize") and self._beyond_slop(position):
            self._apply_note_drag(position)
        self.update()

    def _apply_note_drag(self, position: QPoint) -> None:
        if not self._drag_changed:
            if self._drag_snapshot is not None:
                self._push_snapshot(self._drag_snapshot)
            self._drag_snapshot = None
            self._drag_changed = True
        step = self.snap_step()
        cursor = self._time_at_pixel(position.x())
        if self._drag_mode == "move":
            delta = cursor - self._drag_origin_time
            dragged = self._drag_note
            if dragged is None or dragged not in self._drag_initial:
                return
            initial_start = self._drag_initial[dragged][0]
            snapped_start = grid.snap_value(initial_start + delta, step)
            shift = snapped_start - initial_start
            for index, (old_start, old_end) in self._drag_initial.items():
                length = old_end - old_start
                new_start = clamp(old_start + shift, 0.0, max(0.0, self._duration - length))
                self._notes[index].start = round(new_start, 6)
                self._notes[index].end = round(new_start + length, 6)
        elif self._drag_mode == "resize" and self._drag_note is not None:
            index = self._drag_note
            if not (0 <= index < len(self._notes)):
                return
            updated = editing.resize_note(
                self._notes[index], grid.snap_value(cursor, step),
                step=0.0, duration=self._duration,
            )
            self._notes[index].end = updated.end

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_start is None:
            return
        mode = self._drag_mode
        start = self._drag_start
        finish = event.position().toPoint()
        self._drag_start = None
        self._drag_now = None
        self._drag_mode = None

        if mode == "ruler":
            moved = abs(finish.x() - start.x()) > CLICK_SLOP
            if moved:
                left = self.snap(self._time_at_pixel(start.x()))
                right = self.snap(self._time_at_pixel(finish.x()))
                low, high = sorted((left, right))
                if high - low >= MIN_NOTE_LENGTH:
                    self.set_loop(low, high, True)
                    self.loop_changed.emit(low, high)
            elif self._ruler_start_time is not None:
                self.set_position(self.snap(self._time_at_pixel(finish.x())))
                self.position_changed.emit(self._position)
            self._ruler_start_time = None
            self.update()
            return

        if mode == "move":
            if self._drag_changed:
                self.notes_changed.emit()
                self.selection_changed.emit()
            else:
                index = self._note_index_at(finish)
                if index is not None:
                    previous = self._notes[index].hidden
                    self.toggle_hidden_at(finish)
                    self._last_click_toggle = (index, previous)
            self._drag_note = None
            self._drag_initial = {}
            self._drag_snapshot = None
            self.update()
            return

        if mode == "resize":
            if self._drag_changed:
                self.notes_changed.emit()
            self._drag_note = None
            self._drag_initial = {}
            self._drag_snapshot = None
            self.update()
            return

        # mode == "select": рамка выделения
        if abs(finish.x() - start.x()) <= CLICK_SLOP and abs(finish.y() - start.y()) <= CLICK_SLOP:
            self.clear_selection()
            self.set_position(self.snap(self._time_at_pixel(finish.x())))
            self.position_changed.emit(self._position)
            return
        rect = QRectF(start, finish).normalized()
        additive = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if not additive:
            for note in self._notes:
                note.selected = False
        ranges = self._ranges()
        for note in self._notes:
            if note.stem not in self._stems:
                continue
            if rect.intersects(self._note_rect(note, ranges)):
                note.selected = True
        self.selection_changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.position().toPoint()
        if position.y() < HEADER_HEIGHT:
            return
        index = self._note_index_at(position)
        if index is None:
            return
        if self._last_click_toggle is not None:
            toggled_index, previous_hidden = self._last_click_toggle
            self._last_click_toggle = None
            if toggled_index == index and 0 <= index < len(self._notes):
                self._notes[index].hidden = previous_hidden
                if self._history:
                    self._history.pop()
        self.split_note_at(index, self._time_at_pixel(position.x()))

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        notches = delta / 120.0
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.pan_by(-notches * WHEEL_PAN)
        else:
            anchor = self._time_at_pixel(event.position().x())
            self.zoom_by(WHEEL_STEP ** notches, anchor)
        event.accept()

    # --- клавиатура -----------------------------------------------------

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        modifiers = event.modifiers()
        step = self.snap_step()

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.delete_selected():
                return
        elif key == Qt.Key.Key_Z and modifiers & Qt.KeyboardModifier.ControlModifier:
            if self.undo():
                return
        elif key == Qt.Key.Key_H:
            if self.toggle_hidden_selected():
                return
        elif key == Qt.Key.Key_D and not modifiers & Qt.KeyboardModifier.ControlModifier:
            if self.split_selected_at(self._position):
                return
        elif key == Qt.Key.Key_Up:
            if self.move_selected(dpitch=1):
                return
        elif key == Qt.Key.Key_Down:
            if self.move_selected(dpitch=-1):
                return
        elif key == Qt.Key.Key_Left:
            delta = -step * (4 if modifiers & Qt.KeyboardModifier.ShiftModifier else 1)
            if self.move_selected(dt=delta):
                return
        elif key == Qt.Key.Key_Right:
            delta = step * (4 if modifiers & Qt.KeyboardModifier.ShiftModifier else 1)
            if self.move_selected(dt=delta):
                return
        elif key == Qt.Key.Key_A and modifiers & Qt.KeyboardModifier.ControlModifier:
            for note in self._notes:
                note.selected = True
            self.selection_changed.emit()
            self.update()
            return
        super().keyPressEvent(event)
