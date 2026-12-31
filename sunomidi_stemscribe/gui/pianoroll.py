"""Пианоролл: дорожки цветными полосами, ноты плашками, линия позиции.

Виджет рисует ноты и принимает мышь с клавиатурой, а что делать с правками
решает окно: оно вызывает :mod:`sunomidi_stemscribe.gui.export`, когда пора писать файл.

Управление:
    клик по ноте        — скрыть/показать (скрытая нота не попадёт в экспорт)
    протяжка мышью      — выделить рамкой
    Shift + протяжка    — добавить к выделению
    Delete              — удалить выделенное
    H                   — скрыть/показать выделенное
    Ctrl+Z              — отменить последнюю правку
    ↑ ↓                 — сдвинуть выделенное на полутон
    ← →                 — сдвинуть по времени, с Shift — крупнее
    Ctrl+A              — выделить всё
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .theme import BORDER, PANEL, TEXT_DIM, track_color

HEADER_HEIGHT = 22
MIN_LANE = 34
HISTORY_LIMIT = 30
CLICK_SLOP = 4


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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._notes: list[RollNote] = []
        self._stems: list[str] = []
        self._duration = 1.0
        self._position = 0.0
        self._muted: set[str] = set()
        self._drag_start: QPoint | None = None
        self._drag_now: QPoint | None = None
        self._hover_stem: str | None = None
        self._history: list[list[RollNote]] = []

    # --- данные ---------------------------------------------------------

    def set_notes(self, notes: list[RollNote], stems: list[str], duration: float) -> None:
        self._notes = notes
        self._stems = stems or sorted({note.stem for note in notes})
        self._duration = max(duration, 0.001)
        self._history.clear()
        self.update()

    def notes(self) -> list[RollNote]:
        return self._notes

    def set_position(self, seconds: float) -> None:
        self._position = max(0.0, min(seconds, self._duration))
        self.update()

    def set_muted(self, stems: set[str]) -> None:
        self._muted = set(stems)
        self.update()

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

    # --- правки ---------------------------------------------------------

    def _snapshot(self) -> None:
        self._history.append([replace(note) for note in self._notes])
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
        return seconds / self._duration * max(self.width() - 1, 1)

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
        painter.drawLine(0, self.height() - 1, width, self.height() - 1)

        step = self._time_step()
        if step > 0:
            seconds = 0.0
            while seconds <= self._duration:
                x = self._x(seconds)
                painter.setPen(QColor(BORDER))
                painter.drawLine(int(x), HEADER_HEIGHT, int(x), self.height() - 1)
                painter.setPen(QColor(TEXT_DIM))
                painter.drawText(int(x) + 4, 14, f"{int(seconds // 60)}:{int(seconds % 60):02d}")
                seconds += step

    def _draw_notes(self, painter: QPainter) -> None:
        ranges = self._ranges()
        for note in self._notes:
            if note.stem not in self._stems:
                continue
            rect = self._note_rect(note, ranges)
            color = QColor(track_color(note.stem))
            if note.stem in self._muted:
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
        """Шаг вертикальной сетки: чтобы подписей было 8–14 на всю ширину."""
        if self._duration <= 0:
            return 0.0
        target = self._duration / 10.0
        steps = (1, 2, 5, 10, 15, 30, 60, 120, 300)
        return next((step for step in steps if step >= target), 300.0)

    def _draw_playhead(self, painter: QPainter) -> None:
        x = self._x(self._position)
        painter.setPen(QPen(QColor("#f08a3c"), 1.4))
        painter.drawLine(int(x), HEADER_HEIGHT, int(x), self.height() - 1)

    def _draw_drag(self, painter: QPainter) -> None:
        if self._drag_start is None or self._drag_now is None:
            return
        rect = QRectF(self._drag_start, self._drag_now).normalized()
        painter.setPen(QPen(QColor("#f08a3c"), 1.0, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(240, 138, 60, 40))
        painter.drawRect(rect)

    # --- мышь -----------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position().toPoint()
            self._drag_now = self._drag_start
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position().toPoint()
        lane = int((position.y() - HEADER_HEIGHT) // self._lane_height())
        stem = self._stems[lane] if 0 <= lane < len(self._stems) else None
        if stem != self._hover_stem:
            self._hover_stem = stem
            self.update()
        if self._drag_start is not None:
            self._drag_now = position
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_start is None:
            return
        start = self._drag_start
        finish = event.position().toPoint()
        self._drag_start = None
        self._drag_now = None

        moved = (abs(finish.x() - start.x()) > CLICK_SLOP
                 or abs(finish.y() - start.y()) > CLICK_SLOP)
        if not moved:
            if self.toggle_hidden_at(finish):
                return
            self.clear_selection()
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

    # --- клавиатура -----------------------------------------------------

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        modifiers = event.modifiers()
        step = self._duration / 64.0

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.delete_selected():
                return
        elif key == Qt.Key.Key_Z and modifiers & Qt.KeyboardModifier.ControlModifier:
            if self.undo():
                return
        elif key == Qt.Key.Key_H:
            if self.toggle_hidden_selected():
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
