"""Пианоролл: дорожки цветными полосами, ноты плашками, линия позиции.

Виджет только рисует и принимает мышь; что с выделением делать — решает окно.
Пока умеет: показать ноты всех дорожек, подсветить дорожку под курсором,
выделить ноты рамкой и сообщить о выборе сигналом — на этом строится
«оставить в финальном MIDI».
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .theme import BACKGROUND, BORDER, PANEL, TEXT_DIM, track_color

HEADER_HEIGHT = 22
MIN_LANE = 34


@dataclass(slots=True)
class RollNote:
    """Нота для рисования: высота, время, длина и её дорожка."""

    stem: str
    pitch: int
    start: float
    end: float
    velocity: int = 100
    selected: bool = False
    muted: bool = False


class PianoRoll(QWidget):
    """Полотно с дорожками и нотами; вертикальная линия — позиция прослушивания."""

    selection_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self._notes: list[RollNote] = []
        self._stems: list[str] = []
        self._duration = 1.0
        self._position = 0.0
        self._muted: set[str] = set()
        self._drag_start: QPoint | None = None
        self._drag_now: QPoint | None = None
        self._hover_stem: str | None = None

    # --- данные ---------------------------------------------------------

    def set_notes(self, notes: list[RollNote], stems: list[str], duration: float) -> None:
        self._notes = notes
        self._stems = stems or sorted({note.stem for note in notes})
        self._duration = max(duration, 0.001)
        self.update()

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
            painter.drawText(10, top + 15, stem)
            painter.setPen(QColor(BORDER))
            painter.drawLine(0, top, width, top)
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
        by_stem: dict[str, list[RollNote]] = {}
        for note in self._notes:
            by_stem.setdefault(note.stem, []).append(note)
        for stem, notes in by_stem.items():
            if stem not in self._stems:
                continue
            low = min(note.pitch for note in notes)
            high = max(note.pitch for note in notes)
            base = track_color(stem)
            for note in notes:
                x1 = self._x(note.start)
                x2 = max(self._x(note.end), x1 + 2.0)
                y = self._pitch_y(stem, note.pitch, low, high)
                height = max(5.0, min(9.0, self._lane_height() / 6.0))
                color = QColor(base)
                if stem in self._muted or note.muted:
                    color.setAlpha(45)
                else:
                    color.setAlpha(235 if not note.selected else 255)
                rect = QRectF(x1, y, x2 - x1, height)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(color))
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
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position().toPoint()
            self._drag_now = self._drag_start
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position().toPoint()
        index = (position.y() - HEADER_HEIGHT) // LANE_HEIGHT
        stem = self._stems[int(index)] if 0 <= index < len(self._stems) else None
        if stem != self._hover_stem:
            self._hover_stem = stem
            self.update()
        if self._drag_start is not None:
            self._drag_now = position
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_start is None:
            return
        rect = QRectF(self._drag_start, event.position().toPoint()).normalized()
        additive = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if not additive:
            for note in self._notes:
                note.selected = False
        for note in self._notes:
            if note.stem not in self._stems:
                continue
            y = self._pitch_y(note.stem, note.pitch, note.pitch, note.pitch + 1)
            rect_note = QRectF(self._x(note.start), y - 2,
                              max(self._x(note.end) - self._x(note.start), 2.0), 9)
            if rect.intersects(rect_note):
                note.selected = True
        self._drag_start = None
        self._drag_now = None
        self.selection_changed.emit()
        self.update()
