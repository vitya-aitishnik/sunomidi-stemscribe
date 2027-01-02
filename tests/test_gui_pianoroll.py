"""Пианоролл без экрана: зум, сетка, loop, правка нот мышью и клавиатурой.

Тест требует Qt (на Linux без libGL модуль пропускается — как и остальные
GUI-тесты); вся арифметика сетки и правки проверяется отдельно в
``test_gui_grid.py``.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:  # на Linux без libGL PySide6 не грузится — там тест просто пропускается
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from sunomidi_stemscribe.gui import grid
    from sunomidi_stemscribe.gui.pianoroll import PianoRoll, RollNote
except ImportError as exc:  # noqa: BLE001 - причина попадает в отчёт
    pytest.skip(f"PySide6 недоступен: {exc}", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def roll(app):
    widget = PianoRoll()
    widget.resize(800, 300)
    widget.set_tempo(120.0)
    widget.set_notes(
        [
            RollNote("bass", 40, 10.0, 12.0, velocity=90),
            RollNote("drums", 36, 0.0, 0.5),
        ],
        ["bass", "drums"],
        60.0,
    )
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def _x_at(roll: PianoRoll, seconds: float) -> int:
    return int(round(roll._x(seconds)))


# --- сетка и зум ---------------------------------------------------------------


def test_default_snap_is_quarter_and_step_matches_bpm(roll) -> None:
    assert roll.snap_label() == "1/4"
    assert roll.snap_step() == pytest.approx(grid.snap_seconds(120.0, 4))
    assert roll.tempo() == 120.0


def test_zoom_changes_visible_range_and_snap_step(roll) -> None:
    assert roll.visible_range() == (0.0, 60.0)
    roll.zoom_by(8.0, anchor_time=10.0)
    assert roll.zoom() == pytest.approx(8.0)
    start, end = roll.visible_range()
    assert end - start == pytest.approx(60.0 / 8.0)
    assert start <= 10.0 <= end, "зум держит точку под курсором"
    assert roll.snap_label() in {"1/8", "1/16", "1/32"}
    assert roll.snap_denominator() == grid.denominator_for_zoom(roll.px_per_beat())
    roll.zoom_by(0.0001, anchor_time=10.0)
    assert roll.zoom() == 1.0, "минимальный зум — вся песня"


def test_wheel_zooms_and_shift_wheel_pans(roll) -> None:
    angle = QPoint(0, 120)
    event = QWheelEvent(
        QPointF(400, 150), QPointF(400, 150), QPoint(0, 0), angle,
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )
    roll.wheelEvent(event)
    assert roll.zoom() > 1.0
    assert roll.snap_label() == f"1/{roll.snap_denominator()}"
    zoomed = roll.zoom()
    roll.zoom_by(4.0, anchor_time=30.0)
    before = roll.visible_range()
    pan_event = QWheelEvent(
        QPointF(400, 150), QPointF(400, 150), QPoint(0, 0), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ShiftModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )
    roll.wheelEvent(pan_event)
    after = roll.visible_range()
    assert roll.zoom() == pytest.approx(zoomed * 4.0), "Shift+колесо не меняет зум"
    assert after[0] != before[0], "Shift+колесо прокручивает время"


def test_bpm_change_update_snap(roll) -> None:
    slow = roll.snap_step()
    roll.set_tempo(60.0)
    assert roll.snap_step() == pytest.approx(slow * 2.0)
    roll.set_tempo(0.0)
    assert roll.tempo() == 120.0, "без BPM — 120"


# --- playhead и loop -----------------------------------------------------------


def test_click_on_ruler_sets_snapped_playhead(roll) -> None:
    positions: list[float] = []
    roll.position_changed.connect(positions.append)
    x = _x_at(roll, 10.2)
    QTest.mouseClick(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(x, 8))
    assert roll.position() == pytest.approx(10.0), "позиция привязана к сетке 1/4"
    assert positions == [pytest.approx(10.0)]


def test_drag_on_ruler_sets_loop_region(roll) -> None:
    regions: list[tuple[float, float]] = []
    roll.loop_changed.connect(lambda a, b: regions.append((a, b)))
    QTest.mousePress(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(_x_at(roll, 4.0), 8))
    QTest.mouseMove(roll, QPoint(_x_at(roll, 9.0), 8))
    QTest.mouseRelease(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       QPoint(_x_at(roll, 9.0), 8))
    assert regions == [(4.0, 9.0)]
    assert roll.loop() == (4.0, 9.0, True)


def test_set_loop_rejects_inverted_region(roll) -> None:
    roll.set_loop(5.0, 3.0, True)
    assert roll.loop() == (0.0, 0.0, False)
    roll.set_loop(2.0, 4.0, True)
    roll.set_loop(2.0, 4.0, False)
    assert roll.loop() == (2.0, 4.0, False), "регион виден, но выключен"


# --- правка нот ----------------------------------------------------------------


def test_click_note_toggles_hidden(roll) -> None:
    rect = roll._note_rect(roll.notes()[0], roll._ranges())
    point = QPoint(int(rect.center().x()), int(rect.center().y()))
    QTest.mouseClick(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert roll.notes()[0].hidden is True
    QTest.mouseClick(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert roll.notes()[0].hidden is False


def test_drag_note_moves_with_snap_and_undo(roll) -> None:
    note = roll.notes()[0]
    rect = roll._note_rect(note, roll._ranges())
    start_point = QPoint(int(rect.center().x()), int(rect.center().y()))
    finish = QPoint(start_point.x() + 30, start_point.y())
    QTest.mousePress(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start_point)
    QTest.mouseMove(roll, finish)
    QTest.mouseRelease(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, finish)
    moved = roll._time_at_pixel(start_point.x() + 30) - roll._time_at_pixel(start_point.x())
    expected = roll.snap(10.0 + moved)
    assert note.start == pytest.approx(expected)
    assert note.end == pytest.approx(note.start + 2.0), "длина сохраняется"
    assert note.start > 10.0
    assert note.hidden is False
    assert roll.undo() is True
    assert roll.notes()[0].start == pytest.approx(10.0)


def test_drag_right_edge_resizes_with_snap_and_undo(roll) -> None:
    note = roll.notes()[0]
    rect = roll._note_rect(note, roll._ranges())
    press = QPoint(int(rect.right()) - 2, int(rect.center().y()))
    move = QPoint(press.x() + 40, press.y())
    QTest.mousePress(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, press)
    QTest.mouseMove(roll, move)
    QTest.mouseRelease(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, move)
    assert note.start == pytest.approx(10.0)
    assert note.end > 12.0
    step = roll.snap_step()
    assert abs(note.end / step - round(note.end / step)) < 1e-6, "конец привязан к сетке"
    assert roll.undo() is True
    assert roll.notes()[0].end == pytest.approx(12.0)


def test_resize_note_public_method_snaps(roll) -> None:
    assert roll.resize_note(0, 13.1) is True
    assert roll.notes()[0].end == pytest.approx(13.0)
    assert roll.undo() is True
    assert roll.notes()[0].end == pytest.approx(12.0)


def test_double_click_splits_note_at_click_and_does_not_hide(roll) -> None:
    note = roll.notes()[0]
    rect = roll._note_rect(note, roll._ranges())
    point = QPoint(int(round(roll._x(11.0))), int(rect.center().y()))
    QTest.mouseDClick(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    notes = [n for n in roll.notes() if n.stem == "bass"]
    assert len(notes) == 2, "нота разделена на две"
    assert notes[0].start == pytest.approx(10.0)
    assert notes[0].end == pytest.approx(11.0)
    assert notes[1].start == pytest.approx(11.0)
    assert notes[1].end == pytest.approx(12.0)
    assert all(not n.hidden for n in notes), "двойной клик не скрывает ноту"
    assert roll.undo() is True
    assert len([n for n in roll.notes() if n.stem == "bass"]) == 1


def test_d_key_splits_selected_at_playhead(roll) -> None:
    roll.notes()[0].selected = True
    roll.set_position(11.0)
    QTest.keyClick(roll, Qt.Key.Key_D)
    starts = sorted(n.start for n in roll.notes() if n.stem == "bass")
    assert starts == [10.0, 11.0]


def test_split_selected_ignores_note_outside_playhead(roll) -> None:
    roll.notes()[0].selected = True
    roll.set_position(5.0)
    assert roll.split_selected_at(5.0) == 0
    assert len(roll.notes()) == 2


def test_delete_selected_and_undo(roll) -> None:
    roll.notes()[0].selected = True
    assert roll.delete_selected() == 1
    assert len(roll.notes()) == 1
    assert roll.undo() is True
    assert len(roll.notes()) == 2


def test_arrow_keys_move_selected_by_grid_step(roll) -> None:
    roll.notes()[0].selected = True
    QTest.keyClick(roll, Qt.Key.Key_Right)
    assert roll.notes()[0].start == pytest.approx(10.5, abs=1e-6)
    QTest.keyClick(roll, Qt.Key.Key_Up)
    assert roll.notes()[0].pitch == 41


def test_hide_selected_keeps_export_meaning(roll) -> None:
    roll.notes()[0].selected = True
    assert roll.toggle_hidden_selected() == 1
    assert roll.stats()["скрыто"] == 1
    assert roll.undo() is True
    assert roll.stats()["скрыто"] == 0
