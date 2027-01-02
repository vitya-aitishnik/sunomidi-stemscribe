"""Окно: загрузка meta/BPM, M/S, программы, транспорт, loop, диалог экспорта."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pretty_midi
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:  # на Linux без libGL PySide6 не грузится — там тест просто пропускается
    from PySide6.QtWidgets import QApplication

    from sunomidi_stemscribe.gui import export, grid, playback
    from sunomidi_stemscribe.gui.export import ExportOptions
    from sunomidi_stemscribe.gui.export_dialog import ExportDialog
    from sunomidi_stemscribe.gui.window import (
        MainWindow,
        ensure_midi_suffix,
        read_meta_analysis,
    )
except ImportError as exc:  # noqa: BLE001 - причина попадает в отчёт
    pytest.skip(f"PySide6 недоступен: {exc}", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def _make_song(tmp_path: Path, bpm: float = 90.0) -> tuple[Path, Path]:
    root = tmp_path / "out" / "song"
    midi_dir = root / "midi"
    midi_dir.mkdir(parents=True)
    (root / "meta.json").write_text(
        json.dumps({"tempo": {"bpm": bpm, "time_signature": [4, 4]}}), encoding="utf-8"
    )
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    bass = pretty_midi.Instrument(program=33, name="bass")
    bass.notes.append(pretty_midi.Note(velocity=100, pitch=40, start=0.0, end=4.0))
    bass.notes.append(pretty_midi.Note(velocity=90, pitch=43, start=4.0, end=6.0))
    drums = pretty_midi.Instrument(program=0, name="drums", is_drum=True)
    drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.2))
    guitar = pretty_midi.Instrument(program=27, name="guitar")
    guitar.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=1.0, end=3.0))
    midi.instruments.extend([bass, drums, guitar])
    midi_path = midi_dir / "song.mid"
    midi.write(str(midi_path))
    return root, midi_path


@pytest.fixture()
def window(app, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STEMSCRIBE_PLAYBACK", "null")
    root, midi_path = _make_song(tmp_path)
    widget = MainWindow()
    widget.load_midi(midi_path)
    yield widget
    widget.close()


def _row(window: MainWindow, stem: str):
    return next(row for row in window._rows if row.stem == stem)


# --- загрузка ------------------------------------------------------------------


def test_load_midi_reads_bpm_programs_and_drums(window: MainWindow) -> None:
    assert window._bpm == pytest.approx(90.0)
    assert window.bpm_chip.text() == "90.00 BPM"
    assert window.roll.tempo() == pytest.approx(90.0)
    assert window.snap_label.text() == f"шаг 1/{window.roll.snap_denominator()}"
    assert window.roll.snap_step() == pytest.approx(
        grid.snap_seconds(90.0, window.roll.snap_denominator())
    )
    bass = _row(window, "bass")
    drums = _row(window, "drums")
    guitar = _row(window, "guitar")
    assert bass.program.currentIndex() == 33
    assert guitar.program.currentIndex() == 27
    assert drums.program.isEnabled() is False, "у ударных выбор программы выключен"
    assert bass.program.isEnabled() is True
    assert window._drum_stems == {"drums"}


def test_load_midi_without_meta_falls_back_to_120(app, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STEMSCRIBE_PLAYBACK", "null")
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, name="other")
    instrument.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0))
    midi.instruments.append(instrument)
    path = tmp_path / "lonely.mid"
    midi.write(str(path))
    widget = MainWindow()
    widget.load_midi(path)
    assert widget._bpm == pytest.approx(grid.DEFAULT_BPM)
    assert widget.roll.tempo() == pytest.approx(grid.DEFAULT_BPM)
    widget.close()


# --- mute / solo / программа ---------------------------------------------------


def test_mute_button_toggles_the_same_state_as_keep_checkbox(window: MainWindow) -> None:
    bass = _row(window, "bass")
    assert bass.is_muted() is False and bass.check.isChecked() is True
    bass.mute.click()
    assert bass.is_muted() is True
    assert bass.check.isChecked() is False, "M и галочка — один мьют"
    assert window.muted_stems() == {"bass"}
    assert window.roll._muted == {"bass"}
    bass.mute.click()
    assert bass.is_muted() is False
    assert bass.check.isChecked() is True
    assert window.muted_stems() == set()


def test_unchecking_keep_checkbox_marks_mute_button(window: MainWindow) -> None:
    guitar = _row(window, "guitar")
    guitar.check.setChecked(False)
    assert guitar.mute.isChecked() is True
    assert guitar.is_muted() is True
    assert window.muted_stems() == {"guitar"}


def test_solo_does_not_affect_export(window: MainWindow, tmp_path: Path) -> None:
    _row(window, "guitar").solo.click()
    assert window.solo_stems() == {"guitar"}
    assert window.muted_stems() == set()
    assert window.player._solo == {"guitar"}
    target = tmp_path / "export" / "out.mid"
    window.save_bundle(ExportOptions(), target)
    loaded = pretty_midi.PrettyMIDI(str(target))
    assert sorted(inst.name for inst in loaded.instruments) == ["bass", "drums", "guitar"], \
        "solo не убирает дорожки из экспорта"
    assert all(inst.is_drum is False or inst.name == "drums" for inst in loaded.instruments)


def test_muted_track_is_not_exported(window: MainWindow, tmp_path: Path) -> None:
    _row(window, "drums").mute.click()
    target = tmp_path / "export" / "out.mid"
    window.save_bundle(ExportOptions(), target)
    loaded = pretty_midi.PrettyMIDI(str(target))
    assert sorted(inst.name for inst in loaded.instruments) == ["bass", "guitar"]


def test_program_change_goes_to_export(window: MainWindow, tmp_path: Path) -> None:
    _row(window, "bass").program.setCurrentIndex(40)
    assert window._programs["bass"] == 40
    assert "Violin" in window.log.text()
    target = tmp_path / "export" / "out.mid"
    window.save_bundle(ExportOptions(), target)
    loaded = pretty_midi.PrettyMIDI(str(target))
    programs = {inst.name: inst.program for inst in loaded.instruments}
    assert programs == {"bass": 40, "drums": 0, "guitar": 27}
    assert next(inst for inst in loaded.instruments if inst.name == "drums").is_drum is True


# --- транспорт и loop ----------------------------------------------------------


def test_play_and_stop_with_null_backend(window: MainWindow) -> None:
    window.roll.set_position(0.0)
    window.play_button.click()
    assert window.player.is_playing() is True
    assert "Стоп" in window.play_button.text()
    assert window._timer.isActive() is True
    window.play_button.click()
    assert window.player.is_playing() is False
    assert "Играть" in window.play_button.text()
    assert window._timer.isActive() is False


def test_play_without_notes_does_not_start(app, monkeypatch) -> None:
    monkeypatch.setenv("STEMSCRIBE_PLAYBACK", "null")
    widget = MainWindow()
    widget.start_playback()
    assert widget.player.is_playing() is False
    assert "нет нот" in widget.log.text().lower()
    widget.close()


def test_loop_a_b_buttons_set_region_and_enable_loop(window: MainWindow) -> None:
    window.roll.set_position(2.0)
    window.loop_a_button.click()
    window.roll.set_position(4.0)
    window.loop_b_button.click()
    a, b, enabled = window.roll.loop()
    assert enabled is True
    assert window.loop_check.isChecked() is True
    assert a == pytest.approx(window.roll.snap(2.0))
    assert b == pytest.approx(window.roll.snap(4.0))
    assert window.player.loop() == (pytest.approx(a), pytest.approx(b), True)
    window.loop_check.setChecked(False)
    assert window.roll.loop()[2] is False
    assert window.player.loop()[2] is False
    window.loop_check.setChecked(True)
    assert window.player.loop()[2] is True


def test_loop_b_before_a_is_rejected(window: MainWindow) -> None:
    window.roll.set_position(4.0)
    window.loop_a_button.click()
    window.roll.set_position(2.0)
    window.loop_b_button.click()
    assert "правее" in window.log.text().lower()
    assert window.loop_check.isChecked() is False
    assert window.roll.loop()[2] is False


def test_ruler_drag_signal_sets_loop(window: MainWindow) -> None:
    window.roll.loop_changed.emit(1.0, 3.0)
    assert window.loop_check.isChecked() is True
    assert window.roll.loop() == (1.0, 3.0, True)
    assert window.player.loop()[2] is True


def test_click_on_roll_sets_player_position(window: MainWindow) -> None:
    window.roll.position_changed.emit(3.0)
    assert window.player.position() == pytest.approx(3.0)
    assert window.roll.position() == pytest.approx(3.0)
    assert window.position_label.text().startswith("0:03.0") or \
        window.position_label.text().startswith("0:3.0")


# --- экспорт из окна -----------------------------------------------------------


def test_save_bundle_reports_skipped_sources_in_log(window: MainWindow, tmp_path: Path) -> None:
    target = tmp_path / "export" / "song-edited.mid"
    options = ExportOptions(variant=export.VARIANT_ALL, descriptions=True)
    result = window.save_bundle(options, target)
    assert target.is_file()
    assert "пропущено" in window.log.text().lower()
    assert any("stems" in reason or "стемы" in reason for reason in result["skipped"])


def test_export_dialog_defaults_and_options(app) -> None:
    dialog = ExportDialog()
    options = dialog.options()
    assert options == ExportOptions(variant=export.VARIANT_FINAL, descriptions=False,
                                    per_track_midi=False)
    dialog.all_radio.setChecked(True)
    dialog.descriptions_check.setChecked(True)
    dialog.per_track_check.setChecked(True)
    chosen = dialog.options()
    assert chosen.variant == export.VARIANT_ALL
    assert chosen.descriptions is True
    assert chosen.per_track_midi is True
    again = ExportDialog(options=chosen).options()
    assert again == chosen


# --- правки по ревью: поток, mute/solo/program в игре, ошибки, аргументы -------


def test_mute_solo_program_while_playing_restart_audio(window: MainWindow) -> None:
    """Mute/solo/инструмент во время игры перезапускают звук с новой позиции."""
    window.roll.set_position(0.0)
    window.play_button.click()
    assert window.player.is_playing() is True
    backend = window.player.backend
    assert isinstance(backend, playback.NullBackend)
    initial = len(backend.played)

    _row(window, "drums").mute.click()
    assert window.player.is_playing() is True
    assert len(backend.played) == initial + 1
    assert window.player._muted == {"drums"}

    _row(window, "guitar").solo.click()
    assert len(backend.played) == initial + 2
    assert window.player._solo == {"guitar"}

    _row(window, "bass").program.setCurrentIndex(40)
    assert len(backend.played) == initial + 3
    assert window.player._programs["bass"] == 40
    assert window._timer.isActive() is True
    window.stop_playback()


class _SlowBackend:
    """Медленный бэкенд, которому нужен WAV: Play не должен его ждать."""

    needs_audio = True

    def __init__(self) -> None:
        self.played: list[Path] = []
        self.stops = 0

    def play_file(self, path: Path, offset: float = 0.0) -> None:
        self.played.append(Path(path))

    def stop(self) -> None:
        self.stops += 1


def test_playback_with_slow_render_does_not_freeze_gui(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = playback.synthesize

    def slow(*args, **kwargs):
        time.sleep(0.3)
        return original(*args, **kwargs)

    monkeypatch.setattr(playback, "synthesize", slow)
    backend = _SlowBackend()
    window.player.backend = backend
    window.player.cleanup()
    window.player._workdir = None
    window.roll.set_position(0.0)
    started = time.monotonic()
    window.play_button.click()
    assert time.monotonic() - started < 0.2, "клик Play не ждёт синтеза"
    assert window.player.is_playing() is True
    assert window.player.wait_for_render()
    assert len(backend.played) == 1
    assert window.roll.position() < 0.3, "playhead не убежал вперёд от звука"
    window.stop_playback()


def test_ensure_midi_suffix_does_not_eat_dotted_name() -> None:
    assert ensure_midi_suffix(Path("my song v1.2")) == Path("my song v1.2.mid")
    assert ensure_midi_suffix(Path("my song")) == Path("my song.mid")
    assert ensure_midi_suffix(Path("song.mid")) == Path("song.mid")
    assert ensure_midi_suffix(Path("SONG.MID")) == Path("SONG.MID")


def test_broken_midi_is_reported_in_log_not_raised(
    window: MainWindow, tmp_path: Path
) -> None:
    bad = tmp_path / "broken.mid"
    bad.write_bytes(b"this is not a midi file")
    old_midi = window._midi
    old_notes = len(window.roll.notes())
    assert window.load_midi(bad) is False
    assert "не удалось" in window.log.text().lower()
    assert window._midi == old_midi
    assert len(window.roll.notes()) == old_notes


def test_parse_args_without_value_does_not_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import sys

    from sunomidi_stemscribe.gui import __main__ as gui_main

    midi, screenshot, error = gui_main.parse_args(["--midi"])
    assert midi is None and screenshot is None
    assert error is not None and "--midi" in error

    midi, screenshot, error = gui_main.parse_args(["--midi", "--screenshot", "s.png"])
    assert midi is None and screenshot == Path("s.png")
    assert error is not None and "--midi" in error

    midi, screenshot, error = gui_main.parse_args(
        ["--midi", "song.mid", "--screenshot", "s.png", "--midi=other.mid"]
    )
    assert midi == Path("other.mid") and screenshot == Path("s.png") and error is None
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    assert gui_main.main(["--midi"]) == 2


def test_read_meta_analysis_is_shared_helper(tmp_path: Path) -> None:
    root = tmp_path / "out" / "song"
    (root / "midi").mkdir(parents=True)
    midi = root / "midi" / "song.mid"
    (root / "meta.json").write_text(
        json.dumps({"tempo": {"bpm": 93.5}, "key": {"label": "A minor"}}), encoding="utf-8"
    )
    assert read_meta_analysis(midi) == (93.5, "A minor")
    assert MainWindow._read_bpm(midi) == pytest.approx(93.5)

    (root / "meta.json").write_text("{битый", encoding="utf-8")
    assert read_meta_analysis(midi) is None
    assert MainWindow._read_bpm(midi) == pytest.approx(grid.DEFAULT_BPM)

    (root / "meta.json").write_text(json.dumps({"tempo": {"bpm": 100}}), encoding="utf-8")
    assert read_meta_analysis(midi) == (100.0, "—")
