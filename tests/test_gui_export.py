"""Экспорт из окна: скрытые ноты и выключенные дорожки не должны попадать в файл."""

from __future__ import annotations

import pretty_midi

from sunomidi_stemscribe.gui.export import ExportNote, build_midi, keep_note, write_midi


def test_visible_note_is_kept() -> None:
    assert keep_note(ExportNote("guitar", 60, 0.0, 1.0), set())


def test_hidden_note_is_skipped() -> None:
    assert not keep_note(ExportNote("guitar", 60, 0.0, 1.0, hidden=True), set())


def test_note_of_muted_stem_is_skipped() -> None:
    assert not keep_note(ExportNote("bass", 40, 0.0, 1.0), {"bass"})


def test_midi_keeps_only_visible_notes_of_enabled_stems() -> None:
    notes = [
        ExportNote("guitar", 60, 0.0, 0.5),
        ExportNote("guitar", 62, 0.5, 1.0, hidden=True),
        ExportNote("bass", 40, 0.0, 1.0),
        ExportNote("drums", 36, 0.0, 0.1),
    ]
    midi = build_midi(notes, muted_stems={"bass"})

    names = [instrument.name for instrument in midi.instruments]
    assert names == ["drums", "guitar"], "дорожки идут по алфавиту, bass выключен"

    guitar = next(inst for inst in midi.instruments if inst.name == "guitar")
    assert [note.pitch for note in guitar.notes] == [60], "скрытая нота не попала в файл"


def test_drums_instrument_is_marked_as_drum() -> None:
    midi = build_midi([ExportNote("drums", 38, 0.0, 0.1)])
    assert midi.instruments[0].is_drum is True


def test_velocity_and_pitch_are_clamped() -> None:
    midi = build_midi([ExportNote("other", 200, 0.0, 0.5, velocity=999)])
    note = midi.instruments[0].notes[0]
    assert note.pitch == 127
    assert note.velocity == 127


def test_zero_length_note_is_dropped() -> None:
    midi = build_midi([ExportNote("other", 60, 1.0, 1.0)])
    assert midi.instruments == []


def test_tempo_is_written_when_given() -> None:
    midi = build_midi([ExportNote("other", 60, 0.0, 1.0)], tempo=75.0)
    _times, tempi = midi.get_tempo_changes()
    assert round(float(tempi[0]), 1) == 75.0


def test_write_midi_reports_counts(tmp_path) -> None:
    path = tmp_path / "out.mid"
    counts = write_midi(path, [
        ExportNote("guitar", 60, 0.0, 0.5),
        ExportNote("guitar", 64, 0.5, 1.0),
        ExportNote("piano", 72, 0.0, 1.0, hidden=True),
    ], muted_stems=set())

    assert path.is_file()
    assert counts == {"total": 2, "guitar": 2}
    loaded = pretty_midi.PrettyMIDI(str(path))
    assert sum(len(inst.notes) for inst in loaded.instruments) == 2
