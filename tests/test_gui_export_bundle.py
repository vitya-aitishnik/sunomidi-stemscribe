"""Экспортные наборы из окна: варианты, описания, per-track MIDI, программы."""

from __future__ import annotations

import json
from pathlib import Path

import pretty_midi
import pytest

from sunomidi_stemscribe.gui.export import (
    VARIANT_ALL,
    VARIANT_FINAL,
    VARIANT_FINAL_INITIAL,
    ExportNote,
    ExportOptions,
    build_midi,
    export_bundle,
)


def _write_midi(path: Path, instruments: list[pretty_midi.Instrument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    midi = pretty_midi.PrettyMIDI(initial_tempo=90.0)
    midi.instruments.extend(instruments)
    midi.write(str(path))


def _instrument(name: str, pitch: int, program: int = 0, *, drum: bool = False,
                start: float = 0.0) -> pretty_midi.Instrument:
    instrument = pretty_midi.Instrument(program=program, name=name, is_drum=drum)
    instrument.notes.append(
        pretty_midi.Note(velocity=100, pitch=pitch, start=start, end=start + 1.0)
    )
    return instrument


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    """Каталог out/song с multitrack, пер-стем файлами, стемами и описаниями."""
    root = tmp_path / "out" / "song"
    (root / "midi").mkdir(parents=True)
    (root / "stems" / "htdemucs").mkdir(parents=True)
    (root / "meta.json").write_text(
        json.dumps({"tempo": {"bpm": 90.0, "time_signature": [4, 4]}}), encoding="utf-8"
    )
    _write_midi(root / "midi" / "song.mid", [
        _instrument("bass", 40, 33),
        _instrument("drums", 36, 0, drum=True),
    ])
    _write_midi(root / "midi" / "bass.mid", [_instrument("bass", 50, 33)])
    _write_midi(root / "midi" / "drums.mid", [_instrument("drums", 36, 0, drum=True)])
    (root / "midi" / "bass.notes.json").write_text("{}", encoding="utf-8")
    (root / "midi" / "humanize.json").write_text("{}", encoding="utf-8")
    (root / "stems" / "htdemucs" / "bass.wav").write_bytes(b"RIFF-bass")
    (root / "stems" / "htdemucs" / "manifest.json").write_text("{}", encoding="utf-8")
    return root


NOTES = [
    ExportNote("bass", 52, 0.0, 1.0, velocity=90),
    ExportNote("bass", 55, 1.0, 2.0, hidden=True),
    ExportNote("drums", 36, 0.0, 0.2),
]


# --- build_midi: программы инструментов ---------------------------------------


def test_build_midi_uses_program_per_stem() -> None:
    midi = build_midi(NOTES, programs={"bass": 40, "drums": 5})
    bass = next(inst for inst in midi.instruments if inst.name == "bass")
    drums = next(inst for inst in midi.instruments if inst.name == "drums")
    assert bass.program == 40
    assert bass.is_drum is False
    assert drums.is_drum is True, "drums остаётся каналом 10"
    assert drums.program == 0, "программа ударных игнорируется"


def test_build_midi_program_clamped_and_defaults_to_zero() -> None:
    midi = build_midi(
        [ExportNote("bass", 40, 0.0, 0.5), ExportNote("piano", 60, 0.0, 0.5)],
        programs={"bass": 999},
    )
    programs = {inst.name: inst.program for inst in midi.instruments}
    assert programs == {"bass": 127, "piano": 0}


def test_build_midi_drum_stems_map_marks_custom_drum_track() -> None:
    midi = build_midi([ExportNote("perc", 38, 0.0, 0.1)], programs={"perc": 10},
                      drum_stems={"perc"})
    instrument = midi.instruments[0]
    assert instrument.is_drum is True
    assert instrument.program == 0


def test_write_midi_passes_programs(tmp_path: Path) -> None:
    from sunomidi_stemscribe.gui.export import write_midi

    path = tmp_path / "out.mid"
    write_midi(path, [ExportNote("guitar", 60, 0.0, 0.5)], programs={"guitar": 27})
    loaded = pretty_midi.PrettyMIDI(str(path))
    assert loaded.instruments[0].program == 27


def test_unknown_export_variant_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExportOptions(variant="nope")


# --- варианты экспорта ---------------------------------------------------------


def test_variant_final_writes_only_final_midi(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    result = export_bundle(
        dest, "song-edited.mid", NOTES,
        muted_stems={"drums"}, tempo=90.0, programs={"bass": 40},
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_FINAL),
    )
    assert result["written"] == ["song-edited.mid"]
    assert result["skipped"] == []
    assert result["total"] == 1, "скрытая нота и mute-дорожка не считаются"
    assert not (dest / "stems").exists()
    assert not (dest / "midi").exists()
    loaded = pretty_midi.PrettyMIDI(str(dest / "song-edited.mid"))
    assert [inst.name for inst in loaded.instruments] == ["bass"]
    assert loaded.instruments[0].program == 40
    assert [note.pitch for note in loaded.instruments[0].notes] == [52], "скрытая нота не вышла"


def test_variant_final_plus_initial_copies_opened_midi(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    result = export_bundle(
        dest, "edited.mid", NOTES, muted_stems={"drums"},
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_FINAL_INITIAL),
    )
    assert (dest / "edited.mid").is_file()
    initial = dest / "song-initial.mid"
    assert initial.is_file()
    assert initial.read_bytes() == (project / "midi" / "song.mid").read_bytes()
    assert "song-initial.mid" in result["written"]
    assert result["skipped"] == []


def test_variant_all_copies_stems_per_stem_and_final(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    result = export_bundle(
        dest, "edited.mid", NOTES, muted_stems={"drums"},
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_ALL),
    )
    assert (dest / "edited.mid").is_file()
    assert (dest / "song-initial.mid").is_file()
    assert (dest / "stems" / "htdemucs" / "bass.wav").read_bytes() == b"RIFF-bass"
    assert (dest / "stems" / "htdemucs" / "manifest.json").is_file()
    assert (dest / "midi" / "bass.mid").is_file()
    assert not (dest / "midi" / "drums.mid").exists(), "mute не попадает в экспорт"
    assert not (dest / "midi" / "song.mid").exists(), "multitrack не копируется как пер-стем"
    assert len(result["skipped"]) == 0


def test_export_all_without_sources_logs_skips_and_does_not_fail(tmp_path: Path) -> None:
    dest = tmp_path / "export"
    result = export_bundle(
        dest, "edited.mid", NOTES,
        source_project=tmp_path / "no-such-project",
        options=ExportOptions(variant=VARIANT_ALL, descriptions=True),
    )
    assert (dest / "edited.mid").is_file()
    assert result["total"] == 2
    text = " ".join(result["skipped"])
    assert "стемы" in text
    assert "пер-стем MIDI" in text
    assert "meta.json" in text


# --- описания и per-track MIDI -------------------------------------------------


def test_descriptions_copies_found_and_logs_missing(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    result = export_bundle(
        dest, "edited.mid", NOTES,
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_FINAL, descriptions=True),
    )
    assert (dest / "meta.json").is_file()
    assert (dest / "midi" / "humanize.json").is_file()
    assert (dest / "midi" / "bass.notes.json").is_file()
    assert not (dest / "midi" / "refine.json").exists()
    assert any("refine.json" in reason for reason in result["skipped"]), \
        "отсутствующий refine.json пропущен с записью"


def test_per_track_midi_builds_edited_tracks_and_skips_muted(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    notes = [
        ExportNote("bass", 60, 0.5, 1.5),  # отредактированная нота
        ExportNote("drums", 36, 0.0, 0.2),
    ]
    result = export_bundle(
        dest, "edited.mid", notes, muted_stems={"drums"}, programs={"bass": 34},
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_ALL, per_track_midi=True),
    )
    assert (dest / "midi" / "bass.mid").is_file()
    assert not (dest / "midi" / "drums.mid").exists()
    loaded = pretty_midi.PrettyMIDI(str(dest / "midi" / "bass.mid"))
    assert loaded.instruments[0].program == 34
    note = loaded.instruments[0].notes[0]
    assert (round(note.start, 3), note.pitch) == (0.5, 60), "per-track собирается из правки"
    assert "midi/bass.mid" in result["written"]


def test_per_track_only_in_final_variant(tmp_path: Path, project: Path) -> None:
    dest = tmp_path / "export"
    export_bundle(
        dest, "edited.mid", NOTES, muted_stems={"drums"},
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_FINAL, per_track_midi=True),
    )
    assert sorted(p.name for p in (dest / "midi").glob("*.mid")) == ["bass.mid"]
    assert not (dest / "song-initial.mid").exists()
    assert not (dest / "stems").exists()


# --- надёжность экспорта: samefile, оригиналы, имена, ошибки -------------------


def test_export_into_source_project_skips_identical_copies(tmp_path: Path, project: Path) -> None:
    """Экспорт в каталог источников не падает на samefile и не портит оригиналы."""
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}
    result = export_bundle(
        project, "song-edited.mid", NOTES, muted_stems=set(), tempo=90.0,
        programs={"bass": 40}, source_project=project,
        opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_ALL, descriptions=True),
    )
    assert (project / "song-edited.mid").is_file()
    reason = " ".join(result["skipped"])
    assert "совпадает" in reason
    assert any("стема" in item for item in result["skipped"])
    assert any("meta.json" in item for item in result["skipped"])
    for path, data in before.items():
        assert path.read_bytes() == data, f"оригинал изменён: {path}"


def test_per_track_edited_tracks_do_not_overwrite_originals_in_project(
    tmp_path: Path, project: Path
) -> None:
    """Per-track из правки в каталоге проекта пишется с другим именем."""
    original = (project / "midi" / "bass.mid").read_bytes()
    notes = [ExportNote("bass", 64, 0.0, 1.0)]
    result = export_bundle(
        project, "edited.mid", notes, source_project=project,
        opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_FINAL, per_track_midi=True),
    )
    assert (project / "midi" / "bass.mid").read_bytes() == original
    edited = project / "midi" / "bass-edited.mid"
    assert edited.is_file()
    loaded = pretty_midi.PrettyMIDI(str(edited))
    assert loaded.instruments[0].notes[0].pitch == 64
    assert any("не перезаписан" in item for item in result["skipped"])
    assert "midi/bass-edited.mid" in result["written"]


def test_per_track_filenames_are_sanitized(tmp_path: Path) -> None:
    """Стемы с ``../`` и недопустимыми символами не уводят файлы наружу."""
    from sunomidi_stemscribe.gui.export import safe_filename

    assert safe_filename("../evil") == "_evil"
    assert safe_filename("a/b") == "a_b"
    assert safe_filename("..") == "track"
    assert safe_filename('drums:hat?*') == "drums_hat__"

    dest = tmp_path / "export"
    stems = ["../evil", "a/b", 'drums:hat?*', "ok"]
    notes = [ExportNote(stem, 60, 0.0, 0.5) for stem in stems]
    result = export_bundle(
        dest, "out.mid", notes,
        options=ExportOptions(variant=VARIANT_FINAL, per_track_midi=True),
    )
    midi_dir = dest / "midi"
    files = sorted(path.name for path in midi_dir.glob("*.mid"))
    assert files == sorted(["_evil.mid", "a_b.mid", "drums_hat__.mid", "ok.mid"])
    for path in midi_dir.glob("*.mid"):
        assert path.resolve().parent == midi_dir.resolve()
    assert not (tmp_path / "evil.mid").exists()
    assert not (tmp_path / "midi").exists()
    assert len(result["written"]) == 5


def test_per_track_write_error_goes_to_skipped_and_other_tracks_still_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OSError на одной дорожке не обрывает экспорт: причина в skipped."""
    import sunomidi_stemscribe.gui.export as export_module

    original = export_module.write_midi

    def flaky(path: Path, notes, *args, **kwargs):
        if path.name == "bass.mid":
            raise OSError("диск переполнен")
        return original(path, notes, *args, **kwargs)

    monkeypatch.setattr(export_module, "write_midi", flaky)
    notes = [ExportNote("bass", 40, 0.0, 1.0), ExportNote("guitar", 60, 0.0, 1.0)]
    result = export_bundle(
        tmp_path / "export", "out.mid", notes,
        options=ExportOptions(variant=VARIANT_FINAL, per_track_midi=True),
    )
    assert (tmp_path / "export" / "midi" / "guitar.mid").is_file()
    assert any("bass" in item and "не записан" in item for item in result["skipped"])


def test_per_stem_midi_with_wrong_instrument_count_is_logged_in_skipped(
    tmp_path: Path, project: Path
) -> None:
    """Пер-стем файл с числом инструментов != 1 пропускается с записью в лог."""
    _write_midi(project / "midi" / "duo.mid", [
        _instrument("lead", 60, 0),
        _instrument("pad", 64, 0),
    ])
    result = export_bundle(
        tmp_path / "export", "edited.mid", NOTES, muted_stems=set(),
        source_project=project, opened_midi=project / "midi" / "song.mid",
        options=ExportOptions(variant=VARIANT_ALL),
    )
    assert any("duo.mid" in item and "инструментов 2" in item for item in result["skipped"])
    assert not (tmp_path / "export" / "midi" / "duo.mid").exists()
