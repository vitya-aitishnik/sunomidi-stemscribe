"""Экспорт из окна в MIDI: только включённые дорожки и только видимые ноты.

Логика вынесена из виджета, чтобы её можно было проверить тестами без Qt:
на входе список нот и множество выключенных дорожек, на выходе файл MIDI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pretty_midi


@dataclass(slots=True)
class ExportNote:
    """Нота, готовая к записи: та же структура, что и на пианоролле."""

    stem: str
    pitch: int
    start: float
    end: float
    velocity: int = 100
    hidden: bool = False


def keep_note(note: ExportNote, muted_stems: set[str]) -> bool:
    """Нота попадает в файл, если она видима и её дорожка не выключена."""
    return not note.hidden and note.stem not in muted_stems


def build_midi(notes: list[ExportNote], muted_stems: set[str] | None = None,
               tempo: float | None = None) -> pretty_midi.PrettyMIDI:
    """Собрать объект MIDI: по инструменту на каждую дорожку, порядок устойчивый."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo) if tempo else pretty_midi.PrettyMIDI()
    muted = muted_stems or set()

    by_stem: dict[str, list[ExportNote]] = {}
    for note in notes:
        if keep_note(note, muted):
            by_stem.setdefault(note.stem, []).append(note)

    for stem in sorted(by_stem):
        instrument = pretty_midi.Instrument(program=0, name=stem, is_drum=stem.startswith("drums"))
        for note in sorted(by_stem[stem], key=lambda item: (item.start, item.pitch)):
            if note.end <= note.start:
                continue
            instrument.notes.append(pretty_midi.Note(
                velocity=max(1, min(int(note.velocity), 127)),
                pitch=max(0, min(int(note.pitch), 127)),
                start=max(0.0, float(note.start)),
                end=float(note.end),
            ))
        if instrument.notes:
            midi.instruments.append(instrument)
    return midi


def write_midi(path: Path, notes: list[ExportNote], muted_stems: set[str] | None = None,
               tempo: float | None = None) -> dict[str, int]:
    """Записать файл и вернуть, что именно попало внутрь."""
    midi = build_midi(notes, muted_stems, tempo)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    counts = {instrument.name: len(instrument.notes) for instrument in midi.instruments}
    return {"total": sum(counts.values()), **counts}
