"""Экспорт из окна: финальный MIDI, исходники и описания в выбранный каталог.

Логика вынесена из виджета, чтобы её можно было проверить тестами без Qt:
на входе ноты, выключенные дорожки, программы инструментов и параметры
экспорта, на выходе файлы и отчёт «что записано / что скопировано / что не
нашлось».

Три варианта сохранения (:class:`ExportOptions`):

* ``final`` — только отредактированный multitrack MIDI;
* ``final+initial`` — финальный и первоначальный (открытый) MIDI;
* ``all`` — финальный, первоначальный, пер-стем ``<stem>.mid`` из исходного
  каталога и стемы ``stems/<model>/*.wav`` (с ``manifest.json``).

Две галочки добавляются к любому варианту: описания (``meta.json``,
``humanize.json``, ``refine.json``, ``*.notes.json`` — что найдётся рядом с
исходным ``song.mid``) и MIDI по дорожкам (``<stem>.mid``, собранные из
текущей правки).  Исходники берутся из каталога открытого ``song.mid``
(``out/<song>``); если файла нет — он пропускается и попадает в ``skipped``,
экспорт не падает.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pretty_midi

from .playback import is_drum_stem

#: Варианты сохранения: только финальный, финальный + первоначальный, всё.
VARIANT_FINAL = "final"
VARIANT_FINAL_INITIAL = "final+initial"
VARIANT_ALL = "all"
EXPORT_VARIANTS: tuple[str, ...] = (VARIANT_FINAL, VARIANT_FINAL_INITIAL, VARIANT_ALL)

#: Описания рядом с MIDI, которые копируются галочкой «экспортировать описания».
DESCRIPTION_FILES: tuple[str, ...] = ("humanize.json", "refine.json")


@dataclass(slots=True)
class ExportNote:
    """Нота, готовая к записи: та же структура, что и на пианоролле."""

    stem: str
    pitch: int
    start: float
    end: float
    velocity: int = 100
    hidden: bool = False


@dataclass(slots=True)
class ExportOptions:
    """Что сохранить из окна: вариант набора файлов и две галочки."""

    variant: str = VARIANT_FINAL
    descriptions: bool = False
    per_track_midi: bool = False

    def __post_init__(self) -> None:
        if self.variant not in EXPORT_VARIANTS:
            raise ValueError(f"неизвестный вариант экспорта: {self.variant}")


def keep_note(note: ExportNote, muted_stems: set[str]) -> bool:
    """Нота попадает в файл, если она видима и её дорожка не выключена."""
    return not note.hidden and note.stem not in muted_stems


def _clamp_program(program: int) -> int:
    return max(0, min(127, int(program)))


#: Символы, недопустимые в имени файла на Windows (и разделители путей).
_ILLEGAL_NAME_CHARS = frozenset('/\\:*?"<>|')


def safe_filename(stem: str) -> str:
    """Имя файла из имени стема: без ``/``, ``..`` и недопустимых символов.

    Стем приходит из MIDI/пайплайна и может содержать что угодно; без чистки
    ``../x`` уводил бы файл наружу каталога экспорта, а ``:``/``?`` роняли
    запись на Windows.
    """
    text = str(stem)
    cleaned = "".join("_" if char in _ILLEGAL_NAME_CHARS or ord(char) < 32 else char
                      for char in text)
    cleaned = cleaned.strip().strip(".")
    if not cleaned or cleaned in {".", ".."}:
        return "track"
    return cleaned[:120]


def build_midi(
    notes: list[ExportNote],
    muted_stems: set[str] | None = None,
    tempo: float | None = None,
    programs: Mapping[str, int] | None = None,
    drum_stems: Iterable[str] | None = None,
) -> pretty_midi.PrettyMIDI:
    """Собрать объект MIDI: по инструменту на дорожку, порядок устойчивый.

    ``programs`` — GM-программа (0–127) по имени стема; ударные всегда остаются
    ударными на канале 10 (``is_drum=True``), их программа игнорируется.
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo) if tempo else pretty_midi.PrettyMIDI()
    muted = muted_stems or set()
    program_map = dict(programs or {})
    drum_set = set(drum_stems or ())

    by_stem: dict[str, list[ExportNote]] = {}
    for note in notes:
        if keep_note(note, muted):
            by_stem.setdefault(note.stem, []).append(note)

    for stem in sorted(by_stem):
        drum = stem in drum_set or is_drum_stem(stem)
        program = 0 if drum else _clamp_program(program_map.get(stem, 0))
        instrument = pretty_midi.Instrument(program=program, name=stem, is_drum=drum)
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


def write_midi(
    path: Path,
    notes: list[ExportNote],
    muted_stems: set[str] | None = None,
    tempo: float | None = None,
    programs: Mapping[str, int] | None = None,
    drum_stems: Iterable[str] | None = None,
) -> dict[str, int]:
    """Записать файл и вернуть, что именно попало внутрь."""
    midi = build_midi(notes, muted_stems, tempo, programs, drum_stems)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    counts = {instrument.name: len(instrument.notes) for instrument in midi.instruments}
    return {"total": sum(counts.values()), **counts}


# --- набор файлов -------------------------------------------------------------


def _relative(path: Path, base: Path) -> str:
    """Путь относительно каталога экспорта, в POSIX-виде."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def _same_file(source: Path, target: Path) -> bool:
    """Указывают ли пути на один и тот же файл (сравнение без исключений)."""
    try:
        if source.resolve() == target.resolve():
            return True
        return target.exists() and source.samefile(target)
    except OSError:
        return False


def _copy_file(source: Path, target: Path, written: list[str], skipped: list[str], base: Path,
               label: str) -> bool:
    """Скопировать файл; отсутствие/совпадение/ошибка — в ``skipped``, не падать."""
    if not source.is_file():
        skipped.append(f"{label}: файл не найден — {source}")
        return False
    if _same_file(source, target):
        skipped.append(f"{label}: совпадает с исходником — пропущено")
        return False
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    except OSError as exc:
        skipped.append(f"{label}: не скопировано — {exc}")
        return False
    written.append(_relative(target, base))
    return True


def _source_project(source_project: Path | str | None, opened_midi: Path | None) -> Path | None:
    """Каталог песни ``out/<song>``: явный или выведенный из открытого MIDI."""
    if source_project is not None:
        return Path(source_project)
    if opened_midi is not None:
        parent = Path(opened_midi).parent
        return parent.parent if parent.name == "midi" else parent
    return None


def _source_midi_dir(project: Path | None) -> Path | None:
    return project / "midi" if project is not None else None


def _initial_midi(project: Path | None, opened_midi: Path | None) -> Path | None:
    """Первоначальный multitrack: открытый файл, иначе ``midi/<song>.mid``."""
    if opened_midi is not None and Path(opened_midi).is_file():
        return Path(opened_midi)
    if project is None:
        return None
    candidate = project / "midi" / f"{project.name}.mid"
    return candidate if candidate.is_file() else None


def export_bundle(
    dest_dir: Path | str,
    final_name: str,
    notes: Sequence[ExportNote],
    *,
    muted_stems: set[str] | None = None,
    tempo: float | None = None,
    programs: Mapping[str, int] | None = None,
    drum_stems: Iterable[str] | None = None,
    source_project: Path | str | None = None,
    opened_midi: Path | str | None = None,
    options: ExportOptions | None = None,
) -> dict[str, Any]:
    """Записать выбранный набор файлов и вернуть отчёт для лога.

    Финальный MIDI пишется в ``dest_dir/final_name``; стемы, пер-стем MIDI и
    описания — рядом, в подкаталоги ``stems/`` и ``midi/``.  Ни один
    отсутствующий исходник не прерывает экспорт: он попадает в ``skipped``.
    """
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    opts = options or ExportOptions()
    note_list = list(notes)
    muted = set(muted_stems or ())
    project = _source_project(source_project, Path(opened_midi) if opened_midi else None)
    opened = Path(opened_midi) if opened_midi else None
    written: list[str] = []
    skipped: list[str] = []

    final_path = dest / final_name
    try:
        counts = write_midi(final_path, note_list, muted, tempo, programs, drum_stems)
        written.append(_relative(final_path, dest))
    except (OSError, ValueError) as exc:
        counts = {"total": 0}
        skipped.append(f"финальный MIDI: не записан — {exc}")

    if opts.variant in (VARIANT_FINAL_INITIAL, VARIANT_ALL):
        initial = _initial_midi(project, opened)
        label = "первоначальный MIDI"
        if initial is None:
            skipped.append(f"{label}: файл не найден")
        else:
            stem = initial.stem
            _copy_file(initial, dest / f"{stem}-initial.mid", written, skipped, dest, label)

    if opts.variant == VARIANT_ALL:
        _copy_stems(project, dest, written, skipped)
        if not opts.per_track_midi:
            _copy_per_stem_midi(project, opened, muted, dest, written, skipped)

    if opts.descriptions:
        _copy_descriptions(project, dest, written, skipped)

    if opts.per_track_midi:
        _write_edited_tracks(dest, note_list, muted, tempo, programs, drum_stems,
                             written, skipped, project)

    return {
        "final": str(final_path),
        "total": counts["total"],
        "counts": counts,
        "written": written,
        "skipped": skipped,
    }


def _copy_stems(project: Path | None, dest: Path, written: list[str], skipped: list[str]) -> None:
    """Скопировать ``stems/<model>/*.wav`` и ``manifest.json`` исходной песни."""
    label = "стемы (stems/*.wav)"
    if project is None or not (project / "stems").is_dir():
        skipped.append(f"{label}: каталог не найден")
        return
    roots = sorted(path for path in (project / "stems").iterdir() if path.is_dir())
    found = 0
    for root in roots:
        files = sorted(root.glob("*.wav"))
        manifest = root / "manifest.json"
        if manifest.is_file():
            files.append(manifest)
        for source in files:
            found += 1
            _copy_file(source, dest / "stems" / root.name / source.name, written, skipped, dest,
                       f"стема {source.name}")
    if not found:
        skipped.append(f"{label}: файлов не найдено")


def _copy_per_stem_midi(project: Path | None, opened: Path | None, muted: set[str], dest: Path,
                        written: list[str], skipped: list[str]) -> None:
    """Скопировать исходные ``midi/<stem>.mid`` (кроме открытого multitrack и mute)."""
    label = "пер-стем MIDI"
    midi_dir = _source_midi_dir(project)
    if midi_dir is None or not midi_dir.is_dir():
        skipped.append(f"{label}: каталог midi не найден")
        return
    opened_resolved = opened.resolve() if opened is not None and opened.exists() else None
    found = 0
    for source in sorted(midi_dir.glob("*.mid")):
        if opened_resolved is not None and source.resolve() == opened_resolved:
            continue
        found += 1
        try:
            file = pretty_midi.PrettyMIDI(str(source))
        except Exception:  # noqa: BLE001 - битый файл не должен ронять экспорт
            skipped.append(f"пер-стем MIDI {source.name}: не читается")
            continue
        if len(file.instruments) != 1:
            skipped.append(
                f"пер-стем MIDI {source.name}: инструментов {len(file.instruments)}, "
                "а не 1 — пропущен"
            )
            continue
        if file.instruments[0].name in muted:
            continue
        _copy_file(source, dest / "midi" / source.name, written, skipped, dest,
                   f"пер-стем MIDI {source.name}")
    if not found:
        skipped.append(f"{label}: файлов не найдено")


def _copy_descriptions(project: Path | None, dest: Path, written: list[str],
                       skipped: list[str]) -> None:
    """Скопировать ``meta.json`` и описания из ``midi/`` — что найдётся."""
    label = "описания"
    if project is None:
        skipped.append(f"{label}: каталог песни неизвестен")
        return
    _copy_file(project / "meta.json", dest / "meta.json", written, skipped, dest,
               f"{label}: meta.json")
    midi_dir = project / "midi"
    names = list(DESCRIPTION_FILES)
    if midi_dir.is_dir():
        names.extend(path.name for path in sorted(midi_dir.glob("*.notes.json")))
    else:
        skipped.append(f"{label}: каталог midi не найден")
        return
    for name in names:
        _copy_file(midi_dir / name, dest / "midi" / name, written, skipped, dest,
                   f"{label}: {name}")


def _overwrites_source(target: Path, project: Path | None) -> bool:
    """Совпадает ли цель с исходным ``midi/<name>.mid`` каталога песни."""
    if project is None:
        return False
    source = project / "midi" / target.name
    if not source.is_file():
        return False
    return _same_file(source, target)


def _write_edited_tracks(dest: Path, notes: Sequence[ExportNote], muted: set[str],
                         tempo: float | None, programs: Mapping[str, int] | None,
                         drum_stems: Iterable[str] | None, written: list[str],
                         skipped: list[str], project: Path | None) -> None:
    """Собрать ``<stem>.mid`` по дорожкам из отредактированных нот.

    Имена файлов чистятся (:func:`safe_filename`); если каталог экспорта — сам
    проект записи, оригинальный ``midi/<stem>.mid`` не перезаписывается молча:
    редактированная дорожка ляжет как ``<stem>-edited.mid`` с записью в
    ``skipped``.  Ошибка записи одной дорожки не обрывает остальные.
    """
    by_stem: dict[str, list[ExportNote]] = {}
    for note in notes:
        if keep_note(note, muted):
            by_stem.setdefault(note.stem, []).append(note)
    for stem in sorted(by_stem):
        safe = safe_filename(stem)
        target = dest / "midi" / f"{safe}.mid"
        if _overwrites_source(target, project):
            suffix = 1
            while True:
                alt_name = f"{safe}-edited.mid" if suffix == 1 else f"{safe}-edited-{suffix}.mid"
                candidate = dest / "midi" / alt_name
                if not _overwrites_source(candidate, project):
                    target = candidate
                    break
                suffix += 1
            skipped.append(
                f"per-track MIDI {stem}: оригинал midi/{safe}.mid не перезаписан — "
                f"записан как {target.name}"
            )
        try:
            write_midi(target, by_stem[stem], set(), tempo, programs, drum_stems)
        except (OSError, ValueError) as exc:
            skipped.append(f"per-track MIDI {stem}: не записан — {exc}")
            continue
        written.append(_relative(target, dest))
