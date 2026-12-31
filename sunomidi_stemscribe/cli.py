"""Command line interface for sunomidi_stemscribe.

Subcommands: ``analyze`` (M2), ``stems`` (M1), ``midi`` (M3-M6), ``run`` (all).
Only the standard library is used, so ``sunomidi_stemscribe --help`` works before the
heavy audio stack is installed.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

# Ограничение потоков ставится ДО импорта torch/librosa: владелец работает на ноутбуке,
# и полная загрузка четырёх ядер часами заметно греет корпус. Два потока — компромисс:
# По умолчанию — все ядра машины: владелец работает на столе и предпочитает качество скорости.
# На коленях или в жару ограничить: STEMSCRIBE_THREADS=2.
_THREADS = os.environ.get("STEMSCRIBE_THREADS", str(os.cpu_count() or 2))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)


from .config import (
    APP_NAME,
    APP_VERSION,
    DEVICES,
    DROP_SHORT_MODES,
    KEY_FILTER_MODES,
    PRESET_MODES,
    QUANTIZE_MODES,
    QUANTIZE_PERCUSSION_MODES,
    SEPARATION_MODELS,
    STEM_POLICY_MODES,
    SUPPORTED_EXTENSIONS,
    Settings,
)
from .errors import (
    AnalysisError,
    ExportError,
    NotImplementedStep,
    SeparationError,
    StemscribeError,
    TranscriptionError,
    UsageError,
)
from .export import ExportResult
from .melodic import pitch_name
from .pipeline import DrumRunReport, MelodicRunReport, Pipeline, RefineRunReport, RunReport
from .rhythm import AnalysisResult
from .separation import SeparationResult

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3
EXIT_INTERRUPTED = 130

_EPILOG = (
    "Примеры:\n"
    f"  {APP_NAME} run song.mp3 --out out --device cpu --jobs 4\n"
    f"  {APP_NAME} analyze song.wav\n"
    f"  {APP_NAME} stems song.mp3 --force\n"
    f"  {APP_NAME} drums song.mp3\n"
)

#: Russian names of the drum pieces, for the CLI summary.
_DRUM_LABELS: dict[str, str] = {
    "kick": "бочка",
    "snare": "малый",
    "hihat": "хэт закр.",
    "open_hihat": "хэт откр.",
    "low_tom": "том низк.",
    "mid_tom": "том сред.",
    "high_tom": "том выс.",
    "crash": "крэш",
    "ride": "райд",
}

#: command -> (short help for the subcommand list, long description)
_COMMANDS: dict[str, tuple[str, str]] = {
    "analyze": (
        "BPM, сетка долей, размер и тональность микса",
        "Считает темп, beat grid, downbeats, размер и тональность по полному "
        "миксу, до разделения на стемы.",
    ),
    "stems": (
        "разделение микса на стемы (wav)",
        "Разделяет микс на drums/bass/other/vocals и, при включённом флаге, "
        "дробит барабаны на kick/snare/toms/hihat/cymbals.",
    ),
    "drums": (
        "барабаны → drums.mid (kick/snare/hihat)",
        "Стемы (из кэша, если есть), поиск атак на drums-стеме, классификация "
        "kick/snare/hihat по спектру и экспорт отдельной MIDI-дорожки на 9-м канале.",
    ),
    "melodic": (
        "бас и остальные инструменты → <стем>.mid (без вокала)",
        "basic-pitch по мелодическим стемам: бас — одной линией (не более одной ноты "
        "одновременно, диапазон E1–C4, ноты выше C4 помечаются), other/piano/guitar — "
        "полифонически, velocity по перцентилям песни, ноты короче 50 мс отбрасываются. "
        "Вокал не транскрибируется: владелец поёт сам.",
    ),
    "midi": (
        "MIDI на стем плюс meta.json",
        "Полный путь до MIDI: разделение, транскрипция, velocity и экспорт "
        "дорожек и meta.json.",
    ),
    "refine": (
        "velocity, дубли и гармоники → <стем>.mid + confidence (M5)",
        "Пятый этап: энергия в полосе каждой ноты, резолвер дублей между стемами "
        "(перекрытие >70%, побеждает стем с энергией выше на ≥3 дБ), фильтр "
        "гармонических призраков по субгармонике с энергией ≥60%, velocity по "
        "перцентилям песни и confidence в sidecar. Пишет <стем>.mid и "
        "<стем>.notes.json с reasons и refine.json со счётом до/после.",
    ),
    "run": (
        "полный пайплайн: анализ, стемы, MIDI, meta.json",
        "Весь пайплайн одной командой: анализ микса, разделение, транскрипция, "
        "разрешение конфликтов, velocity, нормализация нотного текста (склейка "
        "фрагментов, минимальная длительность, выравнивание стемов) и экспорт.",
    ),
}


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        default=None,
        help="каталог для результатов (по умолчанию ./out)",
    )
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default="auto",
        help="устройство вычислений: auto, cpu, cuda, mps (по умолчанию: auto)",
    )
    parser.add_argument(
        "--jobs",
        metavar="N",
        type=int,
        default=1,
        help="число параллельных задач (по умолчанию: 1)",
    )
    parser.add_argument(
        "--model",
        choices=SEPARATION_MODELS,
        default=None,
        help="модель разделения: htdemucs, htdemucs_ft, htdemucs_6s "
             "(по умолчанию из настроек: htdemucs_ft)",
    )
    parser.add_argument(
        "--segment",
        metavar="SEC",
        type=int,
        default=None,
        help="длина фрагмента demucs в секундах; меньше — меньше памяти при OOM",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="игнорировать кэш и пересчитать все шаги",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="подробный вывод (можно повторять: -vv)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse tree for all subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    _add_common_options(common)

    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="mp3/wav -> стемы -> MIDI на стем + meta.json (BPM и тональность).",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")

    subparsers = parser.add_subparsers(
        dest="command", metavar="КОМАНДА", title="команды", required=True
    )
    for name, (help_text, description) in _COMMANDS.items():
        sub = subparsers.add_parser(
            name,
            parents=[common],
            help=help_text,
            description=description,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        sub.add_argument("song", metavar="FILE", type=Path, help="входной файл .mp3 или .wav")
        if name in ("midi", "run"):
            sub.add_argument(
                "--markers",
                action="store_true",
                help="маркер на первую долю каждого такта в multitrack .mid",
            )
            sub.add_argument(
                "--quantize",
                choices=QUANTIZE_MODES,
                default=None,
                help="привязка атак к сетке: off, 1/16 или 1/8 "
                     "(по умолчанию 1/16; сдвиг не больше 30%% шага)",
            )
            sub.add_argument(
                "--quantize-percussion",
                choices=QUANTIZE_PERCUSSION_MODES,
                default=None,
                help="что из перкуссии привязывать к сетке: kick_snare "
                     "(по умолчанию: только бочка 35/36 и малый 38/40, "
                     "хэты и тарелки остаются как сыграны), all (вся перкуссия), "
                     "off (перкуссию не трогать)",
            )
            sub.add_argument(
                "--key-filter",
                choices=KEY_FILTER_MODES,
                default=None,
                help="фильтр по тональности из meta.json: off (по умолчанию), "
                     "safe (только короткие тихие ноты вне лада), "
                     "strict (все ноты вне лада)",
            )
            sub.add_argument(
                "--play-speed",
                metavar="{slow,normal,fast|ЧИСЛО}",
                default=None,
                help="профиль игры: slow (×1.25 — рукам нужно больше места), "
                     "normal (×1.0, по умолчанию), fast (×0.8) или число, "
                     "например 1.15. Множитель применяется к min_duration, "
                     "legato-триггеру, legato-хвосту и склейке; моторика 125 мс "
                     "и min_gap — константы тела и не масштабируются",
            )
            sub.add_argument(
                "--drop-short",
                choices=DROP_SHORT_MODES,
                default=None,
                help="последний этап: удалить мелодические ноты, которые остались "
                     "короче порога после склейки, legato и удлинения. safe "
                     "(по умолчанию) — короче 0.5×1/16 (78 мс при 96.77 BPM), "
                     "strict — короче 1/16 (155 мс), off — не удалять ничего. "
                     "Перкуссия не трогается никогда; тремоло (3+ повтора шагом "
                     "±10 мс) и аккорды (общая атака в пределах 1/8×1/16) "
                     "сохраняются целиком",
            )
            sub.add_argument(
                "--split-duration",
                metavar="{off,auto|МС}",
                default=None,
                help="устаревшее деление плотного мелодического стема по длине "
                     "нот: off (по умолчанию), auto (порог 1.5×1/16, clamp "
                     "120–600 мс) или явный порог в мс, например 250. Длинные "
                     "ноты → <стем>.acc (аккомпанемент, program 0), короткие → "
                     "<стем>.lead (мелодия, program 25); аккорды (общая атака "
                     "±15 мс) решаются целиком по медианной длине. Оставлено для "
                     "совместимости; новый способ — --split-basis weights",
            )
            sub.add_argument(
                "--split-basis",
                metavar="{off,weights,median}",
                default=None,
                help="делить плотный мелодический стем: off (по умолчанию), weights — "
                     "вектор из семи признаков, все на СЫРЫХ нотах (до склейки, legato "
                     "и квантования): длительность 0.30, верхний голос созвучия 0.25, "
                     "полифония по перекрытию ≥20 мс с потолком 4 голоса 0.15, "
                     "гармоническая близость атак ±0.5×1/16 0.05, громкость 0.10, "
                     "регистр 0.10, близость к доле 0.05; веса — масштабы осей, сумма "
                     "1.0), затем детерминированный k-means в этом пространстве на 1–3 "
                     "кластера (зазор центроидов ≥0.15, доля кластера ≥8%%); или "
                     "median — ровно две дорожки по медианной длительности стема "
                     "(<стем>.long и <стем>.short, порог — медиана после "
                     "нормализации, но до удаления коротких; короткая половина "
                     "растягивается до +20%% минимальной ноты, не выше 250 мс). Имена "
                     "по весам: .lead (верхний голос и высокий регистр), .pad (длинный "
                     "слой не верхним голосом), .chords (остальное). Несовместим с "
                     "--split-duration",
            )
            sub.add_argument(
                "--preset",
                choices=PRESET_MODES,
                default=None,
                help="готовый набор настроек нормализации, чтобы не собирать "
                     "комбинацию флагов каждый раз: full (по умолчанию) — other "
                     "делится по весам на chords/lead/pad; simple — четыре дорожки: "
                     "деление выключено у всех стемов (как --split-basis off), а "
                     "политики на стем остаются включёнными (other одной дорожкой со "
                     "строгим профилем, guitar мягко, bass средне, drums без "
                     "политик); two — шесть дорожек: other ровно двумя по медианной "
                     "длине (other.long/other.short, обе — самый строгий фильтр: "
                     "play_speed 2.0, drop-short strict, лад strict), guitar строже "
                     "(play_speed 1.5, drop-short strict, лад strict) и двумя "
                     "источниками по вертикали (guitar.rhythm/guitar.lead: ноты, "
                     "звучащие вместе и схожие по длине, против одиночных), bass и "
                     "drums как в таблице. --play-speed, --drop-short и --key-filter "
                     "сильнее пресета. simple и two несовместимы с --split-basis "
                     "и --split-duration",
            )
            sub.add_argument(
                "--stem-policies",
                choices=STEM_POLICY_MODES,
                default="on",
                help="политики пост-процессинга на стем: on (по умолчанию) — у "
                     "каждого инструмента свои настройки (other/pad — самое "
                     "строгое: play_speed 2.0, drop-short strict, лад strict, "
                     "деление по весам; guitar/piano — мягко: normal/safe/safe, "
                     "мелизмы остаются; bass — slow/safe/strict; drums — без "
                     "политик), off — одни глобальные настройки на все стемы. "
                     "Явный флаг (--play-speed, --drop-short, --key-filter, "
                     "--split-basis) сильнее политики и помечается в humanize.json",
            )
            sub.add_argument(
                "--candidates",
                action="store_true",
                default=None,
                help="рядом с каждым играбельным <стем>.mid писать "
                     "<стем>.candidates.mid — проход basic-pitch с низким порогом "
                     "(0.3/0.2), отфильтрованный по поддержке в аудио: там видны "
                     "ноты и повторные удары, которые уборка всё равно снимет. "
                     "Второй файл, а не замена: обычный остаётся играбельным",
            )
            sub.add_argument(
                "--vibrato",
                choices=("on", "off"),
                default=None,
                help="убирать полутоновые осколки вибрато: короткая нота в полутоне "
                     "внутри длинной — это качание, а не второй удар. По умолчанию "
                     "включено политикой гитары и выключено у остальных стемов; "
                     "явный флаг сильнее политики",
            )
            sub.add_argument(
                "--vibrato-ratio",
                type=float,
                default=None,
                metavar="X",
                help="во сколько раз длинная нота должна быть длиннее осколка "
                     "(по умолчанию 2.0); больше — правило строже",
            )
            sub.add_argument(
                "--vibrato-overlap",
                type=float,
                default=None,
                metavar="0..1",
                help="какую долю осколка должна перекрывать длинная нота "
                     "(по умолчанию 0.5)",
            )
            sub.add_argument(
                "--vibrato-max-short-ms",
                type=float,
                default=None,
                metavar="МС",
                help="осколок вибрато короче этого (по умолчанию 300 мс); "
                     "качание — короткая доля ноты",
            )
            sub.add_argument(
                "--key",
                metavar="ТОНАЛЬНОСТЬ",
                default=None,
                help="тональность песни вручную: G#m, Bb minor, C. Машинная оценка "
                     "слышит лад хуже владельца, а фильтр по ладу удаляет ноты, "
                     "поэтому ручной ответ главнее. По умолчанию лад считается "
                     "по гармоническим стемам (бас, other, гитара, пианино), "
                     "а не по миксу с вокалом",
            )
    return parser


def _input_problem(song: Path, jobs: int) -> str | None:
    """Return a Russian usage problem for ``song``/``jobs``, or ``None``."""
    if jobs < 1:
        return f"число задач должно быть >= 1, получено {jobs}"
    if not song.exists():
        return f"файл не найден: {song}"
    if not song.is_file():
        return f"это не файл: {song}"
    if song.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return f"формат {song.suffix or '(без расширения)'} не поддерживается, нужно: {supported}"
    return None


def _settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_cli(
        out=args.out,
        device=args.device,
        jobs=args.jobs,
        force=args.force,
        model=args.model,
        segment=args.segment,
        quantize=getattr(args, "quantize", None),
        quantize_percussion=getattr(args, "quantize_percussion", None),
        key_filter=getattr(args, "key_filter", None),
        drop_short=getattr(args, "drop_short", None),
        play_speed=getattr(args, "play_speed", None),
        split_duration=getattr(args, "split_duration", None),
        split_basis=getattr(args, "split_basis", None),
        stem_policies=getattr(args, "stem_policies", None),
        preset=getattr(args, "preset", None),
        candidates=getattr(args, "candidates", None),
        key_override=getattr(args, "key", None),
        vibrato_filter=getattr(args, "vibrato", None),
        vibrato_ratio=getattr(args, "vibrato_ratio", None),
        vibrato_overlap=getattr(args, "vibrato_overlap", None),
        vibrato_max_short_ms=getattr(args, "vibrato_max_short_ms", None),
    )


def _print_settings(settings: Settings) -> None:
    print(f"{APP_NAME}: устройство={settings.device}, задач={settings.jobs}, "
          f"out={settings.out_dir}, модель разделения={settings.models.separator}",
          file=sys.stderr)


def _print_analysis(analysis: AnalysisResult) -> None:
    numerator, denominator = analysis.time_signature
    print(f"BPM: {analysis.bpm:.2f}")
    print(f"Размер: {numerator}/{denominator}")
    print(f"Тональность: {analysis.key.label()} (уверенность {analysis.key.confidence:.2f})")
    print(f"Длительность: {analysis.duration:.2f} с, долей: {len(analysis.beats)}, "
          f"сильных долей: {len(analysis.downbeats)}")
    if analysis.meta_path is not None:
        print(f"meta.json: {analysis.meta_path}")


def _print_stems(separation: SeparationResult) -> None:
    """Print the stems of a :class:`~sunomidi_stemscribe.separation.SeparationResult`."""
    source = "из кэша" if separation.cached else "рассчитаны"
    print(f"Стемы: {len(separation.stems)} ({source}, модель {separation.model})")
    for stem in separation.stems:
        print(f"  {stem.name:<8} {stem.path if stem.path else '—'}")
    if separation.instrumental is not None:
        print(f"  {'минусовка':<8} {separation.instrumental}")


def _print_blocked(blocked: dict[str, str]) -> None:
    """Explain which stages are still placeholders and what already works."""
    if not blocked:
        return
    stages = ", ".join(f"{name} ({milestone})" for name, milestone in blocked.items())
    print(f"Ещё не реализовано: {stages} — см. PLAN.md, раздел 4.", file=sys.stderr)


def _print_export(exported: ExportResult) -> None:
    """Print the multitrack path and one line per track: notes, range, velocity."""
    numerator, denominator = exported.time_signature
    print(f"MIDI multitrack: {exported.midi_path} "
          f"({exported.size} байт, {exported.total_notes} нот, "
          f"{len(exported.tracks)} дорожек, {exported.bpm:.2f} BPM, "
          f"{numerator}/{denominator})")
    for track in exported.tracks:
        program = "ударные (GM)" if track.is_drum else f"program {track.program}"
        print(f"  {track.name:<8} канал {track.channel:<3} {program:<18} "
              f"{track.notes:>4} нот  "
              f"{pitch_name(track.pitch_min)}–{pitch_name(track.pitch_max)}  "
              f"velocity {track.velocity_min}/{track.velocity_median}/{track.velocity_max}")
    if exported.markers:
        print(f"  маркеров по тактам: {exported.markers}")
    if exported.meta_path is not None:
        print(f"meta.json: {exported.meta_path}")


def _print_report(report: RunReport) -> None:
    print(f"Файл: {report.song}")
    print(f"Результаты: {report.out_dir}")
    if report.analysis is not None:
        _print_analysis(report.analysis)
    if report.separation is not None:
        _print_stems(report.separation)
    if report.transcription is not None:
        print(f"Ноты: {len(report.kept_notes)} принято, "
              f"{len(report.notes) - len(report.kept_notes)} отброшено")
        for stem, reason in report.transcription.skipped.items():
            print(f"  {stem:<8} пропущен: {reason}")
    if report.humanize is not None:
        print(report.humanize.summary_line())
    if report.exported is not None:
        _print_export(report.exported)
    elif report.analysis is not None and report.analysis.meta_path is not None:
        # Export did not run: show the analysis-only sidecar.
        print(f"meta.json (анализ): {report.analysis.meta_path}")
    _print_blocked(report.blocked)
    print(f"Время: {report.elapsed_s:.1f} с")


def _print_drums(report: DrumRunReport) -> None:
    """Print the drum track summary: counts per piece, tempo, files."""
    transcribe_s = report.timings.get("transcribe", 0.0)
    print(f"Барабаны: {len(report.notes)} нот за {transcribe_s:.1f} с")
    if report.model:
        print(f"  движок: {report.model}")
    if report.counts:
        for kind, count in report.counts.items():
            print(f"  {_DRUM_LABELS.get(kind, kind):<11} {count}")
    else:
        print("  ударов не найдено: в drums-стеме нет атакующей составляющей")
    print(f"BPM в MIDI: {report.bpm:.2f}")
    if report.midi_path is not None:
        print(f"MIDI: {report.midi_path}")
    print(f"Время: {report.elapsed_s:.1f} с")


def _print_melodic(report: MelodicRunReport) -> None:
    """Print the melodic summary: notes per stem, range, velocity spread, files."""
    transcribe_s = report.timings.get("transcribe", 0.0)
    print(f"Мелодия: {report.total_notes} нот за {transcribe_s:.1f} с")
    for stem, summary in report.summaries.items():
        span = f"{pitch_name(summary.pitch_min)}–{pitch_name(summary.pitch_max)}"
        dropped = summary.dropped_short + summary.dropped_overlap + summary.dropped_fragment
        print(f"  {stem:<8} {summary.accepted} нот из {summary.total} "
              f"(отброшено {dropped}: коротких {summary.dropped_short}, "
              f"наложений {summary.dropped_overlap}, фрагментов {summary.dropped_fragment})")
        in_range = ""
        if summary.register is not None:
            low, high = summary.register
            in_range = (f", в диапазоне {pitch_name(low)}–{pitch_name(high)} "
                        f"{summary.in_register}, вне его помечено {summary.flagged}")
        print(f"  {'':<8} диапазон {span}{in_range}")
        print(f"  {'':<8} velocity {summary.velocity_min}–{summary.velocity_max}, "
              f"медиана {summary.velocity_median}, разных значений "
              f"{summary.distinct_velocities}")
        if stem in report.midi_paths:
            print(f"  {'':<8} MIDI: {report.midi_paths[stem]}")
        if stem in report.notes_json:
            print(f"  {'':<8} ноты с флагами: {report.notes_json[stem]}")
    for stem, reason in report.skipped.items():
        print(f"  {stem:<8} пропущен: {reason}")
    print(f"BPM в MIDI: {report.bpm:.2f}")
    print(f"Время: {report.elapsed_s:.1f} с")


def _print_refine(report: RefineRunReport) -> None:
    """Print the M5 summary: before/after counts, reasons, velocity, files."""
    totals = report.stats.get("total", {}) if report.stats else {}
    refine_s = report.timings.get("refine", 0.0)
    print(f"M5: {report.accepted_before} нот до, {report.accepted} после "
          f"за {refine_s:.1f} с")
    print(f"  отброшено: без энергии в стеме {totals.get('weak_in_stem', 0)}, "
          f"дублей {totals.get('duplicate', 0)}, "
          f"гармонических призраков {totals.get('harmonic', 0)}; "
          f"спорных {totals.get('ambiguous', 0)}, "
          f"неуверенных {totals.get('low_confidence', 0)}")
    stems = report.stats.get("stems", {}) if report.stats else {}
    for stem, info in stems.items():
        notes = info["notes"]
        velocity = info["velocity"]
        energy = info["energy_db"]
        print(f"  {stem:<8} {notes['accepted']} нот из {notes['total']} "
              f"(без энергии {notes['rejected_weak_in_stem']}, "
              f"дубли {notes['rejected_duplicate']}, "
              f"призраки {notes['rejected_harmonic']})")
        print(f"  {'':<8} velocity {velocity['min']}–{velocity['max']}, "
              f"медиана {velocity['median']}, разных значений {velocity['distinct']}")
        if energy["min"] is not None:
            print(f"  {'':<8} energy в полосе {energy['min']}…{energy['max']} дБ")
        if stem in report.midi_paths:
            print(f"  {'':<8} MIDI: {report.midi_paths[stem]}")
    for stem, reason in report.skipped.items():
        print(f"  {stem:<8} пропущен: {reason}")
    for stem, reason in report.failed.items():
        print(f"  {stem:<8} ошибка: {reason}", file=sys.stderr)
    if report.stats_path is not None:
        print(f"Счёт M5: {report.stats_path}")
    print(f"Время: {report.elapsed_s:.1f} с")


def _dispatch(
    command: str, pipeline: Pipeline, song: Path, *, markers: bool = False
) -> int:
    """Run one subcommand and print its result."""
    if command == "analyze":
        _print_analysis(pipeline.analyze(song))
        return EXIT_OK
    if command == "stems":
        _print_stems(pipeline.separate(song))
        return EXIT_OK
    if command == "drums":
        _print_drums(pipeline.drums_to_midi(song))
        return EXIT_OK
    if command == "melodic":
        _print_melodic(pipeline.melodic_to_midi(song))
        return EXIT_OK
    if command == "refine":
        _print_refine(pipeline.refine_to_midi(song))
        return EXIT_OK
    if command == "midi":
        report = pipeline.run(song, markers=markers)
        if report.exported is not None:
            _print_export(report.exported)
        _print_blocked(report.blocked)
        return EXIT_NOT_IMPLEMENTED if report.blocked else EXIT_OK
    if command == "run":
        report = pipeline.run(song, markers=markers)
        _print_report(report)
        return EXIT_NOT_IMPLEMENTED if report.blocked else EXIT_OK
    raise StemscribeError(f"unknown command: {command}")  # pragma: no cover


def _progress_to_stderr(message: str) -> None:
    """Report stage progress on stderr, one line per update."""
    print(f"{APP_NAME}: {message}", file=sys.stderr, flush=True)


def _force_utf8_output() -> None:
    """Make stdout/stderr speak UTF-8 on Windows.

    The help text and progress lines are Russian, and a Windows console defaults
    to cp1252/cp866: ``print`` then dies with ``UnicodeEncodeError`` before the
    CLI has done anything. ``reconfigure`` keeps the stream object but swaps the
    codec, so redirects and the PyInstaller console build both behave.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (LookupError, OSError, ValueError):  # pragma: no cover - exotic streams
            pass


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns the process exit code.

    ``argparse`` still raises :class:`SystemExit` for ``--help``/``--version``
    and for malformed arguments, which is the expected behaviour for a console
    script.
    """
    _force_utf8_output()
    args = build_parser().parse_args(argv)
    song = Path(args.song).expanduser()

    problem = _input_problem(song, args.jobs)
    if problem is not None:
        print(f"{APP_NAME}: {problem}", file=sys.stderr)
        return EXIT_USAGE

    try:
        settings = _settings_from_args(args)
        settings.validate()
    except UsageError as exc:
        # A combination of flags the run cannot honour (``--preset simple`` next to
        # ``--split-basis weights``): the message says what contradicts, the hint
        # says which flag to drop.
        print(f"{APP_NAME}: {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Подсказка: {exc.hint}", file=sys.stderr)
        return EXIT_USAGE
    except ValueError as exc:
        print(f"{APP_NAME}: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.verbose:
        _print_settings(settings)

    pipeline = Pipeline(settings, progress=_progress_to_stderr)
    try:
        return _dispatch(
            args.command, pipeline, song, markers=getattr(args, "markers", False)
        )
    except NotImplementedStep as exc:
        print(f"{APP_NAME}: ещё не реализовано — {exc.stage}", file=sys.stderr)
        if exc.milestone:
            print(f"Появится на этапе {exc.milestone} (см. PLAN.md).", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    except SeparationError as exc:
        print(f"{APP_NAME}: ошибка разделения — {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Подсказка: {exc.hint}", file=sys.stderr)
        return EXIT_RUNTIME
    except AnalysisError as exc:
        print(f"{APP_NAME}: ошибка анализа — {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Подсказка: {exc.hint}", file=sys.stderr)
        return EXIT_RUNTIME
    except TranscriptionError as exc:
        print(f"{APP_NAME}: ошибка транскрипции — {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Подсказка: {exc.hint}", file=sys.stderr)
        return EXIT_RUNTIME
    except ExportError as exc:
        print(f"{APP_NAME}: ошибка экспорта — {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Подсказка: {exc.hint}", file=sys.stderr)
        return EXIT_RUNTIME
    except StemscribeError as exc:
        print(f"{APP_NAME}: ошибка — {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    except FileNotFoundError as exc:
        print(f"{APP_NAME}: файл не найден — {exc.filename or exc}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"{APP_NAME}: ошибка ввода-вывода — {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    except KeyboardInterrupt:
        print(f"{APP_NAME}: прервано пользователем", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
