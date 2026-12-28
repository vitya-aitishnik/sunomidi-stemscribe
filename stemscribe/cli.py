"""Command line interface for stemscribe.

Subcommands: ``analyze`` (M2), ``stems`` (M1), ``midi`` (M3-M6), ``run`` (all).
Only the standard library is used, so ``stemscribe --help`` works before the
heavy audio stack is installed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import APP_NAME, APP_VERSION, DEVICES, SUPPORTED_EXTENSIONS, Settings
from .errors import NotImplementedStep, StemscribeError
from .pipeline import Pipeline, RunReport
from .rhythm import AnalysisResult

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
)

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
    "midi": (
        "MIDI на стем плюс meta.json",
        "Полный путь до MIDI: разделение, транскрипция, velocity и экспорт "
        "дорожек и meta.json.",
    ),
    "run": (
        "полный пайплайн: анализ, стемы, MIDI, meta.json",
        "Весь пайплайн одной командой: анализ микса, разделение, транскрипция, "
        "разрешение конфликтов, velocity, экспорт.",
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


def _print_report(report: RunReport) -> None:
    print(f"Файл: {report.song}")
    print(f"Результаты: {report.out_dir}")
    _print_analysis(report.analysis)
    print(f"Стемы: {', '.join(report.separation.names()) or '—'}")
    print(f"Ноты: {len(report.kept_notes)} принято, "
          f"{len(report.notes) - len(report.kept_notes)} отброшено")
    for path in report.exported.midi_files:
        print(f"MIDI: {path}")
    if report.exported.meta_path is not None:
        print(f"meta.json: {report.exported.meta_path}")
    print(f"Время: {report.elapsed_s:.1f} с")


def _dispatch(command: str, pipeline: Pipeline, song: Path) -> int:
    """Run one subcommand and print its result."""
    if command == "analyze":
        _print_analysis(pipeline.analyze(song))
        return EXIT_OK
    if command == "stems":
        separation = pipeline.separate(song)
        print(f"Стемы ({len(separation.stems)}):")
        for stem in separation.stems:
            print(f"  {stem.name:<8} {stem.path if stem.path else '—'}")
        return EXIT_OK
    if command == "midi":
        report = pipeline.run(song)
        for path in report.exported.midi_files:
            print(path)
        if report.exported.meta_path is not None:
            print(report.exported.meta_path)
        return EXIT_OK
    if command == "run":
        _print_report(pipeline.run(song))
        return EXIT_OK
    raise StemscribeError(f"unknown command: {command}")  # pragma: no cover


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns the process exit code.

    ``argparse`` still raises :class:`SystemExit` for ``--help``/``--version``
    and for malformed arguments, which is the expected behaviour for a console
    script.
    """
    args = build_parser().parse_args(argv)
    song = Path(args.song).expanduser()

    problem = _input_problem(song, args.jobs)
    if problem is not None:
        print(f"{APP_NAME}: {problem}", file=sys.stderr)
        return EXIT_USAGE

    try:
        settings = _settings_from_args(args)
        settings.validate()
    except ValueError as exc:
        print(f"{APP_NAME}: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.verbose:
        _print_settings(settings)

    pipeline = Pipeline(settings)
    try:
        return _dispatch(args.command, pipeline, song)
    except NotImplementedStep as exc:
        print(f"{APP_NAME}: ещё не реализовано — {exc.stage}", file=sys.stderr)
        if exc.milestone:
            print(f"Появится на этапе {exc.milestone} (см. PLAN.md).", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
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
