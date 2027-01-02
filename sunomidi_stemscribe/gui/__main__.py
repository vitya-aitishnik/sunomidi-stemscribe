"""Запуск окна: ``python -m sunomidi_stemscribe.gui [--midi файл]``.

Аргумент ``--midi`` нужен, чтобы открыть готовый файл и сразу увидеть
пианоролл, не гоняя распознавание; ``--screenshot`` рисует окно в PNG без
экрана — так проверяется вид на машине без дисплея.  BPM и лад для верхней
панели берутся из ``meta.json`` рядом с открытым MIDI (если он есть).
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ..runtime import log_line
from .theme import app_icon, apply_theme
from .window import MainWindow, read_meta_analysis


def parse_args(argv: list[str]) -> tuple[Path | None, Path | None, str | None]:
    """Разобрать ``--midi`` и ``--screenshot``; ошибка — строкой, без исключений.

    Аргумент без значения (``--midi`` в конце или перед другим флагом) не
    должен ронять запуск трейсбеком: возвращаем понятное сообщение.
    """
    midi: Path | None = None
    screenshot: Path | None = None
    errors: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        value: str | None = None
        if arg in {"--midi", "--screenshot"}:
            if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
                errors.append(f"{arg}: нужно значение")
                index += 1
                continue
            value = argv[index + 1]
            index += 2
        elif arg.startswith("--midi=") or arg.startswith("--screenshot="):
            flag, _, value = arg.partition("=")
            arg = flag
            if not value:
                errors.append(f"{flag}: нужно значение")
                index += 1
                continue
            index += 1
        else:
            index += 1
            continue
        if arg == "--midi":
            midi = Path(value)
        else:
            screenshot = Path(value)
    return midi, screenshot, ("; ".join(errors) if errors else None)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    midi, screenshot, error = parse_args(argv)
    if error is not None:
        print(f"ошибка аргументов: {error}", file=sys.stderr)
        log_line(f"окно: ошибка аргументов: {error}")
        return 2

    log_line("окно: Qt загружен, создаю приложение")
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    app.setWindowIcon(app_icon())
    window = MainWindow()
    if midi is not None and midi.is_file():
        window.load_midi(midi)
        analysis = read_meta_analysis(midi)
        if analysis is not None:
            window.set_analysis(*analysis)
    window.show()
    log_line("окно: показано")

    if screenshot is not None:
        app.processEvents()
        window.grab().save(str(screenshot))
        print(f"скриншот: {screenshot}")
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
