"""Запуск окна: ``python -m sunomidi_stemscribe.gui [--midi файл]``.

Аргумент ``--midi`` нужен, чтобы открыть готовый файл и сразу увидеть
пианоролл, не гоняя распознавание; ``--screenshot`` рисует окно в PNG без
экрана — так проверяется вид на машине без дисплея.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ..runtime import log_line
from .theme import apply_theme
from .window import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    midi: Path | None = None
    screenshot: Path | None = None
    if "--midi" in argv:
        midi = Path(argv[argv.index("--midi") + 1])
    if "--screenshot" in argv:
        screenshot = Path(argv[argv.index("--screenshot") + 1])

    log_line("окно: Qt загружен, создаю приложение")
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    window = MainWindow()
    if midi is not None and midi.is_file():
        window.load_midi(midi)
        window.set_analysis(75.0, "A# minor")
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
