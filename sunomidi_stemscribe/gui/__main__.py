"""Запуск окна: ``python -m sunomidi_stemscribe.gui [--midi файл]``.

Аргумент ``--midi`` нужен, чтобы открыть готовый файл и сразу увидеть
пианоролл, не гоняя распознавание; ``--screenshot`` рисует окно в PNG без
экрана — так проверяется вид на машине без дисплея.  BPM и лад для верхней
панели берутся из ``meta.json`` рядом с открытым MIDI (если он есть).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ..runtime import log_line
from .theme import app_icon, apply_theme
from .window import MainWindow


def _meta_analysis(midi: Path) -> tuple[float, str] | None:
    """BPM и лад из ``meta.json`` каталога песни; ``None``, если файла нет."""
    project = midi.parent.parent if midi.parent.name == "midi" else midi.parent
    meta = project / "meta.json"
    if not meta.is_file():
        return None
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
        bpm = float(payload["tempo"]["bpm"])
        label = str(payload.get("key", {}).get("label") or "—")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (bpm, label) if bpm > 0 else None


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
    app.setWindowIcon(app_icon())
    window = MainWindow()
    if midi is not None and midi.is_file():
        window.load_midi(midi)
        analysis = _meta_analysis(midi)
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
