"""Точка входа для exe: без аргументов открывает окно, с аргументами работает как CLI.

Так один и тот же файл годится и для двойного клика, и для командной строки —
``sunomidi_stemscribe.exe run song.mp3`` ведёт себя как обычная команда.

Сборка оконная, поэтому старт и падение надо объяснять явно: первая строка
уходит в лог, любое исключение — в лог и в окно с сообщением. Иначе двойной
клик по exe выглядит как «ничего не произошло».
"""
from __future__ import annotations

import sys
import traceback

from sunomidi_stemscribe.runtime import (
    choose_mode,
    ensure_ffmpeg_on_path,
    ensure_model_cache,
    ensure_streams,
    install_crash_handler,
    log_line,
    show_error,
)


def main() -> int:
    # до всего остального: в оконной сборке stdout/stderr — None, и любая
    # библиотека, печатающая прогресс (torch.hub, tqdm), падает на этом
    ensure_streams()
    ensure_model_cache()
    ensure_ffmpeg_on_path()
    log_file = install_crash_handler()
    args = sys.argv[1:]
    from sunomidi_stemscribe import __version__

    log_line(
        f"старт: версия {__version__}, файл {sys.executable if getattr(sys, 'frozen', False) else __file__}, "
        f"аргументы {args!r}, python {sys.version.split()[0]}"
    )
    try:
        # Без аргументов — окно. Флаги окна (--midi, --screenshot) тоже ведут в окно,
        # всё остальное — командная строка.
        if choose_mode(args) == "gui":
            from sunomidi_stemscribe.gui.__main__ import main as gui_main

            code = int(gui_main(args) or 0)
        else:
            from sunomidi_stemscribe.cli import main as cli_main

            code = int(cli_main(args) or 0)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - показываем всё, что не поймали ниже
        detail = traceback.format_exc()
        log_line("ОШИБКА ЗАПУСКА\n" + detail)
        show_error(
            "sunomidi_stemscribe не запустился",
            f"{type(exc).__name__}: {exc}\n\nПодробности в логе:\n{log_file}",
        )
        return 1
    log_line(f"выход с кодом {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
