"""Точка входа для exe: без аргументов открывает окно, с аргументами работает как CLI.

Так один и тот же файл годится и для двойного клика, и для командной строки —
``stemscribe.exe run song.mp3`` ведёт себя как обычная команда.
"""
from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) > 1:
        from stemscribe.cli import main as cli_main

        return int(cli_main(sys.argv[1:]) or 0)
    from stemscribe.gui.__main__ import main as gui_main

    return int(gui_main([]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
