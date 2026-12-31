"""Поиск вложенного ffmpeg: PATH и FFMPEG_BINARY без побочных эффектов."""

from __future__ import annotations

import os
import sys

from sunomidi_stemscribe import runtime


def test_no_ffmpeg_in_source_tree() -> None:
    """Из исходников ffmpeg рядом с пакетом не лежит — функция молчит."""
    assert runtime.bundled_ffmpeg() is None
    assert runtime.ensure_ffmpeg_on_path() is None


def test_bundled_ffmpeg_goes_first_in_path(tmp_path, monkeypatch) -> None:
    exe = tmp_path / runtime.FFMPEG_NAME
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)

    found = runtime.ensure_ffmpeg_on_path()

    assert found == exe
    parts = os.environ["PATH"].split(os.pathsep)
    assert parts[0] == str(tmp_path)
    assert "/usr/bin" in parts
    assert os.environ["FFMPEG_BINARY"] == str(exe)


def test_second_call_does_not_duplicate(tmp_path, monkeypatch) -> None:
    (tmp_path / runtime.FFMPEG_NAME).write_bytes(b"MZ")
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)

    runtime.ensure_ffmpeg_on_path()
    runtime.ensure_ffmpeg_on_path()

    parts = os.environ["PATH"].split(os.pathsep)
    assert parts.count(str(tmp_path)) == 1


def test_existing_ffmpeg_binary_is_respected(tmp_path, monkeypatch) -> None:
    (tmp_path / runtime.FFMPEG_NAME).write_bytes(b"MZ")
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("FFMPEG_BINARY", "/opt/custom/ffmpeg")

    runtime.ensure_ffmpeg_on_path()

    assert os.environ["FFMPEG_BINARY"] == "/opt/custom/ffmpeg"


# ---------- выбор режима и лог ----------

def test_mode_is_gui_without_arguments() -> None:
    assert runtime.choose_mode([]) == "gui"


def test_mode_is_gui_for_window_flags() -> None:
    assert runtime.choose_mode(["--screenshot", "shot.png"]) == "gui"
    assert runtime.choose_mode(["--midi", "song.mid"]) == "gui"


def test_mode_is_cli_for_commands() -> None:
    assert runtime.choose_mode(["run", "song.mp3"]) == "cli"
    assert runtime.choose_mode(["--help"]) == "cli"


def test_log_line_writes_into_app_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    path = runtime.log_line("старт: тест")
    assert path == tmp_path / runtime.LOG_NAME
    text = path.read_text(encoding="utf-8")
    assert "старт: тест" in text
    assert text.strip()[:4].isdigit()  # строка начинается с даты


def test_crash_handler_logs_traceback(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    shown: list[str] = []
    monkeypatch.setattr(runtime, "show_error", lambda title, text: shown.append(text))

    log_file = runtime.install_crash_handler()
    try:
        raise RuntimeError("нет Qt")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())

    text = log_file.read_text(encoding="utf-8")
    assert "НЕОБРАБОТАННАЯ ОШИБКА" in text
    assert "RuntimeError: нет Qt" in text
    assert shown and "нет Qt" in shown[0]


def test_log_falls_back_when_app_dir_is_read_only(tmp_path, monkeypatch) -> None:
    """Если рядом с exe писать нельзя, лог уезжает в домашний каталог.

    Проверяем на подмене проверки записи: chmod на Windows каталог не защищает,
    поэтому «только для чтения» эмулируется явно.
    """
    readonly = tmp_path / "ro"
    readonly.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(runtime, "app_dir", lambda: readonly)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(runtime, "_writable", lambda folder: folder != readonly)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: home))

    path = runtime.log_path()

    assert path == home / ".sunomidi_stemscribe" / runtime.LOG_NAME
