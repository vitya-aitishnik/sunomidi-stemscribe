"""Откуда берётся чекпойнт beat_this: из поставки или с сервера JKU."""

from __future__ import annotations

from pathlib import Path

from sunomidi_stemscribe import rhythm, runtime


def test_from_sources_returns_short_name() -> None:
    """Из исходников имени хватает: beat_this сам скачает файл в кэш."""
    assert rhythm.rhythm_checkpoint_path() == rhythm.RHYTHM_CHECKPOINT


def test_bundled_checkpoint_wins(monkeypatch, tmp_path: Path) -> None:
    ckpt = tmp_path / rhythm.RHYTHM_CHECKPOINT_FILE
    ckpt.write_bytes(b"ckpt")
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)

    assert runtime.bundled_file(rhythm.RHYTHM_CHECKPOINT_FILE) == ckpt
    assert rhythm.rhythm_checkpoint_path() == str(ckpt)


def test_meipass_folder_is_checked(monkeypatch, tmp_path: Path) -> None:
    """PyInstaller one-dir держит данные в _internal — его тоже смотрим."""
    internal = tmp_path / "_internal"
    internal.mkdir()
    (internal / "beat_this-final0.ckpt").write_bytes(b"ckpt")
    monkeypatch.setattr(runtime.sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)

    found = runtime.bundled_file("beat_this-final0.ckpt")
    assert found is not None and found.parent == internal


# ---------- потоки в оконной сборке ----------

def test_ensure_streams_replaces_none(monkeypatch, tmp_path: Path) -> None:
    """В оконном exe sys.stdout == None; torch.hub падал на этом при скачивании."""
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(runtime.sys, "stdout", None)
    monkeypatch.setattr(runtime.sys, "stderr", None)

    runtime.ensure_streams()

    assert runtime.sys.stdout is not None
    assert runtime.sys.stdout.write("Downloading: weights\n") == len("Downloading: weights\n")
    assert "weights" in (tmp_path / runtime.LOG_NAME).read_text(encoding="utf-8")
    assert runtime.sys.stdout.isatty() is False
