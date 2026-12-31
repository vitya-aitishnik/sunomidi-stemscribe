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
