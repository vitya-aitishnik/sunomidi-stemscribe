"""Веса в поставке: TORCH_HOME выставляется на папку сборки, ничего не качается."""

from __future__ import annotations

import os
from pathlib import Path

from sunomidi_stemscribe import runtime


def test_missing_cache_is_noop(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "app_dir", lambda: Path("/nope"))
    monkeypatch.delenv("TORCH_HOME", raising=False)

    assert runtime.ensure_model_cache() is None
    assert "TORCH_HOME" not in os.environ


def test_bundled_cache_sets_torch_home(monkeypatch, tmp_path: Path) -> None:
    checkpoints = tmp_path / runtime.TORCH_HUB_DIR / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "955717e8-8726e21a.th").write_bytes(b"w")
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    found = runtime.ensure_model_cache()

    assert found == checkpoints
    assert Path(os.environ["TORCH_HOME"]) == tmp_path / runtime.TORCH_HUB_DIR
    assert os.environ["HF_HUB_OFFLINE"] == "1"  # веса рядом — в сеть не идём


def test_user_torch_home_is_kept(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / runtime.TORCH_HUB_DIR / "hub" / "checkpoints").mkdir(parents=True)
    monkeypatch.setattr(runtime, "app_dir", lambda: tmp_path)
    monkeypatch.setenv("TORCH_HOME", "/custom/torch")

    runtime.ensure_model_cache()

    assert os.environ["TORCH_HOME"] == "/custom/torch"
