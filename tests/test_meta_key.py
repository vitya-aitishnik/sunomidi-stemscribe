"""Сайдкар и фильтр лада должны говорить об одной тональности."""

from __future__ import annotations

import json
from pathlib import Path

from sunomidi_stemscribe.rhythm import KeyEstimate, rewrite_meta_key


def test_rewrite_meta_key_updates_label(tmp_path: Path) -> None:
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"key": {"tonic": "D", "mode": "major",
                                        "label": "D major", "confidence": 0.55},
                                "tempo": {"bpm": 120.0}}), encoding="utf-8")

    assert rewrite_meta_key(meta, KeyEstimate(tonic="D", mode="minor", confidence=0.614))

    payload = json.loads(meta.read_text(encoding="utf-8"))
    assert payload["key"]["label"] == "D minor"
    assert payload["key"]["mode"] == "minor"
    assert payload["analysis"]["key_source"] == "stems"
    assert payload["tempo"]["bpm"] == 120.0  # остальное не тронуто


def test_rewrite_meta_key_survives_broken_file(tmp_path: Path) -> None:
    meta = tmp_path / "meta.json"
    meta.write_text("не json", encoding="utf-8")
    assert rewrite_meta_key(meta, KeyEstimate(tonic="A", mode="minor")) is False


def test_rewrite_meta_key_without_key_block(tmp_path: Path) -> None:
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"tempo": {}}), encoding="utf-8")
    assert rewrite_meta_key(meta, KeyEstimate(tonic="A", mode="minor")) is False
