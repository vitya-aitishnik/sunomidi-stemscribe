"""Отпечатки аудио: одинаковые сэмплы — одинаковый хэш, разные — разный."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sunomidi_stemscribe.hashes import (
    add_meta_hashes,
    canonical_decode_hash,
    pcm_hash,
    stems_hashes,
    wav_pcm_hash,
)


def test_pcm_hash_cares_about_samples_and_rate() -> None:
    samples = np.linspace(-1.0, 1.0, 100, dtype=np.float32)

    assert pcm_hash(samples, 44100) == pcm_hash(samples.copy(), 44100)
    assert pcm_hash(samples, 44100) != pcm_hash(samples, 48000)
    assert pcm_hash(samples, 44100) != pcm_hash(samples + 0.01, 44100)


def test_float64_and_float32_give_the_same_hash() -> None:
    """Разные библиотеки отдают разную точность — отпечаток должен совпадать."""
    samples = np.linspace(-0.5, 0.5, 64, dtype=np.float32)

    assert pcm_hash(samples, 44100) == pcm_hash(samples.astype(np.float64), 44100)


def test_wav_round_trip(tmp_path: Path) -> None:
    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / "stem.wav"
    samples = np.linspace(-0.3, 0.3, 1000, dtype=np.float32)
    soundfile.write(str(path), samples, 22050)

    digest = wav_pcm_hash(path)
    assert digest is not None and len(digest) == 16
    assert wav_pcm_hash(tmp_path / "нет.wav") is None


def test_stems_hashes_skips_stems_without_a_file() -> None:
    class Stem:
        def __init__(self, name, path):
            self.name = name
            self.path = path

    assert stems_hashes([Stem("drums", None)]) == {}


def test_meta_hashes_are_merged_not_replaced(tmp_path: Path) -> None:
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"hashes": {"canonical_decode": {"hash": "aaa"}}}), encoding="utf-8")

    assert add_meta_hashes(meta, stems={"bass": "bbb"}) is True

    hashes = json.loads(meta.read_text(encoding="utf-8"))["hashes"]
    assert hashes["canonical_decode"] == {"hash": "aaa"}
    assert hashes["stems"] == {"bass": "bbb"}


def test_meta_hashes_on_a_missing_file(tmp_path: Path) -> None:
    assert add_meta_hashes(tmp_path / "нет.json", stems={}) is False


def test_canonical_decode_reports_without_ffmpeg(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("sunomidi_stemscribe.hashes.ffmpeg_path", lambda settings=None: None)

    result = canonical_decode_hash(tmp_path / "song.mp3")

    assert "error" in result


def test_canonical_decode_hashes_the_same_bytes_twice(tmp_path: Path, monkeypatch) -> None:
    """Один и тот же поток байт от ffmpeg даёт один и тот же хэш."""
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg не установлен")

    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / "tone.wav"
    soundfile.write(str(path), np.sin(np.linspace(0, 50, 44100)).astype(np.float32), 44100)

    first = canonical_decode_hash(path)
    second = canonical_decode_hash(path)

    assert "error" not in first, first
    assert first["hash"] == second["hash"]
    assert first["frames"] > 0
