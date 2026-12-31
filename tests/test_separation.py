"""Tests for the M1 separation stage.

demucs is never imported here: the heavy model is replaced by a fake
``demucs.api`` module, so the suite checks caching, device resolution, progress
reporting and error translation in a fraction of a second.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sunomidi_stemscribe import separation
from sunomidi_stemscribe.config import DEFAULT_STEMS, ModelSettings, Settings
from sunomidi_stemscribe.errors import (
    NotImplementedStep,
    SeparationError,
    SeparationOutOfMemory,
    UsageError,
)

MODEL = "htdemucs"


# --- fixtures -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the machine has no GPU, so no test touches torch."""
    monkeypatch.setattr(separation, "_available_devices", lambda: frozenset({"cpu"}))


@pytest.fixture()
def song(tmp_path: Path) -> Path:
    """A small stand-in mix file with a real audio extension."""
    path = tmp_path / "demo song.mp3"
    path.write_bytes(b"ID3" + bytes(range(64)))
    return path


class FakeApi:
    """Minimal stand-in for ``demucs.api`` that records every model run."""

    def __init__(
        self,
        sources: tuple[str, ...] = DEFAULT_STEMS,
        *,
        fail: BaseException | None = None,
        samplerate: int = 44_100,
    ) -> None:
        self.sources = sources
        self.fail = fail
        self.samplerate = samplerate
        self.runs: list[dict] = []
        self.saved: list[Path] = []

    # demucs.api exports these two exception types; the stage maps them.
    class LoadAudioError(Exception):
        pass

    class LoadModelError(Exception):
        pass

    def Separator(self, **kwargs):  # noqa: N802 - mirrors the demucs name
        api = self

        class _Separator:
            samplerate = api.samplerate

            def __init__(self) -> None:
                api.runs.append(kwargs)

            def separate_audio_file(self, path: Path):
                callback = kwargs.get("callback")
                if callback is not None:
                    for offset in range(4):
                        callback(
                            {
                                "model_idx_in_bag": 0,
                                "models": 1,
                                "segment_offset": offset,
                                "audio_length": 4,
                                "state": "start",
                            }
                        )
                if api.fail is not None:
                    raise api.fail
                return None, {name: float(index) for index, name in enumerate(api.sources, 1)}

        return _Separator()

    def save_audio(self, source, path, samplerate: int, **kwargs) -> None:
        target = Path(path)
        target.write_bytes(b"RIFF" + bytes(96))
        self.saved.append(target)


@pytest.fixture()
def fake_demucs(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(separation, "_load_demucs", lambda: api)
    return api


# --- input validation ---------------------------------------------------------


def test_missing_file_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="не найден"):
        separation.separate(tmp_path / "nope.mp3", tmp_path / "out")


def test_directory_input_is_a_usage_error(tmp_path: Path) -> None:
    folder = tmp_path / "song.wav"
    folder.mkdir()
    with pytest.raises(UsageError, match="это не файл"):
        separation.separate(folder, tmp_path / "out")


def test_unsupported_format_lists_supported_ones(tmp_path: Path) -> None:
    path = tmp_path / "song.flac"
    path.write_bytes(b"fLaC")
    with pytest.raises(UsageError) as info:
        separation.separate(path, tmp_path / "out")
    assert ".flac" in str(info.value)
    assert ".mp3" in str(info.value)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    path.touch()
    with pytest.raises(UsageError, match="пуст"):
        separation.separate(path, tmp_path / "out")


def test_unknown_model_lists_supported_ones(song: Path) -> None:
    with pytest.raises(UsageError) as info:
        separation.separate(song, song.parent / "out", model="mdx_extra")
    for model in separation.SUPPORTED_MODELS:
        assert model in str(info.value)


def test_jobs_must_be_positive(song: Path) -> None:
    with pytest.raises(UsageError, match=">= 1"):
        separation.separate(song, song.parent / "out", jobs=0)


# --- device resolution --------------------------------------------------------


def test_device_auto_picks_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(separation, "_available_devices", lambda: frozenset({"cpu", "cuda"}))
    assert separation.resolve_device("auto") == "cuda"


def test_device_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(separation, "_available_devices", lambda: frozenset({"cpu"}))
    assert separation.resolve_device("auto") == "cpu"
    assert separation.resolve_device("cpu") == "cpu"


def test_explicit_gpu_without_hardware_is_an_error() -> None:
    with pytest.raises(UsageError, match="недоступно"):
        separation.resolve_device("cuda")


def test_unknown_device_is_an_error() -> None:
    with pytest.raises(UsageError, match="недоступно"):
        separation.resolve_device("tpu")


def test_device_reaches_the_model(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    separation.separate(song, tmp_path / "out", device="auto")
    assert fake_demucs.runs[0]["device"] == "cpu"


# --- separation and cache -----------------------------------------------------


def test_separate_writes_one_wav_per_stem(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    stems_dir = separation.separate(song, tmp_path / "out", model=MODEL)

    assert stems_dir == tmp_path / "out" / "demo-song" / "stems" / MODEL
    names = sorted(path.name for path in stems_dir.glob("*.wav") if path.name != "instrumental.wav")
    assert names == sorted(f"{name}.wav" for name in DEFAULT_STEMS)
    assert all(path.stat().st_size > 0 for path in stems_dir.glob("*.wav"))


def test_manifest_records_hash_and_stems(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    stems_dir = separation.separate(song, tmp_path / "out", model=MODEL)
    payload = json.loads((stems_dir / separation.MANIFEST_NAME).read_text(encoding="utf-8"))

    assert payload["model"] == MODEL
    assert payload["input"]["sha256"] == separation.file_sha256(song)
    assert payload["input"]["bytes"] == song.stat().st_size
    assert payload["samplerate"] == 44_100
    assert [stem["name"] for stem in payload["stems"]] == list(DEFAULT_STEMS)
    assert all(stem["bytes"] > 0 for stem in payload["stems"])


def test_second_run_hits_the_cache(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    first = separation.separate(song, tmp_path / "out", model=MODEL)
    second = separation.separate(song, tmp_path / "out", model=MODEL)

    assert first == second
    assert len(fake_demucs.runs) == 1, "the model must not run twice"


def test_force_ignores_the_cache(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    separation.separate(song, tmp_path / "out", model=MODEL)
    separation.separate(song, tmp_path / "out", model=MODEL, force=True)
    assert len(fake_demucs.runs) == 2


def test_changed_input_invalidates_the_cache(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    separation.separate(song, tmp_path / "out", model=MODEL)
    song.write_bytes(b"ID3" + bytes(range(128)))
    separation.separate(song, tmp_path / "out", model=MODEL)
    assert len(fake_demucs.runs) == 2


def test_missing_stem_file_invalidates_the_cache(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    stems_dir = separation.separate(song, tmp_path / "out", model=MODEL)
    (stems_dir / "drums.wav").unlink()
    separation.separate(song, tmp_path / "out", model=MODEL)
    assert len(fake_demucs.runs) == 2


def test_models_live_in_separate_folders(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    fast = separation.separate(song, tmp_path / "out", model="htdemucs")
    six = separation.separate(song, tmp_path / "out", model="htdemucs_6s")
    assert fast != six
    assert fast.name == "htdemucs" and six.name == "htdemucs_6s"
    assert len(fake_demucs.runs) == 2, "a different model must not reuse the cache"


def test_instrumental_mix_is_written(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    stems_dir = separation.separate(song, tmp_path / "out", model=MODEL)
    instrumental = stems_dir / separation.INSTRUMENTAL_NAME

    assert instrumental.is_file() and instrumental.stat().st_size > 0
    payload = json.loads((stems_dir / separation.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert payload["instrumental"]["file"] == separation.INSTRUMENTAL_NAME
    assert separation.INSTRUMENTAL_STEM not in [stem["name"] for stem in payload["stems"]]


def test_instrumental_survives_the_cache(fake_demucs: FakeApi, song: Path, tmp_path: Path) -> None:
    settings = Settings(models=ModelSettings(separator=MODEL), out_dir=tmp_path / "out")
    separation.separate_stems(song, settings)
    cached = separation.separate_stems(song, settings)

    assert cached.cached is True
    assert cached.instrumental is not None and cached.instrumental.is_file()
    assert len(fake_demucs.runs) == 1


def test_missing_instrumental_invalidates_the_cache(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    stems_dir = separation.separate(song, tmp_path / "out", model=MODEL)
    (stems_dir / separation.INSTRUMENTAL_NAME).unlink()
    separation.separate(song, tmp_path / "out", model=MODEL)
    assert len(fake_demucs.runs) == 2


# --- progress -----------------------------------------------------------------


def test_progress_is_monotonic_and_ends_at_hundred(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    seen: list[tuple[float, str]] = []
    separation.separate(song, tmp_path / "out", model=MODEL,
                        progress=lambda percent, message: seen.append((percent, message)))

    percents = [percent for percent, _ in seen]
    assert percents[0] == 0.0
    assert percents[-1] == 100.0
    assert percents == sorted(percents), "progress must never go backwards"
    assert all(message for _, message in seen)


def test_cached_run_reports_full_progress(
    fake_demucs: FakeApi, song: Path, tmp_path: Path
) -> None:
    separation.separate(song, tmp_path / "out", model=MODEL)
    seen: list[float] = []
    separation.separate(song, tmp_path / "out", model=MODEL,
                        progress=lambda percent, message: seen.append(percent))
    assert seen[-1] == 100.0
    assert len(fake_demucs.runs) == 1


# --- errors -------------------------------------------------------------------


def test_out_of_memory_suggests_a_smaller_segment(song: Path, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(fail=RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    monkeypatch.setattr(separation, "_load_demucs", lambda: api)

    with pytest.raises(SeparationOutOfMemory) as info:
        separation.separate(song, tmp_path / "out", model=MODEL)
    assert "segment" in info.value.hint
    assert "память" in str(info.value)


def test_unreadable_audio_is_translated(song: Path, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi()
    api.fail = api.LoadAudioError("sphn: bad header")
    monkeypatch.setattr(separation, "_load_demucs", lambda: api)

    with pytest.raises(SeparationError) as info:
        separation.separate(song, tmp_path / "out", model=MODEL)
    assert "ffmpeg" in (info.value.hint + str(info.value))


def test_unexpected_failure_is_a_separation_error(song: Path, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(fail=ValueError("boom"))
    monkeypatch.setattr(separation, "_load_demucs", lambda: api)

    with pytest.raises(SeparationError, match="boom"):
        separation.separate(song, tmp_path / "out", model=MODEL)


# --- pipeline-facing wrapper --------------------------------------------------


def test_separate_stems_reports_cache_state(fake_demucs: FakeApi, song: Path,
                                             tmp_path: Path) -> None:
    settings = Settings(models=ModelSettings(separator=MODEL), out_dir=tmp_path / "out")

    first = separation.separate_stems(song, settings)
    second = separation.separate_stems(song, settings)

    assert first.names() == list(DEFAULT_STEMS)
    assert first.cached is False and second.cached is True
    assert first.model == MODEL
    assert all(stem.path is not None and stem.path.is_file() for stem in first.stems)
    assert all(stem.sample_rate == 44_100 for stem in first.stems)
    assert len(fake_demucs.runs) == 1


def test_six_stem_model_lists_guitar_and_piano(song: Path, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(sources=DEFAULT_STEMS + ("guitar", "piano"))
    monkeypatch.setattr(separation, "_load_demucs", lambda: api)

    settings = Settings(models=ModelSettings(separator="htdemucs_6s"), out_dir=tmp_path / "out")

    result = separation.separate_stems(song, settings)
    assert result.names() == ["drums", "bass", "other", "vocals", "guitar", "piano"]


def test_model_stems_matches_the_checkpoint() -> None:
    assert separation.model_stems("htdemucs") == DEFAULT_STEMS
    assert separation.model_stems("htdemucs_ft") == DEFAULT_STEMS
    assert separation.model_stems("htdemucs_6s") == DEFAULT_STEMS + separation.EXTRA_6S_STEMS
    with pytest.raises(UsageError):
        separation.model_stems("mdx_extra")


def test_stub_drum_split_is_still_a_placeholder() -> None:
    with pytest.raises(NotImplementedStep):
        separation.separate_drums(separation.Stem(name="drums"), Settings())
