"""Tests for the M2 analysis stage.

Neither ``beat_this`` nor ``librosa`` runs here: the beat tracker is a fake
``beat_this.inference`` module injected into :data:`sys.modules`, and the audio
is replaced by a stub loader plus a synthetic chroma.  The suite therefore
checks the arithmetic (tempo, metre, key), the ``dbn=False`` contract, the
``meta.json`` payload and the error paths in well under a second.
"""

from __future__ import annotations

import json
import statistics
import sys
import types
from pathlib import Path

import pytest

from sunomidi_stemscribe import rhythm, separation
from sunomidi_stemscribe.cli import EXIT_OK, EXIT_RUNTIME, main
from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.errors import AnalysisError, ExportError, UsageError
from sunomidi_stemscribe.pipeline import Pipeline

BEAT_PERIOD = 0.68
SONG_DURATION = 10.0


# --- fixtures -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the machine has no GPU, so nothing probes torch."""
    monkeypatch.setattr(separation, "_available_devices", lambda: frozenset({"cpu"}))


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace decoding: 10 s of silence and a C major chroma."""

    class _Samples:
        # ``len(samples) / sample_rate`` is all the stage asks of the array.
        def __len__(self) -> int:
            return int(SONG_DURATION * rhythm.KEY_SAMPLE_RATE)

    monkeypatch.setattr(rhythm, "_load_mono", lambda song: (_Samples(), rhythm.KEY_SAMPLE_RATE))
    monkeypatch.setattr(rhythm, "_chroma_mean", lambda samples, sr: _profile("C", "major"))


@pytest.fixture()
def song(tmp_path: Path) -> Path:
    """A small stand-in mix file with a real audio extension."""
    path = tmp_path / "demo song.mp3"
    path.write_bytes(b"ID3" + bytes(range(64)))
    return path


def _profile(tonic: str, mode: str) -> list[float]:
    """Rotate a Krumhansl profile so its tonic sits on ``tonic``."""
    base = rhythm.KRUMHANSL_MAJOR if mode == "major" else rhythm.KRUMHANSL_MINOR
    shift = rhythm.KEY_NAMES.index(tonic)
    return [base[(index - shift) % 12] for index in range(12)]


def _grid(per_bar: int = 4, bars: int = 8, period: float = BEAT_PERIOD,
          start: float = 0.34) -> tuple[list[float], list[float]]:
    """Beats every ``period`` seconds, one downbeat per ``per_bar`` beats."""
    beats = [round(start + index * period, 6) for index in range(bars * per_bar)]
    return beats, beats[::per_bar]


class FakeFile2Beats:
    """Stand-in for ``beat_this.inference.File2Beats`` that records its setup."""

    calls: list[dict] = []
    beats: list[float] = []
    downbeats: list[float] = []
    error: BaseException | None = None

    def __init__(self, checkpoint_path: str = "final0", device: str = "cpu",
                 float16: bool = False, dbn: bool = False) -> None:
        FakeFile2Beats.calls.append(
            {
                "checkpoint_path": checkpoint_path,
                "device": device,
                "dbn": dbn,
                "float16": float16,
            }
        )

    def __call__(self, audio_path):  # noqa: ANN001, ANN204 - mirrors beat_this
        if FakeFile2Beats.error is not None:
            raise FakeFile2Beats.error
        import numpy as np

        return (
            np.asarray(FakeFile2Beats.beats, dtype=float),
            np.asarray(FakeFile2Beats.downbeats, dtype=float),
        )


@pytest.fixture()
def fake_tracker(monkeypatch: pytest.MonkeyPatch):
    """Inject a fake ``beat_this`` package and return the recorder."""

    def install(beats: list[float], downbeats: list[float],
                error: BaseException | None = None) -> list[dict]:
        FakeFile2Beats.calls = []
        FakeFile2Beats.beats = list(beats)
        FakeFile2Beats.downbeats = list(downbeats)
        FakeFile2Beats.error = error
        module = types.ModuleType("beat_this.inference")
        module.File2Beats = FakeFile2Beats
        package = types.ModuleType("beat_this")
        package.inference = module
        monkeypatch.setitem(sys.modules, "beat_this", package)
        monkeypatch.setitem(sys.modules, "beat_this.inference", module)
        return FakeFile2Beats.calls

    return install


# --- tempo --------------------------------------------------------------------


def test_bpm_is_the_median_beat_interval(fake_tracker, song: Path, tmp_path: Path) -> None:
    """Сетка ровная, поэтому медиана и доминирующая доля совпадают."""
    fake_tracker(*_grid(per_bar=4))

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.bpm == pytest.approx(88.24, abs=0.005)
    assert result.beat_period == pytest.approx(BEAT_PERIOD, abs=1e-4)
    assert len(result.beats) == 32
    assert len(result.downbeats) == 8


def test_bpm_mean_spans_the_grid_instead_of_picking_one_interval(
    fake_tracker, song: Path, tmp_path: Path
) -> None:
    """Средний темп нужен DAW: медиана квантованной сетки смещена, среднее — нет."""
    beats, downbeats = _grid(per_bar=4)
    # One dropped detection near the end: the median cannot see it, the mean can.
    beats = [*beats[:25], *(value + BEAT_PERIOD for value in beats[25:])]
    fake_tracker(beats, downbeats)

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    span = (beats[-1] - beats[0]) / (len(beats) - 1)
    assert result.bpm == pytest.approx(88.24, abs=0.005)  # median: unchanged
    assert result.bpm_mean == pytest.approx(60.0 / span, rel=1e-9)
    assert result.beat_period_mean == pytest.approx(span, rel=1e-9)
    assert result.bpm_mean < result.bpm - 0.5  # the gap reaches the mean


def test_bpm_ignores_a_single_skipped_beat(fake_tracker, song: Path,
                                            tmp_path: Path) -> None:
    beats, downbeats = _grid(per_bar=4)
    beats[5] = beats[5] + BEAT_PERIOD  # one doubled gap, e.g. a dropped detection
    fake_tracker(beats, downbeats)

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.bpm == pytest.approx(88.24, abs=0.005)


def test_fewer_than_two_beats_is_an_analysis_error(fake_tracker, song: Path,
                                                    tmp_path: Path) -> None:
    fake_tracker([1.0], [1.0])

    with pytest.raises(AnalysisError, match="двух долей"):
        rhythm.analyze(song, out_dir=tmp_path / "out")


# --- metre --------------------------------------------------------------------


@pytest.mark.parametrize(("per_bar", "meter", "denominator"), [(4, 4, 4), (3, 3, 4), (6, 6, 8)])
def test_meter_follows_the_downbeat_spacing(fake_tracker, song: Path, tmp_path: Path,
                                             per_bar: int, meter: int,
                                             denominator: int) -> None:
    fake_tracker(*_grid(per_bar=per_bar, bars=6))

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.meter == meter
    assert result.time_signature == (meter, denominator)
    assert result.meter_confidence == pytest.approx(1.0)


def test_unresolved_meter_falls_back_to_four_with_low_confidence(
    fake_tracker, song: Path, tmp_path: Path
) -> None:
    fake_tracker(*_grid(per_bar=5, bars=6))

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.meter == 4
    assert result.meter_confidence < 0.5


def test_missing_downbeats_fall_back_to_four(fake_tracker, song: Path,
                                              tmp_path: Path) -> None:
    beats, _ = _grid(per_bar=4)
    fake_tracker(beats, [])

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.meter == 4
    assert result.meter_confidence == 0.0
    assert result.downbeats == []


def test_swapped_prediction_order_is_repaired(fake_tracker, song: Path,
                                               tmp_path: Path) -> None:
    beats, downbeats = _grid(per_bar=4)
    fake_tracker(downbeats, beats)  # the sparser array first, as File2File unpacks it

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert result.bpm == pytest.approx(88.24, abs=0.005)
    assert result.meter == 4
    assert result.downbeats == pytest.approx(downbeats)


# --- beat_this contract -------------------------------------------------------


def test_dbn_is_never_enabled(fake_tracker, song: Path, tmp_path: Path) -> None:
    calls = fake_tracker(*_grid())

    rhythm.analyze(song, out_dir=tmp_path / "out")

    assert len(calls) == 1, "the tracker must run exactly once"
    assert calls[0]["dbn"] is False, "DBN would pull in madmom and its NC weights"
    assert calls[0]["checkpoint_path"] == rhythm.RHYTHM_CHECKPOINT == "final0"
    assert calls[0]["device"] == "cpu"
    assert calls[0]["float16"] is False


def test_explicit_device_reaches_the_tracker(fake_tracker, song: Path,
                                              tmp_path: Path) -> None:
    calls = fake_tracker(*_grid())

    rhythm.analyze(song, device="cpu", out_dir=tmp_path / "out")

    assert calls[0]["device"] == "cpu"


def test_mps_is_downgraded_to_cpu(fake_tracker, song: Path, tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_tracker(*_grid())
    monkeypatch.setattr(separation, "_available_devices", lambda: frozenset({"cpu", "mps"}))

    rhythm.analyze(song, device="auto", out_dir=tmp_path / "out")

    assert calls[0]["device"] == "cpu"


def test_missing_beat_this_explains_the_install(song: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "beat_this", None)
    monkeypatch.setitem(sys.modules, "beat_this.inference", None)

    with pytest.raises(AnalysisError) as info:
        rhythm.analyze(song, out_dir=tmp_path / "out")
    assert "beat-this" in info.value.hint


def test_tracker_crash_is_an_analysis_error(fake_tracker, song: Path,
                                             tmp_path: Path) -> None:
    fake_tracker([], [], error=RuntimeError("unsupported audio header"))

    with pytest.raises(AnalysisError, match="unsupported audio header"):
        rhythm.analyze(song, out_dir=tmp_path / "out")


# --- key ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tonic", "mode"),
    [("C", "major"), ("A", "minor"), ("F#", "major"), ("D#", "minor")],
)
def test_key_is_found_by_profile_correlation(tonic: str, mode: str) -> None:
    root, detected_mode, confidence = rhythm._key_from_chroma(_profile(tonic, mode))

    assert (root, detected_mode) == (tonic, mode)
    assert confidence == pytest.approx(1.0, abs=1e-6)


def test_key_confidence_is_the_pearson_correlation(monkeypatch) -> None:
    import numpy as np

    generator = np.random.default_rng(7)
    chroma = np.asarray(_profile("G", "major")) + generator.normal(0.0, 0.15, 12)
    root, mode, confidence = rhythm._key_from_chroma(chroma)

    expected = statistics.correlation(chroma, np.roll(np.asarray(rhythm.KRUMHANSL_MAJOR), 7))
    assert (root, mode) == ("G", "major")
    assert confidence == pytest.approx(expected, abs=1e-4)
    assert 0.0 < confidence < 1.0


def test_flat_chroma_reports_the_default_key_with_zero_confidence() -> None:
    root, mode, confidence = rhythm._key_from_chroma([1.0] * 12)

    assert (root, mode) == ("C", "major")
    assert confidence == 0.0


def test_broken_chroma_is_ignored() -> None:
    assert rhythm._key_from_chroma([0.5] * 10) == ("C", "major", 0.0)


def test_key_of_the_analysed_song_comes_from_the_audio(fake_tracker, song: Path,
                                                        tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tracker(*_grid())
    monkeypatch.setattr(rhythm, "_chroma_mean", lambda samples, sr: _profile("D", "minor"))

    result = rhythm.analyze(song, out_dir=tmp_path / "out")

    assert (result.key_root, result.key_mode) == ("D", "minor")
    assert result.key_label == "D minor"
    assert result.key_confidence > 0.9


# --- meta.json ----------------------------------------------------------------


def test_meta_json_records_hash_duration_and_grid(fake_tracker, song: Path,
                                                  tmp_path: Path) -> None:
    beats, downbeats = _grid(per_bar=4)
    fake_tracker(beats, downbeats)
    out = tmp_path / "out"

    result = rhythm.analyze(song, out_dir=out)

    meta_path = out / "demo-song" / "meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["source"]["sha256"] == separation.file_sha256(song)
    assert payload["source"]["bytes"] == song.stat().st_size
    assert payload["source"]["duration"] == pytest.approx(result.duration)
    assert payload["source"]["file"] == song.name
    assert payload["tempo"]["bpm"] == 88.24
    assert payload["tempo"]["bpm_mean"] == pytest.approx(88.24, abs=0.01)
    assert payload["tempo"]["beat_period_mean"] == pytest.approx(BEAT_PERIOD, abs=1e-4)
    assert payload["tempo"]["meter"] == 4
    assert payload["tempo"]["time_signature"] == [4, 4]
    assert payload["tempo"]["beats"] == [round(value, 4) for value in beats]
    assert payload["tempo"]["downbeats"] == [round(value, 4) for value in downbeats]
    assert payload["key"] == {
        "tonic": "C",
        "mode": "major",
        "label": "C major",
        "confidence": pytest.approx(result.key_confidence),
    }
    assert payload["analysis"]["dbn"] is False
    assert payload["analysis"]["checkpoint"] == "final0"
    assert payload["analysis"]["tracker"] == "beat_this"
    assert payload["analysis"]["device"] == "cpu"
    assert payload["analysis"]["elapsed_s"] >= 0.0


def test_meta_json_goes_next_to_the_stems(fake_tracker, song: Path,
                                           tmp_path: Path) -> None:
    fake_tracker(*_grid())
    settings = Settings(out_dir=tmp_path / "out")

    analysis = rhythm.estimate_rhythm(song, settings)

    assert analysis.meta_path == settings.meta_path(song)
    assert analysis.meta_path == settings.stems_dir(song).parent / "meta.json"
    assert analysis.meta_path.is_file()


def test_meta_json_is_rewritten_on_a_second_run(fake_tracker, song: Path,
                                                 tmp_path: Path) -> None:
    fake_tracker(*_grid(per_bar=4))
    out = tmp_path / "out"
    first = rhythm.analyze(song, out_dir=out)
    fake_tracker(*_grid(per_bar=3, bars=6))
    second = rhythm.analyze(song, out_dir=out)

    payload = json.loads((out / "demo-song" / "meta.json").read_text(encoding="utf-8"))
    assert first.meter == 4 and second.meter == 3
    assert payload["tempo"]["meter"] == 3


# --- input validation and progress -------------------------------------------


def test_missing_file_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="не найден"):
        rhythm.analyze(tmp_path / "nope.mp3", out_dir=tmp_path / "out")


def test_empty_file_is_rejected_before_any_model(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    path.touch()

    with pytest.raises(UsageError, match="пуст"):
        rhythm.analyze(path, out_dir=tmp_path / "out")


def test_unsupported_extension_lists_supported_ones(tmp_path: Path) -> None:
    path = tmp_path / "song.flac"
    path.write_bytes(b"fLaC")

    with pytest.raises(UsageError) as info:
        rhythm.analyze(path, out_dir=tmp_path / "out")
    assert ".flac" in str(info.value)
    assert ".mp3" in str(info.value)


def test_progress_mentions_tempo_key_and_meta(fake_tracker, song: Path,
                                               tmp_path: Path) -> None:
    fake_tracker(*_grid())
    seen: list[str] = []

    rhythm.analyze(song, progress=seen.append, out_dir=tmp_path / "out")

    text = " | ".join(seen)
    assert "beat_this" in text
    assert "тональность" in text
    assert "meta.json" in text
    assert all(message for message in seen)


# --- pipeline and CLI wiring --------------------------------------------------


def test_estimate_rhythm_returns_the_pipeline_shape(fake_tracker, song: Path,
                                                     tmp_path: Path) -> None:
    fake_tracker(*_grid())
    settings = Settings(out_dir=tmp_path / "out")

    analysis = rhythm.estimate_rhythm(song, settings)

    assert analysis.bpm == pytest.approx(88.24, abs=0.005)
    assert analysis.time_signature == (4, 4)
    assert analysis.key.label() == "C major"
    assert analysis.key.tonic == "C" and analysis.key.mode == "major"
    assert isinstance(analysis.beats, tuple) and len(analysis.beats) == 32
    assert analysis.duration == pytest.approx(SONG_DURATION)
    assert analysis.meta_path is not None


def test_pipeline_analyze_writes_meta(fake_tracker, song: Path, tmp_path: Path) -> None:
    fake_tracker(*_grid())
    pipeline = Pipeline(Settings(out_dir=tmp_path / "out"))

    analysis = pipeline.analyze(song)

    assert analysis.meta_path is not None and analysis.meta_path.is_file()


def test_estimate_key_returns_a_key_estimate(song: Path) -> None:
    key, modulations = rhythm.estimate_key(song, Settings())

    assert key.tonic == "C" and key.mode == "major" and key.confidence > 0.9
    assert modulations == ()


def test_cli_analyze_prints_the_result(fake_tracker, song: Path, tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    fake_tracker(*_grid())
    out = tmp_path / "out"

    code = main(["analyze", str(song), "--out", str(out)])

    stdout = capsys.readouterr().out
    assert code == EXIT_OK
    assert "BPM: 88.24" in stdout
    assert "Размер: 4/4" in stdout
    assert "Тональность: C major" in stdout
    assert "meta.json:" in stdout
    assert (out / "demo-song" / "meta.json").is_file()


def test_cli_analyze_reports_an_analysis_error(fake_tracker, song: Path, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    fake_tracker(*_grid())

    def fail(samples, sample_rate):
        raise AnalysisError("librosa не установлен: анализ тональности невозможен",
                            hint="установите зависимости: pip install -e .[analysis]")

    monkeypatch.setattr(rhythm, "_chroma_mean", fail)

    code = main(["analyze", str(song), "--out", str(tmp_path / "out")])

    err = capsys.readouterr().err
    assert code == EXIT_RUNTIME
    assert "ошибка анализа" in err
    assert "Подсказка" in err
    assert "pip install -e .[analysis]" in err


def test_run_without_stems_stops_with_a_clear_export_error(
    fake_tracker, song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Analysis and velocity are real now; with no stem there is no MIDI to write."""
    fake_tracker(*_grid())
    pipeline = Pipeline(Settings(out_dir=tmp_path / "out"))
    monkeypatch.setattr(
        Pipeline, "separate",
        lambda self, path: separation.SeparationResult(song=path, model="htdemucs"),
    )

    with pytest.raises(ExportError, match="нечего экспортировать"):
        pipeline.run(song)


def test_cli_run_reports_the_missing_midi_input(
    fake_tracker, song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_tracker(*_grid())
    monkeypatch.setattr(
        Pipeline, "separate",
        lambda self, path: separation.SeparationResult(song=path, model="htdemucs"),
    )

    code = main(["run", str(song), "--out", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert code == EXIT_RUNTIME
    assert "ошибка экспорта" in captured.err
    assert "Подсказка" in captured.err
