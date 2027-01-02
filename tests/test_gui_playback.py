"""Планировщик воспроизведения: mute/solo, loop, позиция, синтез и WAV.

Звук не нужен: :class:`NullBackend` только запоминает запущенные файлы, часы
подменяются, а WAV проверяется стандартным ``wave``.
"""

from __future__ import annotations

import sys
import time
import types
import wave
from dataclasses import dataclass
from pathlib import Path

import pytest

from sunomidi_stemscribe.gui import playback


@dataclass
class Note:
    stem: str
    pitch: int
    start: float
    end: float
    velocity: int = 100
    hidden: bool = False


class RecordingBackend:
    """Бэкенд, которому действительно нужен WAV: проверяет, что файл записан."""

    needs_audio = True

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.played: list[Path] = []
        self.offsets: list[float] = []
        self.stops = 0

    def play_file(self, path: Path, offset: float = 0.0) -> None:
        self.played.append(Path(path))
        self.offsets.append(float(offset))

    def stop(self) -> None:
        self.stops += 1


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_gm_names_cover_all_128_programs() -> None:
    assert len(playback.GM_NAMES) == 128
    assert playback.program_name(0) == "Acoustic Grand Piano"
    assert playback.program_name(33) == "Electric Bass (finger)"
    assert playback.program_name(27) == "Electric Guitar (clean)"
    assert playback.program_name(999) == "Program 999"
    assert playback.program_family(0) == 0
    assert playback.program_family(33) == 4
    assert playback.program_family(0, drum=True) == -1
    assert playback.is_drum_stem("drums") is True
    assert playback.is_drum_stem("drums.hat") is True
    assert playback.is_drum_stem("bass") is False


def test_active_notes_filters_hidden_muted_and_solo() -> None:
    notes = [
        Note("bass", 40, 0.0, 1.0),
        Note("guitar", 60, 0.0, 1.0, hidden=True),
        Note("drums", 36, 0.0, 0.2),
    ]
    assert [n.stem for n in playback.active_notes(notes)] == ["bass", "drums"]
    assert [n.stem for n in playback.active_notes(notes, muted={"bass"})] == ["drums"]
    assert [n.stem for n in playback.active_notes(notes, solo={"drums"})] == ["drums"]
    assert playback.active_notes(notes, muted={"bass", "drums"}, solo={"bass"}) == []


def test_synthesize_returns_nonzero_pcm_and_respects_mute_and_solo() -> None:
    notes = [
        Note("bass", 40, 0.0, 0.5),
        Note("drums", 36, 0.0, 0.2),
    ]
    full = playback.synthesize(notes, start=0.0, end=0.6, sample_rate=8000)
    bass_only = playback.synthesize(notes, start=0.0, end=0.6, muted={"drums"}, sample_rate=8000)
    drum_only = playback.synthesize(notes, start=0.0, end=0.6, solo={"drums"}, sample_rate=8000)
    assert full.dtype.itemsize == 2
    assert len(full) == int(0.6 * 8000)
    assert full.any() and bass_only.any() and drum_only.any()
    assert not (full == bass_only).all(), "барабаны добавляют звук"
    assert not (full == drum_only).all(), "бас добавляет звук"


def test_velocity_scales_loudness() -> None:
    soft = playback.synthesize([Note("bass", 40, 0.0, 0.25, velocity=20)], end=0.3,
                               sample_rate=8000)
    loud = playback.synthesize([Note("bass", 40, 0.0, 0.25, velocity=120)], end=0.3,
                               sample_rate=8000)
    assert int(abs(loud).astype("int32").sum()) > int(abs(soft).astype("int32").sum()) * 2


def test_timbre_differs_between_gm_families() -> None:
    piano = playback.render_note_array(60, 0.3, 100, 0, sample_rate=8000)
    strings = playback.render_note_array(60, 0.3, 100, 40, sample_rate=8000)
    drums = playback.render_note_array(36, 0.2, 100, 0, drum=True, sample_rate=8000)
    assert piano.shape == strings.shape == (2400,)
    assert drums.shape == (1600,)
    assert not (piano == strings).all()
    assert piano.any() and strings.any() and drums.any()


def test_write_wav_is_valid_mono_pcm(tmp_path: Path) -> None:
    pcm = playback.synthesize([Note("bass", 40, 0.0, 0.4)], end=0.5, sample_rate=8000)
    path = playback.write_wav(tmp_path / "out.wav", pcm, sample_rate=8000)
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 8000
        assert handle.getnframes() == len(pcm)


def test_player_plays_from_position_and_stops() -> None:
    backend = playback.NullBackend()
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir="/tmp/x")
    player.set_notes([Note("bass", 40, 0.0, 10.0)], duration=10.0)
    assert player.play(4.0) is True
    assert player.is_playing() is True
    assert player.position() == 4.0
    clock.advance(1.5)
    assert player.position() == 5.5
    assert player.tick() == 5.5
    assert player.stop() == 5.5
    assert player.is_playing() is False
    assert backend.stops >= 1
    assert len(backend.played) == 1


def test_player_without_notes_does_not_start() -> None:
    backend = playback.NullBackend()
    player = playback.Player(backend, clock=FakeClock(), workdir="/tmp/x")
    assert player.play() is False
    assert player.is_playing() is False
    assert backend.played == []


def test_player_finishes_at_song_end() -> None:
    backend = playback.NullBackend()
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir="/tmp/x")
    player.set_notes([Note("bass", 40, 0.0, 2.0)], duration=2.0)
    player.play(0.0)
    clock.advance(3.0)
    assert player.tick() == 2.0
    assert player.is_playing() is False
    assert backend.stops >= 1


def test_player_loop_wraps_to_region_start_and_replays() -> None:
    backend = playback.NullBackend()
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir="/tmp/x")
    player.set_notes([Note("bass", 40, 0.0, 10.0)], duration=10.0)
    player.set_loop(2.0, 4.0, enabled=True)
    assert player.loop() == (2.0, 4.0, True)
    player.play(1.0)
    clock.advance(3.5)  # 1.0 + 3.5 = 4.5 -> wrap to 2.5
    assert player.tick() == 2.5
    assert len(backend.played) == 2
    assert backend.played[0].name == "segment.wav"
    assert backend.played[1].name == "loop.wav"
    clock.advance(2.0)  # 2.5 + 2.0 = 4.5 -> wrap to 2.5 again
    assert player.tick() == 2.5
    clock.advance(1.0)  # 2.5 + 1.0 = 3.5
    assert player.tick() == 3.5


def test_player_loop_disabled_ignores_region() -> None:
    backend = playback.NullBackend()
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir="/tmp/x")
    player.set_notes([Note("bass", 40, 0.0, 10.0)], duration=10.0)
    player.set_loop(2.0, 4.0, enabled=False)
    assert player.loop() == (2.0, 4.0, False)
    player.play(1.0)
    clock.advance(4.0)
    assert player.tick() == 5.0
    assert len(backend.played) == 1


def test_player_restarts_when_seeking_while_playing() -> None:
    backend = playback.NullBackend()
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir="/tmp/x")
    player.set_notes([Note("bass", 40, 0.0, 10.0)], duration=10.0)
    player.play(0.0)
    clock.advance(1.0)
    assert player.set_position(6.0) == 6.0
    clock.advance(0.5)
    assert player.position() == 6.5
    assert len(backend.played) == 2


def test_player_renders_loop_wav_when_backend_needs_audio(tmp_path: Path) -> None:
    backend = RecordingBackend(tmp_path)
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, workdir=tmp_path / "play", sample_rate=8000)
    player.set_notes([Note("bass", 40, 0.0, 4.0)], duration=4.0)
    player.set_loop(1.0, 2.0, enabled=True)
    player.play(0.0)
    assert player.wait_for_render()
    clock.advance(2.2)
    assert player.tick() == pytest.approx(1.2)
    assert player.wait_for_render()
    assert len(backend.played) == 2
    assert backend.offsets[1] == pytest.approx(0.2)
    for path in backend.played:
        assert path.is_file()
        with wave.open(str(path), "rb") as handle:
            assert handle.getframerate() == 8000
            assert handle.getnframes() > 0
    player.cleanup()
    assert not (tmp_path / "play").exists()


# --- фоновый рендер и синхронизация якоря -------------------------------------


def _slow_synthesize(monkeypatch: pytest.MonkeyPatch, delay: float = 0.3) -> None:
    """Синтез с задержкой: имитирует плотную песню/медленный рендер."""
    original = playback.synthesize

    def slow(*args, **kwargs):
        time.sleep(delay)
        return original(*args, **kwargs)

    monkeypatch.setattr(playback, "synthesize", slow)


def test_play_and_seek_return_before_slow_render_and_anchor_after_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Play/seek не ждут синтез, а якорь ставится после старта звука."""
    _slow_synthesize(monkeypatch, 0.3)
    backend = RecordingBackend(tmp_path)
    player = playback.Player(backend, sample_rate=8000, workdir=tmp_path / "play")
    player.set_notes([Note("bass", 40, 0.0, 8.0)], duration=8.0)

    started = time.monotonic()
    assert player.play(2.0) is True
    assert time.monotonic() - started < 0.2, "Play не должен морозить GUI на синтезе"
    assert player.is_playing() is True
    assert player.position() == pytest.approx(2.0), "playhead стоит, пока звук не начат"
    assert backend.played == []
    assert player.wait_for_render()
    assert backend.played
    after = player.position()
    assert 2.0 <= after < 2.18, "якорь после рендера, а не до: позиция не убежала вперёд"

    started = time.monotonic()
    player.set_position(5.0)
    assert time.monotonic() - started < 0.2, "seek тоже не блокирует GUI"
    assert player.position() == pytest.approx(5.0)
    assert player.wait_for_render()
    assert 5.0 <= player.position() < 5.18
    player.cleanup()


def test_pending_render_freezes_position_even_if_clock_advances(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Пока идёт рендер, ход часов не двигает playhead (FakeClock не тикает зря)."""
    _slow_synthesize(monkeypatch, 0.2)
    backend = RecordingBackend(tmp_path)
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, sample_rate=8000, workdir=tmp_path / "play")
    player.set_notes([Note("bass", 40, 0.0, 8.0)], duration=8.0)
    player.play(1.0)
    clock.advance(10.0)
    assert player.tick() == pytest.approx(1.0)
    assert player.wait_for_render()
    assert player.position() == pytest.approx(1.0)
    clock.advance(1.0)
    assert player.tick() == pytest.approx(2.0)
    player.cleanup()


def test_mute_solo_program_changes_restart_audio_from_current_position(
    tmp_path: Path,
) -> None:
    """Mute/solo/смена инструмента в игре перезапускают звук с той же позиции."""
    backend = RecordingBackend(tmp_path)
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, sample_rate=8000, workdir=tmp_path / "play")
    player.set_notes(
        [Note("bass", 40, 0.0, 4.0), Note("drums", 36, 0.0, 4.0)],
        duration=4.0,
        programs={"bass": 0},
    )
    player.play(0.0)
    assert player.wait_for_render()
    clock.advance(1.0)
    assert player.position() == pytest.approx(1.0)

    def restart_and_compare(action) -> bytes:
        before_count = len(backend.played)
        before_bytes = backend.played[-1].read_bytes()
        action()
        assert player.is_playing() is True
        assert player.wait_for_render()
        assert len(backend.played) == before_count + 1, "звук перезапущен новым миксом"
        assert backend.offsets[-1] == pytest.approx(0.0)
        assert player.position() == pytest.approx(1.0), "позиция сохраняется при перезапуске"
        after_bytes = backend.played[-1].read_bytes()
        assert after_bytes != before_bytes
        return after_bytes

    restart_and_compare(lambda: player.set_muted({"drums"}))
    restart_and_compare(lambda: player.set_programs({"bass": 40}))
    restart_and_compare(lambda: player.set_solo({"drums"}))
    player.cleanup()


def test_loop_wrap_audio_offset_matches_wrapped_position(tmp_path: Path) -> None:
    """На переходе loop звук стартует с офсета, равного wrapped-позиции."""
    backend = RecordingBackend(tmp_path)
    clock = FakeClock()
    player = playback.Player(backend, clock=clock, sample_rate=8000, workdir=tmp_path / "play")
    player.set_notes([Note("bass", 40, 0.0, 10.0)], duration=10.0)
    player.set_loop(2.0, 4.0, enabled=True)
    player.play(1.0)
    assert player.wait_for_render()
    clock.advance(3.5)  # 1.0 + 3.5 = 4.5 -> wrap to 2.5, офсет от 2.0 = 0.5
    assert player.tick() == pytest.approx(2.5)
    assert player.wait_for_render()
    assert len(backend.played) == 2
    assert backend.offsets[1] == pytest.approx(0.5)
    with wave.open(str(backend.played[1]), "rb") as handle:
        assert handle.getnframes() == int(round(2.0 * 8000)), "loop.wav — весь регион"

    clock.advance(2.0)  # 2.5 + 2.0 = 4.5 -> снова wrap в 2.5, тот же кэш
    assert player.tick() == pytest.approx(2.5)
    assert player.wait_for_render()
    assert len(backend.played) == 3
    assert backend.offsets[2] == pytest.approx(0.5)
    assert backend.played[2] == backend.played[1], "loop-регион берётся из кэша"
    player.cleanup()


def test_winsound_backend_smoke_via_monkeypatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """WinsoundBackend зовёт PlaySound с флагами, а при offset режет файл."""
    calls: list[tuple[str | None, int]] = []
    fake = types.ModuleType("winsound")
    fake.SND_FILENAME = 1
    fake.SND_ASYNC = 2
    fake.SND_NODEFAULT = 4

    def play_sound(sound, flags):
        calls.append((sound, flags))

    fake.PlaySound = play_sound
    monkeypatch.setitem(sys.modules, "winsound", fake)

    pcm = playback.synthesize([Note("bass", 40, 0.0, 0.2)], end=0.2, sample_rate=8000)
    path = playback.write_wav(tmp_path / "a.wav", pcm, sample_rate=8000)
    backend = playback.WinsoundBackend()
    backend.play_file(path)
    backend.stop()
    assert calls[0] == (str(path), 1 | 2 | 4)
    assert calls[1] == (None, 0)

    backend.play_file(path, offset=0.1)
    trimmed = Path(calls[2][0])
    assert trimmed != path and trimmed.is_file()
    with wave.open(str(trimmed), "rb") as handle:
        assert handle.getnframes() == len(pcm) - int(round(0.1 * 8000))
