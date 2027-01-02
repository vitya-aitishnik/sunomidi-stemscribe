"""Воспроизведение MIDI без новых пакетов: numpy → PCM → WAV → winsound.

В exe-сборке из Qt есть только PySide6-Essentials (без QtMultimedia), поэтому
звук делается самим: ноты синтезируются в numpy (синус/пила/квадрат/треугольник
с ADSR, громкость от velocity, тембр — по семейству GM-программы), пишутся в
WAV стандартным ``wave`` и проигрываются ``winsound.PlaySound`` на Windows.
На других ОС и в тестах работает :class:`NullBackend` — он только записывает,
какой файл был бы запущен, так что планировщик, loop, mute/solo проверяются
без звуковой карты.

Модуль разделён на две части:

* чистые функции — :func:`active_notes` (кого слышно с учётом mute/solo и
  скрытых нот), :func:`synthesize` (PCM из нот), :func:`write_wav`;
* :class:`Player` — транспорт: позиция, плей/стоп, переход с конца loop-региона
  на его начало.  Время берётся из переданных часов, поэтому тесты двигают
  его вручную, без ``sleep``.

Тяжёлые импорты (``numpy``, ``wave``, ``winsound``) — внутри функций, как и
требует правило проекта.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

#: Имена программ General MIDI (0–127): список для выбора инструмента дорожки.
GM_NAMES: Final[tuple[str, ...]] = (
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano",
    "Honky-tonk Piano", "Electric Piano 1", "Electric Piano 2", "Harpsichord",
    "Clavinet", "Celesta", "Glockenspiel", "Music Box", "Vibraphone", "Marimba",
    "Xylophone", "Tubular Bells", "Dulcimer", "Drawbar Organ", "Percussive Organ",
    "Rock Organ", "Church Organ", "Reed Organ", "Accordion", "Harmonica",
    "Tango Accordion", "Acoustic Guitar (nylon)", "Acoustic Guitar (steel)",
    "Electric Guitar (jazz)", "Electric Guitar (clean)", "Electric Guitar (muted)",
    "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics", "Acoustic Bass",
    "Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass", "Slap Bass 1",
    "Slap Bass 2", "Synth Bass 1", "Synth Bass 2", "Violin", "Viola", "Cello",
    "Contrabass", "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp",
    "Timpani", "String Ensemble 1", "String Ensemble 2", "Synth Strings 1",
    "Synth Strings 2", "Choir Aahs", "Voice Oohs", "Synth Voice", "Orchestra Hit",
    "Trumpet", "Trombone", "Tuba", "Muted Trumpet", "French Horn", "Brass Section",
    "Synth Brass 1", "Synth Brass 2", "Soprano Sax", "Alto Sax", "Tenor Sax",
    "Baritone Sax", "Oboe", "English Horn", "Bassoon", "Clarinet", "Piccolo",
    "Flute", "Recorder", "Pan Flute", "Blown Bottle", "Shakuhachi", "Whistle",
    "Ocarina", "Lead 1 (square)", "Lead 2 (sawtooth)", "Lead 3 (calliope)",
    "Lead 4 (chiff)", "Lead 5 (charang)", "Lead 6 (voice)", "Lead 7 (fifths)",
    "Lead 8 (bass + lead)", "Pad 1 (new age)", "Pad 2 (warm)", "Pad 3 (polysynth)",
    "Pad 4 (choir)", "Pad 5 (bowed)", "Pad 6 (metallic)", "Pad 7 (halo)",
    "Pad 8 (sweep)", "FX 1 (rain)", "FX 2 (soundtrack)", "FX 3 (crystal)",
    "FX 4 (atmosphere)", "FX 5 (brightness)", "FX 6 (goblins)", "FX 7 (echoes)",
    "FX 8 (sci-fi)", "Sitar", "Banjo", "Shamisen", "Koto", "Kalimba", "Bag pipe",
    "Fiddle", "Shanai", "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock",
    "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal", "Guitar Fret Noise",
    "Breath Noise", "Seashore", "Bird Tweet", "Telephone Ring", "Helicopter",
    "Applause", "Gunshot",
)

#: Стемы, которые играют ударными (канал 10 в MIDI).
DRUM_STEMS: Final[frozenset[str]] = frozenset(
    {"drums", "kick", "snare", "toms", "hihat", "cymbals"}
)

#: Частота дискретизации синтеза: голос слышно, а WAV короткий и быстрый.
SAMPLE_RATE: Final[int] = 22050

#: Громкость одного голоса при velocity 127 (запас под полифонию).
VOICE_GAIN: Final[float] = 0.22

#: Минимальная длина ноты при синтезе, секунды.
MIN_SILENT_LENGTH: Final[float] = 0.01


def program_name(program: int) -> str:
    """Название GM-программы; вне диапазона — ``Program N``."""
    index = int(program)
    if 0 <= index < len(GM_NAMES):
        return GM_NAMES[index]
    return f"Program {index}"


def is_drum_stem(stem: str) -> bool:
    """Ударная ли дорожка: по имени стема (``drums``, ``drums.hat`` и т.п.)."""
    base = str(stem).split(".")[0].lower()
    return base in DRUM_STEMS


def program_family(program: int, *, drum: bool = False) -> int:
    """Семейство тембра: ``-1`` — ударные, иначе 0..15 по GM (program // 8)."""
    if drum:
        return -1
    return max(0, min(15, int(program) // 8))


@dataclass(slots=True, frozen=True)
class Timbre:
    """Параметры простого синтеза голоса одного семейства GM."""

    wave: str
    attack: float
    decay: float
    sustain: float
    release: float
    harmonics: int = 1
    rolloff: float = 1.2


#: Семейство GM -> тембр.  Различия слышны: ударные — шум, бас — низкий синус,
#: гитара — короткая пила, струнные/пэды — медленная атака, духовые — квадрат.
TIMBRES: Final[dict[int, Timbre]] = {
    0: Timbre("sine", 0.004, 0.45, 0.18, 0.18, 3, 1.8),    # piano
    1: Timbre("sine", 0.002, 0.30, 0.05, 0.10, 2, 1.5),    # chromatic percussion
    2: Timbre("sine", 0.015, 0.10, 0.85, 0.10, 4, 1.6),    # organ
    3: Timbre("saw", 0.004, 0.35, 0.22, 0.15, 5, 1.3),     # guitar
    4: Timbre("sine", 0.006, 0.25, 0.55, 0.10, 3, 1.7),    # bass
    5: Timbre("saw", 0.08, 0.20, 0.70, 0.15, 5, 1.4),      # strings
    6: Timbre("saw", 0.06, 0.15, 0.75, 0.18, 4, 1.5),      # ensemble
    7: Timbre("square", 0.03, 0.15, 0.70, 0.10, 3, 1.6),   # brass
    8: Timbre("square", 0.02, 0.15, 0.65, 0.10, 4, 1.5),   # reed
    9: Timbre("sine", 0.03, 0.10, 0.80, 0.10, 2, 1.8),     # pipe
    10: Timbre("square", 0.008, 0.25, 0.55, 0.10, 5, 1.2), # synth lead
    11: Timbre("saw", 0.15, 0.25, 0.80, 0.25, 4, 1.6),     # synth pad
    12: Timbre("triangle", 0.02, 0.20, 0.50, 0.20, 3, 1.7), # synth effects
    13: Timbre("saw", 0.01, 0.30, 0.25, 0.12, 4, 1.4),     # ethnic
    14: Timbre("triangle", 0.005, 0.20, 0.30, 0.10, 3, 1.6), # percussive
    15: Timbre("sine", 0.01, 0.30, 0.10, 0.15, 2, 1.8),    # sound effects
}


def timbre_for(program: int, *, drum: bool = False) -> Timbre:
    """Тембр для программы; ударные — отдельный шумовой."""
    if drum:
        return Timbre("noise", 0.001, 0.12, 0.0, 0.08, 1, 1.0)
    return TIMBRES[program_family(program)]


def active_notes(
    notes: Iterable[Any],
    muted: Iterable[str] = (),
    solo: Iterable[str] = (),
) -> list[Any]:
    """Ноты, которые должны звучать: без скрытых, mute и вне solo.

    ``muted`` — выключенные дорожки; ``solo`` — если непусто, звучат только
    перечисленные.  Скрытая нота (``hidden``) не звучит, как и не попадает в
    экспорт.  Возвращает исходные объекты в порядке входа.
    """
    muted_set = set(muted)
    solo_set = set(solo)
    result = []
    for note in notes:
        if getattr(note, "hidden", False):
            continue
        stem = note.stem
        if stem in muted_set:
            continue
        if solo_set and stem not in solo_set:
            continue
        result.append(note)
    return result


def _tone(frequency: float, length: float, timbre: Timbre, sample_rate: int) -> Any:
    """Один голос без огибающей; возвращает float-массив нужной длины."""
    import numpy as np  # noqa: PLC0415 - тяжёлый импорт внутри функции

    count = max(1, int(round(length * sample_rate)))
    t = np.arange(count, dtype=np.float64) / sample_rate
    phase = 2.0 * np.pi * frequency * t
    if timbre.wave == "sine":
        return np.sin(phase)
    if timbre.wave == "saw":
        signal = np.zeros(count, dtype=np.float64)
        max_harmonic = max(1, min(timbre.harmonics, int(sample_rate / 2.2 / max(frequency, 1.0))))
        for harmonic in range(1, max_harmonic + 1):
            signal += np.sin(harmonic * phase) / (harmonic ** timbre.rolloff)
        return signal / max(1.0, float(np.max(np.abs(signal))) or 1.0)
    if timbre.wave == "square":
        return np.sign(np.sin(phase))
    if timbre.wave == "triangle":
        return 2.0 / np.pi * np.arcsin(np.sin(phase))
    if timbre.wave == "noise":
        rng = np.random.default_rng(int(frequency * 1000) & 0x7FFFFFFF)
        noise = rng.standard_normal(count)
        # Разный «цвет» шума по высоте MIDI: низ — гул, верх — тарелка.
        if frequency < 80:
            return np.sin(phase) * 0.9 + noise * 0.25
        if frequency < 180:
            return noise * 0.7 + np.sin(phase) * 0.35
        return np.diff(noise, prepend=0.0) * 0.5
    return np.sin(phase)


def _envelope(count: int, timbre: Timbre, sample_rate: int) -> Any:
    """ADSR-огибающая длиной ``count``."""
    import numpy as np  # noqa: PLC0415 - тяжёлый импорт внутри функции

    env = np.full(count, 0.0, dtype=np.float64)
    attack = min(int(timbre.attack * sample_rate), count)
    if attack > 0:
        env[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False)
    cursor = attack
    decay = min(int(timbre.decay * sample_rate), max(0, count - cursor))
    if decay > 0:
        env[cursor:cursor + decay] = np.linspace(1.0, timbre.sustain, decay, endpoint=False)
        cursor += decay
    if cursor < count:
        env[cursor:] = timbre.sustain
    release = min(int(timbre.release * sample_rate), count)
    if release > 0:
        env[count - release:] *= np.linspace(1.0, 0.0, release)
    return env


def render_note_array(
    pitch: int,
    length: float,
    velocity: int,
    program: int,
    *,
    drum: bool = False,
    sample_rate: int = SAMPLE_RATE,
) -> Any:
    """PCM одной ноты как float-массив (для тестов и :func:`synthesize`)."""
    import numpy as np  # noqa: PLC0415 - тяжёлый импорт внутри функции

    length = max(float(length), MIN_SILENT_LENGTH)
    frequency = 440.0 * (2.0 ** ((max(0, min(127, int(pitch))) - 69) / 12.0))
    if drum:
        frequency = 40.0 + (int(pitch) % 60) * 4.0
    timbre = timbre_for(program, drum=drum)
    count = max(1, int(round(length * sample_rate)))
    signal = _tone(frequency, length, timbre, sample_rate)
    if len(signal) < count:
        signal = np.pad(signal, (0, count - len(signal)))
    signal = signal[:count]
    envelope = _envelope(count, timbre, sample_rate)
    gain = VOICE_GAIN * ((max(1, min(127, int(velocity))) / 127.0) ** 1.3)
    return signal * envelope * gain


def synthesize(
    notes: Iterable[Any],
    *,
    start: float = 0.0,
    end: float | None = None,
    muted: Iterable[str] = (),
    solo: Iterable[str] = (),
    programs: Mapping[str, int] | None = None,
    drums: Iterable[str] = (),
    sample_rate: int = SAMPLE_RATE,
) -> Any:
    """Свести ноты в PCM (int16, моно) на отрезке ``[start, end)``.

    Ноты обрезаются по границам отрезка; скрытые, приглушённые и не входящие
    в solo не звучат.  Тембр — по программе дорожки, для ударных — шум.
    """
    import numpy as np  # noqa: PLC0415 - тяжёлый импорт внутри функции

    program_map = dict(programs or {})
    drum_set = set(drums) | {stem for stem in program_map if is_drum_stem(stem)}
    chosen = active_notes(notes, muted, solo)
    if end is None:
        end = max((float(note.end) for note in chosen), default=start)
    end = max(float(end), start)
    total = int(round((end - start) * sample_rate))
    if total <= 0:
        return np.zeros(0, dtype=np.int16)
    buffer = np.zeros(total, dtype=np.float64)
    for note in chosen:
        note_start = max(0.0, float(note.start))
        note_end = max(float(note.end), note_start + MIN_SILENT_LENGTH)
        if note_end <= start or note_start >= end:
            continue
        length = note_end - note_start
        stem = note.stem
        drum = stem in drum_set or is_drum_stem(stem)
        program = int(program_map.get(stem, 0))
        wave = render_note_array(
            int(note.pitch), length, int(getattr(note, "velocity", 100)), program,
            drum=drum, sample_rate=sample_rate,
        )
        first = int(round((max(note_start, start) - note_start) * sample_rate))
        last = int(round((min(note_end, end) - note_start) * sample_rate))
        if last <= first:
            continue
        offset = int(round((max(note_start, start) - start) * sample_rate))
        chunk = wave[first:last]
        limit = min(len(chunk), total - offset)
        if limit > 0:
            buffer[offset:offset + limit] += chunk[:limit]
    clipped = np.clip(buffer, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def write_wav(path: Path | str, pcm: Any, sample_rate: int = SAMPLE_RATE) -> Path:
    """Записать моно-16-битный WAV стандартным ``wave`` (без пакетов)."""
    import wave  # noqa: PLC0415 - стандартная библиотека, держим рядом с записью

    import numpy as np  # noqa: PLC0415 - тяжёлый импорт внутри функции

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(pcm, dtype="<i2")
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(data.tobytes())
    return target


# --- бэкенды звука ------------------------------------------------------------


def trim_wav(source: Path | str, offset: float, sample_rate: int = SAMPLE_RATE) -> Path:
    """Копия WAV без первых ``offset`` секунд — старт с середины файла.

    ``winsound.PlaySound`` не умеет seeking, поэтому для старта loop-региона с
    позиции, чуть ушедшей вперёд, режем PCM заранее (стандартный ``wave``).
    """
    import wave  # noqa: PLC0415 - стандартная библиотека рядом с записью

    source_path = Path(source)
    target = source_path.with_name(f"{source_path.stem}-off{int(round(offset * 1000))}ms.wav")
    with wave.open(str(source_path), "rb") as src:
        params = src.getparams()
        frame_bytes = src.getsampwidth() * src.getnchannels()
        skip_frames = max(0, int(round(float(offset) * src.getframerate())))
        frames = src.readframes(src.getnframes())
    with wave.open(str(target), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(frames[skip_frames * frame_bytes:])
    return target


class NullBackend:
    """Беззвучный бэкенд: запоминает, что играли, и ничего не проигрывает."""

    needs_audio = False

    def __init__(self) -> None:
        self.played: list[Path] = []
        self.offsets: list[float] = []
        self.stops = 0

    def play_file(self, path: Path, offset: float = 0.0) -> None:
        """Запомнить запущенный файл и позицию старта внутри него."""
        self.played.append(Path(path))
        self.offsets.append(float(offset))

    def stop(self) -> None:
        """Запомнить остановку."""
        self.stops += 1


class WinsoundBackend:
    """Windows: асинхронное воспроизведение WAV через ``winsound.PlaySound``."""

    needs_audio = True

    def play_file(self, path: Path, offset: float = 0.0) -> None:
        """Запустить WAV без ожидания конца (флаг SND_ASYNC).

        При ``offset > 0`` (loop-переход) PlaySound не умеет начинать с
        середины — режем файл и играем копию, чтобы звук совпал с позицией.
        """
        import winsound  # noqa: PLC0415 - есть только на Windows  # type: ignore[import-not-found]

        play_path = Path(path)
        if offset > 0:
            play_path = trim_wav(play_path, offset)
        winsound.PlaySound(
            str(play_path),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )

    def stop(self) -> None:
        """Остановить звук."""
        import winsound  # noqa: PLC0415 - есть только на Windows  # type: ignore[import-not-found]

        winsound.PlaySound(None, 0)


def default_backend() -> NullBackend | WinsoundBackend:
    """Звуковой бэкенд платформы; ``STEMSCRIBE_PLAYBACK=null`` — без звука."""
    if os.environ.get("STEMSCRIBE_PLAYBACK", "").lower() in {"null", "off", "none"}:
        return NullBackend()
    if sys.platform == "win32":  # pragma: no cover - Windows-only ветка
        return WinsoundBackend()
    return NullBackend()


# --- транспорт ----------------------------------------------------------------


class Player:
    """Транспорт: позиция, play/stop, loop с переходом на начало региона.

    Звук разбит на отрезки: сначала играется ``[позиция, конец_loop]``,
    затем при достижении конца региона — ``[начало_loop, конец_loop]`` с
    офсетом, соответствующим ушедшей вперёд позиции.  Синтез и запись WAV
    идут в фоновом потоке (``threading.Thread``, без Qt), а якорь позиции
    ставится только после фактического старта звука — поэтому плотная песня
    не морозит интерфейс и playhead не убегает от звука.  Готовые отрезки
    кэшируются по нотам, mute/solo, программам, ударным и региону.

    Позиция считается по переданным часам ``clock``, поэтому тесты подменяют
    их и не спят; :meth:`wait_for_render` ждёт фоновый рендер там, где он
    нужен тесту.
    """

    def __init__(
        self,
        backend: Any | None = None,
        *,
        sample_rate: int = SAMPLE_RATE,
        clock: Callable[[], float] | None = None,
        workdir: Path | str | None = None,
    ) -> None:
        self.backend = backend if backend is not None else default_backend()
        self.sample_rate = int(sample_rate)
        self._clock = clock or time.monotonic
        self._workdir: Path | None = Path(workdir) if workdir is not None else None
        self._notes: list[Any] = []
        self._notes_sig: tuple = ()
        self._duration = 0.0
        self._programs: dict[str, int] = {}
        self._drums: set[str] = set()
        self._muted: set[str] = set()
        self._solo: set[str] = set()
        self._loop_start: float | None = None
        self._loop_end: float | None = None
        self._loop_enabled = False
        self._position = 0.0
        self._playing = False
        self._anchor_clock = 0.0
        self._anchor_pos = 0.0
        self._pending = False
        self._generation = 0
        self._cache: dict[str, Path] = {}
        self._render_thread: threading.Thread | None = None
        self._lock = threading.RLock()

    # --- настройка -------------------------------------------------------

    @staticmethod
    def _notes_signature(notes: Sequence[Any]) -> tuple:
        """Устойчивая подпись нот для ключа кэша рендера."""
        return tuple(
            (
                str(getattr(note, "stem", "")),
                int(note.pitch),
                round(float(note.start), 6),
                round(float(note.end), 6),
                int(getattr(note, "velocity", 100)),
                bool(getattr(note, "hidden", False)),
            )
            for note in notes
        )

    def set_notes(
        self,
        notes: Sequence[Any],
        duration: float | None = None,
        *,
        programs: Mapping[str, int] | None = None,
        drums: Iterable[str] = (),
    ) -> None:
        """Задать ноты и параметры дорожек (программы, ударные)."""
        with self._lock:
            new_notes = list(notes)
            signature = self._notes_signature(new_notes)
            computed = max((float(note.end) for note in new_notes), default=0.0)
            new_duration = max(
                float(duration) if duration is not None else computed, computed, 0.001
            )
            new_programs = dict(programs or {})
            new_drums = set(drums)
            changed = (
                signature != self._notes_sig
                or new_programs != self._programs
                or new_drums != self._drums
            )
            if not changed and abs(new_duration - self._duration) < 1e-9:
                return
            self._notes = new_notes
            self._notes_sig = signature
            self._duration = new_duration
            self._position = min(self._position, self._duration)
            self._programs = new_programs
            self._drums = new_drums
            if changed:
                self._cache.clear()

    def set_programs(self, programs: Mapping[str, int]) -> None:
        """Сменить GM-программы дорожек; при игре — перезапуск с той же позиции."""
        with self._lock:
            new_programs = dict(programs)
            if new_programs == self._programs:
                return
            self._programs = new_programs
            self._cache.clear()
            if self._playing:
                self._restart_from(self.position())

    def set_muted(self, stems: Iterable[str]) -> None:
        """Дорожки, которые не звучат (mute); при игре — перезапуск с новой позиции."""
        with self._lock:
            new_muted = set(stems)
            if new_muted == self._muted:
                return
            self._muted = new_muted
            self._cache.clear()
            if self._playing:
                self._restart_from(self.position())

    def set_solo(self, stems: Iterable[str]) -> None:
        """Соло-дорожки: если непусто, звучат только они; при игре — перезапуск."""
        with self._lock:
            new_solo = set(stems)
            if new_solo == self._solo:
                return
            self._solo = new_solo
            self._cache.clear()
            if self._playing:
                self._restart_from(self.position())

    def set_loop(self, start: float | None, end: float | None, enabled: bool = True) -> None:
        """Регион повтора; невалидный регион (конец ≤ начала) выключает loop."""
        with self._lock:
            valid = start is not None and end is not None and float(end) > float(start) + 1e-9
            if valid:
                new_start = max(0.0, float(start))
                new_end = min(float(end), self._duration)
                new_enabled = bool(enabled) and new_end > new_start
            else:
                new_start = None
                new_end = None
                new_enabled = False
            if (
                new_start == self._loop_start
                and new_end == self._loop_end
                and new_enabled == self._loop_enabled
            ):
                return
            self._loop_start = new_start
            self._loop_end = new_end
            self._loop_enabled = new_enabled
            self._cache.clear()

    def loop(self) -> tuple[float, float, bool]:
        """Текущий регион loop: ``(начало, конец, включён)``."""
        return (
            self._loop_start if self._loop_start is not None else 0.0,
            self._loop_end if self._loop_end is not None else 0.0,
            self._loop_active(),
        )

    def _loop_active(self) -> bool:
        return (
            self._loop_enabled
            and self._loop_start is not None
            and self._loop_end is not None
            and self._loop_end > self._loop_start
        )

    # --- транспорт -------------------------------------------------------

    def position(self) -> float:
        """Текущая позиция в секундах (с учётом хода времени)."""
        with self._lock:
            if self._playing:
                self._advance(self._clock())
            return self._position

    def is_playing(self) -> bool:
        """Идёт ли воспроизведение (включая фоновый рендер первого отрезка)."""
        return self._playing

    def set_position(self, seconds: float) -> float:
        """Переставить playhead; при игре звук перезапускается с новой точки."""
        with self._lock:
            target = max(0.0, min(float(seconds), self._duration))
            self._position = target
            if self._playing:
                self._restart_from(target)
            return self._position

    def play(self, start: float | None = None) -> bool:
        """Начать (или перезапустить) с позиции ``start``; ``False`` без нот."""
        with self._lock:
            if start is not None:
                self._position = max(0.0, min(float(start), self._duration))
            if not self._notes:
                return False
            if self._position >= self._duration - 1e-6:
                at_loop = self._loop_active() and self._loop_start is not None
                self._position = self._loop_start if at_loop else 0.0
            self._restart_from(self._position)
            return True

    def _restart_from(self, position: float) -> None:
        """Остановить звук и запустить новый отрезок с ``position``."""
        with self._lock:
            self._generation += 1
            generation = self._generation
            self.backend.stop()
            self._position = position
            self._anchor_pos = position
            self._anchor_clock = self._clock()
            self._playing = True
            self._pending = False
            segment_end = self._play_end(position)
            self._request_audio(position, position, segment_end, "segment.wav",
                                offset=0.0, generation=generation)

    def _play_end(self, position: float) -> float:
        if self._loop_active() and self._loop_end is not None and position < self._loop_end:
            return self._loop_end
        return self._duration

    def _cache_key(self, start: float, end: float) -> str:
        """Ключ кэша: ноты + mute/solo + программы + ударные + регион."""
        payload = (
            self._notes_sig,
            tuple(sorted(self._muted)),
            tuple(sorted(self._solo)),
            tuple(sorted((str(k), int(v)) for k, v in self._programs.items())),
            tuple(sorted(self._drums)),
            round(float(start), 6),
            round(float(end), 6),
            self.sample_rate,
        )
        return hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()

    def _request_audio(
        self,
        anchor_pos: float,
        start: float,
        end: float,
        name: str,
        *,
        offset: float,
        generation: int,
    ) -> None:
        """Запустить звук отрезка ``[start, end)``, при промахе кэша — в потоке.

        Якорь позиции ставится после фактического старта звука (в
        :meth:`_play_and_anchor`), поэтому пока идёт синтез, playhead стоит
        на месте, а не убегает вперёд от ещё не сыгранного звука.
        """
        with self._lock:
            key = self._cache_key(start, end)
            cached = self._cache.get(key)
            if cached is not None and cached.is_file():
                self._play_and_anchor(cached, offset, anchor_pos, generation)
                return
            if not getattr(self.backend, "needs_audio", True):
                path = self._workdir_path() / name
                self._play_and_anchor(path, offset, anchor_pos, generation)
                return
            path = self._workdir_path() / f"{Path(name).stem}-{key[:12]}.wav"
            snapshot = (
                list(self._notes),
                set(self._muted),
                set(self._solo),
                dict(self._programs),
                set(self._drums),
                start,
                end,
            )
            self._pending = True
            thread = threading.Thread(
                target=self._render_worker,
                args=(key, path, snapshot, generation, anchor_pos, offset),
                daemon=True,
                name="stemscribe-render",
            )
            self._render_thread = thread
            thread.start()

    def _render_worker(
        self,
        key: str,
        path: Path,
        snapshot: tuple,
        generation: int,
        anchor_pos: float,
        offset: float,
    ) -> None:
        """Фон: синтезировать отрезок, записать WAV и (если актуально) запустить."""
        notes, muted, solo, programs, drums, start, end = snapshot
        try:
            pcm = synthesize(
                notes,
                start=start,
                end=end,
                muted=muted,
                solo=solo,
                programs=programs,
                drums=drums,
                sample_rate=self.sample_rate,
            )
            temp = path.with_name(f".{path.name}.{generation}.tmp")
            write_wav(temp, pcm, self.sample_rate)
            os.replace(temp, path)
        except BaseException:  # noqa: BLE001 - ошибка фонового рендера не должна ронять поток
            with self._lock:
                self._clear_render_thread()
                if generation == self._generation:
                    self._pending = False
                    self._playing = False
            return
        with self._lock:
            self._cache[key] = path
            self._clear_render_thread()
            if generation != self._generation:
                return
            self._play_and_anchor(path, offset, anchor_pos, generation)

    def _clear_render_thread(self) -> None:
        """Снять ссылку на текущий поток, если это он и есть."""
        if self._render_thread is threading.current_thread():
            self._render_thread = None

    def _play_and_anchor(
        self,
        path: Path,
        offset: float,
        anchor_pos: float,
        generation: int,
    ) -> None:
        """Запустить звук и только ПОСЛЕ старта привязать к нему позицию."""
        if generation != self._generation:
            return
        self._play_backend(path, offset)
        self._anchor_pos = anchor_pos
        self._anchor_clock = self._clock()
        self._position = anchor_pos
        self._pending = False

    def _play_backend(self, path: Path, offset: float) -> None:
        """Передать файл бэкенду; старые бэкенды без ``offset`` — через обрезку."""
        if offset > 0:
            try:
                self.backend.play_file(path, offset)
                return
            except TypeError:
                trimmed = trim_wav(path, offset)
                self.backend.play_file(trimmed)
                return
        self.backend.play_file(path)

    def wait_for_render(self, timeout: float = 5.0) -> bool:
        """Дождаться фонового рендера (тесты и закрытие окна); ``True`` — готово."""
        with self._lock:
            thread = self._render_thread
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            alive = self._render_thread is not None and self._render_thread.is_alive()
            return not alive and not self._pending

    def _workdir_path(self) -> Path:
        if self._workdir is None:
            self._workdir = Path(tempfile.mkdtemp(prefix="stemscribe-play-"))
        self._workdir.mkdir(parents=True, exist_ok=True)
        return self._workdir

    def stop(self) -> float:
        """Остановить воспроизведение, оставив playhead на текущем месте."""
        with self._lock:
            if self._playing:
                if not self._pending:
                    self._advance(self._clock())
                self._generation += 1
                self._playing = False
                self._pending = False
                self.backend.stop()
            return self._position

    def tick(self, now: float | None = None) -> float:
        """Продвинуть транспорт до ``now`` (по умолчанию — часы плеера)."""
        with self._lock:
            if self._playing:
                self._advance(self._clock() if now is None else float(now))
            return self._position

    def _advance(self, now: float) -> None:
        if self._pending:
            self._position = self._anchor_pos
            return
        elapsed = max(0.0, float(now) - self._anchor_clock)
        position = self._anchor_pos + elapsed
        if self._loop_active() and self._loop_start is not None and self._loop_end is not None:
            loop_start, loop_end = self._loop_start, self._loop_end
            if self._anchor_pos < loop_end and position >= loop_end:
                length = loop_end - loop_start
                wrapped = loop_start + (position - loop_start) % length
                self._generation += 1
                generation = self._generation
                self._position = wrapped
                self._anchor_pos = wrapped
                self._anchor_clock = float(now)
                self._request_audio(
                    wrapped, loop_start, loop_end, "loop.wav",
                    offset=wrapped - loop_start, generation=generation,
                )
                return
            self._position = min(position, loop_end) if self._anchor_pos < loop_end else position
            if self._position >= self._duration:
                self._finish()
            return
        if position >= self._duration:
            self._position = self._duration
            self._finish()
            return
        self._position = position

    def _finish(self) -> None:
        self._position = self._duration
        self._playing = False
        self._pending = False
        self._anchor_pos = self._position
        self._anchor_clock = self._clock()
        self.backend.stop()

    def cleanup(self) -> None:
        """Удалить временные WAV-файлы проигрывания."""
        with self._lock:
            self._generation += 1
            self._pending = False
            self._playing = False
            thread = self._render_thread
            self._render_thread = None
        if thread is not None and thread.is_alive():
            thread.join(1.0)
        if self._workdir is not None and self._workdir.exists():
            shutil.rmtree(self._workdir, ignore_errors=True)
        self._workdir = None
        self._cache.clear()


__all__ = [
    "DRUM_STEMS",
    "GM_NAMES",
    "SAMPLE_RATE",
    "TIMBRES",
    "NullBackend",
    "Player",
    "Timbre",
    "WinsoundBackend",
    "active_notes",
    "default_backend",
    "is_drum_stem",
    "program_family",
    "program_name",
    "render_note_array",
    "synthesize",
    "timbre_for",
    "trim_wav",
    "write_wav",
]
