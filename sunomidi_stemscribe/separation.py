"""Stage 1 — source separation (M1).

The mix is split into drums / bass / other / vocals with demucs and the drum
stem is optionally split further into kick / snare / toms / hi-hat / cymbals,
because a single "drums" MIDI track turns into mush.

The real work happens in :func:`separate`, which drives ``demucs.api.Separator``
and keys its result on the sha256 of the input file plus the model name, so a
second run of the same song returns the cached wav files instead of burning CPU
again.

Nothing here imports torch or demucs at module level: the import happens
inside :func:`_load_demucs` so the package stays importable on a bare Python.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Final

from .config import DEFAULT_STEMS, DRUM_STEMS, SUPPORTED_EXTENSIONS, Settings, slugify
from .errors import (
    NotImplementedStep,
    SeparationError,
    SeparationOutOfMemory,
    UsageError,
)

#: Checkpoints this stage can drive; all three ship with demucs 4.1.0.
SUPPORTED_MODELS: Final[tuple[str, ...]] = ("htdemucs", "htdemucs_ft", "htdemucs_6s")

#: Stems of the 6-source model on top of :data:`~sunomidi_stemscribe.config.DEFAULT_STEMS`.
EXTRA_6S_STEMS: Final[tuple[str, ...]] = ("guitar", "piano")

#: Name of the cache manifest written next to the wav files.
MANIFEST_NAME: Final[str] = "manifest.json"

#: Backing track: every stem except vocals summed back together (PLAN.md,
#: section "Выход") — the owner sings over it, so it is a product output, not an
#: intermediate.
INSTRUMENTAL_NAME: Final[str] = "instrumental.wav"
INSTRUMENTAL_STEM: Final[str] = "instrumental"

#: Message-only progress callback, the convention used by the other stages.
ProgressCallback = Callable[[str], None]
#: ``(percent, message)`` callback, as required from demucs-grade stages.
StageProgress = Callable[[float, str], None]

_HASH_CHUNK: Final[int] = 1 << 20

#: Cached answer of :func:`_available_devices`; ``None`` until first probe.
_DEVICE_CACHE: frozenset[str] | None = None

_OOM_MARKERS: Final[tuple[str, ...]] = (
    "out of memory",
    "not enough memory",
    "cannot allocate memory",
    "defaultcpuallocator",
    "std::bad_alloc",
)

_OOM_HINT: Final[str] = (
    "не хватает памяти: уменьшите фрагмент, например --segment 5 "
    "(меньше пик RAM, дольше счёт), либо закройте другие программы"
)


@dataclass(slots=True)
class Stem:
    """One separated audio source."""

    name: str
    #: written wav file; ``None`` while the stage is a stub.
    path: Path | None = None
    sample_rate: int = 44_100
    #: separation quality in dB if the model reports it, else ``None``.
    sdr: float | None = None


@dataclass(slots=True)
class SeparationResult:
    """Outcome of the separation stage for one song."""

    song: Path
    stems: list[Stem] = field(default_factory=list)
    #: whether the result came from the on-disk cache instead of the model.
    cached: bool = False
    #: checkpoint that produced the stems.
    model: str = ""
    #: folder holding the wav files.
    stems_dir: Path | None = None
    #: ``vocals``-removed mix (``instrumental.wav``), written by the same run.
    instrumental: Path | None = None

    def by_name(self, name: str) -> Stem:
        """Return the stem called ``name`` or raise :class:`KeyError`."""
        for stem in self.stems:
            if stem.name == name:
                return stem
        raise KeyError(name)

    def names(self) -> list[str]:
        """Names of all stems, in model order."""
        return [stem.name for stem in self.stems]


# --- public API ---------------------------------------------------------------


def separate(
    input_path: Path | str,
    out_dir: Path | str,
    model: str = "htdemucs",
    device: str = "auto",
    jobs: int = 1,
    force: bool = False,
    progress: StageProgress | None = None,
    segment: int | None = None,
) -> Path:
    """Split ``input_path`` into stems and return the folder holding them.

    The wav files land in ``<out_dir>/<song>/stems/<model>/`` and are keyed on
    the sha256 of the input file: when that folder already holds a manifest for
    the same hash and model, nothing is recomputed unless ``force`` is set.

    Parameters
    ----------
    input_path:
        ``.mp3`` or ``.wav`` mix to separate.
    out_dir:
        Root output folder; one sub-folder per song is created inside.
    model:
        One of :data:`SUPPORTED_MODELS`.
    device:
        ``auto`` picks CUDA when it is available and CPU otherwise; an explicit
        ``cpu`` / ``cuda`` / ``mps`` must actually be usable.
    jobs:
        Worker threads for demucs (``1`` keeps demucs single-threaded).
    force:
        Ignore an existing cache entry and run the model again.
    progress:
        Optional ``callback(percent, message)``, called with ``0..100``.
    segment:
        Chunk length in seconds (demucs default when ``None``); lowering it is
        the fix for an out-of-memory error.
    """
    return _separate(
        input_path,
        out_dir,
        model=model,
        device=device,
        jobs=jobs,
        force=force,
        progress=progress,
        segment=segment,
    ).stems_dir


def separate_stems(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> SeparationResult:
    """Split ``song`` into the base stems with demucs.

    Thin wrapper around :func:`separate` that applies :class:`Settings` and
    returns a :class:`SeparationResult` the pipeline can pass on to the
    transcription stage.
    """
    def relay(percent: float, message: str) -> None:
        if progress is not None:
            progress(f"{message} [{percent:.0f}%]")

    outcome = _separate(
        song,
        settings.out_dir,
        model=settings.models.separator,
        device=settings.device,
        jobs=settings.jobs,
        force=settings.force,
        progress=relay,
        segment=settings.segment,
    )
    stems = [
        Stem(
            name=name,
            path=outcome.stems_dir / f"{name}.wav",
            sample_rate=outcome.samplerate,
        )
        for name in outcome.stems
    ]
    return SeparationResult(
        song=Path(song),
        stems=stems,
        cached=outcome.cached,
        model=outcome.model,
        stems_dir=outcome.stems_dir,
        instrumental=outcome.instrumental,
    )


def separate_drums(
    drums: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[Stem]:
    """Split the drum stem into :data:`~sunomidi_stemscribe.config.DRUM_STEMS`.

    Not implemented on purpose: no licence-clean drum separator exists for this
    project (LarsNet is CC BY-NC without a code licence, drumsep has no hi-hat —
    docs/model-notes.md §6).  M3 classifies the whole stem instead
    (:mod:`sunomidi_stemscribe.drums`), and this hook stays for a classifier trained on
    StemGMD.  :attr:`~sunomidi_stemscribe.config.Settings.split_drums` is therefore off
    by default, and the pipeline treats this as an optional improvement rather
    than a failure.
    """
    raise NotImplementedStep("drum separation", "M6+")


def drum_stem_names() -> tuple[str, ...]:
    """Return the drum pieces this stage will produce once implemented."""
    return DRUM_STEMS


# --- devices, hashing, cache --------------------------------------------------


def _available_devices() -> frozenset[str]:
    """Devices torch can actually use; imports torch lazily and caches."""
    global _DEVICE_CACHE
    if _DEVICE_CACHE is None:
        try:
            import torch
        except ImportError:  # pragma: no cover - torch is a hard dependency of M1
            _DEVICE_CACHE = frozenset({"cpu"})
        else:
            # Потоки — по умолчанию все ядра (владелец предпочитает качество скорости;
            # на коленях ограничивается через STEMSCRIBE_THREADS=2).
            threads = int(os.environ.get("STEMSCRIBE_THREADS", str(os.cpu_count() or 2)))
            if threads > 0:
                torch.set_num_threads(threads)
            found = {"cpu"}
            if torch.cuda.is_available():
                found.add("cuda")
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                found.add("mps")
            _DEVICE_CACHE = frozenset(found)
    return _DEVICE_CACHE


def resolve_device(device: str = "auto") -> str:
    """Turn ``auto`` into a real torch device and validate explicit ones.

    ``auto`` prefers CUDA, then Apple MPS, then CPU.  An explicit ``cuda`` or
    ``mps`` that the machine does not offer is an error rather than a silent
    downgrade: a user who asked for the GPU should not wait for a slow CPU run.
    """
    if device == "auto":
        for candidate in ("cuda", "mps", "cpu"):
            if candidate in _available_devices():
                return candidate
        return "cpu"
    available = _available_devices()
    if device in available or device == "cpu":
        return device
    raise UsageError(
        f"устройство {device} недоступно: torch видит только "
        f"{', '.join(sorted(available))}; укажите --device cpu"
    )


def file_sha256(path: Path | str) -> str:
    """Return the hex sha256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def stems_dir_for(input_path: Path | str, out_dir: Path | str, model: str) -> Path:
    """Folder that holds the stems of ``input_path`` for ``model``."""
    return Path(out_dir).expanduser() / slugify(Path(input_path).stem) / "stems" / model


# --- internals ----------------------------------------------------------------


@dataclass(slots=True)
class _Outcome:
    """Internal result of :func:`_separate`, cached flag included."""

    stems_dir: Path
    stems: tuple[str, ...]
    samplerate: int
    model: str
    cached: bool
    instrumental: Path | None = None


def _validated_input(input_path: Path | str) -> Path:
    """Raise :class:`UsageError` unless ``input_path`` is a usable mix file."""
    path = Path(input_path).expanduser()
    if not path.exists():
        raise UsageError(f"файл не найден: {path}")
    if not path.is_file():
        raise UsageError(f"это не файл: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UsageError(
            f"формат {path.suffix or '(без расширения)'} не поддерживается, нужно: {supported}"
        )
    if path.stat().st_size == 0:
        raise UsageError(f"файл пуст: {path}")
    return path


def _checked_model(model: str) -> str:
    """Raise :class:`UsageError` for a checkpoint this stage cannot drive."""
    if model not in SUPPORTED_MODELS:
        supported = ", ".join(SUPPORTED_MODELS)
        raise UsageError(f"модель {model!r} не поддерживается, доступны: {supported}")
    return model


def _separate(
    input_path: Path | str,
    out_dir: Path | str,
    *,
    model: str = "htdemucs",
    device: str = "auto",
    jobs: int = 1,
    force: bool = False,
    progress: StageProgress | None = None,
    segment: int | None = None,
) -> _Outcome:
    """Implementation of :func:`separate` that also reports the cache flag."""
    song = _validated_input(input_path)
    model = _checked_model(model)
    if jobs < 1:
        raise UsageError(f"число задач должно быть >= 1, получено {jobs}")

    stems_dir = stems_dir_for(song, out_dir, model)
    digest = file_sha256(song)
    _emit(progress, 0.0, f"кэш {stems_dir.name}/{song.name}: sha256 {digest[:12]}")

    if not force:
        cached = _read_cache(stems_dir, digest=digest, model=model)
        if cached is not None:
            _emit(progress, 100.0, "стемы уже есть в кэше, разделение не нужно")
            return cached

    resolved = resolve_device(device)
    _emit(progress, 0.0, f"модель {model}, устройство {resolved}")

    api = _load_demucs()
    stems_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sources, samplerate = _run_model(
        api, song, model=model, device=resolved, jobs=jobs, segment=segment, progress=progress
    )
    saved, instrumental = _save_sources(
        api, sources, stems_dir, samplerate, model=model, device=resolved,
        digest=digest, song=song, elapsed=time.perf_counter() - started,
    )
    _emit(progress, 100.0, f"готово: {len(saved)} стемов в {stems_dir}")
    return _Outcome(
        stems_dir=stems_dir,
        stems=tuple(saved),
        samplerate=samplerate,
        model=model,
        cached=False,
        instrumental=instrumental,
    )


def _emit(progress: StageProgress | None, percent: float, message: str) -> str:
    """Call ``progress`` if any and return ``message`` (keeps call sites short)."""
    if progress is not None:
        progress(percent, message)
    return message


def _load_demucs() -> ModuleType:
    """Import ``demucs.api`` and translate a missing install into an error."""
    try:
        import demucs.api  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - demucs is installed in M1 env
        raise SeparationError(
            "demucs не установлен: разделение на стемы невозможно",
            hint="установите зависимости: pip install -e .[separation]",
        ) from exc
    return demucs.api


def _run_model(
    api: ModuleType,
    song: Path,
    *,
    model: str,
    device: str,
    jobs: int,
    segment: int | None,
    progress: StageProgress | None,
) -> tuple[dict[str, Any], int]:
    """Load the checkpoint, separate ``song`` and return stems plus samplerate."""
    reporter = _ProgressReporter(progress, model)
    try:
        separator = api.Separator(
            model=model,
            device=device,
            jobs=jobs if jobs > 1 else 0,
            segment=segment,
            callback=reporter,
        )
    except api.LoadModelError as exc:
        raise SeparationError(
            f"не удалось загрузить модель {model}: {exc}",
            hint="веса скачиваются с HuggingFace при первом запуске; "
                 "проверьте сеть и место в кэше HF_HOME",
        ) from exc
    except Exception as exc:  # noqa: BLE001 - library raises bare Exception too
        raise _translate_error(exc, model=model) from exc

    try:
        _, sources = separator.separate_audio_file(song)
    except FileNotFoundError as exc:
        raise UsageError(f"файл не найден: {song}") from exc
    except Exception as exc:  # noqa: BLE001 - see _translate_error
        raise _translate_error(exc, model=model) from exc
    finally:
        reporter.done()
    return dict(sources), int(separator.samplerate)


def _translate_error(exc: BaseException, *, model: str) -> Exception:
    """Map a demucs/torch failure onto the sunomidi_stemscribe error hierarchy."""
    text = str(exc)
    label = type(exc).__name__
    if label == "OutOfMemoryError" or any(marker in text.lower() for marker in _OOM_MARKERS):
        return SeparationOutOfMemory(
            f"при разделении модели {model} закончилась память ({text.splitlines()[0][:200]})",
            hint=_OOM_HINT,
        )
    if label == "LoadAudioError":
        return SeparationError(
            f"не удалось прочитать аудио {model}: проверьте, что файл целый и ffmpeg доступен",
            hint="поддерживаются .mp3 и .wav; битый или зашифрованный файл нужно перекодировать",
        )
    return SeparationError(f"сбой разделения ({label}): {text.splitlines()[0][:300]}")


def _save_sources(
    api: ModuleType,
    sources: dict[str, Any],
    stems_dir: Path,
    samplerate: int,
    *,
    model: str,
    device: str,
    digest: str,
    song: Path,
    elapsed: float,
) -> tuple[list[str], Path | None]:
    """Write one 16-bit wav per stem plus the vocals-free mix, and the manifest."""
    entries: list[dict[str, Any]] = []
    names: list[str] = []
    for name, source in sources.items():
        path = stems_dir / f"{name}.wav"
        api.save_audio(source, str(path), samplerate=samplerate)
        names.append(name)
        entries.append({"name": name, "file": path.name, "bytes": path.stat().st_size})
    instrumental = _save_instrumental(api, sources, stems_dir, samplerate)
    _write_manifest(
        stems_dir,
        {
            "app": "sunomidi_stemscribe",
            "input": {"name": song.name, "sha256": digest, "bytes": song.stat().st_size},
            "model": model,
            "device": device,
            "samplerate": samplerate,
            "elapsed_s": round(elapsed, 2),
            "stems": entries,
            "instrumental": (
                None
                if instrumental is None
                else {"file": instrumental.name, "bytes": instrumental.stat().st_size}
            ),
        },
    )
    return names, instrumental


def _save_instrumental(
    api: ModuleType,
    sources: dict[str, Any],
    stems_dir: Path,
    samplerate: int,
) -> Path | None:
    """Sum every stem except ``vocals`` into ``instrumental.wav`` (PLAN.md).

    The backing track the owner sings over.  ``save_audio`` rescales it when the
    sum peaks above full scale, so no clipping is introduced.
    """
    if "vocals" not in sources or len(sources) < 2:
        return None
    mix = sum(value for name, value in sources.items() if name != "vocals")
    path = stems_dir / INSTRUMENTAL_NAME
    api.save_audio(mix, str(path), samplerate=samplerate)
    return path


def _write_manifest(stems_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the cache manifest through a temporary file so a crash cannot
    leave a half-written manifest behind."""
    path = stems_dir / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _read_cache(stems_dir: Path, *, digest: str, model: str) -> _Outcome | None:
    """Return the cached outcome when it is complete, else ``None``."""
    manifest_path = stems_dir / MANIFEST_NAME
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("model") != model:
        return None
    if (payload.get("input") or {}).get("sha256") != digest:
        return None
    stems = payload.get("stems") or []
    if not stems:
        return None
    for entry in stems:
        if not _entry_exists(stems_dir, entry):
            return None
    instrumental = None
    recorded = payload.get("instrumental")
    if recorded:
        if not _entry_exists(stems_dir, recorded):
            return None
        instrumental = stems_dir / str(recorded["file"])
    return _Outcome(
        stems_dir=stems_dir,
        stems=tuple(str(entry["name"]) for entry in stems),
        samplerate=int(payload.get("samplerate", 44_100)),
        model=model,
        cached=True,
        instrumental=instrumental,
    )


def _entry_exists(stems_dir: Path, entry: dict[str, Any]) -> bool:
    """Whether a manifest entry describes a file of the recorded size."""
    path = stems_dir / str(entry.get("file", ""))
    return path.is_file() and path.stat().st_size == int(entry.get("bytes", -1))


def model_stems(model: str) -> tuple[str, ...]:
    """Stems ``model`` produces, in demucs order."""
    _checked_model(model)
    if model == "htdemucs_6s":
        return DEFAULT_STEMS + EXTRA_6S_STEMS
    return DEFAULT_STEMS


class _ProgressReporter:
    """Translate demucs chunk callbacks into ``(percent, message)`` calls.

    demucs reports ``segment_offset`` / ``audio_length`` in frames for every
    chunk and ``model_idx_in_bag`` for every sub-model; the percentage is the
    completed part of the whole bag so a 4-model ``htdemucs_ft`` run still ends
    at 100.
    """

    def __init__(self, progress: StageProgress | None, model: str) -> None:
        self._progress = progress
        self._model = model
        self._last = -1.0

    def __call__(self, info: dict[str, Any]) -> None:
        try:
            length = float(info.get("audio_length") or 0.0)
            models = max(int(info.get("models") or 1), 1)
            model_idx = int(info.get("model_idx_in_bag") or 0)
            offset = float(info.get("segment_offset") or 0.0)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return
        if length <= 0 or self._progress is None:
            return
        fraction = min(max(offset / length, 0.0), 1.0)
        percent = 100.0 * (model_idx + fraction) / models
        if percent < self._last or percent - self._last < 1.0:
            return
        self._last = percent
        where = f"модель {model_idx + 1}/{models}" if models > 1 else self._model
        self._progress(round(percent, 1), f"разделение: {where}")

    def done(self) -> None:
        """Emit 100% once the model finished, even if no chunk callback fired."""
        if self._progress is not None and self._last < 100.0:
            self._last = 100.0
            self._progress(100.0, "разделение завершено")
