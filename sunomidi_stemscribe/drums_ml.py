"""Барабаны обученной моделью ADTOF вместо ручных правил.

Почему так: классификатор :mod:`sunomidi_stemscribe.drums` строит класс удара по долям
энергии в четырёх полосах, и на стемах Suno это не работает — полосы бочки и
низкого снейра перекрываются, а примесь тарелок на каждом ударе поднимает центр
спектра. Измерено на треке 3:14: правила дали 0 бочек и 0 снейров там, где на
слух их 140 и 117; ADTOF на том же стеме попал в 4 из 4 бочек и 2 из 2 снейров
размеченного владельцем такта.

Модель — ADTOF (Zehren et al., 2021), порт на PyTorch ``xavriley/ADTOF-pytorch``.
Ставится отдельно и необязательно: ``pip install --no-deps -e <путь>``; остальные
зависимости (``torch``, ``librosa``, ``pretty_midi``) у пайплайна уже есть.
Если пакета нет, пайплайн откатывается на классификатор и говорит об этом.

Классы модель выдаёт сама: 35/36 бочка, 38 снейр, 42/44 хэты, 45–48 томы,
49–51 тарелки. Ничего не переназначается — смысл в том, чтобы сохранить
различие бочки, снейра, тома и тарелки, которого ручные правила не давали.
"""
from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import Settings
from .drums import _attack_peak, _load_audio
from .errors import TranscriptionError
from .transcription import NoteEvent, ProgressCallback
from .velocity import velocity_from_percentiles

#: Порог пик-пика по умолчанию: значения из README модели, по одному на класс.
DEFAULT_THRESHOLDS = "0.22,0.24,0.32,0.22,0.30"

#: Что возвращает модель: (время удара, нота GM).
MlEvent = tuple[float, int]
Predictor = Callable[[Path, str], Sequence[MlEvent]]


def adtof_available() -> bool:
    """Есть ли в окружении пакет ADTOF-pytorch."""
    try:
        import adtof_pytorch  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001 - нет пакета и битая установка равнозначны
        return False
    return True


def parse_thresholds(value: str | float) -> Sequence[float] | float:
    """Разобрать ``--thresholds`` в список порогов или одно число."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = [chunk.strip() for chunk in str(value).split(",") if chunk.strip()]
    if not parts:
        parts = [chunk.strip() for chunk in DEFAULT_THRESHOLDS.split(",")]
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise TranscriptionError(
            f"не разобрать пороги ADTOF: {value!r}",
            hint=f"ожидается список вида {DEFAULT_THRESHOLDS}",
        ) from exc
    return numbers


def build_predictor(thresholds: str | float, fps: int = 100) -> Predictor:
    """Загрузить модель один раз и вернуть ``(путь, устройство) -> события``.

    Импорт внутри функции: пакет тянет torch, а ``sunomidi_stemscribe --help`` должен
    стартовать и без него.
    """
    resolved = parse_thresholds(thresholds)

    def run(path: Path, device: str) -> Sequence[MlEvent]:
        try:
            import torch  # noqa: PLC0415

            from adtof_pytorch import (  # noqa: PLC0415
                LABELS_5,
                PeakPicker,
                calculate_n_bins,
                create_frame_rnn_model,
                get_default_weights_path,
                load_audio_for_model,
                load_pytorch_weights,
            )
        except ImportError as exc:
            raise TranscriptionError(
                "ADTOF не установлен: барабаны не транскрибируются моделью",
                hint="поставьте ADTOF-pytorch: pip install --no-deps -e <путь к репозиторию>",
            ) from exc

        model = create_frame_rnn_model(calculate_n_bins())
        model.eval()
        weights = get_default_weights_path()
        if weights:
            model = load_pytorch_weights(model, str(weights), strict=False)
        model.to(device)

        with contextlib.redirect_stdout(sys.stderr):
            audio = load_audio_for_model(str(path)).to(device)
            with torch.no_grad():
                activations = model(audio).cpu().numpy()
            picked = PeakPicker(thresholds=resolved, fps=fps).pick(
                activations, labels=LABELS_5
            )[0]

        events: list[MlEvent] = []
        for label, times in picked.items():
            for when in times:
                events.append((float(when), int(label)))
        events.sort()
        return events

    return run


def transcribe_drums_ml(
    stem_file: Path,
    settings: Settings,
    *,
    stem_name: str = "drums",
    progress: ProgressCallback | None = None,
    predictor: Predictor | None = None,
) -> list[NoteEvent]:
    """ADTOF по барабанному стему: ноты GM, velocity из амплитуды атаки.

    ``predictor`` подменяет вызов сети готовыми событиями — так проверяются
    сдвиг по времени, калибровка velocity и пустой ответ без загрузки torch.
    """
    drums = settings.drums
    if progress is not None:
        progress(f"барабаны: ADTOF по {stem_file.name}")
    run = predictor or build_predictor(drums.adtof_thresholds, drums.adtof_fps)
    try:
        raw = list(run(stem_file, drums.adtof_device))
    except TranscriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - torch и librosa поднимают разные типы
        raise TranscriptionError(
            f"ADTOF не смог прочитать {stem_file.name}: {_first_line(exc)}",
            hint="стем должен читаться как wav: пересоберите его командой sunomidi_stemscribe stems",
        ) from exc
    if not raw:
        if progress is not None:
            progress("барабаны: ADTOF ударов не нашёл, дорожка будет пустой")
        return []

    samples, sample_rate = _load_audio(stem_file)
    shift = drums.adtof_shift_s
    length = drums.adtof_note_s
    notes: list[NoteEvent] = []
    for when, pitch in raw:
        start = max(0.0, float(when) + shift)
        peak = _attack_peak(samples, sample_rate, start, drums.peak_window_s)
        notes.append(
            NoteEvent(
                pitch=int(pitch),
                start=start,
                end=start + length,
                velocity=0,
                confidence=1.0,
                stem=stem_name,
                amplitude=peak,
            )
        )

    notes.sort(key=lambda note: (round(note.start, 6), note.pitch))
    velocities = velocity_from_percentiles(
        [note.amplitude for note in notes], settings.velocity
    )
    for note, velocity in zip(notes, velocities, strict=True):
        note.velocity = velocity

    if progress is not None:
        counts: dict[int, int] = {}
        for note in notes:
            counts[note.pitch] = counts.get(note.pitch, 0) + 1
        summary = ", ".join(f"{pitch}:{count}" for pitch, count in sorted(counts.items()))
        progress(f"барабаны: ADTOF дал {len(notes)} ударов ({summary})")
    return notes


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0] if text else exc.__class__.__name__
