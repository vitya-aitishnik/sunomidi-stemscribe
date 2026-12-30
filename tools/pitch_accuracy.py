"""Верна ли высота у нот гитары: сверка с настоящей высотой в аудио.

Берём каждую ноту, окно 60 мс от атаки, ищем сильнейший пик в полосе
фундаменталей (70–1200 Гц), переводим в MIDI и сравниваем с тем, что записано
в файле. Отдельно считаем октавные ошибки (ровно ±12) — они самые частые.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

STEM = Path("out_t5_key/track5/stems/htdemucs_6s/guitar.wav")
MIDI = Path("out_t5_key/track5/midi/guitar.mid")
WINDOW_S = 0.06
FMIN, FMAX = 70.0, 1200.0


def peak_pitch(mono: np.ndarray, sr: int, start: float) -> float | None:
    first = int(start * sr)
    last = first + int(WINDOW_S * sr)
    segment = mono[first:last]
    if segment.size < 256:
        return None
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(segment.size)))
    freqs = np.fft.rfftfreq(segment.size, d=1.0 / sr)
    mask = (freqs >= FMIN) & (freqs <= FMAX)
    if not mask.any():
        return None
    index = int(np.argmax(np.where(mask, spectrum, 0.0)))
    return float(librosa.hz_to_midi(freqs[index]))


def main() -> int:
    data, sr = sf.read(str(STEM), always_2d=True)
    mono = data.mean(axis=1)
    midi = pretty_midi.PrettyMIDI(str(MIDI))
    notes = [n for inst in midi.instruments for n in inst.notes]

    exact = near = octave = off = unknown = 0
    worst = []
    for note in notes:
        found = peak_pitch(mono, sr, note.start)
        if found is None:
            unknown += 1
            continue
        delta = found - note.pitch
        if abs(delta) < 0.6:
            exact += 1
        elif abs(delta) < 1.6:
            near += 1
        elif abs(abs(delta) - 12.0) < 0.6:
            octave += 1
            worst.append({"t": round(note.start, 2), "midi": note.pitch, "audio": round(found, 1)})
        else:
            off += 1
            worst.append({"t": round(note.start, 2), "midi": note.pitch, "audio": round(found, 1)})

    total = max(len(notes) - unknown, 1)
    print(json.dumps({
        "notes": len(notes),
        "unknown": unknown,
        "exact": exact,
        "near_semitone": near,
        "octave_error": octave,
        "other_off": off,
        "exact_share": round(exact / total, 3),
        "within_semitone_share": round((exact + near) / total, 3),
        "examples_off": worst[:10],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
