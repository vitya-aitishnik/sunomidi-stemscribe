"""Разбор куска: что записано в MIDI и что реально звучит в это время.

    python tools/region_report.py 6.5 8.5

Печатает ноты из всех дорожек в окне и, по стему, сильнейшие хроматические
классы каждые 100 мс — чтобы увидеть, откуда взялись спорные ноты.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

MIDI_DIR = Path("out_t5_key/track5/midi")
STEM = Path("out_t5_key/track5/stems/htdemucs_6s/guitar.wav")
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def main() -> int:
    start = float(sys.argv[1]) if len(sys.argv) > 1 else 6.5
    end = float(sys.argv[2]) if len(sys.argv) > 2 else 8.5

    rows = []
    for path in sorted(MIDI_DIR.glob("*.mid")):
        if path.name == "track5.mid":
            continue
        midi = pretty_midi.PrettyMIDI(str(path))
        for inst in midi.instruments:
            for note in inst.notes:
                if start <= note.start <= end:
                    rows.append({
                        "t": round(note.start, 2),
                        "stem": path.stem,
                        "note": pretty_midi.note_number_to_name(note.pitch),
                        "midi": note.pitch,
                        "ms": round((note.end - note.start) * 1000),
                        "vel": note.velocity,
                    })
    rows.sort(key=lambda row: (row["t"], row["stem"]))

    data, sr = sf.read(str(STEM), always_2d=True)
    mono = data.mean(axis=1)
    first, last = int(start * sr), int(end * sr)
    chroma = librosa.feature.chroma_cqt(y=mono[first:last], sr=sr, hop_length=512)
    times = librosa.times_like(chroma[0], sr=sr, hop_length=512) + start

    frames = []
    for index in range(chroma.shape[1]):
        column = chroma[:, index]
        top = np.argsort(-column)[:3]
        frames.append({
            "t": round(float(times[index]), 2),
            "top": [(NAMES[i], round(float(column[i]), 2)) for i in top if column[i] > 0.25],
        })

    print(json.dumps({"window": [start, end], "notes": rows}, ensure_ascii=False, indent=1))
    print(json.dumps({"chroma_frames": frames[::5]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
