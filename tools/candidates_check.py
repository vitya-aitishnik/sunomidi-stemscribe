"""Проверка кандидатного прохода на готовом стеме: сколько нот и сколько атак."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from sunomidi_stemscribe.candidates import candidate_notes
from sunomidi_stemscribe.config import Settings

STEM = Path("out_t5/track5/stems/htdemucs_ft/other.wav")
MIDI = [
    Path("out_t5/track5/midi/other.chords.mid"),
    Path("out_t5/track5/midi/other.lead.mid"),
    Path("out_t5/track5/midi/other.pad.mid"),
]
HOP = 256
TOL = 0.05


def onsets_of(path: Path) -> np.ndarray:
    data, rate = sf.read(str(path), always_2d=True)
    env = librosa.onset.onset_strength(y=data.mean(axis=1), sr=rate, hop_length=HOP)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=rate, hop_length=HOP)
    return np.array(librosa.frames_to_time(frames, sr=rate, hop_length=HOP))


def missed(ref: np.ndarray, starts: np.ndarray) -> int:
    if starts.size == 0:
        return int(ref.size)
    return int((np.abs(ref[:, None] - starts[None, :]).min(axis=1) > TOL).sum())


def main() -> int:
    ref = onsets_of(STEM)
    delivered_starts = []
    for path in MIDI:
        pm = pretty_midi.PrettyMIDI(str(path))
        delivered_starts.extend(n.start for inst in pm.instruments for n in inst.notes)
    delivered = np.array(delivered_starts)

    settings = Settings.from_cli(candidates=True)
    rows = []
    for min_len in (0.10, 0.20, 0.30, 0.45):
        tuned = dataclasses.replace(
            settings,
            candidates=dataclasses.replace(settings.candidates, support_min_len_s=min_len),
        )
        notes = candidate_notes(STEM, tuned, stem_name="other")
        starts = np.array(sorted({round(n.start, 3) for n in notes}))
        rows.append({
            "support_min_len_s": min_len,
            "notes": len(notes),
            "onset_groups": int(starts.size),
            "missed": missed(ref, starts),
            "unsupported_kept": sum(1 for n in notes if n.flags),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    print(json.dumps({
        "audio_attacks": int(ref.size),
        "delivered_notes": int(delivered.size),
        "delivered_missed": missed(ref, delivered),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
