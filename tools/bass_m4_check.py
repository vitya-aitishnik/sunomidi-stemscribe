"""Где теряется бас: модель → правила M4 (монофония) → доставленный MIDI.

Считает пропущенные аудио-атаки на каждом шаге и причины отбраковки.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.melodic import (
    drop_short_notes,
    enforce_monophony,
    flag_register,
    merge_fragments,
    predict_notes,
    sort_notes,
)

STEM = Path("out_t5/track5/stems/htdemucs_ft/bass.wav")
MIDI = Path("out_t5/track5/midi/bass.mid")
HOP = 0.010
TOL = 0.050


def uniq(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def missed(ref, starts, tol=TOL):
    if starts.size == 0:
        return int(ref.size)
    return int((np.abs(ref[:, None] - starts[None, :]).min(axis=1) > tol).sum())


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    settings = Settings()
    model = predict_notes(STEM, settings.melodic, stem="bass")
    steps: list[tuple[str, list]] = [("модель", list(model))]
    stage1 = drop_short_notes(list(model), settings.melodic.min_note_s)
    steps.append(("после drop_short", [n for n in stage1 if not n.rejected]))
    stage2 = flag_register(stage1, "bass", settings.melodic)
    steps.append(("после регистра", [n for n in stage2 if not n.rejected]))
    stage3 = enforce_monophony(stage2, settings.melodic)
    steps.append(("после монофонии", [n for n in stage3 if not n.rejected]))
    stage4 = merge_fragments(sort_notes(stage3), settings.melodic)
    steps.append(("после склейки фрагментов", [n for n in stage4 if not n.rejected]))

    reasons = collections.Counter(n.reject_reason for n in stage4 if n.rejected)

    pm = pretty_midi.PrettyMIDI(str(MIDI))
    delivered = [n.start for inst in pm.instruments for n in inst.notes]
    steps.append(("доставленный MIDI", delivered))

    rows = []
    for name, notes in steps:
        starts = notes if name == "доставленный MIDI" else [n.start for n in notes]
        starts = uniq(starts)
        rows.append({
            "stage": name,
            "notes": len(notes),
            "attack_groups": int(starts.size),
            "missed": missed(ref, starts),
            "missed_share": round(missed(ref, starts) / ref.size, 3),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    print(json.dumps({"audio_attacks": int(ref.size),
                      "reject_reasons": dict(reasons)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
