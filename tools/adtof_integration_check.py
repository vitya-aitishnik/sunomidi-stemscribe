"""Проверка встроенного ADTOF на готовом стеме: сколько ударов и попал ли в 0:55."""

from __future__ import annotations

import json
from pathlib import Path

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.drums_ml import transcribe_drums_ml

STEM = Path("out_t5_adtof/track5/stems/htdemucs_ft/drums.wav")
LABELS = {
    "кик": [55.08, 56.68, 57.08, 58.28],
    "снейр": [55.88, 57.48],
    "хэт": [round(54.28 + 0.40 * i, 2) for i in range(11)],
}
GM_KICK = {35, 36}
GM_SNARE = {38, 40}
GM_HAT = {42, 44}
TOL = 0.05


def main() -> int:
    notes = transcribe_drums_ml(STEM, Settings(), stem_name="drums")
    counts: dict[int, int] = {}
    for note in notes:
        counts[note.pitch] = counts.get(note.pitch, 0) + 1

    def starts(allowed):
        return sorted(note.start for note in notes if note.pitch in allowed)

    found = {
        "кик": [round(t, 2) for t in LABELS["кик"]
                if any(abs(s - t) <= TOL for s in starts(GM_KICK))],
        "снейр": [round(t, 2) for t in LABELS["снейр"]
                  if any(abs(s - t) <= TOL for s in starts(GM_SNARE))],
        "хэт": [round(t, 2) for t in LABELS["хэт"]
                if any(abs(s - t) <= TOL for s in starts(GM_HAT))],
    }
    print(json.dumps({
        "notes": len(notes),
        "by_pitch": dict(sorted(counts.items())),
        "found_of_expected": found,
        "expected_counts": {name: len(times) for name, times in LABELS.items()},
        "velocity_range": [min(n.velocity for n in notes), max(n.velocity for n in notes)],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
