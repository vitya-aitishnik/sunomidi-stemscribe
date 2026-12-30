"""Проверка ADTOF на размеченном такте: попал ли в 0:55 и сколько ударов всего."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pretty_midi

MIDI = Path("/opt/data/cache/scratch/track5_drums_adtof.mid")
LABELS = {
    "кик": [55.08, 56.68, 57.08, 58.28],
    "снейр": [55.88, 57.48],
    "хэт": [round(54.28 + 0.40 * i, 2) for i in range(11)],
}
KICK, SNARE, HAT = (35, 36), 38, (42, 44)
TOL = 0.05


def main() -> int:
    midi = pretty_midi.PrettyMIDI(str(MIDI))
    notes = [n for inst in midi.instruments for n in inst.notes]
    by_pitch: Counter = Counter(n.pitch for n in notes)

    def starts(pitches):
        return sorted(n.start for n in notes if n.pitch in pitches)

    kick = starts(set(KICK) if isinstance(KICK, tuple) else {KICK})
    snare = starts({SNARE})
    hat = starts(set(HAT) if isinstance(HAT, tuple) else {HAT})

    def hits(detected, labels):
        return [round(t, 2) for t in labels if any(abs(d - t) <= TOL for d in detected)]

    report = {
        "notes_total": len(notes),
        "by_pitch": dict(sorted(by_pitch.items())),
        "pitch_names": {str(p): pretty_midi.note_number_to_drum_name(p) for p in by_pitch},
        "kicks": len(kick), "snares": len(snare), "hats": len(hat),
        "labelled": {
            "кик": {"expected": LABELS["кик"], "found": hits(kick, LABELS["кик"])},
            "снейр": {"expected": LABELS["снейр"], "found": hits(snare, LABELS["снейр"])},
            "хэт": {"expected": LABELS["хэт"], "found": hits(hat, LABELS["хэт"]),
                    "found_count": len(hits(hat, LABELS["хэт"]))},
        },
        "window_54_60": {
            "kick": [round(t, 2) for t in kick if 54 <= t <= 60],
            "snare": [round(t, 2) for t in snare if 54 <= t <= 60],
            "hat": [round(t, 2) for t in hat if 54 <= t <= 60],
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
