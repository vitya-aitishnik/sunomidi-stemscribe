"""Диссонансы на полтона: сколько их, где и насколько они «артефактные».

Владелец слышит на гитаре ноты внутри лада, но в полутоне друг от друга —
это звучит грязно, хотя фильтр по ладу тут ни при чём. Считаем пары нот,
разница высот у которых 1 полутон, и смотрим: одновременные они, насколько
близко атаки, какая из двух тише и короче.

Артефактом считаем пару, где атаки в пределах ATTACK_WINDOW, ноты перекрываются
и одна из них заметно тише (слабее по амплитуде) — так выглядит расщепление
одной ноты на две соседние высоты.
"""
from __future__ import annotations

import json
from pathlib import Path

import pretty_midi

STEMS = {
    "guitar": Path("out_t5_key/track5/midi/guitar.mid"),
    "other.chords": Path("out_t5_key/track5/midi/other.chords.mid"),
    "other.lead": Path("out_t5_key/track5/midi/other.lead.mid"),
    "piano": Path("out_t5_key/track5/midi/piano.mid"),
}
ATTACK_WINDOW = 0.05
VELOCITY_DROP = 12


def main() -> int:
    rows = []
    for name, path in STEMS.items():
        if not path.is_file():
            continue
        midi = pretty_midi.PrettyMIDI(str(path))
        notes = [n for inst in midi.instruments for n in inst.notes]
        notes.sort(key=lambda n: n.start)
        pairs = []
        for i, left in enumerate(notes):
            for right in notes[i + 1:]:
                if right.start - left.start > ATTACK_WINDOW:
                    break
                if abs(right.pitch - left.pitch) != 1:
                    continue
                overlap = min(left.end, right.end) - max(left.start, right.start)
                pairs.append({
                    "t": round(left.start, 2),
                    "pitches": [left.pitch, right.pitch],
                    "attack_delta_ms": round(abs(right.start - left.start) * 1000),
                    "overlap_ms": round(max(0.0, overlap) * 1000),
                    "velocity": [left.velocity, right.velocity],
                    "weak_drop": abs(left.velocity - right.velocity),
                })
        strong = [p for p in pairs if p["weak_drop"] >= VELOCITY_DROP and p["overlap_ms"] > 0]
        rows.append({
            "stem": name,
            "notes": len(notes),
            "semitone_pairs_50ms": len(pairs),
            "share": round(len(pairs) / max(len(notes), 1), 3),
            "likely_artifacts": len(strong),
            "examples": strong[:8],
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
