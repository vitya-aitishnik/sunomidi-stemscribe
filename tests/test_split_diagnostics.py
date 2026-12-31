"""Diagnostics: the split sidecar must carry the version, thresholds and note rows."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/opt/data/projects/stemscribe/tests")

from test_humanize import BPM, weighted_mix, weights_settings  # noqa: E402

from sunomidi_stemscribe.humanize import (  # noqa: E402
    SPLIT_FEATURE_VERSION,
    notes_fingerprint,
    split_by_weights,
)


def test_split_report_carries_version_and_thresholds() -> None:
    report = split_by_weights(weighted_mix(), bpm=BPM, settings=weights_settings())
    payload = report.as_dict()

    assert payload["feature_version"] == SPLIT_FEATURE_VERSION
    assert payload["thresholds"]["centroid_gap_min"] == weights_settings().split_gap_min
    assert payload["thresholds"]["min_cluster_share"] == weights_settings().split_group_share_min
    assert payload["notes_hash"]


def test_features_block_describes_every_note() -> None:
    notes = weighted_mix()
    report = split_by_weights(notes, bpm=BPM, settings=weights_settings())

    rows = report.features["other"]
    assert len(rows) == len(notes)
    first = rows[0]
    assert {"pitch", "start_s", "duration_ms", "velocity"} <= set(first)
    assert {"duration", "top_voice", "polyphony", "register"} <= set(first)
    assert all(0.0 <= value <= 1.0 for row in rows for key, value in row.items()
               if key in {"duration", "top_voice", "polyphony", "attack_harmony",
                          "velocity", "register", "metrical_position"})


def test_fingerprint_is_stable_and_order_independent() -> None:
    notes = weighted_mix()

    assert notes_fingerprint(notes) == notes_fingerprint(list(reversed(notes)))
    assert len(notes_fingerprint(notes)) == 16
    assert notes_fingerprint(notes[:1]) != notes_fingerprint(notes)


def test_fingerprint_moves_when_a_note_moves() -> None:
    notes = weighted_mix()
    before = notes_fingerprint(notes)
    notes[0].start += 0.25

    assert notes_fingerprint(notes) != before
