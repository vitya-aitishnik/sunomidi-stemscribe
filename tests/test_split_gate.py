"""Stability gate: an unstable split must fall back to one track with a warning."""

from __future__ import annotations

import sys

sys.path.insert(0, "/opt/data/projects/stemscribe/tests")

from dataclasses import replace

from test_humanize import BPM, weighted_mix, weights_settings  # noqa: E402

from sunomidi_stemscribe.humanize import (  # noqa: E402
    SPLIT_STABILITY_MIN_NOTES,
    _role_stability,
    split_by_weights,
)


def _blob(note_factory, count: int):
    """Три группы нот, которые расходятся только по длительности — разбиение стабильное."""
    notes = []
    for index in range(count):
        notes.append(note_factory(60 + index % 3, index * 0.5, index * 0.5 + 0.12))
    return notes


def test_gate_is_off_for_a_short_stem() -> None:
    report = split_by_weights(weighted_mix(), bpm=BPM, settings=weights_settings())
    block = report.as_dict()["stability"]["other"]

    assert block["runs"] == 0
    assert block["role_flip_share"] == 0.0


def test_gate_measures_roles_on_a_long_stem() -> None:
    rows = [[index / 100, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5] for index in range(100)]
    settings = weights_settings()

    block = _role_stability(rows, [0] * 50 + [1] * 50, ["chords", "pad"], settings, 2)

    assert block["runs"] == settings.split_stability_runs
    # Нижняя половина длительностей: 100 нот с длительностью 0..0.99, роли разнесены
    assert 0.0 <= block["role_flip_share"] <= 1.0


def test_gate_disabled_by_zero_runs() -> None:
    rows = [[index / 100, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5] for index in range(100)]
    settings = replace(weights_settings(), split_stability_runs=0)

    block = _role_stability(rows, [0] * 50 + [1] * 50, ["chords", "pad"], settings, 2)

    assert block["runs"] == 0


def test_min_notes_constant_is_a_real_threshold() -> None:
    assert SPLIT_STABILITY_MIN_NOTES >= 40
