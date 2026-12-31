"""Tests for M5.5 — the notation cleanup that makes the MIDI sound played.

No model runs here and no audio is decoded: the stage is pure arithmetic on note
events, so every test builds the notes it wants to see and asserts on the exact
timestamps, counts and sidecar fields.  The tempo-dependent thresholds are checked
at three tempos because "half a sixteenth" is the whole point of this stage — a
constant in milliseconds would pass one tempo and fail the other two.  The velocity
rules are checked at one tempo only, because they must not depend on it at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sunomidi_stemscribe.cli import EXIT_USAGE, build_parser, main
from sunomidi_stemscribe.config import (
    DROP_SHORT_MODES,
    KEY_FILTER_MODES,
    QUANTIZE_MODES,
    QUANTIZE_PERCUSSION_MODES,
    GuitarSplitSettings,
    HumanizeSettings,
    Settings,
    StemPolicySettings,
    preset_block,
)
from sunomidi_stemscribe.humanize import (
    GM_HIHAT_CYMBAL_NOTES,
    GM_KICK_SNARE_NOTES,
    PAIR_WINDOW_S,
    REASON_DROP_SHORT,
    REASON_MERGED,
    REASON_OUT_OF_KEY,
    REASON_OUT_OF_RANGE,
    REASON_SHORT_QUIET,
    align_stems,
    attack_density,
    chords_of,
    cluster_kinds,
    close_short_gaps,
    count_close_pairs,
    count_short_notes,
    drop_quiet_debris,
    drop_short_notes,
    enforce_min_duration,
    extend_legato,
    filter_by_key,
    filter_by_pitch_range,
    grid_times,
    humanize,
    kmeans_vectors,
    key_scale_pitch_classes,
    measure_percussion_quantize,
    measure_stem_offsets,
    median_offset,
    merge_fragments,
    nearest_grid,
    overlap_polyphony,
    percussion_family,
    percussion_pitch_quantized,
    pitch_ranges,
    quantize_notes,
    snapshot_percussion,
    simultaneity_stems,
    split_by_duration,
    split_by_median,
    split_by_simultaneity,
    split_by_weights,
    stack_moments,
    stem_plans,
    thresholds_for,
    tremolo_mask,
    velocity_floor,
    write_stats,
    FEATURE_INDEX,
    RawFeatureIndex,
    SPLIT_FEATURES,
    top_voice_flags,
)
from sunomidi_stemscribe.rhythm import AnalysisResult, KeyEstimate
from sunomidi_stemscribe.transcription import NoteEvent

BPM = 88.24
BEAT = 60.0 / BPM  # 680 ms


# --- helpers --------------------------------------------------------------------


def note(
    pitch: int,
    start: float,
    end: float,
    *,
    stem: str = "bass",
    velocity: int = 90,
    rejected: bool = False,
    reason: str = "",
) -> NoteEvent:
    """One note event with the defaults every test starts from."""
    return NoteEvent(
        pitch=pitch,
        start=start,
        end=end,
        velocity=velocity,
        stem=stem,
        rejected=rejected,
        reject_reason=reason,
    )


def accepted(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Notes that survived the stage."""
    return [item for item in notes if not item.rejected]


def analysis(
    bpm: float = BPM,
    beats: int = 9,
    *,
    start: float = 0.0,
    key: KeyEstimate | None = None,
) -> AnalysisResult:
    """A steady 4/4 grid of ``beats`` beats, one downbeat every four.

    The key defaults to C major with the confidence the real analysis reports on
    the test song (0.86) — a filter test needs a tonality the detector trusts.
    """
    period = 60.0 / bpm
    position = tuple(start + index * period for index in range(beats))
    return AnalysisResult(
        bpm=bpm,
        beats=position,
        downbeats=position[::4],
        time_signature=(4, 4),
        key=key if key is not None else KeyEstimate(tonic="C", mode="major", confidence=0.86),
        duration=beats * period,
    )


def merge(notes: list[NoteEvent], **kwargs: object):
    """``merge_fragments`` with the production thresholds at the test tempo."""
    options = {
        "gap_s": 0.085,
        "min_gap_s": 0.045,
        "max_gap_s": 0.120,
        "velocity_soft": 12,
        "velocity_hard": 28,
        "chord_window_s": 0.015,
        "motor_floor_s": 0.125,
    }
    options.update(kwargs)
    return merge_fragments(notes, **options)  # type: ignore[arg-type]


# --- thresholds -----------------------------------------------------------------


def test_thresholds_follow_the_tempo() -> None:
    """The same rules resolve to different milliseconds at different BPM."""
    fast = thresholds_for(120.0)                 # unit = 125 ms
    slow = thresholds_for(60.0)                  # unit = 250 ms

    assert fast.beat_s == pytest.approx(0.5)
    assert fast.unit_s == pytest.approx(0.125)
    assert fast.merge_gap_s == pytest.approx(0.0625)      # half a unit, 62.5 ms
    assert fast.min_duration_s == pytest.approx(0.125)    # one unit
    assert fast.min_gap_s == pytest.approx(0.045)         # 31 ms, clamped up

    assert slow.beat_s == pytest.approx(1.0)
    assert slow.unit_s == pytest.approx(0.25)
    assert slow.merge_gap_s == pytest.approx(0.125)       # half a unit
    assert slow.min_duration_s == pytest.approx(0.250)    # one unit
    assert slow.min_gap_s == pytest.approx(0.0625)


def test_thresholds_are_clamped_at_extreme_tempos() -> None:
    """A fast song must not get a 10 ms merge window or a 15 ms minimum note."""
    frantic = thresholds_for(300.0)              # unit = 50 ms

    assert frantic.merge_gap_s == pytest.approx(0.060)
    assert frantic.min_duration_s == pytest.approx(0.100)
    assert frantic.min_gap_s == pytest.approx(0.045)


def test_legato_windows_follow_the_unit() -> None:
    """The carried tail is 3/4 of a unit, the trigger half of it."""
    resolved = thresholds_for(BPM)

    assert resolved.legato_tail_s == pytest.approx(0.75 * resolved.unit_s)
    assert resolved.legato_trigger_s == pytest.approx(0.5 * resolved.unit_s)


def test_thresholds_at_the_test_song_tempo() -> None:
    """88.24 BPM, the recording the owner heard: unit 170 ms → 85 / 45 / 170."""
    resolved = thresholds_for(BPM)

    assert resolved.beat_s * 1000.0 == pytest.approx(680.0, abs=0.5)
    assert resolved.unit_s * 1000.0 == pytest.approx(170.0, abs=0.5)
    assert resolved.merge_gap_s * 1000.0 == pytest.approx(85.0, abs=0.5)
    assert resolved.min_gap_s * 1000.0 == pytest.approx(45.0, abs=0.5)
    assert resolved.min_duration_s * 1000.0 == pytest.approx(170.0, abs=0.5)
    # Quantisation is on by default, on the unit itself (169.99 ms at 88.24 BPM).
    assert resolved.quantize_step_s == pytest.approx(resolved.unit_s)


def test_motor_ceiling_does_not_depend_on_tempo() -> None:
    """A hand is a hand: eight attacks a second at any tempo."""
    for bpm in (55.0, 88.24, 140.0, 200.0):
        resolved = thresholds_for(bpm)
        assert resolved.motor_floor_s == pytest.approx(0.125)
        assert resolved.tremolo_series == 3
        assert resolved.tremolo_step_tolerance_s == pytest.approx(0.010)


def test_velocity_thresholds_do_not_depend_on_tempo() -> None:
    for bpm in (55.0, 88.24, 140.0, 200.0):
        resolved = thresholds_for(bpm)
        assert resolved.merge_velocity_soft == 12
        assert resolved.merge_velocity_hard == 28
        assert resolved.merge_hard_gap_s == pytest.approx(0.120)


def test_missing_tempo_falls_back_instead_of_failing() -> None:
    resolved = thresholds_for(0.0)

    assert resolved.bpm == pytest.approx(120.0)
    assert resolved.merge_gap_s > 0.0


def test_quantize_step_matches_the_requested_grid() -> None:
    assert thresholds_for(BPM, quantize="off").quantize_step_s is None
    assert thresholds_for(BPM, quantize="1/16").quantize_step_s == pytest.approx(BEAT / 4.0)
    assert thresholds_for(BPM, quantize="1/8").quantize_step_s == pytest.approx(BEAT / 2.0)
    # 30 % of the step is the most a snap is allowed to move an attack.
    assert thresholds_for(BPM, quantize="1/16").quantize_shift_s == pytest.approx(
        0.30 * BEAT / 4.0
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"quantize": "1/4"},
        {"merge_min_s": 0.2, "merge_max_s": 0.1},
        {"merge_share": 0.0},
        {"merge_velocity_soft": 30, "merge_velocity_hard": 20},
        {"quiet_percentile": 120.0},
        {"align_max_shift_s": 0.0},
        {"quantize_max_share": 0.0},
    ],
)
def test_settings_reject_impossible_values(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(**changes)


def test_quantize_modes_are_the_documented_ones() -> None:
    assert QUANTIZE_MODES == ("off", "1/16", "1/8")


# --- grid -----------------------------------------------------------------------


def test_grid_follows_every_tracked_beat() -> None:
    """Subdividing per beat pair keeps a drifting tempo under half a step."""
    beats = [0.0, 0.70, 1.42, 2.10]
    grid = grid_times(beats, 4)

    assert grid[0] < beats[0]
    assert grid[-1] > beats[-1]
    for position in beats:
        assert any(abs(point - position) < 1e-9 for point in grid)
    # 0.70 s beat -> 175 ms sixteenth, 1.42 -> 180 ms: the grid is not uniform.
    first_steps = [point - beats[0] for point in grid if beats[0] <= point < beats[1]]
    assert first_steps[1] == pytest.approx(0.175)


def test_nearest_grid_and_median_offset() -> None:
    grid = grid_times(analysis().beats, 4)
    notes = [note(45, 0.0 + 0.010, 0.4), note(48, BEAT + 0.015, 1.2)]

    assert nearest_grid(0.01, grid) == pytest.approx(0.0)
    assert median_offset(notes, grid) == pytest.approx(0.0125, abs=1e-6)
    assert median_offset([], grid) is None
    assert median_offset(notes, []) is None


def test_grid_of_no_beats_is_empty() -> None:
    assert grid_times([]) == []


# --- merge: gap ----------------------------------------------------------------


def test_three_fragments_become_one_press() -> None:
    """Three pieces at nearly the same strength: one press, held."""
    notes = [
        note(45, 1.000, 1.180, velocity=70),
        note(45, 1.230, 1.400, velocity=78),
        note(45, 1.450, 1.700, velocity=72),
    ]

    counts = merge(notes)

    kept = accepted(notes)
    assert len(kept) == 1
    assert counts.merged_velocity == {"bass": 2}
    assert kept[0].start == pytest.approx(1.000)
    assert kept[0].end == pytest.approx(1.700)      # the release of the last piece
    assert kept[0].velocity == 78                   # the loudest attack wins
    assert [item.reject_reason.split(":")[0] for item in notes if item.rejected] == [
        REASON_MERGED,
        REASON_MERGED,
    ]


def test_fragments_further_apart_than_the_window_stay_separate() -> None:
    notes = [note(45, 1.0, 1.2, velocity=90), note(45, 1.4, 1.6, velocity=90)]

    counts = merge(notes)

    assert counts.merged_velocity == {}
    assert len(accepted(notes)) == 2


# --- merge: velocity (the owner's rule) -----------------------------------------


def test_close_velocities_merge_across_a_long_gap() -> None:
    """|Δv| <= 12: one press torn apart, join it even across 100 ms of silence."""
    notes = [note(45, 1.000, 1.040, velocity=100), note(45, 1.140, 1.400, velocity=95)]

    counts = merge(notes)

    assert len(accepted(notes)) == 1
    assert accepted(notes)[0].end == pytest.approx(1.400)
    assert counts.merged_velocity == {"bass": 1}


def test_different_velocities_are_a_real_repetition() -> None:
    """|Δv| >= 28: played twice, keep both — and stop the flam by widening the gap."""
    notes = [note(45, 1.000, 1.200, velocity=100), note(45, 1.220, 1.400, velocity=60)]

    counts = merge(notes)

    assert len(accepted(notes)) == 2
    assert counts.kept_repeat == {"bass": 1}
    assert counts.gap_normalized == {"bass": 1}
    kept = accepted(notes)
    assert kept[1].start == pytest.approx(1.200 + 0.045, abs=1e-4)


def test_in_between_velocities_are_decided_by_the_gap() -> None:
    """12 < |Δv| < 28: the gap decides, at half a unit (85 ms at 88 BPM)."""
    near = [note(45, 1.000, 1.200, velocity=80), note(45, 1.240, 1.400, velocity=62)]
    far = [note(45, 1.000, 1.200, velocity=80), note(45, 1.300, 1.500, velocity=62)]

    near_counts = merge(near)
    far_counts = merge(far)

    assert len(accepted(near)) == 1                # 40 ms gap < 85 ms window
    assert near_counts.merged_gap == {"bass": 1}
    assert len(accepted(far)) == 2                 # 100 ms gap > 85 ms window
    assert far_counts.kept_gap == {"bass": 1}


def test_chord_is_decided_as_a_body_by_the_median_velocity() -> None:
    """Two chords, same pitches, same strength -> the whole chord is one press."""
    notes = [
        note(60, 1.000, 1.200, stem="other", velocity=80),
        note(64, 1.005, 1.205, stem="other", velocity=80),
        note(67, 1.010, 1.210, stem="other", velocity=80),
        note(60, 1.300, 1.500, stem="other", velocity=78),
        note(64, 1.305, 1.505, stem="other", velocity=79),
        note(67, 1.310, 1.510, stem="other", velocity=77),
    ]

    counts = merge(notes)

    assert len(accepted(notes)) == 3
    assert counts.merged_velocity == {"other": 3}


def test_a_note_that_disagrees_with_the_chord_stays_separate() -> None:
    """Majority rules: two quiet-ish notes merge, the re-struck one does not."""
    notes = [
        note(60, 1.000, 1.200, stem="other", velocity=80),
        note(64, 1.005, 1.205, stem="other", velocity=80),
        note(67, 1.010, 1.210, stem="other", velocity=80),
        note(60, 1.300, 1.500, stem="other", velocity=78),   # Δv = 2
        note(64, 1.305, 1.505, stem="other", velocity=79),   # Δv = 1
        note(67, 1.310, 1.510, stem="other", velocity=45),   # Δv = 35 -> re-struck
    ]

    counts = merge(notes)

    kept = accepted(notes)
    assert counts.merged_velocity == {"other": 2}
    top = [item for item in kept if item.pitch == 67]
    assert len(top) == 2
    assert top[0].end == pytest.approx(1.210)            # not stretched into the second


def test_chords_are_clustered_within_fifteen_milliseconds() -> None:
    notes = [
        note(60, 1.000, 1.2, stem="other"),
        note(64, 1.012, 1.2, stem="other"),
        note(67, 1.040, 1.2, stem="other"),
    ]

    chords = chords_of(notes, 0.015)

    assert [len(chord.notes) for chord in chords] == [2, 1]


def test_merge_can_be_restricted_to_melodic_stems() -> None:
    notes = [
        note(42, 1.00, 1.05, stem="drums", velocity=90),
        note(42, 1.06, 1.10, stem="drums", velocity=90),
        note(45, 1.00, 1.15, stem="bass", velocity=90),
        note(45, 1.16, 1.30, stem="bass", velocity=90),
    ]

    counts = merge(notes, stems=["bass"])

    assert counts.merged_velocity == {"bass": 1}
    assert len([item for item in notes if item.stem == "drums" and not item.rejected]) == 2


# --- min gap --------------------------------------------------------------------


def test_two_attacks_of_one_pitch_closer_than_the_gap_become_one() -> None:
    """MIN_GAP is a hard merge: it ignores velocity entirely."""
    notes = [note(45, 1.000, 1.100, velocity=100), note(45, 1.120, 1.300, velocity=40)]

    counts = merge_fragments(notes, gap_s=0.0425)

    assert counts.merged_gap == {"bass": 1}
    assert len(accepted(notes)) == 1


# --- min duration ---------------------------------------------------------------


def test_a_short_loud_note_is_lengthened() -> None:
    notes = [note(45, 1.0, 1.015, velocity=100)]

    extended, deleted = enforce_min_duration(notes, min_duration_s=0.085, quiet_velocity=60)

    assert extended == {"bass": 1} and deleted == {}
    assert notes[0].duration == pytest.approx(0.085)


def test_a_short_quiet_note_is_deleted() -> None:
    notes = [note(45, 1.0, 1.030, velocity=40), note(47, 1.4, 1.8, velocity=100)]

    extended, deleted = enforce_min_duration(notes, min_duration_s=0.085, quiet_velocity=60)

    assert extended == {} and deleted == {"bass": 1}
    assert notes[0].rejected and notes[0].reject_reason == REASON_SHORT_QUIET
    assert not notes[1].rejected


def test_a_lengthened_note_never_runs_into_the_next_attack() -> None:
    """If the next attack is closer than the minimum, the note stays as played."""
    notes = [note(45, 1.0, 1.02, velocity=100), note(45, 1.20, 1.40, velocity=90)]

    enforce_min_duration(notes, min_duration_s=0.120)

    assert notes[0].end == pytest.approx(1.120)


def test_a_note_with_a_closer_attack_keeps_its_length() -> None:
    """A fast passage is not smeared: 45 ms stays 45 ms."""
    notes = [note(45, 1.0, 1.02, velocity=100), note(45, 1.05, 1.40, velocity=90)]

    extended, _deleted = enforce_min_duration(notes, min_duration_s=0.120)

    assert extended == {}
    assert notes[0].end == pytest.approx(1.02)


def test_percussion_is_never_stretched_or_deleted() -> None:
    """A hi-hat is 40 ms long; the rule is about sustained notes."""
    notes = [
        note(42, 1.0, 1.040, stem="drums", velocity=20),
        note(42, 1.5, 1.505, stem="drums", velocity=110),
    ]

    extended, deleted = enforce_min_duration(
        notes, min_duration_s=0.085, quiet_velocity=60, stems=["bass"]
    )

    assert extended == {} and deleted == {}
    assert all(not item.rejected for item in notes)
    assert notes[1].duration == pytest.approx(0.005)


def test_velocity_floor_is_the_song_twentieth_percentile() -> None:
    notes = [note(45, 0.0, 0.5, velocity=value) for value in range(10, 110, 10)]

    # velocities 10..100 in steps of 10: p20 of 10 values = 28.
    assert velocity_floor(notes, 20.0) == pytest.approx(28.0)


def test_velocity_floor_ignores_rejected_notes() -> None:
    notes = [
        note(45, 0.0, 0.5, velocity=10, rejected=True, reason="duplicate:bass"),
        note(45, 0.6, 0.9, velocity=70),
        note(47, 1.0, 1.4, velocity=90),
    ]

    assert velocity_floor(notes, 20.0) == pytest.approx(74.0)


# --- order: MERGE -> MIN_GAP -> MIN_DUR ----------------------------------------


def test_a_fragment_is_merged_before_it_can_be_judged_too_short() -> None:
    """40 ms + 200 ms with close velocities: one 290 ms press, nothing deleted.

    This is the ordering rule: MIN_DUR runs last, so a fragment that is about to
    become part of a normal-length note is never thrown away first.
    """
    notes = [
        note(45, 1.000, 1.040, velocity=100),
        note(45, 1.090, 1.290, velocity=98),
    ]

    stats = humanize(notes, bpm=BPM)

    kept = accepted(notes)
    assert len(kept) == 1
    assert kept[0].duration == pytest.approx(0.290)
    assert stats.totals["deleted"] == 0
    assert stats.totals["extended"] == 0
    assert stats.totals["merged_velocity"] == 1


def test_a_genuinely_short_note_is_still_cleaned_up_after_the_merges() -> None:
    """40 ms, velocities 80 apart, 260 ms apart: it is not a fragment and is dropped."""
    notes = [
        note(45, 1.000, 1.040, velocity=30),
        note(45, 1.300, 1.500, velocity=110),
    ]

    stats = humanize(notes, bpm=BPM)

    assert notes[0].rejected and notes[0].reject_reason == REASON_SHORT_QUIET
    assert stats.totals["deleted"] == 1
    assert stats.totals["merged_velocity"] == 0


def test_a_short_but_loud_note_survives_as_a_lengthened_note() -> None:
    """A loud 40 ms attack is a real note: LEGATO carries it to one unit."""
    notes = [
        note(45, 1.000, 1.040, velocity=110),
        note(45, 1.300, 1.500, velocity=100),
    ]

    stats = humanize(notes, bpm=BPM)

    assert not notes[0].rejected
    assert notes[0].duration == pytest.approx(0.170, abs=1e-4)
    assert stats.totals["legato"] == 1


# --- align ----------------------------------------------------------------------


def test_align_brings_every_stem_to_the_reference_median() -> None:
    grid = grid_times(analysis().beats, 4)
    notes: list[NoteEvent] = []
    # "other" has the most notes and plays 15 ms late; bass is 3 ms late; the
    # kit is 5 ms late.
    for index in range(8):
        start = index * BEAT / 2
        notes.append(note(60 + index, start + 0.015, start + 0.4, stem="other"))
        notes.append(note(60 + index, start + 0.016, start + 0.4, stem="other"))
    for index in range(4):
        start = index * BEAT
        notes.append(note(40 + index, start + 0.003, start + 0.5, stem="bass"))
        notes.append(note(36, start + 0.005, start + 0.05, stem="drums"))

    report = align_stems(notes, grid, max_shift_s=0.040)

    assert report.reference == "other"
    assert report.before["bass"] == pytest.approx(0.003)
    assert report.shift["bass"] == pytest.approx(0.0125)         # to +15.5 ms
    assert report.shift["drums"] == pytest.approx(0.0105)
    after = measure_stem_offsets(notes, grid)
    for stem in ("bass", "drums", "other"):
        assert after[stem] == pytest.approx(report.before["other"], abs=1e-6)
    assert report.warnings == []


def test_align_refuses_a_shift_that_is_not_latency() -> None:
    """A stem 60 ms off is swing or a wrong bar, not a model delay."""
    grid = grid_times(analysis().beats, 4)
    notes = [
        note(60, index * BEAT / 2 + 0.002, index * BEAT / 2 + 0.10, stem="other")
        for index in range(20)
    ] + [
        note(40, index * BEAT + 0.060, index * BEAT + 0.30, stem="bass")
        for index in range(5)
    ]

    report = align_stems(notes, grid, max_shift_s=0.040)

    assert "bass" not in report.shift
    assert report.before["bass"] == pytest.approx(0.060, abs=1e-6)
    assert any("bass" in warning for warning in report.warnings)


def test_align_verifies_a_shift_before_it_drags_a_stem() -> None:
    """A stem whose onsets are spread over the whole division has no single latency.

    The offsets wrap by one grid line at the halfway point, so subtracting the
    difference of the medians does not move the median by the same amount.  The
    stage measures every candidate shift and refuses one that would end further
    from the reference than no shift at all.
    """
    grid = grid_times(analysis(beats=17).beats, 4)
    notes: list[NoteEvent] = [
        note(60, index * BEAT + 0.015, index * BEAT + 0.30, stem="other")
        for index in range(16)
    ]
    # bass: one note per sixteenth, spread evenly from -75 ms to +75 ms
    for index in range(16):
        offset = -0.075 + index * 0.01
        notes.append(note(40, index * BEAT + offset, index * BEAT + offset + 0.2, stem="bass"))

    report = align_stems(notes, grid, max_shift_s=0.040)

    assert report.reference == "other"
    difference = abs(report.before["bass"] - report.before["other"])
    # Never further than a quarter step beyond the rule's own answer...
    assert abs(report.shift["bass"]) <= 1.25 * difference + 1e-9
    # ...and never worse than doing nothing, which is what the verification checks.
    assert report.residual["bass"] <= difference + 1e-9
    assert report.residual[report.reference] == 0.0


def test_median_offset_can_measure_a_shift_without_applying_it() -> None:
    grid = grid_times(analysis().beats, 4)
    notes = [note(45, index * BEAT + 0.010, index * BEAT + 0.4) for index in range(5)]

    assert median_offset(notes, grid) == pytest.approx(0.010, abs=1e-9)
    assert median_offset(notes, grid, shift=0.020) == pytest.approx(0.030, abs=1e-9)
    assert notes[0].start == pytest.approx(0.010)          # nothing moved


def test_align_needs_two_stems_to_have_a_difference() -> None:
    grid = grid_times(analysis().beats, 4)
    notes = [note(40, index * BEAT + 0.02, index * BEAT + 0.5) for index in range(4)]

    report = align_stems(notes, grid)

    assert report.shift == {}
    assert report.reference is None


# --- quantize -------------------------------------------------------------------


def test_quantize_snaps_only_within_its_limit() -> None:
    grid = grid_times(analysis().beats, 4)
    step = BEAT / 4.0                       # 170 ms; the limit is 51 ms
    near = note(45, 0.030, 0.230)
    far = note(45, BEAT + 0.070, BEAT + 0.270)

    moved = quantize_notes([near, far], grid, step_s=step, max_share=0.30)

    assert moved == {"bass": 1}
    assert near.start == pytest.approx(0.0)
    assert near.duration == pytest.approx(0.200)          # length preserved
    assert far.start == pytest.approx(BEAT + 0.070)       # untouched


def test_quantize_off_is_a_no_op() -> None:
    grid = grid_times(analysis().beats, 4)
    notes = [note(45, 0.030, 0.230)]

    assert quantize_notes(notes, grid, step_s=0.0) == {}
    assert notes[0].start == pytest.approx(0.030)


# --- quantize: the kit, piece by piece -------------------------------------------


def kit_off_the_grid(late_s: float = 0.020, hat_late_s: float = 0.030) -> list[NoteEvent]:
    """Eight beats of a plain pattern: kick and snare on the count, hats between.

    The kick and the snare sit ``late_s`` after the beat, every hat ``hat_late_s``
    after the eighth it belongs to — the same shape as the test recording, where the
    hats were heard 10–30 ms behind the grid and that lag *was* the groove.
    """
    notes: list[NoteEvent] = []
    for beat in range(8):
        base = beat * BEAT
        if beat % 2 == 0:
            notes.append(note(36, base + late_s, base + late_s + 0.10,
                              stem="drums", velocity=115))
        else:
            notes.append(note(38, base + late_s, base + late_s + 0.10,
                              stem="drums", velocity=105))
        for eighth in (0.0, 0.5):
            start = base + eighth * BEAT + hat_late_s
            notes.append(note(42, start, start + 0.05, stem="drums", velocity=70))
    return notes


def kit_by_pitch(notes: list[NoteEvent], pitch: int) -> list[NoteEvent]:
    return [item for item in notes if item.pitch == pitch]


@pytest.mark.parametrize("pitch", sorted(GM_KICK_SNARE_NOTES))
def test_kick_and_snare_pitches_are_snapped_in_the_default_mode(pitch: int) -> None:
    assert percussion_pitch_quantized("drums", pitch, "kick_snare")


@pytest.mark.parametrize("pitch", sorted(GM_HIHAT_CYMBAL_NOTES))
def test_hats_and_cymbals_are_not_snapped_in_the_default_mode(pitch: int) -> None:
    assert not percussion_pitch_quantized("drums", pitch, "kick_snare")


def test_the_rest_of_the_kit_is_not_snapped_either() -> None:
    """Toms, cowbell, tambourine: the owner asked for the two pieces that mark the beat."""
    for pitch in (41, 43, 45, 47, 48, 50, 54, 56, 60, 75):
        assert percussion_family(pitch) == "other"
        assert not percussion_pitch_quantized("drums", pitch, "kick_snare")


def test_the_percussion_mode_is_a_property_of_the_kit_only() -> None:
    """A bass line is quantised in every mode: ``off`` is about the drums."""
    for mode in QUANTIZE_PERCUSSION_MODES:
        assert percussion_pitch_quantized("bass", 40, mode)
        assert percussion_pitch_quantized("other", 60, mode)
        assert percussion_pitch_quantized(None, 60, mode)


def test_percussion_family_names_the_three_groups() -> None:
    assert percussion_family(35) == "kick_snare"
    assert percussion_family(36) == "kick_snare"
    assert percussion_family(38) == "kick_snare"
    assert percussion_family(40) == "kick_snare"
    assert percussion_family(42) == "hihat"
    assert percussion_family(46) == "hihat"
    assert percussion_family(57) == "hihat"


def test_an_unknown_percussion_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        percussion_pitch_quantized("drums", 36, "kick")
    with pytest.raises(ValueError):
        quantize_notes([note(36, 0.02, 0.12, stem="drums")], [0.0, 0.17], step_s=0.17,
                       percussion="kick")


def test_quantize_snaps_kick_and_snare_but_leaves_the_hat_where_it_was() -> None:
    grid = grid_times(analysis().beats, 4)
    step = BEAT / 4.0
    kick = note(36, 0.020, 0.120, stem="drums")
    snare = note(38, BEAT + 0.020, BEAT + 0.120, stem="drums")
    hat = note(42, 0.030, 0.080, stem="drums")

    moved = quantize_notes([kick, snare, hat], grid, step_s=step, percussion="kick_snare")

    assert moved == {"drums": 2}
    assert kick.start == pytest.approx(0.0, abs=1e-9)
    assert snare.start == pytest.approx(BEAT, abs=1e-9)
    assert hat.start == pytest.approx(0.030)                 # the groove stays
    assert hat.end == pytest.approx(0.080)


def test_quantize_all_snaps_the_whole_kit() -> None:
    grid = grid_times(analysis().beats, 4)
    step = BEAT / 4.0
    notes = [note(36, 0.020, 0.12, stem="drums"),
             note(42, 0.030, 0.08, stem="drums"),
             note(49, BEAT / 2 + 0.025, BEAT / 2 + 0.30, stem="drums")]

    moved = quantize_notes(notes, grid, step_s=step, percussion="all")

    assert moved == {"drums": 3}
    assert [item.start for item in notes] == pytest.approx([0.0, 0.0, BEAT / 2], abs=1e-9)


def test_quantize_off_never_moves_the_kit() -> None:
    grid = grid_times(analysis().beats, 4)
    step = BEAT / 4.0
    notes = kit_off_the_grid()

    moved = quantize_notes(notes, grid, step_s=step, percussion="off")

    assert moved == {}
    assert all(item.start == pytest.approx(original.start) for item, original in
               zip(notes, kit_off_the_grid()))


def test_quantize_off_still_moves_the_melodic_stems() -> None:
    grid = grid_times(analysis().beats, 4)
    step = BEAT / 4.0
    bass = note(40, 0.025, 0.300)
    hat = note(42, 0.030, 0.080, stem="drums")

    moved = quantize_notes([bass, hat], grid, step_s=step, percussion="off")

    assert moved == {"bass": 1}
    assert bass.start == pytest.approx(0.0, abs=1e-9)
    assert hat.start == pytest.approx(0.030)


def test_snapshot_and_measure_report_the_same_hits_before_and_after() -> None:
    """The sidecar must compare the very hits the quantiser decided about."""
    grid = grid_times(analysis().beats, 4)
    notes = kit_off_the_grid()
    hits = snapshot_percussion(notes, grid)

    assert len(hits) == 24
    assert {hit.family for hit in hits} == {"kick_snare", "hihat"}
    assert all(hit.offset_s == pytest.approx(0.020) for hit in hits if hit.family == "kick_snare")
    assert all(hit.offset_s == pytest.approx(0.030) for hit in hits if hit.family == "hihat")

    quantize_notes(notes, grid, step_s=BEAT / 4.0, percussion="kick_snare")
    report = measure_percussion_quantize(hits, grid, mode="kick_snare")

    assert report.hits == {"kick_snare": 8, "hihat": 16, "other": 0}
    assert report.quantized == {"kick_snare": 8, "hihat": 0, "other": 0}
    assert report.hihat_untouched == 16
    assert report.untouched_total == 16
    assert report.offset_before["hihat"] == pytest.approx(0.030)
    assert report.offset_after["hihat"] == pytest.approx(0.030)
    assert report.offset_after["kick_snare"] == pytest.approx(0.0, abs=1e-9)
    assert report.as_dict()["hihat_offset_ms"] == pytest.approx(30.0, abs=0.1)


# --- the whole stage ------------------------------------------------------------


def test_humanize_reports_what_it_did_per_stem_and_in_total() -> None:
    notes = [
        # bass: one press reported as three, a loud 15 ms blip, a quiet blip
        note(45, 1.000, 1.180, velocity=80),
        note(45, 1.230, 1.400, velocity=95),
        note(45, 1.450, 1.700, velocity=60),
        note(50, 2.0, 2.015, velocity=110),
        note(52, 2.5, 2.530, velocity=10),
        # other: five clean staccato notes, 15 ms late
        *[
            note(60, index * BEAT + 0.015, index * BEAT + 0.15, stem="other", velocity=70)
            for index in range(5)
        ],
        # kit: two attacks of one piece 20 ms apart
        note(42, 3.0, 3.04, stem="drums", velocity=90),
        note(42, 3.06, 3.10, stem="drums", velocity=85),
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis())

    totals = stats.totals
    assert totals["notes_before"] == 12
    assert totals["notes_after"] == 9            # 2 merged in bass, 1 in the kit
    assert stats.stems["bass"]["merged_gap"] == 1        # velocities were 15 apart
    assert stats.stems["bass"]["kept_repeat"] == 1       # 35 apart: really played twice
    assert stats.stems["bass"]["deleted"] == 1           # the 10-velocity blip
    assert stats.stems["bass"]["legato"] == 1            # the loud 15 ms note
    assert stats.stems["bass"]["pairs_before"] == 2
    assert stats.stems["bass"]["pairs_after"] == 0
    # The kit is cleaned by the motor ceiling: one piece, 60 ms apart.
    assert stats.stems["drums"]["merged_motor"] == 1
    assert stats.stems["drums"]["gaps_closed"] == 0       # percussion keeps its gaps
    assert stats.thresholds["merge_gap_ms"] == pytest.approx(85.0)
    assert stats.thresholds["motor_floor_ms"] == pytest.approx(125.0)
    assert stats.reference_stem == "other"


def test_humanize_merges_more_at_a_faster_tempo() -> None:
    """The gap window really is a fraction of the unit, not a constant."""
    notes = [note(45, 1.0, 1.20, velocity=80), note(45, 1.280, 1.50, velocity=65)]

    # Velocities are equal, so the tempo would not matter — make them differ into
    # the "gap decides" band (12 < |Δv| < 28).
    slow = humanize([note(45, 1.0, 1.20, velocity=80), note(45, 1.280, 1.50, velocity=65)],
                    bpm=60.0)
    fast = humanize([note(45, 1.0, 1.20, velocity=80), note(45, 1.280, 1.50, velocity=65)],
                    bpm=140.0)

    # 60 BPM: half a unit is 125 ms -> 80 ms of silence is one press.
    assert slow.totals["merged_gap"] == 1
    # 140 BPM: half a unit is 54 ms, clamped up to 60 -> two separate presses.
    assert fast.totals["merged_gap"] == 0


def test_humanize_without_a_grid_skips_align_and_quantize() -> None:
    notes = [note(45, 1.0, 1.30, velocity=100), note(45, 1.5, 1.8, velocity=100)]

    stats = humanize(notes, bpm=BPM, quantize="1/16")

    assert stats.reference_stem is None
    assert stats.totals["quantized"] == 0
    assert any("сетка" in warning for warning in stats.warnings)


def test_humanize_quantizes_to_the_sixteenth_grid_when_asked() -> None:
    notes = [
        note(45, index * BEAT + 0.020, index * BEAT + 0.30, velocity=100)
        for index in range(4)
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis(), quantize="1/16")

    assert stats.totals["quantized"] == 4
    for index, item in enumerate(accepted(notes)):
        assert item.start == pytest.approx(index * BEAT, abs=1e-9)


def test_humanize_quantizes_to_the_grid_by_default() -> None:
    """The owner asked for the grid on by default — 1/16, at most 30 % of a step."""
    notes = [
        note(45, index * BEAT + 0.020, index * BEAT + 0.30, velocity=100)
        for index in range(4)
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis())

    assert stats.totals["quantized"] == 4
    assert accepted(notes)[0].start == pytest.approx(0.0, abs=1e-9)


def test_humanize_can_still_be_told_to_leave_the_timing_alone() -> None:
    notes = [
        note(45, index * BEAT + 0.020, index * BEAT + 0.30, velocity=100)
        for index in range(4)
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis(), quantize="off")

    assert stats.totals["quantized"] == 0
    assert accepted(notes)[0].start == pytest.approx(0.020)


# --- the kit in the whole stage -------------------------------------------------


def kit_settings(mode: str) -> HumanizeSettings:
    """The stage without ALIGN, so a test can assert exact positions of the kit."""
    return HumanizeSettings(align=False, quantize_percussion=mode)


def test_humanize_snaps_the_kick_and_keeps_the_hats_live_by_default() -> None:
    """The owner's split, end to end: the beat goes on the grid, the groove stays."""
    notes = kit_off_the_grid()

    stats = humanize(notes, bpm=BPM, analysis=analysis())

    block = stats.percussion_quantize
    assert block["mode"] == "kick_snare" and block["applied"] is True
    assert block["families"]["kick_snare"]["hits"] == 8
    assert block["families"]["kick_snare"]["quantized"] == 8
    assert block["families"]["hihat"]["hits"] == 16
    assert block["families"]["hihat"]["quantized"] == 0
    assert block["hihat_untouched"] == 16
    assert block["untouched_total"] == 16
    # The headline number of the report: the hats still sit 30 ms behind the grid.
    assert block["hihat_offset_ms"] == pytest.approx(30.0, abs=0.2)
    assert block["families"]["hihat"]["offset_before_ms"] == pytest.approx(30.0, abs=0.2)

    for item in kit_by_pitch(notes, 36) + kit_by_pitch(notes, 38):
        position = nearest_grid(item.start, grid_times(analysis().beats, 4))
        assert item.start == pytest.approx(position, abs=1e-9)
    expected_hats = [hit.start for hit in kit_off_the_grid() if hit.pitch == 42]
    assert [item.start for item in kit_by_pitch(notes, 42)] == pytest.approx(expected_hats)


def test_humanize_in_all_mode_moves_the_hats_too() -> None:
    notes = kit_off_the_grid()

    stats = humanize(
        notes, bpm=BPM, analysis=analysis(), settings=kit_settings("all")
    )

    block = stats.percussion_quantize
    assert block["mode"] == "all"
    assert block["families"]["hihat"]["quantized"] == 16
    assert block["hihat_untouched"] == 0
    assert block["hihat_offset_ms"] == pytest.approx(0.0, abs=0.2)
    for item in kit_by_pitch(notes, 42):
        position = nearest_grid(item.start, grid_times(analysis().beats, 4))
        assert item.start == pytest.approx(position, abs=1e-9)


def test_humanize_off_mode_does_not_touch_the_kit_at_all() -> None:
    notes = kit_off_the_grid()

    stats = humanize(
        notes, bpm=BPM, analysis=analysis(), settings=kit_settings("off")
    )

    block = stats.percussion_quantize
    assert block["mode"] == "off"
    assert block["families"]["kick_snare"]["quantized"] == 0
    assert block["families"]["hihat"]["quantized"] == 0
    assert block["untouched_total"] == 24
    assert stats.totals["quantized"] == 0
    for item, original in zip(notes, kit_off_the_grid()):
        assert item.start == pytest.approx(original.start)


def test_humanize_off_mode_still_quantizes_the_melodic_stems() -> None:
    notes = [
        note(45, index * BEAT + 0.020, index * BEAT + 0.30, velocity=100)
        for index in range(4)
    ] + kit_off_the_grid()

    stats = humanize(
        notes, bpm=BPM, analysis=analysis(), settings=kit_settings("off")
    )

    assert stats.stems["bass"]["quantized"] == 4
    assert stats.stems["drums"]["quantized"] == 0
    assert stats.percussion_quantize["untouched_total"] == 24


def test_the_percussion_block_counts_the_toms_as_untouched() -> None:
    """Only the kick and the snare are snapped; a tom fill keeps its own timing."""
    notes = [
        note(36, 0.020, 0.12, stem="drums", velocity=110),
        note(45, BEAT + 0.030, BEAT + 0.16, stem="drums", velocity=100),
        note(47, BEAT * 2 + 0.030, BEAT * 2 + 0.16, stem="drums", velocity=100),
        note(42, BEAT * 3 + 0.025, BEAT * 3 + 0.07, stem="drums", velocity=70),
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=kit_settings("kick_snare"))

    block = stats.percussion_quantize
    assert block["families"]["other"]["hits"] == 2
    assert block["families"]["other"]["quantized"] == 0
    assert block["untouched_total"] == 3
    assert notes[1].start == pytest.approx(BEAT + 0.030)


def test_the_percussion_block_is_written_to_the_sidecar(tmp_path: Path) -> None:
    stats = humanize(kit_off_the_grid(), bpm=BPM, analysis=analysis())

    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    block = payload["percussion_quantize"]
    assert block["mode"] == "kick_snare"
    assert block["hihat_untouched"] == 16
    assert block["hihat_offset_ms"] == pytest.approx(30.0, abs=0.2)
    assert block["families"]["kick_snare"] == {
        "hits": 8,
        "quantized": 8,
        "untouched": 0,
        "offset_before_ms": pytest.approx(20.0, abs=0.2),
        "offset_after_ms": pytest.approx(0.0, abs=0.2),
        "shift_median_ms": pytest.approx(20.0, abs=0.2),
    }


def test_the_summary_line_says_how_much_of_the_groove_was_left_alone() -> None:
    line = humanize(kit_off_the_grid(), bpm=BPM, analysis=analysis()).summary_line()

    assert "перкуссия (kick_snare)" in line
    assert "хэт/тарелки оставлены 16 из 16" in line
    assert "+30.0 мс" in line


def test_without_a_grid_the_percussion_block_says_it_did_not_run() -> None:
    notes = kit_off_the_grid()

    stats = humanize(notes, bpm=BPM)

    block = stats.percussion_quantize
    assert block["applied"] is False
    assert block["hihat_untouched"] == 16
    assert block["families"]["hihat"]["offset_after_ms"] is None
    assert "не квантовалась" in stats.summary_line()


def test_close_pair_metric_matches_the_owner_complaint() -> None:
    """Two fragments with 30 ms of silence count as one "three presses" pair."""
    notes = [note(45, 1.0, 1.2), note(45, 1.23, 1.4), note(45, 1.5, 1.7)]

    assert count_close_pairs(notes) == 1
    assert PAIR_WINDOW_S == pytest.approx(0.080)


def test_the_summary_line_names_the_profile_and_both_criteria() -> None:
    notes = [
        note(45, index * BEAT + 0.020, index * BEAT + 0.30, velocity=100)
        for index in range(4)
    ]

    line = humanize(notes, bpm=BPM, analysis=analysis()).summary_line()

    assert "любитель+" in line
    assert "моторика" in line
    assert "рваных пар" in line
    assert "короче 1/16" in line


def test_humanize_stats_are_written_as_json(tmp_path: Path) -> None:
    notes = [note(45, 1.0, 1.2, velocity=100), note(45, 1.25, 1.5, velocity=90)]
    stats = humanize(notes, bpm=BPM, analysis=analysis())

    path = write_stats(stats, tmp_path / "midi" / "humanize.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["milestone"] == "M5.5"
    assert payload["profile"] == "amateur+"
    assert payload["thresholds"]["unit_ms"] == pytest.approx(170.0, abs=0.5)
    assert payload["thresholds"]["min_duration_ms"] == pytest.approx(170.0, abs=0.5)
    assert payload["thresholds"]["motor_floor_ms"] == pytest.approx(125.0, abs=0.5)
    assert payload["acceptance"]["torn_pairs_limit"] == 0.05
    assert "passed" in payload["acceptance"]
    assert payload["thresholds"]["merge_velocity_soft"] == 12
    assert payload["stems"]["bass"]["merged_velocity"] == 1
    assert payload["totals"]["notes_after"] == 1
    for key in ("merged_velocity", "merged_gap", "merged_min_gap", "kept_repeat", "kept_gap"):
        assert key in payload["totals"]



# --- the motor ceiling (owner's rule 1) -----------------------------------------


def test_two_attacks_of_one_pitch_closer_than_a_hand_are_one_press() -> None:
    """125 ms is a hard ceiling: 55 against 110 in velocity still means one press."""
    notes = [note(45, 1.000, 1.050, velocity=110), note(45, 1.060, 1.120, velocity=55)]

    counts = merge(notes)

    assert len(accepted(notes)) == 1
    assert counts.merged_motor == {"bass": 1}
    assert counts.kept_repeat == {}


def test_the_motor_ceiling_needs_a_series_to_call_it_a_tremolo() -> None:
    """Two fast repeats are still one press — a tremolo is three or more."""
    notes = [note(45, 1.000, 1.050, velocity=110), note(45, 1.100, 1.150, velocity=40)]

    counts = merge(notes)

    assert len(accepted(notes)) == 1
    assert counts.merged_motor == {"bass": 1}


def test_an_evenly_spaced_run_of_three_is_a_tremolo() -> None:
    """The motor ceiling must not fold a deliberate shake into one long note."""
    notes = [
        note(45, 1.000 + index * 0.080, 1.050 + index * 0.080, velocity=90 + (index % 2) * 40)
        for index in range(3)
    ]

    counts = merge(notes)

    assert len(accepted(notes)) == 3
    assert counts.merged_motor == {}
    assert counts.kept_tremolo == {"bass": 2}


def test_uneven_fast_repeats_are_not_a_tremolo() -> None:
    """70 ms then 130 ms is not a series, so the first pair is one press."""
    notes = [
        note(45, 1.000, 1.040, velocity=110),
        note(45, 1.070, 1.110, velocity=50),
        note(45, 1.200, 1.240, velocity=45),
    ]

    counts = merge(notes)

    assert counts.merged_motor == {"bass": 1}            # 70 ms: faster than a hand
    assert counts.kept_repeat == {"bass": 1}             # 130 ms on, 65 apart in velocity
    assert len(accepted(notes)) == 2


def test_tremolo_mask_marks_the_whole_run() -> None:
    notes = [note(45, index * 0.08, index * 0.08 + 0.05) for index in range(4)]

    protected = tremolo_mask(notes, series=3, tolerance_s=0.010)

    assert protected == [True, True, True, True]


def test_the_motor_ceiling_reaches_the_kit() -> None:
    """A doubled trigger 50 ms apart is debris on any voice."""
    notes = [
        note(42, 1.00, 1.04, stem="drums", velocity=90),
        note(42, 1.05, 1.09, stem="drums", velocity=60),
    ]

    stats = humanize(notes, bpm=BPM)

    assert len(accepted(notes)) == 1
    assert stats.stems["drums"]["merged_motor"] == 1


# --- legato (owner's rule 3) ----------------------------------------------------


def legato(notes: list[NoteEvent], **kwargs: object) -> dict[str, int]:
    """``extend_legato`` with the production numbers at the test tempo."""
    options = {
        "tail_s": 0.1275,
        "trigger_s": 0.085,
        "min_duration_s": 0.170,
        "cap_s": 0.170,
        "chord_window_s": 0.015,
    }
    options.update(kwargs)
    return extend_legato(notes, **options)  # type: ignore[arg-type]


def test_legato_carries_a_clipped_tail_to_the_next_attack_of_the_stem() -> None:
    """A bass note is held until the next finger, whatever pitch that finger plays."""
    notes = [note(45, 1.0, 1.10, velocity=90), note(48, 1.15, 1.40, velocity=90)]

    extended = legato(notes)

    assert extended == {"bass": 1}
    assert notes[0].end == pytest.approx(1.15)


def test_legato_never_carries_more_than_one_unit() -> None:
    """Past a unit it is a pedal, not a finger: articulation survives a slow tempo."""
    notes = [note(45, 1.0, 1.02, velocity=90), note(45, 2.00, 2.40, velocity=90)]

    extended = legato(notes)

    assert extended == {"bass": 1}
    assert notes[0].end == pytest.approx(1.170)


def test_legato_falls_back_to_the_tail_when_nothing_follows() -> None:
    notes = [note(45, 1.0, 1.05, velocity=90)]

    extended = legato(notes)

    assert extended == {"bass": 1}
    assert notes[0].end == pytest.approx(1.1275)


def test_legato_leaves_a_held_note_alone() -> None:
    """300 ms in, 300 ms of silence to the next attack: nothing was clipped."""
    notes = [note(45, 1.0, 1.30, velocity=90), note(48, 1.60, 1.90, velocity=90)]

    assert legato(notes) == {}
    assert notes[0].end == pytest.approx(1.30)


def test_legato_never_overlaps_the_next_attack_of_the_same_pitch() -> None:
    notes = [note(45, 1.0, 1.05, velocity=90), note(45, 1.14, 1.40, velocity=90)]

    legato(notes)

    assert notes[0].end == pytest.approx(1.14)


def test_legato_does_not_move_an_attack() -> None:
    """Only the release is carried; every start stays where the player put it."""
    notes = [note(45, 1.0, 1.05, velocity=90), note(48, 1.30, 1.50, velocity=90)]
    starts = [item.start for item in notes]

    legato(notes)

    assert [item.start for item in notes] == starts


# --- the touch-up pass (owner's "не рвано" after the grid move) ----------------


def test_a_short_hole_between_two_presses_is_closed() -> None:
    notes = [note(45, 1.00, 1.20, velocity=90), note(45, 1.26, 1.50, velocity=90)]

    closed = close_short_gaps(notes, window_s=0.080)

    assert closed == {"bass": 1}
    assert notes[0].end == pytest.approx(1.26)
    assert notes[1].start == pytest.approx(1.26)          # the attack did not move


def test_the_touch_up_pass_leaves_a_tremolo_alone() -> None:
    notes = [note(45, index * 0.08, index * 0.08 + 0.05, velocity=90) for index in range(4)]

    assert close_short_gaps(notes, window_s=0.080) == {}


def test_quiet_debris_is_dropped_before_the_tail_is_carried() -> None:
    """A quiet blip must not grow into a long quiet note on its way to the next attack."""
    notes = [note(45, 1.000, 1.040, velocity=30), note(45, 1.300, 1.500, velocity=110)]

    stats = humanize(notes, bpm=BPM)

    assert notes[0].rejected and notes[0].reject_reason == REASON_SHORT_QUIET
    assert notes[0].end == pytest.approx(1.040)          # not carried
    assert stats.totals["deleted"] == 1
    assert stats.totals["legato"] == 0


def test_every_melodic_note_ends_up_at_least_one_unit_long() -> None:
    """The owner's second criterion, on a stem of short clipped attacks."""
    notes = [note(45, index * 0.4, index * 0.4 + 0.05, velocity=90) for index in range(6)]

    stats = humanize(notes, bpm=BPM)

    short, total = count_short_notes(accepted(notes), thresholds_for(BPM).unit_s)
    assert short == 0 and total == 6
    assert stats.acceptance()["short_notes_share"] == pytest.approx(0.0)
    assert stats.acceptance()["passed"] is True


def test_count_short_notes_ignores_the_rounding_of_a_duration() -> None:
    """Exactly one unit is not "shorter than the unit"."""
    exact = note(45, 1.0, 1.0 + 0.170)

    assert exact.duration <= 0.170
    assert count_short_notes([exact], 0.170) == (0, 1)


def test_quantize_does_not_move_an_attack_that_sits_between_two_lines() -> None:
    """A tie is not an improvement: the grid does not know which line was meant."""
    grid = [0.0, 0.12, 0.20, 0.40]
    tie = note(45, 0.16, 0.36)

    moved = quantize_notes([tie], grid, step_s=0.20, max_share=0.30)

    assert moved == {}
    assert tie.start == pytest.approx(0.16)


def test_acceptance_is_measured_on_the_melodic_stems_only() -> None:
    """A hi-hat is shorter than a sixteenth by nature; percussion is not judged."""
    notes = [note(45, index * BEAT + 0.02, index * BEAT + 0.50, velocity=90) for index in range(4)]
    notes += [
        note(42, 1.00, 1.04, stem="drums", velocity=90),
        note(42, 1.06, 1.10, stem="drums", velocity=90),
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis())

    assert stats.stems["drums"]["short_share_after"] == pytest.approx(1.0)
    assert stats.acceptance()["short_notes_share"] == pytest.approx(0.0)
    assert stats.acceptance()["passed"] is True



# --- key filter (owner's --key-filter) ------------------------------------------


def keyed(confidence: float = 0.86, tonic: str = "C", mode: str = "major") -> AnalysisResult:
    """The test grid with a tonality the detector trusts unless told otherwise."""
    return analysis(key=KeyEstimate(tonic=tonic, mode=mode, confidence=confidence))


def filter_settings(mode: str) -> HumanizeSettings:
    return HumanizeSettings(key_filter=mode)


def test_the_scale_keeps_the_blues_and_the_dorian_colour_tones() -> None:
    """A blue note is played on purpose: it must not be called a mistake."""
    major = key_scale_pitch_classes("C", "major")
    assert major == frozenset({0, 2, 3, 4, 5, 6, 7, 9, 10, 11})
    assert 3 in major and 6 in major and 10 in major      # b3, b5, b7
    assert 1 not in major and 8 not in major              # Db and Ab stay outside

    minor = key_scale_pitch_classes("A", "minor")
    # A natural minor (A B C D E F G) plus the dorian F#: no Ab, no C#.
    assert minor == frozenset({9, 11, 0, 2, 4, 5, 6, 7})
    assert 8 not in minor and 1 not in minor
    assert key_scale_pitch_classes("H", "major") == frozenset()


def test_safe_key_filter_keeps_a_blues_note_that_was_played() -> None:
    """A long, loud Eb under a C major song is the blue third, not an artefact."""
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(64, 0.50, 0.90, stem="other", velocity=100),
        note(67, 1.00, 1.40, stem="other", velocity=100),
        note(63, 1.50, 1.90, stem="other", velocity=110),
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("safe"))

    assert not notes[3].rejected
    assert stats.key_filter["applied"] is True
    assert stats.key_filter["removed_total"] == 0


def test_safe_key_filter_drops_a_short_quiet_note_outside_the_scale() -> None:
    """60 ms at velocity 40 is debris, and it is not even in the key."""
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(64, 0.50, 0.90, stem="other", velocity=104),
        note(67, 1.00, 1.40, stem="other", velocity=98),
        note(61, 1.50, 1.56, stem="other", velocity=40),
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("safe"))

    assert notes[3].rejected and notes[3].reject_reason == REASON_OUT_OF_KEY
    assert stats.key_filter["removed_total"] == 1
    removed = stats.key_filter["removed"][0]
    assert removed["pitch"] == 61 and removed["stem"] == "other"
    assert removed["start"] == pytest.approx(1.50, abs=1e-3)


def test_safe_key_filter_keeps_a_loud_passing_tone() -> None:
    """Short but loud: somebody played it, so `safe` leaves it alone."""
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(64, 0.50, 0.90, stem="other", velocity=100),
        note(67, 1.00, 1.40, stem="other", velocity=100),
        note(61, 1.50, 1.56, stem="other", velocity=110),
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("safe"))

    assert not notes[3].rejected
    assert stats.key_filter["removed_total"] == 0


def test_strict_key_filter_drops_every_note_outside_the_scale() -> None:
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(61, 0.50, 0.90, stem="other", velocity=120),      # Db, long and loud
        note(61, 1.50, 1.56, stem="other", velocity=40),       # Db, short and quiet
        note(63, 1.90, 2.30, stem="other", velocity=100),      # Eb: blue third
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("strict"))

    assert [item.rejected for item in notes] == [False, True, True, False]
    assert stats.key_filter["removed_total"] == 2
    assert stats.key_filter["per_stem"] == {"other": 2}


def test_a_doubtful_key_filters_nothing_and_says_so() -> None:
    """Confidence 0.4: neither mode may delete a note on a guess."""
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(61, 0.50, 0.90, stem="other", velocity=120),
    ]

    stats = humanize(
        notes, bpm=BPM, analysis=keyed(confidence=0.40), settings=filter_settings("strict")
    )

    assert all(not item.rejected for item in notes)
    assert stats.key_filter["applied"] is False
    assert stats.key_filter["removed_total"] == 0
    assert any("уверенностью" in warning for warning in stats.warnings)


def test_the_key_filter_is_off_by_default() -> None:
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(61, 0.50, 0.56, stem="other", velocity=40),
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed())

    assert stats.key_filter == {
        "mode": "off",
        "applied": False,
        "tonic": None,
        "key_mode": None,
        "confidence": None,
        "scale": [],
        "removed_total": 0,
        "per_stem": {},
        "removed": [],
        "flagged_total": 0,
        "per_stem_flagged": {},
        "flagged": [],
        "warning": None,
    }
    # The blip still goes — but as debris, not as a wrong note.
    assert notes[1].rejected and notes[1].reject_reason == REASON_SHORT_QUIET


def test_the_key_filter_needs_an_analysis() -> None:
    notes = [note(61, 0.5, 0.9, velocity=120)]

    stats = humanize(notes, bpm=BPM, settings=filter_settings("strict"))

    assert not notes[0].rejected
    assert any("тональность неизвестна" in warning for warning in stats.warnings)


def test_the_key_filter_leaves_percussion_alone() -> None:
    """A drum map is not a melody: the kit is never filtered by key."""
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(61, 0.50, 0.56, stem="other", velocity=40),
        note(42, 1.00, 1.04, stem="drums", velocity=40),
        note(42, 1.20, 1.24, stem="drums", velocity=90),
    ]

    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("strict"))

    assert all(not item.rejected for item in notes if item.stem == "drums")
    assert stats.key_filter["per_stem"] == {"other": 1}


def test_filter_by_key_can_be_called_on_its_own() -> None:
    notes = [
        note(60, 0.0, 0.4, velocity=100),
        note(61, 0.5, 0.9, velocity=100),
        note(62, 1.0, 1.4, velocity=100),
    ]

    report = filter_by_key(
        notes, mode="strict", unit_s=0.17, key=KeyEstimate("C", "major", 0.9)
    )

    assert report.applied and report.removed_total == 1
    assert report.removed[0]["pitch"] == 61
    assert [item.rejected for item in notes] == [False, True, False]


def test_the_key_filter_block_is_written_to_the_sidecar(tmp_path: Path) -> None:
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(64, 0.50, 0.90, stem="other", velocity=104),
        note(61, 1.50, 1.56, stem="other", velocity=40),
    ]
    stats = humanize(notes, bpm=BPM, analysis=keyed(), settings=filter_settings("safe"))

    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    block = payload["key_filter"]
    assert block["mode"] == "safe"
    assert block["tonic"] == "C" and block["key_mode"] == "major"
    assert block["removed_total"] == 1
    assert block["removed"][0]["pitch"] == 61
    assert "outside the scale" not in json.dumps(block)


def test_the_summary_mentions_the_key_filter_when_it_ran() -> None:
    notes = [
        note(60, 0.00, 0.40, stem="other", velocity=100),
        note(64, 0.50, 0.90, stem="other", velocity=104),
        note(61, 1.50, 1.56, stem="other", velocity=40),
    ]

    line = humanize(
        notes, bpm=BPM, analysis=keyed(), settings=filter_settings("safe")
    ).summary_line()

    assert "вне лада убрано 1" in line


def test_key_filter_flag_defaults_to_off_and_accepts_every_mode() -> None:
    assert build_parser().parse_args(["run", "song.mp3"]).key_filter is None
    for mode in KEY_FILTER_MODES:
        args = build_parser().parse_args(["run", "song.mp3", "--key-filter", mode])
        assert args.key_filter == mode


def test_settings_carry_the_key_filter_mode(tmp_path: Path) -> None:
    settings = Settings.from_cli(out=tmp_path, key_filter="strict")

    assert settings.humanize.key_filter == "strict"
    settings.validate()


@pytest.mark.parametrize("changes", [{"key_filter": "always"}, {"key_confidence_min": 1.5}])
def test_key_filter_settings_reject_impossible_values(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(**changes)


# --- CLI and pipeline wiring ----------------------------------------------------


def test_quantize_flag_defaults_to_off() -> None:
    args = build_parser().parse_args(["run", "song.mp3"])

    assert args.quantize is None


@pytest.mark.parametrize("mode", QUANTIZE_MODES)
def test_quantize_flag_accepts_every_mode(mode: str) -> None:
    args = build_parser().parse_args(["run", "song.mp3", "--quantize", mode])

    assert args.quantize == mode


def test_quantize_flag_rejects_an_unknown_grid(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["run", "song.mp3", "--quantize", "1/4"])

    assert exit_info.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def test_settings_carry_the_quantize_mode(tmp_path: Path) -> None:
    settings = Settings.from_cli(out=tmp_path, quantize="1/8")

    assert settings.humanize.quantize == "1/8"
    settings.validate()


def test_quantize_percussion_flag_defaults_to_kick_snare() -> None:
    args = build_parser().parse_args(["run", "song.mp3"])

    assert args.quantize_percussion is None
    assert HumanizeSettings().quantize_percussion == "kick_snare"
    assert Settings().humanize.quantize_percussion == "kick_snare"


@pytest.mark.parametrize("mode", QUANTIZE_PERCUSSION_MODES)
def test_quantize_percussion_flag_accepts_every_mode(mode: str) -> None:
    args = build_parser().parse_args(["run", "song.mp3", "--quantize-percussion", mode])

    assert args.quantize_percussion == mode
    settings = Settings.from_cli(quantize_percussion=mode)
    assert settings.humanize.quantize_percussion == mode
    settings.validate()


def test_quantize_percussion_flag_rejects_an_unknown_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["run", "song.mp3", "--quantize-percussion", "kick"])

    assert exit_info.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def test_settings_reject_an_unknown_percussion_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(quantize_percussion="kick")
    # The default reaches the whole settings tree and validates.
    settings = Settings(out_dir=tmp_path)
    assert settings.humanize.quantize_percussion == "kick_snare"
    settings.validate()


def test_the_percussion_mode_reaches_the_pipeline_sidecar(tmp_path: Path) -> None:
    """The flag travels: CLI -> Settings -> humanize -> humanize.json."""
    from sunomidi_stemscribe.pipeline import Pipeline

    song = tmp_path / "sample.mp3"
    song.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")
    settings = Settings.from_cli(out=tmp_path / "out", quantize_percussion="all")
    pipeline = Pipeline(settings)

    stats = pipeline.humanize_notes(song, kit_off_the_grid(), analysis=analysis())

    assert stats.percussion_quantize["mode"] == "all"
    payload = json.loads(
        (settings.midi_dir(song) / "humanize.json").read_text(encoding="utf-8")
    )
    assert payload["percussion_quantize"]["families"]["hihat"]["quantized"] == 16


def test_humanize_stage_runs_in_the_pipeline(tmp_path: Path) -> None:
    """The stage is wired between refine and export and writes its sidecar."""
    from sunomidi_stemscribe.pipeline import Pipeline

    song = tmp_path / "sample.mp3"
    song.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")
    settings = Settings(out_dir=tmp_path / "out")
    pipeline = Pipeline(settings)
    notes = [
        note(45, 1.0, 1.18, stem="other", velocity=80),
        note(45, 1.23, 1.40, stem="other", velocity=95),
        note(60, 2.0, 2.6, stem="other", velocity=70),
        note(45, 3.0, 3.2, stem="bass", velocity=70),
    ]

    stats = pipeline.humanize_notes(song, notes, analysis=analysis())

    assert stats.totals["merged_gap"] == 1       # velocities 15 apart: the gap decides
    sidecar = settings.midi_dir(song) / "humanize.json"
    assert sidecar.is_file()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["reference_stem"] in {"bass", "other"}


def test_cli_help_mentions_quantize(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--help"])

    assert "--quantize" in capsys.readouterr().out


def test_cli_help_mentions_the_play_speed_profile(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["midi", "--help"])

    out = capsys.readouterr().out
    assert "--play-speed" in out
    assert "slow" in out and "fast" in out

# --- play speed: the profile of the hands ---------------------------------------

#: The tempo of the owner's second test track; one sixteenth (the unit) is 155 ms.
PLAY_BPM = 96.77
PLAY_UNIT = 60.0 / PLAY_BPM / 4.0


def profile(value: str | float) -> HumanizeSettings:
    """The stage settings as one ``--play-speed`` value leaves them."""
    return HumanizeSettings(play_speed=value)


def test_the_three_profiles_scale_the_tempo_dependent_windows() -> None:
    """slow 1.25, normal 1.0, fast 0.8 — on the windows a hand decides, and only there."""
    slow = thresholds_for(PLAY_BPM, profile("slow"))
    normal = thresholds_for(PLAY_BPM, profile("normal"))
    fast = thresholds_for(PLAY_BPM, profile("fast"))

    assert slow.play_speed_k == pytest.approx(1.25)
    assert normal.play_speed_k == pytest.approx(1.0)
    assert fast.play_speed_k == pytest.approx(0.8)

    assert normal.min_duration_s == pytest.approx(PLAY_UNIT)
    assert slow.min_duration_s == pytest.approx(1.25 * PLAY_UNIT)
    assert fast.min_duration_s == pytest.approx(0.8 * PLAY_UNIT)

    assert slow.merge_gap_s == pytest.approx(1.25 * normal.merge_gap_s)
    assert fast.merge_gap_s == pytest.approx(0.8 * normal.merge_gap_s)

    assert slow.legato_trigger_s == pytest.approx(1.25 * normal.legato_trigger_s)
    assert fast.legato_trigger_s == pytest.approx(0.8 * normal.legato_trigger_s)

    # The carried tail is clamped at the playable 100 ms floor, so ``fast`` lands on
    # the floor instead of 0.8 x 116 ms: the multiplier moves inside the clamp.
    assert slow.legato_tail_s == pytest.approx(1.25 * normal.legato_tail_s)
    assert fast.legato_tail_s == pytest.approx(0.100)


def test_min_gap_and_the_motor_floor_do_not_follow_the_profile() -> None:
    """Two constants describe the body: the 1/32 floor and the 125 ms ceiling."""
    measured = {
        name: thresholds_for(PLAY_BPM, profile(name)) for name in ("slow", "normal", "fast")
    }

    assert {round(item.min_gap_s, 6) for item in measured.values()} == {0.045}
    assert {item.motor_floor_s for item in measured.values()} == {0.125}
    assert measured["slow"].quantize_step_s == measured["fast"].quantize_step_s


def test_a_number_is_a_fine_tuning_between_the_profiles() -> None:
    """``--play-speed 1.15`` is accepted as text or as a float and reported as custom."""
    settings = HumanizeSettings(play_speed=1.15)

    assert settings.play_speed_k() == pytest.approx(1.15)
    assert settings.play_speed_name() == "custom"
    assert HumanizeSettings(play_speed="1.15").play_speed_k() == pytest.approx(1.15)
    # A Russian decimal comma from the command line works as well.
    assert HumanizeSettings(play_speed="1,15").play_speed_k() == pytest.approx(1.15)
    # A number that equals a profile multiplier is that profile.
    assert HumanizeSettings(play_speed=0.8).play_speed_name() == "fast"
    assert thresholds_for(PLAY_BPM, settings).min_duration_s == pytest.approx(
        1.15 * PLAY_UNIT
    )


@pytest.mark.parametrize(
    "value",
    ["turbo", "", "1.15x", 0.0, -1.25, 0.49, 2.51, float("nan"), float("inf"), True],
)
def test_an_impossible_profile_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(play_speed=value)  # type: ignore[arg-type]


def test_the_sidecar_records_the_profile_the_multiplier_and_the_milliseconds(
    tmp_path: Path,
) -> None:
    notes = [note(45, 1.0, 1.2, velocity=80), note(45, 1.45, 1.65, velocity=95)]

    stats = humanize(notes, bpm=PLAY_BPM, analysis=analysis(PLAY_BPM), settings=profile("slow"))
    block = stats.play_speed

    assert block["profile"] == "slow"
    assert block["k"] == pytest.approx(1.25)
    assert block["scaled_ms"]["min_duration"] == pytest.approx(193.8, abs=0.1)
    assert block["scaled_ms"]["legato_trigger"] == pytest.approx(96.9, abs=0.1)
    assert block["normal_ms"]["min_duration"] == pytest.approx(155.0, abs=0.1)
    assert block["physical_ms"]["min_gap"] == pytest.approx(45.0)
    assert block["physical_ms"]["motor_floor"] == pytest.approx(125.0)

    payload = json.loads(
        write_stats(stats, tmp_path / "humanize.json").read_text(encoding="utf-8")
    )
    assert payload["play_speed"]["profile"] == "slow"
    assert payload["thresholds"]["play_speed"] == "slow"
    assert payload["thresholds"]["play_speed_k"] == pytest.approx(1.25)
    assert payload["thresholds"]["min_duration_ms"] == pytest.approx(193.8, abs=0.1)
    assert "профиль slow ×1.25" in stats.summary_line()


def test_the_profile_flag_defaults_to_normal_and_takes_a_number(tmp_path: Path) -> None:
    assert build_parser().parse_args(["run", "song.mp3"]).play_speed is None
    assert HumanizeSettings().play_speed == "normal"
    assert Settings().humanize.play_speed == "normal"

    for value in ("slow", "normal", "fast", "1.15"):
        args = build_parser().parse_args(["run", "song.mp3", "--play-speed", value])
        assert args.play_speed == value

    settings = Settings.from_cli(out=tmp_path, play_speed="1.15")
    assert settings.humanize.play_speed_k() == pytest.approx(1.15)
    settings.validate()


def test_a_bad_play_speed_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    song = tmp_path / "song.mp3"
    song.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")

    code = main(["run", str(song), "--play-speed", "turbo"])

    assert code == EXIT_USAGE
    assert "play_speed" in capsys.readouterr().err


def test_the_profile_reaches_the_pipeline_sidecar(tmp_path: Path) -> None:
    """The flag travels: CLI -> Settings -> humanize -> humanize.json."""
    from sunomidi_stemscribe.pipeline import Pipeline

    song = tmp_path / "sample.mp3"
    song.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")
    settings = Settings.from_cli(out=tmp_path / "out", play_speed="fast")
    notes = [note(45, 1.0, 1.2, velocity=80), note(45, 1.45, 1.65, velocity=95)]

    stats = Pipeline(settings).humanize_notes(song, notes, analysis=analysis())

    assert stats.play_speed["profile"] == "fast"
    payload = json.loads(
        (settings.midi_dir(song) / "humanize.json").read_text(encoding="utf-8")
    )
    assert payload["play_speed"]["k"] == pytest.approx(0.8)


# --- a fast passage keeps its length --------------------------------------------


def test_a_fast_passage_is_not_stretched_by_the_minimum() -> None:
    """A run at 60 ms a step is played that way: the next attack leaves no room.

    Only the last note of the phrase has nothing after it, so only it gets the
    minimum — the four attacks that are followed keep the length the player gave.
    """
    notes = [
        note(60 + index, start, start + 0.040, stem="other", velocity=100)
        for index, start in enumerate((1.00, 1.06, 1.12, 1.18))
    ]

    extended, deleted = enforce_min_duration(notes, min_duration_s=0.120)

    assert deleted == {}
    assert [round(item.duration, 4) for item in notes[:3]] == [0.04, 0.04, 0.04]
    assert notes[3].end == pytest.approx(1.300)
    assert extended == {"other": 1}


def test_a_short_note_with_room_is_still_stretched() -> None:
    notes = [note(60, 1.0, 1.04, stem="other", velocity=100)]

    extended, _deleted = enforce_min_duration(notes, min_duration_s=0.120)

    assert extended == {"other": 1}
    assert notes[0].end == pytest.approx(1.120)


def test_a_chord_is_stretched_as_a_body_not_note_by_note() -> None:
    """Two notes 5 ms apart are one attack: neither caps the other, and each keeps
    the length of its own start — different ends inside a chord are live playing."""
    notes = [
        note(60, 1.000, 1.030, stem="other", velocity=100),
        note(64, 1.005, 1.030, stem="other", velocity=100),
        note(60, 2.000, 2.200, stem="other", velocity=100),
    ]

    extended, _deleted = enforce_min_duration(notes, min_duration_s=0.120)

    assert extended == {"other": 2}
    assert notes[0].end == pytest.approx(1.120)
    assert notes[1].end == pytest.approx(1.125)


# --- density: a busy stem keeps its quiet notes --------------------------------


def dense_run(count: int = 40, step: float = 0.070, velocity: int = 100) -> list[NoteEvent]:
    """A stem attacking every 70 ms — 14 attacks a second, well past the threshold."""
    return [
        note(60, index * step, index * step + 0.040, stem="other", velocity=velocity)
        for index in range(count)
    ]


def test_a_dense_stem_keeps_a_lone_quiet_short_note() -> None:
    """A quiet note between two attacks is a note of the run, not debris."""
    notes = dense_run()
    lonely = note(72, 1.505, 1.535, stem="other", velocity=10)
    notes.append(lonely)

    deleted = drop_quiet_debris(
        notes, min_duration_s=0.155, quiet_velocity=40, dense_rate=8.0
    )

    assert deleted == {}
    assert not lonely.rejected


def test_a_dense_stem_drops_a_quiet_note_buried_in_a_louder_chord() -> None:
    notes = dense_run()
    buried = note(72, 1.475, 1.500, stem="other", velocity=12)
    notes.append(buried)

    deleted = drop_quiet_debris(
        notes, min_duration_s=0.155, quiet_velocity=40, dense_rate=8.0
    )

    assert deleted == {"other": 1}
    assert buried.rejected and buried.reject_reason == REASON_SHORT_QUIET


def test_a_sparse_stem_still_drops_a_short_quiet_note() -> None:
    """At one attack a second the old rule stands: a short quiet blip is debris."""
    notes = [
        note(45, 0.0, 0.40, velocity=100),
        note(47, 1.0, 1.03, velocity=20),
        note(45, 2.0, 2.40, velocity=100),
    ]

    deleted = drop_quiet_debris(
        notes, min_duration_s=0.155, quiet_velocity=40, dense_rate=8.0
    )

    assert deleted == {"bass": 1}
    assert notes[1].rejected


def test_density_is_measured_around_the_note_not_over_the_whole_stem() -> None:
    """The same quiet blip: debris in the sparse intro, a note inside the run."""
    run = [
        note(60, 2.0 + index * 0.070, 2.040 + index * 0.070, stem="other", velocity=100)
        for index in range(20)
    ]
    quiet_intro = note(72, 0.900, 0.930, stem="other", velocity=10)
    quiet_run = note(74, 2.315, 2.345, stem="other", velocity=10)
    notes = [note(55, 0.0, 0.500, stem="other", velocity=100), quiet_intro, *run, quiet_run]

    deleted = drop_quiet_debris(
        notes,
        min_duration_s=0.155,
        quiet_velocity=40,
        dense_rate=8.0,
        density_window_s=0.5,
    )

    assert deleted == {"other": 1}
    assert quiet_intro.rejected
    assert not quiet_run.rejected


def test_a_dense_part_is_measured_between_its_attacks() -> None:
    assert attack_density(dense_run()) == pytest.approx(39 / (39 * 0.070), rel=1e-3)
    assert attack_density([]) == 0.0
    assert attack_density([note(60, 1.0, 1.2)]) == 0.0


# --- split by note length (--split-duration) -----------------------------------


def dense_other(*, long_at: tuple[int, ...] = (0, 4), step: float = 0.25) -> list[NoteEvent]:
    """A busy ``other``: twelve attacks four a second, a couple of them held.

    The held ones (1.2 s) are the accompaniment the owner hears, the 80 ms ones
    become 170 ms after MIN_DUR — both sides of any line in between.
    """
    return [
        note(
            60 + index,
            index * step,
            index * step + (1.2 if index in long_at else 0.08),
            stem="other",
            velocity=100,
        )
        for index in range(12)
    ]


def split_auto() -> HumanizeSettings:
    """The stage's settings with ``--split-duration auto`` on."""
    return HumanizeSettings(split_duration="auto")


def test_split_by_duration_divides_a_strum_by_its_median_length() -> None:
    """A chord goes whole: the median 100 ms makes the 395 ms top voice a melody too."""
    notes = [
        note(60, 1.000, 1.100, stem="other"),
        note(64, 1.005, 1.400, stem="other"),   # held top voice of the same strum
        note(67, 1.010, 1.110, stem="other"),
    ]

    report = split_by_duration(notes, 0.232)

    assert [item.stem for item in notes] == ["other.lead"] * 3
    assert (report.acc, report.lead) == (0, 3)
    assert report.as_dict()["chords"] == {"total": 1, "torn_without_grouping": 1}


def test_split_by_duration_sends_the_long_notes_to_the_accompaniment() -> None:
    notes = [
        note(60, 1.0, 1.6, stem="other"),
        note(64, 1.0, 1.6, stem="other"),
        note(67, 1.5, 1.56, stem="other"),
    ]

    report = split_by_duration(notes, 0.232)

    assert [item.stem for item in notes] == ["other.acc", "other.acc", "other.lead"]
    assert (report.acc, report.lead) == (2, 1)
    assert report.would_tear == 0  # both chords are one length on each side


def test_split_by_duration_only_touches_the_stems_it_is_given() -> None:
    notes = [note(40, 0.0, 1.0, stem="bass"), note(60, 0.0, 1.0, stem="other")]

    split_by_duration(notes, 0.232, stems=["other"])

    assert [item.stem for item in notes] == ["bass", "other.acc"]


def test_split_by_duration_ignores_rejected_notes() -> None:
    notes = [
        note(60, 0.0, 1.0, stem="other"),
        note(64, 0.0, 0.1, stem="other", rejected=True),
    ]

    report = split_by_duration(notes, 0.232)

    assert (report.acc, report.lead) == (1, 0)
    assert notes[1].stem == "other" and notes[1].rejected


def test_the_split_is_off_by_default() -> None:
    notes = dense_other()

    stats = humanize(notes, bpm=BPM)

    assert {item.stem for item in notes} == {"other"}
    assert stats.split["mode"] == "off"
    assert stats.split["enabled"] is False
    assert (stats.split["acc"], stats.split["lead"]) == (0, 0)
    assert "деление по длине" not in stats.summary_line()


def test_auto_splits_a_dense_stem_at_one_and_a_half_sixteenths() -> None:
    """88.24 BPM: a unit is 170 ms, so the line is 255 ms — the held chords go to acc."""
    notes = dense_other()

    stats = humanize(notes, bpm=BPM, settings=split_auto())

    assert stats.split["mode"] == "auto"
    assert stats.split["enabled"] is True
    assert stats.split["threshold_ms"] == pytest.approx(255.0, abs=0.5)
    assert (stats.split["acc"], stats.split["lead"]) == (2, 10)
    held = sorted(item.start for item in notes if item.stem == "other.acc")
    assert held == [pytest.approx(0.0), pytest.approx(1.0)]


def test_an_explicit_threshold_is_taken_as_milliseconds() -> None:
    """``100`` is 100 ms, not a mode and not clamped: every 170 ms note is long."""
    notes = dense_other()

    stats = humanize(notes, bpm=BPM, settings=HumanizeSettings(split_duration=100))

    assert stats.split["mode"] == "100"
    assert stats.split["threshold_ms"] == 100.0
    assert (stats.split["acc"], stats.split["lead"]) == (12, 0)


def test_bass_and_the_kit_are_never_divided() -> None:
    """A bass is one line by definition and a hit has no ``.acc`` to give."""
    notes = [
        *(
            note(40, index * 0.25, index * 0.25 + (1.0 if index % 3 == 0 else 0.06), velocity=100)
            for index in range(12)
        ),
        *(
            note(36, index * 0.25, index * 0.25 + 0.05, stem="drums", velocity=110)
            for index in range(12)
        ),
    ]

    stats = humanize(notes, bpm=BPM, settings=split_auto())

    assert {item.stem for item in notes} == {"bass", "drums"}
    assert stats.split["applied"] is False
    assert stats.split["stems"] == {}
    assert stats.split["warnings"]


def test_a_sparse_stem_is_left_whole_with_a_reason() -> None:
    """One attack a second is a solo line already: nothing to divide."""
    notes = [
        note(60 + index, index * 1.0, index * 1.0 + (1.2 if index % 2 else 0.08), stem="other",
             velocity=100)
        for index in range(6)
    ]

    stats = humanize(notes, bpm=BPM, settings=split_auto())

    assert {item.stem for item in notes} == {"other"}
    assert stats.split["applied"] is False
    assert "плотнее 2 атак/с" in stats.split["warnings"][0]


def test_the_split_is_written_into_the_sidecar(tmp_path: Path) -> None:
    notes = dense_other()

    stats = humanize(notes, bpm=BPM, settings=split_auto())
    payload = json.loads(
        write_stats(stats, tmp_path / "midi" / "humanize.json").read_text(encoding="utf-8")
    )

    block = payload["split"]
    assert block["enabled"] is True and block["applied"] is True
    assert block["mode"] == "auto"
    assert block["threshold_ms"] == pytest.approx(255.0, abs=0.5)
    assert (block["acc"], block["lead"]) == (2, 10)
    assert block["stems"]["other"]["attack_rate"] == pytest.approx(4.0, abs=0.01)
    assert block["chords"]["torn_without_grouping"] == 0


def test_the_summary_line_names_the_two_halves() -> None:
    stats = humanize(dense_other(), bpm=BPM, settings=split_auto())

    line = stats.summary_line()

    assert "деление по длине (auto, порог" in line
    assert "аккомпанемент 2, мелодия 10" in line


def test_a_sparse_run_does_not_get_a_split_line() -> None:
    notes = [note(60 + index, index * 1.0, index * 1.0 + 0.5, stem="other") for index in range(6)]

    line = humanize(notes, bpm=BPM, settings=split_auto()).summary_line()

    assert "деление по длине (auto) не применялось" in line

# --- split by a weighted score (--split-basis weights) -------------------------


def weighted_mix() -> list[NoteEvent]:
    """Eight three-voice pads, then sixteen single-voice melody notes.

    The pads are long and polyphonic (high body score); the melody notes are short,
    single-voice, louder and higher (low body score).  The two blocks do not overlap
    in time, so the polyphony of a melody note is exactly zero.
    """
    notes: list[NoteEvent] = []
    for index in range(8):
        start = index * 1.5
        for pitch in (48, 52, 55):
            notes.append(note(pitch, start, start + 1.2, stem="other", velocity=70))
    for index in range(16):
        start = 13.0 + index * 0.25
        notes.append(
            note(72 + index % 7, start, start + 0.12, stem="other", velocity=110)
        )
    return notes


def weights_settings() -> HumanizeSettings:
    """The stage's settings with ``--split-basis weights`` on."""
    return HumanizeSettings(split_basis="weights")


def test_overlap_polyphony_counts_a_chord_but_not_a_butt_joint() -> None:
    chord = [note(60, 0.0, 1.0), note(64, 0.05, 0.95), note(67, 0.1, 0.9)]
    line = [note(60, 0.0, 0.5), note(64, 0.5, 1.0)]
    thirty_ms = [note(60, 0.0, 0.30), note(64, 0.27, 0.60)]

    assert overlap_polyphony(chord) == [2, 2, 2]
    assert overlap_polyphony(line) == [0, 0]      # a joint is not a chord
    assert overlap_polyphony(thirty_ms) == [1, 1]  # 30 ms of shared sound is a chord


def test_kmeans_is_deterministic_and_orders_centroids_by_duration() -> None:
    vectors = [
        [0.05, 0.10], [0.06, 0.10], [0.07, 0.00],
        [0.35, 0.30], [0.36, 0.30], [0.33, 0.20],
    ]

    first = kmeans_vectors(vectors, 2)
    second = kmeans_vectors(vectors, 2)

    assert first == second
    labels, centres = first
    assert centres[0][0] < centres[1][0]
    assert all(vectors[index][0] < 0.30 for index, label in enumerate(labels) if label == 0)


def test_the_weighted_split_names_the_pad_and_the_lead_from_the_centroids() -> None:
    """The centroid, not a rank, names the cluster.

    The 1.2 s three-voice chords separate into their body (long, top voice 0 — the
    two lower notes of each chord) and their upper note; the upper note sits low, so
    it is a chord tone, while the short high line is the lead: high top voice *and*
    high register, exactly the owner's rule.
    """
    notes = weighted_mix()

    report = split_by_weights(notes, bpm=BPM, settings=weights_settings())

    assert report.mode == "weights" and report.applied is True
    assert set(report.tracks) == {"other.pad", "other.chords", "other.lead"}
    assert {item.stem for item in notes} == {"other.pad", "other.chords", "other.lead"}
    stem = report.stems["other"]
    assert stem["k"] == 3
    pad = next(item for item in stem["clusters"] if item["kind"] == "pad")
    lead = next(item for item in stem["clusters"] if item["kind"] == "lead")
    chords = next(item for item in stem["clusters"] if item["kind"] == "chords")
    assert pad["mean"]["duration_ms"] > lead["mean"]["duration_ms"]
    assert pad["mean"]["polyphony"] == pytest.approx(2.0)
    assert lead["mean"]["polyphony"] == pytest.approx(0.0)
    assert pad["centroid"]["duration"] > lead["centroid"]["duration"]
    assert pad["centroid"]["polyphony"] > lead["centroid"]["polyphony"]
    # The lead's top-voice vote is 1 on a high register; the pad's body never is the
    # upper voice of its stack, and the upper note of a *low* chord is still a chord.
    assert lead["centroid"]["top_voice"] == pytest.approx(1.0)
    assert pad["centroid"]["top_voice"] == pytest.approx(0.0)
    assert lead["centroid"]["register"] > chords["centroid"]["register"]
    assert chords["mean"]["top_voice"] == pytest.approx(1.0)
    assert set(pad["centroid"]) == set(SPLIT_FEATURES)


def test_the_weighted_split_leaves_one_track_when_the_spread_is_small() -> None:
    notes = [
        note(60, index * 0.4, index * 0.4 + 0.2, stem="other", velocity=90)
        for index in range(20)
    ]

    report = split_by_weights(notes, bpm=BPM, settings=weights_settings())

    assert report.applied is False
    assert report.tracks == {}
    assert report.stems["other"]["k"] == 1
    assert report.stems["other"]["reason"]
    assert {item.stem for item in notes} == {"other"}


def test_polyphony_is_capped_at_a_four_voice_chord_and_five_voices_are_flagged() -> None:
    notes = [
        *(
            note(pitch, 0.0, 1.0, stem="other", velocity=80)
            for pitch in (48, 55, 60, 64, 67)
        ),
        *(
            note(72, 2.0 + index * 0.5, 2.1 + index * 0.5, stem="other", velocity=100)
            for index in range(8)
        ),
    ]

    report = split_by_weights(notes, bpm=BPM, settings=weights_settings())

    polyphony = report.polyphony
    assert polyphony["single"] == 8
    assert polyphony["two_plus"] == 5
    assert polyphony["overload"]["notes"] == 5
    assert polyphony["overload"]["stacks"] == 1
    assert polyphony["overload"]["register_spread_semitones"]["max"] == 19.0
    # Five voices are one overloaded stack, but the feature does not grow past 1:
    # the cluster's polyphony centroid is 1.0, not 5/3.
    assert report.stems["other"]["overload"]["notes"] == 5
    pad = next(
        item for item in report.stems["other"]["clusters"] if item["kind"] == "pad"
    )
    assert pad["centroid"]["polyphony"] == pytest.approx(1.0)


def test_humanize_runs_the_weighted_split_and_writes_its_clusters() -> None:
    notes = weighted_mix()

    stats = humanize(notes, bpm=BPM, settings=weights_settings())

    assert stats.split["mode"] == "weights"
    assert stats.split["applied"] is True
    assert stats.split["weights"]["duration"] == pytest.approx(0.30)
    assert stats.split["weights"]["top_voice"] == pytest.approx(0.25)
    assert stats.split["weights"]["metrical_position"] == pytest.approx(0.05)
    assert stats.split["basis"] == "raw"
    assert stats.split["harmony_ms"] == pytest.approx(85.0, abs=0.5)
    assert set(stats.split["tracks"]) <= {"other.pad", "other.chords", "other.lead"}
    assert sum(stats.split["tracks"].values()) == len(notes)
    assert "деление по весам" in stats.summary_line()


def test_the_weighted_split_is_written_into_the_sidecar(tmp_path: Path) -> None:
    stats = humanize(weighted_mix(), bpm=BPM, settings=weights_settings())
    payload = json.loads(
        write_stats(stats, tmp_path / "midi" / "humanize.json").read_text(encoding="utf-8")
    )

    block = payload["split"]
    assert block["mode"] == "weights" and block["enabled"] is True
    assert block["polyphony"]["single"] > 0
    assert block["polyphony"]["by_count"]
    clusters = block["stems"]["other"]["clusters"]
    assert {item["name"] for item in clusters} == {
        "other.pad", "other.chords", "other.lead",
    }
    assert all("centroid" in item and "score" in item["mean"] for item in clusters)
    # The score is only a diagnostic column now, not the base of the split.
    assert block["stems"]["other"]["score"]["mean"] > 0.0


def test_a_sparse_stem_is_not_divided_by_the_weighted_base() -> None:
    notes = [
        note(60 + index, index * 1.0, index * 1.0 + 0.1, stem="other")
        for index in range(6)
    ]

    stats = humanize(notes, bpm=BPM, settings=weights_settings())

    assert stats.split["mode"] == "weights"
    assert stats.split["applied"] is False
    assert stats.split["warnings"]
    assert {item.stem for item in notes} == {"other"}


# --- the features are read on the raw notes (owner's correction of 29.12.2026) --


def centroid(**values: float) -> list[float]:
    """A normalised centroid vector in :data:`SPLIT_FEATURES` order, zeros by default."""
    return [float(values.get(name, 0.0)) for name in SPLIT_FEATURES]


def test_top_voice_is_the_upper_note_of_a_stack_and_never_the_bass() -> None:
    """The highest note of every sounding stack is the line; the bass never votes."""
    chord = [note(72, 0.20, 0.90, stem="other"), note(60, 0.0, 1.0, stem="other"),
             note(67, 0.0, 1.0, stem="other")]
    stack = [note(36, 0.0, 1.0, stem="bass"), note(48, 0.0, 1.0, stem="bass")]

    index = RawFeatureIndex(
        [*chord, *stack], bpm=BPM, settings=HumanizeSettings(split_basis="weights")
    )

    assert [index.row(item).top_voice for item in chord] == [1.0, 0.0, 0.0]
    # Two bass notes are still one line: nothing sounds under a bass, so it never
    # claims the melody of a stack it does not have.
    assert [index.row(item).top_voice for item in stack] == [0.0, 0.0]


def test_top_voice_flags_a_lone_note_as_the_top_of_its_own_stack() -> None:
    notes = [note(60, 0.0, 0.5), note(64, 1.0, 1.5)]

    flags = top_voice_flags(notes, [[], []])

    assert flags == [1.0, 1.0]


def test_polyphony_and_duration_are_measured_before_the_profile_stretches_a_tail() -> None:
    """A single line stays a single line whatever the play-speed profile does.

    Twelve short notes 250 ms apart: LEGATO and MIN_DUR stretch each of them past the
    distance to the next attack, so read *after* normalisation they all overlap and
    the stem looks polyphonic (that is how 13.7 voices appeared in a pad cluster).  On
    the raw text they share no sound at all, and the split must report 0.
    """
    notes = [
        note(60 + index % 5, index * 0.25, index * 0.25 + 0.06, stem="other", velocity=90)
        for index in range(12)
    ]

    stats = humanize(
        notes, bpm=BPM, settings=HumanizeSettings(split_basis="weights", play_speed=1.5)
    )

    stem = stats.split["stems"]["other"]
    assert stem["mean_polyphony"] == pytest.approx(0.0)
    assert stem["mean_voices"] == pytest.approx(1.0)      # one note, one voice
    assert stem["sounding_voices"] == pytest.approx(1.0)  # ...and it is alone on the ear
    assert stats.split["polyphony"]["single"] == 12
    assert stats.split["polyphony"]["two_plus"] == 0
    # ...while the notes really are heard longer than they were transcribed: the
    # stretch is real, it is just not a voice.
    assert max(item.duration for item in notes) > 0.06


def test_a_merged_press_is_clustered_by_its_longest_fragment() -> None:
    """MERGE folds a fragment away; the press answers with the longest fragment's row.

    The keeper here is the *short* fragment (it attacks first), so the inheritance rule
    is what the test sees: without it the press would be clustered as a 50 ms blip.
    """
    blip = note(60, 0.0, 0.05, stem="other", velocity=90)
    held = note(60, 0.06, 0.66, stem="other", velocity=92)
    later = note(64, 1.00, 1.05, stem="other", velocity=90)
    notes = [blip, held, later]

    index = RawFeatureIndex(notes, bpm=BPM, settings=HumanizeSettings(split_basis="weights"))
    merge_fragments(notes, gap_s=0.10, features=index)

    assert held.rejected is True
    assert index.row(blip).duration == pytest.approx(0.05)
    # ...but the press is clustered as the 600 ms note it really is, not the blip.
    assert index.row_for(blip).duration == pytest.approx(0.60)
    assert index.row_for(later).duration == pytest.approx(0.05)


def test_a_two_cluster_split_is_named_by_the_axis_that_separates_it() -> None:
    """k = 2: a length gap reads pad/chords, a top-voice gap reads lead/chords."""
    long_body = centroid(duration=0.90, top_voice=0.05, register=0.30, polyphony=0.8)
    short_figure = centroid(duration=0.10, top_voice=0.20, register=0.60, polyphony=0.4)
    line = centroid(duration=0.30, top_voice=0.95, register=0.85, polyphony=0.2)
    under = centroid(duration=0.32, top_voice=0.10, register=0.55, polyphony=0.5)

    assert cluster_kinds([long_body, short_figure]) == ["pad", "chords"]
    assert cluster_kinds([under, line]) == ["chords", "lead"]


def test_cluster_kinds_names_the_upper_low_note_a_chord_tone_not_a_lead() -> None:
    """``lead`` needs the high register as well as the high top voice (owner's rule)."""
    body = centroid(duration=1.0, top_voice=0.0, register=0.1, polyphony=0.7)
    upper = centroid(duration=1.0, top_voice=1.0, register=0.2, polyphony=0.7)
    line = centroid(duration=0.1, top_voice=1.0, register=0.9, polyphony=0.0)

    assert cluster_kinds([body, upper, line]) == ["pad", "chords", "lead"]


# --- drop short (--drop-short) -------------------------------------------------

#: At :data:`BPM` (88.24) the unit is 170 ms, so ``safe`` deletes below 85 ms and
#: ``strict`` below 170 ms.
SAFE_S = 0.085
STRICT_S = 0.170
#: The sweep's vertical window: an eighth of the unit — 21 ms at 88.24 BPM.
DROP_CHORD_WINDOW_S = 0.02125


def sweep(notes: list[NoteEvent], mode: str = "safe", threshold: float | None = None):
    """``drop_short_notes`` with the production window at the test tempo."""
    if threshold is None:
        threshold = {"safe": SAFE_S, "strict": STRICT_S, "off": None}[mode]
    return drop_short_notes(
        notes,
        mode=mode,
        threshold_s=threshold,
        chord_window_s=DROP_CHORD_WINDOW_S,
    )


def test_safe_drops_a_sixty_ms_note_and_never_touches_a_hat() -> None:
    """A 60 ms melodic note is a click; a 40 ms hi-hat is a stroke, not a note.

    The owner's first rule of the sweep: the length of a hit is not the length of a
    note, so percussion is skipped whole — the 326 hat hits of the test recording are
    all "too short" by a sixteenth floor and none of them is debris.
    """
    short = note(60, 1.00, 1.06, stem="other")
    hat = note(42, 1.00, 1.04, stem="drums")

    report = sweep([short, hat])

    assert short.rejected is True
    assert short.reject_reason == REASON_DROP_SHORT
    assert hat.rejected is False
    assert report.per_stem == {"other": 1}
    assert report.removed_total == 1
    assert report.removed[0]["duration_ms"] == pytest.approx(60.0, abs=0.1)


def test_safe_keeps_a_tremolo_run_however_short_its_notes_are() -> None:
    """Three equal steps of one pitch are a technique, not debris — the whole run stays.

    The motor ceiling already protects this shape from being folded into one press;
    the sweep must protect the other end of the same technique, or a deliberate shake
    would be erased note by note.  A run of the *same* short notes with unequal steps
    is not a tremolo and goes.
    """
    even = [
        note(60, 1.00 + index * 0.080, 1.00 + index * 0.080 + 0.040, stem="other")
        for index in range(4)
    ]
    uneven = [
        note(62, 2.00, 2.04, stem="other"),
        note(62, 2.050, 2.090, stem="other"),
        note(62, 2.200, 2.240, stem="other"),
    ]

    report = sweep([*even, *uneven])

    assert accepted(even) == even
    assert report.kept_tremolo == {"other": 4}
    assert accepted(uneven) == []
    assert report.per_stem == {"other": 3}


def test_safe_keeps_a_chord_whose_inner_voice_is_short() -> None:
    """A chord is a body: its 45 ms inner string stays with the 200 ms root.

    Judged note by note, the third of a strum is the shortest thing in the bar and
    would be deleted, leaving a two-note "chord" in the DAW.  The owner's rule is that
    the chord matters as a whole — so every voice within the vertical window of the
    first attack is protected, and only a short note that stands alone goes.
    """
    root = note(60, 1.000, 1.200, stem="other")
    inner = note(64, 1.005, 1.050, stem="other")
    alone = note(67, 1.500, 1.560, stem="other")

    report = sweep([root, inner, alone])

    assert inner.rejected is False
    assert root.rejected is False
    assert alone.rejected is True
    assert report.kept_chord == {"other": 1}
    assert report.per_stem == {"other": 1}


def test_a_same_pitch_pair_is_not_a_chord_and_does_not_shelter_a_blip() -> None:
    """Two notes of one pitch are a duplicate, not a chord — the sweep is not fooled."""
    first = note(60, 1.000, 1.060, stem="other")
    second = note(60, 1.005, 1.065, stem="other")

    report = sweep([first, second])

    assert accepted([first, second]) == []
    assert report.kept_chord == {}
    assert report.per_stem == {"other": 2}


def test_strict_drops_a_120_ms_note_that_safe_keeps() -> None:
    """120 ms is longer than half a sixteenth (85 ms) and shorter than the unit."""
    gentle = [note(60, 1.00, 1.12, stem="other")]
    harsh = [note(60, 1.00, 1.12, stem="other")]

    safe_report = sweep(gentle, mode="safe")
    strict_report = sweep(harsh, mode="strict")

    assert safe_report.removed_total == 0
    assert accepted(gentle) == gentle
    assert strict_report.removed_total == 1
    assert harsh[0].reject_reason == REASON_DROP_SHORT
    assert strict_report.threshold_ms == pytest.approx(170.0, abs=0.5)


def test_off_drops_nothing_and_a_typo_is_a_usage_error() -> None:
    """``off`` keeps the text exactly as the earlier stages left it."""
    notes = [note(60, 1.00, 1.01, stem="other"), note(42, 1.00, 1.005, stem="drums")]

    report = sweep(notes, mode="off")

    assert accepted(notes) == notes
    assert report.applied is False
    assert report.removed_total == 0
    with pytest.raises(ValueError, match="drop_short"):
        sweep(notes, mode="hard", threshold=0.1)


def test_the_sweep_threshold_is_a_share_of_the_song_unit_at_any_tempo() -> None:
    """"Short" is half a sixteenth for ``safe`` and a whole one for ``strict``, at BPM.

    At the tempo of the record the owner heard (96.77) that is 77.5 ms and 155 ms — the
    numbers of his complaint; at 60 BPM the same rule is 125 ms and 250 ms.  ``off``
    has no threshold at all, and the profiles of the hands do not move it: a slow
    player's minimum note is longer, but a click is a click.
    """
    assert HumanizeSettings().drop_short == "safe"
    assert thresholds_for(96.77).drop_short_s == pytest.approx(0.0775, abs=0.0005)
    assert thresholds_for(96.77, drop_short="strict").drop_short_s == pytest.approx(
        0.155, abs=0.001
    )
    assert thresholds_for(96.77, drop_short="off").drop_short_s is None
    assert thresholds_for(60.0).drop_short_s == pytest.approx(0.125, abs=0.001)
    assert thresholds_for(
        96.77, HumanizeSettings(play_speed=1.5)
    ).drop_short_s == pytest.approx(0.0775, abs=0.0005)
    assert thresholds_for(96.77).as_dict()["drop_short_ms"] == pytest.approx(77.5, abs=0.1)


def test_the_sweep_runs_last_and_its_sidecar_keeps_the_evidence(tmp_path: Path) -> None:
    """A fast run survives MERGE, LEGATO and MIN_DUR with 60 ms notes, then goes.

    The run attacks every 60 ms, so neither the legato carry nor the stretch has room
    to hold a note any longer than the distance to the next attack — that is exactly
    the case the sweep exists for, and it can only be judged after the two rules that
    would have saved a slower note.  ``humanize.json`` then lists every dropped note.
    """
    run = [
        note(60 + index, 1.00 + index * 0.06, 1.00 + index * 0.06 + 0.04, stem="other", velocity=96)
        for index in range(4)
    ]
    closing = note(55, 1.24, 1.80, stem="other", velocity=96)
    held = note(48, 0.00, 1.00, stem="other", velocity=96)
    notes = [held, *run, closing]

    stats = humanize(notes, bpm=BPM)

    assert accepted(run) == []
    assert closing.rejected is False and held.rejected is False
    assert stats.drop_short["mode"] == "safe"
    assert stats.drop_short["applied"] is True
    assert stats.drop_short["threshold_ms"] == pytest.approx(85.0, abs=0.3)
    assert stats.drop_short["per_stem"] == {"other": 4}
    assert stats.stems["other"]["dropped_short"] == 4
    assert stats.totals["dropped_short"] == 4

    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))
    block = payload["drop_short"]
    assert block["removed_total"] == 4
    assert len(block["removed"]) == 4
    assert block["chord_window_ms"] == pytest.approx(21.3, abs=0.5)
    assert payload["thresholds"]["drop_short_ms"] == pytest.approx(85.0, abs=0.3)
    assert all(note_.reject_reason == REASON_DROP_SHORT for note_ in run)


def test_a_note_saved_by_the_merge_legato_or_stretch_is_never_dropped() -> None:
    """The sweep deletes only what the earlier rules could not save (owner's rule 5).

    A 40 ms blip and its continuation 30 ms later are one press after MERGE; LEGATO
    then carries the press to the next attack.  Even in ``strict`` — where anything
    under the unit goes — the saved note stays, because by the time the sweep looks it
    is a whole sixteenth long.
    """
    blip = note(60, 1.00, 1.04, stem="other", velocity=96)
    tail = note(60, 1.07, 1.12, stem="other", velocity=98)
    later = note(67, 1.30, 1.80, stem="other", velocity=96)

    stats = humanize([blip, tail, later], bpm=BPM, drop_short="strict")

    assert stats.drop_short["removed_total"] == 0
    assert accepted([blip, tail, later]) == [blip, later]
    # Stretched to exactly the run's own threshold by LEGATO/MIN_DUR, not to my constant.
    assert blip.duration >= thresholds_for(BPM, drop_short="strict").drop_short_s - 1e-6


def test_the_sweep_skips_percussion_whole_whatever_the_caller_asks() -> None:
    """``stems`` cannot talk the sweep into shortening the kit."""
    hits = [note(pitch, 1.00 + index * 0.25, 1.00 + index * 0.25 + 0.03, stem="drums")
            for index, pitch in enumerate((36, 38, 42, 42))]

    report = drop_short_notes(
        hits, mode="strict", threshold_s=STRICT_S, stems=["drums", "other"]
    )

    assert accepted(hits) == hits
    assert report.applied is True
    assert report.removed_total == 0


def test_drop_short_cli_flag_reaches_the_settings() -> None:
    """``--drop-short`` takes the three modes and defaults to ``safe`` in the config."""
    parser = build_parser()

    strict = parser.parse_args(["run", "song.mp3", "--drop-short", "strict"])
    off = parser.parse_args(["midi", "song.mp3", "--drop-short", "off"])
    safe = parser.parse_args(["run", "song.mp3", "--drop-short", "safe"])
    assert (strict.drop_short, safe.drop_short, off.drop_short) == ("strict", "safe", "off")
    assert parser.parse_args(["run", "song.mp3"]).drop_short is None
    assert set(DROP_SHORT_MODES) == {"off", "safe", "strict"}
    # argparse rejects a typo with `choices`; the settings layer rejects it too, so a
    # library caller that skips argparse gets the same answer.
    with pytest.raises(ValueError, match="drop_short"):
        Settings.from_cli(drop_short="hard")

# --- per-stem policies (--stem-policies) ----------------------------------------


def policy_settings(**humanize_changes: object) -> Settings:
    """The whole settings tree, policies on, with a few global knobs overridden."""
    settings = Settings()
    if humanize_changes:
        settings.humanize = HumanizeSettings(**humanize_changes)  # type: ignore[arg-type]
    return settings


def policy_note(pitch: int, start: float, end: float, *, stem: str, velocity: int = 100) -> NoteEvent:
    """One note of a policy test; the stem is required — that is the point of the test."""
    return note(pitch, start, end, stem=stem, velocity=velocity)


def test_the_table_becomes_one_plan_per_distinct_configuration() -> None:
    """``other`` and ``pad`` share a pass; ``guitar``/``piano`` and ``bass`` do not."""
    plans = stem_plans(
        ["bass", "guitar", "other", "other.pad", "piano"],
        BPM,
        HumanizeSettings(),
        StemPolicySettings(),
    )

    by_label = {plan.label: plan for plan in plans}
    assert set(by_label) == {"strict", "soft", "bass"}
    assert by_label["strict"].stems == ["other", "other.pad"]
    assert by_label["soft"].stems == ["guitar", "piano"]
    assert by_label["bass"].stems == ["bass"]
    # Every plan's thresholds are its own: 2.0 × half a unit is a wider merge window.
    assert by_label["strict"].thresholds.merge_gap_s > by_label["soft"].thresholds.merge_gap_s
    assert by_label["bass"].thresholds.merge_gap_s > by_label["soft"].thresholds.merge_gap_s
    # ...and the strict minimum note is the clamp, not a sixteenth.
    assert by_label["strict"].thresholds.min_duration_s == pytest.approx(0.250)
    assert by_label["soft"].thresholds.min_duration_s == pytest.approx(1.0 * 60.0 / BPM / 4.0)


def test_policies_off_is_one_plan_with_the_global_settings() -> None:
    settings = Settings.from_cli(stem_policies="off")

    plans = stem_plans(["bass", "guitar", "other"], BPM, settings.humanize, settings.stem_policies)

    assert len(plans) == 1
    assert plans[0].label is None
    assert plans[0].config is settings.humanize
    assert plans[0].stems == ["bass", "guitar", "other"]


def test_a_stem_without_a_policy_shares_the_global_plan() -> None:
    """A ``kazoo`` stem is not in the table: it must not become a plan of its own."""
    plans = stem_plans(["kazoo", "vocals"], BPM, HumanizeSettings(), StemPolicySettings())

    assert len(plans) == 1
    assert plans[0].label is None
    assert plans[0].stems == ["kazoo", "vocals"]


def test_the_strict_policy_stretches_other_and_leaves_the_guitar_alone() -> None:
    """Same material, two instruments: only ``other`` gets the 250 ms minimum note."""
    notes = [
        policy_note(60, 0.0, 0.06, stem="other"),
        policy_note(64, 1.0, 1.06, stem="other"),
        policy_note(67, 2.0, 2.06, stem="other"),
        policy_note(60, 0.0, 0.06, stem="guitar"),
        policy_note(64, 1.0, 1.06, stem="guitar"),
        policy_note(67, 2.0, 2.06, stem="guitar"),
        policy_note(60, 0.0, 0.06, stem="bass"),
        policy_note(64, 1.0, 1.06, stem="bass"),
    ]

    humanize(
        notes,
        bpm=BPM,
        analysis=analysis(),
        settings=policy_settings(quantize="off", align=False),
    )

    other = [item for item in accepted(notes) if item.stem == "other"]
    guitar = [item for item in accepted(notes) if item.stem == "guitar"]
    bass = [item for item in accepted(notes) if item.stem == "bass"]
    assert other and guitar and bass
    assert min(item.duration for item in other) >= 0.240       # 2.0 × unit, clamped
    assert all(item.duration == pytest.approx(0.170, abs=0.02) for item in guitar)
    assert min(item.duration for item in bass) >= 0.200        # 1.25 × unit


def test_strict_key_filter_cuts_everything_out_of_scale_and_safe_keeps_the_long_note() -> None:
    """The audible difference of the table: a long blue note survives on the guitar only."""
    notes = [
        # in key, long
        policy_note(60, 0.0, 0.60, stem="other"),
        # out of key, long: a blue note the guitar player meant, a pad's artefact is gone
        policy_note(61, 1.0, 1.60, stem="other"),
        # out of key, short and quiet
        policy_note(61, 2.0, 2.06, stem="other", velocity=40),
        policy_note(60, 0.0, 0.60, stem="guitar"),
        policy_note(61, 1.0, 1.60, stem="guitar"),
        policy_note(61, 2.0, 2.06, stem="guitar", velocity=40),
    ]

    stats = humanize(
        notes,
        bpm=BPM,
        analysis=analysis(),
        settings=policy_settings(quantize="off", align=False),
    )

    assert stats.key_filter["per_stem"] == {"guitar": 1, "other": 2}
    other = accepted([item for item in notes if item.stem == "other"])
    guitar = accepted([item for item in notes if item.stem == "guitar"])
    assert [item.pitch for item in other] == [60]
    assert sorted(item.pitch for item in guitar) == [60, 61]
    assert stats.key_filter["mode"] == "safe+strict"


def test_the_kit_is_never_touched_by_a_policy() -> None:
    """``drums`` has an empty policy: no lengthening, no sweep, no key filter."""
    hits = [
        policy_note(36, 0.0, 0.04, stem="drums"),
        policy_note(38, 0.25, 0.29, stem="drums"),
        policy_note(42, 0.50, 0.54, stem="drums", velocity=40),
        policy_note(61, 0.75, 0.79, stem="drums", velocity=40),  # out of key, still a hit
    ]

    stats = humanize(hits, bpm=BPM, analysis=analysis(), settings=Settings())

    assert accepted(hits) == hits
    assert stats.stem_policies["stems"]["drums"]["policy"] == "none"
    assert stats.stem_policies["stems"]["drums"]["applied"] is False
    assert stats.stem_policies["stems"]["drums"]["drop_short"] == "safe"   # the global value


def test_the_sidecar_says_what_applied_to_every_stem(tmp_path: Path) -> None:
    """``humanize.json`` carries the effective settings of each stem, row by row."""
    notes = [
        policy_note(60, 0.0, 0.60, stem="other"),
        policy_note(64, 0.0, 0.60, stem="guitar"),
        policy_note(48, 0.0, 0.60, stem="bass"),
        policy_note(36, 0.0, 0.04, stem="drums"),
    ]
    settings = Settings(out_dir=tmp_path)
    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    target = write_stats(stats, tmp_path / "humanize.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    block = payload["stem_policies"]

    assert block["enabled"] is True
    assert block["overridden_fields"] == []
    rows = block["stems"]
    assert set(rows) == {"bass", "drums", "guitar", "other"}

    other = rows["other"]
    assert other["policy"] == "strict"
    assert other["applied"] is True
    assert other["play_speed"] == 2.0
    assert other["play_speed_k"] == pytest.approx(2.0)
    assert (other["drop_short"], other["key_filter"], other["split_basis"]) == (
        "strict", "strict", "weights"
    )
    assert other["overridden"] is False
    assert other["min_duration_ms"] == pytest.approx(250.0)
    assert other["merge_gap_ms"] == pytest.approx(
        HumanizeSettings(play_speed=2.0).merge_gap_s(BPM) * 1000.0, abs=0.1
    )

    assert rows["guitar"]["policy"] == "soft"
    assert rows["guitar"]["play_speed"] == "normal"
    assert rows["guitar"]["min_duration_ms"] == pytest.approx(60.0 / BPM / 4.0 * 1000.0, abs=0.5)
    assert rows["bass"]["policy"] == "bass"
    assert rows["bass"]["play_speed"] == "slow"
    assert rows["bass"]["drop_short"] == "safe"
    assert rows["bass"]["key_filter"] == "smart"


def test_policies_off_writes_every_stem_with_the_global_settings(tmp_path: Path) -> None:
    notes = [policy_note(60, 0.0, 0.60, stem="other"), policy_note(60, 0.0, 0.60, stem="guitar")]
    settings = Settings.from_cli(out=tmp_path, stem_policies="off")
    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))
    block = payload["stem_policies"]

    assert block["enabled"] is False
    assert {row["policy"] for row in block["stems"].values()} == {None}
    assert {row["applied"] for row in block["stems"].values()} == {False}
    assert block["stems"]["other"]["drop_short"] == "safe"   # the global mode, not strict


def test_a_command_line_flag_overrides_the_policy_and_the_row_says_so() -> None:
    notes = [policy_note(60, 0.0, 0.60, stem="other")]
    settings = Settings.from_cli(play_speed="1.15")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)

    row = stats.stem_policies["stems"]["other"]
    assert row["play_speed"] == "1.15"
    assert row["play_speed_k"] == pytest.approx(1.15)
    assert row["overridden"] is True
    assert row["overridden_fields"] == ["play_speed"]
    assert row["drop_short"] == "strict"      # the knobs the flag did not touch still apply
    assert stats.stem_policies["overridden_fields"] == ["play_speed"]
    assert "поля из флагов: play_speed" in stats.summary_line()


def test_the_summary_line_names_the_policy_of_every_stem() -> None:
    notes = [
        policy_note(60, 0.0, 0.60, stem="other"),
        policy_note(64, 0.0, 0.60, stem="guitar"),
    ]

    line = humanize(notes, bpm=BPM, analysis=analysis(), settings=Settings()).summary_line()

    assert "политики стемов: " in line
    assert "other strict (×2.00" in line
    assert "guitar soft (×1.00" in line


def test_stem_policies_cli_flag_defaults_to_on_and_reaches_the_settings() -> None:
    parser = build_parser()

    default = parser.parse_args(["run", "song.mp3"])
    off = parser.parse_args(["run", "song.mp3", "--stem-policies", "off"])
    assert default.stem_policies == "on"
    assert off.stem_policies == "off"
    assert Settings.from_cli(stem_policies="on").stem_policies.enabled is True
    assert Settings.from_cli(stem_policies="off").stem_policies.enabled is False
    with pytest.raises(ValueError, match="stem policies"):
        Settings.from_cli(stem_policies="maybe")


# --- --preset: full / simple ----------------------------------------------------


def preset_mix() -> list[NoteEvent]:
    """A four-track mix: a dense ``other`` that the weights would divide, plus the rest.

    ``other`` gets eight long three-voice pads and sixteen short loud single-voice
    notes — the case :func:`weighted_mix` shows the weighted base splits — and the
    other three stems one sustained note each, so the track count says which mode ran.
    """
    notes = weighted_mix()
    notes.append(policy_note(64, 0.0, 0.60, stem="guitar"))
    notes.append(policy_note(48, 0.0, 0.60, stem="bass"))
    notes.append(policy_note(36, 0.0, 0.04, stem="drums"))
    return notes


def test_the_full_preset_divides_other_and_names_itself() -> None:
    """The default keeps today's behaviour: the weighted base hands out extra tracks."""
    notes = preset_mix()

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=Settings())

    assert stats.preset["name"] == "full"
    assert stats.preset["split_basis"] is None      # the table decides, not the preset
    assert stats.split["mode"] == "weights"
    assert stats.split["tracks"]
    # ``other`` came out as several tracks, at least two of them numbered by name.
    stems = {item.stem for item in notes}
    assert len(stems & {"other.pad", "other.chords", "other.lead"}) >= 2
    assert len(stems) > 4
    # The summary stays quiet about ``full``: it is not a change.
    assert "пресет" not in stats.summary_line()


def test_the_simple_preset_keeps_four_tracks_and_writes_the_block(tmp_path: Path) -> None:
    """``simple``: ``other`` one track, the policies still on, four tracks in total."""
    notes = preset_mix()
    settings = Settings.from_cli(out=tmp_path, preset="simple")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    assert payload["preset"] == {
        "name": "simple",
        "description": preset_block("simple")["description"],
        "split_basis": "off",
        "splits_stems": False,
    }
    assert payload["split"]["mode"] == "off"
    assert payload["split"]["applied"] is False
    assert {item.stem for item in notes} == {"other", "guitar", "bass", "drums"}
    # The policies were not switched off with the split: every stem still has its row
    # and its own knobs, only the base is pinned to ``off``.
    assert payload["stem_policies"]["enabled"] is True
    assert payload["stem_policies"]["overridden_fields"] == ["split_basis"]
    rows = payload["stem_policies"]["stems"]
    assert rows["other"]["policy"] == "strict"
    assert rows["other"]["play_speed"] == 2.0
    assert rows["other"]["drop_short"] == "strict"
    assert rows["other"]["split_basis"] == "off"
    assert rows["other"]["overridden_fields"] == ["split_basis"]
    assert (rows["guitar"]["policy"], rows["guitar"]["key_filter"]) == ("soft", "safe")
    assert (rows["bass"]["policy"], rows["bass"]["play_speed"]) == ("bass", "slow")
    assert rows["drums"]["policy"] == "none" and rows["drums"]["applied"] is False
    assert "пресет simple" in stats.summary_line()


def test_the_simple_preset_changes_nothing_but_the_division() -> None:
    """The two presets agree on every number except the split and the preset block."""
    notes_full = preset_mix()
    notes_simple = preset_mix()

    full = humanize(notes_full, bpm=BPM, analysis=analysis(), settings=Settings())
    simple = humanize(
        notes_simple,
        bpm=BPM,
        analysis=analysis(),
        settings=Settings.from_cli(preset="simple"),
    )

    # Nothing a flag would have touched moved: the same play speed, short-note sweep,
    # key filter and the same per-stem rows.
    assert simple.thresholds == full.thresholds
    assert simple.play_speed == full.play_speed
    assert simple.key_filter == full.key_filter
    assert simple.drop_short == full.drop_short
    assert simple.percussion_quantize == full.percussion_quantize
    for stem in ("bass", "drums", "guitar", "other"):
        simple_row = dict(simple.stem_policies["stems"][stem])
        full_row = dict(full.stem_policies["stems"][stem])
        for field in ("split_basis", "overridden", "overridden_fields"):
            simple_row.pop(field)
            full_row.pop(field)
        assert simple_row == full_row, stem
    # What did change: the division, and therefore the track count in ``other``.
    assert full.split["mode"] == "weights" and simple.split["mode"] == "off"
    assert len({item.stem for item in notes_full}) > len(
        {item.stem for item in notes_simple}
    )


def test_a_bare_settings_call_has_no_preset_to_name() -> None:
    stats = humanize(
        [policy_note(60, 0.0, 0.60, stem="other")], bpm=BPM, settings=HumanizeSettings()
    )

    assert stats.preset == {}
    payload = stats.as_dict()
    assert payload["preset"] == {}


# --- --split-basis median / --preset two ------------------------------------------


def duration_mix(durations: list[float], *, stem: str = "other") -> list[NoteEvent]:
    """One note per duration, laid out so that no two attacks interfere."""
    notes: list[NoteEvent] = []
    position = 0.0
    for index, duration in enumerate(durations):
        notes.append(
            policy_note(60 + index % 3, position, position + duration, stem=stem)
        )
        position += max(duration, 0.30) + 0.10
    return notes


def test_split_by_median_divides_a_stem_into_exactly_two_halves() -> None:
    """Six long notes, six stubs: two tracks, no k-means, the median as the line."""
    notes = duration_mix([0.80] * 6 + [0.12] * 6)

    report = split_by_median(notes, bpm=BPM, settings=HumanizeSettings(play_speed=2.0))

    assert report.mode == "median"
    assert report.basis == "normalised"      # measured after the clean-up, not on raw
    assert report.applied is True
    assert set(report.tracks) == {"other.long", "other.short"}
    assert report.tracks == {"other.long": 6, "other.short": 6}
    # The line is the median of the twelve durations: (0.12 + 0.80) / 2 = 460 ms.
    assert report.threshold_ms == pytest.approx(460.0)
    row = report.stems["other"]
    assert row["long"] == 6 and row["short"] == 6
    assert row["median_long_ms"] == pytest.approx(800.0)
    assert {item.stem for item in notes} == {"other.long", "other.short"}
    assert [item.pitch for item in notes if item.stem == "other.long"] == [60, 61, 62] * 2


def test_split_by_median_takes_the_threshold_the_caller_measured() -> None:
    """The line is the caller's median (measured before the sweep), not re-derived."""
    notes = duration_mix([0.10] * 4 + [0.30] * 4 + [0.90] * 4)

    on_the_spot = split_by_median(notes, bpm=BPM, settings=HumanizeSettings())
    assert on_the_spot.threshold_ms == pytest.approx(300.0)   # the median as it stands
    assert on_the_spot.tracks == {"other.long": 8, "other.short": 4}

    early = duration_mix([0.10] * 4 + [0.30] * 4 + [0.90] * 4)
    measured = split_by_median(
        early,
        bpm=BPM,
        settings=HumanizeSettings(),
        thresholds={"other": 0.15},
    )
    assert measured.threshold_ms == pytest.approx(150.0)
    assert measured.tracks == {"other.long": 8, "other.short": 4}


def test_split_by_median_stretches_the_short_half_to_the_boosted_minimum() -> None:
    """At 160 BPM the short half is +20 % over the stem's minimum (225 ms), not 250."""
    notes = duration_mix([0.30] * 3 + [0.10] * 3)
    fast = 160.0

    report = split_by_median(
        notes, bpm=fast, settings=HumanizeSettings(play_speed=2.0)
    )

    row = report.stems["other"]
    base = HumanizeSettings(play_speed=2.0)
    assert row["min_duration_ms"]["long"] == pytest.approx(187.5)
    assert row["min_duration_ms"]["short"] == pytest.approx(225.0)
    assert row["min_duration_ms"]["short"] > row["min_duration_ms"]["long"]
    assert row["stretched_short"] == 3
    assert row["median_short_ms"] == pytest.approx(225.0)   # the stubs became notes
    short = [item for item in notes if item.stem == "other.short"]
    assert min(item.duration for item in short) == pytest.approx(0.225)
    # The long half is untouched by the stretch.
    assert all(
        item.duration == pytest.approx(0.30) for item in notes if item.stem == "other.long"
    )
    assert base.split_short_min_s(fast) <= 0.250


def test_split_by_median_leaves_a_one_length_stem_whole() -> None:
    """No second half to give: an empty track would lie about the material."""
    notes = duration_mix([0.40] * 5)

    report = split_by_median(notes, bpm=BPM, settings=HumanizeSettings())

    assert report.applied is False
    assert report.tracks == {}
    assert report.stems["other"]["applied"] is False
    assert report.warnings and "одной" in report.warnings[0]
    assert {item.stem for item in notes} == {"other"}


def test_split_by_median_honours_the_stems_it_is_given() -> None:
    notes = duration_mix([0.80] * 3 + [0.12] * 3, stem="other")
    notes += duration_mix([0.80] * 3 + [0.12] * 3, stem="piano")

    report = split_by_median(
        notes, bpm=BPM, settings=HumanizeSettings(), stems=["other"]
    )

    assert report.tracks == {"other.long": 3, "other.short": 3}
    assert {item.stem for item in notes if item.stem.startswith("piano")} == {"piano"}
    assert report.threshold_ms == pytest.approx(460.0)


def two_mix() -> list[NoteEvent]:
    """A five-track mix: ``other`` with long and short notes, plus the other three stems.

    Every pitch is in C major, so the strict key filter of ``other`` keeps them and the
    track count says which mode ran.
    """
    notes: list[NoteEvent] = []
    for index in range(6):
        start = index * 1.5
        for pitch in (48, 52, 55):
            notes.append(policy_note(pitch, start, start + 1.0, stem="other", velocity=70))
    for index in range(6):
        start = 9.5 + index * 0.4
        notes.append(
            policy_note(60 + (index % 3) * 2, start, start + 0.15, stem="other", velocity=110)
        )
    notes.append(policy_note(64, 0.0, 0.60, stem="guitar"))
    notes.append(policy_note(48, 0.0, 0.60, stem="bass"))
    for index in range(4):
        notes.append(
            policy_note(
                36 if index % 2 == 0 else 38,
                index * 0.5,
                index * 0.5 + 0.04,
                stem="drums",
                velocity=118,
            )
        )
    return notes


def test_the_two_preset_gives_exactly_five_tracks_without_kmeans(tmp_path: Path) -> None:
    """``other`` in two halves at its median, guitar stricter, bass and drums untouched."""
    notes = two_mix()
    settings = Settings.from_cli(out=tmp_path, preset="two")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    assert {item.stem for item in accepted(notes)} == {
        "bass",
        "other.long",
        "other.short",
        "guitar",
        "drums",
    }
    split = payload["split"]
    assert split["mode"] == "median"
    assert split["applied"] is True
    assert split["weights"] == {}                 # no k-means, no weighted model
    assert split["tracks"] == {"other.long": 18, "other.short": 6}
    other = split["stems"]["other"]
    assert other["threshold_ms"] == pytest.approx(1000.0)   # the median of the stem
    assert other["long"] == 18 and other["short"] == 6
    assert other["median_long_ms"] == pytest.approx(1000.0)
    assert other["median_short_ms"] == pytest.approx(250.0)  # the stub became a note
    assert other["settings"] == {
        "play_speed": 2.0,
        "play_speed_k": 2.0,
        "drop_short": "strict",
        "key_filter": "strict",
    }
    assert other["min_duration_ms"] == {"long": 250.0, "short": 250.0}
    assert "пресет two" in stats.summary_line()
    assert "медианной длине" in stats.summary_line()


def test_the_two_preset_does_not_divide_a_half_twice() -> None:
    """A run over tracks that are already halves: nothing to divide, and it says so."""
    notes = [
        policy_note(60, 0.0, 0.90, stem="other.long"),
        policy_note(64, 1.0, 1.15, stem="other.short"),
        policy_note(48, 0.0, 0.60, stem="bass"),
    ]
    settings = Settings.from_cli(preset="two")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)

    assert stats.split["mode"] == "median"
    assert stats.split["applied"] is False
    assert stats.split["tracks"] == {}
    assert any("нечего" in warning for warning in stats.warnings)
    # No ``other.long.long``: a split track is a track, not a stem to divide again.
    assert {item.stem for item in notes} == {"other.long", "other.short", "bass"}


def test_the_two_preset_rows_of_the_sidecar_are_the_stricter_ones(tmp_path: Path) -> None:
    """The table the run used is written down stem by stem, guitar included."""
    notes = two_mix()
    settings = Settings.from_cli(out=tmp_path, preset="two")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))
    rows = payload["stem_policies"]["stems"]

    assert payload["preset"]["name"] == "two"
    assert payload["preset"]["split_basis"] == "median"
    assert rows["other"]["policy"] == "strict-two"
    assert rows["other"]["split_basis"] == "median"
    assert (rows["other"]["play_speed"], rows["other"]["drop_short"]) == (2.0, "strict")
    assert (rows["other"]["key_filter"], rows["other"]["overridden"]) == ("strict", False)

    guitar = rows["guitar"]
    assert guitar["policy"] == "strict-guitar"
    assert guitar["play_speed"] == 1.5
    assert guitar["drop_short"] == "strict"      # was ``safe`` in the soft default
    assert guitar["key_filter"] == "strict"      # a harmonic is no blue note
    assert guitar["play_speed_k"] == pytest.approx(1.5)
    assert guitar["pitch_range"] == [40, 88]     # E2..E6, the instrument itself

    # bass and drums are the rows of the default table, unchanged.
    plain = Settings()
    for stem in ("bass", "drums"):
        two_row = dict(stats.stem_policies["stems"][stem])
        for field in ("policy", "play_speed", "drop_short", "key_filter", "split_basis"):
            expected = plain.stem_policies.resolve(stem, plain.humanize).settings
            if field == "policy":
                assert two_row["policy"] == (
                    plain.stem_policies.for_stem(stem).label
                    if plain.stem_policies.for_stem(stem) is not None else None
                )
            elif field == "play_speed":
                assert two_row["play_speed"] == expected.play_speed
            elif field == "drop_short":
                assert two_row["drop_short"] == expected.drop_short
            elif field == "key_filter":
                assert two_row["key_filter"] == expected.key_filter
            else:
                assert two_row["split_basis"] == expected.split_basis


# --- the vertical split of a guitar stem (--preset two) --------------------------


def stack_mix() -> list[NoteEvent]:
    """Two chord groups and a solo line of one guitar stem, in C major.

    The chords are four voices held for the same 0.30 s, so every one of them is in
    its stack by both halves of the rule (they overlap and they last the same).  The
    solo notes are 0.25 s long with a 0.30 s hole between them: nothing sounds with
    them, so the vertical has nothing to join them to.
    """
    notes: list[NoteEvent] = []
    for start in (0.0, 1.0):
        for pitch in (48, 52, 55, 60):
            notes.append(policy_note(pitch, start, start + 0.30, stem="guitar"))
    for index, pitch in enumerate((64, 67, 69, 71)):
        start = 3.0 + index * 0.55
        notes.append(policy_note(pitch, start, start + 0.25, stem="guitar"))
    return notes


def test_the_vertical_split_sends_chords_to_rhythm_and_single_notes_to_lead() -> None:
    """Two four-voice chords and a solo line: one source becomes two tracks."""
    notes = stack_mix()

    report = split_by_simultaneity(notes, stems=["guitar"])

    assert report.mode == "simultaneity"
    assert report.applied is True
    assert report.tracks == {"guitar.rhythm": 8, "guitar.lead": 4}
    assert report.rhythm == 8 and report.lead == 4
    assert report.simultaneity_ms == pytest.approx(30.0)
    assert report.duration_tolerance == pytest.approx(0.35)
    assert report.smooth_ms == pytest.approx(750.0)
    assert report.top_voice_moved == 0
    assert {item.stem for item in notes if item.start < 2.0} == {"guitar.rhythm"}
    assert {item.stem for item in notes if item.start >= 3.0} == {"guitar.lead"}
    row = report.stems["guitar"]
    assert row["stacked"] == 8 and row["single"] == 4
    assert row["rhythm"] == 8 and row["lead"] == 4
    assert row["applied"] is True
    payload = report.as_dict()
    assert payload["enabled"] is True and payload["basis"] == "stacked"
    assert payload["tracks"] == {"guitar.rhythm": 8, "guitar.lead": 4}


def test_an_arpeggio_is_a_chord_although_its_attacks_never_coincide() -> None:
    """One string after another, all held together: the owner's fourth listening."""
    notes = [
        policy_note(pitch, 0.0 + index * 0.10, 0.60 + index * 0.10, stem="guitar")
        for index, pitch in enumerate((48, 52, 55, 60))
    ]
    notes += [
        policy_note(pitch, 3.0 + index * 0.55, 3.25 + index * 0.55, stem="guitar")
        for index, pitch in enumerate((64, 67, 69, 71))
    ]

    moments = stack_moments(sorted(notes, key=lambda item: item.start), 0.030)

    arpeggio = moments[:4]
    # No attack coincides with another (100 ms apart) — and yet every note is one
    # voice of the same four-voice chord, by overlap and by equal length.
    assert [moment.stack for moment in arpeggio] == [4, 4, 4, 4]
    assert arpeggio[0].attack_lock == 1        # the ±30 ms window sees no second strike
    assert [moment.voices for moment in arpeggio] == [1, 2, 3, 4]

    report = split_by_simultaneity(notes, stems=["guitar"])

    assert report.tracks == {"guitar.rhythm": 4, "guitar.lead": 4}
    assert {item.stem for item in notes if item.start < 1.0} == {"guitar.rhythm"}


def test_a_long_low_note_over_short_stabs_is_not_one_of_their_voices() -> None:
    """The second half of the chord rule: lengths must agree within ±35 %."""
    notes = [
        policy_note(pitch, 0.0 + index * 0.05, 0.15 + index * 0.05, stem="guitar")
        for index, pitch in enumerate((52, 55, 57))
    ]
    notes.append(policy_note(48, 0.05, 1.25, stem="guitar"))   # a held low pedal

    moments = stack_moments(sorted(notes, key=lambda item: item.start), 0.030)
    pedal = next(
        moment
        for item, moment in zip(sorted(notes, key=lambda item: item.start), moments)
        if item.pitch == 48
    )

    assert pedal.stack == 1        # it overlaps the stabs, but 1.25 s is no 0.15 s
    assert pedal.voices == 3       # a stab and the second stab are sounding under it
    stabs = [moment for item, moment in zip(sorted(notes, key=lambda item: item.start), moments)
             if item.pitch != 48]
    assert [moment.stack for moment in stabs] == [3, 3, 3]


def test_the_window_keeps_a_lone_note_inside_a_comped_figure() -> None:
    """A short scratch between chords is an accompaniment note, not a solo one."""
    notes: list[NoteEvent] = []
    for index in range(7):
        start = index * 0.5
        for pitch in (48, 52, 55, 60):
            notes.append(policy_note(pitch, start, start + 0.35, stem="guitar"))
    # One note in the middle of the figure, alone by the vertical (0.10 s against the
    # 0.35 s of the chords around it) and short enough not to be a melody either.
    scratch = policy_note(53, 1.55, 1.65, stem="guitar")
    notes.append(scratch)
    notes += [
        policy_note(pitch, 6.0 + index * 0.55, 6.25 + index * 0.55, stem="guitar")
        for index, pitch in enumerate((64, 67, 69, 71))
    ]

    report = split_by_simultaneity(notes, stems=["guitar"])

    row = report.stems["guitar"]
    assert row["kept_in_rhythm_by_window"] == 1
    assert scratch.stem == "guitar.rhythm"
    assert report.tracks["guitar.lead"] == 4      # the solo still went to lead


def test_the_long_top_voice_of_a_chord_is_the_melody() -> None:
    """The one per-note exception: highest voice, half again as long as the stem."""
    notes = [
        policy_note(pitch, index * 0.5, index * 0.5 + 0.20, stem="guitar")
        for index, pitch in enumerate((64, 67, 69, 71, 64, 67))
    ]
    for pitch, duration in ((48, 0.26), (52, 0.28), (60, 0.32)):
        notes.append(policy_note(pitch, 4.0, 4.0 + duration, stem="guitar"))
    melody = notes[-1]

    report = split_by_simultaneity(notes, stems=["guitar"])

    row = report.stems["guitar"]
    assert row["median_ms"] == pytest.approx(200.0)       # 0.32 > 0.20 × 1.5
    assert row["top_voice_min_ms"] == pytest.approx(300.0)
    assert melody.stem == "guitar.lead"
    assert report.top_voice_moved == 1
    assert {notes[-2].stem, notes[-3].stem} == {"guitar.rhythm"}


def test_a_guitar_of_one_player_is_left_whole() -> None:
    """Every note in a chord group: one source, one track, and the block says so."""
    notes = [
        policy_note(pitch, index * 0.5, index * 0.5 + 0.30, stem="guitar")
        for index in range(6)
        for pitch in (48, 52, 55, 60)
    ]

    report = split_by_simultaneity(notes, stems=["guitar"])

    assert report.applied is False
    assert report.tracks == {}
    assert report.stems["guitar"]["applied"] is False
    assert report.warnings and "по вертикали" in report.warnings[0]
    assert {item.stem for item in notes} == {"guitar"}


def test_the_vertical_split_honours_the_stems_it_is_given_and_the_window() -> None:
    notes = stack_mix()
    notes += [policy_note(52, 0.0, 0.30, stem="other")]

    report = split_by_simultaneity(
        notes, settings=GuitarSplitSettings(simultaneity_s=0.010, smooth_s=0.5)
    )

    assert report.tracks == {"guitar.rhythm": 8, "guitar.lead": 4}
    assert report.simultaneity_ms == pytest.approx(10.0)
    assert report.smooth_ms == pytest.approx(500.0)
    assert {item.stem for item in notes if item.stem.startswith("other")} == {"other"}


def test_the_policy_row_decides_which_stem_is_divided_by_the_vertical() -> None:
    """``guitar`` under ``two``; no other row, no table, no second division."""
    two = Settings.from_cli(preset="two")
    assert simultaneity_stems(two.stem_policies, ["guitar", "other", "bass"]) == ["guitar"]

    plain = Settings()
    assert simultaneity_stems(plain.stem_policies, ["guitar", "other", "piano"]) == []

    off = Settings.from_cli(stem_policies="off")
    assert simultaneity_stems(off.stem_policies, ["guitar"]) == []

    assert simultaneity_stems(None, ["guitar"]) == []
    # A track that is already a half of a split stem is not divided a second time.
    assert simultaneity_stems(two.stem_policies, ["guitar.rhythm", "guitar.lead"]) == []


def test_the_two_preset_gives_six_tracks_with_the_guitar_split_in_two(
    tmp_path: Path,
) -> None:
    """``other`` in two halves by length, ``guitar`` in two by the vertical."""
    notes = two_mix()
    for index, start in enumerate((20.0, 21.0)):
        for pitch in (52, 55, 60):
            notes.append(policy_note(pitch, start, start + 0.30, stem="guitar"))
    for index, pitch in enumerate((64, 67, 69, 71)):
        start = 24.0 + index * 0.6
        notes.append(policy_note(pitch, start, start + 0.25, stem="guitar"))
    settings = Settings.from_cli(out=tmp_path, preset="two")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    assert {item.stem for item in accepted(notes)} == {
        "bass",
        "other.long",
        "other.short",
        "guitar.rhythm",
        "guitar.lead",
        "drums",
    }
    block = payload["guitar_split"]
    assert block["mode"] == "simultaneity" and block["enabled"] is True
    assert block["applied"] is True
    assert block["simultaneity_ms"] == pytest.approx(30.0)
    assert block["duration_tolerance"] == pytest.approx(0.35)
    assert block["smooth_ms"] == pytest.approx(750.0)
    assert block["rhythmic_share"] == pytest.approx(0.7)
    assert block["top_voice_factor"] == pytest.approx(1.5)
    row = block["stems"]["guitar"]
    assert row["rhythm"] > 0 and row["lead"] > 0
    assert row["rhythm"] + row["lead"] == row["notes"]
    assert block["tracks"] == {
        "guitar.rhythm": row["rhythm"],
        "guitar.lead": row["lead"],
    }
    assert "по вертикали" in stats.summary_line()
    # The two halves keep the row of the stem they came from: no piano program, one
    # guitar voice, the same register.
    assert payload["stem_policies"]["stems"]["guitar"]["split_simultaneity"] is True


def test_full_and_simple_never_divide_the_guitar_by_the_vertical(
    tmp_path: Path,
) -> None:
    """The split is a row of ``two``: the other presets keep the guitar whole."""
    for preset in ("full", "simple"):
        notes = stack_mix()
        settings = Settings.from_cli(out=tmp_path / preset, preset=preset)

        stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)

        assert stats.guitar_split["mode"] == "off"
        assert stats.guitar_split["applied"] is False
        assert {item.stem for item in accepted(notes) if item.stem.startswith("guitar")} == {
            "guitar"
        }
        assert "по вертикали" not in stats.summary_line()



# --- the physical register of the instrument ------------------------------------


def test_a_note_the_instrument_cannot_play_is_rejected_with_out_of_range() -> None:
    """E7 on a guitar is 2637 Hz: a harmonic, not a note.  The stage cuts it."""
    notes = [
        note(64, 0.0, 0.5, stem="guitar"),        # E4, the instrument plays it
        note(88, 1.0, 1.5, stem="guitar"),        # E6, the top of the fretboard
        note(100, 2.0, 2.5, stem="guitar"),       # E7, impossible on a guitar
        note(38, 3.0, 3.5, stem="guitar"),        # D2, below the low E
    ]

    report = filter_by_pitch_range(notes, {"guitar": (40, 88)})

    assert [item.pitch for item in accepted(notes)] == [64, 88]
    assert [item.reject_reason for item in notes if item.rejected] == ["out_of_range"] * 2
    assert report.removed_total == 2
    assert report.per_stem == {"guitar": 2}
    assert report.ranges == {"guitar": [40, 88]}
    payload = report.as_dict()
    assert payload["enabled"] is True
    assert payload["removed_total"] == 2
    dropped = payload["removed"]
    assert [entry["pitch"] for entry in dropped] == [100, 38]
    assert [entry["name"] for entry in dropped] == ["E7", "D2"]
    assert set(dropped[0]) == {"stem", "pitch", "name", "start", "velocity", "duration_ms"}


def test_a_stem_without_a_range_keeps_every_pitch() -> None:
    """``other`` is a synth layer: 120 is as legal there as 30, and nothing is cut."""
    notes = [note(120, 0.0, 0.5, stem="other"), note(30, 1.0, 1.5, stem="other")]

    report = filter_by_pitch_range(notes, {"other": None})

    assert len(accepted(notes)) == 2
    assert report.removed_total == 0
    assert report.per_stem == {}
    assert report.enabled is False          # nothing was bounded, nothing was tested
    assert report.as_dict()["ranges"] == {"other": None}


def test_the_register_filter_leaves_notes_another_rule_already_rejected() -> None:
    """A note the key filter dropped keeps its own reason; the first reason wins."""
    notes = [
        note(100, 0.0, 0.5, stem="guitar", rejected=True, reason=REASON_OUT_OF_KEY),
        note(100, 1.0, 1.5, stem="guitar"),
    ]

    report = filter_by_pitch_range(notes, {"guitar": (40, 88)})

    assert notes[0].reject_reason == REASON_OUT_OF_KEY
    assert notes[1].reject_reason == REASON_OUT_OF_RANGE
    assert report.removed_total == 1


def test_the_register_of_a_stem_is_read_off_the_policy_table() -> None:
    """A split stem keeps the register of the stem it came from, the kit has none."""
    ranges = pitch_ranges(
        StemPolicySettings(), ["guitar", "guitar.lead", "bass", "piano", "other", "drums", "kazoo"]
    )

    assert ranges == {
        "guitar": (40, 88),
        "guitar.lead": (40, 88),
        "bass": (24, 60),
        "piano": (21, 108),
        "other": None,
        "kazoo": None,          # a stem the table does not know: never cut
    }
    assert pitch_ranges(None, ["guitar"]) == {"guitar": None}   # a bare call cuts nothing


def test_the_stage_cuts_the_impossible_notes_and_writes_them_down(tmp_path: Path) -> None:
    """``--preset two``: the guitar loses its harmonics, ``other`` loses nothing."""
    notes = [
        note(64, 0.0, 0.6, stem="guitar", velocity=100),
        note(100, 1.0, 1.6, stem="guitar", velocity=100),   # E7: a harmonic of E5
        note(96, 2.0, 2.6, stem="guitar", velocity=100),    # C7: above the fretboard
        note(48, 0.0, 0.6, stem="bass", velocity=100),
        note(65, 1.0, 1.6, stem="bass", velocity=100),      # F4: no bass plays that
        note(110, 0.0, 0.6, stem="other", velocity=100),    # a synth pad: kept
    ]
    settings = Settings.from_cli(out=tmp_path, preset="two")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)
    payload = json.loads(write_stats(stats, tmp_path / "humanize.json").read_text("utf-8"))

    assert [item.pitch for item in notes if item.reject_reason == "out_of_range"] == [100, 96, 65]
    assert notes[5].rejected is False                     # ``other`` has no register
    block = payload["pitch_range"]
    assert block["enabled"] is True
    assert block["removed_total"] == 3
    assert block["per_stem"] == {"bass": 1, "guitar": 2}
    assert block["ranges"]["guitar"] == [40, 88]
    assert block["ranges"]["bass"] == [24, 60]
    assert block["ranges"]["other"] is None
    assert [(entry["stem"], entry["pitch"]) for entry in block["removed"]] == [
        ("bass", 65),
        ("guitar", 100),
        ("guitar", 96),
    ]
    # The register is physics, so the preset of the run does not move it.
    assert payload["stem_policies"]["stems"]["guitar"]["pitch_range"] == [40, 88]
    assert "вне диапазона инструмента убрано 3" in stats.summary_line()


def test_the_register_filter_cuts_before_a_harmonic_can_join_the_cleanup() -> None:
    """A phantom 30 ms after a real note must be gone, not glued to it or carried on."""
    notes = [
        note(64, 1.0, 1.4, stem="guitar", velocity=100),
        note(100, 1.03, 1.4, stem="guitar", velocity=98),   # 30 ms later, impossible
    ]

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=Settings.from_cli())

    assert [item.pitch for item in accepted(notes)] == [64]
    assert notes[1].reject_reason == "out_of_range"
    # The real note kept the length the player gave it: no tail of the phantom, no
    # merge window it never entered.  ALIGN may move both ends, the length stays.
    assert notes[0].duration == pytest.approx(0.4, abs=1e-3)
    # The sidecar counts the pair as it came in, so the cut is visible, not silent.
    assert stats.stems["guitar"]["notes_before"] == 2
    assert stats.stems["guitar"]["notes_after"] == 1
    assert stats.pitch_range["per_stem"] == {"guitar": 1}


def test_a_bare_humanize_settings_has_no_register_to_enforce() -> None:
    """A direct call carries no policy table: E7 stays, and the block says so."""
    notes = [note(100, 0.0, 0.5, stem="guitar", velocity=100)]

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=HumanizeSettings())

    assert notes[0].rejected is False
    assert stats.pitch_range["enabled"] is False
    assert stats.pitch_range["removed_total"] == 0
    assert "вне диапазона" not in stats.summary_line()


def test_switching_the_policy_table_off_switches_the_register_off_too() -> None:
    """The register lives in the table: no table, no cut, and the block says so."""
    notes = [note(100, 0.0, 0.6, stem="guitar", velocity=100)]
    settings = Settings.from_cli(stem_policies="off")

    stats = humanize(notes, bpm=BPM, analysis=analysis(), settings=settings)

    assert notes[0].rejected is False
    assert stats.pitch_range["enabled"] is False
    assert stats.pitch_range["ranges"] == {"guitar": None}
    assert stats.stem_policies["stems"]["guitar"]["pitch_range"] is None
