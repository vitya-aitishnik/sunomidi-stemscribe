"""Tests for the configuration dataclasses (M0)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from sunomidi_stemscribe import __version__
from sunomidi_stemscribe.config import (
    APP_NAME,
    DEFAULT_STEM_POLICIES,
    DEFAULT_STEMS,
    DRUM_STEMS,
    PRESET_DESCRIPTIONS,
    PRESET_MODES,
    STEM_POLICY_FIELDS,
    GuitarSplitSettings,
    HumanizeSettings,
    Settings,
    SplitWeights,
    StemPolicy,
    StemPolicySettings,
    TWO_GUITAR_POLICY,
    TWO_OTHER_POLICY,
    VelocitySettings,
    preset_block,
    preset_stem_policies,
    slugify,
)
from sunomidi_stemscribe.errors import UsageError
from sunomidi_stemscribe.export import dumps_meta, meta_payload
from sunomidi_stemscribe.humanize import SPLIT_FEATURES
from sunomidi_stemscribe.rhythm import AnalysisResult

ROOT = Path(__file__).resolve().parents[1]


def test_velocity_defaults_match_plan() -> None:
    velocity = Settings().velocity
    assert (velocity.low_percentile, velocity.high_percentile) == (5.0, 95.0)
    assert (velocity.min_velocity, velocity.max_velocity) == (30, 127)


def test_velocity_rejects_inverted_percentiles() -> None:
    with pytest.raises(ValueError):
        VelocitySettings(low_percentile=95.0, high_percentile=5.0)


def test_velocity_rejects_bad_velocity_range() -> None:
    with pytest.raises(ValueError):
        VelocitySettings(min_velocity=127, max_velocity=30)


def test_default_stems_and_drum_pieces() -> None:
    assert DEFAULT_STEMS == ("drums", "bass", "other", "vocals")
    assert DRUM_STEMS == ("kick", "snare", "toms", "hihat", "cymbals")


def test_slugify_is_filesystem_safe() -> None:
    assert slugify("My Song (Live!)") == "my-song-live"
    assert slugify("  --  ") == "song"
    assert slugify("Кино — Группа крови") == "song"


def test_paths_are_derived_from_the_song_name() -> None:
    settings = Settings(out_dir=Path("/tmp/sunomidi_stemscribe-out"))
    song = Path("/music/Track 01.mp3")
    assert settings.song_dir(song) == Path("/tmp/sunomidi_stemscribe-out/track-01")
    assert settings.stems_dir(song).name == "stems"
    assert settings.meta_path(song).name == "meta.json"
    assert settings.cache_root() == Path("/tmp/sunomidi_stemscribe-out/.cache")


def test_with_overrides_returns_a_copy() -> None:
    base = Settings()
    changed = base.with_overrides(device="cpu", jobs=8)
    assert (changed.device, changed.jobs) == ("cpu", 8)
    assert (base.device, base.jobs) == ("auto", 1)


def test_validate_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        Settings(jobs=0).validate()
    with pytest.raises(ValueError):
        Settings(device="tpu").validate()
    with pytest.raises(ValueError):
        Settings(sample_rate=0).validate()


def test_from_cli_builds_settings() -> None:
    settings = Settings.from_cli(out=Path("res"), device="cpu", jobs=3, force=True)
    assert settings.out_dir == Path("res")
    assert (settings.device, settings.jobs, settings.force) == ("cpu", 3, True)


def test_meta_payload_is_pure_and_serialisable(tmp_path: Path) -> None:
    settings = Settings()
    payload = meta_payload(
        song=tmp_path / "song.mp3",
        analysis=AnalysisResult(bpm=128.0, duration=201.5),
        notes=[],
        settings=settings,
    )
    assert payload["app"]["name"] == APP_NAME
    assert payload["tempo"]["bpm"] == 128.0
    assert payload["tempo"]["time_signature"] == [4, 4]
    assert payload["notes"]["total"] == 0

    text = dumps_meta(payload)
    assert json.loads(text)["tempo"]["bpm"] == 128.0
    assert text.endswith("\n")


def test_version_matches_pyproject() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == __version__
    assert metadata["project"]["name"] == APP_NAME


# --- --split-duration -----------------------------------------------------------


def test_split_duration_is_off_by_default() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_duration == "off"
    assert humanize.split_duration_s(88.24) is None
    assert humanize.split_duration_name(88.24) == "off"


def test_split_duration_auto_is_one_and_a_half_sixteenths() -> None:
    """The line is drawn at a bit over a sixteenth, so a held chord is on one side."""
    auto = HumanizeSettings(split_duration="auto")

    assert auto.split_duration_s(96.77) == pytest.approx(0.2325, abs=0.001)  # unit 155 ms
    assert auto.split_duration_s(120.0) == pytest.approx(0.1875)             # unit 125 ms
    # Deliberately not scaled by the profile: slow hands do not move the chord line.
    slow = HumanizeSettings(split_duration="auto", play_speed="slow")
    assert slow.split_duration_s(96.77) == auto.split_duration_s(96.77)


def test_split_duration_auto_is_clamped_to_playable_milliseconds() -> None:
    auto = HumanizeSettings(split_duration="auto")

    assert auto.split_duration_s(240.0) == pytest.approx(0.120)  # 94 ms, clamped up
    assert auto.split_duration_s(30.0) == pytest.approx(0.600)   # 750 ms, clamped down


def test_split_duration_number_is_explicit_milliseconds() -> None:
    explicit = HumanizeSettings(split_duration="250")

    assert explicit.split_duration_s(96.77) == pytest.approx(0.250)
    assert explicit.split_duration_name(96.77) == "250"
    # The number is the owner's own line: it is not clamped the way ``auto`` is.
    assert HumanizeSettings(split_duration="80").split_duration_s(96.77) == pytest.approx(0.080)
    assert HumanizeSettings(split_duration=220).split_duration_s(96.77) == pytest.approx(0.220)


@pytest.mark.parametrize("value", ["loud", "", -5, 0, float("inf"), True])
def test_split_duration_rejects_a_bad_value(value: object) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(split_duration=value)  # type: ignore[arg-type]


def test_cli_builds_the_split_duration_setting() -> None:
    settings = Settings.from_cli(split_duration="auto")

    assert settings.humanize.split_duration == "auto"
    settings.validate()
    assert Settings.from_cli().humanize.split_duration == "off"


# --- --split-basis weights ------------------------------------------------------


def test_split_basis_is_off_by_default_and_carries_the_owner_weights() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_basis == "off"
    weights = humanize.split_weights
    # The owner's seven weights of 29.12.2026: the length axis stays the largest, the
    # new top-voice axis is second, the chord/overlap axis third.
    assert (weights.duration, weights.top_voice, weights.polyphony) == (
        0.30,
        0.25,
        0.15,
    )
    assert (weights.attack_harmony, weights.velocity) == (0.05, 0.10)
    assert (weights.register, weights.metrical_position) == (0.10, 0.05)
    assert sum(weights.as_dict().values()) == pytest.approx(1.0)
    assert list(weights.as_dict()) == list(SPLIT_FEATURES)


def test_the_harmony_window_is_half_a_sixteenth_and_clamped() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_harmony_s(96.77) == pytest.approx(0.0775, abs=0.001)
    assert humanize.split_harmony_s(60.0) == pytest.approx(0.125)
    assert humanize.split_harmony_s(400.0) == pytest.approx(0.020)  # 18.75 → clamp up
    assert humanize.split_harmony_s(20.0) == pytest.approx(0.250)   # 375 → clamp down


def test_split_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitWeights(duration=0.5)


def test_a_negative_split_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="duration"):
        SplitWeights(duration=-0.1, polyphony=0.45)


def test_split_basis_rejects_a_typo_and_combining_it_with_split_duration() -> None:
    with pytest.raises(ValueError, match="split_basis"):
        HumanizeSettings(split_basis="weight")
    with pytest.raises(ValueError, match="mutually exclusive"):
        HumanizeSettings(split_basis="weights", split_duration="auto")


def test_the_k_selection_knobs_are_validated() -> None:
    with pytest.raises(ValueError, match="split_gap_min"):
        HumanizeSettings(split_gap_min=0.0)
    with pytest.raises(ValueError, match="split_group_share_min"):
        HumanizeSettings(split_group_share_min=1.0)
    with pytest.raises(ValueError, match="split_max_groups"):
        HumanizeSettings(split_max_groups=4)


def test_cli_builds_the_split_basis_setting() -> None:
    settings = Settings.from_cli(split_basis="weights")

    assert settings.humanize.split_basis == "weights"
    settings.validate()
    assert Settings.from_cli().humanize.split_basis == "off"


# --- --drop-short --------------------------------------------------------------


def test_drop_short_is_safe_by_default_and_its_threshold_is_a_share_of_the_unit() -> None:
    """The owner asked for ``safe`` by default: half a sixteenth, not a constant."""
    humanize = HumanizeSettings()

    assert humanize.drop_short == "safe"
    assert humanize.drop_short_threshold_s(96.77) == pytest.approx(0.0775, abs=0.0005)
    assert humanize.drop_short_threshold_s(96.77, "strict") == pytest.approx(0.155, abs=0.001)
    assert humanize.drop_short_threshold_s(96.77, "off") is None
    # A profile of the hands moves the minimum note, never the click line.
    slow = HumanizeSettings(play_speed=1.5)
    assert slow.drop_short_threshold_s(96.77) == pytest.approx(0.0775, abs=0.0005)


def test_drop_short_rejects_a_typo_and_an_inverted_pair_of_shares() -> None:
    with pytest.raises(ValueError, match="drop_short"):
        HumanizeSettings(drop_short="drop")
    with pytest.raises(ValueError, match="drop_short shares"):
        HumanizeSettings(drop_short_share_safe=1.0, drop_short_share_strict=0.5)


def test_cli_builds_the_drop_short_setting() -> None:
    assert Settings.from_cli(drop_short="strict").humanize.drop_short == "strict"
    assert Settings.from_cli(drop_short="off").humanize.drop_short == "off"
    settings = Settings.from_cli()
    settings.validate()
    assert settings.humanize.drop_short == "safe"

# --- stem policies --------------------------------------------------------------


def test_the_owner_s_table_is_the_default_and_on_by_default() -> None:
    """`other` is strict, the guitar is soft, the bass sits between, the kit is none."""
    settings = Settings()

    assert settings.stem_policies.enabled is True
    assert settings.stem_policies.policies == DEFAULT_STEM_POLICIES
    assert settings.stem_policies.overrides == frozenset()
    settings.validate()

    strict = DEFAULT_STEM_POLICIES["other"]
    assert strict.label == "strict"
    assert strict.play_speed == 2.0            # the widest clamps the stage allows
    assert (strict.drop_short, strict.key_filter) == ("strict", "strict")
    assert strict.split_basis == "weights"
    # A pad of `other` is the same policy, and so is a bare `pad` stem.
    assert DEFAULT_STEM_POLICIES["other.pad"] is strict
    assert DEFAULT_STEM_POLICIES["pad"] is strict

    soft = DEFAULT_STEM_POLICIES["guitar"]
    assert soft.label == "soft"
    assert (soft.play_speed, soft.drop_short, soft.key_filter) == ("normal", "safe", "safe")
    assert soft.split_basis is None            # the guitar is not divided
    assert soft.pitch_range == (40, 88)        # E2..E6, the instrument's own register
    # The piano plays the same soft hand on a wider keyboard: one row, two registers.
    piano = DEFAULT_STEM_POLICIES["piano"]
    assert (piano.play_speed, piano.drop_short, piano.key_filter) == ("normal", "safe", "safe")
    assert piano.pitch_range == (21, 108)      # A0..C8

    bass = DEFAULT_STEM_POLICIES["bass"]
    assert (bass.play_speed, bass.drop_short, bass.key_filter) == ("slow", "safe", "smart")

    assert DEFAULT_STEM_POLICIES["drums"].is_empty()   # the kit gets no policy at all


def test_a_policy_only_states_the_knobs_its_instrument_needs() -> None:
    policy = StemPolicy("soft", drop_short="safe")

    assert policy.values() == {"drop_short": "safe"}
    assert policy.as_dict() == {"label": "soft", "drop_short": "safe"}
    assert not policy.is_empty()
    assert StemPolicy("none").is_empty()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"drop_short": "drop"}, "drop_short"),
        ({"key_filter": "hard"}, "key_filter"),
        ({"split_basis": "length"}, "split_basis"),
        ({"play_speed": "quick"}, "play_speed"),
        ({"play_speed": 9.0}, "play_speed"),
        ({"label": "  "}, "label"),
    ],
)
def test_a_typo_in_a_policy_fails_at_construction(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        if "label" in kwargs:
            StemPolicy(**kwargs)  # type: ignore[arg-type]
        else:
            StemPolicy("strict", **kwargs)  # type: ignore[arg-type]


def test_the_table_is_looked_up_by_exact_name_and_then_by_base() -> None:
    policies = StemPolicySettings()

    assert policies.for_stem("other") is DEFAULT_STEM_POLICIES["other"]
    assert policies.for_stem("other.pad") is DEFAULT_STEM_POLICIES["other"]
    assert policies.for_stem("other.chords") is DEFAULT_STEM_POLICIES["other"]
    assert policies.for_stem("guitar.lead") is DEFAULT_STEM_POLICIES["guitar"]
    assert policies.for_stem("vocals") is None
    assert policies.for_stem("kazoo") is None


def test_a_stem_resolves_to_the_global_tree_plus_its_policy() -> None:
    settings = Settings()
    humanize = settings.humanize
    other = settings.stem_policies.resolve("other", humanize)

    assert other.policy == "strict"
    assert other.applied is True
    assert other.fields == {
        "play_speed": 2.0,
        "drop_short": "strict",
        "key_filter": "strict",
        "split_basis": "weights",
    }
    assert other.settings.drop_short == "strict"
    assert other.settings.split_basis == "weights"
    # Everything the policy does not name stays global.
    assert other.settings.quantize == humanize.quantize
    assert other.settings.motor_floor_s == humanize.motor_floor_s

    # A stem with no row inherits the whole tree untouched.
    vocals = settings.stem_policies.resolve("vocals", humanize)
    assert vocals.policy is None
    assert vocals.applied is False
    assert vocals.settings is humanize

    # The kit's empty policy is a row that changes nothing.
    drums = settings.stem_policies.resolve("drums", humanize)
    assert drums.policy == "none"
    assert drums.applied is False
    assert drums.settings is humanize


def test_the_flag_switch_turns_the_whole_table_off() -> None:
    settings = Settings.from_cli(stem_policies="off")

    assert settings.stem_policies.enabled is False
    resolution = settings.stem_policies.resolve("other", settings.humanize)
    assert resolution.policy is None
    assert resolution.settings is settings.humanize
    settings.validate()


def test_a_command_line_flag_beats_the_policy_and_is_recorded() -> None:
    settings = Settings.from_cli(play_speed="1.15", key_filter="off")
    resolution = settings.stem_policies.resolve("other", settings.humanize)

    assert resolution.settings.play_speed == "1.15"      # the flag, not the 2.0 of the table
    assert resolution.settings.key_filter == "off"
    assert "play_speed" not in resolution.fields
    assert resolution.fields["drop_short"] == "strict"  # untouched knobs still apply
    assert resolution.overridden is True
    assert resolution.overridden_fields == ("key_filter", "play_speed")
    assert sorted(settings.stem_policies.overrides) == ["key_filter", "play_speed"]
    settings.validate()


def test_the_legacy_split_duration_keeps_the_policy_from_dividing() -> None:
    """``split_basis`` and ``split_duration`` are exclusive: the flag wins, loudly."""
    settings = Settings.from_cli(split_duration="200")

    resolution = settings.stem_policies.resolve("other", settings.humanize)
    assert resolution.settings.split_basis == "off"
    assert resolution.overridden_fields == ("split_basis",)
    settings.validate()


def test_an_unknown_override_or_a_non_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown overridden fields"):
        StemPolicySettings(overrides=frozenset({"quantize"}))
    with pytest.raises(ValueError, match="must be a StemPolicy"):
        StemPolicySettings(policies={"other": "strict"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty stem name"):
        StemPolicySettings(policies={"": StemPolicy("strict")})


def test_the_settings_tree_validates_every_policy_against_the_flags() -> None:
    """A bad table fails when it is built and again when the tree is validated."""
    with pytest.raises(ValueError, match="unknown overridden fields"):
        StemPolicySettings(overrides=frozenset({"quantize"}))

    settings = Settings()
    settings.stem_policies.overrides = frozenset({"quantize"})  # bypass the constructor
    with pytest.raises(ValueError, match="unknown overridden fields"):
        settings.validate()


# --- --preset: full / simple ----------------------------------------------------


def test_the_default_preset_is_full_and_leaves_the_base_to_the_table() -> None:
    """``full`` is the pipeline as it was: the table divides ``other`` by weights."""
    settings = Settings()

    assert settings.preset == "full"
    settings.validate()
    # The global base stays ``off``; it is the table's row of ``other`` that asks for
    # the weighted split, and nothing pins it.
    assert settings.humanize.split_basis == "off"
    assert settings.stem_policies.overrides == frozenset()
    block = preset_block("full")
    assert block["name"] == "full"
    assert block["split_basis"] is None       # nothing pinned: the table decides
    assert block["splits_stems"] is True
    assert block["description"]


def test_preset_simple_is_the_owner_s_four_track_combination() -> None:
    """``simple`` = ``--split-basis off`` + the policies on, and nothing else moved."""
    simple = Settings.from_cli(preset="simple")
    flag = Settings.from_cli(split_basis="off")

    assert simple.preset == "simple"
    assert simple.humanize.split_basis == "off"
    # The preset takes exactly the lock the explicit flag takes (so the table's
    # ``weights`` of ``other`` cannot come back) and keeps the table itself on.
    assert simple.stem_policies.enabled is True
    assert simple.stem_policies.overrides == frozenset({"split_basis"})
    # Every other knob is untouched: no play_speed, no drop_short, no key_filter.
    assert simple.humanize.play_speed == "normal"
    assert simple.humanize.drop_short == "safe"
    assert simple.humanize.key_filter == "off"
    assert simple.humanize == flag.humanize
    simple.validate()

    # The four tracks keep the settings the owner liked in the manual run: other is
    # still the strict policy (only its base is pinned), guitar soft, bass slow.
    for stem in ("other", "other.pad", "pad", "guitar", "piano", "bass", "drums"):
        assert (
            simple.stem_policies.resolve(stem, simple.humanize).settings
            == flag.stem_policies.resolve(stem, flag.humanize).settings
        ), stem
    other = simple.stem_policies.resolve("other", simple.humanize)
    assert other.settings.split_basis == "off"
    assert (other.settings.play_speed, other.settings.drop_short) == (2.0, "strict")
    assert other.overridden_fields == ("split_basis",)
    guitar = simple.stem_policies.resolve("guitar", simple.humanize)
    assert (guitar.settings.play_speed, guitar.settings.key_filter) == ("normal", "safe")
    drums = simple.stem_policies.resolve("drums", simple.humanize)
    assert drums.applied is False and drums.settings is simple.humanize


def test_only_the_weighted_base_is_a_contradiction_with_simple() -> None:
    """``--preset simple --split-basis weights`` is refused with a hint, not a shrug."""
    with pytest.raises(UsageError) as info:
        Settings.from_cli(preset="simple", split_basis="weights")

    assert "simple" in str(info.value)
    assert "--split-basis" in info.value.hint
    assert "--preset full" in info.value.hint

    # The two ways of saying the same thing agree instead of fighting.
    assert Settings.from_cli(preset="simple", split_basis="off").humanize.split_basis == "off"
    # And the full preset next to the weighted base is the normal weighted run.
    weighted = Settings.from_cli(preset="full", split_basis="weights")
    assert weighted.preset == "full" and weighted.humanize.split_basis == "weights"
    weighted.validate()


def test_the_legacy_duration_base_is_refused_with_simple_too() -> None:
    """The promise is four tracks: any dividing base contradicts it, old or new."""
    with pytest.raises(UsageError) as info:
        Settings.from_cli(preset="simple", split_duration="auto")

    assert "--split-duration" in info.value.hint
    # With the full preset the legacy base is the owner's business, as before.
    Settings.from_cli(preset="full", split_duration="200").validate()


def test_a_typo_in_the_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="preset"):
        Settings.from_cli(preset="simlpe")

    # A programmatic Settings cannot promise four tracks with a dividing base either.
    settings = Settings(preset="simple")
    settings.humanize = HumanizeSettings(split_basis="weights")
    with pytest.raises(ValueError, match="simple"):
        settings.validate()


def test_the_preset_block_is_written_for_both_modes() -> None:
    simple = preset_block("simple")

    assert simple == {
        "name": "simple",
        "description": PRESET_DESCRIPTIONS["simple"],
        "split_basis": "off",
        "splits_stems": False,
    }
    assert preset_block("full")["split_basis"] is None


# --- --preset two: other in two halves by its median length ---------------------


def test_preset_two_is_the_owner_s_five_track_combination() -> None:
    """``two`` = the strict table row of ``other`` with the median base, guitar stricter."""
    two = Settings.from_cli(preset="two")

    assert two.preset == "two"
    # The global base stays ``off`` — the division lives on the ``other`` row — and it is
    # deliberately *not* locked, or the row could not apply at all.
    assert two.humanize.split_basis == "off"
    assert two.stem_policies.overrides == frozenset()
    assert two.stem_policies.enabled is True
    two.validate()

    other = two.stem_policies.resolve("other", two.humanize)
    assert other.policy == "strict-two"
    assert (other.settings.play_speed, other.settings.drop_short, other.settings.key_filter) == (
        2.0, "strict", "strict"
    )
    assert other.settings.split_basis == "median"     # two tracks, no k-means

    # A guitar two steps stricter than the soft row of the table, key filter included,
    # and the only row that asks for the vertical split into its two sources.
    guitar = two.stem_policies.resolve("guitar", two.humanize)
    assert guitar.policy == "strict-guitar"
    assert guitar.settings.play_speed == 1.5
    assert guitar.settings.drop_short == "strict"
    assert guitar.settings.key_filter == "strict"
    assert guitar.settings.split_basis == "off"      # not divided by length or weights
    # ...divided by the vertical instead: a row of the policy table, not a knob of the
    # cleanup, so it lives on the policy and not on ``settings``.
    assert two.stem_policies.for_stem("guitar").split_simultaneity is True
    # The register is physics, not strictness: it is the same E2..E6 in every preset.
    assert two.stem_policies.for_stem("guitar").pitch_range == (40, 88)

    # The halves keep the row of the stem they came from, so both are strict.
    for half in ("other.long", "other.short"):
        assert two.stem_policies.resolve(half, two.humanize).settings == other.settings


def test_preset_two_keeps_bass_and_drums_as_the_table_says() -> None:
    """Only ``other`` and ``guitar`` move; the bass, the kit and the piano do not."""
    table = preset_stem_policies("two")

    assert table["bass"] == DEFAULT_STEM_POLICIES["bass"]
    assert table["drums"] == DEFAULT_STEM_POLICIES["drums"]
    assert table["piano"] == DEFAULT_STEM_POLICIES["piano"]
    assert table["other"] is TWO_OTHER_POLICY
    assert table["other.pad"] is TWO_OTHER_POLICY and table["pad"] is TWO_OTHER_POLICY
    assert table["guitar"] is TWO_GUITAR_POLICY
    # ``full`` and ``simple`` run the owner's table unchanged, and every call is a copy.
    for preset in ("full", "simple"):
        assert preset_stem_policies(preset) == DEFAULT_STEM_POLICIES
    table["other"] = DEFAULT_STEM_POLICIES["other"]
    assert preset_stem_policies("two")["other"] is TWO_OTHER_POLICY


def test_preset_two_ignores_every_cleanup_flag_until_one_is_typed() -> None:
    """Nothing but the table and the base moves — unless the owner typed a flag."""
    two = Settings.from_cli(preset="two")

    assert two.humanize.play_speed == "normal"
    assert two.humanize.drop_short == "safe"
    assert two.humanize.key_filter == "off"
    assert two.humanize == HumanizeSettings()

    louder = Settings.from_cli(preset="two", drop_short="off")
    assert louder.humanize.drop_short == "off"
    row = louder.stem_policies.resolve("other", louder.humanize)
    assert row.overridden_fields == ("drop_short",)
    assert row.settings.drop_short == "off"      # the flag beats the row


def test_preset_two_refuses_a_dividing_base_with_a_hint() -> None:
    """Six tracks are not five: any explicit base is a contradiction, with a hint."""
    for basis in ("weights", "median"):
        with pytest.raises(UsageError) as info:
            Settings.from_cli(preset="two", split_basis=basis)
        assert "--split-basis" in info.value.hint
        assert "long/short" in info.value.hint

    with pytest.raises(UsageError) as info:
        Settings.from_cli(preset="two", split_duration="auto")
    assert "--split-duration" in info.value.hint

    # Saying the same thing twice is not a contradiction.
    Settings.from_cli(preset="two", split_basis="off").validate()


def test_preset_two_programmatic_settings_must_carry_the_median_row() -> None:
    """A bare ``Settings(preset='two')`` cannot promise five tracks: it is refused."""
    with pytest.raises(ValueError, match="median"):
        Settings(preset="two").validate()

    fixed = Settings(preset="two")
    fixed.stem_policies = StemPolicySettings(policies=preset_stem_policies("two"))
    fixed.validate()

    # A global base next to the preset breaks the promise the other way.
    broken = Settings(preset="two")
    broken.stem_policies = StemPolicySettings(policies=preset_stem_policies("two"))
    broken.humanize = HumanizeSettings(split_basis="weights")
    with pytest.raises(ValueError, match="'off'"):
        broken.validate()

    # ...and so does switching the table off: the division *is* the table row.
    silent = Settings(preset="two")
    silent.stem_policies = StemPolicySettings(
        policies=preset_stem_policies("two"), enabled=False
    )
    with pytest.raises(ValueError, match="stem-policies off"):
        silent.validate()

    with pytest.raises(UsageError) as info:
        Settings.from_cli(preset="two", stem_policies="off")
    assert "--stem-policies off" in info.value.hint
    assert "--preset simple" in info.value.hint


def test_the_preset_block_names_the_median_base_of_two() -> None:
    block = preset_block("two")

    assert block == {
        "name": "two",
        "description": PRESET_DESCRIPTIONS["two"],
        "split_basis": "median",
        "splits_stems": True,
    }
    assert "six-track" in block["description"]


def test_the_vertical_split_is_a_row_of_the_two_preset_only() -> None:
    """``split_simultaneity`` is a statement about the material, not a cleanup knob."""
    two = preset_stem_policies("two")
    assert two["guitar"].split_simultaneity is True
    for preset in ("full", "simple"):
        table = preset_stem_policies(preset)
        assert table["guitar"].split_simultaneity is False
        assert table["other"].split_simultaneity is False
    # The four knobs a policy may set are unchanged: the split is not one of them.
    assert "split_simultaneity" not in STEM_POLICY_FIELDS
    assert "split_simultaneity" not in two["guitar"].values()
    assert two["guitar"].is_empty() is False

    with pytest.raises(ValueError, match="split_simultaneity"):
        StemPolicy("x", split_simultaneity="yes")     # type: ignore[arg-type]


def test_the_guitar_split_numbers_are_the_owner_s() -> None:
    """±30 ms of strike, ±35 % of length, ±0.75 s of smoothing, 70 %, ×1.5."""
    split = GuitarSplitSettings()

    assert split.simultaneity_s == pytest.approx(0.030)
    assert split.duration_tolerance == pytest.approx(0.35)
    assert split.smooth_s == pytest.approx(0.750)
    assert split.rhythmic_share == pytest.approx(0.70)
    assert split.top_voice_factor == pytest.approx(1.50)
    # The settings tree carries them so a run can be retuned without a code edit.
    assert Settings().guitar_split == split

    with pytest.raises(ValueError, match="simultaneity_s"):
        GuitarSplitSettings(simultaneity_s=0.0)
    with pytest.raises(ValueError, match="duration_tolerance"):
        GuitarSplitSettings(duration_tolerance=0.0)
    with pytest.raises(ValueError, match="duration_tolerance"):
        GuitarSplitSettings(duration_tolerance=1.5)
    with pytest.raises(ValueError, match="smooth_s"):
        GuitarSplitSettings(smooth_s=-0.1)
    with pytest.raises(ValueError, match="rhythmic_share"):
        GuitarSplitSettings(rhythmic_share=0.2)
    with pytest.raises(ValueError, match="top_voice_factor"):
        GuitarSplitSettings(top_voice_factor=0.0)


def test_the_short_half_minimum_is_twenty_percent_higher_capped_at_250_ms() -> None:
    """+20 % on the stem's minimum note, never past 250 ms — the owner's clamp."""
    strict = HumanizeSettings(play_speed=2.0)

    # 96.77 BPM: 2 × 155.0 ms is already the cap, so the two halves share one minimum.
    assert strict.min_duration_s(96.77) == pytest.approx(0.250)
    assert strict.split_short_min_s(96.77) == pytest.approx(0.250)
    # 160 BPM: 187.5 ms +20 % = 225 ms — higher than the base, still under the cap.
    assert strict.min_duration_s(160.0) == pytest.approx(0.1875)
    assert strict.split_short_min_s(160.0) == pytest.approx(0.225)
    assert strict.split_short_min_s(160.0) > strict.min_duration_s(160.0)

    # A short half is never shorter than the base the whole stem already got.
    for bpm in (55.0, 96.77, 120.0, 160.0, 300.0):
        assert strict.split_short_min_s(bpm) >= strict.min_duration_s(bpm) - 1e-9
        assert strict.split_short_min_s(bpm) <= 0.250 + 1e-9

    with pytest.raises(ValueError, match="split_short_min_share"):
        HumanizeSettings(split_short_min_share=0.9)
    with pytest.raises(ValueError, match="split_short_min_max_s"):
        HumanizeSettings(split_short_min_max_s=0.0)


def test_the_median_base_is_a_named_split_basis() -> None:
    """``split_basis`` accepts ``median`` and still refuses a typo and the legacy base."""
    assert HumanizeSettings(split_basis="median").split_basis == "median"
    with pytest.raises(ValueError, match="split_basis"):
        HumanizeSettings(split_basis="medain")
    with pytest.raises(ValueError, match="mutually exclusive"):
        HumanizeSettings(split_basis="median", split_duration="auto")
    row = StemPolicy("strict-two", split_basis="median")
    assert row.values()["split_basis"] == "median"



# --- the register of the instrument (pitch_range) -------------------------------


def test_every_instrument_states_the_register_it_can_play() -> None:
    """Guitar E2..E6, bass E1..C4, piano A0..C8; ``other`` is a synth and stays open."""
    assert DEFAULT_STEM_POLICIES["guitar"].pitch_range == (40, 88)    # E2..E6
    assert DEFAULT_STEM_POLICIES["bass"].pitch_range == (28, 60)      # E1..C4
    assert DEFAULT_STEM_POLICIES["piano"].pitch_range == (21, 108)    # A0..C8
    # A pad can be any synth, and a kit has no pitch to speak of.
    assert DEFAULT_STEM_POLICIES["other"].pitch_range is None
    assert DEFAULT_STEM_POLICIES["other.pad"].pitch_range is None
    assert DEFAULT_STEM_POLICIES["drums"].pitch_range is None
    assert StemPolicy("free").pitch_range is None


def test_the_register_is_physics_and_survives_every_preset() -> None:
    """full/simple/two differ in strictness, not in what an instrument can play."""
    for preset in PRESET_MODES:
        table = preset_stem_policies(preset)
        assert table["guitar"].pitch_range == (40, 88)
        assert table["bass"].pitch_range == (28, 60)
        assert table["piano"].pitch_range == (21, 108)
        assert table["other"].pitch_range is None


def test_the_register_is_not_one_of_the_four_stage_knobs() -> None:
    """``pitch_range`` is not copied onto ``HumanizeSettings``: the stage applies it."""
    policy = StemPolicy("soft", play_speed="normal", pitch_range=(40, 88))

    assert "pitch_range" not in STEM_POLICY_FIELDS
    assert policy.values() == {"play_speed": "normal"}
    assert policy.as_dict() == {"label": "soft", "play_speed": "normal"}
    assert not policy.is_empty()          # a register alone is a policy that does something
    assert StemPolicy("register", pitch_range=(0, 127)).values() == {}
    assert not StemPolicy("register", pitch_range=(0, 127)).is_empty()


@pytest.mark.parametrize(
    "value",
    [(88, 40), (40, 40), (-1, 88), (40, 128), (40,), (40, 88, 90), "E2-E6", 88, (40.0, 88)],
)
def test_a_register_that_is_not_a_midi_pair_of_low_then_high_fails(value: object) -> None:
    with pytest.raises(ValueError, match="pitch_range"):
        StemPolicy("soft", pitch_range=value)  # type: ignore[arg-type]


def test_a_list_register_is_normalised_to_an_integer_pair() -> None:
    policy = StemPolicy("soft", pitch_range=[40, 88])  # type: ignore[arg-type]

    assert policy.pitch_range == (40, 88)
    assert isinstance(policy.pitch_range, tuple)
