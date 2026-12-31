"""Приёмочный тест из разбора: выброс не пересчитывает признаки остальных нот.

Проверяем не сырые значения, а ровно те семь признаков, что уходят в кластеризацию:
они лежат в ``split.features`` сайдкара. ``split_by_weights`` переименовывает стемы у
самих нот, поэтому каждый набор берём заново из фикстуры, а строки собираем по всем
стемам.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/opt/data/projects/stemscribe/tests")

from test_humanize import BPM, weighted_mix, weights_settings  # noqa: E402

from sunomidi_stemscribe.humanize import SPLIT_FEATURES, split_by_weights  # noqa: E402

#: Сколько может сдвинуться признак уже существующей ноты, когда в набор добавили
#: одну экстремальную ноту. Оси, привязанные к фиксированным якорям (длительность к
#: доле, регистр к полутонам), обязаны стоять на месте; velocity идёт по робастной
#: сигме, поэтому малый дрейф допускаем.
FIXED_LIMIT = {"duration": 0.0, "register": 0.0, "velocity": 0.03,
               "metrical_position": 0.0}
CONTEXT = ("polyphony", "top_voice", "attack_harmony")


def _rows(extra: dict | None = None) -> dict[tuple[int, int], dict[str, float]]:
    notes = weighted_mix()
    if extra is not None:
        notes.append(type(notes[0])(**extra))
    report = split_by_weights(notes, bpm=BPM, settings=weights_settings())
    rows: dict[tuple[int, int], dict[str, float]] = {}
    for block in report.features.values():
        for row in block:
            rows[(row["pitch"], int(round(row["start_s"] * 1000)))] = row
    return rows


OUTLIER = {"stem": "other", "pitch": 108, "start": 0.137, "end": 9.0, "velocity": 127}


def test_an_outlier_does_not_rewrite_the_fixed_features() -> None:
    before = _rows()
    after = _rows(OUTLIER)

    moved = [
        (key, feature, round(abs(after[key][feature] - row[feature]), 4))
        for key, row in before.items()
        if key in after
        for feature, limit in FIXED_LIMIT.items()
        if abs(after[key][feature] - row[feature]) > limit
    ]
    assert not moved, f"выброс сдвинул фиксированные признаки: {moved[:5]}"


def test_context_features_move_only_where_the_outlier_sounds() -> None:
    before = _rows()
    after = _rows(OUTLIER)

    changed = [
        key
        for key, row in before.items()
        if key in after and any(after[key][feature] != row[feature] for feature in CONTEXT)
    ]
    assert changed, "выброс обязан попасть в стеки соседей"
    for key in changed:
        assert key[1] / 1000.0 <= OUTLIER["end"], "изменилась нота вне выброса"


def test_split_of_the_same_notes_is_repeatable() -> None:
    first = split_by_weights(weighted_mix(), bpm=BPM, settings=weights_settings())
    second = split_by_weights(weighted_mix(), bpm=BPM, settings=weights_settings())

    assert first.notes_hash == second.notes_hash
    assert first.tracks == second.tracks
    assert first.stems["other"]["k_candidates"] == second.stems["other"]["k_candidates"]


def test_feature_version_is_recorded() -> None:
    report = split_by_weights(weighted_mix(), bpm=BPM, settings=weights_settings())
    assert report.as_dict()["feature_version"] == "fixed-v2"
    assert set(SPLIT_FEATURES) <= set(report.features["other"][0])
