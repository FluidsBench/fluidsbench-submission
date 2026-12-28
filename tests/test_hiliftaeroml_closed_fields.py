"""Exercise the independent row audit using the bundled pilot's tiny demos."""

import copy

import pytest

from reference.hiliftaeroml.closed_fields import check_rows
from reference.hiliftaeroml.pilot.contracts import ContractError, official_splits
from reference.hiliftaeroml.pilot.demo import create_demo
from reference.hiliftaeroml.pilot.evaluation import evaluate_entry
from reference.hiliftaeroml.pilot.jsonio import read_json
from reference.hiliftaeroml.pilot_fields import map_fields


@pytest.fixture(params=["surface_only", "surface_and_volume"])
def mapped(request, tmp_path):
    root = tmp_path / "demo"
    create_demo(root, request.param, error=0.03)
    scored = root / "scored"
    evaluate_entry(root / "entry", root / "support", scored, demonstration=True)
    cases = read_json(scored / "metrics/cases.json")["cases"]
    rows = list(map_fields(cases, scope=request.param).values())
    return rows, read_json(scored / "entry.json")


def test_demo_round_trip_and_tampering(mapped):
    rows, entry = mapped
    original = copy.deepcopy(rows)
    assert check_rows(rows, entry, demo=True) is None
    assert rows == original
    with pytest.raises(ContractError, match="order"):
        check_rows(rows[::-1], entry, demo=True)
    with pytest.raises(ContractError, match="official split"):
        check_rows(rows, entry, demo=False)

    changes = [
        (("supports", 0, "weight_coverage_fraction"), True),
        (("supports", 0, "scored_count"), 5),
        (("supports", -1, "extrapolated_count"), 1),
        (("supports", -1, "metric_values", "c_pitch_mae"), 42.0),
        (("nonspatial_metric_values", "c_lift_mae"), 42.0),
        (("force_coefficients", "predicted_c_drag"), float("nan")),
        (("supports", 0, "metric_values", "surface_pressure_rmse"), 0.06),
        (("supports", 0, "metric_values", "surface_pressure_rel_l1"), -1),
        (("supports", 0, "metric_values", "surface_wall_shear_equal_entity_rel_l2"), 0.0),
    ]
    stats = ("supports", 0, "metric_sufficient_statistics")
    changes.extend([
        (stats + ("surface_pressure_rel_l2", "denominator"), 0),
        (stats + ("surface_pressure_rel_l2", "weighting"), "uniform"),
        (stats + ("surface_wall_shear_rel_l2", "total_weight"), 2.0),
        (stats + ("surface_wall_shear_equal_entity_rel_l2", "total_weight"), 18),
    ])
    if entry["prediction_scope"] == "surface_and_volume":
        changes.extend([
            (("supports", 1, "metric_values", "volume_velocity_rmse"), 0.3),
            (("supports", 1, "metric_sufficient_statistics", "volume_velocity_rel_l2",
              "entity_count"), 36),
        ])
    for path, value in changes:
        damaged = copy.deepcopy(rows)
        target = damaged[0]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ContractError, match=entry["test_case_ids"][0]):
            check_rows(damaged, entry, demo=True)


def test_demo_counts_cannot_pass_as_official(mapped):
    rows, entry = mapped
    split = "single_aoa_4"
    ids = official_splits()[split]["case_ids"]
    entry = dict(entry, split_id=split, test_case_ids=ids)
    wrong_counts = [dict(rows[0], case_id=cid) for cid in ids]
    with pytest.raises(ContractError, match="support_count"):
        check_rows(wrong_counts, entry, demo=False)
    with pytest.raises(ContractError, match="demo split"):
        check_rows(wrong_counts, entry, demo=True)
