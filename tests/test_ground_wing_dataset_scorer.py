"""Ground-Wing split reduction on synthetic case evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reference.ground_wing import contract, dataset_scorer
from reference.ground_wing.evaluator import EVIDENCE_SCHEMA

SPLIT = "stratified"


def _case_ids() -> list[str]:
    specification = contract.load_specification()
    return dataset_scorer.load_split(contract.SPECIFICATION_PATH, specification, SPLIT)


def _sums(error: float) -> dict:
    return {"error_sum": error, "truth_sum": 4.0, "count": 10}


def _profile(sse: float, index: int) -> dict:
    # One series of weight 1 per family; the truth varies over the cases.
    truth = 0.1 * index
    return {"series_count": 1, "sse": sse, "weight": 1.0, "weighted_truth": truth, "weighted_truth_sq": truth * truth + 0.01}


def _write(directory: Path, scope: str, *, error: float = 0.0) -> None:
    fields = list(dataset_scorer.SURFACE_METRICS)
    families = ["cp_cut"]
    if scope == "surface_and_volume":
        fields += list(dataset_scorer.VOLUME_METRICS)
        families += ["ground_gap_velocity", "endplate_wake"]
    for index, case_id in enumerate(_case_ids()):
        truth = {"cd": 0.2 + 0.001 * index, "cl": -2.5 - 0.01 * index, "c_pitch": 0.5 + 0.002 * index}
        prediction = {k: v + error for k, v in truth.items()}
        evidence = {
            "schema": EVIDENCE_SCHEMA,
            "case_id": case_id,
            "prediction_scope": scope,
            "official_submission_artifact": False,
            "source_pin_sha256": "0" * 64,
            "field_sums": {name: _sums(error) for name in fields},
            "forces": {"truth": truth, "prediction": prediction},
            "profile_sums": {family: _profile(error, index) for family in families},
        }
        (directory / f"{case_id}.json").write_text(json.dumps(evidence), encoding="utf-8")


def test_perfect_prediction_scores_100(tmp_path: Path) -> None:
    _write(tmp_path, "surface_and_volume")
    result = dataset_scorer.score_split(split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_and_volume")
    values = result["metric_values"]
    assert values["overall_score"] == pytest.approx(100.0)
    assert values["field_score"] == pytest.approx(100.0)
    assert values["cl_r2"] == pytest.approx(1.0)
    assert result["case_count"] == 71


def test_surface_only_is_capped_at_60(tmp_path: Path) -> None:
    _write(tmp_path, "surface_only")
    result = dataset_scorer.score_split(split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_only")
    values = result["metric_values"]
    assert values["overall_score"] == pytest.approx(60.0)
    assert "volume_velocity_rel_l2" not in values
    assert "velocity_profile_r2" not in values
    assert result["unavailable_component_metric_ids"] == [
        "volume_velocity_rel_l2",
        "volume_pressure_rel_l2",
        "velocity_profile_r2",
    ]


def test_errors_lower_the_score(tmp_path: Path) -> None:
    _write(tmp_path, "surface_and_volume", error=0.04)
    values = dataset_scorer.score_split(
        split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_and_volume"
    )["metric_values"]
    # sqrt(0.04 / 4) = 10 % for every field metric.
    assert values["surface_pressure_rel_l2"] == pytest.approx(10.0)
    assert values["overall_score"] < 100.0


def test_missing_case_fails(tmp_path: Path) -> None:
    _write(tmp_path, "surface_and_volume")
    (tmp_path / f"{_case_ids()[0]}.json").unlink()
    with pytest.raises(dataset_scorer.GroundWingDatasetScorerError, match="no case evidence"):
        dataset_scorer.score_split(split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_and_volume")


def test_scope_mismatch_fails(tmp_path: Path) -> None:
    _write(tmp_path, "surface_only")
    with pytest.raises(dataset_scorer.GroundWingDatasetScorerError, match="scope"):
        dataset_scorer.score_split(split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_and_volume")


def test_volume_fields_in_surface_only_fail(tmp_path: Path) -> None:
    _write(tmp_path, "surface_and_volume")
    for path in tmp_path.glob("*.json"):
        evidence = json.loads(path.read_text())
        evidence["prediction_scope"] = "surface_only"
        path.write_text(json.dumps(evidence))
    with pytest.raises(dataset_scorer.GroundWingDatasetScorerError, match="field metrics"):
        dataset_scorer.score_split(split_id=SPLIT, case_evidence_directory=tmp_path, scope="surface_only")
