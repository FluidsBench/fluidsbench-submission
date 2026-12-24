"""Integration checks for the private review flow, independent of native downloads."""

import json

import pytest

from reference.hiliftaeroml.dimensional_units import METRIC_FACTORS
from reference.hiliftaeroml.pilot.audit import SCOPE, check_contract, check_entry, check_support_counts
from reference.hiliftaeroml.pilot.contracts import ContractError, dataset_root, official_splits
from reference.hiliftaeroml.pilot.demo import create_demo
from reference.hiliftaeroml.pilot.entry import init_entry
from reference.hiliftaeroml.pilot.evaluation import evaluate_entry
from reference.hiliftaeroml.pilot.jsonio import read_json
from reference.hiliftaeroml.pilot.packaging import package_result
from reference.hiliftaeroml.pilot.stage import _snapshot, method_form, replay_metrics, stage
from reference.hiliftaeroml.pilot.support_pin import DEFAULT_SOURCE
from reference.hiliftaeroml.pilot_fields import map_fields
from reference.hiliftaeroml.pilot_method import check_method


def test_split_and_independent_release_binding():
    spec = check_contract()
    assert spec["scoring_support"]["submissions_open"] is False
    assert len(official_splits()) == 14
    assert check_support_counts() == {"case_sets": 8, "unique_cases": 1355}
    assert DEFAULT_SOURCE == (
        "https://github.com/FluidsBench/fluidsbench-submission/releases/download/"
        "hiliftaeroml-compact-profiles-v3"
    )


def test_method_identity_and_privacy(tmp_path):
    entry = init_entry(tmp_path, split_id="single_aoa_22", scope=SCOPE,
                       submission_id="my-test-v1", method_name="Test", contact_email="test@example.org")
    form = method_form(entry)
    assert form["participant"]["result_revision"]["series_id"] == "my-test"
    assert entry["contact_email"] not in json.dumps(form)
    for key in ("access", "public_test_data_use", "result_data_license_spdx"):
        assert form["participant"]["reproducibility"][key].startswith("__REPLACE_")
    for invalid in ("ab-v1", "short", "team_name-v1", "team-v0", "team.v1", "x" * 78 + "-v1"):
        with pytest.raises(ContractError, match="submission ID"):
            check_entry(dict(entry, submission_id=invalid))
    assert "release_bindings" not in form and "evaluation" not in form
    assert check_method(form, entry)  # the submitter must still supply measurements
    with pytest.raises(ContractError, match="surface and volume"):
        check_entry(dict(entry, prediction_scope="surface_only"))
    with pytest.raises(ContractError, match="ordered official"):
        check_entry(dict(entry, test_case_ids=entry["test_case_ids"][::-1]))


def test_nonperfect_demo_reduction_units_and_rejection(tmp_path):
    tmp_path = tmp_path / "demo"
    create_demo(tmp_path, SCOPE, error=0.03)
    scored = tmp_path / "scored"
    result = evaluate_entry(tmp_path / "entry", tmp_path / "support", scored, demonstration=True)
    spec = check_contract()
    pilot = result["metric_values"]
    rows = list(map_fields(read_json(scored / "metrics/cases.json")["cases"]).values())
    values = replay_metrics(rows, pilot, spec)
    assert 0 < values["overall_score"] < 100
    assert len(values) == 29 and len(METRIC_FACTORS) == 8
    assert result["evaluation_kind"] == "demonstration"
    for key, value in values.items():
        factor = (0.0254 if key.startswith("volume_velocity") else 14.5939029372 / 0.0254) if key in METRIC_FACTORS else 1
        assert value == pytest.approx(pilot[key] * factor)
    with pytest.raises(ContractError, match="overall_score"):
        replay_metrics(rows, {**pilot, "overall_score": 0}, spec)
    package = tmp_path / "demo.zip"
    package_result(scored, package, allow_demonstration=True)
    with pytest.raises(ContractError, match="demonstration"):
        _snapshot(package, tmp_path, None, package.with_suffix(".zip.sha256"))
    assert not (tmp_path / "verified").exists()
    with pytest.raises(ContractError, match="private directory"):
        stage(package, tmp_path / "support/profiles", dataset_root() / "should-not-exist")
