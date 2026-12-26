"""Integration checks for the private review flow, independent of native downloads."""

import json
from pathlib import Path

import pytest

from reference.hiliftaeroml.dimensional_units import METRIC_FACTORS
from reference.hiliftaeroml.pilot.audit import FULL, check_contract, check_entry, check_scores, check_support_counts
from reference.hiliftaeroml.pilot.contracts import ContractError, dataset_root, official_splits
from reference.hiliftaeroml.pilot.demo import create_demo
from reference.hiliftaeroml.pilot.entry import init_entry
from reference.hiliftaeroml.pilot.evaluation import evaluate_entry
from reference.hiliftaeroml.pilot.jsonio import read_json
from reference.hiliftaeroml.pilot.packaging import package_result
from reference.hiliftaeroml.pilot.report import write_report
from reference.hiliftaeroml.pilot.scope_validation import validate_review_metrics
from reference.hiliftaeroml.pilot.scores import calculate_scores, competition_ranks
from reference.hiliftaeroml.pilot.stage import _snapshot, method_form, replay_metrics, stage
from reference.hiliftaeroml.pilot.support_pin import DEFAULT_SOURCE
from reference.hiliftaeroml.pilot_fields import map_fields
from reference.hiliftaeroml.pilot_method import check_method


@pytest.mark.parametrize("archived", [True, False], ids=["compact-candidate", "native-release"])
def test_split_and_independent_release_binding(archived, monkeypatch):
    from reference.hiliftaeroml.pilot import audit, intake

    if archived:
        # Redirect only the declaration, never the independent support, split,
        # or scientific contract checks, which still resolve under dataset_root.
        fixture = Path(__file__).parent / "fixtures/hiliftaeroml-candidate-spec.json"
        live = dataset_root() / "submission-spec.json"
        monkeypatch.setattr(audit, "read_json", lambda path: read_json(fixture if path == live else path))
    spec = check_contract()
    if archived:
        assert spec["scoring_support"]["submissions_open"] is False
    else:
        assert spec["status"] == spec["scoring_support"]["status"] == "official"
        assert spec["scoring_support"]["submissions_open"] is True
        assert spec["profile_definition"]["format"] == intake.FORMAT
        assert intake.intake_open() is True
    assert len(official_splits()) == 14
    assert check_support_counts() == {"case_sets": 8, "unique_cases": 1355}
    assert DEFAULT_SOURCE == (
        "https://github.com/FluidsBench/fluidsbench-submission/releases/download/"
        "hiliftaeroml-compact-profiles-v3"
    )


def test_method_identity_and_privacy(tmp_path):
    entry = init_entry(tmp_path, split_id="single_aoa_22", scope=FULL,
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
    scoped = dict(entry, prediction_scope="surface_only")
    check_entry(scoped)
    fields = method_form(scoped)["participant"]["methodology"]["architecture"]["predicted_fields"]
    assert {field["field_id"] for field in fields} == {
        "surface-native.pressure", "surface-native.wall_shear_stress"
    }
    with pytest.raises(ContractError, match="prediction_scope"):
        check_entry(dict(entry, prediction_scope="invalid"))
    with pytest.raises(ContractError, match="ordered official"):
        check_entry(dict(entry, test_case_ids=entry["test_case_ids"][::-1]))


@pytest.mark.parametrize("scope, count, cap", [(FULL, 29, 100), ("surface_only", 20, 60)])
def test_nonperfect_demo_reduction_units_and_rejection(tmp_path, scope, count, cap):
    tmp_path = tmp_path / "demo"
    create_demo(tmp_path, scope, error=0.03)
    scored = tmp_path / "scored"
    result = evaluate_entry(tmp_path / "entry", tmp_path / "support", scored, demonstration=True)
    spec = check_contract()
    pilot = result["metric_values"]
    rows = list(map_fields(read_json(scored / "metrics/cases.json")["cases"], scope=scope).values())
    values = replay_metrics(rows, pilot, spec, scope)
    assert 0 < values["overall_score"] < cap
    assert len(values) == count and len(METRIC_FACTORS) == 8
    assert result["evaluation_kind"] == "demonstration"
    doc = {"prediction_scope": scope, "metric_values": values, "cases": rows}
    validate_review_metrics(doc, spec, scope)
    report = tmp_path / "report.html"
    write_report(scored, report)
    assert f"Maximum score {cap}/100" in report.read_text()
    if scope == "surface_only":
        assert "Not submitted" in report.read_text()
        assert not any(key.startswith(("volume_", "velocity_")) for key in values)
        for marker in (None, 0, 1):
            fabricated = {**doc, "metric_values": {**values, "velocity_profile_r2": marker}}
            with pytest.raises(ContractError, match="omit unavailable"):
                validate_review_metrics(fabricated, spec, scope)
        with pytest.raises(ContractError, match="scope"):
            validate_review_metrics(doc, spec, FULL)
    for key, value in values.items():
        factor = (0.0254 if key.startswith("volume_velocity") else 14.5939029372 / 0.0254) if key in METRIC_FACTORS else 1
        assert value == pytest.approx(pilot[key] * factor)
    with pytest.raises(ContractError, match="overall_score"):
        replay_metrics(rows, {**pilot, "overall_score": 0}, spec, scope)
    package = tmp_path / "demo.zip"
    package_result(scored, package, allow_demonstration=True)
    with pytest.raises(ContractError, match="demonstration"):
        _snapshot(package, tmp_path, None, package.with_suffix(".zip.sha256"))
    assert not (tmp_path / "verified").exists()
    with pytest.raises(ContractError, match="private directory"):
        stage(package, tmp_path / "support/profiles", dataset_root() / "should-not-exist")


def test_surface_fixed_weights_and_common_scale():
    spec = check_contract()
    inputs = dict(surface_pressure_rel_l2=0, surface_wall_shear_rel_l2=0,
                  cd_r2=1, cl_r2=1, cp_cut_r2=1)
    values = calculate_scores(inputs, "surface_only")["metric_values"]
    assert check_scores(values, spec, "surface_only") == pytest.approx({
        "overall_score": 60, "field_score": 50, "force_score": 100, "diagnostic_score": 40,
    })
    # Losing half the surface pressure component loses 7.5 points, not 12.5.
    reduced = calculate_scores({**inputs, "surface_pressure_rel_l2": 7.5}, "surface_only")
    assert check_scores(reduced["metric_values"], spec, "surface_only")["overall_score"] == 52.5
    with pytest.raises(ContractError, match="overall_score"):
        check_scores({**values, "overall_score": 100}, spec, "surface_only")
    with pytest.raises(ContractError, match="volume"):
        check_scores({**values, "volume_pressure_rel_l2": 0}, spec, "surface_only")
    rows = [dict(import_id=str(i), split_id="full", prediction_scope=scope,
                 metric_values={"overall_score": score})
            for i, (scope, score) in enumerate([(FULL, 80), ("surface_only", 60), (FULL, 59.96), (FULL, 55)])]
    assert competition_ranks(rows) == {"0": 1, "1": 2, "2": 2, "3": 4}
