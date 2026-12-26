"""Exercise the shared lifecycle around native replay without any CFD inputs."""

import json
from unittest.mock import Mock

import pytest

from reference.hiliftaeroml.pilot import intake
from reference.hiliftaeroml.pilot.contracts import EVALUATOR_VERSION, SCOPES
from scripts import manage_leaderboard as manager
from scripts import validate_submission as validator


@pytest.fixture
def native(tmp_path, monkeypatch):
    """Stub the scientific replay and use a minimal envelope, not a scored package."""
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    spec_dir = tmp_path / "benchmark-specs/hiliftaeroml"
    spec_dir.mkdir(parents=True)
    (spec_dir / "methodology-contract.json").write_text("{}")
    (spec_dir / "split.json").write_text('{"case_id_status":"official"}')
    split = {"id": "full", "name": "Full", "index_file": "split.json"}
    dataset = {"slug": "hiliftaeroml", "name": "HiLiftAeroML", "splits": [split]}
    manifest = {"datasets": [dataset], "data_release": {"profile_ground_truth": {
        "release_id": "display-only", "manifest_sha256": "b" * 64,
    }}}
    truth = {"release_id": "native-support", "manifest_sha256": "a" * 64}
    monkeypatch.setattr(intake, "support_binding", lambda: truth)
    gate = Mock(return_value=False)
    replay = Mock(return_value={"cases": 2, "series": 2})
    monkeypatch.setattr(intake, "intake_open", gate)
    monkeypatch.setattr(intake, "validate_native", replay)
    profiles = tmp_path / "pinned-profiles"
    monkeypatch.setenv("FLUIDSBENCH_HILIFT_PROFILES", str(profiles))
    # Only stub the outer envelope schema. Keep the real maintainer receipt
    # schema, metadata, reproducibility checks and canonical hash comparison.
    schema_errors = validator.schema_errors

    def check_schema(value, name, **kwargs):
        if name == "submission.schema.json":
            return []
        return schema_errors(value, name, **kwargs)

    monkeypatch.setattr(validator, "schema_errors", check_schema)
    root = tmp_path / "submissions/hiliftaeroml/dispatch-test-v1"
    (root / "profiles").mkdir(parents=True)
    (root / "profiles/index.json").write_text("{}")
    evidence = root / "evaluation-evidence.json"
    evidence.write_text(json.dumps({"status": "submitted_evaluation", "reference_version": EVALUATOR_VERSION}))
    submission = {
        "schema_version": "3.0", "submission_id": root.name, "submitted_at": "2025-01-01",
        "dataset": dataset["name"], "dataset_id": dataset["slug"], "dataset_version": "test",
        "split_id": split["id"], "split": split["name"], "case_set_id": "test-cases",
        "model_type": "test", "model_types": ["test"], "prediction_scope": "surface_only",
        "methodology": {"record_kind": "submitter_reported"},
        "reproducibility": {"contract_version": "open-reproducibility-3.0"},
        "evaluation": {"reference_version": EVALUATOR_VERSION, "evidence_file": evidence.name,
                       "evidence_sha256": validator.sha256_file(evidence)},
        "profile_data": {"format": intake.FORMAT, "index_file": "profiles/index.json",
                         "profile_ground_truth_release_id": truth["release_id"],
                         "profile_ground_truth_manifest_sha256": truth["manifest_sha256"]},
        "scoring_support": {"status": "candidate", "release_id": "test-support",
                            "manifest_sha256": "c" * 64},
        "spatial_discretization": {"sha256": "d" * 64}, "case_metrics": {"sha256": "e" * 64},
        "metric_values": {"overall_score": 0},
    }

    def validate(*, spec_version=EVALUATOR_VERSION, **kwargs):
        spec = {
            "status": "official" if gate.return_value else "owner_review_required",
            "dataset_id": dataset["slug"], "dataset_version": "test", "splits": [split],
            "evaluation_reference_version": spec_version if gate.return_value else "historical-compact",
            "scoring_support": (
                {"status": "official", "submissions_open": True} if gate.return_value else
                {"status": "owner_review_required", "submissions_open": False,
                 "candidate_manifest": {"status": "candidate"}}
            ),
        }
        (spec_dir / "submission-spec.json").write_text(json.dumps(spec))
        path = root / "submission.json"
        path.write_text(json.dumps(submission))
        return validator.validate_submission_file(path, manifest, **kwargs)

    return validate, submission, root, profiles, gate, replay


def test_closed_preview_is_explicit_and_uses_only_pinned_profiles(native, monkeypatch):
    validate, submission, root, profiles, _, replay = native
    for flags in ({}, {"contributor_stage": True}, {"dev_intake": True},
                  {"candidate_dry_run": True, "dev_intake": True},
                  {"candidate_dry_run": True, "profile_support_release": profiles}):
        assert validate(**flags)[0]
    replay.assert_not_called()
    assert validate(candidate_dry_run=True) == ([], {"cases": 2, "series": 2})
    replay.assert_called_once_with(root, profiles=profiles)
    submission["profile_data"]["profile_ground_truth_release_id"] = "display-only"
    assert "native profile support binding" in str(validate(candidate_dry_run=True)[0])
    monkeypatch.delenv("FLUIDSBENCH_HILIFT_PROFILES")
    assert "FLUIDSBENCH_HILIFT_PROFILES" in str(validate(candidate_dry_run=True)[0])


def test_preview_rejects_maintainer_state_and_optional_declarations(native):
    validate, submission, root, _, _, replay = native
    for key, value in (("approval", {}), ("prediction_artifacts", []), ("regional_diagnostics", {})):
        submission[key] = value
        assert validate(candidate_dry_run=True)[0]
        del submission[key]
    for name in ("maintainer-validation.json", "prediction-artifact-checks.json", "maintainer-replay.json"):
        (root / name).touch()
        assert name in str(validate(candidate_dry_run=True)[0])
        (root / name).unlink()
    replay.assert_not_called()


def test_native_error_is_reported_without_legacy_fallback(native):
    validate, _, _, _, _, replay = native
    replay.side_effect = KeyError("missing native evidence")
    errors, stats = validate(candidate_dry_run=True)
    assert "missing native evidence" in str(errors)
    assert stats == {"cases": 0, "series": 0}


@pytest.mark.parametrize("scope", SCOPES)
def test_open_intake_requires_official_status_and_registered_metadata(native, scope):
    validate, submission, _, _, gate, replay = native
    submission["prediction_scope"] = scope
    gate.return_value = True
    assert validate()[0]
    assert validate(candidate_dry_run=True)[0]
    submission["scoring_support"]["status"] = "official"
    assert validate(dev_intake=True)[0]
    replay.assert_not_called()
    assert not validate(contributor_stage=True)[0]
    assert not validate()[0]
    submission["submission_id"] = "wrong-directory-v1"
    assert "must be stored at" in str(validate()[0])


@pytest.mark.parametrize("profile_format", [validator.HILIFT_PROFILE_FORMAT, "fluidsbench-profile-chunks-v1"])
def test_launched_release_never_dispatches_legacy_profiles(native, monkeypatch, profile_format):
    validate, submission, _, profiles, gate, replay = native
    gate.return_value = True
    submission["profile_data"]["format"] = profile_format
    legacy = Mock(side_effect=AssertionError("legacy release must not be opened"))
    monkeypatch.setattr(validator, "hilift_candidate_profile_view", legacy)
    for status in ("candidate", "official"):
        submission["scoring_support"]["status"] = status
        for flags in ({}, {"contributor_stage": True}, {"dev_intake": True},
                      {"candidate_dry_run": True, "profile_support_release": profiles}):
            assert "requires native schema-v3" in str(validate(**flags)[0])
    replay.assert_not_called()
    legacy.assert_not_called()


def test_official_evaluator_is_pinned_across_spec_submission_and_evidence(native):
    validate, submission, root, _, gate, replay = native
    gate.return_value = True
    submission["scoring_support"]["status"] = "official"
    previous = "historical-compact"
    assert EVALUATOR_VERSION in str(validate(spec_version=previous)[0])
    submission["evaluation"]["reference_version"] = previous
    assert EVALUATOR_VERSION in str(validate(spec_version=previous)[0])
    assert EVALUATOR_VERSION in str(validate(contributor_stage=True)[0])
    replay.assert_not_called()
    submission["evaluation"]["reference_version"] = EVALUATOR_VERSION
    evidence = root / "evaluation-evidence.json"
    evidence.write_text(json.dumps({"status": "submitted_evaluation", "reference_version": previous}))
    submission["evaluation"]["evidence_sha256"] = validator.sha256_file(evidence)
    assert "evaluation-evidence.json reference_version" in str(validate()[0])


def test_native_approval_still_binds_reviewed_metadata_and_truth(native):
    validate, submission, root, _, gate, _ = native
    gate.return_value = True
    submission["scoring_support"]["status"] = "official"
    receipt, approved = manager.approval_documents(
        submission, root, validated_by="test", validated_at="2025-01-02T00:00:00Z",
        approved_by="test", approved_at="2025-01-03", pull_request_url="https://github.com/test/test/pull/1",
    )
    submission.update(approved)
    path = root / "maintainer-validation.json"
    assert "requires maintainer-validation.json" in str(validate()[0])
    path.write_bytes(manager.json_bytes(receipt))
    assert not validate()[0]
    assert "contributors" in str(validate(contributor_stage=True)[0])
    submission["note"] = "changed after review"
    assert "reviewed_submission_sha256" in str(validate()[0])
    del submission["note"]
    receipt["profile_ground_truth_manifest_sha256"] = "b" * 64
    path.write_bytes(manager.json_bytes(receipt))
    submission["approval"]["validation"]["evidence_sha256"] = validator.sha256_file(path)
    assert "native profile support binding" in str(validate()[0])


def test_native_dispatch_is_exact(native):
    _, submission, *_ = native
    assert validator._is_hilift_native(submission)
    assert not validator._is_hilift_native({**submission, "dataset_id": "drivaerml"})
    assert not validator._is_hilift_native({**submission, "schema_version": "2.0"})
    submission["profile_data"]["format"] = validator.HILIFT_PROFILE_FORMAT
    assert not validator._is_hilift_native(submission)
