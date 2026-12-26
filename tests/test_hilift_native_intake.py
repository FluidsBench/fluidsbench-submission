"""Release and encoding boundaries for the native v3 result tree."""

from pathlib import Path

import pytest

from reference.hiliftaeroml import pilot_profiles
from reference.hiliftaeroml.pilot import intake
from reference.hiliftaeroml.pilot.contracts import EVALUATOR_VERSION, SCOPES, official_splits
from reference.hiliftaeroml.pilot.jsonio import read_json
from reference.hiliftaeroml.pilot.support_pin import PROFILE_SHA256
from scripts import manage_leaderboard, prepare_hilift_validation, validate_submission


def test_release_consumers_use_same_wire_format_and_pins():
    assert intake.FORMAT == prepare_hilift_validation.PROFILE_FORMAT
    assert intake.FORMAT == manage_leaderboard.HILIFT_NATIVE_FORMAT
    assert intake.FORMAT == validate_submission.HILIFT_NATIVE_FORMAT
    assert intake.support_binding()["manifest_sha256"] == PROFILE_SHA256
    assert intake.intake_open() is True
    spec, support = intake._release()
    assert spec["status"] == support["status"] == "official"
    assert spec["scoring_support"]["submissions_open"] is True
    assert spec["evaluation_reference_version"] == EVALUATOR_VERSION == "hlpw6-aiml-evaluator-v0.3.0"
    assert spec["profile_definition"]["format"] == intake.FORMAT
    assert validate_submission._hilift_legacy_profiles_disabled(spec)
    assert len(spec["splits"]) == len(official_splits()) == 14
    assert {split["id"] for split in spec["splits"]} == set(official_splits())
    assert set(SCOPES) == {"surface_only", "surface_and_volume"}


def test_frozen_candidate_has_no_intake_and_keeps_legacy_replay(monkeypatch):
    frozen = read_json(Path(__file__).parent / "fixtures/hiliftaeroml-candidate-spec.json")
    assert frozen["profile_definition"]["format"] == validate_submission.HILIFT_PROFILE_FORMAT
    assert not validate_submission._hilift_legacy_profiles_disabled(frozen)
    monkeypatch.setattr(
        intake, "read_json", lambda path: frozen if path.name == "submission-spec.json" else read_json(path)
    )
    assert intake.intake_open() is False
    # A partial opening must not let old packages enter the public lifecycle.
    frozen["scoring_support"]["submissions_open"] = True
    assert validate_submission._hilift_legacy_profiles_disabled(frozen)
    assert intake.intake_open() is False


@pytest.mark.parametrize("scope", SCOPES)
def test_scope_and_contract_bound_in_each_native_chunk(scope):
    for name, split in official_splits().items():
        entry = {"submission_id": "method-v1", "split_id": name, "test_case_ids": split["case_ids"],
                 "prediction_scope": scope}
        binding = pilot_profiles._official_split(entry)
        header = pilot_profiles._native_identity(entry, binding, native_v3=True)
        assert header["format"] == intake.FORMAT
        assert header["prediction_scope"] == scope
        assert header["contract_sha256"] == intake.CONTRACT
        assert header["split_id"] == name and header["case_set_id"] == split["case_set_id"]
        assert pilot_profiles._native_identity(entry, binding)["format"] != header["format"]
