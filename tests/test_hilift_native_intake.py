"""Release and encoding boundaries for the native v3 result tree."""

import pytest

from reference.hiliftaeroml import pilot_profiles
from reference.hiliftaeroml.pilot import intake
from reference.hiliftaeroml.pilot.contracts import SCOPES, official_splits
from reference.hiliftaeroml.pilot.support_pin import PROFILE_SHA256
from scripts import manage_leaderboard, prepare_hilift_validation, validate_submission


def test_release_consumers_use_same_wire_format_and_pins():
    assert intake.FORMAT == prepare_hilift_validation.PROFILE_FORMAT
    assert intake.FORMAT == manage_leaderboard.HILIFT_NATIVE_FORMAT
    assert intake.FORMAT == validate_submission.HILIFT_NATIVE_FORMAT
    assert intake.support_binding()["manifest_sha256"] == PROFILE_SHA256
    assert not intake.intake_open()
    spec, support = intake._release()
    assert support["status"] == "candidate"
    assert len(spec["splits"]) == 14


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
