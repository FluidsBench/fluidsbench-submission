"""Board wiring only: isolated package stubs, never release artifacts or claims."""

from copy import deepcopy
from unittest.mock import call, patch

import pytest

from scripts import manage_leaderboard as board


FORMAT = "fluidsbench-hiliftaeroml-native-profile-chunks-v3"
GATE = "reference.hiliftaeroml.pilot.intake.intake_open"
REVIEW = dict(
    validated_by="Reviewer", validated_at="2026-01-02T12:00:00Z",
    approved_by="Maintainer", approved_at="2026-01-03",
    pull_request_url="https://github.com/example/test/pull/1",
)


@pytest.fixture
def manifest():
    return {
        "data_release": {"status": "prototype_dummy_data", "source_ref": "dev"},
        "metric_definitions": [{"id": "overall_score", "unit": "points"}],
        "datasets": [{
            "name": "HiLiftAeroML", "slug": "hiliftaeroml",
            "ranking": {
                "metric_id": "overall_score", "direction": "higher", "decimal_places": 1,
                "method": "competition", "rounding": "decimal_half_up",
            },
        }],
    }


def contributor(scope="surface_only", score=60):
    metrics = {"overall_score": score, "cp_cut_r2": 0.9}
    if scope == "surface_and_volume":
        metrics.update(volume_pressure_mae=2, volume_velocity_rel_l2=3, velocity_profile_r2=0.8)
    return {
        "$schema": "https://fluidsbench.org/schemas/v3/submission.schema.json",
        "schema_version": "3.0", "dataset": "HiLiftAeroML", "dataset_id": "hiliftaeroml",
        "submission_id": "private-v1", "submitted_at": "2026-01-01", "split_id": "full",
        "case_set_id": "test", "prediction_scope": scope, "metric_values": metrics,
        "parameter_count_millions": 12,
        "reproducibility": {"contract_version": "open-reproducibility-3.0"},
        "evaluation": {"reference_version": "test-v1", "evidence_sha256": "a" * 64},
        "scoring_support": {"status": "official", "release_id": "test-v1", "manifest_sha256": "b" * 64},
        "profile_data": {
            "format": FORMAT, "index_file": "profiles/index.json",
            "profile_ground_truth_release_id": "test-v1",
            "profile_ground_truth_manifest_sha256": "c" * 64,
        },
        "spatial_discretization": {"file": "discretization.json", "sha256": "d" * 64},
        "case_metrics": {"file": "metrics/cases.json", "sha256": "e" * 64},
    }


def stage(root, row):
    directory = root / "submissions" / "hiliftaeroml" / row["submission_id"]
    board.write_json(directory / "profiles/index.json", {})
    board.write_json(directory / "discretization.json", {"case_manifest": {"file": "discretization/cases.jsonl"}})
    path = directory / "submission.json"
    board.write_json(path, row)
    return path


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("scope,score", [("surface_only", 60), ("surface_and_volume", 87.25)])
def test_private_preview_and_reviewed_dev_row_share_paths_and_ranking(tmp_path, manifest, scope, score, enabled):
    source = contributor(scope, score)
    if not enabled:
        source["scoring_support"]["status"] = "candidate"
    path = stage(tmp_path, source)
    with (
        patch(GATE, return_value=enabled),
        patch.object(board, "validate_submission_file", return_value=([], {})) as validate,
        patch.object(board, "submission_files", side_effect=AssertionError),
        patch.object(board, "write_json", side_effect=AssertionError),
        patch.object(board, "build_claim_record", side_effect=AssertionError),
    ):
        preview = board.preview_hilift_submission(path.parent, manifest=manifest)
        validate.assert_called_once_with(
            path, board.manifest_with_benchmark_contract(manifest),
            contributor_stage=enabled, candidate_dry_run=not enabled, require_registered_path=False,
        )
    assert board.load_json(path) == source
    assert preview["private_preview"] is True
    assert not {"approval", "maintainer_validation", "$schema", "claim_id"} & preview.keys()
    assert preview["claim_eligibility"]["reason_code"] == "private_preview"
    assert not preview["claim_eligibility"]["academic_citation"]
    assert not preview["claim_eligibility"]["promotion"]
    with pytest.raises(ValueError, match="private preview"):
        board.build_claim_record(manifest, preview, 0)
    prefix = "submissions/hiliftaeroml/private-v1/"
    assert preview["profile_data"]["index_file"] == prefix + "profiles/index.json"
    assert preview["profile_data"]["index_sha256"] == board.sha256_file(path.parent / "profiles/index.json")
    assert preview["profile_data"]["format"] == FORMAT
    assert preview["scoring_support"] == source["scoring_support"]
    spatial = preview["spatial_discretization"]
    assert spatial["file"] == prefix + "discretization.json"
    assert spatial["summary"]["case_manifest"]["file"] == prefix + "discretization/cases.jsonl"
    assert preview["case_metrics"]["file"] == prefix + "metrics/cases.json"
    assert preview["metric_values"] == source["metric_values"]
    assert preview["prediction_scope"] == scope
    assert preview["ranking"]["ranked_result_count"] == 1
    assert preview["ranking"]["value"] == score
    assert preview["ranking"]["display_value"] == ("60.0" if score == 60 else "87.3")

    if not enabled:
        return  # A closed rehearsal must never be passed on for approval.

    with (
        patch.object(board, "ROOT", tmp_path), patch.object(board, "submission_files", return_value=[path]),
        patch(GATE, return_value=True), patch.object(board, "validate_many", return_value=([], {})) as check,
        patch.object(board, "validate_submission_file", return_value=([], {})) as verify,
    ):
        assert board.source_rows_by_dataset(manifest)["HiLiftAeroML"] == []
        assert not board.approve_submission(path, **REVIEW, dry_run=False, update_existing=False, rebuild_feeds=False)
        assert check.call_args_list == [call([path], contributor_stage=True), call([path])]
        rows = board.latest_rows_by_dataset(board.source_rows_by_dataset(manifest))
        verify.assert_called_once_with(path, manifest)
        # Production normalizes the manifest before ranking (including the metric unit).
        board.add_release_rankings(board.manifest_with_benchmark_contract(manifest), rows)
        reviewed, = rows["HiLiftAeroML"]
        assert reviewed["maintainer_validation"]["status"] == "validated"
        assert not reviewed["claim_eligibility"]["promotion"]
        assert "private_preview" not in reviewed
        for key in preview.keys() - {"private_preview", "claim_eligibility"}:
            assert reviewed[key] == preview[key]


def test_scopes_share_competition_ranks_only_within_split(manifest):
    rows = [contributor("surface_and_volume", 70), contributor(), contributor("surface_and_volume", 59.95),
            contributor("surface_only", 59.94), contributor("surface_only", 10)]
    for i, row in enumerate(rows):
        row["submission_id"] = f"private-{i}-v1"
    rows[-1]["split_id"] = "other"
    board.add_release_rankings(manifest, {"HiLiftAeroML": rows})
    assert [r["ranking"]["rank"] for r in rows] == [1, 2, 2, 4, 1]
    assert [r["ranking"]["ranked_result_count"] for r in rows] == [4, 4, 4, 4, 1]
    assert rows[1]["ranking"]["tie_count"] == 2


@pytest.mark.parametrize("extra", [
    {"overall_score": 60.001}, {"overall_score": float("nan")}, {"volume_velocity_mae": None},
    {"volume_pressure_rel_l1": 0}, {"velocity_profile_r2": 0},
])
def test_reject_invalid_surface_values_before_rounding(manifest, extra):
    row = contributor()
    row["metric_values"].update(extra)
    with pytest.raises(ValueError, match="surface_only"):
        board.add_release_rankings(manifest, {"HiLiftAeroML": [row]})


def test_preview_rejects_unvalidated_or_approved_packages(tmp_path, manifest):
    path = stage(tmp_path, contributor())
    with (
        patch(GATE, return_value=False),
        patch.object(board, "validate_submission_file", return_value=(["bad evidence"], {})),
    ):
        with pytest.raises(ValueError, match="bad evidence"):
            board.preview_hilift_submission(path, manifest=manifest)
    board.write_json(path, {**contributor(), "approval": {"status": "approved"}})
    with pytest.raises(ValueError, match="unapproved"):
        board.preview_hilift_submission(path, manifest=manifest)


@pytest.mark.parametrize("enabled", [False, None, 1, OSError("unavailable")])
def test_approval_and_source_fail_closed(tmp_path, manifest, enabled):
    row = contributor()
    path = stage(tmp_path, row)
    with (
        patch.object(board, "ROOT", tmp_path), patch.object(board, "submission_files", return_value=[path]),
        patch(GATE, side_effect=[enabled] * 3), patch.object(board, "validate_many", side_effect=AssertionError),
    ):
        errors = board.approve_submission(path, **REVIEW, dry_run=True, update_existing=True, rebuild_feeds=False)
        assert "approval is closed" in errors[0]
        with pytest.raises(ValueError, match="approval is closed"):
            board.approval_documents(row, path.parent, **REVIEW)
        board.write_json(path, {**row, "approval": {"status": "approved"}})
        with pytest.raises(ValueError, match="approval is closed"):
            board.source_rows_by_dataset(manifest)
    assert not (path.parent / "maintainer-validation.json").exists()


def test_open_intake_never_promotes_candidate_or_bypasses_verification(tmp_path, manifest):
    row = contributor()
    path = stage(tmp_path, row)
    candidate = deepcopy(row)
    candidate["profile_data"]["format"] = "fluidsbench-hiliftaeroml-compact-profile-chunks-v2-candidate"
    with (
        patch.object(board, "ROOT", tmp_path), patch.object(board, "submission_files", return_value=[path]),
        patch(GATE, return_value=True),
        patch.object(board, "validate_many", side_effect=[([], {}), (["bad receipt"], {})]),
    ):
        with pytest.raises(ValueError, match="native"):
            board.approval_documents(candidate, path.parent, **REVIEW)
        candidate["profile_data"]["format"] = FORMAT
        candidate["scoring_support"]["status"] = "candidate"
        with pytest.raises(ValueError, match="official"):
            board.approval_documents(candidate, path.parent, **REVIEW)
        errors = board.approve_submission(path, **REVIEW, dry_run=False, update_existing=False, rebuild_feeds=False)
        assert "bad receipt" in errors[0]
        assert board.load_json(path) == row
        assert not (path.parent / "maintainer-validation.json").exists()
        board.write_json(path, {**row, "approval": {"status": "approved"}})
        with patch.object(board, "validate_submission_file", return_value=(["invalid evidence"], {})):
            with pytest.raises(ValueError, match="invalid evidence"):
                board.source_rows_by_dataset(manifest)
        board.write_json(path, {**row, "approval": {"status": "prototype"}})
        assert not board.source_rows_by_dataset(manifest)["HiLiftAeroML"]


def test_historical_prototype_keeps_existing_feed_policy(tmp_path, manifest):
    path = stage(tmp_path, {
        "schema_version": "1.0", "submission_id": "historical-v1", "dataset_id": "hiliftaeroml",
        "dataset": "HiLiftAeroML", "split_id": "full", "approval": {"status": "prototype"},
        "profile_data": {"index_file": "profiles/index.json"}, "metric_values": {"overall_score": 10},
    })
    with (
        patch.object(board, "ROOT", tmp_path), patch.object(board, "submission_files", return_value=[path]),
        patch(GATE, side_effect=AssertionError),
    ):
        rows = board.source_rows_by_dataset(manifest)
        board.add_release_rankings(manifest, rows)
        row, = rows["HiLiftAeroML"]
        assert row["claim_eligibility"]["reason_code"] == "prototype_dummy_data"
        assert "private_preview" not in row
        manifest["data_release"]["status"] = "official"
        assert not board.source_rows_by_dataset(manifest)["HiLiftAeroML"]


@pytest.mark.parametrize("schema_version", ["2.0", "3.0"])
def test_open_intake_rejects_old_format_even_with_approval_label(tmp_path, manifest, schema_version):
    manifest["data_release"]["status"] = "official"
    row = contributor()
    row["schema_version"] = schema_version
    row["profile_data"]["format"] = "fluidsbench-hiliftaeroml-compact-profile-chunks-v2-candidate"
    path = stage(tmp_path, row)
    with (
        patch.object(board, "ROOT", tmp_path), patch.object(board, "submission_files", return_value=[path]),
        patch(GATE, return_value=True),
    ):
        assert not board.source_rows_by_dataset(manifest)["HiLiftAeroML"]
        board.write_json(path, {**row, "approval": {"status": "approved"}})
        with pytest.raises(ValueError, match="native"):
            board.source_rows_by_dataset(manifest)


def test_unreleased_publication_checks_native_truth_not_display_catalog(manifest):
    manifest["data_release"].update(
        status="unreleased",
        profile_ground_truth_publication={
            "release_id": "test-release", "manifest_sha256": "a" * 64,
            "manifest_url": "https://example.test/test-release/manifest.json",
        },
    )
    manifest["datasets"][0]["scoring_support"] = {"status": "official", "submissions_open": True}
    truth = {"release_id": "native-test", "manifest_sha256": "b" * 64}
    spec = {"profile_definition": {"profile_ground_truth": truth}}
    with (
        patch.object(board, "submission_files", side_effect=AssertionError),
        patch.object(board, "load_json", return_value=spec),
        patch.object(board.Path, "read_bytes", return_value=b""),
        patch.object(board, "publication_errors", return_value=[]) as verify,
    ):
        assert board.source_rows_by_dataset(manifest) == {"HiLiftAeroML": []}
        board.release_contract_errors(manifest)
        assert verify.call_args.kwargs["dataset_truth_bindings"]["hiliftaeroml"] == truth


def test_check_compares_stored_manifest_not_overlay(manifest):
    manifest["data_release"]["status"] = "unreleased"
    overlay = deepcopy(manifest)
    overlay["datasets"][0]["profile_definition"] = {"format": FORMAT}
    with (
        patch.object(board.sys, "argv", ["manage_leaderboard.py", "check"]),
        patch.object(board, "load_json", return_value=manifest),
        patch.object(board, "manifest_with_benchmark_contract", return_value=overlay),
        patch.object(board, "validate_many", return_value=([], {})),
        patch.object(board, "release_contract_errors", return_value=[]) as validate_release,
        patch.object(board, "check_generated_feeds", return_value=["stale datasets"]) as check,
    ):
        assert board.main() == 1
        validate_release.assert_called_once_with(overlay)
        check.assert_called_once_with(manifest)
