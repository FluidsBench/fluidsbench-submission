from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from reference.hiliftaeroml.compact_profile_evaluator import (
    COMPACT_SUPPORT_RELEASE_ID,
    COMPACT_SUPPORT_RELEASE_STATUS,
    COMPACT_SUPPORT_RELEASE_USAGE,
    REBUILT_COMPACT_SUPPORT_RELEASE_ID,
    CompactProfileEvaluationError,
    open_compact_support_release,
    score_compact_profile_directory,
    write_compact_support_release,
)
from reference.hiliftaeroml.compact_profiles import PREDICTION_ARRAYS, support_sha256
from reference.hiliftaeroml.rebuilt_profile_binding import (
    BINDING_FILE,
    BINDING_SCHEMA,
    SOURCE_MANIFEST_SHA256,
    SOURCE_RELEASE_ID,
    candidate_profile_view,
    verify_rebuilt_source_binding,
)
from scripts import assemble_hiliftaeroml_schema_v3_candidate as assembler
from scripts import import_hiliftaeroml_rebuilt_profile_support as importer
from tests.test_hiliftaeroml_compact_profile_evaluator import (
    CASE_ID,
    CASE_SET_ID,
    SPLIT_ID,
    SUBMISSION_ID,
    _build_directory,
    _change_cp_prediction_only,
    _make_varying_native_case,
    _support_from_native,
    _write_canonical_json,
)


def _binding(tmp_path: Path, manifest_sha: str) -> tuple[Path, dict]:
    candidate = {"status": COMPACT_SUPPORT_RELEASE_STATUS, "usage": COMPACT_SUPPORT_RELEASE_USAGE}
    binding = {
        "schema": BINDING_SCHEMA,
        "dataset_id": "hiliftaeroml",
        "activation_effect": "none",
        "evaluator_support": {
            **candidate, "release_id": REBUILT_COMPACT_SUPPORT_RELEASE_ID, "manifest_sha256": manifest_sha,
        },
        "profile_ground_truth": {
            **candidate, "release_id": SOURCE_RELEASE_ID, "manifest_sha256": SOURCE_MANIFEST_SHA256,
        },
    }
    payload = json.dumps(binding).encode()
    (tmp_path / BINDING_FILE).write_bytes(payload)
    closed = {"status": "not_published", "release_id": None, "manifest_sha256": None}
    specification = {
        "dataset_id": "hiliftaeroml",
        "scoring_support": {"status": "candidate", "submissions_open": False},
        "profile_definition": {
            "evaluator_support": closed,
            "profile_ground_truth": closed,
            "candidate_dry_run_evaluator_support": {
                **candidate, "release_id": COMPACT_SUPPORT_RELEASE_ID, "manifest_sha256": "b" * 64,
            },
        },
        "candidate_dry_run_rebuilt_profiles": {
            "binding_file": BINDING_FILE, "binding_sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    path = tmp_path / "submission-spec.json"
    path.write_text(json.dumps(specification))
    return path, specification


def test_rebuilt_release_round_trip_and_prediction_privacy(tmp_path: Path) -> None:
    outputs = tmp_path / "native"
    hashes = _make_varying_native_case(outputs)
    support = _support_from_native(outputs, hashes)
    root = tmp_path / "rebuilt"
    kwargs = {
        "case_ids": [CASE_ID], "case_sets": {CASE_SET_ID: [CASE_ID]}, "supports": {CASE_ID: support},
        "source_profile_truth_release_id": SOURCE_RELEASE_ID,
        "source_profile_truth_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "release_id": REBUILT_COMPACT_SUPPORT_RELEASE_ID,
    }
    with pytest.raises(CompactProfileEvaluationError, match="source_artifact_sha256 keys differ"):
        write_compact_support_release(release_root=root, source_artifact_sha256=hashes, **kwargs)
    assert not root.exists()
    provenance = {
        "rebuild_receipt": "1" * 64, "upload_manifest": "2" * 64,
        "source_compact_support": support_sha256(support),
        "cp_stencil_payload": "3" * 64, "velocity_stencil_record": "8" * 64,
        "reference_csv": "7" * 64,
    }
    with pytest.raises(CompactProfileEvaluationError, match="imported compact support bytes differ"):
        write_compact_support_release(
            release_root=root,
            source_artifact_sha256={CASE_ID: {**provenance, "source_compact_support": "0" * 64}},
            **kwargs,
        )
    assert not root.exists()
    digest = write_compact_support_release(release_root=root, source_artifact_sha256={CASE_ID: provenance}, **kwargs)
    release = open_compact_support_release(
        release_root=root, expected_manifest_sha256=digest, expected_case_ids=[CASE_ID], case_set_id=CASE_SET_ID,
    )
    assert release.case_records[CASE_ID]["source_artifact_sha256"] == provenance
    spec_path, spec = _binding(tmp_path, digest)
    assert candidate_profile_view(spec, spec_path, candidate_dry_run=False, support_root=root) is spec
    assert candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=None) is spec
    view = assembler._load_candidate_profile_specification(spec_path, root)["profile_definition"]
    assert view["evaluator_support"] == spec["profile_definition"]["evaluator_support"]
    assert view["profile_ground_truth"] == spec["profile_definition"]["profile_ground_truth"]
    assert spec["profile_definition"]["candidate_dry_run_evaluator_support"]["release_id"] == COMPACT_SUPPORT_RELEASE_ID
    new_support = view["candidate_dry_run_evaluator_support"]
    new_truth = view["candidate_dry_run_profile_ground_truth"]
    verify_rebuilt_source_binding(release, new_support, new_truth)
    with pytest.raises(CompactProfileEvaluationError, match="source-truth binding differs"):
        verify_rebuilt_source_binding(release, new_support, {**new_truth, "manifest_sha256": "f" * 64})

    profiles = tmp_path / "profiles"
    _, scores = _build_directory(
        outputs=outputs, release=root, manifest_sha=digest, source_hashes=hashes, destination=profiles,
    )
    assert score_compact_profile_directory(
        profiles_root=profiles, support_release_root=root, support_manifest_sha256=digest,
        submission_id=SUBMISSION_ID, split_id=SPLIT_ID, case_set_id=CASE_SET_ID,
        expected_case_ids=[CASE_ID], opened_support_release=release,
    ) == scores
    (prediction_path,) = profiles.rglob("*.npz")
    with np.load(prediction_path, allow_pickle=False) as prediction:
        assert prediction.files == list(PREDICTION_ARRAYS)

    updated_hashes = _change_cp_prediction_only(outputs)
    _, updated_scores = _build_directory(
        outputs=outputs, release=root, manifest_sha=digest, source_hashes=updated_hashes,
        destination=tmp_path / "other-predictions", opened_support_release=release,
    )
    assert updated_scores[CASE_ID]["cp_cut_r2"] != scores[CASE_ID]["cp_cut_r2"]
    hashes = updated_hashes

    different_reference = {**support, "cp_truth": support["cp_truth"] * 1.000001}
    wrong_reference_root = tmp_path / "wrong-reference-support"
    reference_digest = write_compact_support_release(
        release_root=wrong_reference_root,
        source_artifact_sha256={CASE_ID: {**provenance, "source_compact_support": support_sha256(different_reference)}},
        **{**kwargs, "supports": {CASE_ID: different_reference}},
    )
    with pytest.raises(CompactProfileEvaluationError, match="native cp_truth differs"):
        _build_directory(outputs=outputs, release=wrong_reference_root, manifest_sha=reference_digest,
                         source_hashes=hashes, destination=tmp_path / "wrong-reference")

    metrics_path = outputs / CASE_ID / "volume_submission_stream/velocity_profile_metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["stencil_record_sha256"] = "9" * 64
    _write_canonical_json(metrics_path, metrics)
    hashes[CASE_ID]["velocity_profile_metrics"] = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    rejected = tmp_path / "wrong-stencil"
    with pytest.raises(CompactProfileEvaluationError, match="do not bind the rebuilt stencils"):
        _build_directory(outputs=outputs, release=root, manifest_sha=digest,
                         source_hashes=hashes, destination=rejected, opened_support_release=release)
    assert not rejected.exists()

    (root / "manifest.json").write_bytes((root / "manifest.json").read_bytes() + b"\n")
    with pytest.raises(CompactProfileEvaluationError, match="not canonical JSON"):
        candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=root)


def test_rebuilt_binding_rejects_open_intake_and_preserves_legacy_selection(tmp_path: Path) -> None:
    spec_path, spec = _binding(tmp_path, "b" * 64)
    support_root = tmp_path / "support"
    support_root.mkdir()
    manifest_path = support_root / "manifest.json"
    _write_canonical_json(manifest_path, {"release_id": COMPACT_SUPPORT_RELEASE_ID})
    legacy = spec["profile_definition"]["candidate_dry_run_evaluator_support"]
    legacy["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=support_root) is spec
    _write_canonical_json(manifest_path, {"release_id": REBUILT_COMPACT_SUPPORT_RELEASE_ID})
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    spec_path, spec = _binding(tmp_path, digest)
    spec["scoring_support"]["submissions_open"] = True
    with pytest.raises(CompactProfileEvaluationError, match="closed HiLiftAeroML candidate"):
        candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=support_root)
    spec["scoring_support"]["submissions_open"] = False
    with manifest_path.open("wb") as handle:
        handle.truncate((8 << 20) + 1)
    with pytest.raises(CompactProfileEvaluationError, match="bounded input contract"):
        candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=support_root)
    _write_canonical_json(manifest_path, {"release_id": REBUILT_COMPACT_SUPPORT_RELEASE_ID})
    (tmp_path / BINDING_FILE).write_text("{}")
    with pytest.raises(CompactProfileEvaluationError, match="differs from its private binding"):
        candidate_profile_view(spec, spec_path, candidate_dry_run=True, support_root=support_root)


def test_import_refuses_unpinned_manifest_and_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    manifest = source / "profile-manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Source manifest SHA-256 differs"):
        importer.import_support(source, output)
    assert not output.exists()
    (tmp_path / "link").symlink_to(manifest)
    with pytest.raises(ValueError, match="Unsafe or missing input"):
        importer.local_file(tmp_path, "link")


def test_import_official_split_order_matches_repository() -> None:
    splits, groups = importer.benchmark_splits(importer.SPEC_PATH)
    assert (len(splits), len(groups)) == (14, 8)
    assert len(set().union(*groups.values())) == 1355
    assert len(splits["single_aoa_4"]["case_ids"]) == 36
