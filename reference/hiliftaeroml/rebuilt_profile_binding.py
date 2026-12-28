"""Select the rebuilt profile binding for an explicit, closed HiLiftAeroML dry run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .compact_profile_evaluator import (
    COMPACT_SUPPORT_RELEASE_STATUS,
    COMPACT_SUPPORT_RELEASE_USAGE,
    REBUILT_COMPACT_SUPPORT_RELEASE_ID,
    CompactProfileEvaluationError,
    CompactSupportRelease,
    read_compact_support_manifest,
)
from .native_profiles import NativeProfileError, load_json

SOURCE_RELEASE_ID = "hiliftaeroml-public-vtu-x86-profile-review-v1"
SOURCE_MANIFEST_SHA256 = "96486ce3e0a7e0eb45dfcd86b75c9b30f3f51b55453c9a8437989d013605a8ad"
BINDING_FILE = "candidate-rebuilt-profile-binding.json"
BINDING_SCHEMA = "hiliftaeroml-candidate-rebuilt-profile-binding-v1"

_CLOSED = {"status": "not_published", "release_id": None, "manifest_sha256": None}
_CANDIDATE = {
    "status": COMPACT_SUPPORT_RELEASE_STATUS,
    "usage": COMPACT_SUPPORT_RELEASE_USAGE,
}


def _closed_repo(specification: dict[str, Any], profiles: dict[str, Any]) -> bool:
    scoring = specification.get("scoring_support", {})
    return (
        specification.get("dataset_id") == "hiliftaeroml"
        and scoring.get("submissions_open") is False
        and scoring.get("status") in {"candidate", "owner_review_required"}
        and profiles.get("evaluator_support") == _CLOSED
        and profiles.get("profile_ground_truth") == _CLOSED
    )


def candidate_profile_view(
    specification: dict[str, Any],
    specification_path: Path,
    *,
    candidate_dry_run: bool,
    support_root: Path | None,
) -> dict[str, Any]:
    """Use rebuilt declarations only for the registered local release bytes.

    Historical support stays selectable by its original manifest digest. This
    view never alters the input specification or any of its public declarations.
    The evaluator must still open the entire release against the selected digest.
    """
    profiles = specification.get("profile_definition", {})
    if not candidate_dry_run or support_root is None or not isinstance(profiles, dict):
        return specification
    registration = specification.get("candidate_dry_run_rebuilt_profiles")
    if registration is None:
        return specification
    try:
        manifest, observed = read_compact_support_manifest(support_root)
        legacy = profiles.get("candidate_dry_run_evaluator_support", {})
        if observed == legacy.get("manifest_sha256"):
            return specification
        if manifest.get("release_id") != REBUILT_COMPACT_SUPPORT_RELEASE_ID:
            raise CompactProfileEvaluationError("compact support manifest differs from its explicit binding")
        if not _closed_repo(specification, profiles):
            raise CompactProfileEvaluationError("rebuilt profiles require a closed HiLiftAeroML candidate")
        if (
            not isinstance(registration, dict)
            or set(registration) != {"binding_file", "binding_sha256"}
            or registration["binding_file"] != BINDING_FILE
        ):
            raise CompactProfileEvaluationError("rebuilt profile binding registration differs")
        binding, digest = load_json(specification_path.parent / BINDING_FILE, label="rebuilt profile binding")
    except (NativeProfileError, OSError) as error:
        raise CompactProfileEvaluationError(str(error)) from error
    support = {**_CANDIDATE, "release_id": REBUILT_COMPACT_SUPPORT_RELEASE_ID, "manifest_sha256": observed}
    truth = {**_CANDIDATE, "release_id": SOURCE_RELEASE_ID, "manifest_sha256": SOURCE_MANIFEST_SHA256}
    if digest != registration["binding_sha256"] or binding != {
        "schema": BINDING_SCHEMA,
        "dataset_id": "hiliftaeroml",
        "activation_effect": "none",
        "evaluator_support": support,
        "profile_ground_truth": truth,
    }:
        raise CompactProfileEvaluationError("rebuilt compact support or source truth differs from its private binding")
    return {
        **specification,
        "profile_definition": {
            **profiles,
            "candidate_dry_run_evaluator_support": support,
            "candidate_dry_run_profile_ground_truth": truth,
        },
    }


def verify_rebuilt_source_binding(
    release: CompactSupportRelease, support: dict[str, Any], truth: Any
) -> None:
    """Cross-check canonical release provenance before scoring rebuilt profiles."""
    if support.get("release_id") != REBUILT_COMPACT_SUPPORT_RELEASE_ID:
        return
    if (
        not isinstance(truth, dict)
        or release.release_id != support["release_id"]
        or release.source_profile_truth_release_id != truth.get("release_id")
        or release.source_profile_truth_manifest_sha256 != truth.get("manifest_sha256")
    ):
        raise CompactProfileEvaluationError("compact support source-truth binding differs")
