"""Check the native preview against the existing, still-closed FluidsBench spec."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ...scores import composite_component_group_scores, composite_overall_score
from .. import compact_profiles, dimensional_units
from .contracts import (
    ARCHIVE_REVISION, DATASET_REVISION, case_identities, ContractError, contract_identity, dataset_root, official_splits, require_native_release, scoring,
)
from .jsonio import read_json, sha256_file
from .packaging import verified_entry_support
from .profiles import encode_profiles, validate_profile_payload, score_profile_payload
from .regional_report import DEFINITION_ID, definition_digest
from .support_pin import DEFAULT_SOURCE, open_profiles

CONTRACT = "087ca50bd2393f1573ceed64a5e7bb42d6b1a32fc527d014cc118115cc5d460a"
SCOPE = "surface_and_volume"


def check_contract() -> dict:
    root = dataset_root()
    spec = read_json(root / "submission-spec.json")
    if spec["scoring_support"]["submissions_open"] is not False:
        raise ContractError("this command is only for the closed pilot")
    if contract_identity() != CONTRACT:
        raise ContractError("the numerical pilot contract has changed")
    if any(spec[k] != scoring()[k] for k in ("metrics", "overall_score_composite", "component_score_groups", "ranking")):
        raise ContractError("FluidsBench metric or weighting definitions have changed")
    dimensional_units.validate_contract()
    binding = read_json(root / "candidate-evaluator-release-binding.json")["dataset_force_release_binding"]
    if (binding["release_revision"] != DATASET_REVISION or binding["archive_source_inventory_revision"] != ARCHIVE_REVISION
            or binding["release_tag"] != "force-mom-overrides-v1.1"
            or len(binding["per_case_csv_sha256"]) != 6 or binding["aggregate"]["changed_rows"] != 6):
        raise ContractError("force or archive revision differs")
    release = require_native_release()
    if (release["regional_definition_id"] != DEFINITION_ID or
            definition_digest() != "5676615d399f95128e8b34e479ddff85168baf5226ac56f2529cf5aec64dadc8"):
        raise ContractError("coordinate region definitions have changed")
    splits = official_splits()
    if len(spec["splits"]) != 14 or {s["id"] for s in spec["splits"]} != set(splits):
        raise ContractError("expected the 14 official FluidsBench splits")
    for binding in spec["splits"]:
        key = binding["id"]
        path = root / "splits" / f"{key}.json"
        item = splits[key]
        if (binding["index_file"] != f"splits/{key}.json" or path.is_symlink()
                or sha256_file(path) != binding["sha256"]
                or any(item[k] != binding[k] for k in ("case_set_id", "case_count"))
                or any(item.get(k) != v for k, v in read_json(path).items())):
            raise ContractError(f"{key}: split identity or case order differs")
        pins = verified_entry_support(release, {
            "split_id": key, "prediction_scope": SCOPE, "test_case_ids": item["case_ids"],
        }, f"{key}--{SCOPE}")
        if pins["provider"] != "direct_vtu":
            raise ContractError("native VTU support is required")
    return spec


def check_entry(entry: dict) -> None:
    if entry["prediction_scope"] != SCOPE:
        raise ContractError("FluidsBench requires both surface and volume predictions")
    split = official_splits().get(entry["split_id"])
    if split is None or split["case_ids"] != entry["test_case_ids"]:
        raise ContractError("expected a complete, ordered official split")


def check_scores(values: dict, spec: dict) -> dict:
    """Use FluidsBench's independent reducer, not the pilot's reported scores."""
    declaration = spec["overall_score_composite"]
    scores = composite_component_group_scores(values, declaration, spec["component_score_groups"])
    scores["overall_score"] = composite_overall_score(values, declaration)
    for key, value in scores.items():
        if not math.isclose(value, values[key], abs_tol=1e-10, rel_tol=1e-12):
            raise ContractError(f"FluidsBench recomputation differs: {key}")
    return scores


def audit(profiles: Path, split: str) -> dict:
    """Run non-perfect numerical controls. Never persist controls as predictions."""
    check_contract()
    coverage = check_support_counts()
    reader = open_profiles(profiles)
    ids = official_splits()[split]["case_ids"] if split != "all" else sorted(reader.records)
    for cid in ids:
        support, _ = reader.case(cid)
        cp = support["cp_truth"] * 0.97
        speed = support["velocity_truth_speed_over_uinf"].astype(np.float64) * 1.02
        speed[~support["velocity_valid_mask"]] = np.nan
        payload, metadata, values = encode_profiles(cp, speed, support, SCOPE)
        arrays = validate_profile_payload(payload, metadata, SCOPE)
        expected = compact_profiles.encode_compact_predictions(
            support=support, cp_prediction=cp, velocity_speed_over_u_inf=speed
        )
        if not np.array_equal(arrays["cp_q_delta"], expected["cp_q_delta"]) or not np.array_equal(
            compact_profiles.decode_velocity_storage(arrays["velocity_speed_over_u_inf"]),
            expected["velocity_speed_over_u_inf"],
        ):
            raise ContractError(f"{cid}: profile ordering or encoding differs")
        replay = score_profile_payload(arrays, metadata, support, SCOPE)
        if any(not math.isclose(value, replay[k], rel_tol=1e-12, abs_tol=1e-12)
               for k, value in values.items()):
            raise ContractError(f"{cid}: profile replay differs")
    return {"native_identity_coverage": coverage, "control": "perturbed_profiles_only", "cases_checked": len(ids), "split": split,
            "source": DEFAULT_SOURCE, "contract_sha256": CONTRACT, "submissions_open": False}


def check_support_counts() -> dict:
    from ...scoring_support import load_support_release

    candidate = read_json(dataset_root() / "submission-spec.json")["scoring_support"]["candidate_manifest"]
    path = dataset_root() / candidate["manifest_file"]
    if sha256_file(path) != candidate["manifest_sha256"]:
        raise ContractError("candidate support manifest differs")
    unique = {s["case_set_id"]: s["case_ids"] for s in official_splits().values()}
    native = case_identities("native")
    seen = set()
    for case_set, ids in unique.items():
        release = load_support_release(path, case_set)
        if list(release.cases) != ids:
            raise ContractError(f"{case_set}: candidate support order differs")
        for cid, case in release.cases.items():
            instances = {s["support_id"]: s for s in case["support_instances"]}
            for domain, name in (("surface", "surface-native-points-v1"), ("volume", "volume-native-valid-points-v1")):
                expected = native[cid][domain]
                row = instances[name]
                params = row["parameters"]
                if (row["entity_count"] != expected["expected_count"]
                        or params["raw_point_count"] != expected["native_point_count"]
                        or params["scored_point_count"] != expected["expected_count"]):
                    raise ContractError(f"{cid}: {domain} point counts differ")
                if domain == "surface" and params["dual_area"]["payload_sha256"] != expected["dual_area"]["payload_sha256"]:
                    raise ContractError(f"{cid}: surface area binding differs")
                if domain == "volume" and params["excluded_raw_ids_sha256"] != expected["excluded_raw_ids_sha256"]:
                    raise ContractError(f"{cid}: volume mask binding differs")
            seen.add(cid)
    return {"case_sets": len(unique), "unique_cases": len(seen)}
