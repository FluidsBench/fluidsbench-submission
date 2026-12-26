"""Verify the native scoring contract independently of participant input."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from ...scores import composite_component_group_scores, composite_overall_score
from .. import compact_profiles, dimensional_units
from .contracts import (
    ARCHIVE_REVISION, DATASET_REVISION, SCOPES, SURFACE_ONLY_UNAVAILABLE, ContractError,
    case_identities, contract_identity, dataset_root, official_splits, require_native_release,
    scope_domains, scoring,
)
from .jsonio import read_json, sha256_file
from .packaging import verified_entry_support
from .profiles import encode_profiles, validate_profile_payload, score_profile_payload
from .regional_report import DEFINITION_ID, definition_digest
from .support_pin import DEFAULT_SOURCE, open_profiles

CONTRACT = "087ca50bd2393f1573ceed64a5e7bb42d6b1a32fc527d014cc118115cc5d460a"
FULL = "surface_and_volume"


def check_contract() -> dict:
    root = dataset_root()
    spec = read_json(root / "submission-spec.json")
    if spec["scoring_support"]["submissions_open"] is not False:
        from .intake import intake_open
        if not intake_open():
            raise ContractError("invalid HiLiftAeroML intake state")
    if contract_identity() != CONTRACT:
        raise ContractError("the numerical pilot contract has changed")
    if any(spec[k] != scoring()[k] for k in ("metrics", "overall_score_composite", "component_score_groups", "ranking")):
        raise ContractError("FluidsBench metric or weighting definitions have changed")
    dimensional_units.validate_contract()
    force_path = root / "candidate-evaluator-release-binding.json"
    # Includes the exact six case IDs and CSV hashes, aggregate and source manifest.
    if sha256_file(force_path) != "e8c3fb7c08cba0cdaae47752bb0f765e9fd84b6b5220bbf3a440e98951e54b2b":
        raise ContractError("force release binding differs")
    binding = read_json(force_path)["dataset_force_release_binding"]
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
        for scope in SCOPES:
            pins = verified_entry_support(release, {
                "split_id": key, "prediction_scope": scope, "test_case_ids": item["case_ids"],
            }, f"{key}--{scope}")
            if pins["provider"] != "direct_vtu":
                raise ContractError("native VTU support is required")
    policy = read_json(root / "pilot-scopes-v1.json")
    surface = policy["surface_only_policy"]
    if (policy["schema"] != "fluidsbench-hiliftaeroml-pilot-scopes-v1"
            or policy["dataset_id"] != spec["dataset_id"] or policy["submissions_open"] is not False
            or policy["prediction_scopes"] != list(SCOPES) or policy["default_scope"] != FULL
            or surface["component_weight_renormalization"] is not False
            or surface["maximum_overall_score"] != scoring()["surface_only_maximum_score"]
            or surface["unavailable_component_score"] != 0
            or set(surface["unavailable_component_metric_ids"]) != SURFACE_ONLY_UNAVAILABLE
            or policy["missing_raw_metrics"] != "omit"
            or policy["ranking"] != "shared_within_split_and_release"):
        raise ContractError("surface-only scoring policy differs from the pilot contract")
    # Local view only. The older frozen assembler remains a distinct release.
    spec["overall_score_composite"]["surface_only_policy"] = surface
    return spec


def check_id(value: str) -> None:
    if len(value) > 80 or not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,}-v[1-9][0-9]*", value):
        raise ContractError("use a FluidsBench submission ID such as team-model-v1 (max 80 characters)")


def check_entry(entry: dict) -> None:
    check_id(entry["submission_id"])
    scope_domains(entry["prediction_scope"])
    split = official_splits().get(entry["split_id"])
    if split is None or split["case_ids"] != entry["test_case_ids"]:
        raise ContractError("expected a complete, ordered official split")


def unavailable_metrics(spec: dict, scope: str) -> set[str]:
    scope_domains(scope)
    if scope == FULL:
        return set()
    return {m["id"] for m in spec["metrics"]
            if m["id"].startswith("volume_") or m["id"] == "velocity_profile_r2"}


def check_scores(values: dict, spec: dict, scope: str) -> dict:
    """Cross-check the four scores independently with the FluidsBench reducer."""
    declaration = spec["overall_score_composite"]
    if any(values.get(k) is not None for k in unavailable_metrics(spec, scope)):
        raise ContractError("surface_only must not claim volume or velocity metrics")
    fixed = () if scope == FULL else tuple(declaration["surface_only_policy"]["unavailable_component_metric_ids"])
    scores = composite_component_group_scores(
        values, declaration, spec["component_score_groups"], fixed_zero_component_ids=fixed
    )
    scores["overall_score"] = composite_overall_score(
        values, declaration, fixed_zero_component_ids=fixed
    )
    for key, value in scores.items():
        if not math.isclose(value, values[key], abs_tol=1e-10, rel_tol=1e-12):
            raise ContractError(f"FluidsBench recomputation differs: {key}")
    if values["overall_score"] > scoring()[scope + "_maximum_score"]:
        raise ContractError("overall score exceeds its prediction scope maximum")
    return scores


def audit(profiles: Path, split: str) -> dict:
    """Run non-perfect numerical controls. Never persist controls as predictions."""
    spec = check_contract()
    coverage = check_support_counts()
    reader = open_profiles(profiles)
    ids = official_splits()[split]["case_ids"] if split != "all" else sorted(reader.records)
    for cid in ids:
        support, _ = reader.case(cid)
        cp = support["cp_truth"] * 0.97
        speed = support["velocity_truth_speed_over_uinf"].astype(np.float64) * 1.02
        speed[~support["velocity_valid_mask"]] = np.nan
        payload, metadata, values = encode_profiles(cp, speed, support, FULL)
        arrays = validate_profile_payload(payload, metadata, FULL)
        expected = compact_profiles.encode_compact_predictions(
            support=support, cp_prediction=cp, velocity_speed_over_u_inf=speed
        )
        if not np.array_equal(arrays["cp_q_delta"], expected["cp_q_delta"]) or not np.array_equal(
            compact_profiles.decode_velocity_storage(arrays["velocity_speed_over_u_inf"]),
            expected["velocity_speed_over_u_inf"],
        ):
            raise ContractError(f"{cid}: profile ordering or encoding differs")
        replay = score_profile_payload(arrays, metadata, support, FULL)
        controls = _control_scores(support, cp, speed)
        # Check the Cp-only transport independently of the two-array path.
        surface_payload, surface_meta, _ = encode_profiles(cp, None, support, "surface_only")
        surface_arrays = validate_profile_payload(surface_payload, surface_meta, "surface_only")
        surface = score_profile_payload(surface_arrays, surface_meta, support, "surface_only")
        if (surface != {"cp_cut_r2": replay["cp_cut_r2"], "velocity_profile_r2": None}
                or not np.array_equal(arrays["cp_q_delta"], surface_arrays["cp_q_delta"])):
            raise ContractError(f"{cid}: Cp-only replay differs")
        for key, expected_value in controls.items():
            if not math.isclose(replay[key], expected_value, rel_tol=1e-10, abs_tol=1e-10):
                raise ContractError(f"{cid}: independent {key} quadrature differs")
        if any(not math.isclose(value, replay[k], rel_tol=1e-12, abs_tol=1e-12)
               for k, value in values.items()):
            raise ContractError(f"{cid}: profile replay differs")
    return {"native_identity_coverage": coverage, "control": "perturbed_profiles_only", "cases_checked": len(ids), "split": split,
            "scopes_checked": list(SCOPES), "source": DEFAULT_SOURCE, "contract_sha256": CONTRACT, "submissions_open": spec["scoring_support"]["submissions_open"]}


def check_support_counts() -> dict:
    from ...scoring_support import load_support_release

    support = read_json(dataset_root() / "submission-spec.json")["scoring_support"]
    candidate = support if support["status"] == "official" else support["candidate_manifest"]
    path = dataset_root() / candidate["manifest_file"]
    if sha256_file(path) != candidate["manifest_sha256"]:
        raise ContractError("support manifest differs")
    unique = {s["case_set_id"]: s["case_ids"] for s in official_splits().values()}
    native = case_identities("native")
    seen = set()
    for case_set, ids in unique.items():
        release = load_support_release(path, case_set)
        if list(release.cases) != ids:
            raise ContractError(f"{case_set}: support order differs")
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


def _control_scores(support: dict, cp: np.ndarray, speed: np.ndarray) -> dict:
    """Independent quadrature, not a second call to the encoding/scoring routines."""
    # Two-point Gauss integrates the squared linear interpolant exactly. Centre
    # on the physical graph, not individual disconnected branches or whole rows.
    points = np.arange(len(cp) - 1)
    offsets = support["cp_branch_point_offsets"]
    points = np.delete(points, offsets[1:-1] - 1)
    branches = np.searchsorted(offsets, points, side="right") - 1
    groups = np.stack([support[k][branches] for k in (
        "cp_branch_row_code", "cp_branch_graph_component_code")], axis=1)
    _, group = np.unique(groups, axis=0, return_inverse=True)
    weights = np.diff(support["cp_arc_length_in"])[points] / 2.0
    fractions = np.array([0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3)])

    def interpolate(y):
        return y[points, None] + np.diff(y)[points, None] * fractions

    truth = interpolate(support["cp_truth"])
    prediction = interpolate(np.rint(cp * 1024) / 1024)
    means = np.bincount(group, weights * truth.mean(axis=1)) / np.bincount(group, weights)
    cp_r2 = 1 - np.sum(weights[:, None] * (truth - prediction) ** 2) / np.sum(
        weights[:, None] * (truth - means[group, None]) ** 2
    )
    # Compute station variance using deviations instead of subtracting moments.
    residual, variance = 0.0, 0.0
    valid = support["velocity_valid_mask"]
    for rows in np.split(np.arange(len(speed)), support["velocity_station_row_offsets"][1:-1]):
        rows = rows[valid[rows]]
        w = support["velocity_line_length_weights_in"][rows]
        target = support["velocity_truth_speed_over_uinf"][rows]
        submitted = speed[rows].astype(np.float32).astype(np.float64)
        residual += np.dot(w, (submitted - target) ** 2)
        variance += np.dot(w, (target - np.average(target, weights=w)) ** 2)
    return {"cp_cut_r2": float(cp_r2), "velocity_profile_r2": float(1 - residual / variance)}
