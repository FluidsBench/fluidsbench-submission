"""Stage compact-v2 or draft surface-only Cp chunks from a verified native evaluation.

The pilot's support manifest identifies the input, not a FluidsBench release.
An index would assert an evaluator release binding, so deliberately omit it.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import compact_profile_evaluator as evaluator
from . import compact_profiles as compact
from .native_profiles import load_json
from .pilot import profiles as pilot_profiles
from .pilot.contracts import SCOPES, dataset_identity, scope_domains

_SURFACE = "surface_only"
_CASES_PER_CHUNK = 10
_SPEC = evaluator.COMPACT_PROFILE_CONTRACT_PATH.parent / "submission-spec.json"
_DATASET = dataset_identity()


def _official_split(entry: dict) -> dict:
    specification, _ = load_json(_SPEC, label="HiLiftAeroML specification")
    binding = next(
        (s for s in specification["splits"] if s["id"] == entry.get("split_id")), None
    )
    if binding is None:
        raise ValueError("pilot split is not a FluidsBench split")
    split, digest = load_json(_SPEC.parent / binding["index_file"], label="official split")
    if (
        digest != binding["sha256"]
        or split["split_id"] != binding["id"]
        or split["case_set_id"] != binding["case_set_id"]
        or split["dataset_id"] != _DATASET["id"]
        or split["case_ids"] != entry.get("test_case_ids")
    ):
        raise ValueError("pilot entry differs from the ordered FluidsBench split")
    return split


def _inputs(root: Path, profiles, *, native_v3=False) -> tuple[str, dict, list[dict], list[dict]]:
    def read(name: str) -> tuple[dict, str]:
        return load_json(evaluator._safe_child(root, name, name), label=name)

    entry, entry_sha = read("entry.json")
    result, _ = read("result.json")
    evaluation, _ = read("evaluation.json")
    index, _ = read("profiles/index.json")
    metrics, _ = read("metrics/cases.json")
    if (
        entry.get("schema") != "hlpw6-aiml-entry-v1"
        or type(entry.get("schema_version")) is not int
        or entry["schema_version"] != 1
        or result.get("schema") != "hlpw6-aiml-result-v1"
        or type(result.get("schema_version")) is not int
        or result["schema_version"] != 1
        or result.get("status") != "complete"
        or result.get("evaluation_kind") != "native_predictions"
        or result.get("dataset") != _DATASET
        or result.get("submission") != entry
        or evaluation.get("demonstration") is not False
        or evaluation.get("entry_sha256") != entry_sha
        or not isinstance(result.get("evaluator"), dict)
        or evaluation.get("evaluator_identity") != result["evaluator"]
        or index.get("schema") != "hlpw6-aiml-profile-index-v1"
        or metrics.get("schema") != "hlpw6-aiml-case-metrics-v1"
    ):
        raise ValueError("expected a complete, matching native pilot evaluation")
    scope = evaluation.get("declared_scope")
    if scope not in SCOPES or any(
        doc.get("prediction_scope") != scope for doc in (entry, result, index)
    ):
        raise ValueError("unsupported or inconsistent pilot prediction scope")
    manifest = evaluator._require_sha(
        result.get("profile_support_manifest_sha256"), "pilot support"
    )
    if (
        evaluation.get("profile_support_manifest_sha256") != manifest
        or getattr(profiles, "manifest_sha256", manifest) != manifest
    ):
        raise ValueError("pilot profile support manifest differs")

    split = _official_split(entry)
    ids = split["case_ids"]
    declared = result.get("split")
    if (
        not isinstance(declared, dict)
        or declared.get("official") is not True
        or declared.get("split_id") != split["split_id"]
        or declared.get("test_case_ids") != ids
        or declared.get("test_case_count") != len(ids)
        or declared.get("case_set_sha256") != split["case_set_sha256"]
        or evaluation.get("support_identity") != f"{split['split_id']}--{scope}"
    ):
        raise ValueError("pilot result or evaluation split identity differs")
    for doc in (index, metrics):
        rows = doc.get("cases")
        if not isinstance(rows, list) or [
            row.get("case_id") if isinstance(row, dict) else None for row in rows
        ] != ids:
            raise ValueError("pilot cases must cover the exact ordered split")
    return scope, _native_identity(entry, split, native_v3=native_v3), index["cases"], metrics["cases"]


def _native_identity(entry: dict, split: dict, *, native_v3=False) -> dict:
    submission = entry.get("submission_id")
    if not isinstance(submission, str) or not evaluator._SAFE_SUBMISSION_ID.fullmatch(submission):
        raise ValueError("pilot submission_id is not a FluidsBench submission_id")
    scope = entry["prediction_scope"]
    if native_v3:
        from .pilot.intake import FORMAT, CONTRACT
        header = {"schema_version": "3.0", "format": FORMAT, "prediction_scope": scope,
                  "contract_sha256": CONTRACT}
    elif scope == _SURFACE:
        # Legacy surface-only staging is not a native v3 submission.
        # This draft has no compact-v2 contract or release binding.
        header = {
            "schema": "hiliftaeroml-surface-cp-profile-chunk-v1-draft",
            "schema_version": "1.0",
            "format": "fluidsbench-hiliftaeroml-surface-cp-profile-chunks-v1-draft",
            "prediction_scope": scope,
        }
    else:
        evaluator._require_contract()
        header = {
            "schema": evaluator.COMPACT_PROFILE_CHUNK_SCHEMA,
            "schema_version": evaluator.COMPACT_PROFILE_SCHEMA_VERSION,
            "format": compact.COMPACT_PROFILE_FORMAT,
            "contract_id": evaluator.COMPACT_PROFILE_CONTRACT_ID,
            "contract_sha256": evaluator.COMPACT_PROFILE_CONTRACT_SHA256,
        }
    return {
        **header,
        "submission_id": submission,
        "dataset_id": split["dataset_id"],
        "split_id": split["split_id"],
        "case_set_id": split["case_set_id"],
    }


def _read_support(reader, cid: str):
    support, digest = reader.case(cid)
    if digest != compact.support_sha256(support):
        raise ValueError(f"{cid}: compact support digest differs")
    return support, digest


def _artifact_file(cid: str, scope: str) -> str:
    name = "surface-cp-predictions.npz" if scope == _SURFACE else "compact-profile-predictions.npz"
    return f"artifacts/{cid}/{name}"


def _prediction(
    path: Path, cid: str, scope: str, support: dict, expected_sha: str
) -> tuple[bytes, dict, dict]:
    """Derive the complete chunk case and scores from support and prediction bytes only."""
    metadata = compact.compact_case_metadata(support)
    expected_arrays = {
        "cp_q_delta": (np.dtype(np.int16), (metadata["surface_cp"]["retained_point_count"],)),
    }
    if scope == _SURFACE:
        metadata["volume_velocity"] = {"submitted": False}
    else:
        expected_arrays["velocity_speed_over_u_inf"] = (
            np.dtype(np.uint8), (metadata["volume_velocity"]["stored_byte_count"],)
        )
    order = tuple(expected_arrays)
    evaluator._preflight_npz(
        path,
        order=order,
        label=f"{cid} pilot prediction",
        maximum_archive_bytes=evaluator._MAX_COMPACT_PREDICTION_NPZ_BYTES,
        maximum_uncompressed_bytes=evaluator._MAX_COMPACT_PREDICTION_NPZ_BYTES,
        expected_arrays=expected_arrays,
        require_deflate=True,
    )
    payload = path.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if sha != expected_sha:
        raise ValueError(f"{cid}: prediction SHA-256 differs")
    arrays = pilot_profiles.validate_profile_payload(payload, metadata, scope)
    # Reject hidden ZIP content; stage only the exact bytes checked and scored.
    if compact.deterministic_npz_bytes(arrays, order=order) != payload:
        raise ValueError(f"{cid}: prediction bytes are not canonical")
    # Full-mode replay delegates to FluidsBench score_compact_profiles.
    replay = pilot_profiles.score_profile_payload(arrays, metadata, support, scope)
    if scope == _SURFACE:
        if replay["velocity_profile_r2"] is not None:
            raise ValueError(f"{cid}: expected a null pilot velocity score for surface_only")
        metadata = {"surface_cp": metadata["surface_cp"]}
        replay = {"cp_cut_r2": replay["cp_cut_r2"]}
    for key, score in replay.items():
        if score is None or not math.isfinite(score):
            raise ValueError(f"{cid}: invalid recomputed {key}")

    descriptor = {
        "format": "numpy-npz-v1",
        "file": _artifact_file(cid, scope),
        "sha256": sha,
        "byte_size": len(payload),
        "array_order": list(order),
        "ownership": "participant",
        "content": "predictions_only",
    }
    return payload, {"case_id": cid, "artifact": descriptor, **metadata}, replay


def _stage_case(
    root: Path, profiles, out: Path, row: dict, case: dict, scope: str, *, demo: bool
) -> tuple[dict, dict]:
    cid = case["case_id"]
    source = f"profiles/cases/{cid}.npz"
    support, digest = _read_support(profiles, cid)
    domains = scope_domains(scope)
    for domain in ("surface", "volume"):
        key = f"native_{domain}_sidecars"
        if demo or domain not in domains:
            if key in case:
                raise ValueError(f"{cid}: unexpected native {domain} sidecars")
        else:
            sidecars = case.get(key)
            if not isinstance(sidecars, dict) or sidecars.get("compact_support_sha256") != digest:
                raise ValueError(f"{cid}: native {domain} support binding differs")

    path = evaluator._safe_child(root, source, "pilot prediction")
    payload, entry, replay = _prediction(path, cid, scope, support, row.get("sha256"))
    metadata = {
        "surface_cp": entry["surface_cp"],
        "volume_velocity": entry.get("volume_velocity", {"submitted": False}),
    }
    if case.get("profile_metadata") != metadata or row != {
        "case_id": cid, "path": source, "sha256": case.get("profile_sha256"), **metadata
    }:
        raise ValueError(f"{cid}: profile index, scored case or support metadata differs")
    if scope == _SURFACE and any(
        item["volume_velocity"]["submitted"] is not False
        for item in (row, case["profile_metadata"])
    ):
        raise ValueError(f"{cid}: surface_only requires a false velocity submission marker")
    values = case.get("metric_values")
    if not isinstance(values, dict):
        raise ValueError(f"{cid}: missing scored case metrics")
    if scope == _SURFACE and (
        "velocity_profile_r2" not in values or values["velocity_profile_r2"] is not None
    ):
        raise ValueError(f"{cid}: expected a null pilot velocity score for surface_only")
    for key, score in replay.items():
        reported = values.get(key)
        if type(reported) not in (int, float) or reported != score:
            raise ValueError(f"{cid}: recomputed {key} differs from scored case")
    target = out / entry["artifact"]["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(payload)
    return entry, replay


def stage_profiles(
    scored: Path, profiles, destination: Path
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Create a new profiles directory; return (chunk descriptors, scores by case).

    ``scored`` is the verified native evaluate-entry directory, not a package.
    ``profiles.case(cid)`` supplies (support arrays, canonical support SHA-256).
    Surface-only drafts contain and return Cp only. Full submissions keep
    the compact-v2 format and both profile scores.
    Neither upstream verification nor FluidsBench release selection happens here.
    """
    return _stage(scored, profiles, destination, _inputs, demo=False)


def _stage(scored: Path, profiles, destination: Path, read_inputs, *, demo: bool):
    root = evaluator._root_directory(scored, "pilot scored directory")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("profile destination already exists")
    if destination.resolve().is_relative_to(root):
        raise ValueError("profile destination must be outside the scored directory")
    scope, identity, rows, cases = read_inputs(root, profiles)
    chunks = []
    scores = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        out = Path(temporary) / "profiles"
        for start in range(0, len(rows), _CASES_PER_CHUNK):
            entries = []
            for i in range(start, min(start + _CASES_PER_CHUNK, len(rows))):
                entry, metrics = _stage_case(
                    root, profiles, out, rows[i], cases[i], scope, demo=demo
                )
                entries.append(entry)
                scores[entry["case_id"]] = metrics
            name = f"chunk-{len(chunks):03d}.json"
            sha = evaluator._write_json_exclusive(out / name, {**identity, "cases": entries}, name)
            chunks.append(
                {"file": name, "case_ids": [e["case_id"] for e in entries], "sha256": sha}
            )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("profile destination already exists")
        out.rename(destination)
    return chunks, scores
