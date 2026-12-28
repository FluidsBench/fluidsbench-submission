"""Synthetic Ground-Wing package inputs. These are never model results.

* ``synthetic_specification`` copies ``benchmark-specs/ground-wing`` into a
  temporary folder and adds a candidate scoring-support manifest with all
  three test case sets. Synthetic cases never use published approval records.
* ``participant_inputs`` writes case evidence in the format of
  ``reference.ground_wing.evaluator``, a package config, discretization case
  records and a checkpoint file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from reference.ground_wing import metrics
from reference.ground_wing import package as gw
from reference.ground_wing.evaluator import EVIDENCE_SCHEMA
from reference.ground_wing.support_manifest import supports
from scripts.assemble_ahmedml_schema_v3_dev_fixture import (
    _case_mapping,
    _case_representation,
    _mapping_summary,
    _representation_summary,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC_DIRECTORY = ROOT / "benchmark-specs" / "ground-wing"
TRUTH = ROOT / "tests" / "fixtures" / "ground-wing" / "profile-ground-truth-manifest.json"
RELEASE_ID = "ground-wing-native-support-v1-candidate"
MANIFEST_RELATIVE = f"scoring-support/{RELEASE_ID}/manifest.json"
MANIFEST_URL = "https://github.com/FluidsBench/fluidsbench-submission/releases/download/ground-wing-native-support-v1/candidate-manifest.json"
SAMPLES = {"cp_cut": 12, "ground_gap_velocity": 5, "endplate_wake": 20}


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def counts(index: int) -> dict[str, int]:
    return {
        gw.SURFACE: 1000 + index,
        gw.VOLUME: 5000 + 3 * index,
        gw.FORCE: 1,
        gw.CP_PROFILES: 39 * SAMPLES["cp_cut"],
        gw.VELOCITY_PROFILES: 117 * SAMPLES["ground_gap_velocity"] + 2 * SAMPLES["endplate_wake"],
    }


def _artifact(role, fmt):
    return {"role": role, "url": "https://huggingface.co/datasets/example/synthetic/resolve/main/" + role, "sha256": "0" * 64, "format": fmt}


ROLE_ARTIFACTS = {
    gw.SURFACE: [_artifact("public-boundary-vtp", "vtk_xml_polydata")],
    gw.VOLUME: [_artifact("public-volume-vtu", "vtk_xml_unstructured_grid")],
}


def synthetic_specification(root: Path) -> Path:
    """A temporary Ground-Wing specification with a synthetic candidate manifest."""

    directory = root / "benchmark-specs" / "ground-wing"
    shutil.copytree(SPEC_DIRECTORY, directory)
    spec = load(directory / "submission-spec.json")
    spec["status"] = "owner_review_required"
    support = spec["scoring_support"]
    support.update(status="owner_review_required", submissions_open=False)
    for field in ("manifest_file", "manifest_sha256", "manifest_url", "release_id", "owner_approval", "publication_validation"):
        support.pop(field)
    version = spec["evaluation_reference_version"]
    support_root = directory / MANIFEST_RELATIVE
    case_sets = []
    for split in spec["splits"]:
        case_ids = load(directory / split["index_file"])["case_ids"]
        set_id = split["case_set_id"]
        chunk = {
            "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/case-chunk.schema.json",
            "schema_version": "1.0",
            "release_id": RELEASE_ID,
            "dataset_id": "ground-wing",
            "case_set_id": set_id,
            "cases": [
                {
                    "case_id": case_id,
                    "support_instances": [
                        {
                            "support_id": support_id,
                            "entity_count": count,
                            "artifacts": [_artifact("case-support", "json"), *ROLE_ARTIFACTS.get(support_id, [])],
                        }
                        for support_id, count in counts(i).items()
                    ],
                }
                for i, case_id in enumerate(case_ids)
            ],
        }
        chunk_sha = write(support_root.parent / "case-sets" / set_id / "chunk-000.json", chunk)
        index = {
            "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/case-index.schema.json",
            "schema_version": "1.0",
            "release_id": RELEASE_ID,
            "dataset_id": "ground-wing",
            "case_set_id": set_id,
            "case_count": len(case_ids),
            "chunks": [{"file": "chunk-000.json", "sha256": chunk_sha, "case_count": len(case_ids), "case_ids": case_ids}],
        }
        index_sha = write(support_root.parent / "case-sets" / set_id / "index.json", index)
        case_sets.append(
            {"id": set_id, "case_count": len(case_ids), "index_file": f"case-sets/{set_id}/index.json", "index_sha256": index_sha}
        )
    manifest = {
        "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/manifest.schema.json",
        "schema_version": "1.0",
        "release_id": RELEASE_ID,
        "status": "candidate",
        "published_at": "2026-12-11",
        "dataset_id": "ground-wing",
        "dataset_version": spec["dataset_version"],
        "evaluation_reference_version": version,
        "coordinate_frame": {
            "id": "ground-wing-native-frame-v1",
            "axis_order": ["x", "y", "z"],
            "handedness": "right",
            "length_unit": "m",
            "normalization": "native SI coordinates; ground at z = 0",
        },
        "supports": supports(version),
        "case_sets": case_sets,
        "notes": "Synthetic test manifest only.",
    }
    manifest_sha = write(support_root, manifest)
    spec["scoring_support"]["candidate_manifest"] = {
        "status": "candidate",
        "release_id": RELEASE_ID,
        "manifest_file": MANIFEST_RELATIVE,
        "manifest_url": MANIFEST_URL,
        "manifest_sha256": manifest_sha,
    }
    # The parent spec is regenerated after each profile-definition change; keep the copy exact.
    definition = hashlib.sha256((directory / spec["profile_definition"]["file"]).read_bytes()).hexdigest()
    spec["profile_definition"]["sha256"] = definition
    spec["scoring_support"]["profile_support"]["definition_sha256"] = definition
    # The same surface-only policy block as DrivAerML, for the shared validator.
    policy = spec["scoring_support"]["prediction_scopes"]["surface_only"]
    spec["overall_score_composite"].pop("status", None)
    spec["overall_score_composite"]["surface_only_policy"] = {
        k: policy[k]
        for k in ("unavailable_component_metric_ids", "unavailable_component_score",
                  "component_weight_renormalization", "maximum_overall_score")
    }
    write(directory / "submission-spec.json", spec)
    return directory / "submission-spec.json"


# --------------------------------------------------------------------------
# Case evidence
# --------------------------------------------------------------------------


def _stations(family: str) -> list[str]:
    ys = [round(-0.95 + 0.05 * i, 2) for i in range(39)]
    names = [f"y{'p' if y >= 0 else 'm'}{abs(int(round(y * 1000))):04d}" for y in ys]
    if family == "cp_cut":
        return names
    if family == "ground_gap_velocity":
        return [f"{n}_{a}" for n in names for a in ("le", "sp", "te")]
    return ["wake_m", "wake_p"]


def _series(family: str, station_index: int, case_index: int, error: float) -> tuple[dict, dict]:
    n = SAMPLES[family]
    coordinate = np.linspace(0.0, 1.0, n)
    truth = np.sin(coordinate * 3.0 + 0.1 * station_index + 0.05 * case_index) + 0.01 * case_index
    prediction = truth + error * np.cos(coordinate * 5.0 + station_index)
    support = {
        "coordinate": coordinate.tolist(),
        "value": truth.tolist(),
        "station_id": _stations(family)[station_index],
        "segments": [{"emitted_index_start": 0, "emitted_index_stop": n}],
    }
    quantity = gw.QUANTITY_BY_FAMILY[family]
    return support, {
        "station_id": support["station_id"],
        "quantity_id": quantity,
        "coordinate_id": "synthetic",
        "support_identity_sha256": "c" * 64,
        "coordinate": coordinate.tolist(),
        "truth": truth.tolist(),
        "prediction": prediction.tolist(),
    }


def case_evidence(case_id: str, index: int, scope: str, *, error: float = 0.01) -> dict:
    c = counts(index)
    families = gw.required_families(scope)
    profile_sums, profiles = {}, {}
    for family in families:
        sums = metrics.ZERO_PROFILE
        items = []
        for s in range(len(_stations(family))):
            support, item = _series(family, s, index, error)
            sums = sums + metrics.profile_sums(support, item["prediction"])
            items.append(item)
        profile_sums[family] = {"series_count": len(items), **sums.to_json()}
        profiles[family] = items

    def l2(count, e, t, weight=None):
        value = {"error_sum": e, "truth_sum": t, "count": count}
        if weight is not None:
            value["weight_sum"] = weight
        return value

    field_sums = {
        "surface_pressure_rel_l2": l2(c[gw.SURFACE], (error + 0.001 * index) ** 2, 4.0, 0.25 + 0.001 * index),
        "surface_pressure_equal_entity_rel_l2": l2(c[gw.SURFACE], (2 * error) ** 2, 9.0),
        "surface_wall_shear_rel_l2": l2(c[gw.SURFACE], (3 * error) ** 2, 4.0, 0.25 + 0.001 * index),
        "surface_wall_shear_equal_entity_rel_l2": l2(c[gw.SURFACE], (error) ** 2, 1.0),
    }
    inputs = {"surface": {"manifest_sha256": "a" * 64, "chunk_sha256": ["b" * 64], "entity_count": c[gw.SURFACE]}}
    if scope == "surface_and_volume":
        field_sums["volume_velocity_rel_l2"] = l2(c[gw.VOLUME], (error) ** 2, 16.0)
        field_sums["volume_pressure_rel_l2"] = l2(c[gw.VOLUME], (2 * error) ** 2, 16.0)
        inputs["volume"] = {"manifest_sha256": "d" * 64, "chunk_sha256": ["e" * 64], "entity_count": c[gw.VOLUME]}
    truth = {"cd": 0.2 + 0.003 * index, "cl": -2.5 - 0.02 * index, "c_pitch": 0.5 + 0.004 * index}
    prediction = {k: v + error * (1 + (index % 3)) for k, v in truth.items()}
    return {
        "schema": EVIDENCE_SCHEMA,
        "dataset_id": "ground-wing",
        "case_id": case_id,
        "prediction_scope": scope,
        "official_submission_artifact": False,
        "source_pin_sha256": "f" * 64,
        "case_support_sha256": "9" * 64,
        "native_files_full_hash": True,
        "entity_counts": {
            "surface_polygons": c[gw.SURFACE],
            "volume_box_points": c[gw.VOLUME] if scope == "surface_and_volume" else 0,
        },
        "field_sums": field_sums,
        "forces": {"truth": truth, "prediction": prediction},
        "profile_sums": profile_sums,
        "profiles": {"families": profiles},
        "prediction_inputs": inputs,
    }


def participant_inputs(root: Path, split_id: str, scope: str, specification_path: Path) -> tuple[dict, Path]:
    """Write the config, the case evidence and the discretization records."""

    config = load(ROOT / "examples/ground-wing-v3-candidate/package-config.template.json")
    spec = load(specification_path)
    original = load(ROOT / "examples/v3-template/submission.json")
    config["split_id"] = split_id
    config["prediction_scope"] = scope
    config["inference_attestation"]["scope"] = (
        "all_declared_cases_and_surface_volume_fields" if scope == "surface_and_volume" else "all_declared_cases_and_surface_fields"
    )
    config["participant"] = {k: original[k] for k in config["participant"] if k in original}
    participant = config["participant"]
    participant["code_url"] = original["code_url"]
    participant["submission_id"] = f"ground-wing-workflow-test-{scope.replace('_', '-')}-v1"
    participant["result_revision"]["series_id"] = "ground-wing-workflow-test"
    participant["model"] = "Synthetic integration test; no model inference"
    participant["note"] = "Disposable test only, never a scientific result."
    methodology = participant["methodology"]
    methodology["record_kind"] = "submitter_reported"
    contract = load(specification_path.parent / "methodology-contract.json")
    fields = contract["required_predicted_fields_by_prediction_scope"][scope]
    methodology["architecture"]["predicted_fields"] = [
        {**f, "component_ids": ["coordinate-network"], "production": "direct_model_output"} for f in fields
    ]
    split = next(s for s in spec["splits"] if s["id"] == split_id)
    case_ids = load(specification_path.parent / split["index_file"])["case_ids"]
    methodology["inference_compute"]["case_count"] = len(case_ids)
    checkpoint = root / "test-checkpoint.bin"
    checkpoint.write_bytes(b"synthetic test only; not trained weights")
    methodology["checkpoints"][0]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    config["evaluation"] = {"command": "synthetic workflow integration test", "generated_at": "2026-12-11T00:00:00Z"}
    candidate = spec["scoring_support"]["candidate_manifest"]
    config["release_bindings"]["candidate_manifest"] = {k: candidate[k] for k in ("status", "release_id", "manifest_url", "manifest_sha256")}
    config["release_bindings"]["profile_definition"] = {k: spec["profile_definition"][k] for k in ("id", "file", "sha256")}

    supports_for_scope = gw.expected_support_ids(scope)
    domains = ("surface",) if scope == "surface_only" else ("surface", "volume")

    def output_id(sid):
        return "volume-output" if sid in (gw.VOLUME, gw.VELOCITY_PROFILES) else "surface-output"

    spatial = load(ROOT / "examples/v3-template/discretization.json")
    spatial["inference"]["surface_input"]["case_record_id"] = "surface-geometry-input"
    spatial["inference"]["direct_outputs"] = [
        {
            "id": f"{domain}-output",
            "domain": domain,
            "representation": _representation_summary(
                description="Synthetic test coverage",
                entity="cells" if domain == "surface" else "points",
                counts=[counts(i)[gw.SURFACE if domain == "surface" else gw.VOLUME] for i in range(len(case_ids))],
            ),
            "queries_per_forward_pass": {"kind": "fixed", "value": 1000},
        }
        for domain in domains
    ]
    spatial["inference"]["mappings"] = [
        _mapping_summary(sid, output_id(sid), derived=sid not in (gw.SURFACE, gw.VOLUME)) for sid in supports_for_scope
    ]
    config["spatial_discretization"] = {k: spatial[k] for k in ("training", "inference")}

    records = []
    for i, case_id in enumerate(case_ids):
        write(root / "evidence" / f"{case_id}.json", case_evidence(case_id, i, scope))
        c = counts(i)
        records.append(
            {
                "case_id": case_id,
                "inference": {
                    "inputs": [
                        {
                            "id": "surface-geometry-input",
                            "entity_counts": [{"entity": "points", "count": 3}],
                            "domain": {"kind": "full_dataset_domain"},
                        }
                    ],
                    "direct_outputs": [
                        _case_representation(
                            f"{domain}-output",
                            "cells" if domain == "surface" else "points",
                            c[gw.SURFACE if domain == "surface" else gw.VOLUME],
                        )
                        for domain in domains
                    ],
                    "mappings": [_case_mapping(sid, output_id(sid), c[sid]) for sid in supports_for_scope],
                },
            }
        )
    write(root / "config.json", config)
    (root / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return config, checkpoint


# --------------------------------------------------------------------------
# Real validator against a mirror repository root
# --------------------------------------------------------------------------


def mirror_root(root: Path, specification_path: Path) -> Path:
    """A repository view whose Ground-Wing specification is the synthetic copy."""

    mirror = root / "mirror"
    (mirror / "benchmark-specs").mkdir(parents=True)
    for item in ROOT.iterdir():
        if item.name in {"benchmark-specs", "leaderboard", ".git"}:
            continue
        (mirror / item.name).symlink_to(item)
    (mirror / "leaderboard").mkdir()
    for item in (ROOT / "leaderboard").iterdir():
        if item.name != "manifest.json":
            (mirror / "leaderboard" / item.name).symlink_to(item)
    # manage_leaderboard copies overall_score_composite from the specification.
    # Open items in the repository leaderboard entry, applied here only:
    # the surface-only policy block, no composite status (the closed state is
    # scoring_support.status), and split names equal to the specification labels.
    leaderboard = load(ROOT / "leaderboard" / "manifest.json")
    spec = load(specification_path)
    labels = {s["id"]: s["label"] for s in spec["splits"]}
    for entry in leaderboard["datasets"]:
        if entry.get("slug") == "ground-wing":
            entry["overall_score_composite"]["surface_only_policy"] = spec["overall_score_composite"]["surface_only_policy"]
            entry["overall_score_composite"].pop("status", None)
            for split in entry["splits"]:
                split["name"] = labels[split["id"]]
    write(mirror / "leaderboard" / "manifest.json", leaderboard)
    for dataset in (ROOT / "benchmark-specs").iterdir():
        target = specification_path.parent if dataset.name == "ground-wing" else dataset
        (mirror / "benchmark-specs" / dataset.name).symlink_to(target)
    return mirror


def run_validator(monkeypatch, mirror: Path, package: Path) -> list[str]:
    """``validate_submission.py --candidate-dry-run`` in process, rooted at the mirror."""

    import scripts.validate_submission as validator

    monkeypatch.setattr(validator, "ROOT", mirror)
    monkeypatch.setattr(validator, "MANIFEST_PATH", mirror / "leaderboard" / "manifest.json")
    monkeypatch.setattr(validator, "SCHEMA_ROOT", mirror / "schemas")
    errors, _ = validator.validate_submission_file(
        package / "submission.json", candidate_dry_run=True, require_registered_path=False
    )
    return errors
