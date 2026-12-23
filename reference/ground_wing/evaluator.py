"""Score one Ground-Wing case from native truth and a chunked prediction.

The evaluator reads the native truth files, which are verified against the
source pin, and the case support, which is verified against its own
SHA-256 records. It recomputes the surface geometry and compares the area
vector and centre hashes with the support, so the truth forces and the
predicted forces use the same geometry as the support builder.

The output is a JSON evidence record with additive sufficient statistics.
``dataset_scorer`` reduces the records of all test cases of one split.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from reference.ground_wing import contract, geometry, metrics
from reference.ground_wing.prediction_chunks import (
    SURFACE_SUPPORT_ID,
    VOLUME_SUPPORT_ID,
    PredictionChunkError,
    load_prediction_chunk_manifest,
    read_prediction,
)

EVIDENCE_SCHEMA = "fluidsbench-ground-wing-case-evidence-v1"
SCOPES = ("surface_and_volume", "surface_only")
SURFACE_FAMILY = "cp_cut"
VOLUME_FAMILIES = ("ground_gap_velocity", "endplate_wake")


class GroundWingEvaluationError(ValueError):
    """The case cannot be scored."""


def _manifest_case(path: Path, case_id: str, support_id: str) -> dict[str, Any]:
    """Check the manifest identity. Return the hashes of the inputs that the evaluator scores."""

    manifest = load_prediction_chunk_manifest(path)
    if manifest.case_id != case_id:
        raise GroundWingEvaluationError(f"{path}: the manifest is for {manifest.case_id}, not {case_id}")
    if manifest.support_id != support_id:
        raise GroundWingEvaluationError(f"{path}: support {manifest.support_id}, expected {support_id}")
    return {
        "manifest_sha256": manifest.sha256,
        "chunk_sha256": [chunk.sha256 for chunk in manifest.chunks],
        "entity_count": manifest.total_row_count,
    }


def _forces(fields: Mapping[str, np.ndarray], geometry_arrays, support: contract.CaseSupport) -> dict[str, float]:
    outward, areas, centres = geometry_arrays
    reference = support.reference
    return metrics.surface_forces(
        fields["MeanPressureCoefficient"],
        fields["MeanWallShearStress"],
        outward,
        areas,
        centres,
        reference["moment_reference_point_m"],
        reference["reference_length_m"],
    )


def _surface_l2(prediction, truth, area) -> dict[str, Any]:
    out = {}
    weight_sum = float(math.fsum(area))
    for metric, field in (("surface_pressure", "MeanPressureCoefficient"), ("surface_wall_shear", "MeanWallShearStress")):
        out[f"{metric}_rel_l2"] = {
            **metrics.l2_sums(prediction[field], truth[field], area).to_json(),
            "weight_sum": weight_sum,
        }
        out[f"{metric}_equal_entity_rel_l2"] = metrics.l2_sums(prediction[field], truth[field]).to_json()
    return out


def _profiles(
    support: contract.CaseSupport,
    surface_cp: np.ndarray,
    volume_velocity: np.ndarray | None,
    box_position: np.ndarray | None,
) -> dict[str, Any]:
    """Return (sums per family, truth and prediction per series)."""

    families: dict[str, list[metrics.ProfileSums]] = {}
    series_values: dict[str, list[dict[str, Any]]] = {}
    for series in support.series():
        family = series["family_id"]
        if family in VOLUME_FAMILIES and volume_velocity is None:
            continue
        predicted = metrics.profile_prediction(series, surface_cp, volume_velocity, box_position)
        families.setdefault(family, []).append(metrics.profile_sums(series, predicted))
        series_values.setdefault(family, []).append(
            {
                "station_id": series["station_id"],
                "quantity_id": series["quantity_id"],
                "coordinate_id": series["coordinate_id"],
                "support_identity_sha256": series["support_identity_sha256"],
                "coordinate": series["coordinate"],
                "truth": series["value"],
                "prediction": [float(v) for v in predicted],
            }
        )
    sums = {
        family: {"series_count": len(values), **metrics.sum_profiles(values).to_json()}
        for family, values in sorted(families.items())
    }
    return sums, {"families": series_values}


def evaluate_case(
    case_id: str,
    *,
    dataset_root: Path,
    support_root: Path,
    surface_manifest: Path,
    volume_manifest: Path | None,
    scope: str,
    pin: contract.SourcePin | None = None,
    support_sha256: str | None = None,
    full_hash: bool = True,
) -> dict[str, Any]:
    if scope not in SCOPES:
        raise GroundWingEvaluationError(f"unknown prediction scope {scope!r}")
    if (scope == "surface_only") != (volume_manifest is None):
        raise GroundWingEvaluationError(
            "surface_and_volume needs a volume manifest; surface_only forbids it"
        )
    pin = pin or contract.load_source_pin()
    source = pin.case(case_id)
    support = contract.load_case_support(support_root, case_id, expected_sha256=support_sha256)
    for role, native in (("boundary", source.boundary), ("volume", source.volume)):
        bound = support.document["source_binding"][role]
        if (bound["sha256"], bound["size_bytes"]) != (native.sha256, native.size_bytes):
            raise GroundWingEvaluationError(f"{case_id}: the support is bound to another {role} file")

    # Check the manifests before any large read.
    prediction_inputs = {"surface": _manifest_case(surface_manifest, case_id, SURFACE_SUPPORT_ID)}
    if volume_manifest is not None:
        prediction_inputs["volume"] = _manifest_case(volume_manifest, case_id, VOLUME_SUPPORT_ID)

    boundary_path = source.boundary.verify(dataset_root, full_hash=full_hash)
    polydata, surface_truth = geometry.read_boundary(boundary_path)
    if polydata.GetNumberOfCells() != support.surface_count:
        raise GroundWingEvaluationError(f"{case_id}: the polygon count differs from the support")
    surface_arrays = geometry.surface_geometry(polydata)
    del polydata
    outward, areas, centres = surface_arrays
    recorded = support.document["surface"]
    if geometry.array_sha256(outward.astype("<f8")) != recorded["outward_area_vectors_sha256"]:
        raise GroundWingEvaluationError(f"{case_id}: the outward area vectors differ from the support")
    if geometry.array_sha256(centres.astype("<f8")) != recorded["face_centres_sha256"]:
        raise GroundWingEvaluationError(f"{case_id}: the face centres differ from the support")

    surface_prediction = read_prediction(surface_manifest, support.surface_count)
    truth_forces = _forces(surface_truth, surface_arrays, support)
    for name in ("cd", "cl", "c_pitch"):
        if not math.isclose(truth_forces[name], support.force_truth[name], rel_tol=0.0, abs_tol=1e-9):
            raise GroundWingEvaluationError(f"{case_id}: truth {name} differs from the support force truth")
    predicted_forces = _forces(surface_prediction, surface_arrays, support)
    field_sums = _surface_l2(surface_prediction, surface_truth, support.cell_area.astype(np.float64))
    del surface_truth

    volume_velocity = box_position = None
    if volume_manifest is not None:
        volume_path = source.volume.verify(dataset_root, full_hash=full_hash)
        points, volume_truth, _ = geometry.read_volume(volume_path)
        if points.shape[0] != support.point_count:
            raise GroundWingEvaluationError(f"{case_id}: the volume point count differs from the support")
        inside = geometry.unpack_mask(support.box_mask_packed, support.point_count)
        del points
        volume_prediction = read_prediction(volume_manifest, support.box_count)
        field_sums["volume_pressure_rel_l2"] = metrics.l2_sums(
            volume_prediction["MeanPressureCoefficient"], volume_truth["MeanPressureCoefficient"][inside]
        ).to_json()
        field_sums["volume_velocity_rel_l2"] = metrics.l2_sums(
            volume_prediction["DimensionlessMeanVelocity"], volume_truth["DimensionlessMeanVelocity"][inside]
        ).to_json()
        del volume_truth
        box_position = np.full(support.point_count, -1, dtype=np.int64)
        box_position[np.flatnonzero(inside)] = np.arange(support.box_count, dtype=np.int64)
        volume_velocity = volume_prediction["DimensionlessMeanVelocity"]

    profile_sums, profiles = _profiles(
        support, surface_prediction["MeanPressureCoefficient"], volume_velocity, box_position
    )
    return {
        "schema": EVIDENCE_SCHEMA,
        "dataset_id": contract.DATASET_ID,
        "case_id": case_id,
        "prediction_scope": scope,
        "official_submission_artifact": False,
        "source_pin_sha256": pin.sha256,
        "case_support_sha256": contract.sha256_file(support.folder / "case-support.json"),
        "native_files_full_hash": full_hash,
        "entity_counts": {
            "surface_polygons": support.surface_count,
            "volume_box_points": support.box_count if volume_manifest is not None else 0,
        },
        "field_sums": field_sums,
        "forces": {"truth": truth_forces, "prediction": predicted_forces},
        "profile_sums": profile_sums,
        "profiles": profiles,
        "prediction_inputs": prediction_inputs,
    }


def write_evidence(path: Path, evidence: Mapping[str, Any]) -> None:
    payload = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--support-root", type=Path, required=True)
    parser.add_argument("--surface-manifest", type=Path, required=True)
    parser.add_argument("--volume-manifest", type=Path)
    parser.add_argument("--scope", choices=SCOPES, default="surface_and_volume")
    parser.add_argument("--pin", type=Path, default=contract.PIN_PATH)
    parser.add_argument("--size-check-only", action="store_true", help="skip the full SHA-256 of the native files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        evidence = evaluate_case(
            args.case_id,
            dataset_root=args.dataset_root,
            support_root=args.support_root,
            surface_manifest=args.surface_manifest,
            volume_manifest=args.volume_manifest,
            scope=args.scope,
            pin=contract.load_source_pin(args.pin),
            full_hash=not args.size_check_only,
        )
    except (GroundWingEvaluationError, contract.GroundWingContractError, PredictionChunkError, metrics.GroundWingMetricError) as error:
        parser.exit(2, f"error: {error}\n")
    write_evidence(args.output, evidence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
