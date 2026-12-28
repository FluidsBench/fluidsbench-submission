#!/usr/bin/env python3
"""Build native scoring and profile support for one Ground-Wing case.

This is an expensive, deterministic maintainer command. It verifies the two
native files of one case against the source pin, keeps the native entity
order, and writes only evaluator-owned support:

* ``boundary_cell_area_<tag>.npy``: Float32 polygon areas in raw VTP cell
  order (OpenFOAM face convention, ``reference/drivaerml/surface_forces.py``);
* ``volume_box_point_mask_<tag>.npy``: the native volume points inside the
  training box, as a packed bit mask in raw point order;
* ``profile-support.json``: the per-case profile locations and the native
  profile support and truth from ``reference/ground_wing/profile_locations.py``;
* ``case-support.json``: the source binding, the entity counts, the
  field-integrated force truth (Cd, Cl, C_m) and every check.

No model prediction is used. Cd and Cl from the truth fields must match
``run_db.csv`` to 5e-4, or the case fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.ground_wing import geometry  # noqa: E402
from reference.ground_wing import profile_locations as pl  # noqa: E402
from reference.ground_wing.geometry import TRAINING_BOX_M, array_sha256, box_mask  # noqa: E402

SCHEMA = "fluidsbench-ground-wing-native-case-support-v1"
STATUS = "candidate_evaluator_support_owner_review_required"
PIN_PATH = ROOT / "benchmark-specs" / "ground-wing" / "proposal" / "native-source-pin.json"

U_INF_M_PER_S = 50.0
RHO_INF_KG_PER_M3 = 1.18858
REFERENCE_AREA_M2 = 1.0
Q_INF_PA = 0.5 * RHO_INF_KG_PER_M3 * U_INF_M_PER_S**2
FORCE_TOLERANCE = 5.0e-4
SURFACE_FIELDS = ("MeanPressureCoefficient", "MeanWallShearStress")
VOLUME_FIELDS = ("DimensionlessMeanVelocity", "MeanPressureCoefficient")


class SupportBuildError(RuntimeError):
    """The case support cannot be built exactly."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(path: Path, pinned: dict[str, Any], label: str) -> dict[str, Any]:
    before = path.stat()
    if before.st_size != pinned["size_bytes"]:
        raise SupportBuildError(f"{label}: size {before.st_size}, pinned {pinned['size_bytes']}")
    digest = sha256_file(path)
    if digest != pinned["sha256"]:
        raise SupportBuildError(f"{label}: SHA-256 {digest}, pinned {pinned['sha256']}")
    return {"path": pinned["path"], "size_bytes": before.st_size, "sha256": digest, "mtime_ns": before.st_mtime_ns}


def assert_unchanged(path: Path, recorded: dict[str, Any], label: str) -> None:
    after = path.stat()
    if after.st_size != recorded["size_bytes"] or after.st_mtime_ns != recorded["mtime_ns"]:
        raise SupportBuildError(f"{label} changed while the support was built")


def save_npy(path: Path, array: np.ndarray) -> dict[str, Any]:
    np.save(path, array, allow_pickle=False)
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }


def write_json(path: Path, document: Any) -> dict[str, Any]:
    payload = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(payload)
    return {"path": path.name, "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def integrate_forces(
    outward: np.ndarray,
    areas: np.ndarray,
    centres: np.ndarray,
    cp: np.ndarray,
    shear_pa: np.ndarray,
    moment_point: np.ndarray,
    reference_length: float,
) -> dict[str, Any]:
    pressure = -cp[:, None] * outward  # force / q_inf
    friction = shear_pa * areas[:, None] / Q_INF_PA
    face = pressure + friction
    force = np.sum(face, axis=0, dtype=np.longdouble).astype(np.float64) / REFERENCE_AREA_M2
    moment = np.cross(centres - moment_point, face)
    moment_y = float(np.sum(moment[:, 1], dtype=np.longdouble)) / (REFERENCE_AREA_M2 * reference_length)
    moment_origin_y = float(np.sum(np.cross(centres, face)[:, 1], dtype=np.longdouble)) / REFERENCE_AREA_M2
    return {
        "cd": float(force[0]),
        "cl": float(force[2]),
        "c_side": float(force[1]),
        "c_pitch": moment_y,
        "pressure_coefficients_xyz": (np.sum(pressure, axis=0) / REFERENCE_AREA_M2).tolist(),
        "friction_coefficients_xyz": (np.sum(friction, axis=0) / REFERENCE_AREA_M2).tolist(),
        "moment_y_about_origin_per_q_n_m": moment_origin_y,
    }


def build_case_support(case_id: str, dataset_root: Path, output_root: Path, pin_path: Path) -> Path:
    import vtk

    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    if case_id not in pin["cases"]:
        raise SupportBuildError(f"{case_id} is not in the source pin")
    entry = pin["cases"][case_id]
    tag = case_id[4:]
    final = output_root / case_id
    if final.exists():
        raise SupportBuildError(f"output already exists: {final}")
    paths = {
        "boundary": dataset_root / case_id / f"boundary_{tag}.vtp",
        "volume": dataset_root / case_id / f"volume_{tag}.vtu",
    }
    sources = {role: verify_source(paths[role], entry["files"][role], role) for role in paths}
    log(f"{case_id}: native files match the pin")

    output_root.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{case_id}-partial-", dir=output_root))
    try:
        locations = pl.locate_case(case_id, paths["boundary"], paths["volume"], log=log)
        summary = locations["summary"]
        checks_ok = (
            summary["sp_check_pass_count"] == summary["station_count"]
            and summary["le_sp_te_order_pass_count"] == summary["station_count"]
            and summary["no_endplate_cells_pass_count"] == summary["station_count"]
            and summary["sp_symmetry_pass"]
            and summary["unsupported_volume_samples"] == 0
        )
        if not checks_ok:
            raise SupportBuildError(f"{case_id}: profile-location checks failed: {summary}")

        surface = pl.read_surface(paths["boundary"])
        cp = surface.cp
        shear_array = surface.polydata.GetCellData().GetArray("MeanWallShearStress")
        if shear_array is None or shear_array.GetNumberOfComponents() != 3 or shear_array.GetNumberOfTuples() != surface.cell_count:
            raise SupportBuildError("MeanWallShearStress is not 3-component CellData")
        from vtk.util.numpy_support import vtk_to_numpy

        shear = vtk_to_numpy(shear_array).astype(np.float64)
        if not (np.isfinite(cp).all() and np.isfinite(shear).all()):
            raise SupportBuildError("non-finite truth surface field")
        outward, areas, centres = geometry.surface_geometry(surface.polydata)
        zero_area = geometry.zero_area_cell_ids(areas)
        if zero_area.size > 10:
            raise SupportBuildError(f"{case_id}: {zero_area.size} polygons have zero area")
        if zero_area.size:
            log(f"{case_id}: zero-area polygons {zero_area.tolist()} get weight 0")
        positive = areas > 0.0
        normal_agreement = float(
            np.mean(
                np.einsum("ij,ij->i", outward[positive] / areas[positive, None], surface.normals[positive]) > 0.0
            )
        )
        if normal_agreement < 0.999:
            raise SupportBuildError(f"outward area vectors disagree with flipped VTK normals ({normal_agreement})")

        reference = locations["pitching_moment_reference"]
        moment_point = np.asarray(reference["moment_reference_point_m"], dtype=np.float64)
        forces = integrate_forces(
            outward, areas, centres, cp, shear, moment_point, reference["reference_length_m"]
        )
        published = entry["published_coefficients_audit_only"]
        delta_cd = forces["cd"] - published["cd"]
        delta_cl = forces["cl"] - published["cl"]
        if abs(delta_cd) >= FORCE_TOLERANCE or abs(delta_cl) >= FORCE_TOLERANCE:
            raise SupportBuildError(
                f"{case_id}: field forces Cd={forces['cd']:.6f} Cl={forces['cl']:.6f} differ from "
                f"run_db.csv Cd={published['cd']} Cl={published['cl']}"
            )
        log(f"{case_id}: forces Cd={forces['cd']:.5f} Cl={forces['cl']:.5f} Cm={forces['c_pitch']:.5f}")

        area_f32 = areas.astype(np.float32)
        if not np.array_equal(np.flatnonzero(area_f32 <= 0), zero_area):
            raise SupportBuildError("a non-zero polygon area is not positive in Float32")
        area_file = save_npy(partial / f"boundary_cell_area_{tag}.npy", area_f32)

        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(paths["volume"]))
        reader.UpdateInformation()
        for i in range(reader.GetNumberOfPointArrays()):
            reader.SetPointArrayStatus(reader.GetPointArrayName(i), 0)
        for i in range(reader.GetNumberOfCellArrays()):
            reader.SetCellArrayStatus(reader.GetCellArrayName(i), 0)
        reader.Update()
        grid = reader.GetOutput()
        volume_points = vtk_to_numpy(grid.GetPoints().GetData())
        inside = box_mask(volume_points)
        below = int(np.count_nonzero(volume_points[:, 2] < TRAINING_BOX_M[0][2]))
        if below:
            raise SupportBuildError(f"{case_id}: {below} volume points are below the training box")
        for series in locations["series"]:
            if series["native_association"] == "PointData" and not inside[series["raw_native_point_id"]].all():
                raise SupportBuildError(f"{case_id}/{series['station_id']}: a profile point is outside the training box")
        packed = np.packbits(inside, bitorder="little")
        mask_file = save_npy(partial / f"volume_box_point_mask_{tag}.npy", packed)
        volume_counts = {
            "point_count": int(volume_points.shape[0]),
            "cell_count": int(grid.GetNumberOfCells()),
            "box_point_count": int(inside.sum()),
            "box_point_ids_sha256": array_sha256(np.flatnonzero(inside).astype("<i8")),
        }
        del grid, reader, volume_points
        log(f"{case_id}: {volume_counts['box_point_count']} of {volume_counts['point_count']} volume points in the box")

        profile_file = write_json(partial / "profile-support.json", locations)
        for role in paths:
            assert_unchanged(paths[role], sources[role], role)

        document = {
            "schema": SCHEMA,
            "status": STATUS,
            "dataset_id": "ground-wing",
            "case_id": case_id,
            "source_binding": {
                role: {k: v for k, v in sources[role].items() if k != "mtime_ns"} for role in sources
            },
            "builder": {
                "script": "scripts/build_ground_wing_case_support.py",
                "script_sha256": sha256_file(Path(__file__)),
                "profile_locations_sha256": sha256_file(Path(pl.__file__)),
                "vtk_version": vtk.vtkVersion.GetVTKVersion(),
                "numpy_version": np.__version__,
            },
            "reference_values": {
                "u_inf_m_s": U_INF_M_PER_S,
                "rho_inf_kg_m3": RHO_INF_KG_PER_M3,
                "q_inf_pa": Q_INF_PA,
                "reference_area_m2": REFERENCE_AREA_M2,
                "reference_length_m": reference["reference_length_m"],
                "moment_reference_point_m": reference["moment_reference_point_m"],
                "moment_axis": "+y, positive nose-up",
            },
            "surface": {
                "association": "CellData",
                "fields": list(SURFACE_FIELDS),
                "polygon_count": surface.cell_count,
                "area_rule": "openfoam_face_area_magnitude_float32_raw_cell_order",
                "area_file": area_file,
                "zero_area_rule": "a polygon with an area of exactly 0 has weight 0 and no force",
                "zero_area_cell_ids": zero_area.tolist(),
                "area_sum_float64_m2": float(np.sum(areas, dtype=np.longdouble)),
                "outward_area_vectors_sha256": array_sha256(outward.astype("<f8")),
                "face_centres_sha256": array_sha256(centres.astype("<f8")),
                "outward_normal_agreement_fraction": normal_agreement,
            },
            "volume": {
                "association": "PointData",
                "fields": list(VOLUME_FIELDS),
                "training_box_m": [list(v) for v in TRAINING_BOX_M],
                "box_rule": "closed box, raw point coordinates",
                "box_mask_file": mask_file,
                "box_mask_encoding": "numpy.packbits(bitorder='little') of the raw point order",
                **volume_counts,
            },
            "force_truth": {
                "source": "native_surface_field_integration",
                **forces,
                "published_audit": published,
                "delta_cd": delta_cd,
                "delta_cl": delta_cl,
                "absolute_tolerance": FORCE_TOLERANCE,
            },
            "profiles": {
                "file": profile_file,
                "definition_id": pl.DEFINITION_ID,
                "series_count": len(locations["series"]),
                "summary": summary,
            },
        }
        write_json(partial / "case-support.json", document)
        os.rename(partial, final)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    log(f"{case_id}: wrote {final}")
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-id")
    parser.add_argument("--case-list", type=Path, help="one case ID per line; use with --task-id")
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pin", type=Path, default=PIN_PATH)
    args = parser.parse_args()
    if args.case_id:
        case_id = args.case_id
    elif args.case_list is not None and args.task_id is not None:
        case_id = args.case_list.read_text().split()[args.task_id]
    else:
        parser.error("give --case-id, or --case-list with --task-id")
    if (args.output_root / case_id / "case-support.json").exists():
        log(f"{case_id}: support exists, skipped (resume)")
        return 0
    try:
        build_case_support(case_id, args.dataset_root, args.output_root, args.pin)
    except (SupportBuildError, pl.ProfileLocationError, OSError, ValueError) as error:
        print(f"ERROR {case_id}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
