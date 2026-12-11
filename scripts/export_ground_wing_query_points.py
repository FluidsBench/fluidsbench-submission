#!/usr/bin/env python3
"""Export the native query points of Ground-Wing test cases as NumPy files.

For each case the command writes into ``<output>/<case_id>/``:

* ``surface_cell_centres.npy``: float64 (polygons, 3), the OpenFOAM face
  centre of each VTP polygon, in raw cell order. Row i is polygon i.
* ``volume_box_points.npy``: float32 (box points, 3), the raw VTU coordinates
  of each native point inside the training box, in raw point order. Row k is
  row k of the volume prediction.
* ``query.json``: the counts, the SHA-256 of both arrays and the field rules.

A model predicts the surface fields for each row of the first file and the
volume fields for each row of the second file. The rows map one to one to the
prediction rows, so no further mapping is necessary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import contract, geometry  # noqa: E402

FIELD_RULES = {
    "surface": {
        "MeanPressureCoefficient": "Cp, dimensionless, shape (polygons,)",
        "MeanWallShearStress": "wall shear stress in Pa, shape (polygons, 3)",
    },
    "volume": {
        "MeanPressureCoefficient": "Cp, dimensionless, shape (box points,)",
        "DimensionlessMeanVelocity": "U / U_inf with U_inf = 50 m/s, shape (box points, 3)",
    },
}


def export_case(case_id: str, dataset_root: Path, support_root: Path, output: Path) -> dict:
    source = contract.load_source_pin().case(case_id)
    support = contract.load_case_support(support_root, case_id)
    polydata, _ = geometry.read_boundary(source.boundary.resolve(dataset_root))
    _, _, centres = geometry.surface_geometry(polydata)
    if centres.shape[0] != support.surface_count:
        raise SystemExit(f"{case_id}: polygon count differs from the support")
    points, _, _ = geometry.read_volume(source.volume.resolve(dataset_root), fields=False)
    inside = geometry.unpack_mask(support.box_mask_packed, support.point_count)
    box_points = np.ascontiguousarray(points[inside], dtype=np.float32)
    if box_points.shape[0] != support.box_count:
        raise SystemExit(f"{case_id}: box point count differs from the support")
    folder = output / case_id
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "surface_cell_centres.npy", centres.astype(np.float64), allow_pickle=False)
    np.save(folder / "volume_box_points.npy", box_points, allow_pickle=False)
    record = {
        "case_id": case_id,
        "surface_polygon_count": int(centres.shape[0]),
        "volume_box_point_count": int(box_points.shape[0]),
        "surface_cell_centres_sha256": contract.sha256_file(folder / "surface_cell_centres.npy"),
        "volume_box_points_sha256": contract.sha256_file(folder / "volume_box_points.npy"),
        "frame": "native Hugging Face coordinates in m; the ground floor is at z = 0 within 1.1e-4 m",
        "fields": FIELD_RULES,
    }
    (folder / "query.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--split-id", help="export every test case of this split")
    parser.add_argument("--task-id", type=int, help="export only this zero-based case of the list")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--support-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = list(args.case_id)
    if args.split_id:
        specification = contract.load_specification()
        from reference.ground_wing.dataset_scorer import load_split

        cases += load_split(contract.SPECIFICATION_PATH, specification, args.split_id)
    if args.task_id is not None:
        cases = [cases[args.task_id]]
    for case_id in cases:
        record = export_case(case_id, args.dataset_root, args.support_root, args.output)
        print(f"{case_id}: {record['surface_polygon_count']} polygons, {record['volume_box_point_count']} box points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
