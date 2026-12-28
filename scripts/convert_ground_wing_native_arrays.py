#!/usr/bin/env python3
"""Convert native-order NumPy prediction arrays into a Ground-Wing entry.

The input folder has one subfolder for each case with these files:

* ``surface_MeanPressureCoefficient.npy``: (polygons,)
* ``surface_MeanWallShearStress.npy``: (polygons, 3), Pa
* ``volume_MeanPressureCoefficient.npy``: (box points,)
* ``volume_DimensionlessMeanVelocity.npy``: (box points, 3), U / U_inf

Row i of a surface file is VTP polygon i. Row k of a volume file is the k-th
native point inside the training box (``scripts/export_ground_wing_query_points.py``
writes the matching query points). The command checks the shape of each array
against the case-support index and then writes the chunks and ``entry.json``.
In the ``surface_only`` scope it ignores the volume files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import contract  # noqa: E402
from reference.ground_wing.dataset_scorer import load_split  # noqa: E402
from reference.ground_wing.evaluator import SCOPES  # noqa: E402
from reference.ground_wing.prediction_chunks import (  # noqa: E402
    SURFACE_SUPPORT_ID,
    VOLUME_SUPPORT_ID,
    write_prediction,
)

FIELDS = {
    "surface": {"MeanPressureCoefficient": 1, "MeanWallShearStress": 3},
    "volume": {"MeanPressureCoefficient": 1, "DimensionlessMeanVelocity": 3},
}


def load(folder: Path, domain: str, rows: int) -> dict[str, np.ndarray]:
    result = {}
    for field, components in FIELDS[domain].items():
        path = folder / f"{domain}_{field}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = (rows,) if components == 1 else (rows, components)
        if array.shape != shape:
            raise SystemExit(f"{path}: shape {array.shape}, expected {shape}")
        if not np.isfinite(array).all():
            raise SystemExit(f"{path}: contains non-finite values")
        result[field] = array
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arrays", type=Path, required=True, help="folder with one subfolder per case")
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--scope", choices=SCOPES, default="surface_and_volume")
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="the new entry folder")
    parser.add_argument("--case-id", action="append", default=[], help="convert only these cases")
    args = parser.parse_args()
    specification = contract.load_specification()
    cases = load_split(contract.SPECIFICATION_PATH, specification, args.split_id)
    index = contract.load_support_index()["cases"]
    for case_id in args.case_id or cases:
        if case_id not in cases:
            raise SystemExit(f"{case_id} is not a test case of {args.split_id}")
        entry = index[case_id]
        folder = args.arrays / case_id
        root = args.output / "cases" / case_id
        surface = load(folder, "surface", entry["surface_polygon_count"])
        write_prediction(root / "surface", case_id, SURFACE_SUPPORT_ID, surface)
        if args.scope == "surface_and_volume":
            volume = load(folder, "volume", entry["volume_box_point_count"])
            write_prediction(root / "volume", case_id, VOLUME_SUPPORT_ID, volume)
        print(f"{case_id}: converted", flush=True)
    entry_json = {
        "schema": "fluidsbench-ground-wing-entry-v1",
        "submission_id": args.submission_id,
        "split_id": args.split_id,
        "prediction_scope": args.scope,
    }
    (args.output / "entry.json").write_text(json.dumps(entry_json, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
