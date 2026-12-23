#!/usr/bin/env python3
"""Write the official Ground-Wing split indexes from the published YAML files.

The three published splits keep geometries apart and keep all ride heights of
a geometry together. The 40 sensitivity runs are not in any split. Case IDs
are the published run folder names, for example ``run_0151_3030``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pin_ground_wing_native_source import REPOSITORY, SPLIT_FILES, read_splits

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmark-specs" / "ground-wing" / "splits"
LABELS = {"stratified": "Stratified", "drag_outlier": "Drag outlier", "interpolated": "Interpolated"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="HF commit that holds the YAML files")
    args = parser.parse_args()
    splits = read_splits(args.splits_dir)
    for split_id, parts in splits.items():
        source = args.splits_dir / SPLIT_FILES[split_id]
        payload = source.read_bytes()
        geometries = {}
        for part, ids in parts.items():
            for case in ids:
                geometries.setdefault(case[4:8], set()).add(part)
        if any(len(v) != 1 for v in geometries.values()):
            raise SystemExit(f"{split_id}: a geometry is in more than one part")
        index = {
            "schema_version": "1.1",
            "dataset_id": "ground-wing",
            "split_id": split_id,
            "case_set_id": split_id,
            "split_label": LABELS[split_id],
            "case_id_status": "official",
            "source": {
                "description": "Published Ground-Wing split assignment",
                "repository_id": REPOSITORY,
                "revision": args.revision,
                "path": f"dataset_composition/{SPLIT_FILES[split_id]}",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            },
            "grouping": "all ride heights of a geometry are in the same part",
            "train_count": len(parts["train"]),
            "validation_count": len(parts["validation"]),
            "case_count": len(parts["test"]),
            "train_case_ids": sorted(parts["train"]),
            "validation_case_ids": sorted(parts["validation"]),
            "case_ids": sorted(parts["test"]),
        }
        path = OUTPUT / f"{split_id}.json"
        path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        print(f"{path.name}: {index['train_count']}/{index['validation_count']}/{index['case_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
