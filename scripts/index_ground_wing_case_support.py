#!/usr/bin/env python3
"""Write the Ground-Wing case-support index and force_truth.csv.

The command verifies each case support with ``reference.ground_wing.contract``
and then records the SHA-256 and the size of each support file, the native
polygon count and the number of volume points in the training box. The
specification binds the index by its SHA-256, so the participant tool can
check a downloaded support before the support upload revision exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import contract  # noqa: E402

PATH_PREFIX = "scoring-support/ground-wing-native-support-v1/cases"


def _family_counts(support, size) -> dict[str, int]:
    result: dict[str, int] = {}
    for series in support.series():
        result[series["family_id"]] = result.get(series["family_id"], 0) + size(series)
    return dict(sorted(result.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--support-root", type=Path, required=True)
    parser.add_argument("--pin", type=Path, default=contract.PIN_PATH)
    parser.add_argument("--index-output", type=Path, default=contract.SUPPORT_INDEX_PATH)
    parser.add_argument("--force-truth-output", type=Path, required=True)
    args = parser.parse_args()
    pin = contract.load_source_pin(args.pin)
    cases, rows = {}, []
    for case_id in sorted(pin.cases):
        support = contract.load_case_support(args.support_root, case_id)
        files = {}
        for template in contract.SUPPORT_FILE_NAMES:
            path = support.folder / template.format(tag=contract.tag(case_id))
            files[path.name] = {"sha256": contract.sha256_file(path), "size_bytes": path.stat().st_size}
        cases[case_id] = {
            "files": files,
            "surface_polygon_count": support.surface_count,
            "volume_point_count": support.point_count,
            "volume_box_point_count": support.box_count,
            "zero_area_cell_ids": support.document["surface"]["zero_area_cell_ids"],
            "profile_series_counts": _family_counts(support, lambda series: 1),
            "profile_sample_counts": _family_counts(support, lambda series: len(series["value"])),
        }
        truth = support.force_truth
        rows.append((case_id, truth["cd"], truth["cl"], truth["c_pitch"]))
    index = {
        "schema": contract.SUPPORT_INDEX_SCHEMA,
        "dataset_id": contract.DATASET_ID,
        "source_pin_sha256": pin.sha256,
        "support_release": {
            "provider": "Hugging Face Hub",
            "repository": pin.repository_id,
            "path_prefix": PATH_PREFIX,
            "revision": None,
            "revision_status": "pending_upload",
        },
        "case_count": len(cases),
        "cases": cases,
    }
    args.index_output.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.force_truth_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("case_id", "cd", "cl", "c_pitch"))
        writer.writerows((c, repr(cd), repr(cl), repr(cm)) for c, cd, cl, cm in rows)
    print(f"indexed {len(cases)} cases into {args.index_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
