#!/usr/bin/env python3
"""Write the Ground-Wing native source pin for the unique official test cases.

The pin binds each native file by its Hugging Face ``lfs.oid`` (the SHA-256
of the file bytes) and its size. These values do not change when a later
commit only adds files, so the same pin stays valid at the support-upload
revision. The published force coefficients from ``run_db.csv`` are recorded
for audit only; scoring truth comes from native field integration. The audit
uses the time-averaged columns (Cd = SCxav, Cl = -SCzav), because the published
fields are time averages; SCx and SCz are last-iteration values.

The split YAML files are read as text, because a YAML 1.1 parser reads some
unquoted run keys (for example ``0158_3030``) as integers.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

REPOSITORY = "andreacenzato/Ground-Wing"
SPLIT_FILES = {
    "stratified": "split_stratified.yaml",
    "drag_outlier": "split_outliers.yaml",
    "interpolated": "split_interpolated.yaml",
}
EXPECTED = {
    "stratified": {"train": 547, "validation": 72, "test": 71},
    "drag_outlier": {"train": 558, "validation": 68, "test": 64},
    "interpolated": {"train": 547, "validation": 72, "test": 80},
}


def read_split(path: Path) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        header = re.fullmatch(r"(\w+):\s*", line)
        if header:
            current = header.group(1)
            result[current] = []
            continue
        item = re.fullmatch(r"- '?(\d{4}_\d{4})'?\s*", line)
        if not item or current is None:
            raise SystemExit(f"{path}: unexpected line {line!r}")
        result[current].append(f"run_{item.group(1)}")
    return result


def read_splits(directory: Path) -> dict[str, dict[str, list[str]]]:
    splits = {name: read_split(directory / file) for name, file in SPLIT_FILES.items()}
    for name, parts in splits.items():
        counts = {part: len(ids) for part, ids in parts.items()}
        if counts != EXPECTED[name]:
            raise SystemExit(f"{name}: counts {counts} differ from {EXPECTED[name]}")
        every = [i for ids in parts.values() for i in ids]
        if len(every) != len(set(every)):
            raise SystemExit(f"{name}: a run is in more than one part")
    union = {i for parts in splits.values() for ids in parts.values() for i in ids}
    if len(union) != 770:
        raise SystemExit(f"the splits list {len(union)} runs, expected 770")
    return splits


def read_run_db(path: Path) -> dict[tuple[str, int, int], dict[str, str]]:
    rows: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            key = (row["Run #"].zfill(4), int(row["FRH"]), int(row["RRH"]))
            rows.setdefault(key, []).append(row)
    return rows


def hf_paths_info(revision: str, paths: list[str]) -> dict[str, dict]:
    result = {}
    for first in range(0, len(paths), 100):
        body = urllib.parse.urlencode(
            [("paths", p) for p in paths[first : first + 100]] + [("expand", "false")]
        ).encode()
        request = urllib.request.Request(
            f"https://huggingface.co/api/datasets/{REPOSITORY}/paths-info/{revision}",
            data=body,
            headers={"User-Agent": "fluidsbench-ground-wing-pin"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            for entry in json.load(response):
                result[entry["path"]] = entry
    missing = sorted(set(paths) - set(result))
    if missing:
        raise SystemExit(f"{len(missing)} files are missing at {revision}: {missing[:3]}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", required=True, help="full 40-character HF commit")
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--run-db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit("--revision must be a full commit hash")

    splits = read_splits(args.splits_dir)
    memberships = {
        split: sorted(parts["test"]) for split, parts in splits.items()
    }
    cases = sorted({c for ids in memberships.values() for c in ids})
    run_db = read_run_db(args.run_db)

    paths = []
    for case in cases:
        tag = case[4:]
        paths += [f"runs/{case}/boundary_{tag}.vtp", f"runs/{case}/volume_{tag}.vtu"]
    info = hf_paths_info(args.revision, paths)

    entries = {}
    for case in cases:
        tag = case[4:]
        front, rear = int(tag[5:7]), int(tag[7:9])
        rows = run_db.get((tag[:4], front, rear), [])
        if len(rows) != 1:
            raise SystemExit(f"{case}: {len(rows)} run_db.csv rows, expected 1")
        row = rows[0]
        if row["Description"] == "New Sensitivity":
            raise SystemExit(f"{case}: a sensitivity run is in a test split")
        files = {}
        for role, name in (("boundary", f"boundary_{tag}.vtp"), ("volume", f"volume_{tag}.vtu")):
            entry = info[f"runs/{case}/{name}"]
            lfs = entry.get("lfs") or {}
            if lfs.get("size") != entry["size"] or not re.fullmatch(r"[0-9a-f]{64}", lfs.get("oid", "")):
                raise SystemExit(f"{case}/{name}: no valid lfs.oid")
            files[role] = {"path": f"runs/{case}/{name}", "size_bytes": entry["size"], "sha256": lfs["oid"]}
        entries[case] = {
            "front_ride_height_mm": front,
            "rear_ride_height_mm": rear,
            "published_coefficients_audit_only": {
                "source": "run_db.csv",
                "rule": "time-averaged columns, as the published fields are time averages",
                "cd": float(row["SCxav"]),
                "cl": -float(row["SCzav"]),
                "scmy": float(row["SCmyav"]),
                "last_iteration": {
                    "cd": float(row["SCx"]),
                    "cl": -float(row["SCz"]),
                    "scmy": float(row["SCmy"]),
                },
            },
            "files": files,
        }

    document = {
        "schema": "fluidsbench-ground-wing-native-source-pin-v1",
        "dataset_id": "ground-wing",
        "repository": {"host": "huggingface", "repo_type": "dataset", "repo_id": REPOSITORY},
        "hashed_at_revision": args.revision,
        "file_binding": "sha256 is the Hugging Face lfs.oid of the file bytes; size_bytes is the file size",
        "case_count": len(cases),
        "test_memberships": {split: ids for split, ids in memberships.items()},
        "test_membership_count": sum(len(v) for v in memberships.values()),
        "cases": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pinned {len(cases)} cases, {document['test_membership_count']} test memberships")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
