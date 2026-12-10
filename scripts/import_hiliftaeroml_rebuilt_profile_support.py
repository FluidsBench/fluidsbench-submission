#!/usr/bin/env python3
"""Import the audited x86 HiLiftAeroML package as private compact-v2 support."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.hiliftaeroml.compact_profile_evaluator import (  # noqa: E402
    REBUILT_COMPACT_SUPPORT_RELEASE_ID,
    write_compact_support_release,
)
from reference.hiliftaeroml.compact_profiles import load_compact_support_npz  # noqa: E402
from reference.hiliftaeroml.native_profiles import (  # noqa: E402
    SAFE_CASE_ID,
    load_json,
    sha256_file,
)
from reference.hiliftaeroml.rebuilt_profile_binding import (  # noqa: E402
    SOURCE_MANIFEST_SHA256,
    SOURCE_RELEASE_ID,
)

SPEC_PATH = ROOT / "benchmark-specs/hiliftaeroml/submission-spec.json"
SUPPORT = "compact-profile-support.npz"
CATALOG = "contracts/case-catalog.json"
CASE_FILES = {
    "rebuild_receipt": "receipt.json",
    "upload_manifest": "upload-manifest.json",
    "source_compact_support": SUPPORT,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def local_file(root: Path, name: str) -> Path:
    path = root / name
    require(not Path(name).is_absolute() and ".." not in Path(name).parts
            and path.resolve() == path and path.is_file(), f"Unsafe or missing input: {name}")
    return path


def artifact(root: Path, entry: dict[str, Any], name: str) -> Path:
    require(set(entry) == {"file", "bytes", "sha256"} and entry["file"] == name,
            f"Incorrect file descriptor: {name}")
    path = local_file(root, name)
    require(type(entry["bytes"]) is int and path.stat().st_size == entry["bytes"],
            f"Artifact size differs: {name}")
    return path


def bound_json(root: Path, entry: dict[str, Any], name: str) -> dict[str, Any]:
    value, digest = load_json(artifact(root, entry, name), label=name)
    require(digest == entry["sha256"], f"Artifact SHA-256 differs: {name}")
    return value


def benchmark_splits(spec_path: Path) -> tuple[dict[str, Any], dict[str, list[str]]]:
    spec, _ = load_json(spec_path, label="HiLiftAeroML specification")
    require(spec["dataset_id"] == "hiliftaeroml", "Submission spec dataset differs")
    splits, groups = {}, {}
    for entry in spec["splits"]:
        split_id, group_id = entry["id"], entry["case_set_id"]
        split, digest = load_json(local_file(spec_path.parent.resolve(), entry["index_file"]), label=split_id)
        cases = split["case_ids"]
        require(isinstance(cases, list) and cases
                and all(isinstance(case, str) and SAFE_CASE_ID.fullmatch(case) for case in cases)
                and len(set(cases)) == len(cases), f"Invalid ordered case IDs: {split_id}")
        case_digest = hashlib.sha256("".join(f"{case}\n" for case in cases).encode()).hexdigest()
        require(split_id not in splits and digest == entry["sha256"]
                and split["dataset_id"] == "hiliftaeroml" and split["schema_version"] == "1.0"
                and split["split_id"] == split_id and split["case_set_id"] == group_id
                and entry["case_id_status"] == split["case_id_status"] == "official"
                and entry["case_count"] == split["case_count"] == len(cases)
                and split["case_set_sha256_rule"] == "sha256(utf8(case_id + newline) in listed order)"
                and split["case_set_sha256"] == case_digest
                and groups.get(group_id, cases) == cases, f"Official split binding differs: {split_id}")
        groups[group_id] = cases
        splits[split_id] = {"case_set_id": group_id, "case_ids": cases}
    return splits, groups


def valid_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_receipt(case: str, receipt: dict[str, Any], upload: dict[str, Any],
                   entries: dict[str, Any], manifest: dict[str, Any], catalog: dict[str, Any]) -> None:
    require(receipt["case_id"] == upload["case"] == case
            and upload["prefix"] == f"cfd/raw/hiliftaeroml/{case}"
            and receipt["campaign_sha256"] == manifest["campaign_manifest_sha256"]
            and receipt["schema"] == "hiliftaeroml-x86-profile-candidate-v1"
            and receipt["status"] == "new_x86_candidate_not_published"
            and receipt["upload_manifest_sha256"] == entries["upload-manifest.json"]["sha256"]
            and all(receipt[key] is False for key in ("published", "owner_approved", "historical_equivalence_claimed"))
            and receipt["retained_stencil_comparisons"]["is_official_union_case"] is True,
            f"Candidate receipt identity differs: {case}")
    files = {entry["name"]: {"size": entry["size"], "sha256": entry["sha256"]} for entry in upload["files"]}
    ref_name = f"ref_values_{case}.csv"
    sizes = {item["path"]: item["declared_size_bytes"]
             for item in (catalog["surface"]["member"], catalog["volume"]["member"])}
    stl, ref = (catalog["auxiliary_sources"][name] for name in ("named_stl", "reference_csv"))
    sizes.update({f"{case}.stl": stl["bytes"], ref_name: ref["bytes"]})
    require(len(files) == len(upload["files"])
            and set(sizes) == {f"boundary_{case}.vtu", f"volume_{case}.vtu", f"{case}.stl", ref_name}
            and all(files[name]["size"] == size and valid_sha(files[name]["sha256"])
                    for name, size in sizes.items())
            and files[f"{case}.stl"]["sha256"] == stl["sha256"]
            and receipt["sources"] == {name: files[name] for name in sizes},
            f"Raw source binding differs: {case}")
    norm = receipt["normalization"]
    require(norm["normalization_policy"] == "public_reference_candidate_not_historical_memmap_recovery"
            and norm["reference_csv_sha256"] == files[ref_name]["sha256"]
            and all(math.isfinite(norm[key]) and norm[key] > 0 for key in ("p_inf", "q_inf", "qRef", "u_inf_magnitude"))
            and abs(norm["q_inf"] - norm["qRef"]) / norm["qRef"] <= 0.001
            and receipt["zero_fill_matches_processed_witness"] is True
            and receipt["software_controls_not_model_results"] == {
                "cp_unquantized_self_r2": 1.0, "velocity_unquantized_self_r2": 1.0},
            f"Candidate normalization or zero-fill evidence differs: {case}")
    outputs = receipt["outputs"]
    compact = entries[SUPPORT]
    require(outputs[SUPPORT] == {**compact, "file": SUPPORT}, f"Compact receipt binding differs: {case}")
    for stem in (f"surface-cp/native_cp_cut_stencil_{case}",
                 f"volume-velocity/native_velocity_profile_stencil_{case}"):
        for suffix in (".json", ".npz"):
            name = stem + suffix
            desc = outputs[name]
            require(desc["file"] == name and type(desc["bytes"]) is int and desc["bytes"] > 0
                    and valid_sha(desc["sha256"]), f"Missing stencil receipt binding: {name}")


class CaseSupports(Mapping[str, Mapping[str, np.ndarray]]):
    """Read one hash-bound canonical source NPZ at a time."""

    def __init__(self, root: Path, records: Mapping[str, Any]):
        self.root = root
        self.records = records

    def __getitem__(self, case: str) -> Mapping[str, np.ndarray]:
        entry = self.records[case][SUPPORT]
        path = artifact(self.root, entry, f"cases/{case}/{SUPPORT}")
        require(sha256_file(path) == entry["sha256"], f"Artifact SHA-256 differs: {case}/{SUPPORT}")
        arrays, digest = load_compact_support_npz(path)
        require(digest == entry["sha256"], f"Artifact SHA-256 differs: {case}/{SUPPORT}")
        return arrays

    def __iter__(self) -> Iterator[str]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)


def import_support(source: Path, output: Path, *, spec_path: Path = SPEC_PATH) -> str:
    require(source.is_dir() and not source.is_symlink(), "Source must be a non-symlink directory")
    source = source.resolve()
    manifest_path = local_file(source, "profile-manifest.json")
    require(sha256_file(manifest_path) == SOURCE_MANIFEST_SHA256,
            "Source manifest SHA-256 differs from the audited package")
    manifest, digest = load_json(manifest_path, label="x86 profile manifest")
    require(digest == SOURCE_MANIFEST_SHA256, "Source manifest SHA-256 differs from the audited package")
    require(manifest["schema"] == SOURCE_RELEASE_ID and manifest["authority"] == "public_vtu_x86_candidate"
            and manifest["activation"] == {"owner_approved": False, "published": False, "submissions_open": False}
            and manifest["historical_equivalence_claimed"] is False and manifest["contains_evaluator_truth"] is True
            and valid_sha(manifest["zero_fill_witness_sha256"]), "Source authority or activation differs")
    splits, groups = benchmark_splits(spec_path)
    catalog = bound_json(source, manifest["package_files"][CATALOG], CATALOG)
    cases, records = manifest["case_ids"], manifest["case_records"]
    require(len(cases) == len(set(cases)) == 1355 and len(splits) == 14 and len(groups) == 8
            and set(cases) == set().union(*groups.values()) == set(records) == set(catalog["cases"])
            and cases == catalog["case_ids"] and groups == manifest["case_sets"] == catalog["case_sets"]
            and splits == manifest["split_bindings"] == catalog["splits"], "Official case or split coverage differs")
    hashes = {}
    for case in cases:
        entries = records[case]
        require(set(entries) == set(CASE_FILES.values()), f"Incorrect case artifact inventory: {case}")
        receipt, upload = (bound_json(source, entries[name], f"cases/{case}/{name}")
                           for name in ("receipt.json", "upload-manifest.json"))
        verify_receipt(case, receipt, upload, entries, manifest, catalog["cases"][case])
        outputs = receipt["outputs"]
        hashes[case] = {
            **{key: entries[name]["sha256"] for key, name in CASE_FILES.items()},
            "cp_stencil_payload": outputs[f"surface-cp/native_cp_cut_stencil_{case}.npz"]["sha256"],
            "velocity_stencil_record": outputs[f"volume-velocity/native_velocity_profile_stencil_{case}.json"]["sha256"],
            "reference_csv": receipt["normalization"]["reference_csv_sha256"],
        }
    return write_compact_support_release(
        release_root=output, case_ids=cases, case_sets=groups, supports=CaseSupports(source, records),
        source_artifact_sha256=hashes, source_profile_truth_release_id=SOURCE_RELEASE_ID,
        source_profile_truth_manifest_sha256=digest, release_id=REBUILT_COMPACT_SUPPORT_RELEASE_ID,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        digest = import_support(args.source, args.output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Import rejected: {error}\n")
    print(f"Private rebuilt support: {args.output}\nManifest SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
