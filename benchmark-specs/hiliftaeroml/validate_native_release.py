"""Recheck native support, public artifact pins and profile numerics, without running inference.

Run from the repository root with --mirror pointing to a local copy of the
FluidsBench compact-v3 distribution. No private CFD workspace is needed.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reference.hiliftaeroml.pilot.audit import CONTRACT, audit
from reference.hiliftaeroml.pilot.contracts import (
    ContractError, EVALUATOR_VERSION, case_identities, dataset_root, official_splits,
)
from reference.hiliftaeroml.pilot.fetch import data_plan
from reference.hiliftaeroml.pilot.jsonio import canonical_json_bytes, read_json, sha256_bytes, sha256_file
from reference.hiliftaeroml.pilot.support_install import _distribution, _size, fetch_support
from reference.hiliftaeroml.pilot.support_pin import PROFILE_SHA256
from reference.scoring_support import load_support_release

RELEASE = "hiliftaeroml-native-all-splits-support-v1"


def require(condition, message):
    if not condition:
        raise ContractError(message)


def native_artifacts(distribution):
    """Link the immutable HF archive inventory to the evaluator's extracted member hashes."""
    ids = sorted({cid for split in official_splits().values() for cid in split["case_ids"]})
    require(len(ids) == 1355 and set(distribution["cases"]) == set(ids), "native case inventory differs")
    artifacts = {}
    for row in data_plan(ids, "surface_and_volume"):
        cid, domain = row["case_id"], row["domain"]
        member = row["member"]
        pin = distribution["cases"][cid][domain]
        require(_size(pin) == member["declared_size_bytes"], f"{cid}: member size differs")
        require(member.get("extracted_content_sha256") in (None, pin["sha256"]), f"{cid}: member hash differs")
        artifacts[cid, domain] = {
            "role": f"native-{domain}", "format": "vtk_xml_unstructured_grid",
            "archive": {"url": row["url"], "sha256": row["sha256"], "member": member["path"]},
            "byte_size": pin["size"], "sha256": pin["sha256"],
        }
    return artifacts


def validate(path, mirror):
    manifest = read_json(path)
    require(manifest["release_id"] == RELEASE and manifest["status"] == "official", "wrong support release")
    require(manifest["evaluation_reference_version"] == EVALUATOR_VERSION, "wrong evaluator")
    distribution = _distribution(mirror, True)
    artifacts = native_artifacts(distribution)
    native = case_identities("native")
    sets = {s["case_set_id"]: s for s in official_splits().values()}
    require(len(sets) == len(manifest["case_sets"]) == 8, "wrong case-set count")
    normalized = []
    for key, split in sorted(sets.items()):
        release = load_support_release(path, key)
        require(list(release.cases) == split["case_ids"], f"{key}: case order differs")
        for cid, case in release.cases.items():
            items = {item["support_id"]: item for item in case["support_instances"]}
            for domain, sid in (("surface", "surface-native-points-v1"), ("volume", "volume-native-valid-points-v1"),
                                ("surface", "aerodynamic-case-coefficients-v1")):
                item = items[sid]
                require(item["artifacts"] == [artifacts[cid, domain]], f"{cid}/{sid}: VTU pin differs")
                p = item["parameters"]
                expected = native[cid][domain]
                if sid.startswith("aerodynamic"):
                    require(item["entity_count"] == 1 and p["case_id"] == cid, f"{cid}: coefficient identity")
                else:
                    require(item["entity_count"] == p["scored_point_count"] == expected["expected_count"]
                            and p["raw_point_count"] == expected["native_point_count"], f"{cid}: count differs")
                    if domain == "surface":
                        require(p["dual_area"]["payload_sha256"] == expected["dual_area"]["payload_sha256"],
                                f"{cid}: area binding differs")
                    else:
                        require(p["excluded_raw_ids_sha256"] == expected["excluded_raw_ids_sha256"],
                                f"{cid}: excluded IDs differ")
                normalized.append([key, cid, item])
    # Exercise both encodings, including independent perturbed quadrature, once per unique case.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        profiles = root / "profiles"
        installed = set()
        for split in sets.values():
            ids = split["case_ids"]
            missing = [cid for cid in ids if cid not in installed]
            if not missing:
                continue
            entry = {"test_case_ids": ids, "split_id": split["split_id"], "prediction_scope": "surface_and_volume"}
            with tempfile.TemporaryDirectory(dir=root) as stage:
                view = Path(stage)
                if profiles.exists():
                    profiles.rename(view / "profiles")
                fetch_support(entry, view, source=mirror, offline=True, cases=missing, data=None, profiles_only=True)
                (view / "profiles").rename(profiles)
            installed.update(missing)
        result = audit(profiles, "all")
        require(result["cases_checked"] == len(installed) == 1355, "incomplete profile verification")
    return {"status": "passed", "manifest_sha256": sha256_file(path), "contract_sha256": CONTRACT,
            "case_count": sum(len(s["case_ids"]) for s in sets.values()), "unique_cases": len(installed),
            "support_instance_count": len(normalized), "profile_manifest_sha256": PROFILE_SHA256,
            "normalized_support_sha256": sha256_bytes(canonical_json_bytes(normalized)),
            "validator_file": Path(__file__).name, "validator_sha256": sha256_file(__file__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(dataset_root() / "submission-spec.json")
    support = spec["scoring_support"]
    receipt = validate(dataset_root() / support["manifest_file"], args.mirror)
    require(all(support["publication_validation"].get(k) == v for k, v in receipt.items()), "receipt differs")
    print(json.dumps(receipt, indent=2))
