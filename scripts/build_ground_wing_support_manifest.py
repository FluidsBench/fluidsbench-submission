#!/usr/bin/env python3
"""Write the Ground-Wing scoring-support manifest and its case-set files.

Run this command after the support upload. ``--revision`` is the full
40-character Hugging Face commit of the upload. Each artifact URL uses that
revision. The command reads the SHA-256 values from the source pin and the
case-support index, so it does not download a file. It validates each output
against ``schemas/scoring-support/v1/``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import contract  # noqa: E402
from reference.ground_wing import package as gw  # noqa: E402
from reference.ground_wing.support_manifest import supports  # noqa: E402

RELEASE_ID = "ground-wing-native-support-v1-candidate"
OUTPUT = contract.SPEC_DIRECTORY / "scoring-support" / RELEASE_ID
SCHEMAS = ROOT / "schemas" / "scoring-support" / "v1"
REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")


def write(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def validate(value, schema_name: str) -> None:
    import jsonschema

    schema = json.loads((SCHEMAS / schema_name).read_text())
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", required=True, help="the Hugging Face commit of the support upload")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not REVISION_RE.fullmatch(args.revision):
        parser.error("--revision must be a full 40-character commit")
    specification = contract.load_specification()
    pin = contract.load_source_pin()
    index = contract.load_support_index()
    if index["source_pin_sha256"] != pin.sha256:
        parser.error("the support index was built from another source pin")
    base = f"https://huggingface.co/datasets/{pin.repository_id}/resolve/{args.revision}"
    version = specification["evaluation_reference_version"]
    definition = specification["profile_definition"]
    parameters = {
        "profile_definition_id": definition["id"],
        "profile_definition_sha256": definition["sha256"],
        "case_support_index_sha256": contract.sha256_file(contract.SUPPORT_INDEX_PATH),
    }

    def artifact(role: str, path: str, sha256: str, fmt: str) -> dict:
        return {"role": role, "url": f"{base}/{path}", "sha256": sha256, "format": fmt}

    case_sets = []
    for split in specification["splits"]:
        set_id = split["case_set_id"]
        case_ids = json.loads((contract.SPEC_DIRECTORY / split["index_file"]).read_text())["case_ids"]
        cases = []
        for case_id in case_ids:
            entry, source = index["cases"][case_id], pin.case(case_id)
            support_json = artifact(
                "case-support",
                f"{index['support_release']['path_prefix']}/{case_id}/case-support.json",
                entry["files"]["case-support.json"]["sha256"],
                "json",
            )
            boundary = artifact("public-boundary-vtp", source.boundary.path.as_posix(), source.boundary.sha256, "vtk_xml_polydata")
            volume = artifact("public-volume-vtu", source.volume.path.as_posix(), source.volume.sha256, "vtk_xml_unstructured_grid")
            samples = entry["profile_sample_counts"]
            counts = {
                gw.SURFACE: (entry["surface_polygon_count"], [support_json, boundary]),
                gw.VOLUME: (entry["volume_box_point_count"], [support_json, volume]),
                gw.FORCE: (1, [support_json, boundary]),
                gw.CP_PROFILES: (samples["cp_cut"], [support_json]),
                gw.VELOCITY_PROFILES: (samples["ground_gap_velocity"] + samples["endplate_wake"], [support_json]),
            }
            cases.append(
                {
                    "case_id": case_id,
                    "support_instances": [
                        {"support_id": support_id, "entity_count": count, "artifacts": artifacts}
                        for support_id, (count, artifacts) in counts.items()
                    ],
                }
            )
        chunk = {
            "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/case-chunk.schema.json",
            "schema_version": "1.0",
            "release_id": RELEASE_ID,
            "dataset_id": contract.DATASET_ID,
            "case_set_id": set_id,
            "cases": cases,
        }
        validate(chunk, "case-chunk.schema.json")
        chunk_sha = write(args.output / "case-sets" / set_id / "chunk-000.json", chunk)
        case_index = {
            "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/case-index.schema.json",
            "schema_version": "1.0",
            "release_id": RELEASE_ID,
            "dataset_id": contract.DATASET_ID,
            "case_set_id": set_id,
            "case_count": len(case_ids),
            "chunks": [{"file": "chunk-000.json", "sha256": chunk_sha, "case_count": len(case_ids), "case_ids": case_ids}],
        }
        validate(case_index, "case-index.schema.json")
        index_sha = write(args.output / "case-sets" / set_id / "index.json", case_index)
        case_sets.append(
            {"id": set_id, "case_count": len(case_ids), "index_file": f"case-sets/{set_id}/index.json", "index_sha256": index_sha}
        )
    manifest = {
        "$schema": "https://fluidsbench.org/schemas/scoring-support/v1/manifest.schema.json",
        "schema_version": "1.0",
        "release_id": RELEASE_ID,
        "status": "candidate",
        "published_at": datetime.date.today().isoformat(),
        "dataset_id": contract.DATASET_ID,
        "dataset_version": specification["dataset_version"],
        "evaluation_reference_version": version,
        "coordinate_frame": {
            "id": "ground-wing-native-frame-v1",
            "axis_order": ["x", "y", "z"],
            "handedness": "right",
            "length_unit": "m",
            "normalization": "native SI coordinates; the ground floor is at z = 0 within 1.1e-4 m",
        },
        "supports": supports(version, parameters),
        "case_sets": case_sets,
        "notes": f"Support files uploaded at Hugging Face revision {args.revision}. Owner review is required before submissions open.",
    }
    validate(manifest, "manifest.schema.json")
    sha = write(args.output / "manifest.json", manifest)
    print(f"manifest {args.output / 'manifest.json'} sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
