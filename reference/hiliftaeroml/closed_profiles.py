"""Private demo profile staging and read-only replay of closed profile chunks.

The caller binds the entry, support reader and index and checks the replayed
scores against its case metrics. No scores or support paths come from chunks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import compact_profile_evaluator as evaluator
from . import pilot_profiles as staging
from .native_profiles import canonical_json_bytes, load_json
from .pilot.contracts import SCOPES, dataset_identity, official_splits
from .pilot.entry import split_record, validate_entry


def _demo_identity(entry: dict) -> dict:
    validate_entry(entry)
    # Synthetic cases reuse identifiers, not the official split or its support.
    if (
        entry["submission_id"] != "demo"
        or entry["split_id"] != "demo-two-cases"
        or entry["test_case_ids"] != official_splits()["full"]["case_ids"][:2]
        or entry.get("train_case_ids") != []
        or entry.get("validation_case_ids") != []
    ):
        raise ValueError("expected the original two-case pilot demo entry")
    return {
        "schema": "hiliftaeroml-demo-profile-chunk-v1",
        "schema_version": "1.0",
        "format": "fluidsbench-hiliftaeroml-demo-profile-chunks-v1",
        "demonstration": True,
        "prediction_scope": entry["prediction_scope"],
        "submission_id": entry["submission_id"],
        "split_id": entry["split_id"],
    }


def _demo_inputs(root: Path, _reader) -> tuple[str, dict, list[dict], list[dict]]:
    def read(name: str) -> tuple[dict, str]:
        return load_json(evaluator._safe_child(root, name, name), label=name)

    entry, entry_sha = read("entry.json")
    identity = _demo_identity(entry)
    scope = entry["prediction_scope"]
    result, _ = read("result.json")
    index, _ = read("profiles/index.json")
    metrics, _ = read("metrics/cases.json")
    if (
        result.get("schema") != "hlpw6-aiml-result-v1"
        or type(result.get("schema_version")) is not int
        or result["schema_version"] != 1
        or result.get("evaluation_kind") != "demonstration"
        or result.get("status") != "complete"
        or result.get("dataset") != dataset_identity()
        or result.get("submission") != entry
        or result.get("split") != split_record(entry)
        or result.get("prediction_scope") != scope
        or result.get("profile_support_manifest_sha256") is not None
        or index.get("schema") != "hlpw6-aiml-profile-index-v1"
        or index.get("prediction_scope") != scope
        or metrics.get("schema") != "hlpw6-aiml-case-metrics-v1"
    ):
        raise ValueError("expected a complete, matching demonstration evaluation")
    # A verified demo package omits the working evaluation binding. Check it
    # when staging directly from evaluate-entry, including dangling symlinks.
    binding = root / "evaluation.json"
    if binding.exists() or binding.is_symlink():
        evaluation, _ = read("evaluation.json")
        if (
            evaluation.get("demonstration") is not True
            or evaluation.get("declared_scope") != scope
            or evaluation.get("entry_sha256") != entry_sha
            or evaluation.get("evaluator_identity") != result.get("evaluator")
            or evaluation.get("support_identity") is not None
            or evaluation.get("profile_support_manifest_sha256") is not None
        ):
            raise ValueError("demo evaluation binding differs")
    for doc in (index, metrics):
        rows = doc.get("cases")
        if not isinstance(rows, list) or [
            row.get("case_id") if isinstance(row, dict) else None for row in rows
        ] != entry["test_case_ids"]:
            raise ValueError("demo profiles must cover the ordered demo cases")
    return scope, identity, index["cases"], metrics["cases"]


def stage_demo_profiles(
    scored: Path, reader, destination: Path
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Stage prediction-only demo chunks without an official or release binding."""
    return staging._stage(scored, reader, destination, _demo_inputs, demo=True)


def verify_profiles(
    root: Path, reader, entry: dict, chunks: list, *, demo: bool, native_v3=False
) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Rescore from support and NPZs; return scores and root-relative files except index.json."""
    root = evaluator._root_directory(root, "closed profiles")
    if type(demo) is not bool or not isinstance(entry, dict) or not isinstance(chunks, list):
        raise ValueError("invalid profile mode, entry or chunk list")
    scope = entry.get("prediction_scope")
    if (
        entry.get("schema") != "hlpw6-aiml-entry-v1"
        or type(entry.get("schema_version")) is not int
        or entry["schema_version"] != 1
        or scope not in SCOPES
    ):
        raise ValueError("unknown pilot entry or profile prediction scope")
    if demo:
        header = _demo_identity(entry)
    else:
        header = staging._native_identity(entry, staging._official_split(entry), native_v3=native_v3)
    ids = entry["test_case_ids"]
    size = staging._CASES_PER_CHUNK
    if len(chunks) != len(range(0, len(ids), size)):
        raise ValueError("profile chunk count differs from the ordered case set")

    # Never resolve a path supplied by a descriptor. Compare the whole chunk to
    # a fresh encoding, including JSON types, exact keys and prediction order.
    expected = set()
    scores = {}
    for number, descriptor in enumerate(chunks):
        selected = ids[number * size : (number + 1) * size]
        name = f"chunk-{number:03d}.json"
        path = evaluator._safe_child(root, name, "profile chunk")
        doc, digest = evaluator._load_canonical_json(path, name)
        if descriptor != {"file": name, "case_ids": selected, "sha256": digest}:
            raise ValueError(f"{name}: descriptor, ordered cases or chunk SHA-256 differs")
        expected.add(name)
        cases = doc.get("cases")
        if not isinstance(cases, list) or len(cases) != len(selected):
            raise ValueError(f"{name}: profile coverage differs")
        rebuilt = []
        for cid, record in zip(selected, cases, strict=True):
            artifact = record.get("artifact") if isinstance(record, dict) else None
            relative = staging._artifact_file(cid, scope)
            if not isinstance(artifact, dict) or artifact.get("file") != relative:
                raise ValueError(f"{cid}: prediction artifact path differs")
            source = evaluator._safe_child(root, relative, "profile prediction")
            support, _ = staging._read_support(reader, cid)
            _, case, replay = staging._prediction(
                source, cid, scope, support, artifact.get("sha256")
            )
            rebuilt.append(case)
            scores[cid] = replay
            expected.add(relative)
        if canonical_json_bytes(doc) != canonical_json_bytes({**header, "cases": rebuilt}):
            raise ValueError(f"{name}: profile identity, metadata or artifact descriptor differs")

    files, directories = evaluator._tree_inventory(root, "closed profiles")
    if files - {"index.json"} != expected or directories != {
        "artifacts", *(f"artifacts/{cid}" for cid in ids)
    }:
        raise ValueError("unexpected closed profile inventory")
    return scores, expected
