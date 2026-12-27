"""Resolve an explicit set of reviewed submissions for a single draft PR."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re


def resolve(root: Path, value: str) -> list[str]:
    paths = [item.strip() for item in value.replace("\r\n", "\n").replace("\n", ",").split(",")]
    if len(paths) != len(set(paths)) or not 1 <= len(paths) <= 20:
        raise ValueError("Select 1–20 distinct submissions per review.")
    for item in paths:
        if not re.fullmatch(r"submissions/[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*", item):
            raise ValueError("Expected comma-separated submissions/<dataset>/<id> paths.")
        path = root / item
        metadata = path / "submission.json"
        record = path / "maintainer-validation.json"
        if path.resolve() != path or metadata.is_symlink() or not metadata.is_file():
            raise ValueError(f"Missing or indirect submission metadata for {item}")
        document = json.loads(metadata.read_text())
        if document.get("dataset_id") != path.parent.name or document.get("submission_id") != path.name:
            raise ValueError(f"Submission identity differs from directory for {item}")
        if document.get("approval") is not None or record.exists() or record.is_symlink():
            raise ValueError(f"Already reviewed or contains a validation record: {item}")
    return sorted(paths)


def identifier(paths: list[str]) -> str:
    if len(paths) == 1:
        return Path(paths[0]).name
    return "batch-" + hashlib.sha256("\n".join(paths).encode()).hexdigest()[:16]


if __name__ == "__main__":
    selected = resolve(Path.cwd(), os.environ["REQUESTED_DIRECTORY"])
    (Path(os.environ["RUNNER_TEMP"]) / "reviewed-packages").write_text("\n".join(selected) + "\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"id={identifier(selected)}", file=output)
        print(f"count={len(selected)}", file=output)
