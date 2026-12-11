#!/usr/bin/env python3
"""Verify the Ground-Wing support upload at one Hugging Face revision.

The command checks two things at ``--revision``:

* each native test file has the size and the ``lfs.oid`` of the source pin,
  so the upload did not change a native file;
* each support file has the size and the SHA-256 of the case-support index.

For an LFS file the SHA-256 is the ``lfs.oid``. A file that is not in LFS is
downloaded and hashed. The command uses only public read requests.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import contract  # noqa: E402
from scripts.pin_ground_wing_native_source import REPOSITORY, hf_paths_info  # noqa: E402


def remote_sha256(revision: str, path: str, entry: dict) -> str:
    if entry.get("lfs"):
        return entry["lfs"]["oid"]
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{path}"
    request = urllib.request.Request(url, headers={"User-Agent": "fluidsbench-ground-wing-verify"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return hashlib.sha256(response.read()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    pin = contract.load_source_pin()
    index = contract.load_support_index()
    expected: dict[str, tuple[int, str]] = {}
    for case_id, case in pin.cases.items():
        for native in (case.boundary, case.volume):
            expected[native.path.as_posix()] = (native.size_bytes, native.sha256)
    prefix = index["support_release"]["path_prefix"]
    for case_id, entry in index["cases"].items():
        for name, record in entry["files"].items():
            expected[f"{prefix}/{case_id}/{name}"] = (record["size_bytes"], record["sha256"])
    info = hf_paths_info(args.revision, sorted(expected))
    failures = []
    for path, (size, sha256) in sorted(expected.items()):
        entry = info[path]
        if entry.get("type") != "file" or entry.get("size") != size:
            failures.append(f"{path}: size {entry.get('size')}, expected {size}")
        elif remote_sha256(args.revision, path, entry) != sha256:
            failures.append(f"{path}: SHA-256 differs")
    natives = 2 * len(pin.cases)
    print(f"checked {natives} native files and {len(expected) - natives} support files at {args.revision}")
    for line in failures[:20]:
        print("FAIL", line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
