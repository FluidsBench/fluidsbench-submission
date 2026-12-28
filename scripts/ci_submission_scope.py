"""Capture a PR's merge diff before archiving, then classify it without Git."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def main_pr() -> bool:
    return os.environ.get("GITHUB_EVENT_NAME") == "pull_request" and os.environ.get("GITHUB_BASE_REF") == "main"


def capture(root: Path) -> bytes:
    """Use the actual merged tree relative to its first parent, including conflict resolutions."""
    if not main_pr():
        return b""
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        pr = event["pull_request"]
        expected = [os.environ["GITHUB_SHA"], pr["base"]["sha"], pr["head"]["sha"]]
        actual = subprocess.check_output(
            ["git", "show", "-s", "--format=%H %P", "HEAD"], cwd=root, text=True
        ).split()
        if actual != expected:
            return b""
        diff = subprocess.check_output(
            ["git", "diff", "--no-ext-diff", "--no-renames", "--no-abbrev", "--raw", "-z", "HEAD^1", "HEAD", "--"],
            cwd=root,
        )
        # Git terminates each record with NUL. Putting the commit last also
        # rejects a truncated file that happens to end on a record boundary.
        return diff + actual[0].encode("ascii")
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError):
        return b""


def changed_packages(root: Path, diff_path: Path) -> list[Path] | None:
    """None means full validation. Only normal file additions and edits can narrow scope."""
    if not main_pr():
        return None
    try:
        fields = diff_path.read_bytes().split(b"\0")
        if (
            len(fields) < 3
            or len(fields) % 2 != 1
            or fields[-1].decode("ascii") != os.environ["GITHUB_SHA"]
        ):
            return None
        packages = set()
        for header, name in zip(fields[:-1:2], fields[1:-1:2], strict=True):
            old, new, before, after, change = header.split()
            if (
                new != b"100644"
                or (old, change) not in {(b":000000", b"A"), (b":100644", b"M")}
                or not all(re.fullmatch(rb"[a-f0-9]{40}", oid) for oid in (before, after))
            ):
                return None
            match = re.fullmatch(rb"submissions/([a-z0-9-]+)/([a-z0-9-]+)/[^\x00\r\n]+", name)
            if not match:
                return None
            package = root / "submissions" / match[1].decode() / match[2].decode()
            metadata = package / "submission.json"
            if not metadata.is_file() or metadata.resolve() != metadata:
                return None
            packages.add(package)
        return sorted(packages) or None
    except (OSError, KeyError, ValueError):
        return None


# Omit only known expensive dataset integrations on a verified package-only
# PR. Shared tests and any newly added test files run by default.
INTEGRATIONS = {
    "native_participant_packages": {"ahmedml", "windsorml"},
    "drivaerml_dev_workflow": {"drivaerml"},
    "airfrans_participant_package": {"airfrans"},
    "hiliftaeroml_pilot_closed": {"hiliftaeroml"},
    "hiliftaeroml_closed_profiles": {"hiliftaeroml"},
}
DATASETS = {"ahmedml", "windsorml", "airfrans", "drivaerml", "drivaernetplusplus", "hiliftaeroml"}


def regression_args(root: Path, diff: Path) -> list[str]:
    packages = changed_packages(root, diff)
    if not packages:
        return []
    datasets = {path.parent.name for path in packages}
    if not datasets <= DATASETS:
        return []
    return [f"--ignore=tests/test_{name}.py" for name, owners in INTEGRATIONS.items()
            if datasets.isdisjoint(owners)]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.stdout.buffer.write(capture(Path.cwd()))
    elif len(sys.argv) == 3 and sys.argv[1] == "--regression-args":
        for arg in regression_args(Path.cwd(), Path(sys.argv[2])):
            print(arg)
    else:
        raise SystemExit("Usage: ci_submission_scope.py [--regression-args DIFF]")
