#!/usr/bin/env python3
"""Reduce Ground-Wing case evidence for one closed candidate split."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.ground_wing import contract  # noqa: E402
from reference.ground_wing.dataset_scorer import score_split  # noqa: E402
from reference.ground_wing.evaluator import SCOPES  # noqa: E402


def write_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--case-evidence-directory", type=Path, required=True)
    parser.add_argument("--scope", choices=SCOPES, default="surface_and_volume")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission-specification", type=Path, default=contract.SPECIFICATION_PATH)
    args = parser.parse_args()
    try:
        result = score_split(
            split_id=args.split_id,
            case_evidence_directory=args.case_evidence_directory,
            scope=args.scope,
            specification_path=args.submission_specification,
        )
        write_atomic(args.output.expanduser().resolve(), result)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
