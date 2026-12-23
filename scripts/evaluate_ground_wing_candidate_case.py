#!/usr/bin/env python3
"""Evaluate one Ground-Wing case: native fields, forces and frozen profiles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.ground_wing import contract  # noqa: E402
from reference.ground_wing.evaluator import SCOPES, evaluate_case  # noqa: E402
from scripts.score_ground_wing_candidate_dataset import write_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--support-root", required=True, type=Path)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument("--surface-manifest", required=True, type=Path)
    parser.add_argument("--volume-manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        identity = contract.load_source_identity()
        case = identity.case(args.case_id)
        result = evaluate_case(
            args.case_id,
            dataset_root=args.dataset_root.expanduser().resolve(),
            support_root=args.support_root.expanduser().resolve(),
            surface_manifest=args.surface_manifest,
            volume_manifest=args.volume_manifest,
            scope=args.scope,
            support_sha256=case.support_sha256,
        )
        write_atomic(args.output.expanduser().resolve(), result)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
