#!/usr/bin/env python3
"""Print the temporary profiles directory needed by normal CI, or nothing.

This only prepares scoring inputs. The regular validators still enforce intake
and approval policy, including when HiLiftAeroML submissions are closed.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.hiliftaeroml.pilot import support_install
from reference.hiliftaeroml.pilot.contracts import ContractError, official_splits
from reference.hiliftaeroml.pilot.jsonio import read_json
from reference.hiliftaeroml.pilot.support_pin import DEFAULT_SOURCE

PROFILE_FORMAT = "fluidsbench-hiliftaeroml-native-profile-chunks-v3"


def required_splits(root: Path) -> list[str]:
    """Scan the whole checkout, including unchanged packages and PR additions."""
    submissions = root / "submissions"
    dataset = submissions / "hiliftaeroml"
    if submissions.is_symlink() or dataset.is_symlink():
        raise ContractError("expected real submission directories")
    if not dataset.exists():
        return []
    selected = set()
    for package in dataset.iterdir():
        if package.is_symlink():
            raise ContractError("unexpected link in HiLiftAeroML submissions")
        if not package.is_dir():
            continue
        path = package / "submission.json"
        if not path.is_symlink() and not path.exists():
            continue
        document = read_json(path)
        profile = document.get("profile_data")
        if not (
            document.get("dataset_id") == "hiliftaeroml"
            and document.get("schema_version") == "3.0"
            and isinstance(profile, dict)
            and profile.get("format") == PROFILE_FORMAT
        ):
            continue
        split = document.get("split_id")
        if not isinstance(split, str) or split not in official_splits():
            raise ContractError(f"unknown HiLiftAeroML split_id in {path}")
        selected.add(split)
    return sorted(selected)


def prepare_profiles(
    root: Path, runner_temp: Path | None, *, mirror: Path | None = None, offline: bool = False
) -> Path | None:
    root = root.resolve(strict=True)
    splits = required_splits(root)
    if not splits:
        return None
    if offline and mirror is None:
        raise ContractError("offline preparation requires --mirror PATH")
    if mirror is not None:
        mirror = mirror.resolve(strict=True)
        if not mirror.is_dir():
            raise ContractError("--mirror must be a local distribution directory")

    temp = (runner_temp or Path(tempfile.gettempdir())).resolve(strict=True)
    if any(temp.is_relative_to(p) for p in (ROOT, root, mirror) if p is not None):
        raise ContractError("runner temp must be outside the repository and mirror")
    if "\n" in str(temp) or "\r" in str(temp):
        raise ContractError("invalid runner temp path")
    work = Path(tempfile.mkdtemp(prefix="fluidsbench-hilift-", dir=temp))
    profiles = work / "profiles"
    installed = set()
    for split in splits:
        ids = official_splits()[split]["case_ids"]
        missing = [case for case in ids if case not in installed]
        if not missing:
            continue
        # The profile release is common to both scopes. Never use package
        # metadata to choose a view, download source, or case inventory.
        entry = {
            "split_id": split,
            "prediction_scope": "surface_and_volume",
            "test_case_ids": ids,
        }
        # metadata.zip includes split-specific files with colliding names.
        # Carry only the verified profiles tree between isolated split views.
        with tempfile.TemporaryDirectory(dir=work) as stage:
            view = Path(stage)
            if profiles.exists():
                profiles.rename(view / "profiles")
            support_install.fetch_support(
                entry,
                view,
                data=None,
                source=mirror if mirror is not None else DEFAULT_SOURCE,
                offline=offline or mirror is not None,
                cases=missing,
                profiles_only=True,
            )
            (view / "profiles").rename(profiles)
        installed.update(missing)
    return profiles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to scan")
    parser.add_argument("--runner-temp", type=Path, default=os.environ.get("RUNNER_TEMP"))
    parser.add_argument("--mirror", type=Path, help="local copy of the pinned distribution")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    try:
        profiles = prepare_profiles(
            args.root, args.runner_temp, mirror=args.mirror, offline=args.offline
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if profiles is not None:
        print(profiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
