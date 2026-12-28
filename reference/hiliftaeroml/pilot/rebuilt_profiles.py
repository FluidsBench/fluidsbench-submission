from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .archive import safe_relative_path
from .contracts import ContractError, contract_root, official_splits
from .jsonio import read_json, sha256_file
from ..compact_profiles import compact_case_metadata, load_compact_support_npz


class RebuiltProfiles:
    """Legacy compact-v2 reader and shared per-case profile checks."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        binding = read_json(contract_root() / "fluidsbench-profile-binding.json")
        path = self.root / "manifest.json"
        if path.is_symlink() or not path.is_file() or sha256_file(path) != binding["manifest_sha256"]:
            raise ContractError("rebuilt profile manifest differs from the pinned FluidsBench release")
        manifest = read_json(path)
        if (
            manifest["release_id"] != binding["release_id"]
            or manifest["source_profile_truth_manifest_sha256"] != binding["profile_truth_manifest_sha256"]
            or manifest["case_count"] != binding["case_count"]
            or manifest["case_set_count"] != binding["case_set_count"]
        ):
            raise ContractError("rebuilt profile release identity differs")
        self.manifest_sha256 = binding["manifest_sha256"]
        index = read_json(self._artifact(manifest["index"], "index.json"))
        self.records = index["case_records"]
        splits = official_splits()
        expected_cases = {case for split in splits.values() for case in split["case_ids"]}
        expected_sets = {tuple(split["case_ids"]) for split in splits.values()}
        actual_sets = {tuple(record["case_ids"]) for record in index["case_sets"]}
        if (
            set(self.records) != expected_cases
            or len(index["case_ids"]) != len(expected_cases)
            or set(index["case_ids"]) != expected_cases
            or actual_sets != expected_sets
        ):
            raise ContractError("rebuilt profile support does not cover the pinned workshop splits")

    def _artifact(self, descriptor: dict[str, Any], expected: str) -> Path:
        relative = safe_relative_path(descriptor["file"])
        path = self.root / relative
        if (
            relative != expected
            or path.is_symlink()
            or path.resolve() != path
            or not path.is_file()
            or path.stat().st_size != descriptor["byte_size"]
            or sha256_file(path) != descriptor["sha256"]
        ):
            raise ContractError(f"missing, unsafe or modified rebuilt profile artifact: {expected}")
        return path

    def case(
        self, case_id: str, *, expected_sources: Mapping[str, str] | None = None
    ) -> tuple[dict[str, np.ndarray], str]:
        record = read_json(self._artifact(self.records[case_id], f"cases/{case_id}.json"))
        if record["case_id"] != case_id:
            raise ContractError("rebuilt profile case record identity differs")
        if expected_sources is not None:
            actual = record.get("source_artifact_sha256")
            if not isinstance(actual, dict) or any(
                actual.get(k) != v for k, v in expected_sources.items()
            ):
                raise ContractError("rebuilt compact profile source artifact pins differ")
        path = self._artifact(record["support"], f"artifacts/{case_id}/compact-profile-support.npz")
        support, digest = load_compact_support_npz(path)
        metadata = compact_case_metadata(support)
        if digest != record["support"]["sha256"] or any(
            record[domain] != metadata[domain] for domain in ("surface_cp", "volume_velocity")
        ):
            raise ContractError("rebuilt profile record and extracted support differ")
        return support, digest
