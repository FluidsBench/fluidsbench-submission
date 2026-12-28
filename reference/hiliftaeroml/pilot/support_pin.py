"""Pinned public distribution for FluidsBench closed pilot scoring."""

from pathlib import Path

from .contracts import ContractError, contract_root, official_splits
from .jsonio import read_json, sha256_file
from .rebuilt_profiles import RebuiltProfiles

DEFAULT_SOURCE = (
    "https://github.com/FluidsBench/fluidsbench-submission/releases/download/"
    "hiliftaeroml-compact-profiles-v3"
)
DISTRIBUTION_SHA256 = "a85708e5e388b5fe2ee19797408a4673888cf805e283e0f47435b53fdd659ba6"
PROFILE_SHA256 = "69b83bb89506d88ca18cb002f57bb9e48d087e61c267c6885b83840e567ca1d9"
SUPPORT_SHA256 = "23145a15fa1c8c63d568b1b2b8f69f55859dfc001867127efcb23735520c31f3"


class ParticipantProfiles(RebuiltProfiles):
    """Verify the compact-v3 manifest before reading per-case support."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if (
            root.is_symlink()
            or manifest_path.is_symlink()
            or not manifest_path.is_file()
            or sha256_file(manifest_path) != PROFILE_SHA256
        ):
            raise ContractError("incorrect participant profile manifest")
        self.manifest_sha256 = PROFILE_SHA256
        manifest = read_json(manifest_path)
        binding = read_json(contract_root() / "fluidsbench-profile-binding.json")
        if (
            binding.get("manifest_sha256") != self.manifest_sha256
            or binding.get("distribution_sha256") != DISTRIBUTION_SHA256
            or any(
                binding.get(key) != manifest[key]
                for key in ("release_id", "recipe_sha256", "case_count", "case_set_count")
            )
        ):
            raise ContractError("participant profiles differ from the v3 contract binding")
        index = read_json(self._artifact(manifest["index"], "index.json"))
        self.records = index["case_records"]
        splits = official_splits().values()
        sets = {tuple(s["case_ids"]) for s in splits}
        ids = sorted({cid for cases in sets for cid in cases})
        if (
            manifest["release_id"] != "hlpw6-compact-profiles-v3"
            or manifest["case_count"] != len(ids)
            or manifest["case_set_count"] != len(sets)
            or sorted(self.records) != ids
            or index["case_ids"] != ids
            or {tuple(s["case_ids"]) for s in index["case_sets"]} != sets
        ):
            raise ContractError("participant profile index differs from official splits")


def open_profiles(root: Path) -> ParticipantProfiles:
    """Only the audited v3 format is eligible under the participant contract."""
    return ParticipantProfiles(root)
