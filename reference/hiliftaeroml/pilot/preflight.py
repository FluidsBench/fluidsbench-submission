"""Validate participant inputs without activating scoring or reading model outputs."""

from pathlib import Path

from .contracts import ContractError, case_identities, scope_domains
from .coordinate_regions import DEFINITION_ID
from .evaluation import _entry_inputs
from .jsonio import read_json, sha256_file
from .native_manifest import bind_native_case
from .support_pin import PROFILE_SHA256, SUPPORT_SHA256, ParticipantProfiles


def check_support(root: Path, entry: dict, case_id: str | None = None) -> dict:
    path = root / "support-candidate.json"
    if path.is_symlink() or sha256_file(path) != SUPPORT_SHA256:
        raise ContractError("support candidate manifest checksum differs")
    document = read_json(path)
    if (
        document.get("status") != "candidate"
        or document.get("profile_support_manifest_sha256") != PROFILE_SHA256
        or document.get("regional_definition_id") != DEFINITION_ID
    ):
        raise ContractError("unexpected support candidate")
    scope = entry["prediction_scope"]
    identity = f"{entry['split_id']}--{scope}"
    _, _, recipe, inputs = _entry_inputs(entry, root, document, identity, None, only_case=case_id)
    profiles = ParticipantProfiles(root / "profiles")
    domains = scope_domains(scope)
    for cid, source in inputs.items():
        case = read_json(root / "cases" / cid / "case.json")
        if case.get("regional_definition_id") != DEFINITION_ID:
            raise ContractError("incorrect region definition")
        bound = bind_native_case(
            source, cid, domains, case["reference"], tc4_case=case_identities("native")[cid],
            explicit_recipe=recipe,
        )
        pins = {"reference_csv": bound.reference_csv_sha256, "cp_stencil_payload": bound.cp_payload.sha256}
        if "volume" in domains:
            pins["velocity_stencil_record"] = bound.volume_velocity.descriptor_sha256
        support, digest = profiles.case(cid, expected_sources=pins)
        if digest != bound.compact_support_sha256 or digest != case["profiles"]["sha256"]:
            raise ContractError("compact profile binding differs")
        bound.cp_payload.compose(support)
        bound.dual_area.load(max_read_rows=250_000)
        if "volume" in domains:
            bound.volume_velocity.compose(support, bound.sources["volume"].excluded_raw_ids)
        for native in bound.sources.values():
            if native.path.stat().st_size != native.size_bytes or sha256_file(native.path) != native.content_sha256:
                raise ContractError(f"native VTU size or checksum differs: {native.path.name}")
    return {"cases_checked": len(inputs), "support_identity": identity, "status": "inputs_verified"}
