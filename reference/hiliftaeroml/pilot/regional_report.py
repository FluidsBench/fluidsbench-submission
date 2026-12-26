"""Versioned geometric diagnostics, sharing the original zero-weight reductions."""

from __future__ import annotations

from pathlib import Path

from . import coordinate_regions, regions
from .contracts import ContractError
from .coordinate_regions import DEFINITION_ID
from .jsonio import canonical_json_bytes, sha256_bytes

VOLUME_NAMES = (
    "tight_airframe_envelope",
    "aft_airframe_wake_envelope",
    "surrounding_flow_envelope",
    "farfield_and_remaining",
)


def definition_digest() -> str:
    # Hash both the new coordinate rule and the shared regional reductions.
    files = (coordinate_regions.__file__, regions.__file__)
    pins = {Path(f).name: sha256_bytes(Path(f).read_bytes().replace(b"\r\n", b"\n")) for f in files}
    return sha256_bytes(canonical_json_bytes({"code": pins, "volume_names": VOLUME_NAMES}))


def aggregate_regions(cases: list[dict], scope: str) -> dict | None:
    definitions = {case.get("regional_definition_id") for case in cases}
    result = regions.aggregate_regions(cases, scope)
    if not definitions or definitions == {None}:
        return result
    if definitions != {DEFINITION_ID} or result is None:
        raise ContractError("mixed or missing coordinate region evidence")
    result.update(
        schema="hlpw6-aiml-regional-aggregate-v2",
        definition_id=DEFINITION_ID,
        definition_sha256=definition_digest(),
    )
    for name, rows in result["fields"].items():
        if name.startswith("volume_"):
            for row, label in zip(rows, VOLUME_NAMES, strict=True):
                row["region_id"] = label
    return result


def validate_regional_report(report: dict, cases: list[dict], scope: str) -> None:
    # Validate every nonnegative regional sum against its whole-domain counterpart
    # before accepting the new labels. Never allow a v1/v2 label substitution.
    if not any("regional_definition_id" in c for c in cases):
        regions.validate_regional_report(report, cases, scope)
        return
    legacy = regions.aggregate_regions(cases, scope)
    if legacy is None:
        raise ContractError("missing regional statistics")
    regions.validate_regional_report(legacy, cases, scope)
    if report != aggregate_regions(cases, scope):
        raise ContractError("coordinate region report differs from the evaluation evidence")
