from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .archive import deterministic_zip, verify_manifest
from .contracts import (
    EVALUATOR_VERSION,
    ContractError,
    case_identities,
    case_set_sha256,
    contract_identity,
    dataset_identity,
    require_native_release,
    scope_domains,
)
from .entry import split_record, validate_entry
from .jsonio import canonical_json_bytes, read_json, read_json_bytes, sha256_bytes, sha256_file
from .metrics import aggregate_cases, validate_case_metrics
from .profiles import score_profile_payload, validate_profile_payload
from .rebuilt_profiles import RebuiltProfiles
from .scores import calculate_scores, finite

PackageError = ContractError

_RELEASE_DOCUMENTS = ("evaluation.json", "regional-diagnostics.json")
_DIRECT_EVIDENCE = {"native_surface_geometry_sha256", "native_surface_sidecars", "native_volume_sidecars"}


def _is_sha256_pin(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _check_pins(pins: Any, keys: set[str], label: str) -> None:
    if not isinstance(pins, dict) or pins.keys() != keys or not all(
        _is_sha256_pin(value) for value in pins.values()
    ):
        raise ContractError(f"{label} must pin exactly the expected SHA-256 set")


def verified_entry_support(
    release: dict[str, Any], entry: dict[str, Any], support_identity: str | None
) -> dict[str, Any]:
    """Resolve the selected support for an entry, independently of release activation."""
    records = release.get("support_index_sha256_map")
    if not isinstance(records, dict):
        raise ContractError("native support release index-SHA map is malformed")
    if not isinstance(support_identity, str) or not support_identity.strip():
        raise ContractError("a support identity is required for this release")
    pins = records.get(support_identity)
    if not isinstance(pins, dict) or pins.get("support_identity", support_identity) != support_identity:
        raise ContractError("support identity is not pinned by the release")
    ids = entry.get("test_case_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(cid, str) and cid for cid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ContractError("entry must identify distinct test cases")
    scope_domains(entry.get("prediction_scope"))
    if (
        not entry.get("split_id")
        or pins.get("split_id") != entry["split_id"]
        or pins.get("prediction_scope") != entry["prediction_scope"]
        or pins.get("case_set_sha256") != case_set_sha256(ids)
    ):
        raise ContractError("support identity differs from entry split, scope or ordered cases")
    for key in ("index_sha256", "recipe_sha256", "truth_bundle_manifest_sha256"):
        if not _is_sha256_pin(pins.get(key)):
            raise ContractError(f"release support requires a SHA-256 pin for {key}")
    _check_pins(pins.get("disclosure_sha256_by_case"), set(ids), "case disclosures")
    return pins


def _evaluator_identity() -> dict[str, str]:
    return {"version": EVALUATOR_VERSION, "contract_sha256": contract_identity()}


def _verified_evaluation(
    archive: zipfile.ZipFile, release: dict[str, Any], entry: dict[str, Any], rebuilt_sha256: str
) -> dict[str, Any]:
    names = archive.namelist()
    for name in _RELEASE_DOCUMENTS:
        if name not in names:
            raise ContractError(f"release-bound packages require {name}")
    evaluation = read_json_bytes(archive.read("evaluation.json"))
    pins = verified_entry_support(release, entry, evaluation.get("support_identity"))
    if not _is_sha256_pin(rebuilt_sha256) or rebuilt_sha256 != release.get(
        "profile_support_manifest_sha256"
    ):
        raise ContractError("rebuilt profile manifest differs from the release")
    scope = entry["prediction_scope"]
    expected = {
        "support_index_sha256": pins["index_sha256"],
        "explicit_recipe_sha256": pins["recipe_sha256"],
        "truth_bundle_manifest_sha256": pins["truth_bundle_manifest_sha256"],
        "declared_scope": scope,
        "entry_sha256": sha256_bytes(canonical_json_bytes(entry)),
        "evaluator_identity": _evaluator_identity(),
        "profile_support_manifest_sha256": rebuilt_sha256,
    }
    for key, value in expected.items():
        if evaluation.get(key) != value:
            raise ContractError(f"evaluation.json {key} differs from the entry or release")
    if evaluation.get("demonstration") is not False:
        raise ContractError("evaluation.json must declare a non-demonstration run")
    if not isinstance(evaluation.get("environment_identity"), dict):
        raise ContractError("evaluation.json requires an environment identity object")
    policy = evaluation.get("precision_policy")
    if not isinstance(policy, str) or not policy.strip():
        raise ContractError("evaluation.json requires a precision policy")
    manifests = {
        f"{cid}/{domain}" for cid in entry["test_case_ids"] for domain in scope_domains(scope)
    }
    _check_pins(evaluation.get("prediction_manifests"), manifests, "prediction manifests")
    return pins


def _validate_recipe_disclosure(
    case: dict[str, Any], pins: dict[str, Any] | None = None
) -> None:
    """Fail-closed validation of explicit-recipe disclosure in case evidence.

    Present only when an explicit recipe was used; legacy evidence carries neither key and is
    unaffected. When present, both blocks must appear together, carry their SHA-256 pins, and
    record scientific_approval_claimed: false (disclosure records are required, never
    optional, whenever an explicit recipe was used).
    """
    recipe = case.get("reference_recipe")
    override = case.get("csv_uRef_override")
    if pins is None and "reference_recipe" not in case and "csv_uRef_override" not in case:
        return
    if not isinstance(recipe, dict) or not isinstance(override, dict):
        raise ContractError("explicit-recipe disclosure blocks must appear together")
    if recipe.get("schema") != "hlpw6-explicit-reference-recipe-v1":
        raise ContractError("explicit-recipe disclosure has an unknown schema")
    if not _is_sha256_pin(recipe.get("recipe_sha256")):
        raise ContractError("explicit-recipe disclosure requires a recipe SHA-256 pin")
    if recipe.get("scientific_approval_claimed") is not False:
        raise ContractError(
            "explicit-recipe disclosure must record scientific_approval_claimed: false"
        )
    if override.get("scientific_approval_claimed") is not False:
        raise ContractError(
            "csv_uRef_override disclosure must record scientific_approval_claimed: false"
        )
    if not _is_sha256_pin(override.get("reference_csv_sha256")):
        raise ContractError("csv_uRef_override disclosure requires the reference CSV SHA-256 pin")
    if pins is not None:
        if recipe["recipe_sha256"] != pins["recipe_sha256"]:
            raise ContractError("case recipe differs from the release recipe")
        blocks = {"reference_recipe": recipe, "csv_uRef_override": override}
        expected = pins["disclosure_sha256_by_case"][case["case_id"]]
        if sha256_bytes(canonical_json_bytes(blocks)) != expected:
            raise ContractError("case disclosure differs from the release pin")


def _verified_profile_support(
    rebuilt: RebuiltProfiles, case: dict[str, Any], row: dict[str, Any], scope: str, *, direct: bool
) -> dict[str, Any]:
    # The row's payload hash is already verified against the ZIP. Its metadata is
    # checked against this support when score_profile_payload rescores the predictions.
    metadata = {key: row[key] for key in ("surface_cp", "volume_velocity")}
    if case.get("profile_sha256") != row["sha256"] or case.get("profile_metadata") != metadata:
        raise ContractError("case profile digest or metadata differs from the profile index")

    cid = case["case_id"]
    # Prepared predictions have no VTU sidecars. Direct runs must bind every
    # submitted domain to the same rebuilt artifact and original stencil sources.
    if not direct:
        return rebuilt.case(cid)[0]
    domains = scope_domains(scope)
    if ("native_volume_sidecars" in case) != ("volume" in domains):
        raise ContractError("native volume sidecars differ from the declared scope")
    for domain in domains:
        if not isinstance(case.get(f"native_{domain}_sidecars"), dict):
            raise ContractError(f"missing native {domain} sidecars")
    surface = case["native_surface_sidecars"]
    dual_area = case_identities("native")[cid]["surface"]["dual_area"]
    if surface.get("dual_area_sha256") != dual_area["payload_sha256"]:
        raise ContractError("native surface sidecars differ from the pinned support")
    sources = {
        "reference_csv": case["csv_uRef_override"]["reference_csv_sha256"],
        "cp_stencil_payload": surface.get("cp_payload_sha256"),
    }
    if "volume" in domains:
        sources["velocity_stencil_record"] = case["native_volume_sidecars"].get(
            "velocity_descriptor_sha256"
        )
    if not all(_is_sha256_pin(pin) for pin in sources.values()):
        raise ContractError("missing rebuilt profile source pins")
    support, digest = rebuilt.case(cid, expected_sources=sources)
    for domain in domains:
        if case[f"native_{domain}_sidecars"].get("compact_support_sha256") != digest:
            raise ContractError("native sidecars differ from the rebuilt profile digest")
    return support


@dataclass(frozen=True)
class VerifiedPackage:
    path: Path
    package_sha256: str
    size_bytes: int
    entry_count: int
    result: dict[str, Any]
    profile_index: dict[str, Any]


def _same_numbers(left: dict[str, Any], right: dict[str, Any], label: str) -> None:
    if left.keys() != right.keys():
        raise ContractError(f"{label} metric keys differ")
    for key, expected in right.items():
        if expected is None:
            if left[key] is not None:
                raise ContractError(f"{label}.{key} must be unavailable")
        elif not math.isclose(finite(left[key], key), expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ContractError(f"{label}.{key} differs from the retained case evidence")


def verify_package(
    path: Path | str, *, allow_demonstration: bool = False, rebuilt: RebuiltProfiles | None = None
) -> VerifiedPackage:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ContractError("package must be a regular ZIP file")
    try:
        with zipfile.ZipFile(source) as archive:
            members = verify_manifest(archive)
            required = {
                "entry.json",
                "result.json",
                "metrics/cases.json",
                "profiles/index.json",
                "package-manifest.json",
            }
            if not required <= members.keys():
                raise ContractError("package is missing required documents")
            entry = validate_entry(read_json_bytes(archive.read("entry.json")))
            result = read_json_bytes(archive.read("result.json"))
            if result.get("schema") != "hlpw6-aiml-result-v1" or result.get("schema_version") != 1:
                raise ContractError("package is not an HLPW6 evaluator result")
            if result.get("status") != "complete":
                raise ContractError("only complete split results may be submitted")
            if result.get("evaluation_kind") not in {"native_predictions", "demonstration"}:
                raise ContractError("unknown evaluation kind")
            if result["evaluation_kind"] == "demonstration" and not allow_demonstration:
                raise ContractError("demonstration packages are not workshop submissions")
            pins = None
            if result["evaluation_kind"] == "native_predictions":
                release = require_native_release()
                if (
                    rebuilt is None
                    or result.get("profile_support_manifest_sha256") != rebuilt.manifest_sha256
                ):
                    raise ContractError(
                        "native package requires the matching rebuilt profile scoring support"
                    )
                if "support_index_sha256_map" in release:
                    required.update(_RELEASE_DOCUMENTS)
                    pins = _verified_evaluation(archive, release, entry, rebuilt.manifest_sha256)
            if result.get("dataset") != dataset_identity():
                raise ContractError("dataset identity differs from the pinned HiLiftAeroML release")
            if result.get("evaluator") != _evaluator_identity():
                raise ContractError("evaluator or scientific contract identity differs")
            if result.get("submission") != entry or result.get("split") != split_record(entry):
                raise ContractError("result and entry split or participant declarations differ")
            scope = entry["prediction_scope"]
            if result.get("prediction_scope") != scope:
                raise ContractError("result and entry prediction scopes differ")
            evidence = read_json_bytes(archive.read("metrics/cases.json"))
            cases = evidence["cases"]
            if (
                evidence.get("schema") != "hlpw6-aiml-case-metrics-v1"
                or [case["case_id"] for case in cases] != entry["test_case_ids"]
            ):
                raise ContractError("case evidence must cover the exact ordered test split")
            disclosure_present = []
            for case in cases:
                validate_case_metrics(case, scope)
                if result["evaluation_kind"] == "native_predictions":
                    _validate_recipe_disclosure(case, pins)
                    if case.get("regional_definition_id") != release.get("regional_definition_id"):
                        raise ContractError("regional definition differs from the scoring release")
                    disclosure_present.append("reference_recipe" in case)
                    expected = case_identities("native")[case["case_id"]]
                    for domain, coverage in case["coverage"].items():
                        if coverage["expected_count"] != expected[domain]["expected_count"]:
                            raise ContractError(
                                "case point count differs from the pinned native support"
                            )
            if any(disclosure_present) and not all(disclosure_present):
                raise ContractError(
                    "explicit-recipe disclosure must be present for every case or none"
                )
            recomputed = calculate_scores(aggregate_cases(cases, scope), scope)
            _same_numbers(result["metric_values"], recomputed["metric_values"], "aggregate")
            _same_numbers(result["component_scores"], recomputed["component_scores"], "components")
            if (
                result["component_availability"] != recomputed["component_availability"]
                or result["scoring"] != recomputed["scoring"]
            ):
                raise ContractError("score availability or fixed weights differ")
            index = read_json_bytes(archive.read("profiles/index.json"))
            if (
                index.get("schema") != "hlpw6-aiml-profile-index-v1"
                or index.get("prediction_scope") != scope
            ):
                raise ContractError("profile index identity differs")
            rows = index.get("cases", [])
            if [row["case_id"] for row in rows] != entry["test_case_ids"]:
                raise ContractError("profile coverage differs from the exact ordered test split")
            allowed = set(required)
            hashes = {
                row["path"]: row["sha256"]
                for row in read_json_bytes(archive.read("package-manifest.json"))["files"]
            }
            # A support index uses one provider for the entire entry. Do not let a
            # single case drop its sidecars and silently fall back to prepared support.
            direct = pins is not None and (
                pins.get("provider") == "direct_vtu"
                or any(_DIRECT_EVIDENCE.intersection(case) for case in cases)
            )
            for row, case in zip(rows, cases, strict=True):
                expected_path = f"profiles/cases/{row['case_id']}.npz"
                if row["path"] != expected_path or expected_path not in members:
                    raise ContractError("profile artifact has an unexpected package location")
                if row["sha256"] != hashes[expected_path]:
                    raise ContractError("profile index and package manifest hashes differ")
                arrays = validate_profile_payload(archive.read(expected_path), row, scope)
                if result["evaluation_kind"] == "native_predictions" and rebuilt is not None:
                    if pins is not None:
                        support = _verified_profile_support(rebuilt, case, row, scope, direct=direct)
                    else:
                        support, _ = rebuilt.case(row["case_id"])
                    scores = score_profile_payload(arrays, row, support, scope)
                    _same_numbers(
                        {key: case["metric_values"][key] for key in scores}, scores, row["case_id"]
                    )
                allowed.add(expected_path)
            if result.get("has_regional_diagnostics") is not (
                "regional-diagnostics.json" in members
            ):
                raise ContractError("regional availability differs from package contents")
            if "regional-diagnostics.json" in members:
                from .regional_report import validate_regional_report

                regional = read_json_bytes(archive.read("regional-diagnostics.json"))
                validate_regional_report(regional, cases, scope)
                allowed.add("regional-diagnostics.json")
            if set(members) != allowed:
                raise ContractError(
                    "package contains undeclared files or raw prediction/support data"
                )
            return VerifiedPackage(
                source, sha256_file(source), source.stat().st_size, len(members), result, index
            )
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        zipfile.BadZipFile,
        RuntimeError,
        OSError,
    ) as error:
        raise ContractError(f"invalid HLPW6 package: {error}") from error


def package_result(
    root: Path | str, output: Path | str, *, allow_demonstration: bool = False,
    rebuilt: RebuiltProfiles | None = None,
) -> dict[str, Any]:
    root, output = Path(root), Path(output)
    index = read_json(root / "profiles/index.json")
    paths = [
        "entry.json",
        "result.json",
        "metrics/cases.json",
        "profiles/index.json",
        *[row["path"] for row in index["cases"]],
    ]
    if (
        read_json(root / "result.json").get("evaluation_kind") == "native_predictions"
        and "support_index_sha256_map" in require_native_release()
    ):
        paths.extend(_RELEASE_DOCUMENTS)
    elif (root / "regional-diagnostics.json").is_file():
        paths.append("regional-diagnostics.json")
    receipt = deterministic_zip(root, output, paths)
    try:
        verify_package(output, allow_demonstration=allow_demonstration, rebuilt=rebuilt)
    except BaseException:
        output.unlink(missing_ok=True)
        output.with_suffix(output.suffix + ".sha256").unlink(missing_ok=True)
        raise
    return receipt


def result_document(
    entry: dict[str, Any],
    cases: list[dict[str, Any]],
    *,
    evaluation_kind: str = "native_predictions",
) -> dict[str, Any]:
    validate_entry(entry)
    if [case["case_id"] for case in cases] != entry["test_case_ids"]:
        raise ContractError("cannot aggregate a partial or reordered split")
    scope = entry["prediction_scope"]
    for case in cases:
        validate_case_metrics(case, scope)
    return {
        "schema": "hlpw6-aiml-result-v1",
        "schema_version": 1,
        "status": "complete",
        "evaluation_kind": evaluation_kind,
        "dataset": dataset_identity(),
        "evaluator": _evaluator_identity(),
        "submission": entry,
        "split": split_record(entry),
        "prediction_scope": scope,
        **calculate_scores(aggregate_cases(cases, scope), scope),
    }
