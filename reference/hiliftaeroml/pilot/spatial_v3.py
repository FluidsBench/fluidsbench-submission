"""Closed pilot spatial evidence, not a release or an inference verifier.

The mapper measures coverage *after* mapping. It does not measure model inputs,
queries per pass, training sizes or pre-mapping output sizes. Only expand a
fixed declaration or a supported one-to-one comparison; require separate
measurements for other variable sizes. The caller checks the participant,
release pins and field metrics and can regenerate both documents for replay.
"""

from __future__ import annotations

import math
from copy import deepcopy
from statistics import median

from jsonschema import Draft202012Validator

from scripts import assemble_hiliftaeroml_schema_v3_candidate as candidate

from .. import pilot_method
from ..closed_fields import _coverage
from .audit import check_entry
from .contracts import ContractError, case_identities, scope_domains
from .jsonio import canonical_json_bytes, sha256_bytes


def _method(spatial: dict, surface_only: bool) -> dict:
    errors = pilot_method._schema_errors(
        "spatial_discretization", spatial, "discretization", {"training", "inference", "notes"},
        surface_only=surface_only,
    )
    errors.extend(pilot_method._evidence_errors(spatial, "spatial_discretization"))
    if not errors:
        errors = pilot_method._discretization_errors(spatial, surface_only=surface_only)
    if errors:
        raise ContractError("; ".join(errors))

    result = deepcopy(spatial)
    if surface_only:
        # The scoped form allows omission; the unmodified v3 schema spells
        # non-use explicitly. Never overwrite a declaration or add volume data.
        result["training"].setdefault("volume_input", {"used": False})
        result["training"].setdefault("volume_supervision", {"used": False})
        result["inference"].setdefault("volume_input", {"used": False})
    inference = candidate._prepare_inference_discretization(result["inference"])
    for mapping in inference["mappings"]:
        support = mapping["support_id"]
        if mapping["extrapolation_policy"] != "forbidden":
            raise ContractError(f"{support}: official supports forbid extrapolation")
        if support == candidate.SCALAR_SUPPORT_ID and mapping["method"]["kind"] != "reference_rule":
            raise ContractError("aerodynamic coefficients require a surface integration reference_rule")
    result["inference"] = inference
    return result


def _supports(entry: dict, rows: list[dict]) -> list[dict]:
    ids = entry["test_case_ids"]
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ContractError("expected one spatial evidence row per official case")
    domains = scope_domains(entry["prediction_scope"])
    native = case_identities("native")
    cases = []
    for cid, row in zip(ids, rows, strict=True):
        if not isinstance(row, dict) or row.get("case_id") != cid:
            raise ContractError(f"expected case {cid} in official order")
        expected = {
            candidate.INFERENCE_OUTPUT_SUPPORT_IDS[domain]: native[cid][domain]["expected_count"]
            for domain in domains
        }
        if any(type(n) is not int or n <= 0 for n in expected.values()):
            raise ContractError(f"{cid}: invalid official point count")
        expected[candidate.SCALAR_SUPPORT_ID] = 1
        supports = row.get("supports")
        if not isinstance(supports, list) or [s["support_id"] for s in supports] != list(expected):
            raise ContractError(f"{cid}: supports differ from scope or mapper order")
        for item in supports:
            sid = item["support_id"]
            try:
                _coverage(item, expected[sid])
            except ContractError as error:
                raise ContractError(f"{cid}/{sid}: {error}") from error
        cases.append({s["support_id"]: s for s in supports})
    return cases


def _check_summary(label: str, summary: dict, values: list) -> None:
    if summary["kind"] == "fixed":
        pairs = ((summary["value"], value) for value in values)
    else:
        pairs = ((summary["minimum"], min(values)), (summary["median"], median(values)),
                 (summary["maximum"], max(values)))
    if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in pairs):
        raise ContractError(f"{label} {summary['kind']} summary differs from case records")


def _representations(
    collection: str, rid: str, rep: dict, ids: list[str], native: list[int],
    evidence: dict, *, identity: bool,
) -> list[dict]:
    label = f"{collection}/{rid}"
    summary = rep["entity_counts"][0]["count"]
    comparison = rep["native_comparison"]
    reported = comparison["status"] == "reported"
    full = False
    if reported:
        native_summary = comparison["native_entity_counts"][0]["count"]
        _check_summary(f"{label} native_entity_counts", native_summary, native)
        fraction = comparison["fractions"][0]["fraction"]
        # The method checker enforces ordered bounds in [0, 1]. A minimum
        # of one therefore declares one-to-one counts for *every* case.
        minimum = fraction["value"] if fraction["kind"] == "fixed" else fraction["minimum"]
        full = (
            minimum == 1 and rep["domain"]["kind"] == "full_dataset_domain"
            and rep["sampling"]["kind"] == "none"
        )
    if identity and not full:
        raise ContractError(f"{label}: identity requires reported full, unsampled native point coverage")

    if rid in evidence:
        measured = evidence[rid]
        if not isinstance(measured, dict) or measured.keys() != set(ids):
            raise ContractError(f"{label}: case_counts must cover exactly the official cases")
        counts = [measured[cid] for cid in ids]
    elif summary["kind"] == "fixed":
        counts = [summary["value"]] * len(ids)
    elif identity or (collection == "inputs" and full):
        counts = native
    else:
        raise ContractError(f"{label}: supply explicit case_counts; scoring coverage is not a model count")
    if any(type(n) is not int or n < 1 for n in counts):
        raise ContractError(f"{label}: expected positive integer point counts")
    if identity and counts != native:
        raise ContractError(f"{label}: identity requires the official point count for every case")
    _check_summary(f"{label} entity_counts", summary, counts)
    if reported:
        ratios = [n / size for n, size in zip(counts, native, strict=True)]
        _check_summary(f"{label} native_fractions", fraction, ratios)

    records = []
    for i, count in enumerate(counts):
        item = {
            "id": rid, "entity_counts": [{"entity": "points", "count": count}], "domain": rep["domain"],
        }
        if reported:
            item["native_entity_counts"] = [{"entity": "points", "count": native[i]}]
            item["native_fractions"] = [{"entity": "points", "fraction": ratios[i]}]
        records.append(item)
    return records


def _case_inferences(inference: dict, ids: list[str], supports: list[dict], evidence: dict) -> list[dict]:
    if not isinstance(evidence, dict) or evidence.keys() - {"inputs", "direct_outputs"}:
        raise ContractError("case_counts must be keyed by inputs or direct_outputs")
    cases = [{"inputs": [], "direct_outputs": [], "mappings": []} for _ in ids]
    identities = {
        m["source_output_id"] for m in inference["mappings"] if m["method"]["kind"] == "identity"
    }
    representations = {
        "inputs": [
            (inference[name]["case_record_id"], inference[name], sid)
            for name, sid in candidate.INFERENCE_INPUT_SUPPORT_IDS.items() if inference[name]["used"]
        ],
        "direct_outputs": [
            (o["id"], o["representation"], candidate.INFERENCE_OUTPUT_SUPPORT_IDS[o["domain"]])
            for o in inference["direct_outputs"]
        ],
    }
    for collection, entries in representations.items():
        measured = evidence.get(collection, {})
        if not isinstance(measured, dict):
            raise ContractError(f"case_counts.{collection} must be keyed by representation ID")
        if measured.keys() - {rid for rid, _, _ in entries}:
            raise ContractError(f"case_counts.{collection} contains undeclared representations")
        for rid, rep, sid in entries:
            records = _representations(
                collection, rid, rep, ids, [s[sid]["support_count"] for s in supports], measured,
                identity=collection == "direct_outputs" and rid in identities,
            )
            for case, record in zip(cases, records, strict=True):
                case[collection].append(record)
    for case, by_support in zip(cases, supports, strict=True):
        for mapping in inference["mappings"]:
            item = by_support[mapping["support_id"]]
            case["mappings"].append({
                "support_id": item["support_id"], "source_output_id": mapping["source_output_id"],
                "support_count": item["support_count"], "scored_count": item["scored_count"],
                "unmapped_count": item["unmapped_count"], "extrapolated_count": item["extrapolated_count"],
                "final_coverage_fraction": item["coverage_fraction"],
            })
    return cases


def spatial_documents(
    entry: dict, spatial: dict, rows: list[dict], support: dict, *, case_counts: dict | None = None,
) -> tuple[dict, bytes]:
    """Return the v3 summary and exact LF-terminated case manifest bytes.

    Pass the contact-free declaration, method's spatial section, ordered SI
    map_fields rows and verified support binding. Optional private measurements
    are keyed by collection, representation ID and case ID, e.g.
    ``case_counts={"direct_outputs": {output_id: {case_id: point_count, ...}}}``.
    Use ``inputs`` with the effective case_record_id for variable model inputs.
    Measurements must cover the whole split for each supplied representation.
    They are not extra fields in method.json or in the mapped metric rows.
    """
    try:
        check_entry(entry)
        ids = entry["test_case_ids"]
        method = _method(spatial, entry["prediction_scope"] == "surface_only")
        cases = _case_inferences(
            method["inference"], ids, _supports(entry, rows), {} if case_counts is None else case_counts,
        )
        identity = {
            "schema_version": "1.0", "submission_id": entry["submission_id"],
            "dataset_id": "hiliftaeroml", "split_id": entry["split_id"],
        }
        schema = candidate.load_json(candidate.SCHEMA_ROOT / "v3/discretization-case.schema.json")
        validator = Draft202012Validator(schema)
        lines = []
        for cid, inference in zip(ids, cases, strict=True):
            record = {"$schema": schema["$id"], **identity, "case_id": cid, "inference": inference}
            error = next(validator.iter_errors(record), None)
            if error:
                raise ContractError(f"{cid} {error.json_path}: {error.message}")
            lines.append(canonical_json_bytes(record))
        payload = b"".join(lines)
        summary = {
            "$schema": "https://fluidsbench.org/schemas/v3/discretization.schema.json",
            **identity, **method,
            "scoring_support_release_id": support["release_id"],
            "scoring_support_manifest_sha256": support["manifest_sha256"],
            "case_manifest": {
                "format": "jsonl", "file": "discretization/cases.jsonl",
                "sha256": sha256_bytes(payload), "case_count": len(ids),
            },
        }
        candidate._require_schema(summary, "v3/discretization.schema.json", "discretization.json")
        return summary, payload
    except ContractError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"invalid spatial evidence: {exc}") from exc
