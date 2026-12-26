"""In-memory spatial contract checks only; no predictions or publishable results."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from statistics import median

import pytest
from jsonschema import Draft202012Validator

from reference.hiliftaeroml.pilot.contracts import (
    ContractError, case_identities, dataset_root, official_splits, scope_domains,
)
from reference.hiliftaeroml.pilot.jsonio import canonical_json_bytes, read_json
from reference.hiliftaeroml.pilot.spatial_v3 import spatial_documents
from reference.hiliftaeroml.pilot_fields import _support
from scripts import assemble_hiliftaeroml_schema_v3_candidate as candidate


def _summary(values):
    return {"kind": "per_case", "minimum": min(values), "median": median(values), "maximum": max(values)}


def _representation(sizes):
    return {
        "used": True, "representation": "native points",
        "entity_counts": [{"entity": "points", "count": _summary(sizes)}],
        "native_comparison": {
            "status": "reported",
            "native_entity_counts": [{"entity": "points", "count": _summary(sizes)}],
            "fractions": [{"entity": "points", "fraction": {"kind": "fixed", "value": 1}}],
        },
        "sampling": {"kind": "none"}, "domain": {"kind": "full_dataset_domain"},
        "connectivity": "none",
    }


def _mapping(sid, source, method):
    return {
        "support_id": sid, "source_output_id": source, "method": method,
        "implementation": "contract test only", "extrapolation_policy": "forbidden",
        "unmapped_fraction": 0, "extrapolated_fraction": 0, "final_coverage_fraction": 1,
    }


def _fixture(scope="surface_only"):
    # Only the coverage section of map_fields rows is used. No field scores,
    # inference run, training, or checkpoint metadata are manufactured here.
    split = "single_aoa_4"
    ids = official_splits()[split]["case_ids"]
    entry = {"submission_id": "spatial-test-v1", "split_id": split, "test_case_ids": ids,
             "prediction_scope": scope}
    binding = read_json(dataset_root() / "submission-spec.json")["scoring_support"]["candidate_manifest"]
    support = {key: binding[key] for key in ("release_id", "manifest_sha256")}
    rows = [{"case_id": cid, "supports": []} for cid in ids]
    training = {}
    inference = {"geometry_dependency": "native_cfd_mesh", "direct_outputs": [], "mappings": []}
    native = case_identities("native")
    for domain in scope_domains(scope):
        counts = [native[cid][domain]["expected_count"] for cid in ids]
        for row, n in zip(rows, counts, strict=True):
            row["supports"].append(_support(domain, n, {}, {}))
        training[f"{domain}_input"] = {"used": False}
        training[f"{domain}_supervision"] = {"used": False}
        inference[f"{domain}_input"] = _representation(counts)
        output_id = f"{domain}-out"
        inference["direct_outputs"].insert(0, {
            "id": output_id, "domain": domain, "representation": _representation(counts),
            "queries_per_forward_pass": {"kind": "fixed", "value": 64},
        })
        inference["mappings"].append(_mapping(
            candidate.INFERENCE_OUTPUT_SUPPORT_IDS[domain], output_id, {"kind": "identity"},
        ))
    for row in rows:
        row["supports"].append(_support("scalar", 1, {}, {}))
    inference["mappings"].insert(0, _mapping(
        candidate.SCALAR_SUPPORT_ID, "surface-out",
        {"kind": "reference_rule", "rule_id": "test-integration", "rule_version": "test"},
    ))
    return entry, {"training": training, "inference": inference, "notes": "test only"}, rows, support


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_v3_schema_order_coverage_and_exact_bytes(scope):
    entry, spatial, rows, support = args = _fixture(scope)
    spatial["inference"]["surface_input"]["case_record_id"] = "custom-input"
    before = deepcopy(args)
    doc, payload = spatial_documents(*args)
    assert args == before
    assert spatial_documents(*args) == (doc, payload)
    assert doc["scoring_support_release_id"] == support["release_id"]
    assert doc["scoring_support_manifest_sha256"] == support["manifest_sha256"]
    assert doc["notes"] == spatial["notes"]
    assert doc["case_manifest"] == {
        "file": "discretization/cases.jsonl", "format": "jsonl",
        "case_count": len(rows), "sha256": sha256(payload).hexdigest(),
    }
    schemas = candidate.SCHEMA_ROOT / "v3"
    Draft202012Validator(read_json(schemas / "discretization.schema.json")).validate(doc)
    validate = Draft202012Validator(read_json(schemas / "discretization-case.schema.json")).validate
    records = [json.loads(line) for line in payload.splitlines()]
    assert payload == b"".join(canonical_json_bytes(record) for record in records)
    assert [record["case_id"] for record in records] == entry["test_case_ids"]
    if scope == "surface_only":
        assert doc["training"]["volume_input"] == doc["training"]["volume_supervision"] == {"used": False}
        assert doc["inference"]["volume_input"] == {"used": False}
    for row, record in zip(rows, records, strict=True):
        validate(record)
        for key in ("submission_id", "split_id", "dataset_id", "schema_version"):
            assert record[key] == doc[key]
        case = record["inference"]
        input_ids = ["custom-input"] + (["volume-native-input"] if scope == "surface_and_volume" else [])
        assert [item["id"] for item in case["inputs"]] == input_ids
        assert [item["id"] for item in case["direct_outputs"]] == [
            item["id"] for item in spatial["inference"]["direct_outputs"]
        ]
        for item, source, output in zip(case["inputs"], row["supports"][:-1],
                                        reversed(case["direct_outputs"]), strict=True):
            for rep in (item, output):
                assert rep["entity_counts"] == rep["native_entity_counts"] == [
                    {"entity": "points", "count": source["support_count"]}
                ]
                assert rep["native_fractions"] == [{"entity": "points", "fraction": 1}]
        by_id = {s["support_id"]: s for s in row["supports"]}
        for mapping, declared in zip(case["mappings"], spatial["inference"]["mappings"], strict=True):
            source = by_id[declared["support_id"]]
            assert mapping == {
                "support_id": source["support_id"], "source_output_id": declared["source_output_id"],
                "support_count": source["support_count"], "scored_count": source["scored_count"],
                "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1,
            }


def test_nonidentity_uses_fixed_or_explicit_counts_not_scoring_counts():
    entry, spatial, rows, _ = args = _fixture()
    inference = spatial["inference"]
    inference["mappings"][1]["method"] = {"kind": "nearest"}
    inference["surface_input"]["entity_counts"][0]["count"] = {"kind": "fixed", "value": 8}
    inference["surface_input"]["native_comparison"] = {"status": "not_applicable"}
    rep = inference["direct_outputs"][0]["representation"]
    rep["sampling"] = {"kind": "fixed", "method": "test subset"}
    ids = entry["test_case_ids"]
    counts = {cid: 10 + i for i, cid in enumerate(ids)}
    ratios = [counts[row["case_id"]] / row["supports"][0]["support_count"] for row in rows]
    rep["entity_counts"][0]["count"] = _summary(list(counts.values()))
    rep["native_comparison"]["fractions"][0]["fraction"] = _summary(ratios)
    with pytest.raises(ContractError, match="explicit case_counts"):
        spatial_documents(*args)
    evidence = {"direct_outputs": {"surface-out": counts}}
    doc, payload = spatial_documents(*args, case_counts=evidence)
    assert doc["inference"]["mappings"][1]["method"] == {"kind": "nearest"}
    for line, cid, ratio in zip(payload.splitlines(), ids, ratios, strict=True):
        case = json.loads(line)["inference"]
        assert case["inputs"][0]["entity_counts"][0]["count"] == 8
        assert "native_fractions" not in case["inputs"][0]
        output = case["direct_outputs"][0]
        assert output["entity_counts"][0]["count"] == counts[cid]
        assert output["native_fractions"][0]["fraction"] == ratio
        assert case["mappings"][1]["support_count"] == output["native_entity_counts"][0]["count"]
    counts[ids[0]] = True
    with pytest.raises(ContractError, match="integer"):
        spatial_documents(*args, case_counts=evidence)
    del counts[ids[0]]
    with pytest.raises(ContractError, match="exactly"):
        spatial_documents(*args, case_counts=evidence)


@pytest.mark.parametrize("field,value", [
    ("scored_count", 1), ("unmapped_count", False), ("extrapolated_count", 1),
    ("coverage_fraction", True), ("weight_coverage_fraction", 0.5),
])
def test_reject_incomplete_or_ambiguous_coverage(field, value):
    args = _fixture()
    args[2][0]["supports"][0][field] = value
    with pytest.raises(ContractError, match=field):
        spatial_documents(*args)


def test_official_counts_order_and_scope_cannot_be_overridden():
    entry, spatial, rows, support = _fixture("surface_and_volume")
    with pytest.raises(ContractError, match="order"):
        spatial_documents(entry, spatial, rows[::-1], support)
    for item in rows[0]["supports"]:
        item["support_count"] += 1
        item["scored_count"] += 1
        with pytest.raises(ContractError, match="support_count"):
            spatial_documents(entry, spatial, rows, support)
        item["support_count"] -= 1
        item["scored_count"] -= 1
    entry["prediction_scope"] = "surface_only"
    with pytest.raises(ContractError, match="volume_input"):
        spatial_documents(entry, spatial, rows, support)
    with pytest.raises(ContractError, match="supports differ"):
        spatial_documents(entry, _fixture()[1], rows, support)


def test_summary_checks_do_not_assume_one_to_one():
    args = _fixture()
    inference = args[1]["inference"]
    rep = inference["direct_outputs"][0]["representation"]
    native = rep["native_comparison"]
    native["native_entity_counts"][0]["count"]["maximum"] += 1
    with pytest.raises(ContractError, match="native_entity_counts"):
        spatial_documents(*args)
    native["native_entity_counts"][0]["count"]["maximum"] -= 1
    rep["entity_counts"][0]["count"]["maximum"] += 1
    with pytest.raises(ContractError, match="entity_counts"):
        spatial_documents(*args)
    rep["entity_counts"][0]["count"]["maximum"] -= 1
    rep["native_comparison"] = {"status": "not_applicable"}
    with pytest.raises(ContractError, match="identity"):
        spatial_documents(*args)
    inference["mappings"][1]["method"] = {"kind": "linear"}
    with pytest.raises(ContractError, match="explicit case_counts"):
        spatial_documents(*args)


def test_input_measurements_must_match_fractions_case_by_case():
    entry, spatial, rows, _ = args = _fixture()
    rep = spatial["inference"]["surface_input"]
    rep["sampling"] = {"kind": "fixed", "method": "test subset"}
    ids = entry["test_case_ids"]
    sizes = [row["supports"][0]["support_count"] for row in rows]
    counts = {cid: n // 2 for cid, n in zip(ids, sizes, strict=True)}
    rep["entity_counts"][0]["count"] = _summary(list(counts.values()))
    fraction = _summary([n // 2 / n for n in sizes])
    rep["native_comparison"]["fractions"][0]["fraction"] = fraction
    with pytest.raises(ContractError, match="inputs/surface-native-input"):
        spatial_documents(*args)
    evidence = {"inputs": {"surface-native-input": counts}}
    _, payload = spatial_documents(*args, case_counts=evidence)
    assert [json.loads(line)["inference"]["inputs"][0]["entity_counts"][0]["count"]
            for line in payload.splitlines()] == list(counts.values())
    fraction["minimum"] = 0
    with pytest.raises(ContractError, match="native_fractions"):
        spatial_documents(*args, case_counts=evidence)


def test_require_reference_integration_and_official_mapping_policy():
    args = _fixture()
    scalar = args[1]["inference"]["mappings"][0]
    scalar["extrapolation_policy"] = "allowed_and_reported"
    with pytest.raises(ContractError, match="extrapolation"):
        spatial_documents(*args)
    scalar["extrapolation_policy"] = "forbidden"
    scalar["method"] = {"kind": "identity"}
    with pytest.raises(ContractError, match="reference_rule"):
        spatial_documents(*args)
