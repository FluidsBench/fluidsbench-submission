"""Native HiLiftAeroML schema-v3 exchange. Packaging never grants intake or approval."""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from reference.methodology import derived_parameter_count_millions
from scripts import assemble_hiliftaeroml_schema_v3_candidate as schema
from scripts.validate_scoring_supports import validate_candidate_manifest_release, validate_specification

from .. import pilot_profiles
from ..closed_fields import check_rows
from ..closed_profiles import verify_profiles
from ..dimensional_units import export_binding
from ..pilot_fields import map_fields
from .audit import CONTRACT, check_contract, check_entry, check_support_counts
from .closed import (
    EVIDENCE, INDEX, MAIN, METRICS, RESULTS, SPATIAL, _absolute_sums, _check_sums,
    _declaration, _inventory, _method, _receipt,
)
from .contracts import ContractError, EVALUATOR_VERSION, contract_root, dataset_root
from .jsonio import canonical_json_bytes, read_json, sha256_file, write_json
from .scope_validation import scope_summary, validate_review_metrics
from .spatial_v3 import spatial_documents
from .stage import _snapshot, reduce_si, replay_metrics
from .support_pin import DEFAULT_SOURCE, DISTRIBUTION_SHA256, PROFILE_SHA256, open_profiles

FORMAT = "fluidsbench-hiliftaeroml-native-profile-chunks-v3"
REPLAY = "native-replay.json"
COUNTS = "discretization/cases.jsonl"
SCHEMAS = "https://fluidsbench.org/schemas/v3/"


def support_binding() -> dict:
    """Truth used for numerical replay, not the legacy visualization release."""
    binding = read_json(contract_root() / "fluidsbench-profile-binding.json")
    if (binding["manifest_sha256"] != PROFILE_SHA256 or
            binding["distribution_sha256"] != DISTRIBUTION_SHA256):
        raise ContractError("profile release differs from the native contract")
    return binding


def intake_open() -> bool:
    """Only a reviewed official release may enable normal validation. No CLI override."""
    path = dataset_root() / "submission-spec.json"
    spec = read_json(path)
    support = spec["scoring_support"]
    definition = spec["profile_definition"]
    truth = definition["profile_ground_truth"]
    return (spec["status"] == support["status"] == "official"
            and spec["evaluation_reference_version"] == EVALUATOR_VERSION
            and support["dataset_evaluator_binding"]["evaluator_reference_version"] == EVALUATOR_VERSION
            and support["dataset_evaluator_binding"]["contract_sha256"] == CONTRACT
            and definition["status"] == "official"
            and definition["file"] == "native-profile-format-v3.json"
            and definition["sha256"] == sha256_file(dataset_root() / "native-profile-format-v3.json")
            and truth["distribution_sha256"] == DISTRIBUTION_SHA256
            and truth["distribution_url"] == DEFAULT_SOURCE + "/distribution.json"
            and definition["accepted_profile_formats"] == [FORMAT]
            and definition["prior_profile_formats_accepted"] is False
            and support["submissions_open"] is True
            and definition["format"] == FORMAT
            and truth.get("status") == "published"
            and all(truth.get(k) == support_binding()[k] for k in ("release_id", "manifest_sha256"))
            and not validate_specification(path))


def _release() -> tuple[dict, dict]:
    spec = check_contract()
    support = spec["scoring_support"]
    if support["submissions_open"] is not True:
        if (spec["status"] != "owner_review_required" or support["submissions_open"] is not False
                or support["status"] != "owner_review_required"):
            raise ContractError("expected a closed candidate or a reviewed official release")
        support = support["candidate_manifest"]
        path = dataset_root() / support["manifest_file"]
        manifest = read_json(path)
        if support["status"] != "candidate" or manifest["release_id"] != support["release_id"]:
            raise ContractError("invalid candidate support release")
        errors = validate_candidate_manifest_release(spec, dataset_root(), path, manifest)
        if errors:
            raise ContractError("; ".join(errors))
    check_support_counts()
    return spec, {k: support[k] for k in ("status", "release_id", "manifest_url", "manifest_sha256")}


def _same(actual, expected, name):
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ContractError(f"{name} differs from native schema-v3 replay")


def _documents(root, spec, support, entry, method, rows, values, chunks, replay, timestamp, *, write):
    """Generate or independently reconstruct all fixed files, in digest dependency order."""
    def document(path, expected, kind=None):
        if kind:
            schema._require_schema(expected, f"v3/{kind}.schema.json", path)
        if write:
            write_json(root / path, expected, exclusive=True)
        else:
            observed = read_json(root / path)
            if path == MAIN:
                # Only the shared validator can authenticate a maintainer receipt.
                observed.pop("approval", None)
            _same(observed, expected, path)
        return sha256_file(root / path)

    check_entry(entry)
    _method(method, entry)
    scope = entry["prediction_scope"]
    split = next(s for s in spec["splits"] if s["id"] == entry["split_id"])
    common = {"submission_id": entry["submission_id"], "dataset_id": spec["dataset_id"],
              "split_id": split["id"], "case_set_id": split["case_set_id"]}
    identity = {**common, "dataset_version": spec["dataset_version"], "split_sha256": split["sha256"],
                "prediction_scope": scope, "schema_version": "3.0"}
    release = {"scoring_support_release_id": support["release_id"],
               "scoring_support_manifest_sha256": support["manifest_sha256"]}
    binding = support_binding()
    truth = {"profile_ground_truth_release_id": binding["release_id"],
             "profile_ground_truth_manifest_sha256": binding["manifest_sha256"]}
    count = len(rows)
    replay_sha = document(REPLAY, {
        "entry_declaration": _declaration(entry), "contract_sha256": CONTRACT,
        "native_evaluation": _receipt(replay["native_evaluation"], entry),
        "absolute_sums": replay["absolute_sums"], "case_counts": replay["case_counts"],
    })
    profile = {**truth, "format": FORMAT, "case_count": count, "case_set_id": split["case_set_id"]}
    index_sha = document(INDEX, {**identity, **profile, "chunks": chunks, "native_replay_sha256": replay_sha,
                                 "distribution_url": DEFAULT_SOURCE + "/distribution.json",
                                 "distribution_sha256": DISTRIBUTION_SHA256})
    metrics_sha = document(METRICS, {
        "$schema": SCHEMAS + "case-metrics.schema.json", "schema_version": "1.0", **common, **release,
        "case_count": count, "cases": rows, "metric_values": values,
    }, "case-metrics")
    summary, payload = spatial_documents(entry, method["spatial_discretization"], rows, support,
                                         case_counts=replay["case_counts"])
    if write:
        (root / COUNTS).parent.mkdir()
        (root / COUNTS).write_bytes(payload)
    elif (root / COUNTS).read_bytes() != payload:
        raise ContractError("discretization case manifest differs")
    spatial_sha = document(SPATIAL, summary)
    participant = method["participant"]
    evaluation = {"reference_version": EVALUATOR_VERSION,
                  "command": "python -m reference.hiliftaeroml.pilot evaluate-entry"}
    if "code" in participant["reproducibility"]:
        evaluation["code_revision"] = participant["reproducibility"]["code"]["commit"]
    evidence_sha = document(EVIDENCE, {
        "$schema": SCHEMAS + "evaluation-evidence.schema.json", **identity, **evaluation, **release, **truth,
        "status": "submitted_evaluation", "generated_at": timestamp, "metric_values": values,
        "profile_index_sha256": index_sha, "discretization_sha256": spatial_sha,
        "case_metrics_sha256": metrics_sha, "dimensional_unit_conversion": export_binding(),
    }, "evaluation-evidence")
    document(MAIN, {
        "$schema": SCHEMAS + "submission.schema.json", **identity, **participant,
        "dataset": spec["dataset_name"], "split": split["label"],
        "parameter_count_millions": derived_parameter_count_millions(participant["methodology"]),
        "evaluation": {**evaluation, "evidence_file": EVIDENCE, "evidence_sha256": evidence_sha},
        "scoring_support": support, "metric_values": values, "profile_data": {**profile, "index_file": INDEX},
        "spatial_discretization": {"format": "fluidsbench-discretization-v1", "file": SPATIAL,
                                   "sha256": spatial_sha},
        "case_metrics": {"format": "fluidsbench-case-metrics-v1", "file": METRICS,
                         "case_count": count, "sha256": metrics_sha},
    }, "submission")


def validate_native(root: Path, *, profiles: Path) -> dict:
    """Replay submitted statistics and profiles. Lifecycle and approvals belong to validate_submission."""
    files, dirs = _inventory(root)
    main = read_json(root / MAIN)
    schema._require_schema(main, "v3/submission.schema.json", MAIN)
    if root.name != main["submission_id"] or root.parent.parts[-2:] != RESULTS.parts:
        raise ContractError("expected submissions/hiliftaeroml/<submission-id>")
    spec, support = _release()
    replay = read_json(root / REPLAY)
    entry = replay["entry_declaration"]
    scope = entry["prediction_scope"]
    check_entry(entry)
    spatial = read_json(root / SPATIAL)
    template = read_json(schema.ROOT / "examples/hiliftaeroml-v3-candidate/package-config.template.json")
    keys = template["participant"].keys() | {"code_url", "training_regime_explanation"}
    method = {"schema": schema.CONFIG_SCHEMA, "split_id": entry["split_id"],
              "participant": {k: main[k] for k in keys if k in main},
              "spatial_discretization": {k: spatial[k] for k in template["spatial_discretization"] if k in spatial}}
    rows = read_json(root / METRICS)["cases"]
    values = main["metric_values"]
    validate_review_metrics({"prediction_scope": scope, "cases": rows, "metric_values": values}, spec, scope)
    check_rows(rows, entry, demo=False)
    _check_sums(rows, replay["absolute_sums"], scope)
    _same(values, reduce_si(rows, values, spec, scope), "SI aggregate")
    chunks = read_json(root / INDEX)["chunks"]
    _documents(root, spec, support, entry, method, rows, values, chunks, replay,
               read_json(root / EVIDENCE)["generated_at"], write=False)
    scores, artifacts = verify_profiles(root / "profiles", open_profiles(profiles), entry, chunks,
                                       demo=False, native_v3=True)
    expected = {MAIN, METRICS, SPATIAL, COUNTS, INDEX, REPLAY, EVIDENCE} | {f"profiles/{p}" for p in artifacts}
    if "approval" in main:
        expected.add("maintainer-validation.json")
    expected_dirs = {p.as_posix() for name in expected for p in Path(name).parents if p != Path(".")}
    if files != expected or dirs != expected_dirs:
        raise ContractError("unexpected native result inventory")
    for row in rows:
        for key, value in scores[row["case_id"]].items():
            _same(row["nonspatial_metric_values"][key], value, f"{row['case_id']}: {key}")
    return {"cases": len(rows), "series": sum(map(len, scores.values()))}


def package_native(source: Path, destination: Path, *, profiles: Path, config: Path,
                   checksum: Path | None = None, case_counts: Path | None = None) -> dict:
    target = destination.resolve()
    inputs = [dataset_root().parents[1], source, profiles]
    if "submissions" in target.parts or any(target.is_relative_to(p.resolve()) for p in inputs):
        raise ContractError("choose a fresh output outside the repository, submissions and inputs")
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("output already exists")
    method = read_json(config)
    reader = open_profiles(profiles)
    spec, support = _release()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        work = Path(scratch)
        scored = _snapshot(source, work, reader, checksum)
        entry = read_json(scored / "entry.json")
        check_entry(entry)
        _method(method, entry)
        entry = _declaration(entry)
        scope = entry["prediction_scope"]
        cases = read_json(scored / METRICS)["cases"]
        rows = list(map_fields(cases, scope=scope).values())
        values = replay_metrics(rows, read_json(scored / "result.json")["metric_values"], spec, scope)
        evaluation = read_json(scored / "evaluation.json")
        del evaluation["entry_sha256"]  # includes private contact data; already checked by _snapshot
        replay = {"native_evaluation": evaluation, "absolute_sums": _absolute_sums(cases),
                  "case_counts": read_json(case_counts) if case_counts is not None else {}}
        relative = RESULTS / entry["submission_id"]
        tree = work / "tree"
        root = tree / relative
        chunks, _ = pilot_profiles._stage(scored, reader, root / "profiles",
                                           partial(pilot_profiles._inputs, native_v3=True), demo=False)
        _documents(root, spec, support, entry, method, rows, values, chunks, replay,
                   datetime.now(timezone.utc).isoformat(), write=True)
        stats = validate_native(root, profiles=profiles)
        if target.exists() or destination.is_symlink():
            raise FileExistsError("output appeared during packaging")
        tree.rename(target)
    return {**stats, **scope_summary(scope), "ready_for_pr": False, "status": support["status"],
            "next_step": "--contributor-stage" if support["status"] == "official" else "--candidate-dry-run",
            "overall_score": values["overall_score"], "result_directory": str(target / relative)}
