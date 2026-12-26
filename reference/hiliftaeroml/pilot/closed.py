"""Private result-tree rehearsal, deliberately distinct from public schema v3."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from ..closed_fields import check_rows
from ..closed_profiles import stage_demo_profiles, verify_profiles
from ..compact_profiles import load_compact_support_npz
from ..dimensional_units import METRIC_FACTORS, export_binding, native_error_to_si
from ..pilot_fields import map_fields
from ..pilot_method import check_method
from ..pilot_profiles import stage_profiles
from .audit import check_contract, check_entry, check_support_counts, unavailable_metrics
from .contracts import (
    ContractError, contract_root, dataset_identity, dataset_root,
    require_native_release, scope_domains,
)
from .demo import create_demo
from .evaluation import PRECISION_POLICY_IDENTITY
from .jsonio import canonical_json_bytes, read_json, sha256_file, write_json
from .metrics import field_values
from .packaging import _check_pins, _evaluator_identity, verified_entry_support
from .scope_validation import scope_summary, validate_review_metrics
from .stage import _snapshot, reduce_si, replay_metrics
from .support_pin import open_profiles
from .training import TRAINING_DECLARATION_KEYS, validate_training_declaration

SCHEMA = "fluidsbench-hiliftaeroml-closed-v1"
RESULTS = Path("submissions/hiliftaeroml")
METRICS = "metrics/cases.json"
INDEX = "profiles/index.json"
SPATIAL = "discretization.json"
EVIDENCE = "evaluation-evidence.json"
MAIN = "submission.json"
ENTRY_KEYS = ("schema", "schema_version", "submission_id", "method_name", "split_id",
              "test_case_ids", "prediction_scope", *TRAINING_DECLARATION_KEYS)


def _same(actual, expected, label):
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ContractError(f"{label} differs from the closed result contract")


class DemoProfiles:
    """Generate the tiny reference independently; never read truth from a result."""

    def __init__(self, root: Path, scope: str):
        create_demo(root, scope)
        self.entry = read_json(root / "entry/entry.json")
        self.cases = root / "support/cases"

    def case(self, cid):
        if cid not in self.entry["test_case_ids"]:
            raise ContractError("not a demonstration case")
        return load_compact_support_npz(self.cases / cid / "profiles.npz")


def _declaration(entry):
    # No private contact, informal methodology notes, paths or raw model artifacts.
    return {key: entry[key] for key in ENTRY_KEYS}


def _method(config, entry):
    if set(config) != {"schema", "split_id", "participant", "spatial_discretization"}:
        raise ContractError("supply only the four sections from init-method")
    validate_training_declaration(entry)
    blockers = check_method(config, entry)
    if blockers:
        raise ContractError("participant metadata incomplete: " + "; ".join(blockers))


def _binding(entry, spec, demo):
    scope = entry["prediction_scope"]
    split = entry["split_id"]
    identity = {
        "schema": SCHEMA, "ready_for_pr": False, "demonstration": demo,
        "submission_id": "demo-v1" if demo else entry["submission_id"],
        "dataset_id": "hiliftaeroml", "split_id": split, **scope_summary(scope),
        "case_count": len(entry["test_case_ids"]),
    }
    if not demo:
        check_entry(entry)
        record = next(s for s in spec["splits"] if s["id"] == split)
        identity.update(case_set_id=record["case_set_id"], split_sha256=record["sha256"],
                        dataset=dataset_identity(),
                        profile_support=read_json(contract_root() / "fluidsbench-profile-binding.json"))
    return identity


def _receipt(evaluation, entry):
    """Check native provenance without exporting the private entry, location or host name."""
    scope = entry["prediction_scope"]
    identity = f"{entry['split_id']}--{scope}"
    pins = verified_entry_support(require_native_release(), entry, identity)
    keys = {f"{cid}/{d}" for cid in entry["test_case_ids"] for d in scope_domains(scope)}
    _check_pins(evaluation["prediction_manifests"], keys, "prediction manifests")
    env = evaluation["environment_identity"]
    if (set(env) != {"python", "implementation", "numpy", "machine", "system", "libc"}
            or any(not isinstance(v, str) or not re.fullmatch(r"[\w .+()\-]{0,128}", v) for v in env.values())):
        raise ContractError("unexpected numerical environment")
    expected = {
        "support_identity": identity, "support_index_sha256": pins["index_sha256"],
        "explicit_recipe_sha256": pins["recipe_sha256"],
        "truth_bundle_manifest_sha256": pins["truth_bundle_manifest_sha256"],
        "profile_support_manifest_sha256": require_native_release()["profile_support_manifest_sha256"],
        "evaluator_identity": _evaluator_identity(), "precision_policy": PRECISION_POLICY_IDENTITY,
        "demonstration": False, "declared_scope": scope, "environment_identity": env,
        "prediction_manifests": evaluation["prediction_manifests"],
    }
    _same(evaluation, expected, "evaluation evidence")
    return expected


def _absolute_sums(cases):
    # The mapped L2 records already carry squared sums. Preserve the remaining
    # primary sums too, so reviewers can reproduce L1, MAE and RMSE without VTUs.
    return {case["case_id"]: {
        key: {"scale": field["dimensional_scale"],
              "absolute_error": field["primary"]["absolute_error"],
              "absolute_truth": field["primary"]["absolute_truth"]}
        for key, field in case["field_statistics"].items()
    } for case in cases}


def _check_sums(rows, sums, scope):
    if sums.keys() != {row["case_id"] for row in rows}:
        raise ContractError("absolute statistics case set differs")
    for row in rows:
        cid = row["case_id"]
        fields = sums[cid]
        expected = set()
        if row.keys() != {"case_id", "supports", "nonspatial_metric_values", "force_coefficients"}:
            raise ContractError("unexpected case keys")
        profiles = {"cp_cut_r2"}
        if scope == "surface_and_volume":
            profiles.add("velocity_profile_r2")
        if row["nonspatial_metric_values"].keys() != profiles | row["supports"][-1]["metric_values"].keys():
            raise ContractError("unexpected nonspatial evidence")
        for support in row["supports"]:
            if support.keys() != {"support_id", "support_count", "scored_count", "coverage_fraction",
                                  "weight_coverage_fraction", "unmapped_count", "extrapolated_count",
                                  "metric_values", "metric_sufficient_statistics"}:
                raise ContractError("unexpected support keys")
            for key, item in support["metric_sufficient_statistics"].items():
                if item.keys() != {"reduction", "weighting", "dataset_weighting", "numerator",
                                   "denominator", "entity_count", "total_weight"}:
                    raise ContractError("unexpected reduction keys")
                if key.endswith("_equal_entity_rel_l2"):
                    continue
                prefix = key.removesuffix("_rel_l2")
                expected.add(prefix)
                record = fields[prefix]
                if record.keys() != {"scale", "absolute_error", "absolute_truth"}:
                    raise ContractError("unexpected absolute statistics keys")
                native = field_values({**record, "squared_truth": item["denominator"],
                                       "squared_error": item["numerator"], "weight": item["total_weight"],
                                       "component_count": 1 if prefix.endswith("pressure") else 3},
                                      prefix, dimensional_scale=record["scale"])
                for metric, value in native.items():
                    si = native_error_to_si(metric, value) if metric in METRIC_FACTORS else value
                    _same(support["metric_values"][metric], si, f"{cid}: {metric}")
        if fields.keys() != expected:
            raise ContractError("absolute statistics differ from scope")


def _evidence(root, identity, receipt):
    names = [METRICS, INDEX] + ([] if identity["demonstration"] else [SPATIAL])
    return {**identity, "native_evaluation": receipt,
            "sha256": {name: sha256_file(root / name) for name in names}}


def _submission(root, identity, entry, method, values, spec):
    return {
        **identity, "entry_declaration": _declaration(entry),
        "method_schema": method["schema"] if method else None,
        "participant": method["participant"] if method else None,
        "metric_values": values,
        "omitted_metrics": sorted(unavailable_metrics(spec, entry["prediction_scope"])),
        "evaluation_evidence_sha256": sha256_file(root / EVIDENCE),
    }


def _inventory(root):
    if root.is_symlink() or not root.is_dir() or any(p.is_symlink() for p in root.parents):
        raise ContractError("use a regular result directory without symlinks")
    files, dirs = set(), set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or len(path.relative_to(root).parts) > 4:
            raise ContractError("unexpected result path or symbolic link")
        if path.is_dir():
            dirs.add(name)
        elif path.is_file() and path.stat().st_size <= 32 * 1024**2:
            files.add(name)
        else:
            raise ContractError("unexpected result file type or size")
        if len(files) + len(dirs) > 4096:
            raise ContractError("too many result paths")
    return files, dirs


def validate_closed(root: Path, *, profiles=None, demo=False) -> dict:
    """Replay a stand-alone result without the original scored tree or raw fields."""
    spec = check_contract()
    files, dirs = _inventory(root)
    main = read_json(root / MAIN)
    if main.get("demonstration") is not demo:
        raise ContractError("demonstration flag and package type disagree")
    entry = main["entry_declaration"]
    scope = entry["prediction_scope"]
    identity = _binding(entry, spec, demo)
    if root.name != identity["submission_id"] or root.parent.parts[-2:] != RESULTS.parts:
        raise ContractError("expected submissions/hiliftaeroml/<submission-id>")
    evidence = read_json(root / EVIDENCE)
    method = receipt = None
    expected = {MAIN, METRICS, INDEX, EVIDENCE}
    if demo:
        if profiles is not None:
            raise ContractError("demonstrations do not use native profiles")
    else:
        if profiles is None:
            raise ContractError("provide --profiles for a native result")
        check_support_counts()
        expected.add(SPATIAL)
        spatial = read_json(root / SPATIAL)
        _same(spatial, {**identity, "spatial_discretization": spatial["spatial_discretization"]}, SPATIAL)
        method = {"schema": main["method_schema"], "split_id": entry["split_id"],
                  "participant": main["participant"], "spatial_discretization": spatial["spatial_discretization"]}
        _method(method, entry)
        receipt = _receipt(evidence["native_evaluation"], entry)
    _same(evidence, _evidence(root, identity, receipt), EVIDENCE)
    document = read_json(root / METRICS)
    rows = document["cases"]
    values = document["metric_values"]
    _same(document, {**identity, "cases": rows, "metric_values": values,
                     "absolute_sums": document["absolute_sums"], "dimensional_export": export_binding()}, METRICS)
    validate_review_metrics(document, spec, scope)
    check_rows(rows, entry, demo=demo)
    _check_sums(rows, document["absolute_sums"], scope)
    _same(values, reduce_si(rows, values, spec, scope), "SI aggregate")
    _same(main, _submission(root, identity, entry, method, values, spec), MAIN)
    index = read_json(root / INDEX)
    _same(index, {**identity, "chunks": index["chunks"]}, INDEX)
    with tempfile.TemporaryDirectory() as scratch:
        if demo:
            reader = DemoProfiles(Path(scratch) / "demo", scope)
            _same(entry, _declaration(reader.entry), "synthetic entry")
            entry = reader.entry
        else:
            reader = open_profiles(profiles)
        scores, artifacts = verify_profiles(root / "profiles", reader, entry, index["chunks"], demo=demo)
    expected.update(f"profiles/{name}" for name in artifacts)
    expected_dirs = {p.as_posix() for name in expected for p in Path(name).parents if p != Path(".")}
    if files != expected or dirs != expected_dirs:
        raise ContractError("result file or directory inventory differs")
    for row in rows:
        for key, value in scores[row["case_id"]].items():
            if row["nonspatial_metric_values"][key] != value:
                raise ContractError(f"{row['case_id']}: {key} differs from prediction replay")
    return {"status": "closed_test_passed", "ready_for_pr": False, "demonstration": demo,
            "submission_id": root.name, "split_id": entry["split_id"], "cases": len(rows),
            **scope_summary(scope), "overall_score": values["overall_score"],
            "submission_sha256": sha256_file(root / MAIN)}


def package_closed(source: Path, destination: Path, *, profiles=None, config=None,
                   checksum=None, demo=False) -> dict:
    spec = check_contract()
    if demo:
        if any(v is not None for v in (profiles, config, checksum)) or not source.is_dir():
            raise ContractError("use a scored demo directory without native options")
    elif profiles is None or config is None:
        raise ContractError("native results require --config and --profiles")
    target = destination.resolve()
    inputs = [dataset_root().parents[1], source] + ([profiles] if profiles else [])
    if "submissions" in target.parts or any(target.is_relative_to(p.resolve()) for p in inputs):
        raise ContractError("choose a private output outside the repository, submissions and inputs")
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("choose a fresh output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        work = Path(scratch)
        reader = None if demo else open_profiles(profiles)
        scored = _snapshot(source, work, reader, checksum, demo=demo)
        result = read_json(scored / "result.json")
        entry = read_json(scored / "entry.json")
        scope = entry["prediction_scope"]
        identity = _binding(entry, spec, demo)
        method = receipt = None
        if demo:
            reader = DemoProfiles(work / "demo", scope)
            _same(entry, reader.entry, "synthetic entry")
        else:
            method = read_json(config)
            _method(method, entry)
            evaluation = read_json(scored / "evaluation.json")
            del evaluation["entry_sha256"]  # verified in snapshot; contains a hash of private contact data
            receipt = _receipt(evaluation, entry)
        cases = read_json(scored / METRICS)["cases"]
        rows = list(map_fields(cases, scope=scope).values())
        values = replay_metrics(rows, result["metric_values"], spec, scope)
        tree = work / "review"
        relative = RESULTS / identity["submission_id"]
        root = tree / relative
        stage = stage_demo_profiles if demo else stage_profiles
        chunks, _ = stage(scored, reader, root / "profiles")
        write_json(root / INDEX, {**identity, "chunks": chunks})
        write_json(root / METRICS, {**identity, "cases": rows, "metric_values": values,
                                    "absolute_sums": _absolute_sums(cases),
                                    "dimensional_export": export_binding()})
        if method:
            write_json(root / SPATIAL, {**identity, "spatial_discretization": method["spatial_discretization"]})
        write_json(root / EVIDENCE, _evidence(root, identity, receipt))
        write_json(root / MAIN, _submission(root, identity, entry, method, values, spec))
        report = validate_closed(root, profiles=profiles, demo=demo)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("output directory appeared while packaging")
        tree.rename(target)
    return {**report, "result_directory": str(target / relative)}
