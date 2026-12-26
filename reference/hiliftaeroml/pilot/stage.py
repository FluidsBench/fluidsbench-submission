"""Private, non-submittable review artifacts; never write into submissions/."""

from __future__ import annotations

import math
import shutil
import tempfile
import zipfile
from pathlib import Path

from ...metrics import r2_score
from ..dimensional_units import METRIC_FACTORS, export_binding, native_error_to_si
from ..pilot_fields import map_fields
from ..pilot_method import check_method, scope_form
from ..pilot_profiles import stage_profiles
from .audit import check_contract, check_entry, check_scores, check_support_counts, unavailable_metrics
from .contracts import ContractError, dataset_root
from .jsonio import read_json, sha256_file, write_json
from .packaging import package_result, verify_package
from .scope_validation import scope_summary, validate_review_metrics
from .support_pin import open_profiles
from .training import TRAINING_DECLARATION_KEYS


def method_form(entry: dict) -> dict:
    """Do not infer GPU hours, checkpoint identity, consent, or public contact."""
    check_entry(entry)
    template = dataset_root().parents[1] / "examples/hiliftaeroml-v3-candidate/package-config.template.json"
    config = scope_form(read_json(template), entry["prediction_scope"])
    config["split_id"] = entry["split_id"]
    participant = config["participant"]
    participant.update({k: entry[k] for k in TRAINING_DECLARATION_KEYS})
    participant.update(submission_id=entry["submission_id"], model=entry["method_name"])
    series, version = entry["submission_id"].rsplit("-v", 1)
    revision = participant["result_revision"]
    revision.update(series_id=series, version=int(version))
    if version != "1":
        revision.update(supersedes="__REPLACE_WITH_PREDECESSOR__",
                        change_summary="__REPLACE_WITH_ACTUAL_CHANGES__")
    for key in ("access", "public_test_data_use", "result_data_license_spdx"):
        participant["reproducibility"][key] = "__REPLACE_WITH_CONFIRMED_" + key.upper() + "__"
    return {k: config[k] for k in ("schema", "split_id", "participant", "spatial_discretization")}


def reduce_si(rows: list[dict], reported: dict, spec: dict, scope: str) -> dict:
    """Reduce already-converted case rows without applying another unit conversion."""
    series = []
    for row in rows:
        values = dict(row["nonspatial_metric_values"])
        for support in row["supports"]:
            values.update(support["metric_values"])
        series.append(values)
    result = {key: math.fsum(row[key] for row in series) / len(rows) for key in series[0]}
    for coefficient, key in (("c_drag", "cd_r2"), ("c_lift", "cl_r2")):
        result[key] = r2_score(
            [r["force_coefficients"]["truth_" + coefficient] for r in rows],
            [r["force_coefficients"]["predicted_" + coefficient] for r in rows],
        )
    result.update(check_scores({**reported, **result}, spec, scope))
    return result


def replay_metrics(rows: list[dict], pilot: dict, spec: dict, scope: str) -> dict:
    """Reconstruct the available metrics from mapped cases; SI only at export."""
    result = reduce_si(rows, pilot, spec, scope)
    unavailable = unavailable_metrics(spec, scope)
    required = {m["id"] for m in spec["metrics"]} - unavailable
    if set(result) != required or set(pilot) != required | unavailable:
        raise ContractError("crosswalk metric inventory differs")
    for key, value in result.items():
        expected = native_error_to_si(key, pilot[key]) if key in METRIC_FACTORS else pilot[key]
        if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ContractError(f"{key}: mapped metric differs from pilot evidence")
    return result


def _snapshot(source: Path, work: Path, reader, checksum: Path | None, *, demo=False) -> Path:
    # Copy first, then verify and read exactly that private snapshot.
    package = work / "pilot.zip"
    if source.is_symlink():
        raise ContractError("expected a regular scored directory or ZIP")
    if source.is_dir():
        if checksum is not None:
            raise ContractError("--checksum is for ZIP inputs only")
        package_result(source, package, rebuilt=reader, allow_demonstration=demo)
    else:
        if not source.is_file() or checksum is None:
            raise ContractError("provide a scored directory or a pilot ZIP with --checksum")
        shutil.copyfile(source, package)
        if checksum.read_text().split() != [sha256_file(package), source.name]:
            raise ContractError("pilot ZIP checksum or filename differs")
        verify_package(package, rebuilt=reader)
    root = work / "verified"
    with zipfile.ZipFile(package) as archive:
        for member in archive.infolist():
            # verify_package has already checked names, bounds, membership and hashes.
            path = root / member.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return root


def stage(source: Path, profiles: Path, destination: Path, *, checksum=None, config=None) -> dict:
    spec = check_contract()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("choose a new review directory")
    target = destination.resolve()
    repo = dataset_root().parents[1]
    if (target.is_relative_to(repo) or target.is_relative_to(profiles.resolve())
            or target.is_relative_to(source.resolve()) or "submissions" in target.parts):
        raise ContractError("choose a private directory outside the repository and input trees")
    reader = open_profiles(profiles)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp).resolve()
        scored = _snapshot(source, work, reader, checksum)
        entry = read_json(scored / "entry.json")
        check_entry(entry)
        coverage = check_support_counts()
        scope = entry["prediction_scope"]
        cases = read_json(scored / "metrics/cases.json")["cases"]
        rows = list(map_fields(cases, scope=scope).values())
        result = read_json(scored / "result.json")
        values = replay_metrics(rows, result["metric_values"], spec, scope)
        out = work / "review"
        out.mkdir(mode=0o700)
        chunks, _ = stage_profiles(scored, reader, out / "profiles")
        document = {
            "prediction_scope": scope, "cases": rows, "metric_values": values,
            "dimensional_export": export_binding(),
        }
        validate_review_metrics(document, spec, scope)
        write_json(out / "case-metrics.draft.json", document)
        method = method_form(entry) if config is None else read_json(config)
        if config is None:
            write_json(out / "method.draft.json", method)
        review = {
            "status": "private_review_only", "ready_for_pr": False,
            **scope_summary(scope),
            "omitted_metrics": sorted(unavailable_metrics(spec, scope)),
            "submission_id": entry["submission_id"], "split_id": entry["split_id"],
            "cases": len(rows), "support_coverage": coverage, "profile_chunks": chunks,
            "profile_manifest_sha256": reader.manifest_sha256,
            "participant_blockers": check_method(method, entry),
            "release_blockers": [
                "Confirm evaluator and native receipt equivalence, including normalization and load evidence.",
                "Bind the audited compact-v3 support in the FluidsBench validator.",
                "Review coordinate regions separately; legacy regional results are not interchangeable.",
                "Complete schema-v3 assembly and validation and obtain separate intake approval.",
            ],
        }
        write_json(out / "review.json", review)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("review destination appeared during staging")
        out.rename(destination)
    return {"status": review["status"], "ready_for_pr": False, "cases": len(rows),
            **scope_summary(scope),
            "split_id": entry["split_id"], "review": str(destination / "review.json"),
            "participant_blocker_count": len(review["participant_blockers"]),
            "release_blocker_count": len(review["release_blockers"])}
