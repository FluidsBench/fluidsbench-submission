"""Ground-Wing packaging: assembler, pre-release binding, validator and workflow.

The case evidence is synthetic and the inference step is simulated. The
reducer, the assembler, the pre-release binding and the real validator are
the production code. The repository specification has no candidate support
manifest yet, so every test uses a temporary specification copy with a
synthetic manifest (``tests/ground_wing_package_fixtures.py``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from reference import native_participant as n
from reference.ground_wing import package as gw
from reference.ground_wing import pre_release
from tests import ground_wing_package_fixtures as fx

import scripts.assemble_ground_wing_schema_v3_candidate as assembler

SCOPES = ("surface_and_volume", "surface_only")


def _assemble(root: Path, scope: str, split_id: str = "stratified") -> tuple[Path, Path]:
    specification = fx.synthetic_specification(root)
    _, checkpoint = fx.participant_inputs(root, split_id, scope, specification)
    assembler.assemble_package(
        config_path=root / "config.json",
        specification_path=specification,
        case_evidence_root=root / "evidence",
        discretization_cases_path=root / "cases.jsonl",
        profile_truth_manifest_path=fx.TRUTH,
        checkpoint_paths={"coordinate-network-checkpoint": checkpoint},
        output_path=root / "package",
    )
    return specification, root / "package"


@pytest.mark.parametrize("scope", SCOPES)
def test_package_passes_the_real_candidate_validator(tmp_path, monkeypatch, scope):
    specification, package = _assemble(tmp_path, scope)
    submission = fx.load(package / "submission.json")
    assert submission["prediction_scope"] == scope
    assert submission["dataset_id"] == "ground-wing"
    metrics = submission["metric_values"]
    if scope == "surface_only":
        assert not {"volume_velocity_rel_l2", "volume_pressure_rel_l2", "velocity_profile_r2"} & set(metrics)
        assert metrics["overall_score"] <= 60.0
    else:
        assert "velocity_profile_r2" in metrics
    cases = fx.load(package / "metrics" / "cases.json")["cases"]
    supports = {s["support_id"] for s in cases[0]["supports"]}
    assert supports == set(gw.expected_support_ids(scope))
    assert fx.run_validator(monkeypatch, fx.mirror_root(tmp_path, specification), package) == []


@pytest.mark.parametrize("scope", SCOPES)
def test_pre_release_binding_counts_the_scope_series(tmp_path, scope):
    _, package = _assemble(tmp_path, scope)
    submission_id = fx.load(package / "submission.json")["submission_id"]
    registered = tmp_path / "repo" / "submissions" / "ground-wing" / submission_id
    shutil.copytree(package, registered)
    entry = pre_release.build_registry_entry(registered / "submission.json", repository_root=tmp_path / "repo")
    assert entry["scope"]["case_count"] == 71
    assert entry["scope"]["prediction_scope"] == scope
    assert entry["scope"]["profile_series_count"] == 71 * pre_release.SERIES_PER_CASE[scope]


def test_changed_metric_fails_the_validator(tmp_path, monkeypatch):
    specification, package = _assemble(tmp_path, "surface_and_volume")
    submission = fx.load(package / "submission.json")
    submission["metric_values"]["cd_r2"] -= 0.1
    fx.write(package / "submission.json", submission)
    errors = fx.run_validator(monkeypatch, fx.mirror_root(tmp_path, specification), package)
    assert errors


def test_missing_profile_station_fails_the_validator(tmp_path, monkeypatch):
    specification, package = _assemble(tmp_path, "surface_only")
    chunk_path = package / "profiles" / "chunk-000.json"
    chunk = fx.load(chunk_path)
    chunk["cases"][0]["series"].pop()
    digest = fx.write(chunk_path, chunk)
    index = fx.load(package / "profiles" / "index.json")
    index["chunks"][0]["sha256"] = digest
    fx.write(package / "profiles" / "index.json", index)
    errors = fx.run_validator(monkeypatch, fx.mirror_root(tmp_path, specification), package)
    assert any("Ground-Wing native profiles" in e or "profile" in e for e in errors)


def test_surface_only_package_rejects_volume_evidence(tmp_path):
    specification = fx.synthetic_specification(tmp_path)
    _, checkpoint = fx.participant_inputs(tmp_path, "stratified", "surface_only", specification)
    first = sorted((tmp_path / "evidence").glob("*.json"))[0]
    evidence = fx.load(first)
    evidence["field_sums"]["volume_velocity_rel_l2"] = {"error_sum": 0.0, "truth_sum": 1.0, "count": 5000}
    fx.write(first, evidence)
    with pytest.raises((assembler.PackageAssemblyError, ValueError)):
        assembler.assemble_package(
            config_path=tmp_path / "config.json",
            specification_path=specification,
            case_evidence_root=tmp_path / "evidence",
            discretization_cases_path=tmp_path / "cases.jsonl",
            profile_truth_manifest_path=fx.TRUTH,
            checkpoint_paths={"coordinate-network-checkpoint": checkpoint},
            output_path=tmp_path / "package",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda e: e.pop("prediction_inputs"), "prediction_inputs"),
        (lambda e: e["field_sums"]["surface_pressure_rel_l2"].pop("weight_sum"), "weight_sum"),
        (lambda e: e["entity_counts"].update(surface_polygons=7), "surface polygon count"),
        (lambda e: e["profiles"]["families"]["cp_cut"].pop(), "expected 39 series"),
    ],
)
def test_assembler_fails_closed_on_incomplete_evidence(tmp_path, mutation, message):
    specification = fx.synthetic_specification(tmp_path)
    _, checkpoint = fx.participant_inputs(tmp_path, "stratified", "surface_and_volume", specification)
    first = sorted((tmp_path / "evidence").glob("*.json"))[0]
    evidence = fx.load(first)
    mutation(evidence)
    fx.write(first, evidence)
    with pytest.raises((assembler.PackageAssemblyError, ValueError), match=message):
        assembler.assemble_package(
            config_path=tmp_path / "config.json",
            specification_path=specification,
            case_evidence_root=tmp_path / "evidence",
            discretization_cases_path=tmp_path / "cases.jsonl",
            profile_truth_manifest_path=fx.TRUTH,
            checkpoint_paths={"coordinate-network-checkpoint": checkpoint},
            output_path=tmp_path / "package",
        )


def test_repository_specification_rejects_synthetic_bindings(tmp_path):
    specification = fx.synthetic_specification(tmp_path)
    fx.participant_inputs(tmp_path, "stratified", "surface_and_volume", specification)
    config = fx.load(tmp_path / "config.json")
    with pytest.raises(assembler.PackageAssemblyError, match="candidate_manifest|profile definition"):
        assembler._release_bindings(
            config, fx.load(fx.SPEC_DIRECTORY / "submission-spec.json"), fx.SPEC_DIRECTORY / "submission-spec.json", fx.TRUTH
        )


def test_profile_truth_recompute(monkeypatch):
    cases, truth = [], {}
    for index, case_id in enumerate(("run_0001_3030", "run_0002_3030")):
        evidence = fx.case_evidence(case_id, index, "surface_only", error=0.02)
        series, _ = gw.case_profiles(evidence, case_id, "surface_only")
        cases.append({"case_id": case_id, "series": series})
        for s in range(39):
            support, _ = fx._series("cp_cut", s, index, 0.02)
            truth[(case_id, ("cp_cut", support["station_id"]))] = support
    monkeypatch.setattr(gw, "_truth_series", lambda root, case_id: {k[1]: v for k, v in truth.items() if k[0] == case_id})
    from reference.ground_wing import metrics

    total = metrics.ZERO_PROFILE
    for case in cases:
        for series in case["series"]:
            total = total + metrics.profile_sums(truth[(case["case_id"], ("cp_cut", series["station_id"]))], series["prediction"])
    result = gw.validate_packaged_profiles(cases, {"cp_cut_r2": total.r2()}, scope="surface_only", support_root=Path("x"))
    assert result["truth_checked"] and result["recomputed"]["cp_cut_r2"] == pytest.approx(total.r2())
    with pytest.raises(ValueError, match="cp_cut_r2 differs"):
        gw.validate_packaged_profiles(cases, {"cp_cut_r2": total.r2() - 0.01}, scope="surface_only", support_root=Path("x"))


# --------------------------------------------------------------------------
# The participant workflow: evaluate-entry, package, verify-package, report
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scope", SCOPES)
def test_complete_ground_wing_campaign(tmp_path, monkeypatch, scope):
    specification = fx.synthetic_specification(tmp_path / "spec")
    config, checkpoint = fx.participant_inputs(tmp_path, "stratified", scope, specification)
    mirror = fx.mirror_root(tmp_path, specification)
    w = n.ParticipantWorkflow("ground-wing")
    # Only the packaging steps read the synthetic manifest; the split files and
    # the implementation identity stay those of the repository.
    monkeypatch.setattr(w, "spec_path", specification)
    entry = {
        "schema": "fluidsbench-ground-wing-entry-v1",
        "submission_id": config["participant"]["submission_id"],
        "split_id": "stratified",
        "prediction_scope": scope,
        "force_prediction_source": "field_integrated",
    }
    monkeypatch.setattr(n, "check_runtime", lambda: None)
    monkeypatch.setattr(
        w,
        "preflight",
        lambda *a, **kw: {
            "entry": entry,
            "support": {"root": str(tmp_path), "profile_ground_truth_manifest": str(fx.TRUTH)},
        },
    )
    monkeypatch.setattr(w, "prediction_manifests", lambda *a, **kw: {})
    # The native source identity only names the cases here; the repository pin
    # and support index are checked by the evaluator tests.
    from types import SimpleNamespace

    monkeypatch.setattr(w, "source_identity", lambda: SimpleNamespace(case=lambda cid: SimpleNamespace(case_id=cid)))
    monkeypatch.setattr(
        w,
        "run_case",
        lambda cid, manifests, data, support, out: shutil.copyfile(tmp_path / "evidence" / f"{cid}.json", out),
    )
    real_run = subprocess.run

    def run(args, *rest, **kwargs):
        # The validator subprocess reads the repository specification; run it
        # in process against the mirror that holds the synthetic manifest.
        if any(str(a).endswith("validate_submission.py") for a in args):
            errors = fx.run_validator(monkeypatch, mirror, Path(args[-1]))
            if errors:
                raise subprocess.CalledProcessError(1, args, output="\n".join(errors))
            return subprocess.CompletedProcess(args, 0)
        return real_run(args, *rest, **kwargs)

    monkeypatch.setattr(n.subprocess, "run", run)
    result = w.evaluate_entry(tmp_path, tmp_path, tmp_path / "work")
    assert result["case_count"] == 71
    assert w.evaluate_entry(tmp_path, tmp_path, tmp_path / "work", resume=True)["reused_cases"] == 71
    dataset = json.loads((Path(result["output"]) / "dataset-evidence.json").read_text())
    assert dataset["prediction_scope"] == scope
    outcome = w.package(
        result["output"],
        tmp_path / "config.json",
        tmp_path / "cases.jsonl",
        tmp_path / "package",
        {"coordinate-network-checkpoint": checkpoint},
    )
    assert outcome["status"] == "validated_dev_package"
    assert w.verify_package(tmp_path / "package")["status"] == "valid_dev_package"
    report = w.report(result["output"], w.official_split("stratified")["case_ids"][0], tmp_path / "report.html")
    assert report["profile_count"] == pre_release.SERIES_PER_CASE[scope]
    submission = fx.load(tmp_path / "package" / "submission.json")
    submission["metric_values"]["cl_r2"] -= 0.1
    fx.write(tmp_path / "package" / "submission.json", submission)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        w.verify_package(tmp_path / "package")


def test_official_support_preserves_every_evaluated_candidate_case():
    from reference.scoring_support import load_support_release, sha256_file

    spec = fx.load(fx.SPEC_DIRECTORY / "submission-spec.json")
    support = spec["scoring_support"]
    candidate = support["candidate_manifest"]
    assert support["status"] == "official" and support["submissions_open"] is True
    paths = [fx.SPEC_DIRECTORY / binding["manifest_file"] for binding in (candidate, support)]
    assert [sha256_file(p) for p in paths] == [candidate["manifest_sha256"], support["manifest_sha256"]]
    assert fx.load(paths[0])["supports"] == fx.load(paths[1])["supports"]
    assert sha256_file(fx.SPEC_DIRECTORY / spec["profile_definition"]["file"]) == spec["profile_definition"]["sha256"]
    unique = set()
    for split in spec["splits"]:
        before, after = (load_support_release(p, split["case_set_id"]) for p in paths)
        assert list(before.cases) == list(after.cases) == fx.load(fx.SPEC_DIRECTORY / split["index_file"])["case_ids"]
        assert before.cases == after.cases
        unique.update(after.cases)
    assert len(unique) == 211
    assert [s["case_count"] for s in spec["splits"]] == [71, 64, 80]
