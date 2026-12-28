"""Test private result directories independently of the scoring workspace."""

from pathlib import Path

import pytest

from reference.hiliftaeroml.pilot.closed import package_closed, validate_closed
from reference.hiliftaeroml.pilot.contracts import ContractError
from reference.hiliftaeroml.pilot.demo import create_demo
from reference.hiliftaeroml.pilot.evaluation import evaluate_entry
from reference.hiliftaeroml.pilot.jsonio import read_json, sha256_file, write_json


@pytest.mark.parametrize("scope, maximum, count", [("surface_only", 60, 20), ("surface_and_volume", 100, 29)])
def test_private_round_trip(tmp_path, scope, maximum, count):
    source = tmp_path / "demo"
    create_demo(source, scope, error=0.03)
    scored = source / "scored"
    original = evaluate_entry(source / "entry", source / "support", scored, demonstration=True)
    target = tmp_path / "private"
    with pytest.raises(ContractError, match="--config"):
        package_closed(scored, target)
    assert not target.exists()
    report = package_closed(scored, target, demo=True)
    root = Path(report.pop("result_directory"))
    assert root == target / "submissions/hiliftaeroml/demo-v1"
    with pytest.raises(FileExistsError):
        package_closed(scored, target, demo=True)
    source.rename(tmp_path / "unavailable")
    assert validate_closed(root, demo=True) == report
    assert 0 < report["overall_score"] < maximum
    assert report["overall_score"] == pytest.approx(original["metric_values"]["overall_score"])
    assert report["ready_for_pr"] is False and report["demonstration"] is True
    assert not (root / "discretization.json").exists()
    assert all(b"demo@example.invalid" not in p.read_bytes() for p in root.rglob("*.json"))
    main = read_json(root / "submission.json")
    assert main["participant"] is None and len(main["metric_values"]) == count
    assert ("velocity_profile_r2" in main["metric_values"]) == (count == 29)
    with pytest.raises(ContractError, match="demonstration"):
        validate_closed(root, profiles=tmp_path / "missing")
    extra = root / "approval.json"
    extra.write_text("{}")
    with pytest.raises(ContractError, match="inventory"):
        validate_closed(root, demo=True)
    extra.unlink()
    extra.symlink_to(root / "submission.json")
    with pytest.raises(ContractError, match="symbolic link"):
        validate_closed(root, demo=True)
    extra.unlink()
    # A superficially consistent set of file digests must not bypass replay.
    metrics = root / "metrics/cases.json"
    data = read_json(metrics)
    first = data["cases"][0]["case_id"]
    data["absolute_sums"][first]["surface_pressure"]["absolute_error"] *= 2
    write_json(metrics, data)
    with pytest.raises(ContractError, match="evaluation-evidence"):
        validate_closed(root, demo=True)
    evidence = root / "evaluation-evidence.json"
    doc = read_json(evidence)
    doc["sha256"]["metrics/cases.json"] = sha256_file(metrics)
    write_json(evidence, doc)
    main["evaluation_evidence_sha256"] = sha256_file(evidence)
    write_json(root / "submission.json", main)
    with pytest.raises(ContractError, match="surface_pressure_rel_l1"):
        validate_closed(root, demo=True)
