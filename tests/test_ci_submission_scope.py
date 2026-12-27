"""Package-only PR routing, including the workflow's Git-free source archive."""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import ci_submission_scope as scope
from scripts import validate_submission as validator

PACKAGE = "submissions/airfrans/one-v1"
OTHER = "submissions/ahmedml/two-v1"


def write(root, name, value="{}"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


@pytest.fixture
def proposed(tmp_path, monkeypatch):
    """Build a PR with a changed profile and a new submission on another dataset."""
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=ci@example.org",
             "-c", "commit.gpgsign=false", *args], cwd=source, text=True
        ).strip()

    git("init", "-q", "-b", "main")
    write(source, PACKAGE + "/submission.json")
    write(source, PACKAGE + "/profiles/chunk.json")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("checkout", "-qb", "topic")
    write(source, PACKAGE + "/profiles/chunk.json", "[]")
    write(source, OTHER + "/submission.json")
    write(source, OTHER + "/metrics/cases.json")
    git("add", ".")
    git("commit", "-qm", "two packages")
    head = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")
    git("merge", "--no-ff", "-qm", "PR merge", "topic")
    event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_BASE_REF", "main")
    monkeypatch.setenv("GITHUB_SHA", git("rev-parse", "HEAD"))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(write(tmp_path, "event.json", json.dumps(event))))
    diff = tmp_path / "diff"
    diff.write_bytes(scope.capture(source))
    return source, diff


def test_multiple_packages_in_merge_and_archive(proposed, tmp_path):
    source, diff = proposed
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth=2", source.as_uri(), str(shallow)], check=True)
    assert scope.capture(shallow) == diff.read_bytes()
    archive = tmp_path / "archive"
    for name in (PACKAGE, OTHER):
        write(archive, name + "/submission.json")
    assert not (archive / ".git").exists()
    for root in (source, archive):
        assert scope.changed_packages(root, diff) == sorted([root / PACKAGE, root / OTHER])
    (archive / PACKAGE / "submission.json").unlink()
    assert scope.changed_packages(archive, diff) is None


def test_wrong_commit_or_parents_never_narrow_checks(proposed, monkeypatch, tmp_path):
    source, diff = proposed
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(write(tmp_path, "wrong.json")))
    assert scope.capture(source) == b""
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    assert scope.capture(source) == b""
    assert scope.changed_packages(source, diff) is None


def test_diff_truncated_between_packages_runs_full_checks(proposed):
    source, diff = proposed
    first_record = diff.read_bytes().split(b"\0", 2)[:2]
    diff.write_bytes(b"\0".join(first_record) + b"\0")
    assert scope.changed_packages(source, diff) is None


@pytest.mark.parametrize("event,base", [
    ("merge_group", "main"), ("push", "main"), ("pull_request", "dev"),
    ("pull_request_target", "main"), ("workflow_dispatch", "main"),
])
def test_other_events_always_run_full_checks(proposed, monkeypatch, event, base):
    source, diff = proposed
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_BASE_REF", base)
    assert scope.capture(source) == b""
    assert scope.changed_packages(source, diff) is None


@pytest.mark.parametrize("edited", [
    b"", b"truncated", b":100644 100644 bad bad M\0submissions/airfrans/one-v1/metadata\0",
    b":100644 000000 %s %s D\0submissions/airfrans/one-v1/profiles/chunk.json\0",
    b":000000 120000 %s %s A\0submissions/airfrans/one-v1/link\0",
    b":100644 100644 %s %s M\0scripts/validate_submission.py\0",
    b":100644 100644 %s %s M\0benchmark-specs/airfrans/submission-spec.json\0",
    b":100644 100644 %s %s M\0submissions/airfrans/one-v1/bad\nname\0",
])
def test_deleted_shared_or_malformed_diff_is_full(proposed, edited):
    source, diff = proposed
    if b"%s" in edited:
        edited = edited % (b"1" * 40, b"2" * 40)
    diff.write_bytes(edited + diff.read_bytes() if edited else b"")
    assert scope.changed_packages(source, diff) is None


def test_unchanged_package_can_still_conflict(tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    document = json.dumps({"submission_id": "same-v1"})
    original = write(tmp_path, PACKAGE + "/submission.json", document)
    changed = write(tmp_path, OTHER + "/submission.json", document)
    calls = []

    def validate_one(path, **kwargs):
        calls.append(path)
        return [], {"cases": 1, "series": 2}

    monkeypatch.setattr(validator, "validate_submission_file", validate_one)
    monkeypatch.setattr(validator, "manifest_with_benchmark_contract", lambda manifest: manifest)
    errors, totals = validator.validate_many(
        [changed.parent], manifest={"version": "test"}, check_all_metadata=True
    )
    assert calls == [changed] and totals["submissions"] == 1
    assert any("duplicate submission_id" in error for error in errors)
    assert original not in calls


def test_only_unrelated_integrations_are_omitted(proposed, monkeypatch):
    root, diff = proposed
    args = scope.regression_args(root, diff)
    assert set(args) == {
        "--ignore=tests/test_drivaerml_dev_workflow.py",
        "--ignore=tests/test_hiliftaeroml_pilot_closed.py",
        "--ignore=tests/test_hiliftaeroml_closed_profiles.py",
    }
    for event in ["push", "merge_group", "workflow_dispatch"]:
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        assert scope.regression_args(root, diff) == []


def test_ambiguous_or_unknown_dataset_gets_all_tests(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_BASE_REF", "main")
    assert scope.regression_args(tmp_path, tmp_path / "absent") == []
    monkeypatch.setattr(scope, "changed_packages", lambda *_: [tmp_path / "future/new"])
    assert scope.regression_args(tmp_path, tmp_path / "diff") == []
