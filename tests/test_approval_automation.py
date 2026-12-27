"""Approval batches and automatic queue entry must fail closed."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from scripts import approval_batch as batch
from scripts import queue_reviewed_submissions as queue


def package(root, name="one-v1"):
    directory = root / "submissions" / "airfrans" / name
    directory.mkdir(parents=True)
    (directory / "submission.json").write_text(json.dumps({"submission_id": name, "dataset_id": "airfrans"}))
    return str(directory.relative_to(root))


def test_explicit_paths_only_and_stable_batch(tmp_path):
    a, b = package(tmp_path), package(tmp_path, "two-v1")
    assert batch.resolve(tmp_path, a) == [a]
    assert batch.identifier([a]) == "one-v1"
    assert batch.resolve(tmp_path, f"{b}, {a}") == batch.resolve(tmp_path, f"{a}\n{b}") == [a, b]
    assert batch.identifier([a, b]) != batch.identifier([a, "submissions/airfrans/other"])
    for invalid in ("", a + ",", f"{a},{a}", a + ",../other", "submissions/*/*", a + "/extra",
                    a + ",submissions/airfrans/missing", a + "; exit", "submissions/airfrans/../../other"):
        with pytest.raises(ValueError):
            batch.resolve(tmp_path, invalid)


def test_rejects_indirect_inconsistent_or_approved_packages(tmp_path):
    a, b = package(tmp_path), package(tmp_path, "two-v1")
    path = tmp_path / b
    (path / "maintainer-validation.json").write_text("{}")
    with pytest.raises(ValueError):
        batch.resolve(tmp_path, f"{a},{b}")
    (path / "maintainer-validation.json").unlink()
    (path / "submission.json").write_text(json.dumps({"dataset_id": "airfrans", "submission_id": "wrong"}))
    with pytest.raises(ValueError):
        batch.resolve(tmp_path, b)
    (path / "submission.json").unlink()
    (path / "submission.json").symlink_to(tmp_path / a / "submission.json")
    with pytest.raises(ValueError):
        batch.resolve(tmp_path, b)


def connection(*nodes):
    return {"nodes": list(nodes), "pageInfo": {"hasNextPage": False}}


def ready_pr():
    checks = connection(*[{"name": name, "status": "COMPLETED", "conclusion": "SUCCESS",
                           "checkSuite": {"app": {"databaseId": 15368}}} for name in queue.REQUIRED])
    review = {"author": {"__typename": "User"}, "state": "APPROVED", "commit": {"oid": "reviewed"}}
    return {"id": "pr-id", "state": "OPEN", "baseRefName": "main", "isDraft": False,
            "headRefOid": "reviewed", "isInMergeQueue": False, "changedFiles": 1,
            "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN", "reviewDecision": "APPROVED",
            "timelineItems": connection(), "labels": connection(), "reviewThreads": connection(),
            "latestReviews": connection(review),
            "commits": connection({"commit": {"statusCheckRollup": {"state": "SUCCESS", "contexts": checks}}})}


@pytest.mark.parametrize("field,value", [
    ("state", "CLOSED"), ("baseRefName", "dev"), ("isDraft", True), ("isInMergeQueue", True),
    ("mergeable", "UNKNOWN"), ("mergeStateStatus", "DIRTY"), ("reviewDecision", "REVIEW_REQUIRED"),
    ("timelineItems", connection({"__typename": "RemovedFromMergeQueueEvent"})),
    ("labels", connection({"name": "hold"})), ("reviewThreads", connection({"isResolved": False})),
    ("latestReviews", connection()), ("headRefOid", "new"),
])
def test_unready_pr_is_never_queued(field, value):
    pr = ready_pr()
    assert queue.ready(pr)
    pr[field] = value
    assert not queue.ready(pr)


def test_requires_current_human_review_and_both_actions_checks():
    pr = ready_pr()
    pr["latestReviews"]["nodes"][0]["author"]["__typename"] = "Bot"
    assert not queue.ready(pr)
    for change in ("incomplete", "missing", "wrong-source", "skipped"):
        pr = ready_pr()
        checks = pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]["contexts"]
        if change == "incomplete":
            checks["pageInfo"]["hasNextPage"] = True
        elif change == "missing":
            checks["nodes"].pop()
        elif change == "wrong-source":
            checks["nodes"][0]["checkSuite"]["app"]["databaseId"] = 0
        else:
            checks["nodes"][0]["conclusion"] = "SKIPPED"
        assert not queue.ready(pr)


def test_batch_and_contributor_scopes():
    def change(name, status="added"):
        return {"filename": name, "status": status}
    files = [change("submissions/airfrans/example/submission.json")]
    assert queue.package_only(files, 1)
    assert not queue.package_only(files, 2)
    assert not queue.package_only(files + [change("scripts/manage_leaderboard.py")], 2)
    assert not queue.package_only([change(files[0]["filename"], "removed")], 1)
    approvals = [change(f"submissions/airfrans/{name}/{file}", status) for name in ("a", "b")
                 for file, status in (("maintainer-validation.json", "added"), ("submission.json", "modified"))]
    assert queue.package_only(approvals, 4)
    assert not queue.package_only(approvals[:-1], 3)


def test_reviewed_head_is_rechecked_and_bound(monkeypatch):
    first = ready_pr()
    current = deepcopy(first)
    mutate = Mock(return_value={"data": {"enqueuePullRequest": {"mergeQueueEntry": {"id": "queue-id"}}}})
    monkeypatch.setattr(queue, "gh", mutate)
    monkeypatch.setattr(queue, "pages", lambda _: [{"filename": "submissions/airfrans/a/submission.json",
                                                   "status": "added"}])
    monkeypatch.setattr(queue, "details", Mock(side_effect=[first, current] * 3))
    assert queue.consider(10, False)
    mutate.assert_not_called()
    current["headRefOid"] = "new"
    assert not queue.consider(10, True)
    mutate.assert_not_called()
    current["headRefOid"] = "reviewed"
    assert queue.consider(10, True)
    mutate.assert_called_once()
    assert "head=reviewed" in mutate.call_args.args
    assert mutate.call_args.kwargs == {"enqueue": True}
    assert "expectedHeadOid" in queue.ENQUEUE
