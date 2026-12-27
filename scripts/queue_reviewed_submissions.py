"""Queue human-approved package PRs. Never check out PR code or merge directly."""

import argparse
import json
import os
import re
import subprocess
from collections import defaultdict

REPO = "FluidsBench/fluidsbench-submission"
REQUIRED = {"validate", "history-free-source"}
HOLD = {"hold", "do-not-merge", "do not merge", "manual-merge", "trusted-maintenance"}
QUERY = """
query($number:Int!) {
  repository(owner:"FluidsBench",name:"fluidsbench-submission") {
    pullRequest(number:$number) {
      id number state baseRefName headRefOid isDraft isInMergeQueue mergeable
      changedFiles reviewDecision mergeStateStatus
      labels(first:100) {pageInfo{hasNextPage} nodes{name}}
      reviewThreads(first:100) {pageInfo{hasNextPage} nodes{isResolved}}
      latestReviews(first:100) {nodes{state author{__typename} commit{oid}}}
      timelineItems(last:1,itemTypes:[REMOVED_FROM_MERGE_QUEUE_EVENT]) {nodes{__typename}}
      commits(last:1) {nodes{commit{statusCheckRollup{
        state contexts(first:100) {pageInfo{hasNextPage} nodes{
          ... on CheckRun {name status conclusion checkSuite{app{databaseId}}}
        }}
      }}}}
    }
  }
}
"""
ENQUEUE = """
mutation($pr:ID!, $head:GitObjectID!) {
  enqueuePullRequest(input:{pullRequestId:$pr,expectedHeadOid:$head}) {
    mergeQueueEntry { id }
  }
}
"""


def gh(*args, enqueue=False):
    env = os.environ.copy()
    token = env.pop("QUEUE_TOKEN", None)
    if enqueue:
        if not token:
            raise ValueError("App authentication required for queue entry")
        env["GH_TOKEN"] = token
    return json.loads(subprocess.check_output(["gh", *args], text=True, env=env))


def pages(path):
    return [item for page in gh("api", "--paginate", "--slurp", f"repos/{REPO}/{path}") for item in page]


def details(number):
    data = gh("api", "graphql", "-f", f"query={QUERY}", "-F", f"number={number}")
    return data["data"]["repository"]["pullRequest"]


def ready(pr):
    if (pr["state"] != "OPEN" or pr["baseRefName"] != "main" or pr["isDraft"] or pr["isInMergeQueue"]
            or pr["mergeable"] != "MERGEABLE" or pr["mergeStateStatus"] not in {"CLEAN", "BEHIND", "BLOCKED"}
            or pr["reviewDecision"] != "APPROVED" or pr["timelineItems"]["nodes"]):
        return False
    if (pr["labels"]["pageInfo"]["hasNextPage"] or pr["reviewThreads"]["pageInfo"]["hasNextPage"]
            or any(t["name"].casefold() in HOLD for t in pr["labels"]["nodes"])
            or any(not t["isResolved"] for t in pr["reviewThreads"]["nodes"])):
        return False
    if not any(r["state"] == "APPROVED" and (r["author"] or {}).get("__typename") == "User"
               and (r["commit"] or {}).get("oid") == pr["headRefOid"] for r in pr["latestReviews"]["nodes"]):
        return False
    rollup = pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]
    if not rollup or rollup["state"] != "SUCCESS" or rollup["contexts"]["pageInfo"]["hasNextPage"]:
        return False
    checks = [c for c in rollup["contexts"]["nodes"] if c.get("name") in REQUIRED]
    return (len(checks) == len(REQUIRED) and {c["name"] for c in checks} == REQUIRED
            and all(c["status"] == "COMPLETED" and c["conclusion"] == "SUCCESS"
                    and (c["checkSuite"]["app"] or {}).get("databaseId") == 15368 for c in checks))


def package_only(files, count):
    if not files or len(files) != count:
        return False
    changes = defaultdict(dict)
    for item in files:
        match = re.fullmatch(r"(submissions/[a-z0-9-]+/[a-z0-9-]+)/([^\r\n]+)", item["filename"])
        if not match or item["status"] not in {"added", "modified"}:
            return False
        changes[match[1]][match[2]] = item["status"]
    # New contributor package or a batch of maintainer approvals. Route all other edits manually.
    if len(changes) == 1 and all(f["status"] == "added" for f in files):
        paths = next(iter(changes.values()))
        return "submission.json" in paths and "maintainer-validation.json" not in paths
    return all(paths == {"submission.json": "modified", "maintainer-validation.json": "added"}
               for paths in changes.values())


def consider(number, apply):
    pr = details(number)
    if not ready(pr):
        return False
    files = pages(f"pulls/{number}/files?per_page=100")
    if not package_only(files, pr["changedFiles"]):
        return False
    # Re-read reviews and labels after pagination. The mutation also binds the reviewed commit.
    current = details(number)
    if current["headRefOid"] != pr["headRefOid"] or not ready(current):
        return False
    if apply:
        result = gh("api", "graphql", "-f", f"query={ENQUEUE}", "-f", f"pr={pr['id']}",
                    "-f", f"head={pr['headRefOid']}", enqueue=True)
        print("Queued", number, result["data"]["enqueuePullRequest"]["mergeQueueEntry"]["id"])
    else:
        print("Eligible", number)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    pulls = pages("pulls?state=open&base=main&per_page=100")
    failures = []
    count = 0
    for pull in pulls:
        if pull["draft"]:
            continue
        try:
            count += consider(pull["number"], args.apply)
        except (subprocess.CalledProcessError, KeyError, TypeError, IndexError, ValueError):
            failures.append(pull["number"])
    print(f"Checked {len(pulls)} PRs, {count} eligible. Queue mutations enabled: {args.apply}")
    if failures:
        raise SystemExit(f"Inspect these pull requests manually: {failures}")
