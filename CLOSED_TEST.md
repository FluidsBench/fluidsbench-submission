# Test a HiLiftAeroML result for FluidsBench

**Private trial. Do not push, email a ZIP or open a GitHub PR.** Run inference yourself, score locally against reference CFD, then rehearse adding **one new result directory**. No HLPW6 installation, cluster access or hosted dashboard is needed. This kit uses `package-closed` and `validate-closed`, not the separate [public-v3 preview](benchmark-specs/hiliftaeroml/LOCAL_PILOT.md#public-v3-preview). Public intake remains closed.

## 1. Install from the private kit

Use Linux, Python 3.12, Bash and Git. Put the archive and checksum together. From their directory:

```bash
umask 077
sha256sum -c hiliftaeroml-closed.tar.gz.sha256 && mkdir hilift-kit && \
  tar -xzf hiliftaeroml-closed.tar.gz -C hilift-kit && cd hilift-kit
```

Stop on errors. If working from the development checkout instead, start at its root. Run the remaining commands from the kit or checkout root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hiliftaeroml-pilot.txt
pilot() { python -m reference.hiliftaeroml.pilot "$@"; }
pilot list-splits
```

## 2. Rehearse offline first

After installation, this tiny example requires no downloads. The example checks the evaluator, score caps, package, independent validation and Git staging, **not** your model or methodology. It uses a separate demo identity and no participant declaration.

```bash
(
  set -e
  umask 077
  trial=$(mktemp -d "$HOME/hilift-demo.XXXXXXXX")
  echo "Private examples: $trial"
  for scope in surface_only surface_and_volume; do
    d="$trial/$scope"
    pilot demo "$d" --scope "$scope"
    pilot evaluate-entry "$d/entry" --support "$d/support" --output "$d/scored" --demonstration
    pilot package-closed "$d/scored" --output "$d/rehearsal" --demonstration
    pilot validate-closed "$d/rehearsal/submissions/hiliftaeroml/demo-v1" --demonstration
    bash scripts/rehearse_hiliftaeroml.sh "$d/rehearsal" --demonstration
  done
)
```

Expect `closed_test_passed`, `ready_for_pr: false`, 2 synthetic cases, and scores of **60/100 surface only** and **100/100 combined**, up to rounding. Volume fields and velocity profiles earn zero points when absent; the remaining weights do not increase. Never use `--demonstration` for a real result.

## 3. Test your actual checkpoint

1. Follow [local scoring](benchmark-specs/hiliftaeroml/LOCAL_PILOT.md) from **Set up and plan** through `evaluate-entry` and `report` (skip repeating installation and demos). Pick the official split that matches training, a versioned ID such as `team-model-v1`, and a single scope. Use a new private `$run` **outside the kit**. Check download sizes before fetching. `stage-review` is optional and produces drafts only.
2. Generate the [method form](benchmark-specs/hiliftaeroml/CLOSED_METHOD.md) before inference. Review training declarations, measure inference and record the actual checkpoint hash and mappings. Complete the form honestly. An unfilled form fails; if you lack evidence or rights, stop at private review and report the blocker. Do not copy an example declaration.
3. Evaluate all cases and every required original point ID. Surface-only needs surface pressure and wall shear. Combined additionally needs pressure and velocity on every valid volume point. No automatic fallback. Preserve the entry, support and scored directories locally.
4. With `$entry`, `$run` and `$support` still set from the guide, run:

```bash
pilot check-method "$entry" "$run/method.json"
pilot package-closed "$run/scored" --profiles "$support/profiles" \
  --config "$run/method.json" --output "$run/rehearsal"
```

Use a **new** output directory each time. If you already have a matching current native TC4 ZIP, use [Review an existing pilot result](benchmark-specs/hiliftaeroml/LOCAL_PILOT.md#review-an-existing-pilot-result) to fetch profiles and generate a draft method from the embedded entry. Complete that form, use `"$run/submission.zip" --checksum "$run/submission.zip.sha256"` instead of `"$run/scored"`, and set `support="$run/compact"` for packaging and verification. No rescoring or VTU download is needed for this route. Do not edit an older ZIP to make it eligible.

## 4. Check the exact handoff

```bash
result_id=team-model-v1   # replace with your actual submission_id
result="$run/rehearsal/submissions/hiliftaeroml/$result_id"
pilot validate-closed "$result" --profiles "$support/profiles"
bash scripts/rehearse_hiliftaeroml.sh "$run/rehearsal" --profiles "$support/profiles"
```

The script stages the tree in a disposable **local** Git repository with no remote. It checks for additions only, exports the Git index, and validates the exported copy. No commit or upload. Expect the same score, case count, scope, split and `submission_sha256` as packaging. `ready_for_pr` must remain **false**. Check the reported score against the local report.

For a second reviewer, privately share **only** `rehearsal/submissions/hiliftaeroml/<id>/` with its parent layout, and the printed `submission_sha256` separately, after reviewing the content and permissions. The reviewer uses this same kit, a matching `init-entry` split/scope and `pilot fetch-profiles "$entry" "$run/compact"`, then the commands above with `support="$run/compact"`. Confirm the digest separately: hashes check consistency, not authorship.

The folder contains the declared participant and methodology in `submission.json`, `discretization.json`, `evaluation-evidence.json`, `metrics/cases.json`, and prediction-only profile chunks and NPZ files under `profiles/`. It includes scalar coefficient pairs and aggregate statistics, **not** field truth, model weights, the private entry contact, full fields, or local reports. Check your own free text and URLs for private information. Keep the rest of the workspace local.

Report the split, scope, case count, score, digest and any failed step to the trial coordinator privately. Verification replays the statistics, coefficient errors, scores and compact profiles; it does not rerun inference, authenticate training or verify raw surface loads from a result folder. Public release review and acceptance remain separate.
