# HiLiftAeroML native v3 quickstart

**Open for submissions to `main` on all 14 splits, in both scopes.** Use the current
[submission checkout](../../SUBMITTING.md#set-up-your-submission-branch). No HLPW6 installation or separate workshop repository is needed.

- Official scoring support: `hiliftaeroml-native-all-splits-support-v1` ([specification](submission-spec.json)).
- Numerical evaluator: `hlpw6-aiml-evaluator-v0.3.0`, immutable revision `249e111dd24c7b4e88e97269059d3bad536b2efa`. This identifies the numerical code, not the branch to submit against.

## 1. Choose one split and scope

Match the [split label](README.md#official-evaluation-labels-and-case-sets) to your training regime, even when labels share test cases:
`full`, `medium`, `scarce`, `super_scarce`, `geometry`, `geometry_medium`, `geometry_scarce`, `geometry_super_scarce`,
`single_aoa_4`, `single_aoa_12`, `single_aoa_22`, `aoa`, `deflection` or `stall`.
Use test data only for final evaluation. Cover every case in the split.

| Scope | Required native predictions | Maximum |
| --- | --- | ---: |
| `surface_only` | Surface pressure and three-component wall shear | **60/100** |
| `surface_and_volume` | Both surface fields plus volume pressure and three-component velocity | **100/100** |

Surface-only results earn zero points for volume fields and velocity profiles without reweighting. Omit unavailable raw metrics; do not fill them with zeros. An incomplete combined run cannot fall back to surface only.

## 2. Prepare and score

Run from the root of your fork checkout in Bash with Python 3.12. Replace the example ID, split, scope, name and local email. Keep each run outside the checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hiliftaeroml-pilot.txt
pilot() { python -m reference.hiliftaeroml.pilot "$@"; }
pilot list-splits
umask 077
result_id=team-model-v1
split=single_aoa_22
scope=surface_only  # or surface_and_volume
run="$HOME/hilift-review/$result_id-$split-$scope"
entry="$run/entry"
support="$run/support"
data="$HOME/hilift-data"
pilot init-entry "$entry" --split "$split" --scope "$scope" --submission-id "$result_id" \
  --method-name 'Team model' --contact-email team@example.org
```

Check the training declaration in `entry.json`. Start the [method form](CLOSED_METHOD.md) with `pilot init-method "$entry" "$run/method.json"` before inference. For an existing native ZIP, use the [ZIP instructions](LOCAL_PILOT.md#review-an-existing-pilot-result) instead of rescoring.

[Fetch and check support, run your model and export predictions](LOCAL_PILOT.md#score-your-predictions-locally). Review download estimates first. Record the actual checkpoint, compute and spatial counts. After exporting every case, finish the method form and run the following once:

```bash
pilot check-method "$entry" "$run/method.json"
pilot evaluate-entry "$entry" --support "$support" --output "$run/scored"
```

## 3. Package a native result

Choose a new output root outside the checkout and inputs. For variable non-native model sizes, add [the measured counts](LOCAL_PILOT.md#variable-model-point-counts) with `--case-counts PATH`.

```bash
profiles="$support/profiles"
new_root="$run/native-v3"
python -m reference.hiliftaeroml.pilot package "$run/scored" \
  --config "$run/method.json" --profiles "$profiles" --output "$new_root"
```

For a matching [native TC4 ZIP](LOCAL_PILOT.md#package-a-native-v3-result), use the ZIP instead of `"$run/scored"`, set `profiles="$run/compact/profiles"` after `fetch-profiles`, and add `--sha256-file PATH`. The ZIP is an input, never the submission.

## 4. Validate and open the PR

Check that packaging reports `official`. Packaging alone is not contributor validation. Copy **only** the new generated result directory into your fork, without overwriting any result. Use the same installed scoring profiles as `package`, not the result's prediction files:

```bash
result="submissions/hiliftaeroml/$result_id"
mkdir -p submissions/hiliftaeroml && mkdir "$result" && \
  cp -R "$new_root/$result/." "$result/" && \
  FLUIDSBENCH_HILIFT_PROFILES="$profiles" python scripts/validate_submission.py --contributor-stage "$result/submission.json"
```

Stop on any error. Review the generated metadata for private information. [Open one result PR](../../SUBMITTING.md#5-open-a-result-pr-when-the-dataset-is-accepting-submissions) targeting `main` with only `submissions/hiliftaeroml/<id>/`. Keep the ZIP, method form, raw fields, scoring support and work files out of the PR. Review, approval and leaderboard publication are separate from merging a result.

Only native v3 is eligible. Do not submit compact-v2 candidates, demos, `stage-review` drafts or `package-closed` rehearsals. Never relabel an old package or use a candidate dry run in place of contributor validation.
