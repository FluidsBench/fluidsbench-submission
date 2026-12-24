# HiLiftAeroML local scoring pilot

**Closed rehearsal only. Do not open a result PR.** This workflow checks real predictions against native CFD and prepares private review files. It does not certify the candidate evaluator, approve a release or upload anything. It requires only this FluidsBench checkout, not another workshop repository or a dashboard.

For a full private submission test, see [CLOSED_TEST.md](../../CLOSED_TEST.md) and the [method form guide](CLOSED_METHOD.md). `package-closed` and `validate-closed` use a separate private format. `stage-review` remains a draft-only inspection tool.

Choose [one of 14 official labels](README.md#official-evaluation-labels-and-case-sets) matching training. Cover every test case in one declared scope.

| Scope | Required predictions | Maximum overall score |
|---|---|---:|
| `surface_only` | Surface pressure and three-component wall shear | **60/100** |
| `surface_and_volume` (default) | Surface fields plus volume pressure and three-component velocity | **100/100** |

Both scopes use the [same fixed weights](pilot-scopes-v1.json) and 100-point scale within a split. A perfect surface-only run earns 25 points for surface fields, 25 for the integrated forces and 10 for Cp cuts. Volume fields and velocity profiles earn zero points; the other weights do not increase. Missing raw metrics display **Not submitted** in the HTML report and are omitted from the FluidsBench draft, not replaced by zeros. A partial full-scope run is never downgraded automatically.

Keep raw outputs, training and inference records, receipts, the model, and contact details private.

## Set up and plan

From this checkout's root in a Bash shell, use Python 3.12. The local pilot environment is separate from the historical candidate evaluator lock. No PhysicsNeMo, VTK or GPU is required for scoring.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hiliftaeroml-pilot.txt
pilot() { python -m reference.hiliftaeroml.pilot "$@"; }
pilot list-splits
umask 077
scope=surface_only  # or surface_and_volume
run="$HOME/hilift-review/team-model-v1-single_aoa_22-$scope"
entry="$run/entry"
support="$run/support"
data="$HOME/hilift-data"
pilot init-entry "$entry" --split single_aoa_22 --scope "$scope" --submission-id team-model-v1 \
    --method-name 'Team model' --contact-email team@example.org
```

Edit the example ID, name and local contact. Confirm the training declaration in `entry.json` before scoring. The default is from scratch on official training data. Use a different run directory for each method, scope and split. To check installation without downloading any data:

```bash
pilot demo "$run/demo" --scope "$scope"
pilot evaluate-entry "$run/demo/entry" --support "$run/demo/support" \
    --output "$run/demo/scored" --demonstration
```

Demos do not qualify for review. To check a received native TC4 ZIP without rescoring full fields, skip to **Review an existing pilot result** below.

## Record the model and compute

```bash
pilot init-method "$entry" "$run/method.json"
pilot check-method "$entry" "$run/method.json"
```

The first check should fail until you replace the placeholders with real information. Only if true and authorized, confirm `access: public`, `public_test_data_use: evaluation_only` and the result data license (e.g. `CC-BY-4.0`). Review all hardware and training defaults. Record the exact loaded checkpoint hashes, training stages, parameter counts, inference time and resources, direct outputs and mapping back to native points. Collect measurements **during** the run. Use the [participant guide](PARTICIPANT_GUIDE.md) and [methodology](../../METHODOLOGY.md). The preflight checks declarations, not the underlying experiment or publishing rights.

## Score your predictions locally

```bash
pilot fetch-data "$entry" "$data" --dry-run
pilot fetch-support "$entry" "$support" --data "$data" --dry-run
```

Review the byte estimates first. The complete split can be many terabytes. Reuse matching native VTUs under `$data/<case_id>/` or `$data/`. Otherwise run `pilot fetch-data "$entry" "$data"` to stage verified archives. Install support and check it:

```bash
pilot fetch-support "$entry" "$support" --data "$data"
pilot check-support "$entry" --support "$support"
```

These commands can take `--case geo_LHC006_AoA_22` for an initial check. Repeat without the filter before scoring a complete split. Support uses the [FluidsBench compact-v3 release](https://github.com/FluidsBench/fluidsbench-submission/releases/tag/hiliftaeroml-compact-profiles-v3), FluidsBench native stencils, and the pinned NVIDIA dataset. The distribution format v3 is distinct from the compact-v2 participant prediction encoding and the schema-v3 result format.

Run your model independently. Surface-only runs need no volume VTU, volume predictions or velocity profile. Shared reference and stencil archives can still contain both domains. For each case prepare zero-padded, ordered NPZ chunks per domain with exactly three arrays: `raw_point_ids` (int64, N, original zero-based VTU point IDs), `pressure` (float32, N, `(P-p_inf)/q_inf`), and `wall_shear` (surface, float32 N×3, `tau_wall/q_inf`) or `velocity` (volume, float32 N×3, `U/|U_inf|`). Use the installed reference recipe. IDs must increase across chunks; include every surface point, even those with zero area. For the combined scope, skip only volume rows with **raw reference** Float32 `avg(P) == 0`. Do not renumber. For example, with predictions under `$run/outputs`:

```bash
case_id=geo_LHC006_AoA_22
domains=(surface)
if [ "$scope" = surface_and_volume ]; then domains+=(volume); fi
for domain in "${domains[@]}"; do
  python -m reference.hiliftaeroml.pilot.export_predictions --entry "$entry" \
    --case-id "$case_id" --domain "$domain" "$run/outputs/$case_id/$domain"-*.npz || break
done
pilot evaluate-case "$entry" "$case_id" --support "$support" --output "$run/first-case"
```

Repeat the export loop for each remaining case listed in `entry.json`. Then:

```bash
pilot evaluate-entry "$entry" --support "$support" --output "$run/scored"
pilot report "$run/scored" --support "$support" --output "$run/local.html"
pilot stage-review "$run/scored" --profiles "$support/profiles" \
    --config "$run/method.json" --output "$run/review"
```

Use `--resume` with `evaluate-entry` only for unchanged inputs. The intermediate scored directory preserves the original native numerical evidence. The local report and mapped review metrics convert dimensional errors to Pa and m/s once. Composite scores, relative errors and coefficients are not rescaled.

## Review an existing pilot result

For a current TC4 pilot ZIP in either scope with a versioned ID (such as `team-model-v1`), initialize an entry for the same split and scope as above to select the compact files. This does not require VTUs. Use the original ZIP and its checksum, never repackage a prior contract. The embedded declaration is authoritative for review.

```bash
pilot fetch-profiles "$entry" "$run/compact"
pilot audit --profiles "$run/compact/profiles" --split single_aoa_22
pilot stage-review "$run/submission.zip" --checksum "$run/submission.zip.sha256" \
    --profiles "$run/compact/profiles" --output "$run/review-from-zip"
```

`audit` exercises deliberately perturbed profile controls, not the participant's model. `stage-review` verifies the received package, recomputes profile metrics and checks case statistics, force coefficients and the composite. It cannot infer the original full fields or certify native execution from a ZIP. Success means the private draft was written, not that validation passed. Inspect `review.json`, the draft SI case metrics and the prediction-only chunks. Without `--config` it also produces an incomplete method form. Never commit these review files. Choose a fresh output directory for each attempt.

## Before a public result PR

Surface-only drafts contain Cp-only prediction chunks, not the older two-array compact-v2 format. The public profile distribution and pilot support do not replace the old candidate's release bindings. The [candidate assembler](../../examples/hiliftaeroml-v3-candidate/README.md) still requires genuine native receipts and exact load evidence. The pilot's coordinate regions are for local review only; they cannot be relabelled as the older regional definition. There is no approved participant profile index or `submission.json` in this rehearsal. A full checkpoint rehearsal, evaluator and support review, final schema-v3 validation and explicit activation are still required. Once open, follow [SUBMITTING.md](../../SUBMITTING.md): one new versioned result directory per PR, not a ZIP.
