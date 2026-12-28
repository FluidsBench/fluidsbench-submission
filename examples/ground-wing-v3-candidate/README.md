# Ground-Wing schema-v3 submission package

This guide tells you how to write the two input files of `scripts/ground-wing.py package`: the package configuration and the case records. The [participant quickstart](../../benchmark-specs/ground-wing/QUICKSTART.md) gives the full command sequence. The [contract](../../benchmark-specs/ground-wing/README.md) gives the data, the split and the scoring rules.

The package is for a result of real model inference on one complete official split. Do not make predictions from the test ground truth.

## 1. Files in this folder

| File | Content |
|---|---|
| `entry.template.json` | The entry description for `validate-entry` and `evaluate-entry`. |
| `package-config.template.json` | The package configuration: model, methodology, compute, checkpoints, discretization and release bindings. |
| `spatial-discretization.example.json` | A complete `spatial_discretization` block for a `surface_and_volume` model on `drag_outlier`. |

## 2. Write the package configuration

```bash
cp examples/ground-wing-v3-candidate/package-config.template.json /path/to/package-config.json
```

Replace each `__REPLACE_...__` value with the real value of your method. Do not change the `release_bindings` block. The tool compares it with the scoring support and the profile ground truth of the evaluation.

Obey these rules. The package command stops if a rule fails.

- **IDs.** `split_id`, `prediction_scope` and `submission_id` must be the same as in `entry.json`. The `submission_id` is the `result_revision.series_id`, followed by `-v` and the `version`, for example `ground-wing-my-model-stratified-v1`.
- **ID characters.** Start an ID with a lowercase letter or a digit. Use only lowercase letters, digits, `.`, `_` and `-`. Do not use spaces or `/` in component IDs.
- **Inference attestation.** Set `scope` to `all_declared_cases_and_surface_volume_fields` for `surface_and_volume`, or to `all_declared_cases_and_surface_fields` for `surface_only`.
- **Predicted fields.** List each field that `methodology-contract.json` requires for your prediction scope.
- **Compute.** In each training stage, `aggregate_device_hours` must not be more than `max_concurrent_device_count` × `campaign_wall_time_hours`. Use the measured values. Calculate the device-hours from the same wall time that you report, before you round. Do not round a value up.
- **Components.** Each architecture component must be in the `component_ids` of at least one training stage, also a component without learned parameters. The [participant guide](../../benchmark-specs/ground-wing/PARTICIPANT_GUIDE.md#give-a-reproducible-method-record) gives the rule.
- **Inference compute.** `case_count` is the number of test cases in the split: 71 for `stratified`, 64 for `drag_outlier` and 80 for `interpolated`.
- **Checkpoints.** Give the SHA-256 of each checkpoint file that the model loads. Give the same files to the package command with `--checkpoint ID=PATH`. The tool compares the SHA-256 values. The publication of the checkpoint files is optional.
- **Code.** If you give `code_url`, also give `reproducibility.code` with `repository_url`, `commit` and `license_spdx`. The `code_url` must be the same as `repository_url`. If you do not publish the code, remove `code_url`.
- **Data use.** Keep `public_test_data_use: "evaluation_only"`.

### The spatial discretization block

The `spatial_discretization` block tells how the model samples the geometry in training and in inference. The template has only placeholders for this block. [`spatial-discretization.example.json`](spatial-discretization.example.json) gives a complete block. Copy it, and replace each description and count with the values of your model.

- `training` and `inference` give one record for each input, supervision and output of the model. Set `"used": false` for a part that the model does not use.
- Give a `case_record_id` to each input that the model uses in inference. Each output in `direct_outputs` has an `id`. The case records use these IDs, in the same order.
- For the native outputs, set `native_comparison.status` to `reported` and give the native counts. A count that changes with the case has `"kind": "per_case"` with the minimum, the median and the maximum over the split.
- `mappings` has one record for each scored support of your scope. Set `extrapolation_policy` to `forbidden`. For the force and profile supports, use `"kind": "reference_rule"` with the generator ID and version from the [support manifest](../../benchmark-specs/ground-wing/scoring-support/ground-wing-native-support-v1-candidate/manifest.json).

## 3. Write the case records

`discretization-cases.jsonl` has one JSON object on each line, one for each test case, in the order of `benchmark-specs/ground-wing/splits/<split-id>.json`. Each object gives the case ID and the inference discretization of the case:

```json
{"case_id": "run_0156_3030", "inference": {
  "inputs": [{"id": "surface-geometry-input", "entity_counts": [{"entity": "points", "count": 20000}], "domain": {"kind": "full_dataset_domain"}}],
  "direct_outputs": [
    {"id": "surface-output", "entity_counts": [{"entity": "cells", "count": 1323004}],
     "native_entity_counts": [{"entity": "cells", "count": 1323004}], "native_fractions": [{"entity": "cells", "fraction": 1.0}],
     "domain": {"kind": "full_dataset_domain"}},
    {"id": "volume-output", "entity_counts": [{"entity": "points", "count": 32477186}],
     "native_entity_counts": [{"entity": "points", "count": 32477186}], "native_fractions": [{"entity": "points", "fraction": 1.0}],
     "domain": {"kind": "full_dataset_domain"}}],
  "mappings": [
    {"support_id": "ground_wing_surface_native_cells", "source_output_id": "surface-output", "support_count": 1323004,
     "scored_count": 1323004, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0},
    {"support_id": "ground_wing_volume_native_points", "source_output_id": "volume-output", "support_count": 32477186,
     "scored_count": 32477186, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0},
    {"support_id": "ground-wing-force-coefficients-v1", "source_output_id": "surface-output", "support_count": 1,
     "scored_count": 1, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0},
    {"support_id": "ground-wing-cp-cut-profiles-v1", "source_output_id": "surface-output", "support_count": 22009,
     "scored_count": 22009, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0},
    {"support_id": "ground-wing-velocity-profiles-v1", "source_output_id": "volume-output", "support_count": 6172,
     "scored_count": 6172, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0}]}}
```

The example is on more than one line for clarity. In the file, each record is on one line.

- `inputs` gives the entities that the model reads, for example the number of sampled surface points.
- `direct_outputs` gives the entities that the model predicts, and the fraction of the native entities that they cover.
- `mappings` gives one record for each scored support of your scope. Use the support IDs and the counts of this table:

  | `support_id` | Scope | Content | `source_output_id` in the example |
  |---|---|---|---|
  | `ground_wing_surface_native_cells` | both | The polygons of the VTP file | `surface-output` |
  | `ground_wing_volume_native_points` | `surface_and_volume` | The VTU points inside the training box | `volume-output` |
  | `ground-wing-force-coefficients-v1` | both | The force coefficients. The count is 1. | `surface-output` |
  | `ground-wing-cp-cut-profiles-v1` | both | The samples of the 39 Cp cuts | `surface-output` |
  | `ground-wing-velocity-profiles-v1` | `surface_and_volume` | The samples of the 117 ground-gap lines and the 2 wake lines | `volume-output` |

- The scoring support gives the count of each support for each case. The file is `benchmark-specs/ground-wing/scoring-support/ground-wing-native-support-v1-candidate/case-sets/<split-id>/chunk-000.json`. Use the `entity_count` of each record in `support_instances`. For example, this command shows the counts of `stratified`:

  ```bash
  python -c 'import json; d=json.load(open("benchmark-specs/ground-wing/scoring-support/ground-wing-native-support-v1-candidate/case-sets/stratified/chunk-000.json"))
  for c in d["cases"]: print(c["case_id"], {s["support_id"]: s["entity_count"] for s in c["support_instances"]})'
  ```
- The input and output IDs must agree with the IDs in the `spatial_discretization` block of the package configuration, in the same order. The [spatial discretization block](#the-spatial-discretization-block) gives the rules.

## 4. Make, check and submit the package

```bash
python scripts/ground-wing.py package --evaluation-root evaluation/evaluation \
  --config /path/to/package-config.json --discretization-cases /path/to/discretization-cases.jsonl \
  --checkpoint my-checkpoint=/path/to/model.ckpt \
  --output submissions/ground-wing/YOUR_SUBMISSION_ID
python scripts/ground-wing.py verify-package submissions/ground-wing/YOUR_SUBMISSION_ID
python scripts/validate_submission.py --contributor-stage submissions/ground-wing/YOUR_SUBMISSION_ID
```

Put only the new `submissions/ground-wing/YOUR_SUBMISSION_ID/` folder in a pull request to `main`. [Submitting a result](../../SUBMITTING.md) gives the review process. Do not add approval records, registration files or leaderboard feeds to the pull request. The maintainers add them.
