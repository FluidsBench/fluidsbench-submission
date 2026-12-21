# Ground-Wing schema-v3 submission package

This guide tells you how to write the two input files of `scripts/ground-wing.py package`: the package configuration and the case records. The [participant quickstart](../../benchmark-specs/ground-wing/QUICKSTART.md) gives the full command sequence. The [contract](../../benchmark-specs/ground-wing/README.md) gives the data, the split and the scoring rules.

The package is for a result of real model inference on one complete official split. Do not make predictions from the test ground truth.

## 1. Files in this folder

| File | Content |
|---|---|
| `entry.template.json` | The entry description for `validate-entry` and `evaluate-entry`. |
| `package-config.template.json` | The package configuration: model, methodology, compute, checkpoints, discretization and release bindings. |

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
- **Compute.** In each training stage, `aggregate_device_hours` must not be more than `max_concurrent_device_count` × `campaign_wall_time_hours`. Use the measured values. Do not round a value up.
- **Inference compute.** `case_count` is the number of test cases in the split: 71 for `stratified`, 64 for `drag_outlier` and 80 for `interpolated`.
- **Checkpoints.** Give the SHA-256 of each checkpoint file that the model loads. Give the same files to the package command with `--checkpoint ID=PATH`. The tool compares the SHA-256 values. The publication of the checkpoint files is optional.
- **Code.** If you give `code_url`, also give `reproducibility.code` with `repository_url`, `commit` and `license_spdx`. The `code_url` must be the same as `repository_url`. If you do not publish the code, remove `code_url`.
- **Data use.** Keep `public_test_data_use: "evaluation_only"`.

## 3. Write the case records

`discretization-cases.jsonl` has one JSON object on each line, one for each test case, in the order of `benchmark-specs/ground-wing/splits/<split-id>.json`. Each object gives the case ID and the inference discretization of the case:

```json
{"case_id": "run_0156_3030", "inference": {
  "inputs": [{"id": "surface-geometry-input", "entity_counts": [{"entity": "points", "count": 20000}], "domain": {"kind": "full_dataset_domain"}}],
  "direct_outputs": [{"id": "surface-output", "entity_counts": [{"entity": "cells", "count": 1323004}],
    "native_entity_counts": [{"entity": "cells", "count": 1323004}], "native_fractions": [{"entity": "cells", "fraction": 1.0}],
    "domain": {"kind": "full_dataset_domain"}}],
  "mappings": [{"support_id": "ground_wing_surface_native_cells", "source_output_id": "surface-output", "support_count": 1323004,
    "scored_count": 1323004, "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0}]}}
```

The example is on more than one line for clarity. In the file, each record is on one line.

- `inputs` gives the entities that the model reads, for example the number of sampled surface points.
- `direct_outputs` gives the entities that the model predicts, and the fraction of the native entities that they cover.
- `mappings` gives one record for each scored support of your scope: the surface cells, the volume points, the forces and each profile family. The counts must agree with the evaluation of the case.
- The input and output IDs must agree with the `case_record_id` values in the `spatial_discretization` block of the package configuration. [`examples/v3-template/discretization.json`](../v3-template/discretization.json) gives the full schema.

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
