# Filling `init-method` for HiLiftAeroML native v3

Use one private form per **entry, split, scope and inference campaign**. The form
records what actually ran. It is not a submission, permission to publish, or a
place to put weights, contact details, evaluator receipts or release hashes.
If evidence or authorization is missing, keep the blocker. Do not borrow values
from a demo, another scope or a checked-in result.

## 1. Start from the matching entry

Use the `pilot` shell function, `$entry` and `$run` from [Local pilot](LOCAL_PILOT.md).
`$entry` is the directory containing the real `entry.json` (the file itself also
works). Use a new destination: `init-method` does not overwrite an existing file.

```bash
pilot init-method "$entry" "$run/method.json"
# Edit the private method.json. Repeat only the check as you fill it in.
pilot check-method "$entry" "$run/method.json"
```

The initial form **should fail**. A list of `participant_blockers` means exit 2;
an entry or JSON error can also exit 2 with a message on stderr. Correct the
indicated paths and recheck: some cross-field checks run only after that section
passes its schema. Success is `participant_blockers: []` and exit 0.
`ready_for_pr` stays `false`. Neither command needs prediction files to check
metadata. Collect the measurements during the actual run, not after the fact.

Keep the four generated top-level keys: `schema`, `split_id`, `participant`,
`spatial_discretization`. Scope comes from `entry.prediction_scope`, **not** a
new form key. Keep the exact split label even if another has the same cases.
Do not reorder or subset `test_case_ids`. Use a separate entry for a different
scope; missing volume predictions do not turn a full run into a surface run.

## 2. Fill `participant`

- Keep `submission_id` and `model` equal to the entry's `submission_id` and
  `method_name`. Choose a name of at most **120 characters** before running:
  the entry alone allows longer names. The ID is `<series_id>-v<N>` (lowercase
  letters, digits and hyphens; series starts with a letter or digit, at least
  three characters; whole ID at most 80). Keep `result_revision.version` an
  integer. For v1 use `supersedes: null`; for later versions identify the real
  predecessor and explain the changes. Never edit an archived entry to force a match.
- Set `model_type` and include it in the unique `model_types` list. Supply the
  authorized `submitter_name`, `institution` and actual `submitted_at` date
  (`YYYY-MM-DD`). `paper_url` may be `""`. Do not paste the local contact email.
- Verify the four copied training declarations **in the entry before scoring**.
  `from_scratch` requires `official_train`, `false`, `[]` for `target_data_used`,
  `external_pretraining`, `pretraining_data`. Both pretrained regimes require
  `true` and a nonempty list of sources: names or objects with `name` and optional
  HTTP(S) `url`. `pretrained_zero_shot` uses `none`; `pretrained_official_train`
  uses `official_train`. Preserve the list's order and object structure.
- `reproducibility` intentionally asks for confirmation. Keep `contract_version`
  `open-reproducibility-3.0`. Set `access` to `public` and `public_test_data_use`
  to `evaluation_only` **only if true and authorized**. Supply the approved
  `result_data_license_spdx` from the [v3 `data_license` enum](../../schemas/v3/submission.schema.json).
  A private rehearsal grants no rights. If you cannot confirm these, stop short
  of a passing check; do not replace them with guesses.

### `participant.methodology`

Keep `format: fluidsbench-method-v1` and `record_kind: submitter_reported`.
Describe the run in `record_note`. If the entry already contains a methodology
with this format, the whole object must match; it does not replace the form.
Use real JSON types: replace the **quotes too** for numbers, booleans, arrays,
objects and `null`. Remove every `__REPLACE_…` and `__UNRESOLVED_HILIFTAEROML_…`
marker from completed sections. Blank required text, `TBD` and `TODO` are not evidence.

1. **Architecture.** Expand template lists to match the actual components,
   hyperparameters and input features. Give each component a unique `id` and
   reference those IDs in `component_ids` throughout. Use exact integer counts;
   `total_parameter_count` is the sum of the component counts, not millions.
   Report the actual `submitter_trainable_parameter_count`. Do not add
   `parameter_count_millions`. Describe normalization, preprocessing and sampling
   in `data_handling`, including the population used for any fitted statistics.
2. **Predictions.** Keep the generated `field_id`, `domain` and `component_count`
   below. Supply producer IDs, description and `production` (`direct_model_output`
   or `derived_from_model_output`). Forces are derived from surface fields, not
   another direct output. Surface-only records must not claim volume predictions.

   | Required in | Field ID | Domain | Components |
   |---|---|---|---:|
   | Both | `surface-native.pressure` | `surface` | 1 |
   | Both | `surface-native.wall_shear_stress` | `surface` | 3 |
   | Full only | `flow-domain-native.velocity` | `volume` | 3 |
   | Full only | `flow-domain-native.pressure` | `volume` | 1 |

3. **Training.** Cover every component in `training.stages`. For each
   `performed_by_submitter` stage record procedure, duration, runs and compute.
   Use one integer seed per stochastic run; otherwise `stochastic: false` and
   `random_seeds: []`. For upstream training use the `performed_upstream` shape:
   `id`, `status`, `component_ids`, `description`, `upstream_reference` only.
   Do not claim upstream compute as your own. No submitter stages means zero
   submitter-trainable parameters.
4. **Checkpoints.** For each loaded file or shard give its lowercase 64-hex
   SHA-256 of the raw bytes (`digest_scope: raw_loaded_file`), role, byte
   description, component IDs and pre-evaluation selection rule. Cover every
   parameterized component. `[]` is appropriate for a zero-parameter method
   with no loaded files, not for missing hashes.
5. **Compute.** Training uses campaign wall **hours** and aggregate device-hours;
   `inference_compute` uses wall **seconds** and aggregate device-seconds. Use
   `status: measured` and `case_count` equal to the entire ordered test list's
   length, not the number of chunks, jobs or repetitions. Sum actual device
   allocations over time. Report peak concurrent devices, hardware, timing
   boundaries, `includes_preprocessing` and `includes_mapping`. Use `null` for
   unconfirmed accelerator vendor/model or unknown/variable `devices_per_job`
   and explain in `measurement_notes`. Never substitute scoring time, peak ×
   wall time or a single-case extrapolation. See [Methodology](../../METHODOLOGY.md).

## 3. Replace `spatial_discretization.training` and `.inference` with objects

These are **whole-object placeholders**, not requests for prose or file paths.
`notes` is optional: explain any differences between training, direct prediction
and scoring there, or remove that key. Do not include a `case_manifest` or the
outer fields of an assembled `discretization.json`.

### Surface-only layout

This is an **incomplete editing pattern**, not a result. It illustrates direct
native surface queries and a separate surface-load integration. Use `identity`
only for an actual identity mapping. Verify the integration rule and version
against your run. The `0, 0, 1` fractions are required coverage conditions, not
measurements to assume. If they are untrue, fix the run rather than the form.
Replace each quoted marker with the indicated object, number or text.

```json
{
  "training": {
    "surface_input": "__REPLACE_WITH_TRAINING_INPUT_OBJECT__",
    "surface_supervision": "__REPLACE_WITH_TRAINING_TARGET_OBJECT__"
  },
  "inference": {
    "geometry_dependency": "__REPLACE_WITH_ACTUAL_GEOMETRY_DEPENDENCY__",
    "surface_input": "__REPLACE_WITH_INFERENCE_INPUT_OBJECT__",
    "direct_outputs": [
      {
        "id": "surface-native-output",
        "domain": "surface",
        "representation": "__REPLACE_WITH_USED_OUTPUT_OBJECT__",
        "queries_per_forward_pass": "__REPLACE_WITH_QUERY_COUNT_OBJECT__"
      }
    ],
    "mappings": [
      {
        "support_id": "surface-native-points-v1",
        "source_output_id": "surface-native-output",
        "method": {"kind": "identity"},
        "implementation": "__REPLACE_WITH_ACTUAL_POINT_ORDER_AND_MAPPING__",
        "extrapolation_policy": "forbidden",
        "unmapped_fraction": 0,
        "extrapolated_fraction": 0,
        "final_coverage_fraction": 1
      },
      {
        "support_id": "aerodynamic-case-coefficients-v1",
        "source_output_id": "surface-native-output",
        "method": {
          "kind": "reference_rule",
          "rule_id": "__REPLACE_WITH_VERIFIED_RULE_ID__",
          "rule_version": "__REPLACE_WITH_VERIFIED_RULE_VERSION__"
        },
        "implementation": "__REPLACE_WITH_ACTUAL_LOAD_INTEGRATION__",
        "extrapolation_policy": "forbidden",
        "unmapped_fraction": 0,
        "extrapolated_fraction": 0,
        "final_coverage_fraction": 1
      }
    ]
  }
}
```

Use `cad_only`, `surface_geometry`, `participant_volume_mesh`, `native_cfd_mesh`
or `other` for `geometry_dependency` as applicable. For `other`, add a nonempty
`geometry_dependency_explanation` next to it. Surface-only omits `volume_input`
and `volume_supervision`; explicit `{"used": false}` slots are also accepted.
There is no volume mapping or volume direct output in this scope.

### What goes in a representation?

For a genuinely unused input or supervision slot use `{"used": false}` alone.
Do **not** use it for missing records. For a used slot or a direct output's
`representation`, supply an object like this **if** you used all native points,
without sampling or connectivity, and verified one-to-one coverage:

```json
{
  "used": true,
  "representation": "__REPLACE_WITH_DESCRIPTION_OF_ACTUAL_POINT_SET__",
  "entity_counts": [{"entity": "points", "count": "__REPLACE_WITH_COUNT_OBJECT__"}],
  "native_comparison": {
    "status": "reported",
    "native_entity_counts": [{"entity": "points", "count": "__REPLACE_WITH_NATIVE_COUNT_OBJECT__"}],
    "fractions": [{"entity": "points", "fraction": {"kind": "fixed", "value": 1}}]
  },
  "sampling": {"kind": "none"},
  "domain": {"kind": "full_dataset_domain"},
  "connectivity": "none"
}
```

- The outer `representation` of a direct output is an **object**; the inner
  `representation` above is a **string**. Fill each slot independently. Counts
  are points, not coordinate components, channels or bytes. Used inference
  inputs and direct outputs must each have exactly one entity named `points`.
- A count object is `{"kind":"fixed","value":N}` for a constant positive
  integer or `{"kind":"per_case","minimum":L,"median":M,"maximum":H}` for
  varying counts. Substitute actual JSON numbers for `N`, `L`, `M`, `H`;
  `L` and `H` are positive integers and `L <= M <= H`. The median may be
  fractional. For `queries_per_forward_pass` use the same shape for actual
  model queries per pass, not total points per case or the number of files.
- For native counts, check `metrics/cases.json` in the scored directory:
  `cases[].coverage.surface.expected_count` and, for full runs, the corresponding
  `volume.expected_count`. Check predicted counts, missing and duplicate counts
  too. Summarize over the selected cases. These counts describe the scoring
  support, **not** necessarily the training samples or pre-mapping outputs.
  For native v3 submissions, record variable non-native sizes during inference in a
  [separate `--case-counts` JSON file](LOCAL_PILOT.md#variable-model-point-counts).
- For a reported comparison use the same entity names in all three lists.
  Fractions use the same fixed/per-case shapes, in `[0,1]`. Compute each ratio
  from that case's represented and native counts before summarizing. If a
  comparison is genuinely unavailable, use `{"status":"unknown_with_explanation",
  "explanation":"__REPLACE_WITH_REASON__"}`; `not_applicable` is for no applicable
  comparison. Neither removes the need for the represented counts.
- For sampling use `fixed` or `resampled_each_epoch` with `method` and optional
  `seed` when appropriate. Record actual connectivity (`none`, `native`,
  `participant_generated`, `regular`) and domain. See the [discretization
  schema](../../schemas/v3/discretization.schema.json) for boxes, dataset rules
  and mapping choices. If supplied, used input `case_record_id` values must be
  distinct. Output IDs are unique and are **not** architecture component IDs.

### Full scope: additions to the same layout

For `surface_and_volume`, retain both surface mappings and make all four edits:

1. Add `training.volume_input` and `training.volume_supervision`, each a
   representation object. These keys are mandatory even if genuinely unused.
2. Add `inference.volume_input`, also a required representation object.
3. Append a `direct_outputs` object like the surface one with a unique ID such
   as `volume-native-output`, `domain: volume`, its own used representation and
   its own `queries_per_forward_pass`. Use the actual retained-valid volume
   support, not the surface counts or the unfiltered VTU size.
4. Append a mapping with `support_id: volume-native-valid-points-v1` and
   `source_output_id` equal to that volume output ID. Supply all the same
   mapping keys, using the actual volume method and implementation. Leave the
   aerodynamic mapping connected to a **surface** output. Exactly one mapping
   per support is required; a scalar direct output is not a substitute.

For an existing example of the nested objects, inspect **only the structure** of
[`spatial_discretization` in the Full360 candidate](../../examples/hiliftaeroml-v3-candidate/transolver-full360-candidate-config.json).
Its measurements and rule bindings are not defaults for this pilot.

## 4. Recheck before packaging

Run `pilot check-method "$entry" "$run/method.json"` again. If the run was
already scored, check against the **scored entry** rather than a new entry with
the same split. For a pilot ZIP the embedded entry is authoritative.

- For [native v3 submission](LOCAL_PILOT.md#package-a-native-v3-result), pass the completed form to
  `package` with `--config "$run/method.json"` for either a scored directory or a native ZIP.
  Review the resulting public metadata, then [validate and submit](QUICKSTART.md#4-validate-and-open-the-pr). Do not include the form itself.
- For [private stage-review](LOCAL_PILOT.md), supply `--config "$run/method.json"`.
  Without it, staging produces an incomplete `method.draft.json`. Review
  `participant_blockers` separately from `release_blockers`.
- For strict native `package-closed` validation, use the same `--config` and
  the matching `--profiles` directory. The form must contain **exactly** the
  four generated keys. Do not add `evaluation`, `release_bindings`, chunking
  or diagnostic settings from the larger candidate template, even though
  `check-method` ignores those sections. The closed validator rechecks the
  method using the private result's contact-free declaration. A demonstration
  does not exercise this native method check.

A clean metadata check does not verify checkpoint bytes, logs, permissions,
scoring or release equivalence. Do not upload or commit the form.

### Direct checker input (not a replacement for CLI entry validation)

`check_method(config: dict, entry: dict) -> list[str]` takes the decoded form
and these **11 required entry keys**: `schema` (`hlpw6-aiml-entry-v1`),
`schema_version` (integer `1`), `submission_id`, `method_name`, `split_id`,
`test_case_ids`, `prediction_scope`, `training_regime`, `target_data_used`,
`external_pretraining`, `pretraining_data`. Preserve `methodology` if present:
it must be an object, and a `fluidsbench-method-v1` record is cross-checked.
The direct checker does not need `contact_email`, `train_case_ids`,
`validation_case_ids` or `prediction_artifact`. The CLI still requires the
complete valid local entry, including `contact_email`. Do not strip it from the
original entry.
