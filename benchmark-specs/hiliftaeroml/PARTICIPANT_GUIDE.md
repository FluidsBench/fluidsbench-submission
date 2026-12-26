# HiLiftAeroML closed-candidate participant guide

**For new runs, use the [local scoring pilot](LOCAL_PILOT.md) and [public-v3 preview](LOCAL_PILOT.md#public-v3-preview).** Both `surface_only` (60/100 cap) and `surface_and_volume` (100/100 cap) use fixed weights. Intake remains closed. The instructions below are for historical full-scope replay only.

This guide describes how to prepare and locally validate a HiLiftAeroML
FluidsBench schema-v3 candidate. It is intentionally not an invitation to
submit a result. The checked-in specification has `submissions_open: false`,
the evaluator scoring truth is not fully published (the separate public plot truth is not scoring support), and final evaluator/owner release gates remain
authoritative.

No private leaderboard is part of this work. The commands below create and
validate local files only. They do not upload a result or make it visible in a
public or private leaderboard.

Use the shared [hardware and compute fields](../../METHODOLOGY.md#hardware-and-compute)
for each training stage and inference campaign, including GPU model and allocation counts.

## Before you start

Run packaging commands from the repository root with the [validation dependencies](../../SUBMITTING.md#4-validate-locally).
You also need the dataset evaluator's complete native surface/volume outputs, aggregates and receipts, plus authorized local
compact-v2 evaluator support. The public plot-only truth cannot replace that support. Inspect
[assembly blockers](#9-inspect-blockers-assemble-and-dry-run) before committing to a large evaluation.

Workflow: choose a split → record the method → predict all four fields → run the evaluator for fields, loads and profiles →
close the case-set receipts → assemble → candidate dry-run. The detailed rules below remain required even when using an assembler.

## 1. Select one declared evaluation label

Choose one `split_id` from [`splits/`](splits/) and preserve its exact ordered
`case_ids`. A package names one label even when another label shares the same
evaluation case set.

See the [label and case-set table](README.md#official-evaluation-labels-and-case-sets) for all exact IDs and counts.

These are 14 labels over eight unique case sets and 1,355 unique cases in the
union. The JSON files bind evaluation membership and order; they do not invent
or replace the dataset owner's training/validation definitions. Use the
owner-published training regime matching the label. Record that regime,
preprocessing statistics, model-selection procedure, and checkpoints in the
methodology record. Treat public evaluation fields as evaluation-only.

Before expensive inference, verify that the chosen label, ordered case list,
and case-set identity agree with [`submission-spec.json`](submission-spec.json).
Never substitute a similarly named local split or sort the cases differently.

<a id="7-record-method-and-discretization-provenance"></a>

## 2. Record method and discretization provenance

Every schema-v3 package includes a `fluidsbench-method-v1` methodology record
covering all four required outputs in
[`methodology-contract.json`](methodology-contract.json). It must describe:

- every architecture component and its role, distinguishing surface and volume
  models when they are separate;
- exact total learned parameters and exact parameters updated by the submitter;
- all input features, direct or deterministically derived outputs, key
  hyperparameters, normalization, preprocessing, and sampling;
- every training or upstream stage, its data/procedure, seeds, and measured
  compute as applicable;
- the raw-file SHA-256 of every checkpoint file actually loaded, including
  shards, adapters, or separate surface/volume checkpoints; and
- measured complete-selected-set inference hardware, maximum concurrency,
  wall time excluding queue delay, aggregate device time, and whether timing
  includes preprocessing and native-support mapping.

The exact checkpoint digests identify local bytes; they do not require model
weights to be uploaded. Sharing complete native prediction fields is optional,
but omission of those large fields does not relax the evaluator receipt,
metric, profile, or methodology requirements.

`discretization.json` and ordered `discretization/cases.jsonl` separately record
the actual training and inference representations: input/support sizes,
sampling, supervision, direct outputs, and mapping back to the canonical native
supports. Methodology and discretization must describe the same pipeline.

Start from
[`../../examples/hiliftaeroml-v3-candidate/package-config.template.json`](../../examples/hiliftaeroml-v3-candidate/package-config.template.json).
Every `__REPLACE_...__` or `__UNRESOLVED_HILIFTAEROML_...__` string is a real
blocker, not a sample value. Do not invent a revision, release hash, or metric
to replace one.

<a id="2-predict-all-four-native-fields"></a>

## 3. Predict all four native fields

The historical assembler has one required scope: complete surface and
volume prediction. It does not define the DrivAerML `surface_only` zero-score
fallback. Every selected case must supply:

- scalar surface pressure at every native boundary VTU `PointData` point;
- three-component surface wall shear at every native boundary VTU `PointData`
  point;
- scalar pressure at every retained valid native volume VTU `PointData` point;
  and
- three-component velocity at every retained valid native volume VTU
  `PointData` point.

Read the exact public boundary and volume archive members bound by the candidate
support. Do not remesh, resample, deduplicate, triangulate into a new point set,
or silently reorder either support. Retain zero-based raw native point IDs so
the evaluator can prove complete, duplicate-free coverage.

The volume validity mask is benchmark-owned. A raw volume point is retained
when raw Float32 `avg(P) != 0.0` before normalization. Do not recompute the mask
from predicted pressure, replace it with a tolerance, or remove difficult
points. The primary volume reduction gives one unit weight to every retained
point.

At the scoring interface the relative-field bases are:

- pressure: `(P-p_inf)/q_inf` for both domains;
- wall shear: `tau_wall/q_inf`; and
- velocity: `U/|U_inf|`.

If a model predicts dimensional values, convert them deterministically and
describe that conversion. If it predicts these nondimensional quantities
directly, do not scale them a second time. The evaluator uses each case's own
freestream data to produce the dimensional MAE/RMSE diagnostics.

<a id="3-chunk-without-changing-the-metric"></a>

## 4. Chunk without changing the metric

Native cases are large and may be processed in bounded-memory chunks. Chunking
is an execution detail, not a change of support or scoring. Across one case,
the chunk raw-ID streams must form one exact partition of the expected native
support with no gap, overlap, duplicate, omission, or extrapolation.

For scalar values, accumulate the weighted error and truth sums over the entire
case. For a vector value, one point weight multiplies
`||prediction-truth||^2` and `||truth||^2`; do not calculate a separate relative
L2 for each vector component and average them. The complete-case relative L2 is

`100 * sqrt(sum_i(w_i * ||prediction_i-truth_i||^2) / sum_i(w_i * ||truth_i||^2))`.

Use the published native nodal dual area for the two primary surface metrics.
Also retain the equal-native-node surface relative-L2 diagnostics. Use `w_i=1`
for retained volume points; no volume dual-volume or cell-volume weighting is
part of this candidate.

Accumulate additive numerators, denominators, counts, and weight sums across
chunks. Calculate ratios, square roots, fractions, MAE, RMSE, and R2 only after
the complete case closes. Never average chunk-local metrics. After every case
is complete, macro-average its derived field metric equally across the selected
case set; a 900-case split does not give larger native meshes more weight than
smaller ones.

The package assembler converts native dimensional field MAE/RMSE to SI once:
pressure and wall shear `× 574.5631077637795` into Pa; velocity `× 0.0254` into
m/s. Pass the frozen evaluator's native outputs without preconverting them.
The conversion preserves per-case inverse scales and leaves relative errors,
coefficients, profiles, regional diagnostics and scores unchanged. The evidence
records [`hiliftaeroml-dimensional-export-si-v1`](dimensional-export-si-v1.json).

Incomplete cases fail closed. Do not insert zeros, NaNs, imputed metrics, or
copied truth to make an aggregate appear complete.

<a id="4-derive-forces-and-exact-pitching-moment"></a>

## 5. Derive forces and exact pitching moment

Use the frozen evaluator to integrate the same native surface prediction used
for the field metrics. Do not train or submit a separate force head as a
replacement for integration, and do not hand-edit the evaluator-produced load
values.

<details>
<summary>Required load convention, exact integration, normalization, and diagnostics</summary>

The load stream consumes `Cp` and `Cf` on the training-`q_inf` basis. For each
case it:

1. integrates pressure and viscous force exactly to degree one over the native
   polygon's ordered fan;
2. multiplies the integrated numerators by `q_inf/qRef` exactly once;
3. normalizes force by `areaRef` and rotates body force into drag/lift using the
   case angle; and
4. integrates body-y moment about `forcesCoR` with the exact degree-two
   linear-triangle mass matrix, then normalizes by `areaRef * chordRef`.

The prediction and native truth must use the identical convention. A perfect
surface prediction must therefore give perfect load metrics. No selected case
may be excluded, downweighted, or assigned a relaxed tolerance.

`Cd` and `Cl` use equal-case R2 and contribute to the composite. Their MAE and
the exact pitching-moment MAE are required diagnostics. `CM` does not receive a
second composite weight. The released `force_mom` CSVs, including documented
surface-integrated corrections, are release provenance and reference records;
the candidate scoring truth remains direct native-surface reintegration.

The numerical reasoning and retained audit scope are described in
[`EXACT_MOMENT_AUDIT.md`](EXACT_MOMENT_AUDIT.md). Participants should consume
the frozen evaluator product, not reproduce a separate interpretation from the
audit prose.

</details>

<a id="5-produce-the-official-compact-v2-profiles"></a>

## 6. Produce the official compact-v2 profiles

Compact profile-v2 is the sole accepted HiLiftAeroML profile representation.
Earlier native profile package formats are not accepted. The immutable wire
identifiers retain their historical `-candidate` suffix so existing support
and validated packages remain byte-identical. Current format selection is
recorded in `submission-spec.json`, separately from release activation. Profiles are
deterministic derivatives of the complete native predictions; they are not
independent model outputs and must not be sampled on a participant-defined
mesh.

Every case uses Cp rows A–J and the five velocity stations `B.2`, `B.3`, `C.1`, `C.2`, `C.3`. Preserve evaluator-defined
topology, ordering, validity masks, and gaps. The prediction-only NPZ has exactly `cp_q_delta` and
`velocity_speed_over_u_inf`; support and truth stay outside the package.

<details>
<summary>Required Cp/velocity reductions and compact encoding; distinction between plot truth and scoring support</summary>

### Surface Cp rows A-J

Every case includes source rows `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, `I`,
and `J`. A plane cut can contain several disconnected physical graphs. Retain
the evaluator's branch, graph, segment, and vertex identities and physical
segment lengths. Do not join disconnected branches, sort all points into one
polyline, or create an edge across a gap.

Within one case, truth is centered independently in every connected graph.
Graph arc-length-weighted SSE and SST are pooled across rows A-J, producing one
case Cp R2. Complete-case Cp R2 values are then macro-averaged equally.

### Volume velocity stations

Use exactly `B.2`, `B.3`, `C.1`, `C.2`, and `C.3`, in that order. Each station
has 801 requested rows. The evaluator publishes the requested coordinates,
native support mapping, validity mask, physical polyline arc-length weights,
and explicit gap intervals.

Do not change the validity mask, fill invalid values, or bridge an invalid run
with a trapezoidal edge. Invalid rows are omitted from the participant array
and retained in evaluator support with zero weight. Truth is centered within
each station; station-weighted SSE and SST are pooled within the case before
complete-case R2 is macro-averaged equally.

The evaluator-owned support release holds cut geometry,
connected-graph topology, branch boundaries, sample placement, velocity
validity masks, weights, alignment, and hidden truth outside the submission.
Each participant case artifact contains exactly the two prediction arrays
defined by
[`native-profile-format-v2.json`](native-profile-format-v2.json):
`cp_q_delta` and `velocity_speed_over_u_inf`. It contains no evaluator support
or truth arrays. The NPZ uses deterministic level-9 ZIP Deflate. The velocity
member losslessly unsigned-delta-codes and byte-shuffles the exact little-endian
float32 bit patterns before compression; decoding restores every submitted bit
and therefore does not change values or scores.

The selected Cp support uses at most 128 points per physical connected graph,
placed uniformly in native physical arc length. Cp values are fixed-int16
quantized and delta encoded at evaluator-owned retained-branch boundaries.
Velocity values are scalar `float32` speed-over-freestream predictions for all
and only the evaluator-owned valid rows at the same five stations. They are
stored as the `uint8` byte transform defined by the contract so browsers can
decode the ordinary Deflate NPZ without evaluator support or a native LZMA
runtime. The
selection evidence is recorded in
[`compact-cp-representation-decision-v1.json`](compact-cp-representation-decision-v1.json)
and
[`compact-cp-representation-audit-v1.md`](compact-cp-representation-audit-v1.md).

This profile representation does not replace the full native surface
prediction used for field metrics. Full native Cp and wall-shear field metrics,
forces, and pitching moment remain unchanged. A float32, plot-only projection of truth for all
1,355 unique cases across the eight official case sets is publicly bound for
dashboard comparison by
[`public-compact-profile-truth-binding-v1.json`](public-compact-profile-truth-binding-v1.json),
but it omits scoring weights and is not an evaluator release. The compact-v2
format itself is official; submission intake remains closed until evaluator
support is published for every enabled case set and the independent scoring
and owner-approval gates are complete.

</details>

<a id="6-include-regional-reports-only-when-complete"></a>

## 7. Include regional reports only when complete

Set `include_regional_diagnostics=true` only for a complete selected-set evaluator aggregate. Otherwise set it to `false`
and omit the report. Regions reuse predictions, have weight zero, and cannot change official metrics or ranking.

<details>
<summary>Region identities, geometric meaning, global reconstruction, and v2 comparison metric</summary>

Regional diagnostics answer where a method is performing well or poorly using
the same predictions and sufficient statistics. They require no new model
inference and have weight `0.0`.

The surface partition contains:

- `nacelle_installation_envelope_proxy`;
- `inboard_high_lift_envelope_proxy`;
- `outboard_high_lift_envelope_proxy`; and
- `fuselage_tail_and_remaining`.

The volume partition contains:

- `near_airframe_sdf_band`;
- `aft_airframe_wake_envelope_proxy`;
- `near_aircraft_flow_envelope`; and
- `farfield_and_remaining`.

These are deterministic geometric envelopes. They must not be described as
true CAD-part labels, slat/flap segmentation, boundary-layer detection, vortex
identification, or a flow-topology wake classifier.

Regional statistics use dual area on the surface and equal valid nodes in the
volume. Their global reconstruction must agree with the corresponding official
field sufficient statistics. They never alter the field metrics, component
scores, overall score, acceptance status, or ranking.

`include_regional_diagnostics` in the package configuration should be `true`
only when the evaluator produced the exact complete-selected-set aggregate. If
that report is unavailable, set it to `false` and omit the report rather than
fabricating or partially aggregating it. The authoritative definition is
[`regional-diagnostics-v2.json`](regional-diagnostics-v2.json). The v2 report
uses equal-case whole-support-normalized RMSE as the primary volume-region
comparison while retaining local relative L2 and R2 as zero-weight diagnostics.

</details>

## 8. Close the evaluator-native case set

Before package assembly, the native evaluator must produce every case in the
selected ordered case set. Its generic case-set products bind the case-set ID,
case-set SHA-256, case count, and order. The expected product family includes:

- a `hiliftaeroml-transolver-case-set-aggregate-artifacts-v1` artifact
  manifest;
- `hiliftaeroml-transolver-case-set-results-v1` aggregate results;
- `hiliftaeroml-transolver-case-set-case-metrics-v1` ordered case metrics;
- `hiliftaeroml-transolver-case-set-auxiliary-summary-v1` auxiliary/profile
  summary;
- one `hiliftaeroml-transolver-case-receipt-v1` per case; and
- the complete report-only regional aggregate when requested.

Each case receipt closes the chain from contracts through surface and volume
summaries to the exact artifact descriptors consumed by aggregation. Use the
evaluator's producer and reducer; do not hand-author these records. A swapped
case, stale summary, missing receipt, mismatched size/path/hash, incomplete
load, or wrong case order blocks assembly.

Surface and volume output roots may differ. This permits a corrected surface
replay to be paired with a previously completed, unchanged volume replay while
both remain independently receipt-bound. The assembler still requires both
domains for every selected case.

## 9. Inspect blockers, assemble, and dry-run

Work from the root of `fluidsbench-submission`. Copy and fill the candidate
configuration outside the checked-in example directory. First inspect all
release, configuration, truth, aggregate, and per-case provenance gates without
writing a package:

```bash
python scripts/assemble_hiliftaeroml_schema_v3_candidate.py \
  --config /path/to/package-config.json \
  --native-aggregate /path/to/native/case-set-aggregate \
  --native-surface-outputs /path/to/native/surface-outputs \
  --native-volume-outputs /path/to/native/volume-outputs \
  --native-receipts /path/to/native/case-receipts \
  --profile-support-release /authorized/local/hiliftaeroml-compact-profile-support-v2-candidate \
  --list-blockers
```

Do not bypass reported blockers. Access to a local support release does not
publish that support, freeze the evaluator, approve a method, or open
submissions.

When blocker inspection reports that full assembly validation is ready, create
a new local output directory. The path must not already exist:

```bash
python scripts/assemble_hiliftaeroml_schema_v3_candidate.py \
  --config /path/to/package-config.json \
  --native-aggregate /path/to/native/case-set-aggregate \
  --native-surface-outputs /path/to/native/surface-outputs \
  --native-volume-outputs /path/to/native/volume-outputs \
  --native-receipts /path/to/native/case-receipts \
  --profile-support-release /authorized/local/hiliftaeroml-compact-profile-support-v2-candidate \
  --output /path/to/local/hiliftaeroml-my-method-v2
```

If both domains share one parent, `--native-outputs` is the backward-compatible
shorthand for the two domain-specific options. The assembler writes atomically
and creates participant-owned schema-v3 files only. It does not create
`approval`, `maintainer-validation.json`, or
`prediction-artifact-checks.json`.

Validate the package against the same authorized local evaluator support:

```bash
python scripts/validate_submission.py \
  --candidate-dry-run \
  --profile-support-release /authorized/local/hiliftaeroml-compact-profile-support-v2-candidate \
  /path/to/local/hiliftaeroml-my-method-v2
```

A successful command reports candidate dry-run validity only. It does not
grant official acceptance, benchmark-owner approval, contributor-stage
eligibility, or leaderboard visibility. Do not use `--contributor-stage` for
this closed workflow.

<a id="materialize-local-support-for-a-coordinated-dry-run"></a>

Maintainers who need to build local support should use the [support materialization instructions](../../docs/MAINTAINERS.md#hiliftaeroml-local-support-for-a-coordinated-dry-run).

The output is benchmark/evaluator-owned local support and must remain outside
the participant package. The package configuration has one top-level
`evaluation` object containing the exact assembler `command` and RFC3339
`generated_at` time. There is no alternate profile-mode selector.

The assembler reports the completed package size but has no aggregate byte
ceiling, because the official splits have materially different case counts.
The bounded per-file/archive checks and the validator remain in force. Passing
them remains only local candidate evidence; it does not publish support,
approve the evaluator, or open submissions.

## 10. Package boundary while submissions are closed

The schema-v3 directory contains the normal participant envelope:

- `submission.json`;
- `metrics/cases.json`;
- `discretization.json` and `discretization/cases.jsonl`;
- `profiles/index.json` and deterministic prediction-only profile chunks;
- `evaluation-evidence.json`; and
- optional complete `regional-diagnostics.json`.

Do not add hidden truth, native truth fields, benchmark-owned approval files,
or fabricated release metadata. Do not edit specifications, schemas, evaluator
code, scoring support, workflows, or an existing result inside a participant
package.

For compact-v2 packages, each per-case NPZ has exactly `cp_q_delta` and
`velocity_speed_over_u_inf`; the latter is the contract-defined lossless
float32-bit transform stored as `uint8`. Evaluator-owned support remains in the
separately bound local release. Full native surface/volume evaluation products
and their receipt chain remain required outside the portable package assembly
inputs.

While `submissions_open` is `false`, retain the package locally or share it
directly with the benchmark owner for coordinated implementation review. Do
not open a leaderboard-result pull request and do not treat a screenshot or
locally rendered score as a leaderboard entry. No private leaderboard is
planned in this workflow.

If HiLiftAeroML is later opened, follow the then-current owner-published guide
and rebuild against the final frozen evaluator and releases. This closed
candidate guide does not pre-authorize that future submission.
