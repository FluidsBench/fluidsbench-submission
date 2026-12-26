# HiLiftAeroML compact-v2 candidate packaging

For new runs in either scope, use the [local public-v3 preview](../../benchmark-specs/hiliftaeroml/LOCAL_PILOT.md#public-v3-preview).
This compact-v2 example is for historical full-scope replay only. Public
submissions remain closed: immutable evaluator support publication, complete
implementation bindings, source pins, and release-specific owner approval are
still required. See the [participant guide](../../benchmark-specs/hiliftaeroml/PARTICIPANT_GUIDE.md)
for the fourteen training/evaluation labels, complete native-field requirements,
metrics, method records, and remaining gates.

The format contract and wire identifiers retain their historical `-candidate`
suffix. They are immutable identities, not the current lifecycle state. The
current [submission specification](../../benchmark-specs/hiliftaeroml/submission-spec.json)
selects that exact compact contract as official and rejects earlier native-v1
participant packages. Existing evaluator support, prediction bytes, validation
receipts remain the authority for support identities.

<a id="prepare-the-configuration-and-native-products"></a>

Use the shared [hardware and compute fields](../../METHODOLOGY.md#hardware-and-compute)
for each training stage and inference campaign, including GPU model and allocation counts.

## Inputs and blockers

Copy `package-config.template.json` outside this example directory and fill in
all participant and release fields. Preserve the selected split's exact case
order. Every unresolved placeholder is a blocker; never invent a release hash,
checkpoint digest, metric, or compute measurement.

Use the dataset evaluator to produce complete surface and volume predictions,
case-set aggregates, and per-case receipts. Both domains are required for every
case. The assembler verifies the chain from aggregate hashes through case
receipts and surface/volume summaries to each consumed artifact. The native
source-truth exporter remains an internal prerequisite for evaluator support,
not a participant package path.

The top-level `evaluation` object records the exact compact assembler command
and its RFC3339 `generated_at` time. There is one profile path. The retained
Transolver example configurations cover eleven labels; update their method,
checkpoint, timing, command, and provenance fields for your own run.

<a id="inspect-assemble-and-validate-locally"></a>

## Commands: inspect, assemble, and validate

### Download the audited native stencils

The [native stencil preview release](https://github.com/FluidsBench/fluidsbench-submission/releases/tag/hiliftaeroml-native-stencils-v1-preview)
contains the Cp cut and velocity interpolation inputs for fresh native evaluation.
From this checkout, fetch just your split and its pinned normalization inputs:

```bash
python scripts/fetch_hiliftaeroml_native_stencils.py \
  --split single_aoa_4 --destination /path/to/native-stencils
```

Add `--dry-run` for the transfer plan, or `--offline` to verify an installed
selection without network access. Use `--case-id geo_LHC006_AoA_4` instead of
`--split` for a single case. Each case directory contains the native Cp and
velocity JSON/NPZ pairs and matching `ref_values_*.csv` from the pinned Hugging
Face revision. The destination root contains the shared `normalization.json`
recipe. Pass the case-local records and your own original native VTUs to the
native evaluator. Keep the velocity JSON bytes unchanged. The preview does not
supply the native runner, predictions, evaluator receipts, or the separate
scoring support, and it does not open submissions.

<a id="use-the-rebuilt-private-support"></a>

### Use the rebuilt scoring support

Use the checksum-verified [scoring preview archive](https://github.com/FluidsBench/fluidsbench-submission/releases/tag/hiliftaeroml-rebuilt-profile-support-v2-preview)
for `--profile-support-release`, passing the extracted support directory. Follow
the asset's extraction instructions to preserve the permissions required by the
candidate loader. This can replace the local import below, not native evaluation.

Maintainers with the audited x86 review package can import all 1,355 cases with
`requirements-hiliftaeroml-evaluator.lock.txt` installed. Use a private output
path outside the repository and outside any participant package:

```bash
python scripts/import_hiliftaeroml_rebuilt_profile_support.py \
  --source /private/x86-profile-package-v1/package \
  --output /private/hiliftaeroml-compact-profile-support-v2-rebuilt-candidate
```

Use that output for `--profile-support-release`. The assembler and candidate
validator select the rebuilt declarations only when the manifest matches the
[private binding](../../benchmark-specs/hiliftaeroml/candidate-rebuilt-profile-binding.json).
Copy `release_id` and `manifest_sha256` from the binding's `profile_ground_truth`
into `config.release_bindings.profile_ground_truth`. Do not change the field or
force release bindings. Generate native Cp and velocity products with the
original audited stencil files and CSV reference normalization for the exact
selected case set. Keep the velocity stencil record unchanged when relocating
it. Assembly checks stencil provenance and compares the receipt-bound native
reference profiles to the rebuilt CFD reference before encoding predictions.
Candidate validation checks the packaged values and recomputes scores; it does
not replace the native provenance checks at assembly. Archived compact
predictions cannot be converted by replacing their hashes. The historical
support path still selects the historical declarations.

### Run the candidate tools

Run from the repository root, using authorized evaluator-owned compact support:

```bash
python scripts/assemble_hiliftaeroml_schema_v3_candidate.py \
  --config /path/to/package-config.json \
  --native-aggregate /path/to/native/aggregate \
  --native-surface-outputs /path/to/native/surface/per-case/outputs \
  --native-volume-outputs /path/to/native/volume/per-case/outputs \
  --native-receipts /path/to/native/per-case/receipts \
  --profile-support-release /path/to/hiliftaeroml-compact-profile-support-v2-candidate \
  --list-blockers

python scripts/assemble_hiliftaeroml_schema_v3_candidate.py \
  --config /path/to/package-config.json \
  --native-aggregate /path/to/native/aggregate \
  --native-surface-outputs /path/to/native/surface/per-case/outputs \
  --native-volume-outputs /path/to/native/volume/per-case/outputs \
  --native-receipts /path/to/native/per-case/receipts \
  --profile-support-release /path/to/hiliftaeroml-compact-profile-support-v2-candidate \
  --output /path/to/hiliftaeroml-my-method-v2

python scripts/validate_submission.py \
  --candidate-dry-run \
  --profile-support-release /path/to/hiliftaeroml-compact-profile-support-v2-candidate \
  /path/to/hiliftaeroml-my-method-v2
```

Do not bypass blockers. The output must not already exist. Repeating `--output`
exactly twice produces two independent packages while reusing one fully
validated support handle for the same ordered case set. The completed package
size is reported; there is no aggregate 15 MB cap because split sizes differ.
Per-file, shape, inventory, digest, and deterministic archive checks remain in
force.

## Outputs

Each case's NPZ contains exactly `cp_q_delta` and
`velocity_speed_over_u_inf`. Cp uses at most 128 samples per physical connected
graph, with evaluator-owned placement and fixed-int16 delta encoding. Velocity
uses the contract's lossless float32-bit transform stored as `uint8`. Coordinates,
topology, validity masks, weights, and truth remain in separate evaluator support.
Full native fields still determine field errors, forces, and pitching moment.
The public plot-truth release is insufficient for profile metric recomputation.

The assembler creates participant-owned schema-v3 files only. It never creates
approval or maintainer-validation records. Optional regional reports are
complete-split, report-only evidence with zero score weight. Local dry-run
success does not open public intake or create a leaderboard entry.

## Retained evidence and support

<details>
<summary>Implementation provenance and maintainer support materialization</summary>

The [all-case support validation](../../benchmark-specs/hiliftaeroml/compact-profile-all-case-support-validation-v1.json)
covers all 1,355 unique cases and eight case sets. Its
[rebind receipt](../../benchmark-specs/hiliftaeroml/compact-profile-all-case-support-rebind-v1.json)
records compatibility and independent package checks. Historical commands in
these receipts describe the original runs; use the commands above for new work.

The frozen base evaluator revision does not attest the later compact adapter or
regional-v2 implementation. Their provenance remains explicitly
`unbound_worktree_candidate` until an immutable implementation release is bound.
Selecting the representation does not rewrite that evidence.

Maintainers can materialize support from authorized native source truth and
validated evaluator outputs, or directly from the frozen prerequisite authority.
The [maintainer guide](../../docs/MAINTAINERS.md#hiliftaeroml-local-support-for-a-coordinated-dry-run) describes the materializer and exact split routing. Keep evaluator support
outside participant packages and use the declared manifest digest unchanged.

</details>
