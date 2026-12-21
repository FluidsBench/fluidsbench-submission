# Ground-Wing participant guide

This guide gives the native-mesh workflow for a Ground-Wing result in `fluidsbench-submission`. Ground-Wing has three prescribed splits: `stratified`, `drag_outlier` and `interpolated`. Each split accepts `surface_and_volume` or `surface_only` predictions.

Start with the [participant quickstart](QUICKSTART.md). It downloads the data and the support, checks your entry, evaluates the full split, and then makes and checks the package. The quickstart uses the same evaluator and the same checks as this guide. The [contract](README.md) gives the scoring rules. The shared [submission workflow](../../SUBMITTING.md) gives the package versions, the optional artifacts and the review of the pull request.

Use the shared [hardware and compute fields](../../METHODOLOGY.md#hardware-and-compute) for each training stage and for the inference campaign.

## Before you start

The evaluator reads the native VTK files. Use Linux: a Linux node, a Linux HPC node, a Linux container or WSL. Make the official evaluation evidence on Linux.

[`requirements-native-participant.txt`](../../requirements-native-participant.txt) gives the runtime: Python 3.12.13, NumPy 2.2.6, VTK 9.5.2 and `huggingface-hub` 1.27.0. The evaluation records the runtime. If the runtime changes, `--resume` does not continue the old evaluation.

```bash
python3.12 --version  # must show: Python 3.12.13
python3.12 -m venv .venv-native
.venv-native/bin/pip install -r requirements-native-participant.txt
.venv-native/bin/python -c \
  'import platform,numpy,vtk; print(platform.python_version(), numpy.__version__, vtk.vtkVersion.GetVTKVersion())'
# must show: 3.12.13 2.2.6 9.5.2
```

`evaluate-entry` checks these versions before it starts, and it stops for a different Python patch version. If your system does not have Python 3.12.13, install it with `uv` or `pyenv`. The [quickstart](QUICKSTART.md#install) gives the commands.

## 1. Choose one official split

Choose one JSON file in [`splits/`](splits/). Each file gives the train, validation and test case IDs from the published `dataset_composition/split_*.yaml` files.

| Split | Purpose | Train | Validation | Test |
|---|---|---|---|---|
| `stratified` | Primary benchmark, stratified over the geometry space | 547 | 72 | 71 |
| `drag_outlier` | Extrapolation to the extremes of the drag envelope | 558 | 68 | 64 |
| `interpolated` | Airfoil profiles that are not in the training data | 547 | 72 | 80 |

All ride heights of a geometry are in the same part of a split. Thus, a test geometry is not in the training data at a different ride height.

- Train the model and calculate each learned or data-dependent preprocessing value from the `train_case_ids` only.
- Use the `validation_case_ids` only to select the model.
- The `case_ids` are the public test cases. Do not use their fields to train, to tune, to select a checkpoint, to normalise or to calculate other training statistics. The package declares `public_test_data_use: "evaluation_only"`.
- Record the split ID, the case lists, the dataset revision, the checkpoint hashes and the preprocessing settings. Also record the commit of your model code. The publication of the code is optional.

### Choose the prediction scope before the inference

Each result predicts the full native surface: `MeanPressureCoefficient` and the three components of `MeanWallShearStress` for each native polygon, in the raw VTK order. Use one scope for the full split:

- `surface_and_volume` also predicts `MeanPressureCoefficient` and the three components of `DimensionlessMeanVelocity` for each native volume point inside the training box. The evaluator then also calculates the velocity profiles.
- `surface_only` gives no volume prediction. The volume velocity, the volume pressure and the velocity profiles get a score of 0, and they keep their weights. The weights are not renormalised, so the maximum overall score is 60.

Do not give dummy values for a part that is not in your scope. The evaluator records the scope.

### Give a reproducible method record

Give the common [methodology record](../../METHODOLOGY.md). It includes the outputs of your scope and the exact parameter counts. It also includes the SHA-256 of each checkpoint file that the model loads, the training and selection data, and the measured compute. It must agree with the discretization records. The publication of the checkpoint files is optional.

<details>
<summary>Necessary methodology data: components, stages, parameter counts, checkpoints and compute</summary>

Each Ground-Wing package has `methodology.format = fluidsbench-method-v1`. It covers the two surface fields of [`methodology-contract.json`](methodology-contract.json), and in the `surface_and_volume` scope also the two volume fields. A model name is not sufficient. The record gives:

- **Components.** Each architecture component, with its family, role, layer description, parameter count and key hyperparameters.
- **Parameters.** The exact total of learned scalar parameters that the inference loads, and the number of parameters that you trained.
- **Inputs.** Each input feature, and the component that reads it.
- **Fields.** For each necessary field, the component that makes it. Also tell whether the field is a direct model output or a value that the pipeline calculates from an output.
- **Data processing.** The normalisation, the preprocessing and the sampling during training.
- **Training stages.** The components that each stage changes, the loss, the optimiser, the schedule, the batch definition and the duration. Also give one seed for each stochastic run, and the measured compute.
- **Checkpoints.** One SHA-256 entry for each checkpoint file that the model reads, with its scope, role and selection rule.
- **Inference compute.** The hardware, the maximum number of devices at the same time and the number of test cases. Also give the wall time without queue time, the total device time, and the parts of the pipeline that the time includes.

The compute values must agree. In each training stage, `aggregate_device_hours` must not be more than `max_concurrent_device_count` × `campaign_wall_time_hours`. Calculate the device-hours from the same wall time that you report, before you round. If you round the two values separately, the check can fail. For example, 2 devices for 6.6575 h give 13.315 device-hours. The rounded values 6.658 h and 13.32 device-hours fail the check, because 13.32 is more than 2 × 6.658 = 13.316. The inference `case_count` is the number of test cases in your split.

Each architecture component must be in the `component_ids` of at least one training stage. This rule also applies to a component without learned parameters, for example a fixed positional encoding. Put such a component in the `component_ids` of the stage that trains the model around it. Then write in the stage notes that the stage does not change it.

The assembler calculates `parameter_count_millions` from `architecture.total_parameter_count`. The component counts must add up to the total. The assembler stops for a broken component reference, a wrong count, a duplicate ID, a missing field or a wrong case count.

Calculate each checkpoint SHA-256 from the file that the loader reads, for example with `sha256sum checkpoint.pt`. A model in more than one file has one entry for each file. Do not use the hash of an archive that contains the files.

The [package guide](../../examples/ground-wing-v3-candidate/README.md) gives the other rules of the package configuration and the format of the discretization records.

</details>

## 2. Predict on the native supports

The source dataset is `andreacenzato/Ground-Wing` on the Hugging Face Hub. [`proposal/native-source-pin.json`](proposal/native-source-pin.json) gives the path, the size and the SHA-256 of each test file. Use the pin, not a list of the folder. `fetch-data` downloads the files at the pinned revision.

For each test case `run_<geometry>_<FRH><RRH>`:

1. Read `runs/<case>/boundary_<tag>.vtp`. Do not remesh or triangulate it. Predict `MeanPressureCoefficient` (1 component) and `MeanWallShearStress` (3 components, Pa) as `CellData`, one row for each polygon, in the raw cell order.
2. For `surface_and_volume`, read `runs/<case>/volume_<tag>.vtu`. Do not remesh it. Predict `MeanPressureCoefficient` (1 component) and `DimensionlessMeanVelocity` (U/U<sub>∞</sub>, 3 components) as `PointData` for each point inside the training box.

The training box is x = −2.66 … 7.4571 m, y = −1.5 … 1.5 m and z = −0.001 … 3.0 m. It starts 1 mm below z = 0, because some native floor points are up to 1.1e-4 m below z = 0. The support of each case has the box mask. Use it to select the points:

```python
import numpy as np
from reference.ground_wing.geometry import unpack_mask

packed = np.load("support/ground-wing/run_0158_3030/volume_box_point_mask_0158_3030.npy")
inside = unpack_mask(packed, point_count)  # point_count: number of points in the VTU
box_point_ids = np.flatnonzero(inside)     # row k of the volume prediction is box_point_ids[k]
```

Cp is the static gauge pressure divided by q<sub>∞</sub> = 1485.725 Pa, with the freestream static pressure at 0 Pa gauge. The [owner statement](OWNER_PRESSURE_REFERENCE.md) records this reference. The wall shear is in Pa. The velocity is U/U<sub>∞</sub> with U<sub>∞</sub> = 50 m/s. The coordinates are in metres.

## 3. Use the prediction chunks correctly

A prediction chunk holds a contiguous interval of rows and their fields. Across a case, the intervals must cover all rows from 0 to the row count with no gap and no overlap. Write the chunks with the writer of the reference package:

```python
from reference.ground_wing.prediction_chunks import (
    SURFACE_SUPPORT_ID, VOLUME_SUPPORT_ID, write_prediction,
)

write_prediction(
    "my-entry/cases/run_0158_3030/surface", "run_0158_3030", SURFACE_SUPPORT_ID,
    {"MeanPressureCoefficient": cp, "MeanWallShearStress": tau},
)
write_prediction(
    "my-entry/cases/run_0158_3030/volume", "run_0158_3030", VOLUME_SUPPORT_ID,
    {"MeanPressureCoefficient": cp_box, "DimensionlessMeanVelocity": u_box},
)
```

| Support | Rows | Arrays |
|---|---|---|
| `ground_wing_surface_native_cells` | One for each VTP polygon | `MeanPressureCoefficient: [N]`, `MeanWallShearStress: [N, 3]` |
| `ground_wing_volume_native_points` (`surface_and_volume` only) | One for each VTU point inside the box | `MeanPressureCoefficient: [N]`, `DimensionlessMeanVelocity: [N, 3]` |

- Each chunk holds at most 1,000,000 rows. The writer uses Float32. Float64 is also permitted.
- The `raw_cell_id` array of a chunk is the row index. For the volume, the row index counts the points inside the box. It is not the raw VTU point ID.
- All values must be finite. A polygon with an area of exactly 0 has weight 0, but it still needs a finite value.
- The manifest records the SHA-256 of each chunk. If you change a chunk, write the manifest again.

The chunks do not change a metric. For each case, the evaluator adds the weighted squared error and the weighted squared truth over all chunks. It calculates the relative L2 only for the full case. The surface metrics use the polygon areas of the support as weights. The volume metrics give each point in the box the same weight.

## 4. What the evaluator calculates

Use the FluidsBench reference evaluator. Do not calculate the forces or the profiles with a different method. The evaluator calculates these values from your native predictions:

- **Forces.** It integrates the predicted Cp and wall shear over the polygons, with U<sub>∞</sub> = 50 m/s, ρ = 1.18858 kg/m³ and A<sub>ref</sub> = 1 m². C<sub>m</sub> is the +y moment about the quarter-chord point of the centreline section, positive nose-up. L<sub>ref</sub> is the centreline chord of the case. The R² of C<sub>l</sub>, C<sub>d</sub> and C<sub>m</sub> is `1 − SSE/SST` against the identity line.
- **Cp cuts.** 39 plane cuts at y = −0.95 … +0.95 m, one every 0.05 m. Each sample is one cut segment with the Cp of its raw VTP polygon. The evaluator calculates the cuts in both scopes.
- **Velocity profiles.** For `surface_and_volume` only. There are 117 vertical lines at the leading edge, the suction peak and the trailing edge of the stations. Each line goes from the ground to 0.5 mm below the wing. There are also 2 wake lines at y = ±1.0075 m behind the endplates. Each sample is one native volume point.

<details>
<summary>Profile weights, score caps and the overall score</summary>

The profile metrics are global R² values. Each case and each line gets the same total weight. Inside a line or a cut, the evaluator normalises the trapezoid weights along the arc length to a sum of 1. It ignores a sample without a containing cell, and it never bridges a gap. [`profile-definition-v1.json`](profile-definition-v1.json) gives the full rules. The support of each case contains the frozen sample locations, so you do not make them.

| Group | Component | Weight | Score |
|---|---|---|---|
| Fields | Surface Cp rel-L2, area-weighted | 0.15 | `100 × max(0, 1 − E / 15 %)` |
| Fields | Wall shear rel-L2, area-weighted, vector | 0.10 | `100 × max(0, 1 − E / 20 %)` |
| Fields | Volume velocity rel-L2, points in the box | 0.15 | `100 × max(0, 1 − E / 12 %)` |
| Fields | Volume Cp rel-L2, points in the box | 0.10 | `100 × max(0, 1 − E / 15 %)` |
| Forces | C<sub>l</sub> R² | 0.15 | `100 × clip(R², 0, 1)` |
| Forces | C<sub>d</sub> R² | 0.05 | `100 × clip(R², 0, 1)` |
| Forces | C<sub>m</sub> R² | 0.05 | `100 × clip(R², 0, 1)` |
| Profiles | Velocity profile R² | 0.15 | `100 × clip(R², 0, 1)` |
| Profiles | Cp cut R² | 0.10 | `100 × clip(R², 0, 1)` |

The overall score is the weighted sum. For a vector field, the evaluator uses the componentwise difference, not the difference of the magnitudes. The C<sub>d</sub> MAE, the C<sub>l</sub> MAE and the equal-entity relative L2 are report-only values with no weight.

</details>

## 5. Run the evaluator

Run these commands from the root of the repository. The example uses `stratified`.

```bash
python scripts/ground-wing.py fetch-data --split-id stratified --destination /data/ground-wing --dry-run
python scripts/ground-wing.py fetch-data --split-id stratified --destination /data/ground-wing
python scripts/ground-wing.py fetch-support --split-id stratified --destination support/ground-wing
python scripts/ground-wing.py validate-entry my-entry \
  --dataset-root /data/ground-wing --support-root support/ground-wing
python scripts/ground-wing.py evaluate-entry my-entry \
  --dataset-root /data/ground-wing --support-root support/ground-wing \
  --output work/my-result --resume
```

- `fetch-data --dry-run` shows the file list and the total size, and it downloads nothing. One case is approximately 2.2 GB.
- `fetch-support` checks each file against [`proposal/case-support-index.json`](proposal/case-support-index.json). If a file is different, the tool deletes it and stops.
- On a machine without network access, copy the data folder and the support folder, and add `--offline`.
- `evaluate-entry` evaluates each test case of the split and keeps a checkpoint for each case. Then it reduces the full split. The results go to `work/my-result/evaluation/`. `dataset-evidence.json` contains the split metrics and the scores.
- If the command stops, run it again. With `--resume`, the tool verifies each completed case and continues.

Do not calculate a missing score yourself. The evaluator stops for a missing, extra or duplicate case.

The commands give these status values when they complete without an error:

| Command or file | Status | Meaning |
|---|---|---|
| `evaluate-entry` | `complete_dev_evaluation` | The evaluation of the full split is complete. |
| `dataset-evidence.json` | `non_ranked_development_evidence_not_official_submission` | The evaluator calculated the scores, but they are not on the leaderboard yet. |
| `package` | `validated_dev_package` | The package is complete, and the candidate check passed. |
| `verify-package` | `valid_dev_package` | The package files agree with their hashes. |

These values are the expected result before the review. The words "dev" and "non-ranked" only tell you that the maintainers did not approve the result yet. A result goes on the leaderboard only after the review and the approval.

```bash
python scripts/ground-wing.py report --evaluation-root work/my-result/evaluation \
  --case-id run_0158_3030 --output work/run_0158_3030.html
```

The report shows the split metrics and the truth and predicted profiles of one case.

A `surface_and_volume` package has 158 profile series for each case: 39 Cp cuts, 117 ground-gap lines and 2 wake lines. A `surface_only` package has the 39 Cp cuts.

## 6. Make the package and submit

Use the [participant quickstart](QUICKSTART.md#make-the-package-and-submit) to run `scripts/ground-wing.py package` and `verify-package` on the full evaluation output. The [package guide](../../examples/ground-wing-v3-candidate/README.md) tells you how to write the package configuration and the discretization records.

```bash
python scripts/validate_submission.py --contributor-stage submissions/ground-wing/YOUR_SUBMISSION_ID
git add -- submissions/ground-wing/YOUR_SUBMISSION_ID/
git diff --cached --stat
```

- Put only the new result folder in a pull request to `main`. Do not change the specifications, the scripts or other submissions.
- Obey the [submission workflow](../../SUBMITTING.md) and the [result version rules](../../docs/RESULT_FORMAT.md#result-versions). Complete the contributor checklist.
- Keep your evaluation folder. The maintainers can ask for the evaluation evidence.
- CI checks the package. Then the maintainers review and approve it before they publish it on the leaderboard.
- The publication of the code, the model weights and the full predictions is optional.
