# Ground-Wing participant guide

This guide tells you how to make, check and evaluate a Ground-Wing prediction. The [contract](README.md) gives the scoring rules.

FluidsBench does not accept Ground-Wing submissions yet (`owner_review_required`). The tool gives development results only. These results are not official.

## 1. Prepare the runtime

The evaluator needs Linux, Python 3.12.13, NumPy 2.2.6 and VTK 9.5.2. Use the shared image:

```bash
docker build -f Dockerfile.native-participant -t fluidsbench-native .
docker run --rm -v "$PWD:/work" -w /work fluidsbench-native scripts/ground-wing.py --help
```

You can also install `requirements-native-participant.txt` in a Python 3.12.13 environment.

## 2. Get the test data

```bash
python scripts/ground-wing.py fetch-data --split-id stratified --destination data --dry-run
python scripts/ground-wing.py fetch-data --split-id stratified --destination data
```

- The command downloads the VTP and the VTU file of each test case from `andreacenzato/Ground-Wing` at the pinned revision.
- The `--dry-run` option shows the file list and the total size without a download. One case is approximately 2.2 GB.
- The split IDs are `stratified`, `drag_outlier` and `interpolated`.

## 3. Get the case support

```bash
python scripts/ground-wing.py fetch-support --split-id stratified
```

- The support of each case contains the polygon areas, the training-box mask and the profile locations.
- The tool checks each file against `proposal/case-support-index.json`.
- The default folder is `~/.cache/fluidsbench/ground-wing`. Use `--destination` to set a different folder.
- The maintainers did not publish the support upload revision yet. Until they publish it, use `--offline` with a local copy of the support.

## 4. Write the predictions

Make one folder for the entry:

```text
my-entry/
  entry.json
  cases/
    run_0158_3030/
      surface/manifest.json and chunk-00000.npz ...
      volume/manifest.json and chunk-00000.npz ...
```

`entry.json` has these keys:

```json
{
  "schema": "fluidsbench-ground-wing-entry-v1",
  "submission_id": "my-model-v1",
  "split_id": "stratified",
  "prediction_scope": "surface_and_volume"
}
```

- The `cases/` folder must contain each test case of the split and no other case.
- In the `surface_only` scope, a case folder contains only `surface/`.
- Write the chunks with the writer of the reference package:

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

- `cp` has one value for each VTP polygon, in the raw cell order. `tau` has shape (polygons, 3), in Pa.
- `cp_box` and `u_box` have one row for each volume point inside the box, in the raw point order. Use `reference.ground_wing.geometry.unpack_mask` with the box mask of the support to select these points.
- All values must be finite.

## 5. Check and evaluate

```bash
python scripts/ground-wing.py validate-entry my-entry --dataset-root data
python scripts/ground-wing.py evaluate-entry my-entry --dataset-root data --output evaluation
```

- `validate-entry` checks the entry, the case list, the prediction manifests and the native files before the evaluation starts.
- `evaluate-entry` scores each case and keeps a checkpoint for each case. If the command stops, run it again with `--resume`. The tool then verifies the completed cases and continues.
- If you change the predictions or the evaluator, the tool stops. Use a new output folder.
- The result is in `evaluation/evaluation/dataset-evidence.json`.

## 6. Make a report

```bash
python scripts/ground-wing.py report --evaluation-root evaluation/evaluation \
  --case-id run_0158_3030 --output report.html
```

The report shows the split metrics and the truth and predicted profiles of one case.

## 7. Make a package

```bash
python scripts/ground-wing.py package --evaluation-root evaluation/evaluation \
  --config package-config.json --discretization-cases cases.json --output package
python scripts/ground-wing.py verify-package package
```

`examples/ground-wing-v3-candidate/` contains an example configuration. A package is for review only until FluidsBench accepts submissions.
