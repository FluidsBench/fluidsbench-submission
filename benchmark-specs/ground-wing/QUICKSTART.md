# Ground-Wing participant quickstart

FluidsBench does not accept Ground-Wing submissions yet. You can use the tool for local development evaluation only. The [participant guide](PARTICIPANT_GUIDE.md) gives each step.

- Train on the train and validation lists of one split in `splits/`. Use the test list only for evaluation.
- Predict the native surface polygons. In the `surface_and_volume` scope, also predict the native volume points inside the training box. The [contract](README.md) gives the fields and the box.
- Write the predictions in the `ground-wing-native-prediction-chunks-v1` format with `reference.ground_wing.prediction_chunks.write_prediction`.
- The evaluator integrates the forces from the predicted surface fields. Do not submit force coefficients.
- A `surface_only` result can get at most 60 of 100 points.

```bash
python scripts/ground-wing.py fetch-data --split-id stratified --destination data
python scripts/ground-wing.py fetch-support --split-id stratified
python scripts/ground-wing.py evaluate-entry my-entry --dataset-root data --output evaluation
```

See [Submitting a result](../../SUBMITTING.md) for the review process.
