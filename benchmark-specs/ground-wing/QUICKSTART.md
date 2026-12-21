# Ground-Wing submission guide

Use a clone of the current `main` branch. The participant command downloads the pinned data and the scoring support, and checks the entry. Then it evaluates the full official test split with recovery, and makes a checked result folder. The [participant guide](PARTICIPANT_GUIDE.md) gives the full rules. [Submitting a result](../../SUBMITTING.md) gives the review process.

## Install

On Linux, use Python 3.12.13:

```bash
python3.12 -m venv .venv-native
.venv-native/bin/pip install -r requirements-native-participant.txt
source .venv-native/bin/activate
python scripts/ground-wing.py --help
```

The requirements file pins NumPy 2.2.6, VTK 9.5.2 and `huggingface-hub` 1.27.0. A Linux container is also available. The last section gives the commands.

`evaluate-entry` stops if the Python version is not exactly 3.12.13. `validate-entry` does not check the version. Many Linux systems have a different 3.12 version, for example 3.12.3 on Ubuntu 24.04. If your system does not have 3.12.13, install it in your user space with one of these methods:

```bash
# uv
uv python install 3.12.13
uv venv --seed --python 3.12.13 .venv-native
# pyenv
pyenv install 3.12.13
"$(pyenv root)/versions/3.12.13/bin/python" -m venv .venv-native
```

Then install the requirements in `.venv-native` as shown above. Also use one of these methods if `python3.12 -m venv` stops with "ensurepip is not available".

## Describe the entry and make the predictions

Copy `examples/ground-wing-v3-candidate/entry.template.json` to `my-entry/entry.json`. Set your submission ID, one official split and one prediction scope:

- The official splits are `stratified` (71 test cases), `drag_outlier` (64) and `interpolated` (80).
- The scope is `surface_and_volume` or `surface_only`. A `surface_only` result can get at most 60 of 100 points.
- The tool takes the test cases from the published split. It does not accept a custom split, a custom case list or force coefficients. The evaluator always integrates the forces from the predicted surface pressure and wall shear.

Write the predictions with `reference.ground_wing.prediction_chunks.write_prediction`, in this layout, for each test case:

```text
my-entry/
  entry.json
  cases/
    run_0158_3030/
      surface/manifest.json
      surface/chunk-00000.npz ...
      volume/manifest.json
      volume/chunk-00000.npz ...
```

- The surface prediction has one row for each polygon of the native VTP, in the raw cell order.
- The volume prediction has one row for each native VTU point inside the training box, in the raw point order.
- For `surface_only`, do not write the `volume/` folder.
- Do not add other case folders or force files. Each chunk holds at most 1,000,000 rows.

The [participant guide](PARTICIPANT_GUIDE.md#2-predict-on-the-native-supports) gives the fields, the units and the training box.

## Prepare the inputs

The commands below use `stratified`. Use the split of `entry.json`. Look at the download plan first. The plan shows the files and the total size, and it downloads nothing.

```bash
python scripts/ground-wing.py fetch-data --split-id stratified \
  --destination /data/ground-wing --dry-run
python scripts/ground-wing.py fetch-data --split-id stratified \
  --destination /data/ground-wing
python scripts/ground-wing.py fetch-support --split-id stratified \
  --destination support/ground-wing
```

- `fetch-data` downloads the VTP and the VTU file of each test case from `andreacenzato/Ground-Wing` at the pinned revision. The full download is 154 GB for `stratified`, 143 GB for `drag_outlier` and 175 GB for `interpolated`. The tool uses the files that are already in the destination folder.
- `fetch-support` downloads the scoring support of each test case: the polygon areas, the training-box mask and the profile locations. The support is approximately 17 MB for each case. The tool checks each file against its SHA-256, and you can run the command again safely. You do not make the support yourself.
- For a compute node without network access, copy the data folder and the support folder from a connected machine. Then add `--offline` to the check and evaluation commands. If a support file is missing, the command stops before the evaluation starts.

## Check and evaluate

```bash
python scripts/ground-wing.py validate-entry my-entry \
  --dataset-root /data/ground-wing --support-root support/ground-wing
python scripts/ground-wing.py evaluate-entry my-entry \
  --dataset-root /data/ground-wing --support-root support/ground-wing \
  --output work/my-result --resume
```

- `validate-entry` checks the case list, the prediction manifests, the file sizes and the support before the evaluation starts.
- `evaluate-entry` checks the hashes, the NPZ arrays and the row order of each case, and then scores it. The split metrics, the profiles and the package inputs go to `work/my-result/evaluation/`.
- If the evaluation stops, run the same command again. The tool keeps a checkpoint for each case. With `--resume`, it verifies the predictions and the outputs of each completed case, and then continues.
- If the predictions, the evaluator, the runtime or the scoring contract change, the tool stops. Use a new output folder.
- The evaluation of the 64 `drag_outlier` cases took approximately 50 minutes on one Linux node.

The Cp cuts and the velocity profiles use normalised trapezoid weights along each line. Each case and each line gets the same total weight. The evaluator does not bridge gaps. The [contract](README.md#profiles) gives the profile families.

To see the truth and the predictions of one case, make a report:

```bash
python scripts/ground-wing.py report --evaluation-root work/my-result/evaluation \
  --case-id run_0158_3030 --output work/run_0158_3030.html
```

Use a case of your split. The table shows the metrics of the full split. The plots show the profiles of the selected case.

## Make the package and submit

Copy `examples/ground-wing-v3-candidate/package-config.template.json` to `my-entry/package-config.json`, and replace each `__REPLACE_...__` value. Write one discretization record for each test case in `my-entry/discretization-cases.jsonl`. The [package guide](../../examples/ground-wing-v3-candidate/README.md) gives the rules for the two files.

- The submission ID, the scope and the split must be the same as in `entry.json`.
- Do not change the release bindings.
- The evaluation does not make the model, training, inference or compute data. You must give them.

```bash
python scripts/ground-wing.py package --evaluation-root work/my-result/evaluation \
  --config my-entry/package-config.json \
  --discretization-cases my-entry/discretization-cases.jsonl \
  --checkpoint YOUR_CHECKPOINT_ID=/path/to/checkpoint \
  --output submissions/ground-wing/YOUR_SUBMISSION_ID
python scripts/ground-wing.py verify-package submissions/ground-wing/YOUR_SUBMISSION_ID
python scripts/validate_submission.py --contributor-stage submissions/ground-wing/YOUR_SUBMISSION_ID
```

- Give one `--checkpoint ID=PATH` for each checkpoint in the methodology. `package` compares the SHA-256 of each checkpoint file with the methodology. Then it assembles the result and checks it before it writes the output folder.
- `verify-package` checks a package again. It does not register or approve the package.

Put only `submissions/ground-wing/YOUR_SUBMISSION_ID/` in a pull request to `main`. The maintainers review and approve the result before they publish it on the leaderboard.

## Container

```bash
docker build -f Dockerfile.native-participant -t fluidsbench-native .
docker run --rm fluidsbench-native scripts/ground-wing.py --help
docker run --rm -v "$PWD:/work" -v /path/to/ground-wing:/data:ro -w /work \
  fluidsbench-native scripts/ground-wing.py evaluate-entry /work/my-entry \
  --dataset-root /data --support-root /work/support/ground-wing \
  --output /work/work/my-result --resume --offline
```

- The image has the pinned Linux runtime and the same participant command.
- Mount each input and output folder. For `fetch-data`, mount the data folder with write access.
- On a shared machine, add `--user "$(id -u):$(id -g)"` to `docker run`, so that the new files belong to you.
- Use the same image for each run that continues an evaluation.

Look at the [dataset leaderboard preview](https://fluidsbench.org/leaderboard-preview/?dataset=ground-wing). It has no submitted results. [Review and publication](../../SUBMITTING.md#see-the-leaderboard-and-follow-publication) tells you how an approved result gets into an official release.
