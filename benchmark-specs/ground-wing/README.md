# Ground-Wing scoring contract

This folder holds the FluidsBench contract for the Ground-Wing dataset. Ground-Wing contains RANS simulations of an inverted wing with endplates near a moving ground. Each run is one geometry at one front and one rear ride height.

Start with the [participant quickstart](QUICKSTART.md). The [participant guide](PARTICIPANT_GUIDE.md) gives each step from the data download to the pull request. The [package guide](../../examples/ground-wing-v3-candidate/README.md) gives the package configuration. The [dataset index](../README.md) gives the submission availability.

## Official support

All three splits accept submissions against [ground-wing-native-support-v1](scoring-support/ground-wing-native-support-v1/manifest.json).
The [submission specification](submission-spec.json) records approval and the validation receipt.
The evaluator, dataset version and profile files retain their original identifiers and internal draft labels so their hashes stay reproducible.
The participant tool validates the evaluated candidate against this release and binds the result to official support.

## Files

| File | Content |
|---|---|
| `submission-spec.json` | The scoring contract: scopes, supports, metrics, composite score and splits. |
| `methodology-contract.json` | The predicted fields that each prediction scope requires. |
| `profile-definition-v1.json` | The rules that locate the profile stations and lines for each case. |
| `splits/*.json` | The three official splits, with the case IDs from the published YAML files. |
| `proposal/native-source-pin.json` | The size and the SHA-256 of each native test file on Hugging Face. |
| `proposal/case-support-index.json` | The SHA-256 of each support file and the entity counts for each test case. |

## Source data

- Repository: `andreacenzato/Ground-Wing` on the Hugging Face Hub.
- The source pin records the hashes of the native files at revision `d638fc510531cc1ae56c9adb99788b2dbbdbae01`.
- The dataset has 810 public runs. The 40 sensitivity runs at FRH = RRH = 45 mm are not in a split, so 770 runs remain.
- A case ID has the form `run_<geometry>_<FRH><RRH>`, for example `run_0151_3030`.
- The three test sets have 215 memberships and 211 unique runs. The stratified and drag-outlier test sets share the four runs of geometry 0321. The scorer uses the list of each split on its own.

| Split | Train | Validation | Test |
|---|---|---|---|
| `stratified` | 547 | 72 | 71 |
| `drag_outlier` | 558 | 68 | 64 |
| `interpolated` | 547 | 72 | 80 |

## Predictions

A prediction gives values on the native entities, in the raw VTK order. Do not interpolate to another mesh.

| Support | Entities | Fields |
|---|---|---|
| Surface | All polygons of `boundary_<tag>.vtp`, CellData | `MeanPressureCoefficient`, `MeanWallShearStress` (Pa, 3 components) |
| Volume | The points of `volume_<tag>.vtu` inside the training box, PointData | `MeanPressureCoefficient`, `DimensionlessMeanVelocity` (U/U_inf, 3 components) |

- The training box is x = −2.66 … 7.4571 m, y = −1.5 … 1.5 m and z = −0.001 … 3.0 m. The native ground-floor points are up to 1.1e-4 m below z = 0. For this reason, the box starts 1 mm below z = 0.
- Row k of the volume prediction is the k-th raw point ID inside the box.
- The prediction format is `ground-wing-native-prediction-chunks-v1`. Each chunk holds at most 1,000,000 rows.
- The evaluator rejects a missing row, an extra row, a non-finite value and a wrong association.

There are two prediction scopes:

- `surface_and_volume`: the surface and the volume predictions are necessary.
- `surface_only`: the volume prediction is not permitted. The three volume components keep their weight and get a score of 0. The maximum overall score is 60.

## Metrics

| Group | Component | Weight | Transform |
|---|---|---|---|
| Fields | Surface Cp rel-L2, area-weighted | 0.15 | `bounded_error`, cap 15 % |
| Fields | Wall shear rel-L2, area-weighted, vector | 0.10 | `bounded_error`, cap 20 % |
| Fields | Volume velocity rel-L2, points in the box | 0.15 | `bounded_error`, cap 12 % |
| Fields | Volume Cp rel-L2, points in the box | 0.10 | `bounded_error`, cap 15 % |
| Forces | Cl R², identity line | 0.15 | `bounded_quality` |
| Forces | Cd R², identity line | 0.05 | `bounded_quality` |
| Forces | C_m R², identity line | 0.05 | `bounded_quality` |
| Profiles | Velocity profile R² | 0.15 | `bounded_quality` |
| Profiles | Cp cut R² | 0.10 | `bounded_quality` |

- The evaluator calculates the rel-L2 for each case and then takes the mean over the cases of the split. For a vector, it uses the componentwise difference, not the difference of the magnitudes.
- The evaluator integrates Cd, Cl and C_m from the predicted surface fields. A participant cannot submit force coefficients.
- The force reference values are U_inf = 50 m/s, ρ = 1.18858 kg/m³ and A_ref = 1 m².
- C_m is the +y moment, positive nose-up, about the quarter-chord point of the centreline section. L_ref is the centreline chord of the case.
- A polygon with an area of exactly 0 has weight 0 and no force. The prediction must still give a finite value for it.
- The R² is `1 − SSE/SST` against the identity line. It is not the squared correlation coefficient.
- The paper metrics (Cd MAE, Cl MAE and the equal-entity rel-L2) are report-only.

## Profiles

The profile locations change from case to case, because chord, sweep, angle of attack and twist change with the geometry. `profile-definition-v1.json` gives the full rules.

- `cp_cut`: 39 plane cuts at y = −0.95 … +0.95 m, one every 0.05 m. Each segment maps to its raw VTP cell ID.
- `ground_gap_velocity`: 117 vertical lines at x_LE, x_SP and x_TE of each station. A line goes from the ground to 0.5 mm below the lower surface of the wing.
- `endplate_wake`: 2 lines along x at y = ±1.0075 m, from the endplate trailing edge to 6 m behind it. The height is the mean trailing-edge height of the tip sections.

Each velocity sample is one native volume point. The scorer ignores a sample without a containing cell. It never bridges a gap.

## Code

| Path | Function |
|---|---|
| `reference/ground_wing/profile_locations.py` | Locates the stations and resolves the volume lines. |
| `scripts/build_ground_wing_case_support.py` | Builds the support for one case. |
| `reference/ground_wing/evaluator.py` | Scores one case. |
| `reference/ground_wing/dataset_scorer.py` | Reduces the case evidence of one split. |
| `scripts/ground-wing.py` | The participant command line. |
