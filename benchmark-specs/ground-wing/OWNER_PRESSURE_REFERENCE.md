# Ground-Wing pressure reference: dataset-owner statement

This note records the pressure reference of the Ground-Wing fields. The dataset owner gave this statement. The [pressure reference guide](../../docs/PRESSURE_REFERENCES.md#ground-wing) uses this note as its evidence.

## Record

| Field | Value |
|---|---|
| Stated by | andrea-cenzato, author of the Ground-Wing dataset (`andreacenzato/Ground-Wing` on the Hugging Face Hub) |
| Date | 2026-12-21 |
| Fields | `MeanPressureCoefficient` in the surface VTP files (CellData) and in the volume VTU files (PointData) |

## Statement

- `MeanPressureCoefficient` is the static gauge pressure divided by the freestream dynamic pressure: Cp = p<sub>gauge</sub> / q<sub>∞</sub>.
- The gauge zero is the freestream static pressure: p<sub>∞</sub> = 0 Pa gauge.
- q<sub>∞</sub> = 0.5 ρ U<sub>∞</sub><sup>2</sup> = 0.5 × 1.18858 kg/m³ × (50 m/s)<sup>2</sup> = 1485.725 Pa.
- The surface and the volume fields use the same reference.

## Effect on the evaluation

- The evaluator scores the released `MeanPressureCoefficient` directly. It does not subtract a reference pressure, and it does not convert the coefficient.
- The evaluator integrates the forces from the predicted Cp and wall shear with q<sub>∞</sub> above and A<sub>ref</sub> = 1 m².
- To get the gauge pressure in Pa from a coefficient, use p<sub>gauge</sub> = Cp × q<sub>∞</sub>.
