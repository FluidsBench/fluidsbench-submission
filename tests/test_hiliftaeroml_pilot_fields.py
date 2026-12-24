"""Small known-answer pilot rows; no predictions, archives or release data needed."""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

from reference.hiliftaeroml.pilot_fields import map_fields
from scripts import assemble_hiliftaeroml_schema_v3_candidate as assembler
from scripts import validate_submission as validator

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = (
    ROOT / "benchmark-specs/hiliftaeroml/scoring-support"
    / "hiliftaeroml-native-all-splits-support-v1-candidate/manifest.json"
)


def _stats(count, components, weight, sse, sst, absolute_error, absolute_truth):
    return {
        "entity_count": count,
        "component_count": components,
        "weight": weight,
        "squared_error": sse,
        "squared_truth": sst,
        "absolute_error": absolute_error,
        "absolute_truth": absolute_truth,
    }


def _pilot_case():
    # Surface point weights [1, 3], pressure truth [2, 4], error [1, 0].
    # Shear truth [(1,-2,2), (2,-1,0)], error [(1,-1,0), (0,0,-2)].
    return {
        "case_id": "test-b",
        "coverage": {
            domain: dict(expected_count=n, predicted_count=n, missing_count=0, duplicate_count=0)
            for domain, n in (("surface", 2), ("volume", 3))
        },
        "field_statistics": {
            "surface_pressure": {
                "primary": _stats(2, 1, 4, 1, 52, 1, 14),
                "equal_entity": _stats(2, 1, 2, 1, 20, 1, 6),
                "dimensional_scale": 6,
            },
            "surface_wall_shear": {
                "primary": _stats(2, 3, 4, 14, 24, 8, 14),
                "equal_entity": _stats(2, 3, 2, 6, 14, 4, 8),
                "dimensional_scale": 6,
            },
            "volume_pressure": {
                "primary": _stats(3, 1, 3, 2, 9, 2, 5),
                "dimensional_scale": 6,
            },
            "volume_velocity": {
                "primary": _stats(3, 3, 3, 4, 16, 4, 10),
                "dimensional_scale": 90,
            },
        },
        "forces": {
            "truth": {"Cd": 0.1, "Cl": 1.0, "CmPitch": -0.1},
            "prediction": {"Cd": 0.12, "Cl": 1.1, "CmPitch": -0.12},
        },
        "metric_values": {
            "surface_pressure_rel_l2": 100 * math.sqrt(1 / 52),
            "surface_pressure_equal_entity_rel_l2": 100 * math.sqrt(1 / 20),
            "surface_pressure_rel_l1": 100 / 14,
            "surface_pressure_mae": 1.5,
            "surface_pressure_rmse": 3,
            "surface_wall_shear_rel_l2": 100 * math.sqrt(14 / 24),
            "surface_wall_shear_equal_entity_rel_l2": 100 * math.sqrt(6 / 14),
            "surface_wall_shear_rel_l1": 800 / 14,
            "surface_wall_shear_mae": 4,
            "surface_wall_shear_rmse": 6 * math.sqrt(14 / 12),
            "volume_pressure_rel_l2": 100 * math.sqrt(2 / 9),
            "volume_pressure_rel_l1": 40,
            "volume_pressure_mae": 4,
            "volume_pressure_rmse": 6 * math.sqrt(2 / 3),
            "volume_velocity_rel_l2": 50,
            "volume_velocity_rel_l1": 40,
            "volume_velocity_mae": 40,
            "volume_velocity_rmse": 60,
            "c_drag_mae": 0.02,
            "c_lift_mae": 0.1,
            "c_pitch_mae": 0.02,
            "cp_cut_r2": -0.75,
            "velocity_profile_r2": 0.875,
        },
    }


def _surface_case():
    case = _pilot_case()
    del case["coverage"]["volume"]
    for section in ("field_statistics", "metric_values"):
        case[section] = {
            key: value for key, value in case[section].items() if not key.startswith("volume_")
        }
    case["metric_values"]["velocity_profile_r2"] = None
    case["profile_metadata"] = {"volume_velocity": {"submitted": False}}
    return case


def _assembler_record(case, domain, support_id, bindings):
    # Independent native layout: weight_sum is over scalar components, unlike
    # pilot weight. Bind to the real candidate manifest and assembler reducer.
    inputs = {
        "surface": [
            ("dual_area", "pressure", "surface_pressure", 1, 52, 4),
            ("equal_node", "pressure", "surface_pressure_equal_entity", 1, 20, 2),
            ("dual_area", "tau_wall", "surface_wall_shear", 14, 24, 12),
            ("equal_node", "tau_wall", "surface_wall_shear_equal_entity", 6, 14, 6),
        ],
        "volume": [
            ("equal_valid_node", "pressure", "volume_pressure", 2, 9, 3),
            ("equal_valid_node", "velocity", "volume_velocity", 4, 16, 9),
        ],
    }
    values = case["metric_values"]
    weightings, fields = {}, {}
    for weighting, field, prefix, sse, sst, weight in inputs[domain]:
        metrics = {"relative_l2_percent": values[prefix + "_rel_l2"]}
        if weighting != "equal_node":
            metrics["relative_l1_percent"] = values[prefix + "_rel_l1"]
            fields[field] = {"dimensional": {k: values[f"{prefix}_{k}"] for k in ("mae", "rmse")}}
        weightings.setdefault(weighting, {})[field] = {
            "metrics": metrics,
            "sufficient_statistics": {
                "sum_squared_error": sse, "sum_squared_truth": sst, "weight_sum": weight,
            },
        }
    record, _ = assembler._field_support_record(
        case_id=case["case_id"],
        support_id=support_id,
        native_support={
            "coverage": {"point_count": case["coverage"][domain]["expected_count"]},
            "weightings": weightings,
        },
        concise_case={"domains": {domain: {"fields": fields}}},
        bindings=bindings[support_id],
    )
    return record


class PilotFieldsTests(unittest.TestCase):
    def test_case_schema_and_numerical_parity_with_both_native_supports(self):
        case = _pilot_case()
        case["profile_metadata"] = {"not_for_export": True}
        before = copy.deepcopy(case)
        row = map_fields([case])["test-b"]
        self.assertEqual(case, before)
        self.assertEqual(row["case_id"], "test-b")
        schema = json.loads((ROOT / "schemas/v3/case-metrics.schema.json").read_text())
        Draft202012Validator({"$ref": "#/$defs/case", "$defs": schema["$defs"]}).validate(row)
        bindings = assembler._support_bindings(json.loads(MANIFEST.read_text()))
        surface, volume, scalar = row["supports"]
        for record, domain, support_id in (
            (surface, "surface", assembler.SURFACE_SUPPORT_ID),
            (volume, "volume", assembler.VOLUME_SUPPORT_ID),
        ):
            with self.subTest(domain=domain):
                self.assertEqual(record, _assembler_record(case, domain, support_id, bindings))
        self.assertAlmostEqual(
            surface["metric_values"]["surface_wall_shear_mae"], 4 * 574.5631077637795
        )
        self.assertAlmostEqual(volume["metric_values"]["volume_velocity_rmse"], 1.524)
        self.assertEqual(scalar["support_id"], assembler.SCALAR_SUPPORT_ID)
        self.assertEqual(scalar["support_count"], 1)
        self.assertEqual(scalar["metric_sufficient_statistics"], {})
        self.assertEqual(set(scalar["metric_values"]), {"c_drag_mae", "c_lift_mae", "c_pitch_mae"})
        self.assertEqual(row["nonspatial_metric_values"], {
            **scalar["metric_values"], "cp_cut_r2": -0.75, "velocity_profile_r2": 0.875,
        })

    def test_signed_force_evidence_replays_split_r2_and_maes(self):
        first, second = _pilot_case(), _pilot_case()
        second["case_id"] = "test-a"
        second["forces"] = {
            "truth": {"Cd": 0.3, "Cl": 2.0, "CmPitch": -0.2},
            "prediction": {"Cd": 0.25, "Cl": 1.8, "CmPitch": -0.15},
        }
        second["metric_values"].update(c_drag_mae=0.05, c_lift_mae=0.2, c_pitch_mae=0.05)
        rows = map_fields([first, second])
        self.assertEqual(list(rows), ["test-b", "test-a"])
        self.assertEqual(rows["test-b"]["force_coefficients"], {
            "predicted_c_drag": 0.12, "truth_c_drag": 0.1,
            "predicted_c_lift": 1.1, "truth_c_lift": 1.0,
            "predicted_c_pitch": -0.12, "truth_c_pitch": -0.1,
        })
        errors = []
        validator._validate_hiliftaeroml_force_metric_bindings(
            errors.append,
            submission={"metric_values": {
                "cd_r2": 0.855, "cl_r2": 0.9,
                "c_drag_mae": 0.035, "c_lift_mae": 0.15, "c_pitch_mae": 0.035,
            }},
            case_metrics={"cases": list(rows.values())},
        )
        self.assertEqual(errors, [])

    def test_every_field_and_force_metric_requires_replay_parity(self):
        for key in _pilot_case()["metric_values"]:
            if key.endswith("_r2"):
                continue  # Profiles require separate payload replay.
            case = _pilot_case()
            case["metric_values"][key] += 1e-8
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                map_fields([case])

    def test_incomplete_or_invalid_evidence(self):
        for path, value in (
            ("coverage.volume.predicted_count", 2),
            ("coverage.surface.missing_count", False),
            ("coverage.surface.duplicate_count", 1),
            ("field_statistics.volume_pressure.primary.entity_count", 2),
            ("field_statistics.volume_velocity.primary.weight", 9),
            ("field_statistics.surface_wall_shear.primary.component_count", 1),
            ("field_statistics.surface_pressure.primary.component_count", True),
            ("field_statistics.surface_pressure.equal_entity.weight", 4),
            ("field_statistics.surface_wall_shear.equal_entity.squared_truth", 0),
            ("field_statistics.surface_pressure.primary.absolute_truth", -1),
            ("field_statistics.volume_velocity.dimensional_scale", 0),
            ("metric_values.volume_velocity_rmse", 1.524),  # Already converted to SI.
            ("metric_values.cp_cut_r2", float("nan")),
            ("metric_values.velocity_profile_r2", None),
            ("forces.prediction.CmPitch", float("inf")),
            ("forces.truth.Cl", True),
            ("forces.truth.Cd", "0.1"),
        ):
            case = _pilot_case()
            node = case
            *parents, key = path.split(".")
            for parent in parents:
                node = node[parent]
            node[key] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "test-b"):
                map_fields([case])

    def test_zero_errors_still_require_consistent_scale_and_dual_area(self):
        case = _pilot_case()
        for field in case["field_statistics"].values():
            field["primary"].update(squared_error=0, absolute_error=0)
            if "equal_entity" in field:
                field["equal_entity"].update(squared_error=0, absolute_error=0)
        for key in case["metric_values"]:
            if key.startswith(("surface_", "volume_")):
                case["metric_values"][key] = 0
        row = map_fields([case])["test-b"]
        for support in row["supports"][:2]:
            self.assertEqual(set(support["metric_values"].values()), {0.0})
        fields = case["field_statistics"]
        fields["volume_pressure"]["dimensional_scale"] = 7
        with self.assertRaisesRegex(ValueError, "q_inf"):
            map_fields([case])
        fields["volume_pressure"]["dimensional_scale"] = 6
        fields["surface_wall_shear"]["primary"]["weight"] = 12
        with self.assertRaisesRegex(ValueError, "dual-area"):
            map_fields([case])

    def test_surface_only_matches_full_surface_forces_and_cp_exactly(self):
        full = map_fields([_pilot_case()])
        self.assertEqual(full, map_fields([_pilot_case()], scope="surface_and_volume"))
        expected = full["test-b"]
        del expected["supports"][1]
        del expected["nonspatial_metric_values"]["velocity_profile_r2"]
        case = _surface_case()
        before = copy.deepcopy(case)
        self.assertEqual(map_fields([case], scope="surface_only"), {"test-b": expected})
        self.assertEqual(case, before)
        del case["metric_values"]["velocity_profile_r2"]
        del case["profile_metadata"]
        self.assertEqual(map_fields([case], "surface_only"), {"test-b": expected})

    def test_surface_only_rejects_each_kind_of_volume_evidence(self):
        full = _pilot_case()
        for section, extra in (
            ("coverage", {"volume": full["coverage"]["volume"]}),
            ("field_statistics", {"volume_velocity": full["field_statistics"]["volume_velocity"]}),
            ("metric_values", {"volume_pressure_rmse": 0.0}),
            ("metric_values", {"volume_velocity_rel_l2": 50.0}),
            ("metric_values", {"velocity_profile_r2": 0.0}),
            ("profile_metadata", {"volume_velocity": {"submitted": True}}),
            ("regional_statistics", {"volume_pressure": []}),
            ("native_volume_sidecars", {}),
        ):
            case = _surface_case()
            case.setdefault(section, {}).update(extra)
            with self.subTest(section=section, keys=list(extra)), self.assertRaises(ValueError):
                map_fields([case], "surface_only")

    def test_scope_is_explicit_and_surface_replay_is_still_required(self):
        with self.assertRaisesRegex(ValueError, "surface and volume"):
            map_fields([_surface_case()])
        with self.assertRaisesRegex(ValueError, "scope"):
            map_fields([_pilot_case()], "auto")
        for key in ("cp_cut_r2", "surface_pressure_rel_l2", "c_pitch_mae"):
            case = _surface_case()
            del case["metric_values"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                map_fields([case], scope="surface_only")

    def test_no_partial_rows_or_imputation(self):
        case = _pilot_case()
        for cases in ([], [case, case], [{**case, "case_id": "../case"}], [case["metric_values"]]):
            with self.assertRaises(ValueError):
                map_fields(cases)
        del case["forces"]["prediction"]["CmPitch"]
        with self.assertRaisesRegex(ValueError, "CmPitch"):
            map_fields([case])
        case = _pilot_case()
        del case["coverage"]["volume"]
        with self.assertRaisesRegex(ValueError, "surface and volume"):
            map_fields([case])
