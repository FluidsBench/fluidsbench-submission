"""The Ground-Wing scoring-support manifest: support declarations and case sets.

The declarations follow ``schemas/scoring-support/v1/``. The support files are
on Hugging Face under ``scoring-support/ground-wing-native-support-v1/cases/``.
An artifact URL contains the upload revision, so the manifest can be written
only after the upload. ``npy`` is not an allowed artifact format. For this
reason, each support instance lists ``case-support.json``, which binds the area
and box-mask arrays by their SHA-256.
"""

from __future__ import annotations

from reference.ground_wing import package as gw

GENERATOR_PARAMETERS = {"note": "synthetic test support"}


def _quantity(quantity_id, fields, association):
    names = ("value",) if len(fields) == 1 else ("x", "y", "z")
    return {
        "id": quantity_id,
        "unit": "",
        "components": [
            {"id": n, "target_field": f, "target_association": association, "prediction_field": f}
            for n, f in zip(names, fields)
        ],
    }


def _binding(metric, quantity, reduction, weighting, dataset_weighting, aggregation, evidence):
    return {
        "metric_id": metric,
        "quantity_id": quantity,
        "reduction": reduction,
        "weighting": weighting,
        "dataset_weighting": dataset_weighting,
        "aggregation": aggregation,
        "case_evidence": evidence,
    }


def _coverage():
    return {"count_fraction": 1.0, "weight_fraction": 1.0, "unmapped_count": 0}


def _generator(generator_id, version, parameters=None):
    return {
        "mode": "reference_generator",
        "generator_id": generator_id,
        "generator_version": version,
        "parameters": dict(parameters or GENERATOR_PARAMETERS),
        "support_id_rule": {"kind": "source_entity_index"},
        "weight_rule": {"kind": "uniform"},
    }


def supports(version: str, parameters: dict | None = None) -> list[dict]:
    macro = "per_geometry_then_macro_average"
    return [
        {
            "id": gw.SURFACE,
            "domain": "surface",
            "location_definition": {
                "mode": "native_entities",
                "format": "vtk_xml_polydata",
                "artifact_role": "public-boundary-vtp",
                "entity": "cell",
                "selection": {"kind": "all_entities"},
                "coordinate_rule": "face_centres_v1",
                "ordering": "source_entity_index",
                "support_id_rule": {"kind": "source_entity_index"},
                "weight_rule": {"kind": "canonical_rule", "rule_id": "ground-wing-openfoam-face-area", "rule_version": "1"},
            },
            "quantities": [
                _quantity("cp", ["MeanPressureCoefficient"], "cell_data"),
                _quantity("wss", ["MeanWallShearStress_x", "MeanWallShearStress_y", "MeanWallShearStress_z"], "cell_data"),
            ],
            "metric_bindings": [
                _binding("surface_pressure_rel_l2", "cp", "relative_l2_percent", "support_weights", "surface_face_area", macro, "metric_value"),
                _binding("surface_pressure_equal_entity_rel_l2", "cp", "relative_l2_percent", "uniform", "surface_entities_equal", macro, "metric_value"),
                _binding("surface_wall_shear_rel_l2", "wss", "relative_l2_percent", "support_weights", "surface_face_area", macro, "metric_value"),
                _binding("surface_wall_shear_equal_entity_rel_l2", "wss", "relative_l2_percent", "uniform", "surface_entities_equal", macro, "metric_value"),
            ],
            "required_coverage": _coverage(),
            "extrapolation_policy": "forbidden",
        },
        {
            "id": gw.VOLUME,
            "domain": "volume",
            "location_definition": {
                "mode": "native_entities",
                "format": "vtk_xml_unstructured_grid",
                "artifact_role": "public-volume-vtu",
                "entity": "point",
                "selection": {"kind": "explicit_entity_ids", "artifact_role": "case-support"},
                "coordinate_rule": "source_point",
                "ordering": "source_entity_index",
                "support_id_rule": {"kind": "source_entity_index"},
                "weight_rule": {"kind": "uniform"},
            },
            "quantities": [
                _quantity("cp", ["MeanPressureCoefficient"], "point_data"),
                _quantity("velocity", ["DimensionlessMeanVelocity_x", "DimensionlessMeanVelocity_y", "DimensionlessMeanVelocity_z"], "point_data"),
            ],
            "metric_bindings": [
                _binding("volume_velocity_rel_l2", "velocity", "relative_l2_percent", "uniform", "volume_points_equal", macro, "metric_value"),
                _binding("volume_pressure_rel_l2", "cp", "relative_l2_percent", "uniform", "volume_points_equal", macro, "metric_value"),
            ],
            "required_coverage": _coverage(),
            "extrapolation_policy": "forbidden",
        },
        {
            "id": gw.FORCE,
            "domain": "scalar_case",
            "location_definition": _generator("ground-wing-native-field-force-integration-v1", version, parameters),
            "quantities": [
                _quantity("cd", ["cd"], "generated"),
                _quantity("cl", ["cl"], "generated"),
                _quantity("c_pitch", ["c_pitch"], "generated"),
            ],
            "metric_bindings": [
                _binding("cd_r2", "cd", "r2", "uniform", "cases_equal", "all_test_cases", "aggregate_only"),
                _binding("cl_r2", "cl", "r2", "uniform", "cases_equal", "all_test_cases", "aggregate_only"),
                _binding("c_pitch_r2", "c_pitch", "r2", "uniform", "cases_equal", "all_test_cases", "aggregate_only"),
                _binding("c_drag_mae", "cd", "mae", "uniform", "cases_equal", "all_test_cases", "metric_value"),
                _binding("c_lift_mae", "cl", "mae", "uniform", "cases_equal", "all_test_cases", "metric_value"),
            ],
            "required_coverage": _coverage(),
            "extrapolation_policy": "forbidden",
        },
        {
            "id": gw.CP_PROFILES,
            "domain": "line",
            "location_definition": _generator(gw.CP_PROFILES, version, parameters),
            "quantities": [_quantity("pressure_coefficient", ["pressure_coefficient"], "generated")],
            "metric_bindings": [
                _binding("cp_cut_r2", "pressure_coefficient", "r2", "uniform",
                         "segment_trapezoid_weights_normalised_per_series", "flatten_all_required_profile_samples", "aggregate_only"),
            ],
            "required_coverage": _coverage(),
            "extrapolation_policy": "forbidden",
        },
        {
            "id": gw.VELOCITY_PROFILES,
            "domain": "line",
            "location_definition": _generator(gw.VELOCITY_PROFILES, version, parameters),
            "quantities": [_quantity("velocity_magnitude_ratio", ["velocity_magnitude_ratio"], "generated")],
            "metric_bindings": [
                _binding("velocity_profile_r2", "velocity_magnitude_ratio", "r2", "uniform",
                         "segment_trapezoid_weights_normalised_per_series", "flatten_all_required_profile_samples", "aggregate_only"),
            ],
            "required_coverage": _coverage(),
            "extrapolation_policy": "forbidden",
        },
    ]
