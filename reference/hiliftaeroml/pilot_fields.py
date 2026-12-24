"""Numerical crosswalk from pilot metrics/cases.json, not a package assembler.

The pilot's _domain enforces a one-to-one raw-ID join before recording complete
coverage. Its FieldAccumulator counts weights once per point, unlike the native
assembler input which sums weights over scalar components. _loads already uses
q_inf/q_ref and the degree-two body-y moment; do not rescale those coefficients.

A matching case record is not proof of a matching evaluation. In particular,
these rows alone cannot satisfy the candidate assembler's external checks.
"""

from __future__ import annotations

import math
import re

from .dimensional_units import native_error_to_si


# Keep diagnostics out of the closed schema's case objects.
PACKAGE_BLOCKERS = (
    "Verify the ordered split and support counts against the bound scoring-support release.",
    "Bind native support artifacts, membership, evaluator receipts and reference normalization "
    "(including any pilot recipe or CSV overrides).",
    "Verify the exact surface-load result, basis, q_inf/q_ref, quadrature, coverage and "
    "load/metric area reconciliation; the coefficient pairs alone do not certify these.",
    "Replay the submitted profile scores against the bound compact predictions and support.",
    "Surface-only rows do not satisfy the existing full-domain package requirements.",
)

_FIELDS = {
    "surface": ("surface_pressure", "surface_wall_shear"),
    "volume": ("volume_velocity", "volume_pressure"),
}
_SUPPORT_IDS = {
    "surface": "surface-native-points-v1",
    "volume": "volume-native-valid-points-v1",
    "scalar": "aerodynamic-case-coefficients-v1",
}


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label}: missing or invalid evidence object")
    return value


def _number(value: object, label: str) -> float:
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{label}: missing or non-finite number")


def _check(metrics: dict, key: str, expected: float) -> None:
    reported = _number(metrics.get(key), key)
    # Match the closed case/force validator, not the looser pilot tolerance.
    if reported < 0 or not math.isclose(reported, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"{key}: reported value differs from replay")


def _coverage(domain: str, coverage: dict) -> int:
    count = coverage.get("expected_count")
    if type(count) is not int or count <= 0:
        raise ValueError(f"{domain}: expected_count must be a positive integer")
    for key, expected in (("predicted_count", count), ("missing_count", 0), ("duplicate_count", 0)):
        if type(coverage.get(key)) is not int or coverage[key] != expected:
            raise ValueError(f"{domain}: incomplete native coverage ({key})")
    return count


def _support(domain: str, count: int, values: dict, statistics: dict) -> dict:
    return {
        "support_id": _SUPPORT_IDS[domain],
        "support_count": count,
        "scored_count": count,
        "coverage_fraction": 1.0,
        "weight_coverage_fraction": 1.0,
        "unmapped_count": 0,
        "extrapolated_count": 0,
        "metric_values": values,
        "metric_sufficient_statistics": statistics,
    }


def _sums(raw: object, label: str, count: int, components: int) -> dict:
    stats = _object(raw, label)
    for key, expected in (("entity_count", count), ("component_count", components)):
        if type(stats.get(key)) is not int or stats[key] != expected:
            raise ValueError(f"{label}: inconsistent {key}")
    sums = {}
    for key in ("weight", "squared_truth", "absolute_truth", "squared_error", "absolute_error"):
        value = _number(stats.get(key), f"{label}.{key}")
        if value < 0 or (value == 0 and key in ("weight", "squared_truth", "absolute_truth")):
            raise ValueError(f"{label}: invalid {key}")
        sums[key] = value
    return sums


def _field_support(domain: str, coverage: dict, fields: dict, metrics: dict) -> dict:
    count = _coverage(domain, _object(coverage.get(domain), domain))
    values, statistics = {}, {}
    for prefix in _FIELDS[domain]:
        field = _object(fields.get(prefix), prefix)
        components = 1 if prefix.endswith("pressure") else 3
        scale = _number(field.get("dimensional_scale"), f"{prefix}.dimensional_scale")
        if scale <= 0:
            raise ValueError(f"{prefix}: dimensional_scale must be positive")
        variants = ("primary", "equal_entity") if domain == "surface" else ("primary",)
        for variant in variants:
            sums = _sums(field.get(variant), f"{prefix}.{variant}", count, components)
            weight = sums["weight"]
            dual = domain == "surface" and variant == "primary"
            if not dual and weight != count:
                raise ValueError(f"{prefix}.{variant}: uniform weight differs from entity count")
            if dual:
                dataset_weighting = "surface_point_dual_area"
            elif domain == "surface":
                dataset_weighting = "surface_entities_equal"
            else:
                dataset_weighting = "volume_points_equal"

            key = prefix + ("_rel_l2" if variant == "primary" else "_equal_entity_rel_l2")
            l2 = 100.0 * math.sqrt(sums["squared_error"] / sums["squared_truth"])
            _check(metrics, key, l2)
            values[key] = l2
            statistics[key] = {
                "reduction": "relative_l2_percent",
                "weighting": "support_weights" if dual else "uniform",
                "dataset_weighting": dataset_weighting,
                "numerator": sums["squared_error"],
                "denominator": sums["squared_truth"],
                "entity_count": count,
                "total_weight": weight,
            }
            if variant == "equal_entity":
                continue

            # Only dimensional reductions use the scalar-component divisor.
            divisor = weight * components
            native = {
                "rel_l1": 100.0 * sums["absolute_error"] / sums["absolute_truth"],
                "mae": scale * sums["absolute_error"] / divisor,
                "rmse": scale * math.sqrt(sums["squared_error"] / divisor),
            }
            for suffix, value in native.items():
                key = f"{prefix}_{suffix}"
                _check(metrics, key, value)
                values[key] = value if suffix == "rel_l1" else native_error_to_si(key, value)
    return _support(domain, count, values, statistics)


def _force_values(forces: dict, metrics: dict) -> tuple[dict, dict]:
    truth = _object(forces.get("truth"), "forces.truth")
    prediction = _object(forces.get("prediction"), "forces.prediction")
    coefficients, errors = {}, {}
    for source, target in (("Cd", "c_drag"), ("Cl", "c_lift"), ("CmPitch", "c_pitch")):
        actual = _number(truth.get(source), f"forces.truth.{source}")
        predicted = _number(prediction.get(source), f"forces.prediction.{source}")
        coefficients[f"predicted_{target}"] = predicted
        coefficients[f"truth_{target}"] = actual
        key = f"{target}_mae"
        errors[key] = abs(predicted - actual)
        _check(metrics, key, errors[key])
    return coefficients, errors


def _reject_volume_evidence(case: dict, metrics: dict) -> None:
    # Pilot null scores and the explicit not-submitted marker are not predictions.
    for key, value in metrics.items():
        if key.startswith(("volume_", "velocity_")) and value is not None:
            raise ValueError("surface_only case contains a volume or velocity metric")
    regional = _object(case.get("regional_statistics", {}), "regional_statistics")
    if "native_volume_sidecars" in case or any(key.startswith("volume_") for key in regional):
        raise ValueError("surface_only case contains volume sidecars or regional statistics")
    metadata = _object(case.get("profile_metadata", {}), "profile_metadata")
    if "volume_velocity" in metadata:
        marker = _object(metadata["volume_velocity"], "profile_metadata.volume_velocity")
        if set(marker) != {"submitted"} or marker["submitted"] is not False:
            raise ValueError("surface_only case contains velocity profile evidence")


def _case_record(case_id: str, case: dict, scope: str) -> dict:
    full = scope == "surface_and_volume"
    domains = ("surface", "volume") if full else ("surface",)
    coverage = _object(case.get("coverage"), "coverage")
    if set(coverage) != set(domains):
        if full:
            raise ValueError("closed HiLift cases require both surface and volume coverage")
        raise ValueError("surface_only requires surface coverage without volume coverage")
    fields = _object(case.get("field_statistics"), "field_statistics")
    expected = {key for domain in domains for key in _FIELDS[domain]}
    if set(fields) != expected:
        if not full and any(key in fields for key in _FIELDS["volume"]):
            raise ValueError("surface_only case contains volume field_statistics")
        missing = sorted(expected - fields.keys())
        raise ValueError(f"field_statistics inventory differs; missing={missing}")
    metrics = _object(case.get("metric_values"), "metric_values")
    if not full:
        _reject_volume_evidence(case, metrics)
    supports = [_field_support(domain, coverage, fields, metrics) for domain in domains]
    q_inf = fields["surface_pressure"]["dimensional_scale"]
    if any(
        field["dimensional_scale"] != q_inf
        for key, field in fields.items() if key != "volume_velocity"
    ):
        raise ValueError("inconsistent q_inf dimensional_scale across pressure and shear")
    surface_stats = supports[0]["metric_sufficient_statistics"]
    if (
        surface_stats["surface_pressure_rel_l2"]["total_weight"]
        != surface_stats["surface_wall_shear_rel_l2"]["total_weight"]
    ):
        raise ValueError("inconsistent surface dual-area weights")
    coefficients, errors = _force_values(_object(case.get("forces"), "forces"), metrics)
    profile_keys = ("cp_cut_r2", "velocity_profile_r2") if full else ("cp_cut_r2",)
    profiles = {key: _number(metrics.get(key), key) for key in profile_keys}
    return {
        "case_id": case_id,
        "supports": [*supports, _support("scalar", 1, errors, {})],
        "nonspatial_metric_values": {**errors, **profiles},
        "force_coefficients": coefficients,
    }


def map_fields(cases: list[dict], scope: str = "surface_and_volume") -> dict:
    """Map scored ``cases`` to schema-v3 case rows keyed in input order.

    Explicit ``surface_only`` retains surface, forces and Cp only. Never infer scope
    from missing data. Incomplete or conflicting evidence raises ValueError.
    Profile R² values are copied, not independently verified. Cd/Cl R² are split
    metrics, never case values. See PACKAGE_BLOCKERS before using any row.
    """
    if scope not in ("surface_and_volume", "surface_only"):
        raise ValueError("scope must be surface_and_volume or surface_only")
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a non-empty list of scored pilot cases")
    result = {}
    for index, case in enumerate(cases):
        case_id = _object(case, f"cases[{index}]").get("case_id")
        if not isinstance(case_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,239}", case_id
        ):
            raise ValueError(f"cases[{index}]: invalid case_id")
        if case_id in result:
            raise ValueError(f"duplicate case_id: {case_id}")
        try:
            result[case_id] = _case_record(case_id, case, scope)
        except ValueError as exc:
            raise ValueError(f"{case_id}: {exc}") from exc
    return result
