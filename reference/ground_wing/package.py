"""Normalize Ground-Wing evaluator evidence into the common schema-v3 envelope.

The functions here read the per-case evidence of ``reference.ground_wing.evaluator``
and write the case-metric records and the prediction-only profile series of a
schema-v3 package. They fail closed: a missing field, a count that differs from
the scoring support, or a metric that differs from its sufficient statistics
stops the assembly.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from reference.ground_wing.evaluator import SURFACE_FAMILY, VOLUME_FAMILIES

DATASET_ID = "ground-wing"
SURFACE = "ground_wing_surface_native_cells"
VOLUME = "ground_wing_volume_native_points"
FORCE = "ground-wing-force-coefficients-v1"
CP_PROFILES = "ground-wing-cp-cut-profiles-v1"
VELOCITY_PROFILES = "ground-wing-velocity-profiles-v1"
SUPPORT_IDS = (SURFACE, VOLUME, FORCE, CP_PROFILES, VELOCITY_PROFILES)
# Supports that a surface-only package does not score. The validator removes
# the same IDs from the expected support set.
SURFACE_ONLY_UNAVAILABLE_SUPPORTS = (VOLUME, VELOCITY_PROFILES)
SCOPES = ("surface_and_volume", "surface_only")

PANEL_BY_FAMILY = {
    SURFACE_FAMILY: "pressure_profiles",
    VOLUME_FAMILIES[0]: "velocity_profiles",
    VOLUME_FAMILIES[1]: "velocity_profiles",
}
PROFILE_SUPPORT_BY_FAMILY = {
    SURFACE_FAMILY: CP_PROFILES,
    VOLUME_FAMILIES[0]: VELOCITY_PROFILES,
    VOLUME_FAMILIES[1]: VELOCITY_PROFILES,
}
QUANTITY_BY_FAMILY = {
    SURFACE_FAMILY: "pressure_coefficient",
    VOLUME_FAMILIES[0]: "velocity_magnitude_ratio",
    VOLUME_FAMILIES[1]: "velocity_magnitude_ratio",
}
# Station counts per case, from profile-definition-v1.json.
SERIES_COUNT_BY_FAMILY = {SURFACE_FAMILY: 39, VOLUME_FAMILIES[0]: 117, VOLUME_FAMILIES[1]: 2}

# (metric ID, field_sums key, weighting, dataset weighting)
SURFACE_DECLARATIONS = (
    ("surface_pressure_rel_l2", "support_weights", "surface_face_area"),
    ("surface_pressure_equal_entity_rel_l2", "uniform", "surface_entities_equal"),
    ("surface_wall_shear_rel_l2", "support_weights", "surface_face_area"),
    ("surface_wall_shear_equal_entity_rel_l2", "uniform", "surface_entities_equal"),
)
VOLUME_DECLARATIONS = (
    ("volume_velocity_rel_l2", "uniform", "volume_points_equal"),
    ("volume_pressure_rel_l2", "uniform", "volume_points_equal"),
)
# Profile comparisons use the evaluator's float64 arithmetic on the same values.
PROFILE_R2_TOLERANCE = 1e-9
SUPPORT_ROOT_ENVIRONMENT = "FLUIDSBENCH_GROUND_WING_SUPPORT_ROOT"


class GroundWingPackageError(ValueError):
    """Ground-Wing evidence cannot be packaged exactly."""


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise GroundWingPackageError(f"{label} must be an object")
    return value


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GroundWingPackageError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise GroundWingPackageError(f"{label} must be finite")
    return result


def _count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise GroundWingPackageError(f"{label} must be a positive integer")
    return value


def _support_record(support_id: str, count: int, metric_values=None, statistics=None) -> dict[str, Any]:
    return {
        "support_id": support_id,
        "support_count": count,
        "scored_count": count,
        "coverage_fraction": 1.0,
        "weight_coverage_fraction": 1.0,
        "unmapped_count": 0,
        "extrapolated_count": 0,
        "metric_values": dict(metric_values or {}),
        "metric_sufficient_statistics": dict(statistics or {}),
    }


def expected_support_ids(scope: str) -> tuple[str, ...]:
    if scope not in SCOPES:
        raise GroundWingPackageError(f"unknown prediction scope {scope!r}")
    if scope == "surface_only":
        return tuple(s for s in SUPPORT_IDS if s not in SURFACE_ONLY_UNAVAILABLE_SUPPORTS)
    return SUPPORT_IDS


def required_families(scope: str) -> tuple[str, ...]:
    return (SURFACE_FAMILY,) if scope == "surface_only" else (SURFACE_FAMILY, *VOLUME_FAMILIES)


def case_profiles(evidence: Mapping[str, Any], case_id: str, scope: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Prediction-only profile series and the sample count per profile support."""

    families = _mapping(_mapping(evidence.get("profiles"), f"{case_id}.profiles").get("families"), f"{case_id}.profiles.families")
    if set(families) != set(required_families(scope)):
        raise GroundWingPackageError(
            f"{case_id}: profile families {sorted(families)}, expected {sorted(required_families(scope))}"
        )
    series: list[dict[str, Any]] = []
    samples = {PROFILE_SUPPORT_BY_FAMILY[f]: 0 for f in families}
    for family in required_families(scope):
        items = families[family]
        if not isinstance(items, list) or len(items) != SERIES_COUNT_BY_FAMILY[family]:
            raise GroundWingPackageError(
                f"{case_id}/{family}: expected {SERIES_COUNT_BY_FAMILY[family]} series"
            )
        stations = set()
        for item in items:
            item = _mapping(item, f"{case_id}/{family} series")
            station = item.get("station_id")
            coordinate, prediction = item.get("coordinate"), item.get("prediction")
            if not isinstance(station, str) or station in stations:
                raise GroundWingPackageError(f"{case_id}/{family}: invalid or repeated station {station!r}")
            stations.add(station)
            if item.get("quantity_id") != QUANTITY_BY_FAMILY[family]:
                raise GroundWingPackageError(f"{case_id}/{family}/{station}: wrong quantity")
            if (
                not isinstance(coordinate, list)
                or not isinstance(prediction, list)
                or len(coordinate) != len(prediction)
                or len(coordinate) < 2
            ):
                raise GroundWingPackageError(f"{case_id}/{family}/{station}: invalid arrays")
            coordinate = [_finite(v, f"{case_id}/{station} coordinate") for v in coordinate]
            prediction = [_finite(v, f"{case_id}/{station} prediction") for v in prediction]
            if any(b <= a for a, b in zip(coordinate, coordinate[1:])):
                raise GroundWingPackageError(f"{case_id}/{family}/{station}: coordinates must increase")
            series.append(
                {
                    "panel_id": PANEL_BY_FAMILY[family],
                    "station_id": station,
                    "quantity_id": QUANTITY_BY_FAMILY[family],
                    "coordinate": coordinate,
                    "prediction": prediction,
                }
            )
            samples[PROFILE_SUPPORT_BY_FAMILY[family]] += len(coordinate)
    return series, samples


def _field_statistics(
    sums: Mapping[str, Any], *, case_id: str, metric: str, weighting: str, dataset_weighting: str, count: int
) -> tuple[float, dict[str, Any]]:
    entry = _mapping(sums.get(metric), f"{case_id}.field_sums.{metric}")
    numerator = _finite(entry.get("error_sum"), f"{case_id}.{metric}.error_sum")
    denominator = _finite(entry.get("truth_sum"), f"{case_id}.{metric}.truth_sum")
    if entry.get("count") != count:
        raise GroundWingPackageError(f"{case_id}: {metric} covers {entry.get('count')} entities, expected {count}")
    if numerator < 0.0 or not denominator > 0.0:
        raise GroundWingPackageError(f"{case_id}: invalid squared sums for {metric}")
    if weighting == "uniform":
        total_weight = float(count)
    else:
        # The area-weighted sums need the sum of the support weights.
        total_weight = _finite(entry.get("weight_sum"), f"{case_id}.{metric}.weight_sum")
        if not total_weight > 0.0:
            raise GroundWingPackageError(f"{case_id}: {metric} weight_sum must be positive")
    value = 100.0 * math.sqrt(numerator / denominator)
    return value, {
        "reduction": "relative_l2_percent",
        "weighting": weighting,
        "dataset_weighting": dataset_weighting,
        "numerator": numerator,
        "denominator": denominator,
        "entity_count": count,
        "total_weight": total_weight,
    }


def prediction_input_integrity(evidence: Mapping[str, Any], case_id: str, counts: Mapping[str, int], scope: str) -> None:
    """The evidence must keep the hashes of the prediction inputs it scored."""

    inputs = _mapping(evidence.get("prediction_inputs"), f"{case_id}.prediction_inputs")
    domains = {"surface": SURFACE} if scope == "surface_only" else {"surface": SURFACE, "volume": VOLUME}
    if set(inputs) != set(domains):
        raise GroundWingPackageError(f"{case_id}: prediction inputs {sorted(inputs)}, expected {sorted(domains)}")
    for domain, support_id in domains.items():
        value = _mapping(inputs[domain], f"{case_id}.prediction_inputs.{domain}")
        chunks = value.get("chunk_sha256")
        digest_ok = lambda d: isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d)  # noqa: E731
        if (
            not digest_ok(value.get("manifest_sha256"))
            or not isinstance(chunks, list)
            or not chunks
            or not all(digest_ok(d) for d in chunks)
            or value.get("entity_count") != counts[support_id]
        ):
            raise GroundWingPackageError(f"{case_id} does not keep exact {domain} prediction input hashes")


def case_metrics(
    evidence: Mapping[str, Any], *, case_id: str, counts: Mapping[str, int], scope: str, profile_samples: Mapping[str, int]
) -> dict[str, Any]:
    """One schema-v3 case-metric record from one case evidence."""

    if evidence.get("case_id") != case_id or evidence.get("prediction_scope") != scope:
        raise GroundWingPackageError(f"{case_id}: evidence identity or scope differs")
    expected = expected_support_ids(scope)
    missing = [s for s in SUPPORT_IDS if s not in counts]
    if missing:
        raise GroundWingPackageError(f"{case_id}: the scoring support lacks {missing}")
    entity_counts = _mapping(evidence.get("entity_counts"), f"{case_id}.entity_counts")
    if entity_counts.get("surface_polygons") != counts[SURFACE]:
        raise GroundWingPackageError(f"{case_id}: surface polygon count differs from the scoring support")
    if scope == "surface_and_volume" and entity_counts.get("volume_box_points") != counts[VOLUME]:
        raise GroundWingPackageError(f"{case_id}: volume box point count differs from the scoring support")
    sums = _mapping(evidence.get("field_sums"), f"{case_id}.field_sums")
    declarations = {SURFACE: SURFACE_DECLARATIONS}
    if scope == "surface_and_volume":
        declarations[VOLUME] = VOLUME_DECLARATIONS
    expected_fields = {m for d in declarations.values() for m, _, _ in d}
    if set(sums) != expected_fields:
        raise GroundWingPackageError(f"{case_id}: field metrics {sorted(sums)}, expected {sorted(expected_fields)}")
    supports = []
    for support_id, items in declarations.items():
        values, statistics = {}, {}
        for metric, weighting, dataset_weighting in items:
            values[metric], statistics[metric] = _field_statistics(
                sums,
                case_id=case_id,
                metric=metric,
                weighting=weighting,
                dataset_weighting=dataset_weighting,
                count=counts[support_id],
            )
        supports.append(_support_record(support_id, counts[support_id], values, statistics))

    forces = _mapping(evidence.get("forces"), f"{case_id}.forces")
    truth, prediction = _mapping(forces.get("truth"), "forces.truth"), _mapping(forces.get("prediction"), "forces.prediction")
    coefficients = {
        f"{kind}_{axis}": _finite(values.get(axis), f"{case_id}.{kind}.{axis}")
        for kind, values in (("truth", truth), ("prediction", prediction))
        for axis in ("cd", "cl", "c_pitch")
    }
    errors = {
        "c_drag_mae": abs(coefficients["prediction_cd"] - coefficients["truth_cd"]),
        "c_lift_mae": abs(coefficients["prediction_cl"] - coefficients["truth_cl"]),
    }
    supports.append(_support_record(FORCE, counts[FORCE], errors))
    for support_id in (CP_PROFILES, VELOCITY_PROFILES):
        if support_id not in expected:
            continue
        if profile_samples.get(support_id) != counts[support_id]:
            raise GroundWingPackageError(
                f"{case_id}: {support_id} has {profile_samples.get(support_id)} samples, "
                f"the scoring support has {counts[support_id]}"
            )
        supports.append(_support_record(support_id, counts[support_id]))
    return {
        "case_id": case_id,
        "supports": supports,
        "nonspatial_metric_values": dict(errors),
        "force_coefficients": coefficients,
    }


# --------------------------------------------------------------------------
# Validator hook: packaged profile predictions
# --------------------------------------------------------------------------


def _family_of(series: Mapping[str, Any]) -> str:
    if series.get("panel_id") == "pressure_profiles":
        return SURFACE_FAMILY
    if series.get("panel_id") == "velocity_profiles":
        station = series.get("station_id", "")
        return VOLUME_FAMILIES[1] if str(station).startswith("wake_") else VOLUME_FAMILIES[0]
    raise ValueError(f"unknown Ground-Wing profile panel {series.get('panel_id')!r}")


def _truth_series(support_root: Path, case_id: str) -> dict[tuple[str, str], Mapping[str, Any]]:
    from reference.ground_wing import contract

    support = contract.load_case_support(support_root, case_id)
    return {(s["family_id"], s["station_id"]): s for s in support.series()}


def validate_packaged_profiles(
    cases: Iterable[Mapping[str, Any]],
    metric_values: Mapping[str, Any],
    *,
    scope: str,
    support_root: Path | None = None,
) -> dict[str, Any]:
    """Check packaged profile predictions; recompute the profile R2 when the truth is local.

    The structure is always checked: the families of the scope, the station
    count of each family, unique stations, finite values and increasing
    coordinates. If the Ground-Wing case support is available (argument or the
    ``FLUIDSBENCH_GROUND_WING_SUPPORT_ROOT`` environment variable), the R2 of
    each ranked profile metric is recomputed from the packaged predictions and
    the frozen truth, with the evaluator's segment trapezoid weights.
    """

    from reference.ground_wing import metrics

    if support_root is None and os.environ.get(SUPPORT_ROOT_ENVIRONMENT):
        support_root = Path(os.environ[SUPPORT_ROOT_ENVIRONMENT])
    families = required_families(scope)
    profile_metrics = {"cp_cut_r2": (SURFACE_FAMILY,)}
    if scope == "surface_and_volume":
        profile_metrics["velocity_profile_r2"] = VOLUME_FAMILIES
    totals = {metric: metrics.ZERO_PROFILE for metric in profile_metrics}
    case_count = 0
    for case in cases:
        case_id = case.get("case_id")
        observed: dict[str, set[str]] = {f: set() for f in families}
        truth = _truth_series(support_root, case_id) if support_root is not None else None
        for series in case.get("series", []):
            family = _family_of(series)
            if family not in observed:
                raise ValueError(f"{case_id}: {family} profiles are not part of the {scope} scope")
            station = series.get("station_id")
            if station in observed[family]:
                raise ValueError(f"{case_id}: repeated profile station {station!r}")
            observed[family].add(station)
            if series.get("quantity_id") != QUANTITY_BY_FAMILY[family]:
                raise ValueError(f"{case_id}/{station}: wrong profile quantity")
            coordinate, prediction = series.get("coordinate"), series.get("prediction")
            if (
                not isinstance(coordinate, list)
                or not isinstance(prediction, list)
                or len(coordinate) != len(prediction)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (*coordinate, *prediction))
                or any(b <= a for a, b in zip(coordinate, coordinate[1:]))
            ):
                raise ValueError(f"{case_id}/{station}: invalid profile arrays")
            if truth is not None:
                frozen = truth.get((family, station))
                if frozen is None or [float(v) for v in frozen["coordinate"]] != [float(v) for v in coordinate]:
                    raise ValueError(f"{case_id}/{station}: profile coordinates differ from the frozen support")
                for metric, member in profile_metrics.items():
                    if family in member:
                        totals[metric] = totals[metric] + metrics.profile_sums(frozen, prediction)
        for family in families:
            if len(observed[family]) != SERIES_COUNT_BY_FAMILY[family]:
                raise ValueError(
                    f"{case_id}: {family} has {len(observed[family])} series, expected {SERIES_COUNT_BY_FAMILY[family]}"
                )
        case_count += 1
    if case_count == 0:
        raise ValueError("the Ground-Wing package contains no profile cases")
    recomputed = {}
    if support_root is not None:
        for metric, total in totals.items():
            recomputed[metric] = total.r2()
            declared = _finite(metric_values.get(metric), metric)
            if not math.isclose(recomputed[metric], declared, rel_tol=0.0, abs_tol=PROFILE_R2_TOLERANCE):
                raise ValueError(f"Ground-Wing {metric} differs from the packaged predictions and the frozen truth")
    return {"case_count": case_count, "recomputed": recomputed, "truth_checked": support_root is not None}


__all__ = [
    "CP_PROFILES",
    "DATASET_ID",
    "FORCE",
    "GroundWingPackageError",
    "SUPPORT_IDS",
    "SURFACE",
    "SURFACE_ONLY_UNAVAILABLE_SUPPORTS",
    "VELOCITY_PROFILES",
    "VOLUME",
    "case_metrics",
    "case_profiles",
    "expected_support_ids",
    "prediction_input_integrity",
    "validate_packaged_profiles",
]
