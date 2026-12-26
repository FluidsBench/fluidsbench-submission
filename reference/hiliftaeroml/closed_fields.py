"""Independent checks on exported HiLift pilot rows, without calling the mapper.

Only relative L2 retains both sums. Absolute sums, normalization recipes and
nodal weights are not in a mapped row. The official identity pins a dual-area
payload, not its numerical sum: check its shape and shared positive total here,
not payload authenticity. The caller separately checks the support release,
profile scores, specification and split aggregates.
"""

from __future__ import annotations

import math

from .dimensional_units import PRESSURE_TO_PA, VELOCITY_TO_MPS
from .pilot.contracts import ContractError, case_identities, official_splits, scope_domains
from .pilot.scores import finite

_SURFACE = "surface-native-points-v1"
_VOLUME = "volume-native-valid-points-v1"
_SCALAR = "aerodynamic-case-coefficients-v1"
_FIELDS = {
    _SURFACE: ("surface_pressure", "surface_wall_shear"),
    _VOLUME: ("volume_pressure", "volume_velocity"),
}
_COEFFICIENTS = ("c_drag", "c_lift", "c_pitch")


def _object(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f"missing or invalid {name}")
    return value


def _error(values: dict, key: str) -> float:
    value = finite(values.get(key), key)
    if value < 0:
        raise ContractError(f"{key} cannot be negative")
    return value


def _match(actual: float, expected: float, key: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ContractError(f"{key} differs from case evidence")


def _native_count(identity: dict, domain: str) -> int:
    count = identity["expected_count"]
    if type(count) is not int or count <= 0:
        raise ContractError("invalid official support count")
    if domain == "surface":
        area = _object(identity.get("dual_area"), "dual_area")
        if (
            identity["native_point_count"] != count
            or area["algorithm_id"] != "native-point-fan-barycentric-dual-area-v1"
            or area["payload_shape"] != [count]
            or area["payload_dtype"] != "float32"
            or area["negative_weight_point_count"] != 0
            or area["nonfinite_weight_point_count"] != 0
            or not 0 <= area["zero_weight_point_count"] < count
        ):
            raise ContractError("official dual-area support differs")
    return count


def _coverage(support: dict, expected: int | None) -> int:
    count = support.get("support_count")
    if type(count) is not int or count <= 0 or (expected is not None and count != expected):
        raise ContractError("support_count differs from expected coverage")
    for key, required in (("scored_count", count), ("unmapped_count", 0), ("extrapolated_count", 0)):
        if type(support.get(key)) is not int or support[key] != required:
            raise ContractError(f"incomplete coverage: {key}")
    for key in ("coverage_fraction", "weight_coverage_fraction"):
        if finite(support.get(key), key) != 1.0:
            raise ContractError(f"incomplete coverage: {key}")
    return count


def _l2(values: dict, stats: dict, key: str, count: int, weighting: str) -> tuple[float, float]:
    record = _object(stats.get(key), key)
    dual = weighting == "surface_point_dual_area"
    if (
        set(record) != {"reduction", "weighting", "dataset_weighting", "entity_count",
                        "total_weight", "numerator", "denominator"}
        or record.get("reduction") != "relative_l2_percent"
        or record.get("weighting") != ("support_weights" if dual else "uniform")
        or record.get("dataset_weighting") != weighting
        or type(record.get("entity_count")) is not int
        or record["entity_count"] != count
    ):
        raise ContractError(f"{key}: invalid reduction, weighting or entity_count")
    weight = finite(record.get("total_weight"), "total_weight")
    numerator = _error(record, "numerator")
    denominator = finite(record.get("denominator"), "denominator")
    if weight <= 0 or (not dual and weight != count) or denominator <= 0:
        raise ContractError(f"{key}: invalid total_weight or denominator")
    _match(_error(values, key), 100 * math.sqrt(numerator / denominator), key)
    return numerator, weight


def _fields(support: dict, count: int, scales: dict) -> None:
    name = support["support_id"]
    surface = name == _SURFACE
    values = _object(support.get("metric_values"), "metric_values")
    stats = _object(support.get("metric_sufficient_statistics"), "metric_sufficient_statistics")
    suffixes = ("rel_l2", "rel_l1", "mae", "rmse")
    if surface:
        suffixes += ("equal_entity_rel_l2",)
    keys = {f"{prefix}_{suffix}" for prefix in _FIELDS[name] for suffix in suffixes}
    if set(values) != keys or set(stats) != {key for key in keys if key.endswith("_rel_l2")}:
        raise ContractError("field values or sufficient statistics differ from support")

    area = None
    for prefix in _FIELDS[name]:
        squared, weight = _l2(
            values, stats, prefix + "_rel_l2", count,
            "surface_point_dual_area" if surface else "volume_points_equal",
        )
        if surface:
            _l2(values, stats, prefix + "_equal_entity_rel_l2", count, "surface_entities_equal")
            if area is not None and weight != area:
                raise ContractError("surface pressure and shear dual-area totals differ")
            area = weight

        l1 = _error(values, prefix + "_rel_l1")
        mae = _error(values, prefix + "_mae")
        rmse = _error(values, prefix + "_rmse")
        if mae > rmse and not math.isclose(mae, rmse, rel_tol=1e-12):
            raise ContractError(f"{prefix}: SI MAE exceeds RMSE")
        if any((value == 0) != (squared == 0) for value in (mae, rmse, l1)):
            raise ContractError(f"{prefix}: inconsistent zero errors")
        if squared == 0:
            continue
        # The normalized absolute truth sum cannot exceed its RMS. This
        # constrains L1 even though absolute sums are not retained in the row.
        relative_rms = values[prefix + "_rel_l2"]
        lower_bound = relative_rms * (mae / rmse)
        if l1 < lower_bound and not math.isclose(l1, lower_bound, rel_tol=1e-12):
            raise ContractError(f"{prefix}: relative L1 inconsistent with SI errors")
        # Invert the per-component RMS to check a common native q_inf across
        # pressure and shear. Only the synthetic demo supplies known scales.
        components = 1 if prefix.endswith("pressure") else 3
        velocity = prefix == "volume_velocity"
        factor = VELOCITY_TO_MPS if velocity else PRESSURE_TO_PA
        scale = "u_inf" if velocity else "q_inf"
        rms = math.sqrt(squared / weight / components)
        if not math.isfinite(rms) or rms <= 0:
            raise ContractError(f"{prefix}: invalid nondimensional RMS")
        implied = finite(rmse / factor / rms, scale)
        if implied <= 0:
            raise ContractError(f"{prefix}: invalid SI scale")
        _match(implied, scales.setdefault(scale, implied), f"{prefix} SI RMSE ({scale})")


def _forces(row: dict, scalar: dict, *, full: bool) -> None:
    pairs = _object(row.get("force_coefficients"), "force_coefficients")
    errors = _object(scalar.get("metric_values"), "scalar metric_values")
    nonspatial = _object(row.get("nonspatial_metric_values"), "nonspatial_metric_values")
    # Do not allow field values here to shadow the checked supports. Profile
    # presence and scores are verified separately by the profile replay.
    profiles = {"cp_cut_r2", "velocity_profile_r2"} if full else {"cp_cut_r2"}
    if set(nonspatial) - profiles != set(errors):
        raise ContractError("unexpected nonspatial metric evidence")
    if set(pairs) != {side + key for side in ("truth_", "predicted_") for key in _COEFFICIENTS}:
        raise ContractError("expected exactly six force coefficients")
    if scalar.get("metric_sufficient_statistics") != {} or set(errors) != {
        key + "_mae" for key in _COEFFICIENTS
    }:
        raise ContractError("invalid scalar support evidence")
    for key in _COEFFICIENTS:
        predicted = finite(pairs["predicted_" + key], key)
        truth = finite(pairs["truth_" + key], key)
        metric = key + "_mae"
        for values in (errors, nonspatial):
            _match(_error(values, metric), abs(predicted - truth), metric)


def check_rows(rows: list, entry: dict, *, demo: bool) -> None:
    """Reject inconsistent mapped case evidence for the entry's exact scope and order."""
    _object(entry, "entry")
    domains = scope_domains(entry.get("prediction_scope"))
    ids = entry.get("test_case_ids")
    split = entry.get("split_id")
    if (
        type(demo) is not bool or not isinstance(split, str) or not split
        or not isinstance(ids, list) or not ids
        or not all(isinstance(cid, str) and cid for cid in ids) or len(set(ids)) != len(ids)
        or not isinstance(rows, list) or len(rows) != len(ids)
    ):
        raise ContractError("invalid demo flag, split or case coverage")
    if demo:
        if split != "demo-two-cases" or ids != official_splits()["full"]["case_ids"][:2]:
            raise ContractError("entry differs from the two-case demo split")
        native = None
        scales = {"q_inf": 2.0, "u_inf": 10.0}
    else:
        if official_splits().get(split, {}).get("case_ids") != ids:
            raise ContractError("entry differs from ordered official split")
        native = case_identities("native")
        # The bound pilot uses one explicit reference recipe for the whole entry.
        scales = {}
    names = [_SURFACE, _VOLUME, _SCALAR] if "volume" in domains else [_SURFACE, _SCALAR]
    for cid, row in zip(ids, rows, strict=True):
        if _object(row, "case").get("case_id") != cid:
            raise ContractError("case order differs from entry")
        supports = row.get("supports")
        if not isinstance(supports, list) or [
            _object(s, "support").get("support_id") for s in supports
        ] != names:
            raise ContractError(f"{cid}: supports differ from scope")
        try:
            for domain, support in zip(domains, supports[:-1], strict=True):
                expected = None if native is None else _native_count(native[cid][domain], domain)
                _fields(support, _coverage(support, expected), scales)
            _coverage(supports[-1], 1)
            _forces(row, supports[-1], full="volume" in domains)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ContractError(f"{cid}: {exc}") from exc
