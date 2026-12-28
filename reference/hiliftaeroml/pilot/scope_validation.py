"""Validate draft metric evidence without changing the historical intake validator."""

from __future__ import annotations

import math

from .audit import FULL, check_scores, unavailable_metrics
from .contracts import ContractError, scoring


def validate_review_metrics(document: dict, spec: dict, scope: str) -> None:
    """Check scope, omissions, required supports and fixed contributions after export."""
    if document.get("prediction_scope") != scope:
        raise ContractError("review prediction scope differs from the entry")
    omitted = unavailable_metrics(spec, scope)
    values = document["metric_values"]
    expected = {m["id"] for m in spec["metrics"]} - omitted
    if set(values) != expected:
        raise ContractError("omit unavailable metrics and include all required metrics")
    for key, value in values.items():
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ContractError(f"{key}: expected a finite number")
    check_scores(values, spec, scope)
    supports = {"surface-native-points-v1", "aerodynamic-case-coefficients-v1"}
    if scope == FULL:
        supports.add("volume-native-valid-points-v1")
    if not document["cases"]:
        raise ContractError("review has no case evidence")
    for case in document["cases"]:
        rows = case["supports"]
        if len(rows) != len(supports) or {row["support_id"] for row in rows} != supports:
            raise ContractError("case supports differ from the prediction scope")
        seen = set(case["nonspatial_metric_values"])
        for row in rows:
            seen.update(row["metric_values"])
            seen.update(row["metric_sufficient_statistics"])
        if seen != expected - {"cd_r2", "cl_r2", "overall_score", "field_score", "force_score", "diagnostic_score"}:
            raise ContractError("case metrics differ from the prediction scope")


def scope_summary(scope: str) -> dict:
    return {"prediction_scope": scope, "maximum_score": scoring()[scope + "_maximum_score"]}
