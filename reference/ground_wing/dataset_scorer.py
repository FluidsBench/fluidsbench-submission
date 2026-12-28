"""Reduce Ground-Wing case evidence into the score of one test split.

* Field relative L2: calculated per case from the additive sums, then
  macro-averaged over the cases of the split.
* Cd, Cl and C_m: identity-line R2 over the cases of the split.
* Profiles: one weighted R2 per family group over all series of all cases.
* Scores: ``reference.scores``. In the ``surface_only`` scope the volume
  components keep their weight and give a score of 0, so the maximum is 60.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from reference.scores import composite_component_group_scores, composite_overall_score

from . import contract, metrics
from .evaluator import EVIDENCE_SCHEMA, SCOPES, SURFACE_FAMILY, VOLUME_FAMILIES

DATASET_EVIDENCE_SCHEMA = "fluidsbench-ground-wing-dataset-evaluation-v1"
DATASET_EVIDENCE_STATUS = "non_ranked_development_evidence_not_official_submission"
SURFACE_METRICS = (
    "surface_pressure_rel_l2",
    "surface_pressure_equal_entity_rel_l2",
    "surface_wall_shear_rel_l2",
    "surface_wall_shear_equal_entity_rel_l2",
)
VOLUME_METRICS = ("volume_velocity_rel_l2", "volume_pressure_rel_l2")
PROFILE_METRICS = {"cp_cut_r2": (SURFACE_FAMILY,), "velocity_profile_r2": VOLUME_FAMILIES}
FORCE_METRICS = {"cd_r2": "cd", "cl_r2": "cl", "c_pitch_r2": "c_pitch"}


class GroundWingDatasetScorerError(ValueError):
    """The split cannot be scored exactly."""


def _no_constant(token: str):
    raise GroundWingDatasetScorerError(f"non-finite JSON value {token}")


def _sums(value: Mapping[str, Any]) -> metrics.L2Sums:
    return metrics.L2Sums(float(value["error_sum"]), float(value["truth_sum"]), int(value["count"]))


def unavailable_metric_ids(specification: Mapping[str, Any], scope: str) -> tuple[str, ...]:
    if scope == "surface_and_volume":
        return ()
    declared = specification["scoring_support"]["prediction_scopes"][scope]
    return tuple(declared["unavailable_component_metric_ids"])


def load_split(specification_path: Path, specification: Mapping[str, Any], split_id: str) -> list[str]:
    splits = {entry["id"]: entry for entry in specification["splits"]}
    if split_id not in splits:
        raise GroundWingDatasetScorerError(f"unknown split {split_id!r}; expected one of {sorted(splits)}")
    entry = splits[split_id]
    path = specification_path.parent / entry["index_file"]
    if contract.sha256_file(path) != entry["sha256"]:
        raise GroundWingDatasetScorerError(f"{split_id}: the split file differs from the specification")
    case_ids = list(json.loads(path.read_text(encoding="utf-8"))["case_ids"])
    if len(case_ids) != entry["case_count"] or len(set(case_ids)) != len(case_ids):
        raise GroundWingDatasetScorerError(f"{split_id}: the case list differs from the specification")
    return case_ids


def score_split(
    *,
    split_id: str,
    case_evidence_directory: Path,
    scope: str,
    specification_path: Path = contract.SPECIFICATION_PATH,
) -> dict[str, Any]:
    if scope not in SCOPES:
        raise GroundWingDatasetScorerError(f"unknown prediction scope {scope!r}")
    specification = contract.load_specification(specification_path)
    case_ids = load_split(Path(specification_path), specification, split_id)
    has_volume = scope == "surface_and_volume"
    field_ids = SURFACE_METRICS + (VOLUME_METRICS if has_volume else ())

    per_case: dict[str, dict[str, float]] = {}
    forces = {key: ([], []) for key in FORCE_METRICS.values()}
    profiles = {metric: metrics.ZERO_PROFILE for metric in PROFILE_METRICS}
    bindings = []
    pin_hashes = set()
    for case_id in case_ids:
        path = Path(case_evidence_directory) / f"{case_id}.json"
        if not path.is_file():
            raise GroundWingDatasetScorerError(f"no case evidence for {case_id}")
        payload = path.read_bytes()
        evidence = json.loads(payload, parse_constant=_no_constant)
        if evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("case_id") != case_id:
            raise GroundWingDatasetScorerError(f"{path} is not the evidence of {case_id}")
        if evidence.get("prediction_scope") != scope:
            raise GroundWingDatasetScorerError(f"{case_id}: evidence scope {evidence.get('prediction_scope')!r}, not {scope!r}")
        if evidence.get("official_submission_artifact") is not False:
            raise GroundWingDatasetScorerError(f"{case_id}: the evidence is not marked as candidate-only")
        bindings.append({"case_id": case_id, "sha256": hashlib.sha256(payload).hexdigest()})
        pin_hashes.add(evidence["source_pin_sha256"])

        sums = evidence["field_sums"]
        if set(sums) != set(field_ids):
            raise GroundWingDatasetScorerError(f"{case_id}: field metrics {sorted(sums)}, expected {sorted(field_ids)}")
        per_case[case_id] = {name: _sums(sums[name]).percent() for name in field_ids}

        for key, (truth, prediction) in forces.items():
            truth.append(float(evidence["forces"]["truth"][key]))
            prediction.append(float(evidence["forces"]["prediction"][key]))

        families = evidence["profile_sums"]
        expected = {SURFACE_FAMILY, *(VOLUME_FAMILIES if has_volume else ())}
        if set(families) != expected:
            raise GroundWingDatasetScorerError(f"{case_id}: profile families {sorted(families)}, expected {sorted(expected)}")
        for metric, family_ids in PROFILE_METRICS.items():
            for family in family_ids:
                if family in families:
                    profiles[metric] = profiles[metric] + metrics.ProfileSums.from_json(families[family])

    if len(pin_hashes) != 1:
        raise GroundWingDatasetScorerError("the case evidence uses more than one source pin")
    values: dict[str, float] = {
        name: float(np.mean([per_case[c][name] for c in case_ids])) for name in field_ids
    }
    for metric, key in FORCE_METRICS.items():
        values[metric] = metrics.identity_r2(*forces[key])
    values["c_drag_mae"] = float(np.mean(np.abs(np.subtract(forces["cd"][1], forces["cd"][0]))))
    values["c_lift_mae"] = float(np.mean(np.abs(np.subtract(forces["cl"][1], forces["cl"][0]))))
    values["cp_cut_r2"] = profiles["cp_cut_r2"].r2()
    if has_volume:
        values["velocity_profile_r2"] = profiles["velocity_profile_r2"].r2()
    if not all(math.isfinite(v) for v in values.values()):
        raise GroundWingDatasetScorerError("a split metric is not finite")

    fixed_zero = unavailable_metric_ids(specification, scope)
    composite = specification["overall_score_composite"]
    values["overall_score"] = composite_overall_score(values, composite, fixed_zero_component_ids=fixed_zero)
    values.update(
        composite_component_group_scores(
            values, composite, specification["component_score_groups"], fixed_zero_component_ids=fixed_zero
        )
    )
    return {
        "schema": DATASET_EVIDENCE_SCHEMA,
        "status": DATASET_EVIDENCE_STATUS,
        "official_submission_artifact": False,
        "dataset_id": contract.DATASET_ID,
        "dataset_version": specification.get("dataset_version"),
        "split_id": split_id,
        "prediction_scope": scope,
        "unavailable_component_metric_ids": list(fixed_zero),
        "case_count": len(case_ids),
        "source_pin_sha256": pin_hashes.pop(),
        "metric_values": values,
        "per_case": per_case,
        "forces": {
            key: {"truth": truth, "prediction": prediction}
            for key, (truth, prediction) in forces.items()
        },
        "profile_sums": {metric: value.to_json() for metric, value in profiles.items()},
        "case_evidence": bindings,
    }
