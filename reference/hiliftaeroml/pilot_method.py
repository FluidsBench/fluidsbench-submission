"""Read-only participant metadata preflight, not a package or release validator.

Use the candidate config shape, not submission.json. In particular, no release
hashes, evaluator command, per-case records or scoring results are synthesized
just to make a complete submission pass a schema check.
"""

from __future__ import annotations

import math
from copy import deepcopy

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import best_match

from reference.methodology import derived_parameter_count_millions, methodology_errors
from scripts import assemble_hiliftaeroml_schema_v3_candidate as candidate


_TEMPLATE = (
    candidate.ROOT / "examples/hiliftaeroml-v3-candidate/package-config.template.json"
)
_SPEC = candidate.DEFAULT_SPECIFICATION
_SURFACE = "surface_only"
_SCOPES = ("surface_and_volume", _SURFACE)
_VOLUME_REPS = {"training": ("volume_input", "volume_supervision"), "inference": ("volume_input",)}
_TRAINING = ("training_regime", "target_data_used", "external_pretraining", "pretraining_data")


def scope_form(config: dict, scope: str) -> dict:
    """Copy a candidate *template* for the pilot scope, never convert a measured run.

    Keep the placeholders for participant evidence. Do not call this on the
    submitted record before validation: unexpected outputs must be reported.
    """
    if scope not in _SCOPES:
        raise ValueError("prediction_scope must be surface_and_volume or surface_only")
    form = deepcopy(config)
    if scope != _SURFACE:
        return form

    architecture = form["participant"]["methodology"]["architecture"]
    architecture["predicted_fields"] = [
        field for field in architecture["predicted_fields"] if field["domain"] == "surface"
    ]
    for feature in architecture["input_features"]:
        if feature["domain"] == "__REPLACE_WITH_CASE_SURFACE_VOLUME_OR_GLOBAL__":
            feature["domain"] = "__REPLACE_WITH_CASE_SURFACE_OR_GLOBAL__"
    # The stock template uses whole-object placeholders. Also support expanded
    # representation forms without inventing counts or declaring unused inputs.
    spatial = form["spatial_discretization"]
    for phase, names in _VOLUME_REPS.items():
        if isinstance(spatial[phase], dict):
            for name in names:
                spatial[phase].pop(name, None)
    inference = spatial["inference"]
    if isinstance(inference, dict):
        if isinstance(inference.get("direct_outputs"), list):
            inference["direct_outputs"] = [
                row for row in inference["direct_outputs"] if row["domain"] != "volume"
            ]
        if isinstance(inference.get("mappings"), list):
            inference["mappings"] = [
                row for row in inference["mappings"]
                if row["support_id"] != candidate.VOLUME_SUPPORT_ID
            ]
    return form


def _schema_errors(
    name: str, value: object, document: str, keys: set[str], *, surface_only: bool = False
) -> list[str]:
    """Project the closed v3 schema onto the fields supplied before assembly."""
    schema = candidate.load_json(candidate.SCHEMA_ROOT / "v3" / f"{document}.schema.json")
    if surface_only and document == "discretization":
        # Local projection only. Accept omitted slots or the v3 unused form;
        # never insert dummy representations to satisfy the package schema.
        for phase, names in _VOLUME_REPS.items():
            section = schema["properties"][phase]
            for key in names:
                section["required"].remove(key)
                section["properties"][key]["properties"] = {"used": {"const": False}}
    fragment = {
        "$defs": schema["$defs"],
        "type": "object",
        "additionalProperties": False,
        "required": [key for key in schema["required"] if key in keys],
        "properties": {key: schema["properties"][key] for key in sorted(keys)},
    }
    validator = Draft202012Validator(fragment, format_checker=FormatChecker())
    errors = []
    for error in validator.iter_errors(value):
        # For a tagged union (e.g. a training stage), show the bad field rather
        # than dumping the entire participant record in the oneOf diagnostic.
        issue = best_match([error])
        message = issue.message if not issue.context else "check the required fields and variant"
        if name == "participant" and issue.json_path == "$.model" and issue.validator == "maxLength":
            # The pilot entry accepts longer names than the v3 submission schema.
            message = (
                f"entry.method_name must be at most {issue.validator_value} characters for v3; "
                "use a matching entry and regenerate the form, do not truncate model alone"
            )
        errors.append(f"config.{name}{issue.json_path[1:]}: {message}")
    return sorted(errors)


def _evidence_errors(value: object, path: str) -> list[str]:
    errors = []
    if isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_evidence_errors(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_evidence_errors(child, f"{path}[{index}]"))
    elif isinstance(value, str):
        text = value.strip()
        if not text and path.endswith((".paper_url", ".note", ".notes")):
            return []
        if (
            not text
            or text.lower() in {"tbd", "todo", "placeholder"}
            or any(prefix in text for prefix in candidate.TOKEN_PREFIXES)
        ):
            errors.append(f"{path}: replace placeholder with participant evidence")
        elif path.endswith(".sha256") and len(set(text)) == 1:
            errors.append(f"{path}: supply the actual SHA-256, not a repeated digit")
    elif isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{path}: report a finite number")
    return errors


def _identity_errors(config: dict, participant: dict, entry: dict) -> list[str]:
    errors = []
    version = entry.get("schema_version")
    if entry.get("schema") != "hlpw6-aiml-entry-v1" or type(version) is not int or version != 1:
        errors.append("entry.schema and entry.schema_version must identify an HLPW6 v1 entry")
    if entry.get("prediction_scope") not in _SCOPES:
        errors.append("entry.prediction_scope must be surface_and_volume or surface_only")
    if config.get("split_id") != entry.get("split_id"):
        errors.append("config.split_id must match entry.split_id, even for shared case sets")
    try:
        _, cases, _ = candidate._find_split(
            candidate.load_json(_SPEC), _SPEC, config.get("split_id")
        )
    except candidate.HiLiftPackageAssemblyError as error:
        errors.append(f"config.split_id: {error}")
    else:
        if entry.get("test_case_ids") != cases:
            errors.append("entry.test_case_ids must match the complete ordered FluidsBench split")

    for key in ("submission_id", "model", *_TRAINING):
        source = "method_name" if key == "model" else key
        if (
            source not in entry
            or type(participant.get(key)) is not type(entry[source])
            or participant.get(key) != entry[source]
        ):
            errors.append(f"config.participant.{key} must match entry.{source}")
    # The pilot permits private free-form notes. Only a declared FluidsBench
    # record is a second copy of the same structured method.
    method = entry.get("methodology")
    if "methodology" in entry and not isinstance(method, dict):
        errors.append("entry.methodology must be an object when provided")
    elif isinstance(method, dict) and method.get("format") == "fluidsbench-method-v1":
        if method != participant.get("methodology"):
            errors.append("config.participant.methodology must match entry.methodology")
    return errors


def _participant_errors(participant: dict, case_count: int | None, scope: str) -> list[str]:
    errors = []
    if participant["model_type"] not in participant["model_types"]:
        errors.append("participant.model_type must also appear in participant.model_types")
    revision = participant["result_revision"]
    series, version = revision["series_id"], revision["version"]
    if type(version) is not int or participant["submission_id"] != f"{series}-v{version}":
        errors.append("participant.submission_id must equal result_revision.series_id + '-vN'")
    predecessors = [None] if version == 1 else [f"{series}-v{version - 1}"]
    if version == 2:
        predecessors.append(series)  # Legacy predecessor; registry lookup is a separate gate.
    if revision["supersedes"] not in predecessors:
        errors.append("participant.result_revision.supersedes: specify predecessor or null for v1")

    regime = participant["training_regime"]
    if regime == "other":
        errors.append("participant.training_regime must use an HLPW6 training regime")
    else:
        target = "none" if regime == "pretrained_zero_shot" else "official_train"
        pretrained = regime != "from_scratch"
        if participant["target_data_used"] != target:
            errors.append(f"participant.target_data_used must be {target} for {regime}")
        if participant["external_pretraining"] != pretrained:
            errors.append(f"participant.external_pretraining must be {pretrained} for {regime}")
        if bool(participant["pretraining_data"]) != pretrained:
            requirement = "name the training data" if pretrained else "be empty"
            errors.append(f"participant.pretraining_data must {requirement} for {regime}")

    method = participant["methodology"]
    if method["record_kind"] != "submitter_reported":
        errors.append("participant.methodology.record_kind must be submitter_reported")
    submission = {
        **participant,
        "dataset_id": "hiliftaeroml",
        "prediction_scope": scope,
        "parameter_count_millions": derived_parameter_count_millions(method),
    }
    contract = candidate.load_json(_SPEC.parent / "methodology-contract.json")
    if scope == _SURFACE:
        # Use the shared validator's scoped contract hook. The checked-in
        # four-field contract and full-scope additional-field policy stay intact.
        required = contract["required_predicted_fields"]
        contract["required_predicted_fields_by_prediction_scope"] = {
            scope: [field for field in required if field["domain"] == "surface"]
        }
        volume_ids = {field["field_id"] for field in required if field["domain"] == "volume"}
        for index, field in enumerate(method["architecture"]["predicted_fields"]):
            if field["domain"] != "surface" or field["field_id"] in volume_ids:
                errors.append(
                    f"participant.methodology.architecture.predicted_fields[{index}]: "
                    "entry.prediction_scope surface_only permits only surface outputs"
                )
    errors.extend(
        f"participant.{error}" for error in methodology_errors(
            submission, expected_case_count=case_count, contract=contract
        )
    )
    return errors


def _summary_errors(path: str, summary: dict) -> list[str]:
    if summary["kind"] == "per_case" and not (
        summary["minimum"] <= summary["median"] <= summary["maximum"]
    ):
        return [f"{path}: require minimum <= median <= maximum"]
    return []


def _representation_errors(path: str, rep: dict, *, inference: bool) -> list[str]:
    if not rep["used"]:
        return []
    errors = []
    counts = {row["entity"]: row["count"] for row in rep["entity_counts"]}
    if len(counts) != len(rep["entity_counts"]):
        errors.append(f"{path}.entity_counts: entity names must be unique")
    if inference and set(counts) != {"points"}:
        errors.append(f"{path}.entity_counts: candidate case records require the points entity")
    for entity, count in counts.items():
        errors.extend(_summary_errors(f"{path}.entity_counts/{entity}", count))
    native = rep["native_comparison"]
    if native["status"] == "reported":
        label = f"{path}.native_comparison"
        sizes = {row["entity"]: row["count"] for row in native["native_entity_counts"]}
        ratios = {row["entity"]: row["fraction"] for row in native["fractions"]}
        for key, records in (("native_entity_counts", sizes), ("fractions", ratios)):
            if records.keys() != counts.keys() or len(records) != len(native[key]):
                errors.append(f"{label}.{key} must cover the same entities exactly once")
            for entity, summary in records.items():
                errors.extend(_summary_errors(f"{label}.{key}/{entity}", summary))
        for entity in sorted(counts.keys() & sizes.keys() & ratios.keys()):
            count, size, ratio = counts[entity], sizes[entity], ratios[entity]
            if count["kind"] == size["kind"] == ratio["kind"] == "fixed" and not math.isclose(
                ratio["value"], count["value"] / size["value"], rel_tol=0, abs_tol=1e-12
            ):
                errors.append(f"{label}.fractions/{entity} must equal count/native_count")
    domain = rep["domain"]
    if domain["kind"] == "axis_aligned_box":
        low, high = domain["minimum"], domain["maximum"]
        if len(low) != len(high) or any(a >= b for a, b in zip(low, high)):
            errors.append(f"{path}.domain: require matching dimensions and minimum < maximum")
    return errors


def _discretization_errors(spatial: dict, *, surface_only: bool) -> list[str]:
    errors = []
    for name, rep in spatial["training"].items():
        errors.extend(_representation_errors(f"training.{name}", rep, inference=False))
    # The full assembler requires both input slots. In the surface pilot there
    # is just one possible used input, so no ID collision or default to resolve.
    inference = spatial["inference"]
    if not surface_only:
        inference = candidate._prepare_inference_discretization(inference)
    inputs = set()
    for name in candidate.INFERENCE_INPUT_CASE_RECORD_IDS:
        if surface_only and name == "volume_input":
            continue
        rep = inference[name]
        errors.extend(_representation_errors(f"inference.{name}", rep, inference=True))
        if rep["used"] and "case_record_id" in rep:
            if rep["case_record_id"] in inputs:
                errors.append(f"inference.{name}.case_record_id must be unique among inputs")
            inputs.add(rep["case_record_id"])

    supports = candidate.INFERENCE_OUTPUT_SUPPORT_IDS
    if surface_only:
        supports = {"surface": supports["surface"]}
    outputs = {}
    for index, output in enumerate(inference["direct_outputs"]):
        path = f"inference.direct_outputs[{index}]"
        if output["id"] in outputs:
            errors.append(f"{path}.id must be unique")
        if output["domain"] not in supports:
            errors.append(f"{path}.domain must be {' or '.join(supports)} for native case records")
        outputs[output["id"]] = output["domain"]
        errors.extend(_representation_errors(
            f"{path}.representation", output["representation"], inference=True
        ))
        errors.extend(_summary_errors(
            f"{path}.queries_per_forward_pass", output["queries_per_forward_pass"]
        ))

    # Aerodynamic coefficients are integrated from the predicted surface fields.
    domains = {support: domain for domain, support in supports.items()}
    domains[candidate.SCALAR_SUPPORT_ID] = "surface"
    seen = set()
    for index, mapping in enumerate(inference["mappings"]):
        path = f"inference.mappings[{index}]"
        support = mapping["support_id"]
        if support not in domains:
            errors.append(f"{path}.support_id must be one of {', '.join(domains)}")
        elif support in seen:
            errors.append(f"{path}.support_id must identify a unique native support")
        seen.add(support)
        if mapping["source_output_id"] not in outputs:
            errors.append(f"{path}.source_output_id must reference a declared direct output")
        elif support in domains and outputs[mapping["source_output_id"]] != domains[support]:
            errors.append(f"{path}.source_output_id must reference a {domains[support]} output")
        for key in ("unmapped_fraction", "extrapolated_fraction"):
            if mapping[key] != 0:
                errors.append(f"{path}.{key} must be zero for complete native coverage")
    for support in sorted(domains.keys() - seen):
        errors.append(f"inference.mappings: provide a mapping for {support}")
    return [f"spatial_discretization.{error}" for error in errors]


def check_method(config: dict, entry: dict) -> list[str]:
    """Return participant blockers; [] does not authorize assembly or upload.

    Pass the candidate config (schema, split_id, participant and
    spatial_discretization) and the pilot entry.json as decoded JSON objects.
    entry.prediction_scope selects surface_and_volume or surface_only. In the
    latter, omit volume representations or explicitly mark them unused.
    Neither input is modified. Evaluation, release bindings, native receipts
    and per-case evidence are outside this metadata-only check.
    """
    if not isinstance(config, dict) or not isinstance(entry, dict):
        return ["Provide config and entry.json as JSON objects"]
    errors = []
    if config.get("schema") != candidate.CONFIG_SCHEMA:
        errors.append(f"config.schema must be {candidate.CONFIG_SCHEMA}")
    scope = entry.get("prediction_scope")
    surface_only = scope == _SURFACE
    participant = config.get("participant")
    spatial = config.get("spatial_discretization")
    for name in ("split_id", "participant", "spatial_discretization"):
        errors.extend(_evidence_errors(config.get(name), f"config.{name}"))
    try:
        template = candidate.load_json(_TEMPLATE)
        for key in sorted(config.keys() - template.keys()):
            errors.append(f"config.{key}: not a candidate package-config field")
        identity = participant if isinstance(participant, dict) else {}
        errors.extend(_identity_errors(config, identity, entry))
        participant_errors = _schema_errors(
            "participant", participant, "submission",
            set(template["participant"]) | {"code_url", "training_regime_explanation"},
        )
        spatial_errors = _schema_errors(
            "spatial_discretization", spatial, "discretization",
            set(template["spatial_discretization"]), surface_only=surface_only,
        )
        errors.extend(participant_errors)
        errors.extend(spatial_errors)
        if not spatial_errors:
            errors.extend(_discretization_errors(spatial, surface_only=surface_only))
        if not participant_errors and scope in _SCOPES:
            cases = entry.get("test_case_ids")
            case_count = len(cases) if isinstance(cases, list) else None
            errors.extend(_participant_errors(participant, case_count, scope))
    except (OSError, ValueError, OverflowError) as error:
        errors.append(f"Cannot validate participant metadata: {error}")
    return errors
