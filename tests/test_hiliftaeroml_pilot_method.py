"""Local metadata checks only; no pilot installation or native products required."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path

from reference.hiliftaeroml.pilot.stage import method_form
from reference.hiliftaeroml.pilot_method import check_method, scope_form


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/hiliftaeroml-v3-candidate"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class PilotMethodTests(unittest.TestCase):
    def setUp(self) -> None:
        # Reuse the repo's resolved metadata, not invented checkpoint hashes,
        # timings, or release bindings. This is not a claim about a real entry.
        example = load(EXAMPLES / "transolver-full360-candidate-config.json")
        self.config = {key: example[key] for key in (
            "schema", "split_id", "participant", "spatial_discretization"
        )}
        self.participant = self.config["participant"]
        self.method = self.participant["methodology"]
        self.spatial = self.config["spatial_discretization"]
        self.inference = self.spatial["inference"]
        split = load(ROOT / "benchmark-specs/hiliftaeroml/splits/full.json")
        self.entry = {
            "schema": "hlpw6-aiml-entry-v1",
            "schema_version": 1,
            "split_id": split["split_id"],
            "test_case_ids": split["case_ids"],
            "prediction_scope": "surface_and_volume",
            "submission_id": self.participant["submission_id"],
            "method_name": self.participant["model"],
            "contact_email": "pilot@example.invalid",
            "training_regime": "from_scratch",
            "target_data_used": "official_train",
            "external_pretraining": False,
            "pretraining_data": [],
        }

    def assertBlocked(self, *fields: str) -> None:
        blockers = check_method(self.config, self.entry)
        for field in fields:
            self.assertTrue(any(field in message for message in blockers), (field, blockers))

    def use_surface_fixture(self) -> None:
        # Independent structural fixture: retain one model and its provenance.
        # Do not use scope_form to sanitize a submitted config during validation.
        self.entry["prediction_scope"] = "surface_only"
        arch = self.method["architecture"]
        arch["components"] = arch["components"][:1]
        count = arch["components"][0]["parameter_count"]
        arch["total_parameter_count"] = count
        arch["submitter_trainable_parameter_count"] = count
        arch["key_hyperparameters"] = arch["key_hyperparameters"][:1]
        arch["input_features"] = arch["input_features"][:2]
        arch["predicted_fields"] = arch["predicted_fields"][:2]
        self.method["training"]["stages"].pop()
        self.method["checkpoints"].pop()
        del self.spatial["training"]["volume_input"]
        del self.spatial["training"]["volume_supervision"]
        del self.inference["volume_input"]
        self.inference["direct_outputs"].pop()
        self.inference["mappings"].pop(1)

    def test_filled_init_method_passes_in_both_scopes_without_private_contact(self) -> None:
        # Fill the actual CLI form from the existing structural fixtures. Preserve
        # the generated identity, revision, field descriptors and default flags.
        for scope in ("surface_and_volume", "surface_only"):
            with self.subTest(scope=scope):
                if scope == "surface_only":
                    self.use_surface_fixture()
                form = method_form(self.entry)
                self.assertEqual(
                    set(form), {"schema", "split_id", "participant", "spatial_discretization"}
                )
                self.assertTrue(check_method(form, self.entry))
                participant = form["participant"]
                for key in ("model_type", "model_types", "submitter_name", "institution",
                            "submitted_at", "reproducibility"):
                    participant[key] = deepcopy(self.participant[key])
                method = participant["methodology"]
                for key in ("record_note", "data_handling", "training", "checkpoints",
                            "inference_compute"):
                    method[key] = deepcopy(self.method[key])
                arch = method["architecture"]
                for key, value in self.method["architecture"].items():
                    if key != "predicted_fields":
                        arch[key] = deepcopy(value)
                for field, fixture in zip(arch["predicted_fields"],
                                          self.method["architecture"]["predicted_fields"],
                                          strict=True):
                    for key in ("component_ids", "production", "description"):
                        field[key] = deepcopy(fixture[key])
                form["spatial_discretization"] = deepcopy(self.spatial)
                self.assertEqual(check_method(form, self.entry), [])
                entry = self.entry.copy()
                del entry["contact_email"]
                self.assertEqual(check_method(form, entry), [])

    def test_init_method_reports_entry_name_too_long_for_v3(self) -> None:
        self.entry["method_name"] = "x" * 121
        messages = check_method(method_form(self.entry), self.entry)
        self.assertTrue(any("entry.method_name" in m and "120" in m for m in messages))

    def test_scope_form_is_a_copy_and_preserves_unresolved_evidence(self) -> None:
        template = load(EXAMPLES / "package-config.template.json")
        before = deepcopy(template)
        full = scope_form(template, "surface_and_volume")
        self.assertEqual(full, before)
        self.assertIsNot(full["participant"], template["participant"])
        surface = scope_form(template, "surface_only")
        self.assertEqual(template, before)
        method = surface["participant"]["methodology"]
        self.assertEqual(
            [field["field_id"] for field in method["architecture"]["predicted_fields"]],
            ["surface-native.pressure", "surface-native.wall_shear_stress"],
        )
        self.assertNotIn("volume", json.dumps(method).lower())
        self.assertEqual(surface["spatial_discretization"], before["spatial_discretization"])
        self.assertEqual(method["checkpoints"], before["participant"]["methodology"]["checkpoints"])
        self.assertEqual(scope_form(surface, "surface_only"), surface)
        with self.assertRaisesRegex(ValueError, "prediction_scope"):
            scope_form(template, "volume_only")

    def test_scope_form_prunes_expanded_discretization_only_on_copy(self) -> None:
        spatial = scope_form(self.config, "surface_only")["spatial_discretization"]
        self.assertNotIn("volume_input", spatial["training"])
        self.assertNotIn("volume_supervision", spatial["training"])
        inference = spatial["inference"]
        self.assertNotIn("volume_input", inference)
        self.assertEqual(inference["direct_outputs"], self.inference["direct_outputs"][:1])
        self.assertEqual(inference["mappings"], self.inference["mappings"][::2])
        self.assertEqual(len(self.inference["mappings"]), 3)

    def test_surface_only_needs_no_volume_evidence_and_cannot_weaken_full(self) -> None:
        self.use_surface_fixture()
        before = deepcopy(self.config)
        self.assertEqual(check_method(self.config, self.entry), [])
        self.assertEqual(self.config, before)
        self.entry["prediction_scope"] = "surface_and_volume"
        self.assertBlocked("flow-domain-native.velocity", "flow-domain-native.pressure",
                           "volume_input", "volume_supervision")
        self.spatial["training"]["volume_input"] = {"used": False}
        self.spatial["training"]["volume_supervision"] = {"used": False}
        self.inference["volume_input"] = {"used": False}
        self.assertBlocked("volume-native-valid-points-v1")
        self.entry["prediction_scope"] = "surface_only"
        self.assertEqual(check_method(self.config, self.entry), [])

    def test_surface_only_rejects_volume_claims_instead_of_silently_pruning(self) -> None:
        self.entry["prediction_scope"] = "surface_only"
        self.assertBlocked(
            "predicted_fields", "training.volume_supervision", "inference.volume_input"
        )
        del self.spatial["training"]["volume_input"]
        del self.spatial["training"]["volume_supervision"]
        del self.inference["volume_input"]
        self.assertBlocked("direct_outputs[1].domain", "mappings[1].support_id")

    def test_surface_contract_and_compute_evidence_still_apply(self) -> None:
        self.use_surface_fixture()
        fields = self.method["architecture"]["predicted_fields"]
        fields.pop()
        fields[0]["component_count"] = 3
        self.method["checkpoints"] = []
        self.method["inference_compute"]["case_count"] -= 1
        self.assertBlocked("surface-native.pressure", "surface-native.wall_shear_stress",
                           "checkpoints", "inference_compute.case_count")

    def test_surface_requires_both_mappings_and_valid_surface_source(self) -> None:
        self.use_surface_fixture()
        mappings = self.inference["mappings"]
        scalar = mappings.pop()
        self.assertBlocked("aerodynamic-case-coefficients-v1")
        mappings[:] = [scalar]
        scalar["source_output_id"] = "missing"
        scalar["unmapped_fraction"] = 0.5
        self.assertBlocked("surface-native-points-v1", "source_output_id", "unmapped_fraction")

    def test_subset_and_full_template_envelope_do_not_require_release_evidence(self) -> None:
        envelope = load(EXAMPLES / "package-config.template.json")
        envelope.update(self.config)
        for config in (self.config, envelope):
            before = deepcopy((config, self.entry))
            self.assertEqual(check_method(config, self.entry), [])
            self.assertEqual((config, self.entry), before)

    def test_template_names_participant_blockers_only(self) -> None:
        template = load(EXAMPLES / "package-config.template.json")
        blockers = check_method(template, self.entry)
        text = "\n".join(blockers)
        for field in ("split_id", "participant.model", "checkpoints[0].sha256",
                      "spatial_discretization.training", "spatial_discretization.inference"):
            self.assertIn(field, text)
        for field in ("release_bindings", "evaluation.command", "evaluation.generated_at",
                      "code_revision", self.entry["contact_email"]):
            self.assertNotIn(field, text)

    def test_missing_or_malformed_data_returns_blockers(self) -> None:
        self.assertTrue(check_method({}, {}))
        self.assertTrue(check_method(None, self.entry))
        self.config["schema"] = "other"
        self.config["participant"] = []
        self.config["spatial_discretization"] = None
        self.assertBlocked("config.schema", "config.participant", "config.spatial_discretization")

    def test_match_entry_identity_including_label_and_training(self) -> None:
        for field, value in (
            ("submission_id", "different-v1"), ("method_name", "different"),
            ("split_id", "medium"), ("prediction_scope", "volume_only"),
            ("test_case_ids", self.entry["test_case_ids"][::-1]),
            ("training_regime", "pretrained_zero_shot"), ("target_data_used", "none"),
            ("external_pretraining", 0), ("pretraining_data", ["unreported"]),
        ):
            with self.subTest(field=field):
                entry = {**self.entry, field: value}
                self.assertIn(f"entry.{field}", "\n".join(check_method(self.config, entry)))

    def test_optional_entry_record_cannot_disagree_or_replace_config(self) -> None:
        self.entry["methodology"] = deepcopy(self.method)
        self.assertEqual(check_method(self.config, self.entry), [])
        self.entry["methodology"]["checkpoints"].pop()
        self.assertBlocked("entry.methodology")
        del self.participant["methodology"]
        self.assertBlocked("'methodology' is a required property")

    def test_closed_participant_and_spatial_schemas(self) -> None:
        self.participant["parameter_count_millions"] = 5
        self.participant["submitted_at"] = "not-a-date"
        self.spatial["case_manifest"] = {}
        del self.spatial["training"]["volume_supervision"]
        self.assertBlocked("parameter_count_millions", "submitted_at", "case_manifest",
                           "volume_supervision")

    def test_consistent_but_impossible_declarations(self) -> None:
        self.entry["external_pretraining"] = self.participant["external_pretraining"] = True
        self.participant["model_types"] = ["another family"]
        self.participant["result_revision"]["version"] = 2
        self.assertBlocked("external_pretraining", "model_types", "submission_id", "supersedes")

    def test_method_and_hilift_semantics_are_not_just_schema_checks(self) -> None:
        arch = self.method["architecture"]
        arch["total_parameter_count"] += 1
        arch["predicted_fields"].pop()
        self.method["checkpoints"].pop()
        self.method["training"]["stages"][0]["random_seeds"] = []
        self.method["inference_compute"]["case_count"] -= 1
        self.assertBlocked("total_parameter_count", "flow-domain-native.pressure", "checkpoints",
                           "random_seeds", "inference_compute.case_count")

    def test_examples_and_unmeasured_inference_are_not_participant_evidence(self) -> None:
        self.method["record_kind"] = "format_example"
        self.method["inference_compute"] = {"status": "not_measured", "reason": "No logs"}
        self.assertBlocked("record_kind", "inference_compute.status")

    def test_nested_tokens_blank_values_and_sentinel_hash(self) -> None:
        self.method["data_handling"]["normalization"] = "   "
        self.method["checkpoints"][0]["sha256"] = "0" * 64
        self.method["training"]["stages"][0]["description"] = "__REPLACE_WITH_DESCRIPTION__"
        self.inference["mappings"][0]["implementation"] = "__UNRESOLVED_HILIFTAEROML_METHOD__"
        self.assertBlocked("normalization", "checkpoints[0].sha256", "stages[0].description",
                           "mappings[0].implementation")

    def test_bad_nested_types_and_nonfinite_values(self) -> None:
        self.method["architecture"]["components"][0]["id"] = []
        self.method["inference_compute"]["campaign_wall_time_seconds"] = float("nan")
        self.inference["surface_input"]["entity_counts"][0]["count"]["median"] = float("inf")
        self.assertBlocked("components[0].id", "campaign_wall_time_seconds", "count.median")

    def test_summary_semantics_and_implicit_input_ids(self) -> None:
        rep = self.inference["volume_input"]
        rep["case_record_id"] = "surface-native-input"
        rep["entity_counts"][0]["count"]["median"] = 1
        rep["native_comparison"]["fractions"][0]["entity"] = "cells"
        self.assertBlocked("case_record_id", "minimum <= median", "native_comparison.fractions")

    def test_output_and_mapping_integrity(self) -> None:
        mappings = self.inference["mappings"]
        mappings.pop()
        mappings[0]["source_output_id"] = "missing"
        mappings[1]["unmapped_fraction"] = 0.1
        mappings.append(deepcopy(mappings[1]))
        outputs = self.inference["direct_outputs"]
        outputs.append(deepcopy(outputs[0]))
        self.assertBlocked("direct_outputs[2].id", "source_output_id", "unmapped_fraction",
                           "support_id", "aerodynamic-case-coefficients-v1")

    def test_coefficients_require_a_surface_source(self) -> None:
        mappings = self.inference["mappings"]
        mappings[2]["source_output_id"] = mappings[1]["source_output_id"]
        self.assertBlocked("mappings[2].source_output_id")
