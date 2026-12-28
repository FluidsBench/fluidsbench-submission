"""Official publication must preserve evaluated package identities and native CFD."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from reference.hiliftaeroml.pilot.support_pin import PROFILE_SHA256
from scripts import manage_leaderboard as manager
from scripts.profile_truth_publication import evaluated_truth_binding, identity, publication_errors

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    manifest = json.loads((ROOT / "leaderboard/manifest.json").read_text())
    binding = manifest["data_release"]["profile_ground_truth_publication"]
    publication = json.loads(manager.profile_truth_publication_path(binding["release_id"]).read_text())
    # These evaluator bindings are independent of the browser catalog.
    truths = {}
    for slug in ("airfrans", "hiliftaeroml"):
        contract = json.loads((ROOT / "benchmark-specs" / slug / "submission-spec.json").read_text())
        truths[slug] = contract["profile_definition"]["profile_ground_truth"]
    return manifest, publication, truths


def test_official_release_preserves_evaluated_reference_fingerprints():
    manifest, publication, truths = inputs()
    release = manifest["data_release"]
    release.update(id="local-official-publication-test", status="official", source_commit="a" * 40,
                   archive_url="https://example.test/archive/local-official-publication-test",
                   asset_base_url="https://example.test/local-official-publication-test/",
                   release_view_url="https://fluidsbench.org/releases/local-official-publication-test/")
    assert manager.release_contract_errors(manifest) == []
    for dataset in manifest["datasets"]:
        dataset.get("scoring_support", {})["submissions_open"] = False
    assert manager.release_contract_errors(manifest) == [], "closing intake must not invalidate an official reference release"
    legacy_digest = "3d3b0d7c8546925f6bace2113969eab62b0258edb5e4fdba99c0e65e29b02fdc"
    for slug in ("ahmedml", "drivaerml", "drivaernetplusplus"):
        assert evaluated_truth_binding(manifest, slug)["manifest_sha256"] == legacy_digest
    windsorml = next(d for d in publication["datasets"] if d["id"] == "windsorml")
    assert evaluated_truth_binding(manifest, "windsorml") == windsorml["submission_profile_ground_truth"]
    assert evaluated_truth_binding(manifest, "windsorml")["manifest_sha256"] != legacy_digest
    assert {d["id"] for d in publication["datasets"]} == {
        "airfrans", "ahmedml", "windsorml", "drivaerml", "drivaernetplusplus", "hiliftaeroml", "ground-wing",
    }
    for slug, truth in truths.items():
        published = next(d for d in publication["datasets"] if d["id"] == slug)
        assert identity(published["submission_profile_ground_truth"]) == identity(truth)
    assert identity(truths["hiliftaeroml"]) == {
        "release_id": "hlpw6-compact-profiles-v3", "manifest_sha256": PROFILE_SHA256,
    }


@pytest.mark.parametrize("change", ["prototype", "mutable_source", "missing_dataset", "closed_dataset", "wrong_support", "wrong_truth"])
def test_publication_rejects_semantic_changes_even_with_a_new_checksum(change):
    manifest, publication, truths = inputs()
    hilift = next(d for d in publication["datasets"] if d["id"] == "hiliftaeroml")
    if change == "prototype":
        publication["data_release"]["status"] = "prototype_dummy_data"
    elif change == "mutable_source":
        publication["data_release"]["source_ref"] = "main"
    elif change == "missing_dataset":
        publication["datasets"].remove(hilift)
    elif change == "closed_dataset":
        hilift["id"] = "blendednet"
    elif change == "wrong_support":
        hilift["scoring_support"]["manifest_sha256"] = "a" * 64
    else:
        hilift["submission_profile_ground_truth"]["manifest_sha256"] = "a" * 64
    assert _recheck(manifest, publication, dataset_truth_bindings=truths)


def _recheck(manifest, publication, **kwargs):
    payload = json.dumps(publication).encode()
    binding = copy.deepcopy(manifest["data_release"]["profile_ground_truth_publication"])
    binding["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return publication_errors(payload, binding, manifest, **kwargs)


def test_publication_paths_preserve_old_and_current_layouts():
    specs = ROOT / "benchmark-specs"
    assert manager.profile_truth_publication_path("profile-truth-publication-v3") == (
        specs / "profile-truth-publication-v3.json"
    )
    assert manager.profile_truth_publication_path("profile-truth-publication-v5") == (
        specs / "profile-truth-publication-v5/manifest.json"
    )
    assert manager.profile_truth_publication_path("profile-truth-publication-v4") == (
        specs / "profile-truth-publication-v4/manifest.json"
    )


def test_hilift_catalog_is_plot_only_and_must_match_the_pinned_entry():
    manifest, publication, truths = inputs()
    browsers = {d["id"]: d["browser_profile_truth"] for d in publication["datasets"]}
    assert browsers["hiliftaeroml"]["kind"] == "catalog_dataset"
    entry = browsers["hiliftaeroml"]["dataset"]
    assert entry["compact_profile_truth"]["plot_only"] is True
    assert entry["compact_profile_truth"]["release_id"] != truths["hiliftaeroml"]["release_id"]
    catalog = {"datasets": [copy.deepcopy(b["dataset"]) for b in browsers.values() if b["kind"] == "catalog_dataset"]}
    # Website validation has the overlaid evaluator binding but no local submission specification.
    assert _recheck(manifest, publication, catalog=catalog, dataset_truth_bindings={"airfrans": truths["airfrans"]}) == []
    entry["splits"][0]["label"] = "Changed label"
    errors = _recheck(manifest, publication, catalog=catalog, dataset_truth_bindings=truths)
    assert any("hiliftaeroml" in error and "pinned catalog" in error for error in errors)


@pytest.mark.parametrize("change", [
    "dummy", "source", "plot_only", "index", "case_role", "split", "native_alias", "other_dataset",
])
def test_compact_browser_truth_is_strict_and_hilift_only(change):
    manifest, publication, truths = inputs()
    browsers = {d["id"]: d["browser_profile_truth"] for d in publication["datasets"]}
    entry = browsers["hiliftaeroml"]["dataset"]
    compact = entry["compact_profile_truth"]
    if change == "dummy":
        compact["analytical_dummy"] = True
    elif change == "source":
        compact["source_kind"] = "synthetic"
    elif change == "plot_only":
        compact["plot_only"] = False
    elif change == "index":
        compact["master_index_sha256"] = "a" * 64
    elif change == "case_role":
        entry["case_sets"][0]["truth_role"] = "scoring"
    elif change == "split":
        entry["splits"].pop()
    elif change == "native_alias":
        entry["native_profile_truth"] = entry.pop("compact_profile_truth")
    else:
        other = browsers["ahmedml"]["dataset"]
        other.pop("native_profile_truth")
        other["compact_profile_truth"] = compact
    errors = _recheck(manifest, publication, dataset_truth_bindings=truths)
    slug = "ahmedml" if change == "other_dataset" else "hiliftaeroml"
    assert any(error.startswith(f"{slug}:") for error in errors)
