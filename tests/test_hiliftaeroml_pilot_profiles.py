"""Synthetic pilot directories: no pilot import, release data or native fields needed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from reference.hiliftaeroml import compact_profiles as compact
from reference.hiliftaeroml.native_profiles import canonical_json_bytes
from reference.hiliftaeroml.pilot_profiles import stage_profiles
from tests.test_hiliftaeroml_compact_profiles import compact_case  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmark-specs/hiliftaeroml"
SCOPE = "surface_and_volume"
MANIFEST = "a" * 64


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    # HLPW6 canonical JSON is compact and sorted, unlike FluidsBench JSON.
    data = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pilot(tmp_path, compact_case):
    support, predictions, *_ = compact_case
    digest = compact.support_sha256(support)
    metadata = compact.compact_case_metadata(support)
    split = _read(SPEC / "splits/single_aoa_22.json")
    ids = split["case_ids"]  # Real, non-lexicographic order across multiple chunks.
    root = tmp_path / "private-scored"
    entry = {
        "schema": "hlpw6-aiml-entry-v1",
        "schema_version": 1,
        "submission_id": "pilot-test",
        "split_id": split["split_id"],
        "test_case_ids": ids,
        "prediction_scope": SCOPE,
        "contact_email": "private@example.invalid",
    }
    entry_sha = _write(root / "entry.json", entry)
    evaluator = {"version": "hlpw6-aiml-evaluator-v0.3.0", "contract_sha256": "c" * 64}
    result = {
        "schema": "hlpw6-aiml-result-v1",
        "schema_version": 1,
        "status": "complete",
        "evaluation_kind": "native_predictions",
        "prediction_scope": SCOPE,
        "profile_support_manifest_sha256": MANIFEST,
        "evaluator": evaluator,
        "dataset": {
            "id": "hiliftaeroml",
            "repository": "nvidia/HiLiftAeroML",
            "revision": "bbec30bcfc6103309c1375c5228b3ad0a586bfaf",
        },
        "submission": entry,
        "split": {
            "split_id": split["split_id"], "official": True, "test_case_ids": ids,
            "test_case_count": len(ids), "case_set_sha256": split["case_set_sha256"],
        },
    }
    _write(root / "result.json", result)
    _write(root / "evaluation.json", {
        "demonstration": False, "declared_scope": SCOPE, "entry_sha256": entry_sha,
        "profile_support_manifest_sha256": MANIFEST, "evaluator_identity": evaluator,
        "support_identity": f"{split['split_id']}--{SCOPE}",
    })

    # Mirror the pilot storage path rather than using the target NPZ writer.
    samples = []
    for delta in (0, 1):
        cp = predictions["cp_q_delta"].copy()
        cp[0] += delta
        speed = predictions["velocity_speed_over_u_inf"]
        stored = {
            "cp_q_delta": cp,
            "velocity_speed_over_u_inf": compact.encode_velocity_storage(speed),
        }
        payload = compact.deterministic_npz_bytes(stored, order=tuple(stored))
        # As in pilot encode_profiles, score branch-reset Cp and valid-row
        # speeds before storage, independently of the compact NPZ decoder.
        offsets = support["cp_branch_point_offsets"]
        decoded = np.concatenate([
            np.cumsum(cp[a:b], dtype=np.int64) for a, b in zip(offsets[:-1], offsets[1:])
        ]) / 1024.0
        full_speed = np.full(compact.VELOCITY_ROW_COUNT, np.nan)
        full_speed[support["velocity_valid_mask"]] = speed
        scores = {
            "cp_cut_r2": compact._score_cp(decoded, support),
            "velocity_profile_r2": compact._score_velocity(full_speed, support),
        }
        samples.append((payload, scores))
    (root / "profiles/cases").mkdir(parents=True)
    cases, rows = [], []
    for i, cid in enumerate(ids):
        payload, scores = samples[i % 2]
        relative = f"profiles/cases/{cid}.npz"
        (root / relative).write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        rows.append({"case_id": cid, "path": relative, "sha256": sha, **metadata})
        cases.append({
            "case_id": cid, "profile_sha256": sha, "profile_metadata": metadata,
            "native_surface_sidecars": {"compact_support_sha256": digest},
            "native_volume_sidecars": {"compact_support_sha256": digest},
            "metric_values": {**scores, "c_lift_mae": 0.1},
            "forces": {"truth": {"Cl": 3.1}}, "private_path": str(root),
        })
    _write(root / "profiles/index.json", {
        "schema": "hlpw6-aiml-profile-index-v1", "prediction_scope": SCOPE, "cases": rows,
    })
    _write(root / "metrics/cases.json", {"schema": "hlpw6-aiml-case-metrics-v1", "cases": cases})
    calls = []

    def case(cid):
        calls.append(cid)
        return support, digest

    return root, SimpleNamespace(case=case, calls=calls), tmp_path / "profiles"


def test_stage_exact_ordered_prediction_chunks_only(pilot):
    root, profiles, out = pilot
    cases = _read(root / "metrics/cases.json")["cases"]
    ids = [case["case_id"] for case in cases]
    chunks, scores = stage_profiles(root, profiles, out)
    assert profiles.calls == list(scores) == ids
    assert [len(chunk["case_ids"]) for chunk in chunks] == [10, 10, 10, 6]
    assert [cid for chunk in chunks for cid in chunk["case_ids"]] == ids
    schema = _read(ROOT / "schemas/v1/hiliftaeroml-compact-profile-chunk.schema.json")
    validator = Draft202012Validator(schema)
    expected_files = set()
    for i, chunk in enumerate(chunks):
        name = f"chunk-{i:03d}.json"
        expected_files.add(name)
        doc = _read(out / name)
        validator.validate(doc)
        data = (out / name).read_bytes()
        assert data == canonical_json_bytes(doc)
        assert chunk == {
            "file": name, "case_ids": [c["case_id"] for c in doc["cases"]],
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        assert doc["submission_id"] == "pilot-test"
        assert doc["split_id"] == "single_aoa_22"
        assert doc["case_set_id"] == "caseset-85ecccd9ccda"
        contract = (SPEC / "native-profile-format-v2.json").read_bytes()
        assert doc["contract_sha256"] == hashlib.sha256(contract).hexdigest()
        assert str(root).encode() not in data and b"private" not in data and b"truth" not in data
        assert MANIFEST.encode() not in data
        for entry in doc["cases"]:
            cid = entry["case_id"]
            artifact = entry["artifact"]
            filename = f"artifacts/{cid}/compact-profile-predictions.npz"
            expected_files.add(filename)
            assert artifact["file"] == filename
            payload = (out / filename).read_bytes()
            assert payload == (root / f"profiles/cases/{cid}.npz").read_bytes()
            assert len(payload) == artifact["byte_size"]
            assert hashlib.sha256(payload).hexdigest() == artifact["sha256"]
            with np.load(out / filename, allow_pickle=False) as arrays:
                assert tuple(arrays.files) == compact.PREDICTION_ARRAYS
                assert arrays["cp_q_delta"].dtype == np.int16
                assert arrays["velocity_speed_over_u_inf"].dtype == np.uint8
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == expected_files
    for case in cases:
        assert scores[case["case_id"]] == {
            key: case["metric_values"][key] for key in ("cp_cut_r2", "velocity_profile_r2")
        }


def test_rehashed_prediction_must_still_reproduce_case_score(pilot):
    root, profiles, out = pilot
    index = _read(root / "profiles/index.json")
    metrics = _read(root / "metrics/cases.json")
    first, second = index["cases"][:2]
    (root / first["path"]).write_bytes((root / second["path"]).read_bytes())
    first["sha256"] = metrics["cases"][0]["profile_sha256"] = second["sha256"]
    _write(root / "profiles/index.json", index)
    _write(root / "metrics/cases.json", metrics)
    with pytest.raises(ValueError, match="cp_cut_r2"):
        stage_profiles(root, profiles, out)
    assert not out.exists()


@pytest.mark.parametrize("metric", ["cp_cut_r2", "velocity_profile_r2"])
def test_late_score_drift_leaves_no_partial_chunks(pilot, metric):
    root, profiles, out = pilot
    path = root / "metrics/cases.json"
    metrics = _read(path)
    metrics["cases"][10]["metric_values"][metric] += 1e-10
    _write(path, metrics)
    with pytest.raises(ValueError, match=metric):
        stage_profiles(root, profiles, out)
    assert list(out.parent.iterdir()) == [root]


@pytest.mark.parametrize(("filename", "field", "value"), [
    ("result.json", "evaluation_kind", "demonstration"),
    ("result.json", "status", "incomplete"),
    ("evaluation.json", "entry_sha256", "0" * 64),
    ("evaluation.json", "profile_support_manifest_sha256", "b" * 64),
    ("profiles/index.json", "prediction_scope", "surface_only"),
])
def test_reject_incompatible_run(pilot, filename, field, value):
    root, profiles, out = pilot
    path = root / filename
    _write(path, {**_read(path), field: value})
    with pytest.raises(ValueError):
        stage_profiles(root, profiles, out)
    assert not profiles.calls and not out.exists()


@pytest.mark.parametrize("change", ["split", "submission_id"])
def test_consistent_pilot_identity_must_also_match_fluidsbench(pilot, change):
    root, profiles, out = pilot
    entry = _read(root / "entry.json")
    result = _read(root / "result.json")
    evaluation = _read(root / "evaluation.json")
    if change == "split":
        entry["test_case_ids"].reverse()
        result["split"]["test_case_ids"] = entry["test_case_ids"]
        ordered = "".join(cid + "\n" for cid in entry["test_case_ids"])
        result["split"]["case_set_sha256"] = hashlib.sha256(ordered.encode()).hexdigest()
        for filename in ("profiles/index.json", "metrics/cases.json"):
            doc = _read(root / filename)
            doc["cases"].reverse()
            _write(root / filename, doc)
    else:
        entry["submission_id"] = "pilot_underscores"
    result["submission"] = entry
    evaluation["entry_sha256"] = _write(root / "entry.json", entry)
    _write(root / "result.json", result)
    _write(root / "evaluation.json", evaluation)
    with pytest.raises(ValueError, match="FluidsBench"):
        stage_profiles(root, profiles, out)
    assert not profiles.calls and not out.exists()


@pytest.mark.parametrize("filename", ["profiles/index.json", "metrics/cases.json"])
def test_reject_reordered_cases(pilot, filename):
    root, profiles, out = pilot
    path = root / filename
    document = _read(path)
    document["cases"].reverse()
    _write(path, document)
    with pytest.raises(ValueError, match="ordered split"):
        stage_profiles(root, profiles, out)
    assert not out.exists()


@pytest.mark.parametrize("change", ["sidecar", "metadata", "digest", "path", "truth", "symlink"])
def test_reject_incompatible_profile_even_with_matching_scores(pilot, change):
    root, profiles, out = pilot
    index = _read(root / "profiles/index.json")
    metrics = _read(root / "metrics/cases.json")
    row, case = index["cases"][0], metrics["cases"][0]
    path = root / row["path"]
    if change == "sidecar":
        case["native_surface_sidecars"]["compact_support_sha256"] = "0" * 64
    elif change == "metadata":
        for item in (row, case["profile_metadata"]):
            item["volume_velocity"]["prediction_order_sha256"] = "0" * 64
    elif change == "digest":
        row["sha256"] = case["profile_sha256"] = "0" * 64
    elif change == "path":
        row["path"] = str(path)
    elif change == "truth":
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["cp_truth"] = np.ones(10)
        payload = compact.deterministic_npz_bytes(arrays, order=tuple(arrays))
        path.write_bytes(payload)
        row["sha256"] = case["profile_sha256"] = hashlib.sha256(payload).hexdigest()
    else:
        moved = path.rename(root / "other.npz")
        path.symlink_to(moved)
    _write(root / "profiles/index.json", index)
    _write(root / "metrics/cases.json", metrics)
    with pytest.raises(ValueError):
        stage_profiles(root, profiles, out)
    assert not out.exists()


def test_reject_mismatched_provider(pilot):
    root, profiles, out = pilot
    profiles.manifest_sha256 = "0" * 64
    with pytest.raises(ValueError, match="manifest"):
        stage_profiles(root, profiles, out)
    profiles.manifest_sha256 = MANIFEST
    support, _ = profiles.case("unused")
    profiles.case = lambda cid: (support, "0" * 64)
    with pytest.raises(ValueError, match="support digest"):
        stage_profiles(root, profiles, out)
    assert not out.exists()


def test_requires_directory_and_fresh_external_destination(pilot):
    root, profiles, out = pilot
    archive = out.parent / "scored.zip"
    archive.write_bytes(b"not a scored directory")
    with pytest.raises(ValueError, match="directory"):
        stage_profiles(archive, profiles, out)
    with pytest.raises(ValueError, match="outside"):
        stage_profiles(root, profiles, root / "new")
    out.mkdir()
    with pytest.raises(FileExistsError):
        stage_profiles(root, profiles, out)
    assert not profiles.calls and not list(out.iterdir())
