"""Closed profile replay uses synthetic support, never release data."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from reference.hiliftaeroml.closed_profiles import stage_demo_profiles, verify_profiles
from reference.hiliftaeroml.compact_profiles import load_compact_support_npz
from reference.hiliftaeroml.native_profiles import canonical_json_bytes
from reference.hiliftaeroml.pilot.demo import create_demo
from reference.hiliftaeroml.pilot.evaluation import evaluate_entry
from reference.hiliftaeroml.pilot_profiles import stage_profiles
from tests.test_hiliftaeroml_compact_profiles import compact_case  # noqa: F401
from tests.test_hiliftaeroml_pilot_profiles import _make_pilot


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_closed_native_round_trip(tmp_path, compact_case, scope):
    scored, reader, root = _make_pilot(tmp_path, compact_case, scope)
    entry = json.loads((scored / "entry.json").read_bytes())
    chunks, expected = stage_profiles(scored, reader, root)
    scores, files = verify_profiles(root, reader, entry, chunks, demo=False)
    assert scores == expected
    assert files == {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        verify_profiles(root, reader, entry, chunks, demo=True)
    with pytest.raises(ValueError):
        verify_profiles(root, reader, entry, chunks[::-1], demo=False)


def _demo(tmp_path, scope):
    demo = tmp_path / "demo"
    create_demo(demo, scope, error=0.03)
    scored = demo / "scored"
    evaluate_entry(demo / "entry", demo / "support", scored, demonstration=True)
    entry = json.loads((demo / "entry/entry.json").read_bytes())

    def case(cid):
        return load_compact_support_npz(demo / "support/cases" / cid / "profiles.npz")

    return scored, SimpleNamespace(case=case), entry, tmp_path / "profiles"


@pytest.mark.parametrize("scope", ["surface_only", "surface_and_volume"])
def test_demo_is_separate_and_replays_without_scored_directory(tmp_path, scope):
    scored, reader, entry, root = _demo(tmp_path, scope)
    with pytest.raises(ValueError):
        stage_profiles(scored, reader, root)
    chunks, expected = stage_demo_profiles(scored, reader, root)
    doc = json.loads((root / "chunk-000.json").read_bytes())
    assert doc["demonstration"] is True and "demo" in doc["format"]
    assert not {"case_set_id", "contract_id", "contract_sha256", "dataset_id"}.intersection(doc)
    assert doc["prediction_scope"] == scope
    assert [c["case_id"] for c in doc["cases"]] == entry["test_case_ids"]
    for record in doc["cases"]:
        assert ("volume_velocity" in record) == (scope == "surface_and_volume")
        payload = (scored / "profiles/cases" / (record["case_id"] + ".npz")).read_bytes()
        assert (root / record["artifact"]["file"]).read_bytes() == payload
    scored.rename(tmp_path / "unused")
    (root / "index.json").write_text("{}", encoding="utf-8")
    scores, files = verify_profiles(root, reader, entry, chunks, demo=True)
    assert scores == expected
    assert files == {"chunk-000.json"} | {c["artifact"]["file"] for c in doc["cases"]}
    with pytest.raises(ValueError):
        verify_profiles(root, reader, entry, chunks, demo=False)


def test_reject_rehashed_demo_changes_and_extra_files(tmp_path):
    scored, reader, entry, root = _demo(tmp_path, "surface_only")
    chunks, _ = stage_demo_profiles(scored, reader, root)
    path = root / "chunk-000.json"
    original = path.read_bytes()
    for change in ("header", "path", "order", "size", "extra", "digest"):
        doc = json.loads(original)
        case = doc["cases"][0]
        if change == "header":
            doc["demonstration"] = 1
        elif change == "path":
            case["artifact"]["file"] = "../unexpected.npz"
        elif change == "order":
            case["surface_cp"]["prediction_order_sha256"] = "a" * 64
        elif change == "size":
            case["artifact"]["byte_size"] += 1
        elif change == "extra":
            case["truth"] = [1]
        else:
            case["artifact"]["sha256"] = "b" * 64
        data = canonical_json_bytes(doc)
        path.write_bytes(data)
        descriptor = dict(chunks[0], sha256=hashlib.sha256(data).hexdigest())
        with pytest.raises(ValueError):
            verify_profiles(root, reader, entry, [descriptor], demo=True)
    path.write_bytes(original)
    (root / "extra").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="inventory"):
        verify_profiles(root, reader, entry, chunks, demo=True)
