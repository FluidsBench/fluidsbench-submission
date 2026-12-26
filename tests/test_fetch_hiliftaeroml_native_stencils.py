from __future__ import annotations

import errno
import gzip
import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from scripts import fetch_hiliftaeroml_native_stencils as fetch


A, B, C = "geo_LHC001_AoA_4", "geo_LHC002_AoA_4", "geo_LHC003_AoA_4"
AB, ONLY_C = "stencils-001.tar.gz", "stencils-002.tar.gz"


def github(name):
    return f"{fetch.GITHUB_BASE}/{name}"


def ref(case_id):
    return f"{case_id}/ref_values_{case_id}.csv"


def metadata(payload):
    return {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def regular(name, payload):
    header = tarfile.TarInfo(name)
    header.size = len(payload)
    return header, payload


def tar_bytes(members):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for header, payload in members:
            archive.addfile(header, io.BytesIO(payload))
    return output.getvalue()


@pytest.fixture
def release(tmp_path, monkeypatch):
    manifest_path = tmp_path / "distribution.json"
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    destination = tmp_path / "not-yet-created" / "installed"
    paths = {
        case: [
            f"surface-cp/native_cp_cut_stencil_{case}.json",
            f"surface-cp/native_cp_cut_stencil_{case}.npz",
            f"volume-velocity/native_velocity_profile_stencil_{case}.json",
            f"volume-velocity/native_velocity_profile_stencil_{case}.npz",
        ]
        for case in (A, B, C)
    }
    expected = {"normalization.json": b'{"normalized": true}\n'}
    manifest = {
        "schema": fetch.SCHEMA,
        "github_base": fetch.GITHUB_BASE,
        "normalization_base": fetch.NORMALIZATION_BASE,
        "normalization": metadata(expected["normalization.json"]),
        "shards": {},
        "cases": {},
    }
    assets = {github("normalization.json"): expected["normalization.json"]}
    members = {AB: [], ONLY_C: []}
    for case in (A, B, C):
        shard = AB if case != C else ONLY_C
        expected[ref(case)] = f"name,value\n{case},1.23\n".encode()
        assets[fetch.NORMALIZATION_BASE + ref(case)] = expected[ref(case)]
        files = {}
        for path in paths[case]:
            full_path = f"{case}/{path}"
            data = f"sample bytes for {full_path}".encode()
            expected[full_path] = data
            files[path] = metadata(data)
            header, payload = regular(full_path, data)
            header.mtime = 1234.5  # a legitimate PAX extended header
            members[shard].append((header, payload))
        manifest["cases"][case] = {"shard": shard, "files": files, "reference_csv": metadata(expected[ref(case)])}

    def save():
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def replace_shard(shard, data):
        assets[github(shard)] = data
        manifest["shards"][shard] = metadata(data)
        save()

    for shard, records in members.items():
        replace_shard(shard, gzip.compress(tar_bytes(records)))

    def write_split(case_ids, *, digest=None):
        if digest is None:
            digest = hashlib.sha256("".join(f"{case}\n" for case in case_ids).encode()).hexdigest()
        (splits_dir / "full.json").write_text(json.dumps({
            "dataset_id": "hiliftaeroml",
            "split_id": "full",
            "case_count": len(case_ids),
            "case_set_sha256": digest,
            "case_ids": case_ids,
        }), encoding="utf-8")

    write_split([B, A])  # deliberately not in manifest or archive order
    requests = []

    class Response(io.BytesIO):
        def read(self, size=-1):
            # Exercise short responses and assert every read is bounded.
            assert 0 <= size <= fetch.CHUNK
            return super().read(min(29, size))

    def transport(url):
        requests.append(url)
        return Response(assets[url])

    def no_network(url):
        pytest.fail(f"unexpected network request: {url}")

    monkeypatch.setattr(fetch, "open_url", no_network)
    monkeypatch.setattr(fetch, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(fetch, "SPLITS_DIR", splits_dir)

    def run(*flags, online=False, dest=destination):
        return fetch.main(["--destination", str(dest), *flags], transport=transport if online else None)

    def installed():
        return {path.relative_to(destination).as_posix(): path.read_bytes()
                for path in destination.rglob("*") if path.is_file()}

    def expected_for(*case_ids):
        return {path: data for path, data in expected.items()
                if "/" not in path or path.split("/")[0] in case_ids}

    return SimpleNamespace(
        assets=assets, destination=destination, expected=expected, expected_for=expected_for,
        installed=installed, manifest=manifest, manifest_path=manifest_path, members=members,
        paths=paths, replace_shard=replace_shard, requests=requests, run=run, save=save,
        write_split=write_split,
    )


def test_split_order_dry_run_and_byte_counts(release, capsys):
    assert release.run("--split", "full", "--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["case_ids"] == [B, A]
    assert plan["shards"] == [AB]
    assert plan["installed_bytes"] == sum(map(len, release.expected_for(A, B).values()))
    assert plan["maximum_download_bytes"] == (
        len(release.assets[github(AB)]) + len(release.expected["normalization.json"])
        + len(release.expected[ref(A)]) + len(release.expected[ref(B)])
    )
    assert not release.destination.parent.exists()
    assert release.run("--split", "full", "--dry-run", "--offline") == 0
    assert not release.destination.parent.exists()


def test_split_installs_and_reuses_verified_files(release):
    assert release.run("--split", "full", online=True) == 0
    assert release.requests == [github(AB), github("normalization.json"),
                                fetch.NORMALIZATION_BASE + ref(B), fetch.NORMALIZATION_BASE + ref(A)]
    assert release.installed() == release.expected_for(A, B)
    assert release.run("--split", "full", "--offline") == 0
    assert release.run("--split", "full") == 0  # online mode is a no-op on verified reuse


def test_retries_transient_nfs_cleanup(release, monkeypatch):
    original = fetch.os.rmdir
    attempted = []

    def rmdir(path, **kwargs):
        if path.startswith(".native-stencils-") and not attempted:
            attempted.append(path)
            raise OSError(errno.ENOTEMPTY, "stale directory state")
        return original(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(fetch.os, "rmdir", rmdir)
        assert release.run("--case-id", C, online=True) == 0

    assert len(attempted) == 1
    assert release.installed() == release.expected_for(C)
    assert not list(release.destination.glob(".native-stencils-*"))


def test_case_selectivity_and_later_all(release, capsys):
    assert release.run("--case-id", C, "--case-id", B, online=True) == 0
    plan = json.loads(capsys.readouterr().out.splitlines()[0])
    assert plan["case_ids"] == [C, B]
    assert plan["shards"] == [ONLY_C, AB]
    assert release.installed() == release.expected_for(B, C)
    assert release.requests == [github(ONLY_C), github(AB), github("normalization.json"),
                                fetch.NORMALIZATION_BASE + ref(C), fetch.NORMALIZATION_BASE + ref(B)]
    assert not (release.destination / A).exists()
    already_installed = release.destination / ref(B)
    before = already_installed.stat()
    release.requests.clear()
    assert release.run("--all", online=True) == 0
    assert release.requests == [github(AB), fetch.NORMALIZATION_BASE + ref(A)]
    assert release.installed() == release.expected_for(A, B, C)
    assert already_installed.stat().st_ino == before.st_ino
    assert already_installed.stat().st_mtime_ns == before.st_mtime_ns


def test_offline_missing_is_read_only(release, capsys):
    with pytest.raises(SystemExit, match="1"):
        release.run("--all", "--offline")
    assert "offline" in capsys.readouterr().err
    assert not release.destination.parent.exists()


@pytest.mark.parametrize("path", ["normalization.json", ref(B), f"{B}/surface-cp/native_cp_cut_stencil_{B}.npz"])
@pytest.mark.parametrize("offline", [False, True])
def test_tampered_reuse_fails_even_if_size_matches(release, capsys, path, offline):
    release.run("--case-id", B, online=True)
    install = release.destination / path
    install.write_bytes(b"x" * len(release.expected[path]))
    flags = ("--offline",) if offline else ()
    with pytest.raises(SystemExit, match="1"):
        release.run("--case-id", B, *flags)
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert install.read_bytes() == b"x" * len(release.expected[path])


def test_racing_file_is_not_overwritten(release, monkeypatch, capsys):
    original = fetch.install_file
    raced = release.destination / "normalization.json"

    def install_file(root, stage, temp_name, relative, blob):
        if relative == "normalization.json":
            raced.write_bytes(b"unrelated data")
        return original(root, stage, temp_name, relative, blob)

    monkeypatch.setattr(fetch, "install_file", install_file)
    with pytest.raises(SystemExit, match="1"):
        release.run("--case-id", B, online=True)
    assert "installed file size mismatch" in capsys.readouterr().err
    assert raced.read_bytes() == b"unrelated data"
    assert not list(release.destination.glob(".native-stencils-*"))


def test_missing_only_csv_does_not_download_shard_again(release):
    release.run("--case-id", B, online=True)
    (release.destination / ref(B)).unlink()
    release.requests.clear()
    assert release.run("--case-id", B, online=True) == 0
    assert release.requests == [fetch.NORMALIZATION_BASE + ref(B)]


@pytest.mark.parametrize("kind", ["root", "ancestor", "case", "subdir", "file", "dangling"])
def test_rejects_destination_symlinks(release, tmp_path, kind):
    destination = release.destination
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "ancestor":
        path = destination.parent
    elif kind == "root":
        path = destination
    elif kind == "case":
        path = destination / B
    elif kind == "subdir":
        path = destination / B / "surface-cp"
    else:
        path = destination / ref(B)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = outside if kind not in ("file", "dangling") else outside / "reference.csv"
    if kind == "file":
        target.write_bytes(release.expected[ref(B)])  # correct bytes do not make a symlink safe
    path.symlink_to(target, target_is_directory=target == outside)
    with pytest.raises(SystemExit, match="1"):
        release.run("--case-id", B)
    assert path.is_symlink()
    assert list(outside.iterdir()) == ([target] if kind == "file" else [])


@pytest.mark.parametrize(("kind", "message"), [
    ("extra", "unexpected tar member"), ("traversal", "unexpected tar member"),
    ("absolute", "unexpected tar member"), ("duplicate", "duplicate tar member"),
    ("missing", "missing tar member"), ("symlink", "non-regular tar member"),
    ("hardlink", "non-regular tar member"), ("directory", "non-regular tar member"),
    ("size", "tar member size mismatch"), ("hash", "SHA-256 mismatch"),
    ("truncated_gzip", "invalid shard"), ("after_eof", "nonzero data after tar end marker"),
    ("padding_bomb", "tar exceeds decompressed size limit"),
])
def test_bad_shard_never_publishes_selected_files(release, capsys, kind, message):
    # Corrupt a case that is NOT selected, after the selected bytes have already
    # been encountered. The archive fingerprint itself matches the manifest.
    members = [*release.members[AB][4:], *release.members[AB][:4]]
    name = members[-1][0].name
    if kind in ("extra", "traversal", "absolute"):
        members.append(regular({"extra": "unexpected.txt", "traversal": "../../escaped", "absolute": "/escaped"}[kind], b"bad"))
    elif kind == "duplicate":
        members.append(members[0])
    elif kind == "missing":
        members.pop()
    elif kind in ("symlink", "hardlink", "directory"):
        header = tarfile.TarInfo(name)
        header.type = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "directory": tarfile.DIRTYPE}[kind]
        header.linkname = members[0][0].name
        members[-1] = (header, b"")
    elif kind in ("size", "hash"):
        size = len(members[-1][1])
        members[-1] = regular(name, b"x" * (size + (kind == "size")))
    raw = tar_bytes(members)
    if kind == "after_eof":
        raw += b"nonzero trailing data"
    elif kind == "padding_bomb":
        raw += bytes(fetch.CHUNK)
    compressed = gzip.compress(raw)
    if kind == "truncated_gzip":
        compressed = compressed[:-9]
    release.replace_shard(AB, compressed)
    with pytest.raises(SystemExit, match="1"):
        release.run("--case-id", B, online=True)
    assert message in capsys.readouterr().err
    assert release.requests == [github(AB)]
    assert list(release.destination.iterdir()) == []  # including staging cleanup


@pytest.mark.parametrize("asset", [github(AB), github("normalization.json"), fetch.NORMALIZATION_BASE + ref(B)])
@pytest.mark.parametrize("kind", ["overflow", "short", "hash"])
def test_download_checks_sizes_and_hashes(release, capsys, asset, kind):
    original = release.assets[asset]
    release.assets[asset] = {
        "overflow": original + b"extra", "short": original[:-1],
        "hash": bytes([original[0] ^ 1]) + original[1:],
    }[kind]
    with pytest.raises(SystemExit, match="1"):
        release.run("--case-id", B, online=True)
    assert ("SHA-256 mismatch" if kind == "hash" else "size") in capsys.readouterr().err
    relative = {github(AB): f"{B}/{release.paths[B][0]}",
                github("normalization.json"): "normalization.json",
                fetch.NORMALIZATION_BASE + ref(B): ref(B)}[asset]
    assert not (release.destination / relative).exists()
    assert not list(release.destination.glob(".native-stencils-*"))


@pytest.mark.parametrize(("field", "bad_value"), [
    ("schema", "v2"), ("github_base", fetch.GITHUB_BASE + "/"),
    ("normalization_base", fetch.NORMALIZATION_BASE.replace("https://", "http://")),
    ("normalization", {"size": True, "sha256": "0" * 64}),
    ("normalization", {"size": 1, "sha256": "A" * 64}),
    ("normalization", {"size": 0, "sha256": "a" * 64}),
    ("shards", {"../bad.tar.gz": {"size": 1, "sha256": "a" * 64}}),
    ("cases", {"../outside": {}}),
])
def test_rejects_manifest_metadata_even_on_dry_run(release, field, bad_value):
    release.manifest[field] = bad_value
    release.save()
    with pytest.raises(SystemExit, match="1"):
        release.run("--all", "--dry-run")
    assert not release.destination.parent.exists()


def test_rejects_duplicate_json_keys_and_unexpected_manifest_paths(release, capsys):
    original = release.manifest_path.read_text(encoding="utf-8")
    release.manifest_path.write_text('{"cases": {},' + original[1:], encoding="utf-8")
    with pytest.raises(SystemExit, match="1"):
        release.run("--all", "--dry-run")
    assert "duplicate JSON key" in capsys.readouterr().err
    files = release.manifest["cases"][A]["files"]
    files["../escape"] = files.pop(next(iter(files)))
    release.save()
    with pytest.raises(SystemExit, match="1"):
        release.run("--all", "--dry-run")
    assert "must contain exactly" in capsys.readouterr().err


def test_rejects_invalid_order_or_duplicates_in_split(release, capsys):
    release.write_split([A, A])
    with pytest.raises(SystemExit, match="1"):
        release.run("--split", "full", "--dry-run")
    assert "duplicate case ID" in capsys.readouterr().err
    old_digest = hashlib.sha256(f"{B}\n{A}\n".encode()).hexdigest()
    release.write_split([A, B], digest=old_digest)
    with pytest.raises(SystemExit, match="1"):
        release.run("--split", "full", "--dry-run")
    assert "ordered SHA-256" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [
    ("--case-id", A, "--case-id", A), ("--case-id", "unknown"), ("--split", "../full"),
])
def test_rejects_invalid_selection(release, flags):
    with pytest.raises(SystemExit, match="1"):
        release.run(*flags, "--dry-run")


@pytest.mark.parametrize("args", [[], ["--all"], ["--all", "--case-id", A, "--destination", "."]])
def test_selection_and_destination_cli_usage(args):
    with pytest.raises(SystemExit, match="2"):
        fetch.main(args)
