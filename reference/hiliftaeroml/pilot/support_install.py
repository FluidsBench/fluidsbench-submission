"""Install pinned public scoring inputs. This does not activate native evaluation."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .archive import safe_relative_path
from .contracts import (
    CASE_PATTERN,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    ID_PATTERN,
    ContractError,
    scope_domains,
)
from .fetch import data_plan, extract_native_archive
from .jsonio import read_json_bytes, sha256_bytes, sha256_file
from .support_pin import DISTRIBUTION_SHA256

_HF = f"https://huggingface.co/datasets/{DATASET_REPOSITORY}/resolve/{DATASET_REVISION}"
_MANIFEST_LIMIT = 32 * 1024**2


def _check_directory(path: Path) -> None:
    path = path.absolute()
    for parent in (*reversed(path.parents), path):
        try:
            mode = parent.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(mode):
            raise ContractError(f"unsafe support directory: {parent}")


def _regular(path: Path) -> bool:
    """Missing is OK; never treat a link, device or unsafe parent as missing."""
    _check_directory(path.parent)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ContractError(f"not a regular support file: {path}")
    return True


def _size(pin: dict) -> int:
    size, digest = pin.get("size"), pin.get("sha256")
    if type(size) is not int or size < 0:
        raise ContractError("invalid support file size")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ContractError("invalid support SHA-256")
    return size


def _verified(path: Path, pin: dict) -> bool:
    if not _regular(path):
        return False
    if path.stat().st_size != pin["size"] or sha256_file(path) != pin["sha256"]:
        raise ContractError(f"support size or SHA-256 mismatch: {path}")
    return True


def _copy(stream, output, size: int, label: str, digest: str | None = None) -> str:
    actual = hashlib.sha256()
    remaining = size
    while remaining > 0 and (block := stream.read(min(remaining, 8 * 1024**2))):
        remaining -= len(block)
        actual.update(block)
        if output is not None:
            output.write(block)
    if remaining or stream.read(1) or (digest is not None and actual.hexdigest() != digest):
        raise ContractError(f"support size or SHA-256 mismatch: {label}")
    return actual.hexdigest()


def _install(target: Path, stream, size: int, sha256: str | None = None) -> None:
    # ZIP members inherit their identity from the pinned archive. Compare their
    # actual contents, not just CRCs, before accepting an existing installation.
    if _regular(target):
        digest = _copy(stream, None, size, str(target), sha256)
        _verified(target, {"size": size, "sha256": digest})
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent) as staged:
        _copy(stream, staged, size, str(target), sha256)
        staged.flush()
        os.link(staged.name, target)  # atomic, without replacing an existing file


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ContractError("refusing non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _remote(base: str, name: str, offline: bool):
    if offline:
        raise ContractError(f"offline: missing local support file {name}")
    url = urlsplit(base)
    if url.scheme != "https" or not url.hostname or url.query or url.fragment:
        raise ContractError("support source must be a local directory or HTTPS base")
    return build_opener(_HTTPSRedirect()).open(f"{base.rstrip('/')}/{name}", timeout=120)


def _distribution(source: Path | str, offline: bool) -> dict:
    if isinstance(source, Path):
        path = source / "distribution.json"
        if not _regular(path):
            raise ContractError(f"missing support distribution: {path}")
        stream = path.open("rb")
    else:
        stream = _remote(source, "distribution.json", offline)
    with stream:
        payload = stream.read(_MANIFEST_LIMIT + 1)
    if len(payload) > _MANIFEST_LIMIT or sha256_bytes(payload) != DISTRIBUTION_SHA256:
        raise ContractError("distribution.json differs from its pinned SHA-256")
    return read_json_bytes(payload)


@contextmanager
def _archive(source: Path | str, name: str, pin: dict, root: Path, offline: bool):
    if isinstance(source, Path):
        path = source / name
        if not _regular(path):
            raise ContractError(f"missing support archive: {path}")
        stream = path.open("rb")
    else:
        stream = _remote(source, name, offline)
    # Consume the same verified snapshot even if a local mirror is updated.
    # Only one compressed shard needs scratch space at a time.
    with stream, tempfile.TemporaryFile(dir=root) as staged:
        _copy(stream, staged, pin["size"], name, pin["sha256"])
        staged.seek(0)
        yield staged


def _zip_files(stream, root: Path, *, view: str | None = None, wanted=None) -> None:
    # Metadata can contain more members than a participant submission ZIP.
    with zipfile.ZipFile(stream) as archive:
        seen, outputs = set(), {}
        found_view = False
        for item in archive.infolist():
            name = safe_relative_path(item.orig_filename)
            if name in seen or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ContractError(f"duplicate or non-regular ZIP member: {name}")
            seen.add(name)
            if view is not None:
                if name.startswith("common/"):
                    relative = name.removeprefix("common/")
                elif name.startswith(f"views/{view}/"):
                    relative = name.removeprefix(f"views/{view}/")
                    found_view = True
                elif name.startswith("views/"):
                    continue
                else:
                    raise ContractError(f"unexpected metadata member: {name}")
            else:
                if not re.fullmatch(r"profiles/artifacts/[^/]+/compact-profile-support\.npz", name):
                    raise ContractError(f"unexpected profile member: {name}")
                if name not in wanted:
                    continue
                relative = name
            if relative in outputs:
                raise ContractError(f"duplicate merged metadata path: {relative}")
            outputs[relative] = item
        if view is not None and not found_view:
            raise ContractError(f"missing metadata view: {view}")
        if wanted is not None and outputs.keys() != wanted:
            raise ContractError("profile shard is missing selected artifacts")
        for relative, item in outputs.items():
            with archive.open(item) as member:
                _install(root / relative, member, item.file_size)


def _stencils(manifest, groups, source, root, stencil_root, offline):
    for name, ids in groups.items():
        wanted = {}
        for cid in ids:
            for relative, pin in manifest["cases"][cid]["files"].items():
                key = f"{cid}/{safe_relative_path(relative)}"
                target = root / key
                if _verified(target, pin):
                    continue
                if stencil_root is None:
                    wanted[key] = pin
                else:
                    path = stencil_root / key
                    if not _regular(path):
                        raise ContractError(f"missing local stencil: {path}")
                    with path.open("rb") as member:
                        _install(target, member, **pin)
        if not wanted:
            continue
        local = isinstance(source, Path) and _regular(source / name)
        base = source if local else manifest["github_base"]
        with (
            _archive(base, name, manifest["shards"][name], root.parent, offline) as stream,
            tarfile.open(fileobj=stream, mode="r|gz") as archive,
        ):
            seen = set()
            for item in archive:
                key = safe_relative_path(item.name)
                cid, _, relative = key.partition("/")
                case = manifest["cases"].get(cid)
                if (
                    item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    or item.sparse is not None
                    or key in seen
                    or not case
                    or case["shard"] != name
                    or relative not in case["files"]
                    or item.size != case["files"][relative]["size"]
                ):
                    raise ContractError(f"unexpected stencil member: {key}")
                seen.add(key)
                if key in wanted:
                    with archive.extractfile(item) as member:
                        _install(root / key, member, **wanted.pop(key))
            if wanted:
                raise ContractError(f"missing stencil member: {next(iter(wanted))}")


def _original(target: Path, data: Path, cid: str, pin: dict) -> bool:
    if _verified(target, pin):
        return True
    for path in (data / cid / target.name, data / target.name):
        if not _regular(path):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.stat().st_dev == target.parent.stat().st_dev:
            _verified(path, pin)
            try:
                os.link(path, target, follow_symlinks=False)
                return True
            except FileExistsError:
                raise
            except OSError:
                pass  # A shared read-only dataset may disallow hard links.
        with path.open("rb") as stream:
            _install(target, stream, **pin)
        return True
    return False


def _native(records, ids, scope, data, root, offline):
    missing = {}
    for cid in ids:
        folder = root / cid
        area = folder / f"boundary_dual_area_{cid}.npy"
        pin = records[cid]["dual_area"]
        if not _original(area, data, cid, pin):
            with _remote(_HF, f"{cid}/{area.name}", offline) as stream:
                _install(area, stream, **pin)
        for domain in scope_domains(scope):
            stem = "boundary" if domain == "surface" else "volume"
            target = folder / f"{stem}_{cid}.vtu"
            if not _original(target, data, cid, records[cid][domain]):
                missing[cid, domain] = target
    if not missing:
        return
    # Reuse fetch-data's exact archive and single-member checks. Stage beside
    # the target so even a multi-GB member needs no second copy or hash pass.
    for row in data_plan(list(dict.fromkeys(cid for cid, _ in missing)), scope):
        cid, domain = row["case_id"], row["domain"]
        target = missing.pop((cid, domain), None)
        if target is None:
            continue
        archive = data / safe_relative_path(row["path"])
        if not _regular(archive) or row["member"]["path"] != target.name:
            raise ContractError(f"missing native data for {target.name}; stage it with fetch-data")
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            receipt = extract_native_archive(archive, Path(stage), row)
            pin = records[cid][domain]
            if receipt["size_bytes"] != pin["size"] or receipt["content_sha256"] != pin["sha256"]:
                raise ContractError(f"extracted native size or SHA-256 mismatch: {target.name}")
            os.link(Path(stage) / target.name, target)
    if missing:
        raise ContractError("incomplete native archive plan")


def fetch_support(
    entry: dict,
    destination: Path,
    *,
    data: Path | None,
    source: str | Path,
    dry_run=False,
    offline=False,
    cases=None,
    stencil_root: Path | None = None,
    profiles_only: bool = False,
) -> dict:
    """Plan or install a split view and the selected cases' large payloads.

    Dry runs read only the pinned distribution. Byte counts are for the entire
    selection before reuse; native VTUs must already be staged under data.
    """
    split, scope = entry["split_id"], entry["prediction_scope"]
    domains = scope_domains(scope)
    ids = list(entry["test_case_ids"] if cases is None else cases)
    if (
        not isinstance(split, str)
        or not ID_PATTERN.fullmatch(split)
        or not ids
        or any(not isinstance(c, str) or not CASE_PATTERN.fullmatch(c) for c in ids)
    ):
        raise ContractError("invalid support split or case selection")
    if len(set(ids)) != len(ids) or set(ids) - set(entry["test_case_ids"]):
        raise ContractError("select distinct cases from the entry's test split")
    base = source if urlsplit(str(source)).scheme else Path(source)
    dist = _distribution(base, offline)
    records, stencils = dist["cases"], dist["stencils"]
    profiles, shards = defaultdict(set), defaultdict(list)
    for cid in ids:
        if cid not in records or cid not in stencils["cases"]:
            raise ContractError(f"case absent from support distribution: {cid}")
        profile = records[cid]["profile_shard"]
        stencil = stencils["cases"][cid]["shard"]
        if not re.fullmatch(r"profiles-[0-9]+\.zip", profile) or profile not in dist["profiles"]:
            raise ContractError(f"invalid profile shard: {profile}")
        if (
            not re.fullmatch(r"stencils-[0-9]+\.tar\.gz", stencil)
            or stencil not in stencils["shards"]
        ):
            raise ContractError(f"invalid stencil shard: {stencil}")
        files = stencils["cases"][cid]["files"]
        if not files:
            raise ContractError(f"missing stencil inventory: {cid}")
        for relative, pin in files.items():
            safe_relative_path(relative)
            _size(pin)
        profiles[profile].add(f"profiles/artifacts/{cid}/compact-profile-support.npz")
        shards[stencil].append(cid)
    summary = {
        "destination": str(destination),
        "split_id": split,
        "prediction_scope": scope,
        "case_ids": ids,
        "case_count": len(ids),
        "distribution_sha256": DISTRIBUTION_SHA256,
        "dry_run": dry_run,
        "offline": offline,
        "profile_shards": sorted(profiles),
        "stencil_shards": sorted(shards),
        "metadata_bytes": _size(dist["metadata"]),
        "profile_bytes": sum(_size(dist["profiles"][name]) for name in profiles),
        "stencil_bytes": sum(_size(stencils["shards"][name]) for name in shards),
        "dual_area_bytes": sum(_size(records[cid]["dual_area"]) for cid in ids),
        "native_bytes": sum(_size(records[cid][d]) for cid in ids for d in domains),
    }
    if profiles_only:
        summary = {key: value for key, value in summary.items()
                   if key not in {"stencil_shards", "stencil_bytes", "dual_area_bytes", "native_bytes"}}
    elif data is None:
        raise ContractError("native scoring support requires a data directory")
    if dry_run:
        return summary

    _check_directory(destination)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with _archive(base, "metadata.zip", dist["metadata"], destination, offline) as stream:
            _zip_files(stream, destination, view=f"{split}--{scope}")
        for name, wanted in profiles.items():
            with _archive(base, name, dist["profiles"][name], destination, offline) as stream:
                _zip_files(stream, destination, wanted=wanted)
        if profiles_only:
            from .support_pin import open_profiles

            reader = open_profiles(destination / "profiles")
            for cid in ids:
                reader.case(cid)
            return {
                "cases_checked": len(ids), "profile_shards": sorted(profiles),
                "manifest_sha256": reader.manifest_sha256, "split_id": split,
            }
        root = destination / "cases"
        _stencils(stencils, shards, base, root, stencil_root, offline)
        _native(records, ids, scope, data, root, offline)
    except (zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        raise ContractError(f"invalid support archive: {error}") from error
    return summary
