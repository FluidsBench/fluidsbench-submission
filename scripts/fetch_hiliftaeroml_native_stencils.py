#!/usr/bin/env python3
"""Download and verify the pinned HiLiftAeroML native stencil preview."""

from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import http.client
import json
import os
import re
import stat
import tarfile
import time
import uuid
import zlib
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


DATASET = Path(__file__).resolve().parents[1] / "benchmark-specs" / "hiliftaeroml"
MANIFEST_PATH = DATASET / "native-stencil-distribution-v1.json"
SPLITS_DIR = DATASET / "splits"
SCHEMA = "hiliftaeroml-native-stencil-distribution-v1"
GITHUB_BASE = (
    "https://github.com/FluidsBench/fluidsbench-submission/releases/download/"
    "hiliftaeroml-native-stencils-v1-preview"
)
NORMALIZATION_BASE = (
    "https://huggingface.co/datasets/nvidia/HiLiftAeroML/resolve/"
    "bbec30bcfc6103309c1375c5228b3ad0a586bfaf/"
)
NORMALIZATION = "normalization.json"
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
SHARD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,247}\.tar\.gz")
SHA256 = re.compile(r"[0-9a-f]{64}")
CHUNK = 1024 * 1024
ZERO_BLOCK = bytes(tarfile.BLOCKSIZE)


class FetchError(ValueError):
    """Invalid distribution, archive, or local installation."""


@dataclass(frozen=True)
class Blob:
    size: int
    sha256: str


@dataclass(frozen=True)
class Case:
    shard: str
    files: dict[str, Blob]
    reference_csv: Blob


@dataclass(frozen=True)
class Distribution:
    normalization: Blob
    shards: dict[str, Blob]
    cases: dict[str, Case]
    inventories: dict[str, dict[str, Blob]]


def read_object(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise FetchError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(value, dict):
            raise FetchError("expected a JSON object")
        return value
    except (OSError, ValueError, RecursionError) as error:
        raise FetchError(f"cannot read {path}: {error}") from error


def check_fields(value, fields, label):
    if not isinstance(value, dict) or value.keys() != fields:
        raise FetchError(f"{label} must contain exactly: {', '.join(sorted(fields))}")


def parse_blob(value, label):
    check_fields(value, {"size", "sha256"}, label)
    size, digest = value["size"], value["sha256"]
    if type(size) is not int or size <= 0:
        raise FetchError(f"{label}: size must be a positive integer")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise FetchError(f"{label}: sha256 must be 64 lowercase hexadecimal digits")
    return Blob(size, digest)


def stencil_paths(case_id):
    return {
        f"{stem}_{case_id}.{ext}"
        for stem in (
            "surface-cp/native_cp_cut_stencil",
            "volume-velocity/native_velocity_profile_stencil",
        )
        for ext in ("json", "npz")
    }


def load_distribution(path):
    raw = read_object(path)
    check_fields(raw, {"schema", "github_base", "normalization_base", "normalization", "shards", "cases"}, "manifest")
    for field, expected in (
        ("schema", SCHEMA), ("github_base", GITHUB_BASE), ("normalization_base", NORMALIZATION_BASE)
    ):
        if raw[field] != expected:
            raise FetchError(f"manifest {field} must be {expected!r}")
    normalization = parse_blob(raw["normalization"], NORMALIZATION)
    for field in ("shards", "cases"):
        if not isinstance(raw[field], dict) or not raw[field]:
            raise FetchError(f"manifest {field} must be a nonempty object")
    shards = {}
    for name, value in raw["shards"].items():
        if not SHARD_NAME.fullmatch(name):
            raise FetchError(f"invalid shard filename {name!r}")
        shards[name] = parse_blob(value, name)
    cases = {}
    inventories = {name: {} for name in shards}
    for case_id, value in raw["cases"].items():
        if not CASE_ID.fullmatch(case_id):
            raise FetchError(f"invalid case ID {case_id!r}")
        check_fields(value, {"shard", "files", "reference_csv"}, case_id)
        shard = value["shard"]
        if not isinstance(shard, str) or shard not in shards:
            raise FetchError(f"{case_id}: unknown shard {shard!r}")
        check_fields(value["files"], stencil_paths(case_id), f"{case_id} files")
        files = {
            name: parse_blob(blob, f"{case_id}/{name}")
            for name, blob in value["files"].items()
        }
        reference = parse_blob(value["reference_csv"], f"{case_id} reference CSV")
        inventories[shard].update((f"{case_id}/{name}", blob) for name, blob in files.items())
        cases[case_id] = Case(shard, files, reference)
    for name, inventory in inventories.items():
        if not inventory:
            raise FetchError(f"{name}: shard has no cases")
    return Distribution(normalization, shards, cases, inventories)


def select_cases(args, distribution, splits_dir):
    if args.split is not None:
        if not CASE_ID.fullmatch(args.split):
            raise FetchError(f"invalid split name {args.split!r}")
        split = read_object(splits_dir / f"{args.split}.json")
        if split.get("dataset_id") != "hiliftaeroml" or split.get("split_id") != args.split:
            raise FetchError(f"split identity does not match {args.split!r}")
        case_ids = split.get("case_ids")
    elif args.all:
        case_ids = list(distribution.cases)
    else:
        case_ids = args.case_ids
    if not isinstance(case_ids, list) or not case_ids:
        raise FetchError("selection must contain a nonempty case list")
    seen = set()
    for case_id in case_ids:
        if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
            raise FetchError(f"invalid case ID {case_id!r}")
        if case_id in seen:
            raise FetchError(f"duplicate case ID {case_id!r}")
        seen.add(case_id)
    if args.split is not None:
        digest = hashlib.sha256("".join(f"{case_id}\n" for case_id in case_ids).encode()).hexdigest()
        count = split.get("case_count")
        if type(count) is not int or count != len(case_ids) or digest != split.get("case_set_sha256"):
            raise FetchError(f"split {args.split!r} case count or ordered SHA-256 does not match")
    for case_id in case_ids:
        if case_id not in distribution.cases:
            raise FetchError(f"case {case_id!r} is not in the distribution")
    return case_ids


def reference_path(case_id):
    return f"{case_id}/ref_values_{case_id}.csv"


def copy_verified(source, blob, label, target=None):
    digest = hashlib.sha256()
    remaining = blob.size
    while remaining:
        chunk = source.read(min(CHUNK, remaining))
        if not chunk:
            raise FetchError(f"{label}: size mismatch (expected {blob.size} bytes, got {blob.size - remaining})")
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
        remaining -= len(chunk)
    if source.read(1):
        raise FetchError(f"{label}: size exceeds declared {blob.size} bytes")
    if digest.hexdigest() != blob.sha256:
        raise FetchError(f"{label}: SHA-256 mismatch")


class HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise FetchError("refusing non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(url):
    return build_opener(HTTPSRedirectHandler()).open(url, timeout=60)


def download(transport, url, blob, target):
    try:
        with transport(url) as source:
            copy_verified(source, blob, url, target)
    except (OSError, http.client.HTTPException) as error:
        raise FetchError(f"cannot download {url}: {error}") from error


class BoundedTar:
    """Forward-only gzip view with bounded expansion and header reads."""

    def __init__(self, stream, inventory):
        self.stream = stream
        block = tarfile.BLOCKSIZE
        payload_blocks = sum((blob.size + block - 1) // block for blob in inventory.values())
        # One header per file is needed; allow space for normal PAX metadata
        # (e.g. fractional mtimes) and the tar end blocks/record padding.
        self.limit = block * (payload_blocks + len(inventory)) + 32 * 1024 * (len(inventory) + 1)
        self.last_read = b""

    def tell(self):
        return self.stream.tell()

    def seek(self, position):
        if not self.tell() <= position <= self.limit:
            raise FetchError("invalid tar data offset")
        return self.stream.seek(position)

    def read(self, size):
        if not 0 <= size <= CHUNK:
            raise FetchError("oversized tar read (possibly an extended header)")
        self.last_read = self.stream.read(min(size, self.limit - self.tell() + 1))
        if self.tell() > self.limit:
            raise FetchError("tar exceeds decompressed size limit")
        return self.last_read


def verify_shard(compressed, name, inventory, wanted, stage):
    staged = {}
    seen = set()
    try:
        with gzip.GzipFile(fileobj=compressed, mode="rb") as expanded:
            stream = BoundedTar(expanded, inventory)
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                for member in archive:
                    path = member.name
                    if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.sparse is not None:
                        raise FetchError(f"non-regular tar member {path!r}")
                    if path not in inventory:
                        raise FetchError(f"unexpected tar member {path!r}")
                    if path in seen:
                        raise FetchError(f"duplicate tar member {path!r}")
                    seen.add(path)
                    blob = inventory[path]
                    if member.size != blob.size:
                        raise FetchError(f"{path}: tar member size mismatch")
                    temp_name = str(len(staged))
                    output = stage_file(stage, temp_name) if path in wanted else nullcontext()
                    with archive.extractfile(member) as source, output as target:
                        copy_verified(source, blob, path, target)
                    if path in wanted:
                        staged[path] = temp_name
                # tarfile can stop silently at a malformed header or at the
                # first zero block. Require a real terminator and only zero
                # padding after it; reading to EOF also checks the gzip CRC.
                if stream.last_read != ZERO_BLOCK or stream.read(len(ZERO_BLOCK)) != ZERO_BLOCK:
                    raise FetchError("invalid tar end marker")
                while chunk := stream.read(CHUNK):
                    if chunk.strip(b"\0"):
                        raise FetchError("nonzero data after tar end marker")
        if seen != inventory.keys():
            raise FetchError(f"missing tar member {min(inventory.keys() - seen)!r}")
    except (ValueError, tarfile.TarError, EOFError, OSError, zlib.error, RecursionError) as error:
        raise FetchError(f"invalid shard {name}: {error}") from error
    return staged


@contextmanager
def directory(start, parts, *, create=False):
    """Walk one component at a time without following any symlinks (POSIX)."""
    current = os.dup(start)
    try:
        for part in parts:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                child = os.open(part, flags, dir_fd=current)
            except FileNotFoundError:
                if not create:
                    yield None
                    return
                try:
                    os.mkdir(part, dir_fd=current)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = child
        yield current
    finally:
        os.close(current)


@contextmanager
def destination_root(destination, *, create=False):
    anchor, *parts = destination.parts
    start = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with directory(start, parts, create=create) as root:
            yield root
    finally:
        os.close(start)


def verify_at(parent, name, blob, label):
    try:
        # Check before opening (a FIFO or device is not an input file), and
        # reject a symlink even if it is dangling or points at matching bytes.
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise FetchError(f"{label}: installed path is not a regular file")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise FetchError(f"{label}: installed path is not a regular file")
        if info.st_size != blob.size:
            raise FetchError(f"{label}: installed file size mismatch")
        copy_verified(source, blob, f"installed {label}")
    return True


def verify_installed(root, relative, blob):
    if root is None:
        return False
    *parts, name = relative.split("/")
    with directory(root, parts) as parent:
        return parent is not None and verify_at(parent, name, blob, relative)


@contextmanager
def staging(root):
    name = f".native-stencils-{uuid.uuid4().hex}"
    os.mkdir(name, mode=0o700, dir_fd=root)
    try:
        with directory(root, (name,)) as stage:
            try:
                yield stage
            finally:
                if stage is not None:
                    for filename in os.listdir(stage):
                        os.unlink(filename, dir_fd=stage)
    finally:
        # NFS can briefly report ENOTEMPTY after the last unlink.
        for delay in (0.05, 0.15, 0.45, None):
            try:
                os.rmdir(name, dir_fd=root)
                break
            except OSError as error:
                if error.errno != errno.ENOTEMPTY or delay is None:
                    raise
                time.sleep(delay)


def stage_file(stage, name):
    fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=stage)
    return os.fdopen(fd, "w+b")


def install_file(root, stage, temp_name, relative, blob):
    *parts, name = relative.split("/")
    with directory(root, parts, create=True) as parent:
        try:
            # Atomic publication on the destination filesystem, without
            # replacing any pre-existing file (including a racing writer).
            os.link(temp_name, name, src_dir_fd=stage, dst_dir_fd=parent, follow_symlinks=False)
        except FileExistsError:
            if not verify_at(parent, name, blob, relative):
                raise FetchError(f"{relative}: installed path changed during publication") from None


def install(destination, distribution, case_ids, shard_names, files, *, offline, transport):
    # Fully verify all existing selected files before any writes or requests.
    with destination_root(destination) as root:
        missing = {path: blob for path, blob in files.items() if not verify_installed(root, path, blob)}
    if not missing:
        return
    if offline:
        raise FetchError(f"offline: {len(missing)} missing file(s), including {next(iter(missing))}")

    with destination_root(destination, create=True) as root:
        for name in shard_names:
            inventory = distribution.inventories[name]
            wanted = inventory.keys() & missing.keys()
            if not wanted:
                continue
            with staging(root) as stage:
                with stage_file(stage, "archive") as compressed:
                    download(transport, f"{GITHUB_BASE}/{name}", distribution.shards[name], compressed)
                    compressed.seek(0)
                    staged = verify_shard(compressed, name, inventory, wanted, stage)
                for path, temp_name in staged.items():
                    install_file(root, stage, temp_name, path, missing[path])
        sources = [(NORMALIZATION, f"{GITHUB_BASE}/{NORMALIZATION}")]
        for case_id in case_ids:
            path = reference_path(case_id)
            sources.append((path, f"{NORMALIZATION_BASE}{path}"))
        for path, url in sources:
            if path in missing:
                with staging(root) as stage:
                    with stage_file(stage, "asset") as output:
                        download(transport, url, missing[path], output)
                    install_file(root, stage, "asset", path, missing[path])


def main(argv=None, *, manifest_path=None, splits_dir=None, transport=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--split", help="repository split ID; use the exact case order in its JSON file")
    selection.add_argument("--case-id", action="append", dest="case_ids", help="case ID; repeat to select more cases")
    selection.add_argument("--all", action="store_true", help="select every case in manifest order")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without network access or writes")
    parser.add_argument("--offline", action="store_true", help="verify an existing selection without network access or writes")
    args = parser.parse_args(argv)
    try:
        destination = args.destination.absolute()
        if ".." in destination.parts:
            raise FetchError("destination path must not contain '..' components")
        distribution = load_distribution(manifest_path or MANIFEST_PATH)
        case_ids = select_cases(args, distribution, splits_dir or SPLITS_DIR)
        shard_names = list(dict.fromkeys(distribution.cases[case_id].shard for case_id in case_ids))
        files = {NORMALIZATION: distribution.normalization}
        for case_id in case_ids:
            case = distribution.cases[case_id]
            files.update((f"{case_id}/{name}", blob) for name, blob in case.files.items())
            files[reference_path(case_id)] = case.reference_csv
        stencil_bytes = sum(blob.size for name in shard_names for blob in distribution.inventories[name].values())
        print(json.dumps({
            "destination": str(destination),
            "case_ids": case_ids,
            "shards": shard_names,
            "maximum_download_bytes": (
                sum(distribution.shards[name].size for name in shard_names)
                + distribution.normalization.size
                + sum(distribution.cases[case_id].reference_csv.size for case_id in case_ids)
            ),
            "installed_bytes": sum(blob.size for blob in files.values()),
            "expanded_shard_payload_bytes": stencil_bytes,
        }), flush=True)
        if not args.dry_run:
            install(destination, distribution, case_ids, shard_names, files,
                    offline=args.offline, transport=open_url if transport is None else transport)
            print(f"Verified {len(case_ids)} case(s) in {destination}")
    except (FetchError, OSError) as error:
        parser.exit(1, f"HiLiftAeroML stencil installation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
