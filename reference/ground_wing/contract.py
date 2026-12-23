"""Ground-Wing source pin and per-case support, verified before any use.

A case support folder holds ``case-support.json``, ``profile-support.json``,
``boundary_cell_area_<tag>.npy`` and ``volume_box_point_mask_<tag>.npy``. Every
file is checked against the SHA-256 that ``case-support.json`` records, and
``case-support.json`` itself can be checked against an expected SHA-256 from
the support release index.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIRECTORY = ROOT / "benchmark-specs" / "ground-wing"
SPECIFICATION_PATH = SPEC_DIRECTORY / "submission-spec.json"
PIN_PATH = SPEC_DIRECTORY / "proposal" / "native-source-pin.json"
SUPPORT_INDEX_PATH = SPEC_DIRECTORY / "proposal" / "case-support-index.json"
SUPPORT_INDEX_SCHEMA = "fluidsbench-ground-wing-case-support-index-v1"
SUPPORT_FILE_NAMES = ("case-support.json", "profile-support.json", "boundary_cell_area_{tag}.npy", "volume_box_point_mask_{tag}.npy")
DATASET_ID = "ground-wing"
CASE_ID_RE = re.compile(r"run_([0-9]{4})_([0-9]{2})([0-9]{2})\Z")
CASE_SUPPORT_SCHEMA = "fluidsbench-ground-wing-native-case-support-v1"


class GroundWingContractError(ValueError):
    """A Ground-Wing source or support file violates the contract."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def tag(case_id: str) -> str:
    if not CASE_ID_RE.fullmatch(case_id):
        raise GroundWingContractError(f"{case_id!r} is not a Ground-Wing case ID")
    return case_id[4:]


@dataclass(frozen=True)
class NativeFile:
    path: PurePosixPath
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", PurePosixPath(self.path))
        if self.path.is_absolute() or ".." in self.path.parts:
            raise GroundWingContractError(f"unsafe native path {self.path}")

    def resolve(self, dataset_root: Path) -> Path:
        # Accept either the HF layout (<root>/runs/<case>/...) or a flat copy (<root>/<case>/...).
        relative = Path(*self.path.parts)
        for candidate in (dataset_root / relative, dataset_root / Path(*self.path.parts[1:])):
            if candidate.is_file():
                return candidate
        raise GroundWingContractError(f"native file {self.path} is not under {dataset_root}")

    def verify(self, dataset_root: Path, *, full_hash: bool = True) -> Path:
        path = self.resolve(dataset_root)
        size = path.stat().st_size
        if size != self.size_bytes:
            raise GroundWingContractError(f"{self.path}: size {size}, pinned {self.size_bytes}")
        if full_hash and sha256_file(path) != self.sha256:
            raise GroundWingContractError(f"{self.path}: SHA-256 differs from the pin")
        return path


@dataclass(frozen=True)
class SourceCase:
    case_id: str
    boundary: NativeFile
    volume: NativeFile
    published: Mapping[str, Any]


@dataclass(frozen=True)
class SourcePin:
    sha256: str
    repository_id: str
    revision: str
    cases: Mapping[str, SourceCase]

    def case(self, case_id: str) -> SourceCase:
        try:
            return self.cases[case_id]
        except KeyError as error:
            raise GroundWingContractError(f"{case_id} is not in the source pin") from error


def load_source_pin(path: Path = PIN_PATH, *, expected_sha256: str | None = None) -> SourcePin:
    payload = Path(path).read_bytes()
    digest = sha256_bytes(payload)
    if expected_sha256 is not None and digest != expected_sha256:
        raise GroundWingContractError("the source pin SHA-256 differs from the specification")
    document = json.loads(payload)
    if document.get("schema") != "fluidsbench-ground-wing-native-source-pin-v1" or document.get("dataset_id") != DATASET_ID:
        raise GroundWingContractError("not a Ground-Wing source pin")
    cases = {}
    for case_id, entry in document["cases"].items():
        tag(case_id)
        files = entry["files"]
        cases[case_id] = SourceCase(
            case_id,
            NativeFile(**files["boundary"]),
            NativeFile(**files["volume"]),
            entry["published_coefficients_audit_only"],
        )
    return SourcePin(digest, document["repository"]["repo_id"], document["hashed_at_revision"], cases)


def load_specification(path: Path = SPECIFICATION_PATH) -> dict[str, Any]:
    specification = json.loads(Path(path).read_text(encoding="utf-8"))
    if specification.get("dataset_id") != DATASET_ID:
        raise GroundWingContractError("not the Ground-Wing specification")
    return specification


@dataclass(frozen=True)
class CaseSupport:
    case_id: str
    folder: Path
    document: Mapping[str, Any]
    profiles: Mapping[str, Any]
    cell_area: np.ndarray
    box_mask_packed: np.ndarray

    @property
    def surface_count(self) -> int:
        return int(self.document["surface"]["polygon_count"])

    @property
    def point_count(self) -> int:
        return int(self.document["volume"]["point_count"])

    @property
    def box_count(self) -> int:
        return int(self.document["volume"]["box_point_count"])

    @property
    def reference(self) -> Mapping[str, Any]:
        return self.document["reference_values"]

    @property
    def force_truth(self) -> Mapping[str, Any]:
        return self.document["force_truth"]

    def series(self) -> list[Mapping[str, Any]]:
        return list(self.profiles["series"])


def _verified_file(folder: Path, record: Mapping[str, Any], label: str) -> Path:
    name = record["path"]
    if "/" in name or name.startswith("."):
        raise GroundWingContractError(f"{label}: unsafe file name {name!r}")
    path = folder / name
    if not path.is_file():
        raise GroundWingContractError(f"{label}: {path} is missing")
    if path.stat().st_size != record["size_bytes"] or sha256_file(path) != record["sha256"]:
        raise GroundWingContractError(f"{label}: {path.name} differs from case-support.json")
    return path


def load_case_support(support_root: Path, case_id: str, *, expected_sha256: str | None = None) -> CaseSupport:
    folder = Path(support_root) / case_id
    path = folder / "case-support.json"
    if not path.is_file():
        raise GroundWingContractError(f"{case_id}: no support at {folder}")
    payload = path.read_bytes()
    if expected_sha256 is not None and sha256_bytes(payload) != expected_sha256:
        raise GroundWingContractError(f"{case_id}: case-support.json differs from the release index")
    document = json.loads(payload)
    if document.get("schema") != CASE_SUPPORT_SCHEMA or document.get("case_id") != case_id:
        raise GroundWingContractError(f"{case_id}: not a Ground-Wing case support")
    area_path = _verified_file(folder, document["surface"]["area_file"], f"{case_id} area")
    mask_path = _verified_file(folder, document["volume"]["box_mask_file"], f"{case_id} box mask")
    profile_path = _verified_file(folder, document["profiles"]["file"], f"{case_id} profiles")
    cell_area = np.load(area_path, allow_pickle=False)
    mask = np.load(mask_path, allow_pickle=False)
    if cell_area.dtype != np.dtype("<f4") or cell_area.shape != (document["surface"]["polygon_count"],):
        raise GroundWingContractError(f"{case_id}: the area array has the wrong dtype or shape")
    zero_area = np.asarray(document["surface"]["zero_area_cell_ids"], dtype=np.int64)
    if not np.isfinite(cell_area).all() or not np.array_equal(np.flatnonzero(cell_area <= 0), zero_area):
        raise GroundWingContractError(f"{case_id}: an area is not finite and positive, or a zero area is not listed")
    point_count = int(document["volume"]["point_count"])
    if mask.dtype != np.uint8 or mask.shape != ((point_count + 7) // 8,):
        raise GroundWingContractError(f"{case_id}: the box mask has the wrong dtype or shape")
    inside = np.unpackbits(mask, bitorder="little", count=point_count).astype(bool)
    if int(inside.sum()) != document["volume"]["box_point_count"]:
        raise GroundWingContractError(f"{case_id}: the box mask count differs from case-support.json")
    if sha256_bytes(np.flatnonzero(inside).astype("<i8").tobytes()) != document["volume"]["box_point_ids_sha256"]:
        raise GroundWingContractError(f"{case_id}: the box point IDs differ from case-support.json")
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))
    if profiles.get("case_id") != case_id:
        raise GroundWingContractError(f"{case_id}: the profile support is for another case")
    return CaseSupport(case_id, folder, document, profiles, cell_area, mask)


# --------------------------------------------------------------------------
# Support index and the participant source identity
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityCase:
    """One test case as the shared participant workflow sees it."""

    case_id: str
    boundary: NativeFile
    volume: NativeFile
    surface_entity_count: int
    volume_entity_count: int
    support_files: Mapping[str, Mapping[str, Any]]

    @property
    def support_sha256(self) -> str:
        return self.support_files["case-support.json"]["sha256"]


@dataclass(frozen=True)
class SourceIdentity:
    repository_id: str
    repository_revision: str
    support_revision: str | None
    support_path_prefix: str
    cases: Mapping[str, IdentityCase]

    def case(self, case_id: str) -> IdentityCase:
        try:
            return self.cases[case_id]
        except KeyError as error:
            raise GroundWingContractError(f"{case_id} is not a Ground-Wing test case") from error


def load_support_index(path: Path = SUPPORT_INDEX_PATH, *, expected_sha256: str | None = None) -> dict[str, Any]:
    payload = Path(path).read_bytes()
    if expected_sha256 is not None and sha256_bytes(payload) != expected_sha256:
        raise GroundWingContractError("the case-support index SHA-256 differs from the specification")
    document = json.loads(payload)
    if document.get("schema") != SUPPORT_INDEX_SCHEMA or document.get("dataset_id") != DATASET_ID:
        raise GroundWingContractError("not a Ground-Wing case-support index")
    for case_id, entry in document["cases"].items():
        expected = {name.format(tag=tag(case_id)) for name in SUPPORT_FILE_NAMES}
        if set(entry["files"]) != expected:
            raise GroundWingContractError(f"{case_id}: the support index lists the wrong files")
    return document


def load_source_identity(specification_path: Path = SPECIFICATION_PATH) -> SourceIdentity:
    """The source pin and the support index, both bound by the specification."""

    specification = load_specification(specification_path)
    support = specification["scoring_support"]
    release = support["source_release"]
    pin = load_source_pin(
        SPEC_DIRECTORY / release["native_source_pin"]["file"],
        expected_sha256=release["native_source_pin"]["sha256"],
    )
    binding = support["case_support_index"]
    index = load_support_index(SPEC_DIRECTORY / binding["file"], expected_sha256=binding["sha256"])
    if index["source_pin_sha256"] != pin.sha256:
        raise GroundWingContractError("the support index was built from another source pin")
    if set(index["cases"]) != set(pin.cases):
        raise GroundWingContractError("the support index and the source pin list different cases")
    cases = {}
    for case_id, source in pin.cases.items():
        entry = index["cases"][case_id]
        cases[case_id] = IdentityCase(
            case_id,
            source.boundary,
            source.volume,
            int(entry["surface_polygon_count"]),
            int(entry["volume_box_point_count"]),
            entry["files"],
        )
    return SourceIdentity(
        pin.repository_id,
        release["revision"],
        index["support_release"].get("revision"),
        index["support_release"]["path_prefix"],
        cases,
    )
