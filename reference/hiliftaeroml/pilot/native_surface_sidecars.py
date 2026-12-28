"""Read evaluator-pinned published surface weights and compose the native Cp stencil."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .contracts import ContractError
from .jsonio import sha256_bytes
from ..compact_profiles import CompactProfileError, _validate_cp_native_support

_CP_ARCHIVE_LIMIT = 64 * 1024**2
_CP_EXPANDED_LIMIT = 256 * 1024**2
_CP_COMPOSED_COEFFICIENT_LIMIT = 4_000_000
_CP_CODES = ("row", "graph_component", "component", "plane_piece", "side", "topology_patch")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ContractError("unsupported published NPY header version")


@dataclass(frozen=True)
class DualAreaPin:
    path: Path
    sha256: str
    point_count: int
    zero_count: int

    def load(self, *, max_read_rows: int) -> np.memmap:
        """Hash and map the same file read-only; validate values in bounded slices."""
        if type(max_read_rows) is not int or max_read_rows < 1:
            raise ValueError("dual-area read limit must be positive")
        try:
            with self.path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                _require(digest == self.sha256, "dual-area payload differs from its pinned SHA-256")
                stream.seek(0)
                shape, _, dtype = _npy_header(stream)
                _require(
                    shape == (self.point_count,) and dtype.str == "<f4",
                    "dual area must be a Float32 weight for each native surface point",
                )
                offset = stream.tell()
                _require(
                    stream.seek(0, 2) == offset + self.point_count * dtype.itemsize,
                    "dual-area NPY byte length differs from its header",
                )
                weights = np.memmap(stream, mode="r", dtype=dtype, offset=offset, shape=shape)
        except ContractError:
            raise
        except (OSError, ValueError, EOFError) as exc:
            raise ContractError("cannot read pinned dual-area NPY") from exc
        zeros = 0
        for start in range(0, self.point_count, max_read_rows):
            block = weights[start : start + max_read_rows]
            _require(
                np.all(np.isfinite(block) & (block >= 0)),
                "dual areas must be finite and nonnegative",
            )
            zeros += int(np.count_nonzero(block == 0))
        _require(zeros == self.zero_count, "dual-area zero-weight point count differs from its pin")
        return weights


@dataclass(frozen=True)
class CpPayloadPin:
    path: Path
    sha256: str
    point_count: int
    payload: dict
    descriptor_sha256: str

    def load(self) -> dict[str, np.ndarray]:
        """Authenticate the exact NPZ bytes before opening the bounded sparse arrays."""
        size = self.payload.get("byte_size")
        specs = self.payload.get("arrays")
        _require(
            type(size) is int and 0 < size <= _CP_ARCHIVE_LIMIT and isinstance(specs, dict),
            "invalid Cp descriptor payload size or array inventory",
        )
        try:
            with self.path.open("rb") as stream:
                data = stream.read(size + 1)
            _require(len(data) == size, "Cp payload byte size differs from its descriptor")
            _require(
                sha256_bytes(data) == self.sha256, "Cp payload differs from its pinned SHA-256"
            )
            with ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                _require(
                    len(entries) == len(specs)
                    and set(archive.namelist()) == {f"{name}.npy" for name in specs}
                    and sum(entry.file_size for entry in entries) <= _CP_EXPANDED_LIMIT,
                    "Cp NPZ entries differ from its descriptor or exceed the expansion limit",
                )
                for entry in entries:
                    name = entry.filename[:-4]
                    spec = specs[name]
                    with archive.open(entry) as stream:
                        shape, _, dtype = _npy_header(stream)
                        _require(
                            isinstance(spec, dict)
                            and spec.get("shape") == list(shape)
                            and spec.get("dtype") == dtype.str
                            and dtype.kind in "bifu"
                            and not dtype.hasobject
                            and entry.file_size
                            == stream.tell() + math.prod(shape) * dtype.itemsize,
                            f"Cp NPZ array layout differs from its descriptor: {name}",
                        )
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                return {name: archive[name] for name in specs}
        except ContractError:
            raise
        except (OSError, ValueError, EOFError, BadZipFile, NotImplementedError) as exc:
            raise ContractError("cannot read pinned Cp NPZ") from exc

    def compose(self, compact: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        native = self.load()
        for offsets_name, rows_name in (
            ("branch_vertex_offsets", "branch_vertex_ids"),
            ("branch_segment_offsets", "segment_lengths_in"),
        ):
            index, rows = native.get(offsets_name), native.get(rows_name)
            _require(
                index is not None
                and rows is not None
                and rows.ndim == 1
                and index.ndim == 1
                and index.dtype.str == "<i8"
                and np.all((index >= 0) & (index <= len(rows))),
                f"published Cp {offsets_name} is outside its array bounds",
            )
        try:
            xyz, branch_offsets, branch_ids, _, _, closed, *_ = _validate_cp_native_support(native)
        except CompactProfileError as exc:
            raise ContractError(f"invalid published Cp branch support: {exc}") from exc
        if (
            not {"cut_support_offsets", "cut_support_node_ids", "cut_support_weights"}
            <= native.keys()
        ):
            raise ContractError("Cp NPZ is missing native point interpolation arrays")
        offsets, raw, weights = (
            native[k]
            for k in ("cut_support_offsets", "cut_support_node_ids", "cut_support_weights")
        )
        _require(
            raw.dtype.str == "<i8"
            and raw.ndim == 1
            and np.all((raw >= 0) & (raw < self.point_count)),
            "Cp stencil references invalid native point IDs",
        )
        _require(
            offsets.dtype.str == "<i8"
            and offsets.shape == (len(xyz) + 1,)
            and offsets[0] == 0
            and offsets[-1] == len(raw)
            and np.all(offsets[1:] > offsets[:-1]),
            "Cp native point interpolation offsets are invalid",
        )
        _require(
            weights.dtype.str == "<f8"
            and weights.shape == raw.shape
            and np.all(np.isfinite(weights) & (weights >= 0))
            and np.allclose(np.add.reduceat(weights, offsets[:-1]), 1.0, rtol=0, atol=1e-10),
            "Cp native point interpolation weights must be finite, nonnegative, and sum to one",
        )
        sources = compact["cp_source_branch_index"]
        _require(
            np.all((sources >= 0) & (sources < len(closed))),
            "compact support references an absent Cp branch",
        )
        _require(
            all(
                np.array_equal(
                    native[f"branch_{code}_code"][sources], compact[f"cp_branch_{code}_code"]
                )
                for code in _CP_CODES
            ),
            "compact support and native Cp branch codes differ",
        )
        compact_offsets = compact["cp_branch_point_offsets"]
        ids_out, weights_out, offsets_out = [], [], [0]
        for branch, source in enumerate(sources):
            vertices = branch_ids[branch_offsets[source] : branch_offsets[source + 1]]
            if closed[source]:
                vertices = np.concatenate((vertices, vertices[:1]))
            coordinates = xyz[vertices]
            arc = np.concatenate(
                ([0.0], np.cumsum(np.linalg.norm(np.diff(coordinates, axis=0), axis=1)))
            )
            start, end = compact_offsets[branch : branch + 2]
            target = compact["cp_arc_length_in"][start:end]
            _require(
                np.all(np.diff(arc) > 0)
                and np.isclose(arc[-1], target[-1], rtol=1e-12, atol=1e-12),
                "compact support and native Cp branch lengths differ",
            )
            expected_xyz = np.column_stack([np.interp(target, arc, axis) for axis in coordinates.T])
            _require(
                np.allclose(expected_xyz, compact["cp_xyz_in"][start:end], rtol=1e-13, atol=1e-13),
                "compact support and native Cp plotting coordinates differ",
            )
            # Same order and arithmetic as the bundled prepared control. Do not
            # coalesce repeated IDs or drop zero coefficients before summation.
            upper = np.clip(np.searchsorted(arc, target, side="right"), 1, len(arc) - 1)
            fraction = np.clip((target - arc[upper - 1]) / (arc[upper] - arc[upper - 1]), 0.0, 1.0)
            for lo, hi, w in zip(vertices[upper - 1], vertices[upper], fraction, strict=True):
                left, right = (
                    slice(offsets[lo], offsets[lo + 1]),
                    slice(offsets[hi], offsets[hi + 1]),
                )
                end_offset = offsets_out[-1] + left.stop - left.start + right.stop - right.start
                _require(
                    end_offset <= _CP_COMPOSED_COEFFICIENT_LIMIT,
                    "composed Cp stencil exceeds the coefficient limit",
                )
                ids_out.append(np.r_[raw[left], raw[right]])
                weights_out.append(np.r_[weights[left] * (1 - w), weights[right] * w])
                offsets_out.append(end_offset)
        return (
            np.concatenate(ids_out),
            np.concatenate(weights_out),
            np.array(offsets_out, dtype="<i8"),
        )
