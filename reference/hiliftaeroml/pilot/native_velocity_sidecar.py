"""Published volume CSR, bound to exact VTU bytes and evaluator-owned compact rows."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .contracts import ContractError
from .jsonio import sha256_bytes
from ..compact_profiles import (
    VELOCITY_ROW_COUNT,
    VELOCITY_ROWS_PER_STATION,
    VELOCITY_STATIONS,
)
from .native_vtu_memmap import NativeVTUPointReader

_SCHEMA = "hilift_native_volume_velocity_profile_stencil_v1"
_N = VELOCITY_ROW_COUNT
_S = len(VELOCITY_STATIONS)
_LAYOUT = {
    "station_names": ("<U3", (_S,)),
    "station_row_offsets": ("<i8", (_S + 1,)),
    "station_surface_xyz_in": ("<f8", (_S, 3)),
    "station_z_bounds_in": ("<f8", (_S, 2)),
    "requested_xyz_in": ("<f8", (_N, 3)),
    "valid_mask": ("|b1", (_N,)),
    "containing_cell_ids": ("<i8", (_N,)),
    "sub_ids": ("<i4", (_N,)),
    "parametric_coordinates": ("<f8", (_N, 3)),
    "csr_offsets": ("<i8", (_N + 1,)),
    "raw_point_ids": ("<i8", (None,)),
    "interpolation_weights": ("<f8", (None,)),
    "support_raw_point_ids": ("<i8", (None,)),
}
_ARCHIVE_LIMIT = 16 * 1024**2
_AFFINE_ATOL = 2e-7  # Frozen publication tolerance, in full-scale inches.
_WEIGHT_ATOL = 2e-10


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _array_sha256(array):
    digest = hashlib.sha256(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def _line_weights(points, valid, station_offsets):
    """The pinned materializer's trapezoid rule, with no edges across gaps."""
    weights = np.zeros(len(valid), dtype=np.float64)
    for start, stop in zip(station_offsets[:-1], station_offsets[1:], strict=True):
        transitions = np.diff(np.r_[False, valid[start:stop], False].astype(np.int8))
        for a, b in zip(
            np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1), strict=True
        ):
            if b - a < 2:
                continue
            a, b = start + a, start + b
            segment = np.linalg.norm(np.diff(points[a:b], axis=0), axis=1)
            _require(
                np.all(np.isfinite(segment) & (segment > 0)), "degenerate velocity profile segment"
            )
            weights[a], weights[b - 1] = segment[0] / 2, segment[-1] / 2
            weights[a + 1 : b - 1] = 0.5 * (segment[:-1] + segment[1:])
    return weights


@dataclass(frozen=True)
class VolumeGeometryPin:
    geometry_sha256: str
    preamble_sha256: str
    point_count: int
    cell_count: int

    def coordinates(self, reader: NativeVTUPointReader):
        _require(
            (reader.number_of_points, reader.number_of_cells) == (self.point_count, self.cell_count)
            and reader.coordinate_spec.dtype.str == "<f4",
            "native volume geometry counts or coordinate dtype differ from the descriptor",
        )
        with reader.path.open("rb") as stream:
            prefix = stream.read(reader.appended_data_base)
        _require(
            sha256_bytes(prefix) == self.preamble_sha256,
            "native volume preamble differs from its pin",
        )
        return reader.coordinates_memmap()


@dataclass(frozen=True)
class VolumeVelocityPin:
    path: Path
    sha256: str
    descriptor_sha256: str
    geometry: VolumeGeometryPin
    record: dict

    @classmethod
    def bind(
        cls,
        path,
        payload_sha,
        descriptor_sha,
        geometry_sha,
        record,
        *,
        case_id,
        member_sha,
        size,
        count,
    ):
        _require(
            record.get("schema_id") == _SCHEMA
            and record.get("case_id") == case_id
            and record.get("status") == "complete"
            and record.get("artifact_kind")
            == "geometry_only_native_volume_velocity_profile_interpolation_stencil"
            and record.get("array_hash_schema_id") == "dtype-str_shape_c-order_bytes_v1"
            and record.get("npz_file") == f"native_velocity_profile_stencil_{case_id}.npz",
            "volume velocity descriptor schema, status or case differs",
        )
        _require(
            record.get("npz_sha256") == payload_sha,
            "volume velocity descriptor and payload pin disagree",
        )
        _require(
            record.get("source_vtu_sha256") == member_sha
            and record.get("source_vtu_size_bytes") == size
            and record.get("source_number_of_points") == count,
            "volume velocity descriptor and native member pin disagree",
        )
        coordinate, topology = record.get("source_coordinate"), record.get("topology")
        preamble, cells = (
            record.get("source_vtu_preamble_sha256"),
            record.get("source_number_of_cells"),
        )
        _require(
            record.get("source_geometry_sha256") == geometry_sha
            and _is_digest(preamble)
            and type(cells) is int
            and 0 < cells <= np.iinfo(np.int64).max
            and isinstance(coordinate, dict)
            and coordinate.get("dtype") == "<f4"
            and coordinate.get("shape") == [count, 3]
            and _is_digest(coordinate.get("sha256"))
            and isinstance(topology, dict)
            and _is_digest(topology.get("sha256")),
            "volume geometry pins differ from the published descriptor",
        )
        return cls(
            path,
            payload_sha,
            descriptor_sha,
            VolumeGeometryPin(geometry_sha, preamble, count, cells),
            record,
        )

    def _arrays(self):
        try:
            with self.path.open("rb") as stream:
                data = stream.read(_ARCHIVE_LIMIT + 1)
            _require(len(data) <= _ARCHIVE_LIMIT, "volume velocity NPZ exceeds the size limit")
            _require(
                sha256_bytes(data) == self.sha256,
                "volume velocity NPZ differs from its pinned SHA-256",
            )
            with ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                _require(
                    len(entries) == len(_LAYOUT)
                    and set(archive.namelist()) == {f"{k}.npy" for k in _LAYOUT}
                    and sum(item.file_size for item in entries) <= _ARCHIVE_LIMIT,
                    "volume velocity NPZ inventory or expansion size is invalid",
                )
                for entry in entries:
                    with archive.open(entry) as stream:
                        # Published arrays use NPY v1/v2, not object/pickle storage.
                        version = np.lib.format.read_magic(stream)
                        _require(
                            version in {(1, 0), (2, 0)}, "unsupported volume velocity NPY header"
                        )
                        header = (
                            np.lib.format.read_array_header_1_0
                            if version == (1, 0)
                            else np.lib.format.read_array_header_2_0
                        )
                        shape, _, dtype = header(stream)
                        expected_dtype, expected_shape = _LAYOUT[entry.filename[:-4]]
                        n = 1
                        for axis in shape:
                            n *= axis
                        _require(
                            dtype.str == expected_dtype
                            and not dtype.hasobject
                            and (
                                shape == expected_shape
                                or expected_shape == (None,)
                                and len(shape) == 1
                            )
                            and entry.file_size == stream.tell() + n * dtype.itemsize,
                            f"invalid volume velocity array layout: {entry.filename}",
                        )
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in _LAYOUT}
        except ContractError:
            raise
        except (BadZipFile, OSError, ValueError, EOFError, NotImplementedError) as exc:
            raise ContractError("cannot read pinned volume velocity NPZ") from exc
        hashes = self.record.get("array_sha256")
        _require(
            isinstance(hashes, dict)
            and set(hashes) == set(arrays)
            and all(_array_sha256(a) == hashes[k] for k, a in arrays.items()),
            "volume velocity NPZ array digests differ from the descriptor",
        )
        return arrays

    def compose(self, compact, excluded_raw_ids):
        a = self._arrays()
        raw, offsets, weights, valid, ids = (
            a[k]
            for k in (
                "raw_point_ids",
                "csr_offsets",
                "interpolation_weights",
                "valid_mask",
                "support_raw_point_ids",
            )
        )
        station_offsets, points = a["station_row_offsets"], a["requested_xyz_in"]
        _require(
            self.record.get("line_points") == VELOCITY_ROWS_PER_STATION
            and self.record.get("station_names") == list(VELOCITY_STATIONS)
            and np.array_equal(a["station_names"], VELOCITY_STATIONS)
            and np.array_equal(station_offsets, np.arange(_S + 1) * VELOCITY_ROWS_PER_STATION)
            and all(
                np.all(np.isfinite(a[key]))
                for key in ("requested_xyz_in", "station_surface_xyz_in", "station_z_bounds_in")
            ),
            "volume velocity station layout differs from the frozen five stations",
        )
        for key in ("requested_xyz_in", "valid_mask", "station_names", "station_row_offsets"):
            _require(
                np.array_equal(a[key], compact[f"velocity_{key}"]),
                f"volume velocity {key} differs from compact support",
            )
        _require(
            np.array_equal(
                _line_weights(points, valid, station_offsets),
                compact["velocity_line_length_weights_in"],
            ),
            "volume velocity line-length weights differ from compact support",
        )
        counts = {
            name: int(np.count_nonzero(valid[station_offsets[i] : station_offsets[i + 1]]))
            for i, name in enumerate(VELOCITY_STATIONS)
        }
        _require(
            self.record.get("valid_counts_by_station") == counts
            and self.record.get("n_requested_rows") == _N
            and self.record.get("n_valid_rows") == sum(counts.values())
            and self.record.get("n_csr_entries") == len(raw)
            and self.record.get("n_unique_support_points") == len(ids),
            "volume velocity descriptor counts differ from its arrays",
        )
        _require(
            offsets[0] == 0
            and offsets[-1] == len(raw)
            and np.all((offsets >= 0) & (offsets <= len(raw)))
            and np.all(offsets[1:] >= offsets[:-1])
            and np.array_equal(offsets[1:] > offsets[:-1], valid),
            "volume velocity CSR must have nonempty support exactly on valid rows",
        )
        _require(
            np.all((raw >= 0) & (raw < self.geometry.point_count))
            and np.array_equal(ids, np.unique(raw)),
            "volume velocity raw support IDs differ or are outside the native volume",
        )
        _require(
            not np.intersect1d(ids, excluded_raw_ids).size,
            "volume velocity stencil references a raw-mask exclusion",
        )
        cells, sub, param = (
            a[k] for k in ("containing_cell_ids", "sub_ids", "parametric_coordinates")
        )
        _require(
            np.all(cells[~valid] == -1)
            and np.all(sub[~valid] == -1)
            and np.all(np.isnan(param[~valid]))
            and np.all((cells[valid] >= 0) & (cells[valid] < self.geometry.cell_count))
            and np.all(sub[valid] >= 0)
            and np.all(np.isfinite(param[valid])),
            "volume velocity cell IDs or valid/invalid row sentinels differ",
        )
        _require(
            len(weights) == len(raw)
            and np.all(
                np.isfinite(weights) & (weights >= -_WEIGHT_ATOL) & (weights <= 1 + _WEIGHT_ATOL)
            ),
            "volume velocity interpolation weights are outside bounds",
        )
        for row in np.flatnonzero(valid):
            block = slice(offsets[row], offsets[row + 1])
            _require(
                len(np.unique(raw[block])) == len(raw[block])
                and abs(float(np.sum(weights[block])) - 1) <= _WEIGHT_ATOL,
                "volume velocity CSR row has repeated IDs or weights that do not sum to one",
            )
        return VolumeVelocityStencil(
            self.geometry, ids, np.searchsorted(ids, raw), offsets, weights, valid, points, counts
        )


@dataclass(frozen=True)
class VolumeVelocityStencil:
    geometry: VolumeGeometryPin
    raw_ids: np.ndarray
    slots: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    valid: np.ndarray
    requested_xyz: np.ndarray
    valid_counts: dict

    def _interpolate(self, sparse_vectors):
        _require(
            sparse_vectors.shape == (len(self.raw_ids), 3) and np.all(np.isfinite(sparse_vectors)),
            "volume velocity sparse vectors must be finite",
        )
        result = np.full((_N, 3), np.nan, dtype=np.float64)
        for row in np.flatnonzero(self.valid):
            block = slice(self.offsets[row], self.offsets[row + 1])
            result[row] = np.tensordot(
                self.weights[block], sparse_vectors[self.slots[block]], axes=(0, 0)
            )
        return result

    def verify_source(self, reader: NativeVTUPointReader, *, max_read_points: int) -> float:
        """Call only after the provider verifies the complete member SHA-256."""
        coords = self.geometry.coordinates(reader)
        sparse = np.empty((len(self.raw_ids), 3), dtype=np.float64)
        for start in range(0, len(sparse), max_read_points):
            block = slice(start, start + max_read_points)
            sparse[block] = coords[self.raw_ids[block]]
        reproduced = self._interpolate(sparse)
        delta = float(
            np.max(np.abs(reproduced[self.valid] - self.requested_xyz[self.valid]), initial=0.0)
        )
        _require(
            delta <= _AFFINE_ATOL,
            "volume velocity stencil fails source affine coordinate reproduction",
        )
        return delta

    def speed(self, field, ids):
        ranks = ids.searchsorted(self.raw_ids)
        _require(
            not np.any(ranks >= len(ids)) and np.array_equal(ids[ranks], self.raw_ids),
            "volume velocity stencil references excluded or missing raw IDs",
        )
        vector = self._interpolate(np.asarray(field[ranks], dtype=np.float64))
        return np.linalg.norm(vector, axis=1)
