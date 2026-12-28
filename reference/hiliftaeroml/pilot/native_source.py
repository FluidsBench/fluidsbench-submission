"""Read native VTU scoring fields without writing prepared field or ID arrays."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import ContractError
from .jsonio import sha256_file
from .native_topology import NativeSurfaceTopology, SurfaceTopologyPin
from .native_velocity_sidecar import VolumeVelocityStencil
from .native_vtu_memmap import NativeVTUPointReader, VTUFormatError

_SURFACE_SHEAR = tuple(f"AVG(TAU_WALL({i}))" for i in range(3))


@dataclass(frozen=True)
class NativeVTUSource:
    """Evaluator-owned case/domain input; not part of a participant entry.

    The caller supplies an independently trusted member digest and, for volume,
    the exact sorted raw IDs from the pinned exclusion record (including an empty
    tuple when the record declares no exclusions). None denotes a surface source.
    """

    path: Path
    content_sha256: str
    excluded_raw_ids: tuple[int, ...] | None = None
    size_bytes: int | None = None
    native_point_count: int | None = None
    topology_pin: SurfaceTopologyPin | None = None


class NativePointIDs:
    """Sorted raw IDs in compact scoring order, represented by their gaps."""

    dtype = np.dtype(np.int64)
    ndim = 1

    def __init__(self, raw_count: int, excluded: np.ndarray):
        self.excluded = excluded
        self._gap_ranks = excluded - np.arange(len(excluded), dtype=np.int64)
        self._count = raw_count - len(excluded)

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, key: slice | np.ndarray) -> np.ndarray:
        ranks = (
            np.arange(*key.indices(len(self)), dtype=np.int64) if isinstance(key, slice) else key
        )
        return ranks + np.searchsorted(self._gap_ranks, ranks, side="right")

    def searchsorted(self, raw: np.ndarray) -> np.ndarray:
        # Subtract holes strictly before the query. Like np.searchsorted, an
        # excluded ID maps to its insertion location, not to an exact match.
        return np.minimum(np.maximum(raw, 0) - np.searchsorted(self.excluded, raw), len(self))


class _NormalizedField:
    def __init__(self, ids, arrays, divisor, max_read_points, *, pressure_offset=None):
        self._ids = ids
        self._arrays = arrays
        self._divisor = divisor
        self._offset = pressure_offset
        self._limit = max_read_points
        components = sum(1 if a.ndim == 1 else a.shape[1] for a in arrays)
        self._trailing_shape = () if components == 1 else (components,)
        self.shape = (len(ids), *self._trailing_shape)

    def _read(self, raw: slice | np.ndarray) -> np.ndarray:
        # Preserve the handoff's float32 operations: pressure subtracts the
        # freestream first; each vector component is divided before any profile interpolation.
        if len(self._arrays) == 1:
            values = self._arrays[0][raw]
        else:
            values = np.column_stack([a[raw] for a in self._arrays])
        if self._offset is not None:
            values = values - self._offset
        values = values / self._divisor
        if not np.all(np.isfinite(values)):
            raise ContractError("native VTU has a non-finite required scoring field")
        return values

    def __getitem__(self, key: slice | np.ndarray) -> np.ndarray:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self._ids))
            if step != 1:
                raise ValueError("native scoring fields require a unit-stride slice")
            if stop - start <= self._limit:
                raw = slice(start, stop) if not len(self._ids.excluded) else self._ids[key]
                return self._read(raw)
            output = np.empty((stop - start, *self._trailing_shape), dtype=np.float32)
            for row in range(start, stop, self._limit):
                end = min(row + self._limit, stop)
                output[row - start : end - start] = self[row:end]
            return output
        ranks = np.asarray(key)
        if ranks.dtype.kind not in "iu" or np.any(ranks < 0) or np.any(ranks >= len(self._ids)):
            raise IndexError("native scoring field gather requires valid integer scoring ranks")
        # Loads gather triangle vertices, including repeats and nonmonotonic IDs.
        # Limit each raw VTU access even when the caller's gather spans more points.
        flat = ranks.ravel().astype(np.int64, copy=False)
        output = np.empty((len(flat), *self._trailing_shape), dtype=np.float32)
        for start in range(0, len(flat), self._limit):
            end = min(start + self._limit, len(flat))
            output[start:end] = self._read(self._ids[flat[start:end]])
        return output.reshape((*ranks.shape, *self._trailing_shape))


def _reference_value(reference: dict, key: str, *, positive: bool = False) -> float:
    try:
        value = float(reference[key])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"missing or invalid native normalization scalar: {key}") from exc
    if not math.isfinite(value) or (positive and value <= 0):
        raise ContractError(f"invalid native normalization scalar: {key}")
    return value


class NativeVTUFields:
    """Verified, lazy pressure and vector truth for one scoring domain."""

    def __init__(
        self,
        source: NativeVTUSource,
        domain: str,
        reference: dict,
        *,
        max_read_points: int,
        volume_stencil: VolumeVelocityStencil | None = None,
    ):
        if type(max_read_points) is not int or max_read_points < 1:
            raise ValueError("max_read_points must be a positive integer")
        if domain not in ("surface", "volume"):
            raise ContractError("native VTU domain must be surface or volume")
        if (domain == "volume") != (source.excluded_raw_ids is not None):
            raise ContractError(
                "volume requires a pinned exclusion record; surface cannot exclude IDs"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", source.content_sha256):
            raise ContractError("native VTU requires a pinned member SHA-256")
        if not source.path.is_file():
            raise ContractError("native VTU member is not a regular file")
        if source.size_bytes is not None and source.path.stat().st_size != source.size_bytes:
            raise ContractError("native VTU member size differs from its pin")
        if sha256_file(source.path) != source.content_sha256:
            raise ContractError("native VTU content differs from its pinned member SHA-256")
        if source.topology_pin is not None and domain != "surface":
            raise ContractError("Cp topology is only supported for native surface")
        if volume_stencil is not None and domain != "volume":
            raise ContractError("published velocity stencil requires the volume domain")
        p_name, vector_names = (
            ("PROJ(AVG(P))", _SURFACE_SHEAR) if domain == "surface" else ("avg(P)", ("avg(u)",))
        )
        self.volume_affine_error = None
        try:
            reader = NativeVTUPointReader(source.path)
            count = reader.number_of_points
            if count < 1 or count > np.iinfo(np.int64).max:
                raise ContractError("native VTU has an invalid point count")
            if source.native_point_count is not None and count != source.native_point_count:
                raise ContractError("native VTU raw point count differs from its pin")
            self.topology = (
                NativeSurfaceTopology(reader, source.topology_pin, max_read_rows=max_read_points)
                if source.topology_pin is not None
                else None
            )
            arrays = {}
            for name in (p_name, *vector_names):
                spec = reader.point_data_specs[name]
                components = 3 if name == "avg(u)" else 1
                if spec.dtype != np.dtype("<f4") or spec.components != components:
                    raise ContractError(
                        f"native VTU field must have the pinned float32 layout: {name}"
                    )
                arrays[name] = reader.point_data_memmap(name)
            if volume_stencil is not None:
                self.volume_affine_error = volume_stencil.verify_source(
                    reader, max_read_points=max_read_points
                )
        except (VTUFormatError, KeyError) as exc:
            raise ContractError(f"invalid native VTU layout: {exc}") from exc
        pressure = arrays[p_name]
        excluded = np.empty(0, dtype=np.int64)
        if domain == "volume":
            supplied = source.excluded_raw_ids
            assert supplied is not None
            if any(type(raw) is not int or not 0 <= raw < count for raw in supplied):
                raise ContractError("pinned excluded IDs must be integer raw IDs in bounds")
            excluded = np.asarray(supplied, dtype=np.int64)
            if np.any(excluded[1:] <= excluded[:-1]) or len(excluded) == count:
                raise ContractError(
                    "pinned excluded IDs must be strictly increasing with valid points left"
                )
            for start in range(0, count, max_read_points):
                stop = min(start + max_read_points, count)
                # Both signs of IEEE zero compare equal. A normalized pressure
                # of zero (raw P == p_inf) does not imply an exclusion.
                observed = np.flatnonzero(pressure[start:stop] == np.float32(0)) + start
                lo, hi = np.searchsorted(excluded, (start, stop))
                if not np.array_equal(observed, excluded[lo:hi]):
                    raise ContractError(
                        "raw float32 zero-pressure IDs differ from the pinned exclusions"
                    )
        self.ids = NativePointIDs(count, excluded)
        q_inf = _reference_value(reference, "q_inf", positive=True)
        vector_key = "wall_shear" if domain == "surface" else "velocity"
        self.truths = {
            "pressure": _NormalizedField(
                self.ids,
                (pressure,),
                q_inf,
                max_read_points,
                pressure_offset=_reference_value(reference, "p_inf"),
            ),
            vector_key: _NormalizedField(
                self.ids,
                tuple(arrays[name] for name in vector_names),
                q_inf
                if domain == "surface"
                else _reference_value(reference, "u_inf", positive=True),
                max_read_points,
            ),
        }
