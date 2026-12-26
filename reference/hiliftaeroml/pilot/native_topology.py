"""Verify native surface geometry against the pinned Cp descriptor and stream ordered fans."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .contracts import ContractError
from ..exact_moment_audit import ordered_fan_triangle_ids
from .native_vtu_memmap import (
    NativeVTUPointReader,
    _read_preamble,
    _single_child,
)

_GEOMETRY_TAG = b"hiliftaeroml-native-boundary-geometry-v1\0"
_CP_ALGORITHM = "native-fan-exact-plane-cp-stencil-v2"
_VTK_TRIANGLE, _VTK_POLYGON, _VTK_QUAD = 5, 7, 9
_VTK_SURFACE_TYPES = (_VTK_TRIANGLE, _VTK_POLYGON, _VTK_QUAD)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


@dataclass(frozen=True)
class SurfaceTopologyPin:
    geometry_sha256: str
    point_count: int
    cell_count: int
    connectivity_count: int
    fan_triangle_count: int

    @classmethod
    def from_cp_descriptor(cls, record: dict, case_id: str) -> SurfaceTopologyPin:
        _require(
            record.get("case_id") == case_id
            and record.get("algorithm_id") == _CP_ALGORITHM
            and type(record.get("schema_version")) is int
            and record["schema_version"] == 2
            and record.get("status") == "complete",
            "Cp descriptor schema, status or case differs",
        )
        try:
            source = record["source"]
            digest = source["geometry_sha256"]
            topo = source["topology"]
            counts = tuple(
                topo[name]
                for name in ("n_points", "n_cells", "n_connectivity_values", "n_fan_triangles")
            )
            _require(
                tuple(
                    source[k]
                    for k in (
                        "coordinate_dtype",
                        "connectivity_dtype",
                        "offset_dtype",
                        "cell_type_dtype",
                    )
                )
                == ("<f4", "<i8", "<i8", "|u1"),
                "Cp geometry dtype pins differ from native layout",
            )
        except (KeyError, TypeError) as exc:
            raise ContractError("Cp descriptor is missing required topology pins") from exc
        _require(
            isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)),
            "invalid Cp geometry SHA-256 pin",
        )
        _require(
            all(type(n) is int and 0 < n <= np.iinfo(np.int64).max for n in counts),
            "invalid Cp topology counts",
        )
        _, cells, connectivity, triangles = counts
        _require(
            connectivity >= 3 * cells and triangles == connectivity - 2 * cells,
            "inconsistent Cp topology counts",
        )
        return cls(digest, *counts)


def _array_header(digest, name: str, dtype: np.dtype, shape: tuple[int, ...]) -> None:
    digest.update(name.encode() + b"\0" + dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(shape), separators=(",", ":")).encode() + b"\0")


def _blocks(count: int, limit: int):
    for start in range(0, count, limit):
        yield slice(start, min(start + limit, count))


class NativeSurfaceTopology:
    """Read-only verified Points/Cells maps, with no dense leading-zero offset copy."""

    def __init__(
        self, reader: NativeVTUPointReader, pin: SurfaceTopologyPin, *, max_read_rows: int
    ):
        if type(max_read_rows) is not int or max_read_rows <= 0:
            raise ValueError("max_read_rows must be positive")
        _require(
            (reader.number_of_points, reader.number_of_cells) == (pin.point_count, pin.cell_count),
            "native surface point or cell counts differ from Cp topology pins",
        )
        _require(
            reader.coordinate_spec.dtype == np.dtype("<f4"),
            "native surface coordinates must be Float32",
        )
        root, base = _read_preamble(reader.path, maximum_bytes=16 * 1024 * 1024)
        _require(base == reader.appended_data_base, "native surface preamble changed")
        grid = _single_child(root, "UnstructuredGrid", "VTKFile")
        piece = _single_child(grid, "Piece", "UnstructuredGrid")
        cells = _single_child(piece, "Cells", "Piece")
        layout = {
            "connectivity": (pin.connectivity_count, np.dtype("<i8"), {"Int64"}),
            "offsets": (pin.cell_count, np.dtype("<i8"), {"Int64"}),
            "types": (pin.cell_count, np.dtype("u1"), {"Int8", "UInt8"}),
        }
        entries = {entry.get("Name"): entry for entry in cells}
        _require(
            len(cells) == len(layout) and set(entries) == set(layout),
            "native Cells must contain exactly connectivity, offsets and types",
        )
        spans = [
            (
                spec.header_offset,
                spec.payload_offset + spec.expected_nbytes,
                f"{spec.section}/{spec.name}",
            )
            for spec in (reader.coordinate_spec, *reader.point_data_specs.values())
        ]
        cell_headers = {}
        end = reader._appended_end  # Same raw AppendedData boundary as the bundled reader.
        header_in_count = 8 if reader.byte_count_convention == "block" else 0
        for name, (count, dtype, vtk_types) in layout.items():
            entry = entries[name]
            _require(
                entry.tag.rsplit("}", 1)[-1] == "DataArray"
                and entry.get("format") == "appended"
                and entry.get("type") in vtk_types
                and entry.get("NumberOfComponents", "1") == "1",
                f"invalid native Cells/{name} layout",
            )
            if entry.get("NumberOfTuples") is not None:
                _require(
                    entry.get("NumberOfTuples") == str(count),
                    f"invalid native Cells/{name} tuple count",
                )
            try:
                header = base + int(entry.attrib["offset"])
            except (KeyError, ValueError) as exc:
                raise ContractError(f"invalid native Cells/{name} offset") from exc
            payload_end = header + 8 + count * dtype.itemsize
            _require(
                base <= header and payload_end <= end,
                f"native Cells/{name} span outside AppendedData",
            )
            spans.append((header, payload_end, f"Cells/{name}"))
            cell_headers[name] = header
        spans.sort()
        for (_, prior_end, prior_name), (next_start, _, next_name) in zip(spans, spans[1:]):
            _require(
                prior_end <= next_start,
                f"overlapping native appended spans: {prior_name}, {next_name}",
            )
        with reader.path.open("rb", buffering=0) as stream:
            for name, (count, dtype, _) in layout.items():
                stream.seek(cell_headers[name])
                header_bytes = stream.read(8)
                _require(
                    len(header_bytes) == 8
                    and struct.unpack("<Q", header_bytes)[0]
                    == count * dtype.itemsize + header_in_count,
                    f"native Cells/{name} header byte count differs",
                )
        maps = {
            name: np.memmap(
                reader.path, mode="r", dtype=dtype, offset=cell_headers[name] + 8, shape=(count,)
            )
            for name, (count, dtype, _) in layout.items()
        }
        self._points = reader.coordinates_memmap()
        self._connectivity, self._ends, self._types = (maps[name] for name in layout)
        self._pin = pin
        self._limit = max_read_rows
        self.geometry_sha256 = self._verify()

    def _verify(self) -> str:
        pin = self._pin
        digest = hashlib.sha256(_GEOMETRY_TAG)
        _array_header(digest, "points", self._points.dtype, self._points.shape)
        for block in _blocks(pin.point_count, self._limit):
            rows = self._points[block]
            _require(
                bool(np.all(np.isfinite(rows))),
                "native surface points contain non-finite coordinates",
            )
            digest.update(memoryview(rows).cast("B"))
        _array_header(digest, "connectivity", self._connectivity.dtype, self._connectivity.shape)
        for block in _blocks(pin.connectivity_count, self._limit):
            rows = self._connectivity[block]
            _require(
                not np.any((rows < 0) | (rows >= pin.point_count)),
                "native surface connectivity references an invalid point ID",
            )
            digest.update(memoryview(rows).cast("B"))
        _array_header(digest, "offsets", self._ends.dtype, (pin.cell_count + 1,))
        digest.update(b"\0" * 8)  # Exact leading Int64 zero from the handoff digest recipe.
        previous = 0
        for block in _blocks(pin.cell_count, self._limit):
            ends = self._ends[block]
            _require(
                not np.any((ends < 3) | (ends > pin.connectivity_count)),
                "native surface offsets must be bounded and advance by at least three",
            )
            arities = np.diff(ends, prepend=previous)
            _require(
                not np.any(arities < 3),
                "native surface offsets must be bounded and advance by at least three",
            )
            types = self._types[block]
            _require(
                bool(np.all(np.isin(types, _VTK_SURFACE_TYPES))),
                "unsupported native surface VTK cell type",
            )
            _require(
                not np.any(
                    ((types == _VTK_TRIANGLE) & (arities != 3))
                    | ((types == _VTK_QUAD) & (arities != 4))
                ),
                "native surface VTK cell type differs from its arity",
            )
            previous = int(ends[-1])
            digest.update(memoryview(ends).cast("B"))
        _require(
            previous == pin.connectivity_count,
            "native surface terminal offset differs from connectivity count",
        )
        _array_header(digest, "cell_types", self._types.dtype, self._types.shape)
        for block in _blocks(pin.cell_count, self._limit):
            digest.update(memoryview(self._types[block]).cast("B"))
        observed = digest.hexdigest()
        _require(
            observed == pin.geometry_sha256,
            f"native surface geometry differs from pinned Cp SHA-256: {observed}",
        )
        return observed

    def triangle_batches(self, *, max_cells: int, max_fan_triangles: int) -> Iterator[np.ndarray]:
        """Keep polygon and triangle order; split a large single fan if necessary."""
        if min(max_cells, max_fan_triangles) <= 0:
            raise ValueError("native fan batch limits must be positive")
        max_cells = min(max_cells, self._limit)
        max_fan_triangles = min(max_fan_triangles, self._limit)
        begin, first = 0, 0
        while begin < self._pin.cell_count:
            tails = self._ends[begin : min(begin + max_cells, self._pin.cell_count)]
            fan_counts = (tails - first) - 2 * np.arange(1, len(tails) + 1, dtype=np.int64)
            n = int(np.searchsorted(fan_counts, max_fan_triangles, side="right"))
            if n:
                last = int(tails[n - 1])
                offsets = np.empty(n + 1, dtype=np.int64)
                offsets[0] = 0
                offsets[1:] = tails[:n] - first
                yield ordered_fan_triangle_ids(
                    self._connectivity[first:last], offsets, point_count=self._pin.point_count
                )
                begin, first = begin + n, last
            else:
                last = int(tails[0])
                # Preserve (v0, vj, vj+1) even for a single polygon exceeding the batch ceiling.
                for start in range(first + 1, last - 1, max_fan_triangles):
                    stop = min(start + max_fan_triangles, last - 1)
                    vertices = np.empty(stop - start + 2, dtype=np.int64)
                    vertices[0] = self._connectivity[first]
                    vertices[1:] = self._connectivity[start : stop + 1]
                    yield ordered_fan_triangle_ids(
                        vertices,
                        np.array([0, len(vertices)], dtype=np.int64),
                        point_count=self._pin.point_count,
                    )
                begin, first = begin + 1, last

    def triangle_points(self, triangles: np.ndarray) -> np.ndarray:
        """Gather bounded coordinate blocks while retaining triangle shape."""
        flat = triangles.ravel()
        points = np.empty((len(flat), 3), dtype=self._points.dtype)
        for block in _blocks(len(flat), self._limit):
            points[block] = self._points[flat[block]]
        return points.reshape((*triangles.shape, 3))
