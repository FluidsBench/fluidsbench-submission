# SPDX-License-Identifier: Apache-2.0
"""Lazy reader for native, raw-appended VTK unstructured-grid point arrays.

The HiLiftAeroML native ``.vtu`` files are single-piece VTK XML files whose
arrays live in an uncompressed ``AppendedData`` section.  A normal VTK reader
materializes selected arrays, which is undesirable when one surface contains
well over one hundred million points.  This module parses only the XML
preamble and maps requested coordinate/PointData payloads directly from the
file.

Only the deliberately narrow native format used by the dataset is accepted:

* ``UnstructuredGrid`` with exactly one ``Piece``;
* ``byte_order=\"LittleEndian\"`` and ``header_type=\"UInt64\"``;
* uncompressed ``AppendedData encoding=\"raw\"`` arrays; and
* appended coordinates and PointData arrays.

Rejecting other encodings is intentional.  In particular, compressed VTK
blocks cannot be represented as NumPy memmaps without first decompressing
them.  Cell arrays are not parsed or mapped because native-point inference
does not require them.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np


_VTK_DTYPES: Mapping[str, np.dtype] = {
    "Int8": np.dtype("i1"),
    "UInt8": np.dtype("u1"),
    "Int16": np.dtype("<i2"),
    "UInt16": np.dtype("<u2"),
    "Int32": np.dtype("<i4"),
    "UInt32": np.dtype("<u4"),
    "Int64": np.dtype("<i8"),
    "UInt64": np.dtype("<u8"),
    "Float32": np.dtype("<f4"),
    "Float64": np.dtype("<f8"),
}


class VTUFormatError(ValueError):
    """Raised when a file is not the supported native VTU representation."""


@dataclass(frozen=True)
class AppendedArraySpec:
    """Metadata required to map one raw-appended array."""

    name: str
    section: str
    vtk_type: str
    dtype: np.dtype
    components: int
    tuples: int
    appended_offset: int
    header_offset: int
    payload_offset: int
    expected_nbytes: int

    @property
    def shape(self) -> tuple[int, ...]:
        """NumPy shape, suppressing the trailing dimension for scalars."""

        if self.components == 1:
            return (self.tuples,)
        return (self.tuples, self.components)


@dataclass(frozen=True)
class NativePointBatch:
    """Coordinates and requested PointData for one slice or index gather."""

    coordinates: np.ndarray
    point_data: Mapping[str, np.ndarray]
    selection: slice | np.ndarray


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children_named(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _local_name(child.tag) == name]


def _single_child(element: ET.Element, name: str, context: str) -> ET.Element:
    children = _children_named(element, name)
    if len(children) != 1:
        raise VTUFormatError(
            f"Expected exactly one {name} below {context}, found {len(children)}"
        )
    return children[0]


def _required_nonnegative_int(
    element: ET.Element,
    attribute: str,
    context: str,
) -> int:
    raw = element.get(attribute)
    if raw is None:
        raise VTUFormatError(f"Missing {attribute} on {context}")
    try:
        value = int(raw)
    except ValueError as exc:
        raise VTUFormatError(
            f"Invalid integer {attribute}={raw!r} on {context}"
        ) from exc
    if value < 0:
        raise VTUFormatError(f"Negative {attribute}={value} on {context}")
    return value


def _read_preamble(
    path: Path,
    *,
    maximum_bytes: int,
) -> tuple[ET.Element, int]:
    """Return a synthetic complete XML tree and raw appended-data base.

    Raw appended bytes make the complete VTU invalid input for a conventional
    XML parser.  We therefore stop immediately after the ``_`` sentinel and
    close the two still-open XML elements synthetically.
    """

    if maximum_bytes <= 0:
        raise ValueError("maximum_bytes must be positive")

    marker = b"<AppendedData"
    buffer = bytearray()
    with path.open("rb") as stream:
        while len(buffer) < maximum_bytes:
            chunk = stream.read(min(64 * 1024, maximum_bytes - len(buffer)))
            if not chunk:
                break
            buffer.extend(chunk)
            marker_at = buffer.find(marker)
            if marker_at < 0:
                continue
            tag_end = buffer.find(b">", marker_at + len(marker))
            if tag_end < 0:
                continue
            sentinel_at = tag_end + 1
            while sentinel_at < len(buffer) and buffer[sentinel_at] in b" \t\r\n":
                sentinel_at += 1
            if sentinel_at == len(buffer):
                continue
            if buffer[sentinel_at] != ord("_"):
                found = bytes(buffer[sentinel_at : sentinel_at + 16])
                raise VTUFormatError(
                    "Raw AppendedData must begin with the VTK '_' sentinel; "
                    f"found {found!r}"
                )

            xml_prefix = bytes(buffer[: tag_end + 1])
            try:
                root = ET.fromstring(xml_prefix + b"</AppendedData></VTKFile>")
            except ET.ParseError as exc:
                raise VTUFormatError(f"Invalid VTU XML preamble in {path}: {exc}") from exc
            return root, sentinel_at + 1

    raise VTUFormatError(
        f"Did not find a complete raw AppendedData preamble within the first "
        f"{maximum_bytes:,} bytes of {path}"
    )


def _find_appended_end(path: Path, *, tail_bytes: int = 1024 * 1024) -> int:
    """Locate the real closing AppendedData tag without scanning the payload."""

    size = path.stat().st_size
    amount = min(size, tail_bytes)
    with path.open("rb") as stream:
        stream.seek(size - amount)
        tail = stream.read(amount)
    relative = tail.rfind(b"</AppendedData")
    if relative < 0:
        raise VTUFormatError(
            f"No closing AppendedData tag in the final {amount:,} bytes of {path}"
        )
    return size - amount + relative


class NativeVTUPointReader:
    """Read-only, lazy access to native VTU coordinates and PointData.

    Construction performs no payload reads.  It parses the XML preamble and,
    by default, validates each exposed array using only its 8-byte UInt64
    block header.  :meth:`coordinates_memmap` and :meth:`point_data_memmap`
    return read-only NumPy memmaps; :meth:`read_chunk`, :meth:`gather`, and
    :meth:`iter_chunks` provide convenient inference-oriented access.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        validate_byte_counts: bool = True,
        maximum_preamble_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        root, appended_base = _read_preamble(
            self.path,
            maximum_bytes=maximum_preamble_bytes,
        )
        self._appended_base = appended_base
        self._appended_end = _find_appended_end(self.path)

        if _local_name(root.tag) != "VTKFile":
            raise VTUFormatError(f"Expected VTKFile root, found {_local_name(root.tag)!r}")
        if root.get("type") != "UnstructuredGrid":
            raise VTUFormatError(
                f"Expected VTKFile type='UnstructuredGrid', found {root.get('type')!r}"
            )
        if root.get("byte_order") != "LittleEndian":
            raise VTUFormatError(
                f"Expected byte_order='LittleEndian', found {root.get('byte_order')!r}"
            )
        if root.get("header_type") != "UInt64":
            raise VTUFormatError(
                f"Expected header_type='UInt64', found {root.get('header_type')!r}"
            )
        compressor = root.get("compressor")
        if compressor:
            raise VTUFormatError(
                f"Compressed appended arrays cannot be memmapped (compressor={compressor!r})"
            )

        unstructured = _single_child(root, "UnstructuredGrid", "VTKFile")
        pieces = _children_named(unstructured, "Piece")
        if len(pieces) != 1:
            raise VTUFormatError(
                f"Expected one UnstructuredGrid Piece, found {len(pieces)}"
            )
        piece = pieces[0]
        self.number_of_points = _required_nonnegative_int(
            piece, "NumberOfPoints", "Piece"
        )
        self.number_of_cells = _required_nonnegative_int(
            piece, "NumberOfCells", "Piece"
        )

        appended = _single_child(root, "AppendedData", "VTKFile")
        if appended.get("encoding") != "raw":
            raise VTUFormatError(
                f"Expected AppendedData encoding='raw', found {appended.get('encoding')!r}"
            )

        points = _single_child(piece, "Points", "Piece")
        coordinate_arrays = _children_named(points, "DataArray")
        if len(coordinate_arrays) != 1:
            raise VTUFormatError(
                f"Expected exactly one coordinate DataArray, found {len(coordinate_arrays)}"
            )
        self.coordinate_spec = self._parse_array(
            coordinate_arrays[0],
            name_fallback="coordinates",
            section="Points",
        )
        if self.coordinate_spec.components != 3:
            raise VTUFormatError(
                "Coordinate DataArray must have NumberOfComponents='3', found "
                f"{self.coordinate_spec.components}"
            )

        point_data_sections = _children_named(piece, "PointData")
        if len(point_data_sections) > 1:
            raise VTUFormatError(
                f"Expected at most one PointData section, found {len(point_data_sections)}"
            )
        specs: dict[str, AppendedArraySpec] = {}
        if point_data_sections:
            for element in _children_named(point_data_sections[0], "DataArray"):
                name = element.get("Name")
                if not name:
                    raise VTUFormatError("Every PointData DataArray must have a Name")
                if name in specs:
                    raise VTUFormatError(f"Duplicate PointData array name {name!r}")
                specs[name] = self._parse_array(
                    element,
                    name_fallback=name,
                    section="PointData",
                )
        self.point_data_specs: Mapping[str, AppendedArraySpec] = MappingProxyType(specs)

        # The native Charles-produced HiLift files store the *complete block*
        # size (UInt64 header plus payload) in each UInt64 header.  Other VTK
        # writers store only the payload size.  Detect the convention once
        # from coordinates and require every exposed array to use it.
        coordinate_declared = self._declared_byte_count(self.coordinate_spec)
        if coordinate_declared == self.coordinate_spec.expected_nbytes:
            self.byte_count_convention = "payload"
            self._declared_header_bytes = 0
        elif coordinate_declared == self.coordinate_spec.expected_nbytes + 8:
            self.byte_count_convention = "block"
            self._declared_header_bytes = 8
        else:
            raise VTUFormatError(
                "Byte-count mismatch for Points array "
                f"{self.coordinate_spec.name!r}: header declares "
                f"{coordinate_declared:,}, expected either "
                f"{self.coordinate_spec.expected_nbytes:,} (payload convention) or "
                f"{self.coordinate_spec.expected_nbytes + 8:,} "
                "(HiLift block convention)"
            )

        if validate_byte_counts:
            self.validate_byte_counts()

    @property
    def point_data_names(self) -> tuple[str, ...]:
        """PointData names in file order."""

        return tuple(self.point_data_specs)

    @property
    def appended_data_base(self) -> int:
        """Absolute file offset of the first appended UInt64 block header."""

        return self._appended_base

    def _parse_array(
        self,
        element: ET.Element,
        *,
        name_fallback: str,
        section: str,
    ) -> AppendedArraySpec:
        name = element.get("Name") or name_fallback
        if element.get("format") != "appended":
            raise VTUFormatError(
                f"{section} array {name!r} must have format='appended', "
                f"found {element.get('format')!r}"
            )
        vtk_type = element.get("type")
        if vtk_type not in _VTK_DTYPES:
            raise VTUFormatError(
                f"Unsupported VTK type {vtk_type!r} for {section} array {name!r}"
            )
        dtype = _VTK_DTYPES[vtk_type]
        appended_offset = _required_nonnegative_int(
            element, "offset", f"{section} array {name!r}"
        )
        components_raw = element.get("NumberOfComponents", "1")
        try:
            components = int(components_raw)
        except ValueError as exc:
            raise VTUFormatError(
                f"Invalid NumberOfComponents={components_raw!r} for {name!r}"
            ) from exc
        if components <= 0:
            raise VTUFormatError(
                f"NumberOfComponents must be positive for {name!r}, found {components}"
            )

        expected_nbytes = self.number_of_points * components * dtype.itemsize
        header_offset = self._appended_base + appended_offset
        return AppendedArraySpec(
            name=name,
            section=section,
            vtk_type=vtk_type,
            dtype=dtype,
            components=components,
            tuples=self.number_of_points,
            appended_offset=appended_offset,
            header_offset=header_offset,
            payload_offset=header_offset + 8,
            expected_nbytes=expected_nbytes,
        )

    def _declared_byte_count(self, spec: AppendedArraySpec) -> int:
        if spec.header_offset < self._appended_base:
            raise VTUFormatError(f"Negative effective block offset for {spec.name!r}")
        if spec.header_offset + 8 > self._appended_end:
            raise VTUFormatError(
                f"Block header for {spec.name!r} lies outside AppendedData"
            )
        with self.path.open("rb", buffering=0) as stream:
            stream.seek(spec.header_offset)
            header = stream.read(8)
        if len(header) != 8:
            raise VTUFormatError(
                f"Short UInt64 block header for {spec.name!r}: got {len(header)} bytes"
            )
        return struct.unpack("<Q", header)[0]

    def _validate_spec(self, spec: AppendedArraySpec) -> None:
        declared = self._declared_byte_count(spec)
        expected_declared = spec.expected_nbytes + self._declared_header_bytes
        if declared != expected_declared:
            raise VTUFormatError(
                f"Byte-count mismatch for {spec.section} array {spec.name!r}: "
                f"header declares {declared:,}, expected {expected_declared:,} "
                f"under the {self.byte_count_convention!r} convention for "
                f"shape {spec.shape} and dtype {spec.dtype}"
            )
        payload_end = spec.payload_offset + spec.expected_nbytes
        if payload_end > self._appended_end:
            raise VTUFormatError(
                f"Payload for {spec.name!r} ends at byte {payload_end:,}, beyond "
                f"AppendedData end {self._appended_end:,}"
            )

    def validate_byte_counts(self, names: Sequence[str] | None = None) -> None:
        """Validate UInt64 payload sizes without reading array payloads.

        ``names=None`` checks coordinates and every PointData array.  Passing a
        sequence checks coordinates plus only the named PointData arrays.
        """

        self._validate_spec(self.coordinate_spec)
        selected = self.point_data_names if names is None else self._resolve_names(names)
        for name in selected:
            self._validate_spec(self.point_data_specs[name])

    def _resolve_names(self, names: Sequence[str]) -> tuple[str, ...]:
        resolved = tuple(names)
        missing = [name for name in resolved if name not in self.point_data_specs]
        if missing:
            available = ", ".join(repr(name) for name in self.point_data_names)
            raise KeyError(
                f"Unknown PointData array(s) {missing!r}; available arrays: {available}"
            )
        if len(set(resolved)) != len(resolved):
            raise ValueError("PointData names must not contain duplicates")
        return resolved

    def _memmap(self, spec: AppendedArraySpec) -> np.memmap:
        # Validate again at the point of access when construction opted out of
        # eager header checks, and to catch a file changed after construction.
        self._validate_spec(spec)
        return np.memmap(
            self.path,
            dtype=spec.dtype,
            mode="r",
            offset=spec.payload_offset,
            shape=spec.shape,
            order="C",
        )

    def coordinates_memmap(self) -> np.memmap:
        """Return the read-only ``(NumberOfPoints, 3)`` coordinate memmap."""

        return self._memmap(self.coordinate_spec)

    def point_data_memmap(self, name: str) -> np.memmap:
        """Return a named read-only PointData memmap."""

        try:
            spec = self.point_data_specs[name]
        except KeyError:
            self._resolve_names((name,))
            raise AssertionError("unreachable")
        return self._memmap(spec)

    def read_chunk(
        self,
        start: int,
        stop: int,
        *,
        point_data: Sequence[str] = (),
    ) -> NativePointBatch:
        """Return zero-copy memmap views for the half-open point range."""

        if not isinstance(start, (int, np.integer)) or not isinstance(
            stop, (int, np.integer)
        ):
            raise TypeError("start and stop must be integers")
        start = int(start)
        stop = int(stop)
        if start < 0 or stop < start or stop > self.number_of_points:
            raise IndexError(
                f"Invalid point range [{start}, {stop}) for "
                f"{self.number_of_points:,} points"
            )
        names = self._resolve_names(point_data)
        selection = slice(start, stop)
        coordinates = self.coordinates_memmap()[selection]
        arrays = {
            name: self.point_data_memmap(name)[selection]
            for name in names
        }
        return NativePointBatch(
            coordinates=coordinates,
            point_data=MappingProxyType(arrays),
            selection=selection,
        )

    def gather(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        point_data: Sequence[str] = (),
    ) -> NativePointBatch:
        """Gather arbitrary native point indices into compact NumPy arrays."""

        index_array = np.asarray(indices)
        if index_array.ndim != 1:
            raise ValueError(f"indices must be one-dimensional, got {index_array.shape}")
        if index_array.dtype.kind not in "iu":
            raise TypeError(f"indices must have integer dtype, got {index_array.dtype}")
        index_array = np.asarray(index_array, dtype=np.int64)
        if index_array.size and (
            int(index_array.min()) < 0
            or int(index_array.max()) >= self.number_of_points
        ):
            raise IndexError(
                f"Point indices must be within [0, {self.number_of_points})"
            )
        names = self._resolve_names(point_data)
        coordinates = np.asarray(self.coordinates_memmap()[index_array])
        arrays = {
            name: np.asarray(self.point_data_memmap(name)[index_array])
            for name in names
        }
        return NativePointBatch(
            coordinates=coordinates,
            point_data=MappingProxyType(arrays),
            selection=index_array,
        )

    def iter_chunks(
        self,
        chunk_size: int,
        *,
        point_data: Sequence[str] = (),
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[NativePointBatch]:
        """Yield consecutive native-point chunks without materializing a case."""

        if not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if stop is None:
            stop = self.number_of_points
        # Validate the complete range and names before yielding the first item.
        if start < 0 or stop < start or stop > self.number_of_points:
            raise IndexError(
                f"Invalid point range [{start}, {stop}) for "
                f"{self.number_of_points:,} points"
            )
        names = self._resolve_names(point_data)
        chunk_size = int(chunk_size)
        for chunk_start in range(start, stop, chunk_size):
            yield self.read_chunk(
                chunk_start,
                min(chunk_start + chunk_size, stop),
                point_data=names,
            )


__all__ = [
    "AppendedArraySpec",
    "NativePointBatch",
    "NativeVTUPointReader",
    "VTUFormatError",
]
