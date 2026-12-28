"""Per-case Ground-Wing profile locations and their native support.

Chord, sweep, angle of attack and twist change from case to case, so every
profile station is located on the case's own published surface. Nothing is
resampled or interpolated: each scored sample is one native entity.

Surface (``cp_cut``)
    Each station plane ``y = const`` cuts the published ``boundary_*.vtp``
    by exact polygon-edge intersection (``vtkCutter`` drops some non-planar
    native polygons). Every cut segment keeps its raw VTP cell ID, so the
    profile value is the native ``MeanPressureCoefficient`` CellData tuple.
    The segments are chained into one closed section. The coordinate is the
    arc length from the trailing edge (TE), over the upper (pressure) side,
    around the leading edge (LE), and back along the lower (suction) side.

    * LE: the section point with the minimum x, refined by a parabola x(z).
    * TE: the section point with the maximum x. The published TE is blunt, so
      the TE is the midpoint of the vertical TE base.
    * SP (suction peak position): the point on the lower branch with a
      horizontal tangent, from a least-squares parabola z(x) around the
      lowest lower-branch vertex. The truth Cp is never used to place it.

Volume (``ground_gap_velocity`` and ``endplate_wake``)
    Fixed search grids along axis-aligned lines. Each grid point is mapped to
    the native volume cell that contains it, then to the nearest vertex of
    that cell, because the published volume fields are PointData. A grid
    point without a containing cell is unsupported. There is no fallback to
    a nearest cell or a neighbour sample, and no gap is ever bridged.

Containment is deterministic:

* The broad phase is exact. Each line is axis-aligned, so the candidates are
  the cells whose axis-aligned bounds contain the line's two fixed
  coordinates and the target's third coordinate. A k-nearest-centre query is
  not used, because in a graded mesh it can miss the containing cell.
* Fixed VTK cell types use ``vtkGenericCell.EvaluatePosition``.
* ``VTK_POLYHEDRON`` cells use a solid-angle winding number over a fan
  triangulation of each face. ``vtkPolyhedron::IsInside`` is not called,
  because DrivAerML found that its random ray sequence is not reproducible.
* All containing candidates are checked, and the smallest raw cell ID wins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

DEFINITION_ID = "ground-wing-profile-definition-v1"
SCHEMA = "fluidsbench-ground-wing-profile-locations-case-v1"

# Stations: one xz plane every 50 mm, y = -0.95 ... +0.95 m (39 planes).
STATION_SPACING_M = 0.05
STATION_HALF_SPAN_M = 0.95
STATION_Y_M = tuple(round(-STATION_HALF_SPAN_M + STATION_SPACING_M * k, 4) for k in range(39))

# Geometry of the published frame.
ENDPLATE_INNER_Y_M = 0.99  # inner endplate face (about 1.0 m) minus its fillet
ENDPLATE_OUTER_Y_M = 1.015
ENDPLATE_MAX_ABS_NORMAL_Y = 0.9  # a cut cell with |n_y| above this is an endplate face
WAKE_Y_M = 1.0075  # mid-thickness of the endplate
WAKE_LENGTH_M = 6.0
SP_OFFSET_ABOVE_RIDE_HEIGHT_M = 0.057
# Owner decision (checkpoint 1, revised): z_SP = RH + 57 mm is a design rule
# of the centreline section only. Off the centreline the offset depends on the
# geometry (-2.8 ... +3.4 mm over 104 test cases) and is identical at every
# ride height of one geometry.
SP_CHECK_CENTRELINE_M = 0.0001  # |offset| at y = 0
SP_CHECK_SYMMETRY_M = 0.0001  # |z_SP(+y) - z_SP(-y)|
SP_CHECK_COARSE_M = 0.005  # |offset| at every other station, gross errors only
SP_CHECK_RIDE_HEIGHT_CONSISTENCY_M = 0.0001  # z_SP - RH across one geometry (cross-case)
RIDE_HEIGHT_CHECK_TOLERANCE_M = 1.0e-4

# Search grids.
GAP_STEP_M = 0.001
GAP_WALL_CLEARANCE_M = 0.0005  # the last gap sample is at least this far below the wing
WAKE_STEP_M = 0.010

# Numerical tolerances.
TE_BASE_TOLERANCE_M = 5.0e-6  # points within this distance of max x are on the TE base
SP_FIT_HALF_WIDTH_M = 0.005  # half-width in x of the parabolic SP fit
LE_FIT_HALF_HEIGHT_M = 0.002  # half-height in z of the parabolic LE fit
# A target this close to a cell is inside it, for every cell type. Neighbouring
# cells can interpolate a shared non-planar quad face differently (trilinear
# hexahedron against the fan triangulation of a polyhedron), which leaves a
# crack of a few micrometres that belongs to neither cell. 10 micrometres is
# far below the smallest cell size and closes that crack only.
CLOSURE_TOLERANCE_M = 1.0e-5
WINDING_INSIDE = 0.5  # |winding number| at or above this is inside a polyhedron
BOUNDS_TOLERANCE_M = 1.0e-6

VTK_POLYHEDRON = 42

WAKE_HEIGHT_RULES = ("tip_te", "endplate_bottom", "endplate_mid")
DEFAULT_WAKE_HEIGHT_RULE = "tip_te"  # proposal, owner decision at checkpoint 1


class ProfileLocationError(RuntimeError):
    """The published geometry does not satisfy a profile-location invariant."""


def _vtk():
    import vtk  # imported late so the module is importable without VTK

    return vtk


def _numpy(array) -> np.ndarray:
    from vtk.util.numpy_support import vtk_to_numpy

    return vtk_to_numpy(array)


def _round(value: float, digits: int = 9) -> float:
    return float(round(float(value), digits))


def _sha256_json(document: Any) -> str:
    body = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def station_id(y: float) -> str:
    """``y+0.350`` style ID, stable for every case."""

    millimetres = int(round(y * 1000.0))
    sign = "p" if millimetres >= 0 else "m"
    return f"y{sign}{abs(millimetres):04d}"


def ride_height_from_case_id(case_id: str) -> tuple[float, float]:
    """Front and rear ride height in metres from ``run_XXXX_FFRR``."""

    match = re.fullmatch(r"run_(\d{4})_(\d{2})(\d{2})", case_id)
    if not match:
        raise ProfileLocationError(f"{case_id}: not a published Ground-Wing case ID")
    return int(match.group(2)) / 1000.0, int(match.group(3)) / 1000.0


# --------------------------------------------------------------------------
# Surface
# --------------------------------------------------------------------------


@dataclass
class Surface:
    polydata: Any
    cell_count: int
    cp: np.ndarray
    centres: np.ndarray
    normals: np.ndarray  # outward (VTK normals point into the wing and are flipped)
    z_min: float
    points: np.ndarray  # float64 copy of the native point coordinates
    offsets: np.ndarray
    connectivity: np.ndarray


def read_surface(path: Path) -> Surface:
    vtk = _vtk()
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    polydata = reader.GetOutput()
    cell_count = int(polydata.GetNumberOfCells())
    cp_array = polydata.GetCellData().GetArray("MeanPressureCoefficient")
    if cp_array is None or cp_array.GetNumberOfTuples() != cell_count:
        raise ProfileLocationError(f"{path}: MeanPressureCoefficient is not CellData")
    cp = _numpy(cp_array).astype(np.float64)

    if polydata.GetNumberOfVerts() or polydata.GetNumberOfLines() or polydata.GetNumberOfStrips():
        raise ProfileLocationError(f"{path}: the boundary must contain polygons only")
    polys = polydata.GetPolys()
    offsets = _numpy(polys.GetOffsetsArray()).astype(np.int64)
    connectivity = _numpy(polys.GetConnectivityArray()).astype(np.int64)
    if offsets.shape != (cell_count + 1,) or np.any(np.diff(offsets) < 3):
        raise ProfileLocationError(f"{path}: invalid polygon offsets")

    centres_filter = vtk.vtkCellCenters()
    centres_filter.SetInputData(polydata)
    centres_filter.VertexCellsOff()
    centres_filter.Update()
    centres = _numpy(centres_filter.GetOutput().GetPoints().GetData()).astype(np.float64)

    normals_filter = vtk.vtkPolyDataNormals()
    normals_filter.SetInputData(polydata)
    normals_filter.ComputeCellNormalsOn()
    normals_filter.ComputePointNormalsOff()
    normals_filter.SplittingOff()
    normals_filter.ConsistencyOff()
    normals_filter.AutoOrientNormalsOff()
    normals_filter.Update()
    normals = -_numpy(normals_filter.GetOutput().GetCellData().GetNormals()).astype(np.float64)
    if normals.shape[0] != cell_count:
        raise ProfileLocationError(f"{path}: normals do not cover every native cell")

    points = _numpy(polydata.GetPoints().GetData())
    return Surface(
        polydata,
        cell_count,
        cp,
        centres,
        normals,
        float(points[:, 2].min()),
        points.astype(np.float64),
        offsets,
        connectivity,
    )


@dataclass
class Section:
    y: float
    points: np.ndarray  # (n + 1, 3) closed chain, points[0] == points[-1] == TE
    cell_ids: np.ndarray  # (n,) raw VTP cell ID of segment i (points[i] -> points[i + 1])
    arc: np.ndarray  # (n + 1,) arc length at each chain point
    le_index: int  # chain index of the LE vertex (end of the upper branch)
    le: np.ndarray
    te: np.ndarray
    sp: np.ndarray
    sp_vertex_index: int
    te_base: tuple[float, float]  # z of the bottom and the top of the TE base
    max_abs_normal_y: float
    max_abs_centre_y: float


def _cut(surface: Surface, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact intersection of every native polygon with the plane y = const.

    vtkCutter is not used: its polygon triangulation silently drops some
    non-planar native polygons, which opens a gap in the section. Here each
    crossed polygon edge gives one point, keyed by the edge's two raw point
    IDs, so neighbouring cells share bit-identical points. A vertex exactly on
    the plane counts as above it and is keyed by its own point ID. A polygon
    with more than two crossings is paired in order along the cut line.
    """

    points, offsets, connectivity = surface.points, surface.offsets, surface.connectivity
    n_points = points.shape[0]
    sizes = np.diff(offsets)
    successor = np.empty_like(connectivity)
    successor[:-1] = connectivity[1:]
    successor[offsets[1:] - 1] = connectivity[offsets[:-1]]
    above = points[:, 1] >= y
    edges = np.flatnonzero(above[connectivity] != above[successor])
    if edges.size == 0:
        raise ProfileLocationError(f"station y={y}: the plane does not cut the surface")
    cell_of_edge = np.repeat(np.arange(surface.cell_count, dtype=np.int64), sizes)[edges]
    a, b = connectivity[edges], successor[edges]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    on_lo = points[lo, 1] == y
    on_hi = points[hi, 1] == y
    # Keys: vertex on the plane -> -(id + 1); otherwise lo * n + hi.
    keys = np.where(on_lo, -(lo + 1), np.where(on_hi, -(hi + 1), lo * n_points + hi))
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    coords = np.empty((unique_keys.size, 3), dtype=np.float64)
    vertex = unique_keys < 0
    coords[vertex] = points[-unique_keys[vertex] - 1]
    l, h = unique_keys[~vertex] // n_points, unique_keys[~vertex] % n_points
    t = (y - points[l, 1]) / (points[h, 1] - points[l, 1])
    coords[~vertex] = points[l] + t[:, None] * (points[h] - points[l])
    coords[:, 1] = y

    cells, first, count = np.unique(cell_of_edge, return_index=True, return_counts=True)
    if np.any(count % 2):
        raise ProfileLocationError(f"station y={y}: a polygon has an odd number of crossings")
    segments, segment_cells = [], []
    pairs = count == 2
    segments.append(np.column_stack([inverse[first[pairs]], inverse[first[pairs] + 1]]))
    segment_cells.append(cells[pairs])
    for cell, start, k in zip(cells[~pairs], first[~pairs], count[~pairs]):
        ids = inverse[start : start + k]
        q = coords[ids][:, [0, 2]]
        centred = q - q.mean(axis=0)
        direction = np.linalg.svd(centred, full_matrices=False)[2][0]
        order = ids[np.argsort(centred @ direction, kind="stable")]
        segments.append(order.reshape(-1, 2))
        segment_cells.append(np.full(k // 2, cell, dtype=np.int64))
    segments = np.vstack(segments).astype(np.int64)
    segment_cells = np.concatenate(segment_cells).astype(np.int64)
    keep = segments[:, 0] != segments[:, 1]  # a polygon that only touches the plane
    segments, segment_cells = segments[keep], segment_cells[keep]
    order = np.lexsort((segments[:, 0], segment_cells))
    return coords, segments[order], segment_cells[order]


def _chain(points: np.ndarray, segments: np.ndarray, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Order the segments into one closed loop. Return (vertex order, segment order)."""

    degree = np.bincount(segments.ravel(), minlength=points.shape[0])
    if np.any(degree[np.unique(segments)] != 2):
        raise ProfileLocationError(f"station y={y}: the section is not one closed curve")
    incident: list[list[int]] = [[] for _ in range(points.shape[0])]
    for index, (a, b) in enumerate(segments):
        incident[a].append(index)
        incident[b].append(index)
    start = int(segments[0, 0])
    vertices = [start]
    order: list[int] = []
    used = np.zeros(segments.shape[0], dtype=bool)
    current = start
    while True:
        next_segment = next((s for s in incident[current] if not used[s]), None)
        if next_segment is None:
            break
        used[next_segment] = True
        order.append(next_segment)
        a, b = segments[next_segment]
        current = int(b if a == current else a)
        vertices.append(current)
        if current == start:
            break
    if not used.all() or vertices[-1] != start:
        raise ProfileLocationError(
            f"station y={y}: the cut has {int((~used).sum())} segments outside the main loop"
        )
    return np.asarray(vertices, dtype=np.int64), np.asarray(order, dtype=np.int64)


def _parabola_vertex(u: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Least-squares v = a u^2 + b u + c. Return (u*, v*) at dv/du = 0."""

    if u.size < 3:
        raise ProfileLocationError("too few points for a parabolic fit")
    centre = float(u.mean())
    a, b, c = np.polyfit(u - centre, v, 2)
    if not a > 0:
        raise ProfileLocationError("the parabolic fit has no minimum")
    du = -b / (2.0 * a)
    return centre + du, c - b * b / (4.0 * a)


def locate_section(surface: Surface, y: float) -> Section:
    points, segments, cut_cells = _cut(surface, y)
    vertices, order = _chain(points, segments, y)

    used_cells = np.unique(cut_cells)
    max_abs_centre_y = float(np.abs(surface.centres[used_cells, 1]).max())
    max_abs_normal_y = float(np.abs(surface.normals[used_cells, 1]).max())
    if max_abs_centre_y >= ENDPLATE_INNER_Y_M:
        raise ProfileLocationError(f"station y={y}: the cut reaches the endplate or its fillet")
    if max_abs_normal_y > ENDPLATE_MAX_ABS_NORMAL_Y:
        raise ProfileLocationError(f"station y={y}: the cut contains an endplate-like face")

    loop = points[vertices[:-1]]
    loop_cells = cut_cells[order]
    n = loop.shape[0]

    # TE: midpoint of the vertical base at max x.
    x_max = loop[:, 0].max()
    on_base = np.nonzero(loop[:, 0] >= x_max - TE_BASE_TOLERANCE_M)[0]
    z_bottom, z_top = float(loop[on_base, 2].min()), float(loop[on_base, 2].max())
    z_te = 0.5 * (z_bottom + z_top)
    te = np.array([x_max, y, z_te])

    # Split the base segment that contains the TE, or start at the TE vertex.
    rotated_points, rotated_cells = None, None
    for i in range(n):
        p, q = loop[i], loop[(i + 1) % n]
        if p[0] < x_max - TE_BASE_TOLERANCE_M or q[0] < x_max - TE_BASE_TOLERANCE_M:
            continue
        lo, hi = sorted((p[2], q[2]))
        if not lo <= z_te <= hi:
            continue
        # Orient the walk so that it goes up the base first (to the upper side).
        tail = np.vstack([loop[i + 1 :], loop[: i + 1]])
        tail_cells = np.concatenate([loop_cells[i + 1 :], loop_cells[: i + 1]])
        chain = np.vstack([te, tail, te])
        cells = np.concatenate([[loop_cells[i]], tail_cells])
        if q[2] < p[2]:  # walking p -> q goes down, so reverse
            chain = chain[::-1].copy()
            cells = cells[::-1].copy()
        # Drop a zero-length piece where the TE falls on a vertex.
        lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
        keep = lengths > 0.0
        if not keep.all():
            keep_points = np.concatenate([[True], keep])
            chain, cells = chain[keep_points], cells[keep]
            chain[0] = te
            chain[-1] = te
        rotated_points, rotated_cells = chain, cells
        break
    if rotated_points is None:
        raise ProfileLocationError(f"station y={y}: the TE base midpoint is not on the cut")

    chain, cells = rotated_points, rotated_cells
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))])
    if np.any(np.diff(arc) <= 0.0):
        raise ProfileLocationError(f"station y={y}: the section has a zero-length segment")

    # LE: minimum x, refined by a parabola x(z).
    le_index = int(np.argmin(chain[:-1, 0]))
    near_le = np.abs(chain[:-1, 2] - chain[le_index, 2]) <= LE_FIT_HALF_HEIGHT_M
    near_le &= chain[:-1, 0] <= chain[le_index, 0] + 0.002
    near_le[max(le_index - 2, 0) : le_index + 3] = True
    z_le, x_le = _parabola_vertex(chain[:-1][near_le, 2], chain[:-1][near_le, 0])
    le = np.array([x_le, y, z_le])

    # Upper branch first: the mean z from TE to LE must be above the mean z from LE to TE.
    upper_z = chain[: le_index + 1, 2].mean()
    lower_z = chain[le_index:, 2].mean()
    if not upper_z > lower_z:
        raise ProfileLocationError(f"station y={y}: the walk does not start on the upper side")

    # SP: horizontal tangent on the lower branch.
    lower = chain[le_index:]
    sp_local = int(np.argmin(lower[:, 2]))
    sp_vertex_index = le_index + sp_local
    near_sp = np.abs(lower[:, 0] - lower[sp_local, 0]) <= SP_FIT_HALF_WIDTH_M
    near_sp[max(sp_local - 2, 0) : sp_local + 3] = True
    x_sp, z_sp = _parabola_vertex(lower[near_sp, 0], lower[near_sp, 2])
    sp = np.array([x_sp, y, z_sp])

    return Section(
        y=y,
        points=chain,
        cell_ids=cells.astype(np.int64),
        arc=arc,
        le_index=le_index,
        le=le,
        te=te,
        sp=sp,
        sp_vertex_index=sp_vertex_index,
        te_base=(z_bottom, z_top),
        max_abs_normal_y=max_abs_normal_y,
        max_abs_centre_y=max_abs_centre_y,
    )


def lower_surface_z(section: Section, x: float) -> float:
    """The lowest z where the vertical line at x meets the section."""

    p, q = section.points[:-1], section.points[1:]
    crossings = []
    for a, b in zip(p, q):
        lo, hi = sorted((a[0], b[0]))
        if lo <= x <= hi:
            if hi - lo <= 0.0:
                crossings.extend([a[2], b[2]])
            else:
                t = (x - a[0]) / (b[0] - a[0])
                crossings.append(a[2] + t * (b[2] - a[2]))
    if not crossings:
        raise ProfileLocationError(f"station y={section.y}: x={x} is outside the section")
    return float(min(crossings))


def section_record(section: Section, ride_height: float) -> dict[str, Any]:
    chord_vector = section.te - section.le
    chord = float(math.hypot(chord_vector[0], chord_vector[2]))
    # Sign convention of the paper: TE above the LE is a negative angle.
    aoa = -math.degrees(math.atan2(chord_vector[2], chord_vector[0]))
    sp_target = ride_height + SP_OFFSET_ABOVE_RIDE_HEIGHT_M
    x_le, x_te, x_sp = section.le[0], section.te[0], section.sp[0]
    return {
        "station_id": station_id(section.y),
        "y_m": section.y,
        "le_m": [_round(v) for v in section.le],
        "te_m": [_round(v) for v in section.te],
        "sp_m": [_round(v) for v in section.sp],
        "te_base_z_m": [_round(v) for v in section.te_base],
        "chord_m": _round(chord),
        "local_aoa_deg": _round(aoa, 6),
        "sp_x_over_c": _round((x_sp - x_le) / (x_te - x_le), 6),
        "segment_count": int(section.cell_ids.size),
        "unique_cell_count": int(np.unique(section.cell_ids).size),
        "perimeter_m": _round(section.arc[-1]),
        "checks": {
            "sp_z_minus_target_m": _round(section.sp[2] - sp_target),
            "sp_z_within_tolerance": bool(
                abs(section.sp[2] - sp_target)
                <= (SP_CHECK_CENTRELINE_M if abs(section.y) < 1e-9 else SP_CHECK_COARSE_M)
            ),
            "le_before_sp_before_te": bool(x_le < x_sp < x_te),
            "no_endplate_cells": bool(
                section.max_abs_centre_y < ENDPLATE_INNER_Y_M
                and section.max_abs_normal_y <= ENDPLATE_MAX_ABS_NORMAL_Y
            ),
            "max_abs_cell_centre_y_m": _round(section.max_abs_centre_y, 6),
            "max_abs_cell_normal_y": _round(section.max_abs_normal_y, 6),
        },
    }


def cp_cut_series(section: Section, surface: Surface) -> dict[str, Any]:
    midpoints = 0.5 * (section.arc[:-1] + section.arc[1:])
    mid_x = 0.5 * (section.points[:-1, 0] + section.points[1:, 0])
    x_le, x_te = section.le[0], section.te[0]
    values = surface.cp[section.cell_ids]
    finite = np.isfinite(values)
    if not finite.all():
        raise ProfileLocationError(f"station y={section.y}: non-finite truth Cp on the cut")
    n = int(section.cell_ids.size)
    series = {
        "family_id": "cp_cut",
        "station_id": station_id(section.y),
        "quantity_id": "pressure_coefficient",
        "native_association": "CellData",
        "native_field": "MeanPressureCoefficient",
        "coordinate_id": "arc_length_from_te_over_upper_side_m",
        "coordinate_unit": "m",
        "coordinate": [_round(v) for v in midpoints],
        "display_x_over_c": [_round((v - x_le) / (x_te - x_le), 6) for v in mid_x],
        "upper_branch_emitted_index_stop": int(section.le_index),
        "raw_native_cell_id": section.cell_ids.tolist(),
        "segment_endpoints_m": [
            [[_round(v) for v in a], [_round(v) for v in b]]
            for a, b in zip(section.points[:-1], section.points[1:])
        ],
        "segments": [
            {
                "segment_id": "closed_section",
                "emitted_index_start": 0,
                "emitted_index_stop": n,
                "coordinate_start": _round(midpoints[0]),
                "coordinate_stop": _round(midpoints[-1]),
            }
        ],
        "unsupported_samples": [],
        "value": [_round(v, 9) for v in values],
    }
    return _with_identity(series)


def _with_identity(series: dict[str, Any]) -> dict[str, Any]:
    support = {k: v for k, v in series.items() if k != "value"}
    series["support_identity_sha256"] = _sha256_json(support)
    return series


# --------------------------------------------------------------------------
# Volume lines
# --------------------------------------------------------------------------


@dataclass
class Line:
    family_id: str
    station_id: str
    axis: int  # the varying coordinate
    fixed: tuple[float, float, float]  # values of the two fixed axes (the varying one is ignored)
    start: float
    stop: float
    step: float
    coordinate_id: str
    anchor: dict[str, Any] = field(default_factory=dict)

    def targets(self) -> tuple[np.ndarray, np.ndarray]:
        count = int(math.floor((self.stop - self.start) / self.step + 1.0e-9)) + 1
        values = self.start + self.step * np.arange(count, dtype=np.float64)
        points = np.tile(np.asarray(self.fixed, dtype=np.float64), (count, 1))
        points[:, self.axis] = values
        return points, values - self.start


def ground_gap_lines(sections: Sequence[Section]) -> list[Line]:
    lines = []
    for section in sections:
        for anchor, x in (("le", section.le[0]), ("sp", section.sp[0]), ("te", section.te[0])):
            z_wall = section.le[2] if anchor == "le" else lower_surface_z(section, x)
            if anchor == "sp":
                z_wall = min(z_wall, section.sp[2])
            lines.append(
                Line(
                    family_id="ground_gap_velocity",
                    station_id=f"{station_id(section.y)}_{anchor}",
                    axis=2,
                    fixed=(float(x), section.y, 0.0),
                    start=0.0,
                    stop=float(z_wall) - GAP_WALL_CLEARANCE_M,
                    step=GAP_STEP_M,
                    coordinate_id="height_above_ground_m",
                    anchor={"anchor": anchor, "x_m": _round(x), "wall_z_m": _round(z_wall)},
                )
            )
    return lines


def endplate_trailing_edge_x(surface: Surface) -> float:
    outer = np.abs(surface.centres[:, 1]) > ENDPLATE_INNER_Y_M + 0.01
    points = _numpy(surface.polydata.GetPoints().GetData())
    outer_points = np.abs(points[:, 1]) > ENDPLATE_INNER_Y_M + 0.01
    if not outer.any() or not outer_points.any():
        raise ProfileLocationError("the surface has no endplate")
    return float(points[outer_points, 0].max())


def wake_height(rule: str, sections: Sequence[Section], ride_height: float, surface: Surface) -> float:
    if rule == "tip_te":
        tips = [s for s in sections if abs(abs(s.y) - STATION_HALF_SPAN_M) < 1e-9]
        return float(np.mean([s.te[2] for s in tips]))
    points = _numpy(surface.polydata.GetPoints().GetData())
    outer = np.abs(points[:, 1]) > ENDPLATE_INNER_Y_M + 0.01
    if rule == "endplate_bottom":
        return float(points[outer, 2].min()) + 0.005
    if rule == "endplate_mid":
        return float(0.5 * (points[outer, 2].min() + points[outer, 2].max()))
    raise ProfileLocationError(f"unknown wake height rule {rule}")


def endplate_wake_lines(x_start: float, z: float) -> list[Line]:
    return [
        Line(
            family_id="endplate_wake",
            station_id=f"wake_{'p' if sign > 0 else 'm'}",
            axis=0,
            fixed=(0.0, sign * WAKE_Y_M, z),
            start=x_start,
            stop=x_start + WAKE_LENGTH_M,
            step=WAKE_STEP_M,
            coordinate_id="distance_behind_endplate_te_m",
            anchor={"x_start_m": _round(x_start), "y_m": sign * WAKE_Y_M, "z_m": _round(z)},
        )
        for sign in (-1.0, 1.0)
    ]


@dataclass
class Volume:
    grid: Any
    points: np.ndarray
    velocity: np.ndarray
    cp: np.ndarray
    offsets: np.ndarray
    connectivity: np.ndarray
    cell_types: np.ndarray


def read_volume(path: Path) -> Volume:
    vtk = _vtk()
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    wanted = {"DimensionlessMeanVelocity", "MeanPressureCoefficient"}
    for index in range(reader.GetNumberOfPointArrays()):
        name = reader.GetPointArrayName(index)
        reader.SetPointArrayStatus(name, 1 if name in wanted else 0)
    for index in range(reader.GetNumberOfCellArrays()):
        reader.SetCellArrayStatus(reader.GetCellArrayName(index), 0)
    reader.Update()
    grid = reader.GetOutput()
    point_count = grid.GetNumberOfPoints()
    data = grid.GetPointData()
    velocity_array = data.GetArray("DimensionlessMeanVelocity")
    cp_array = data.GetArray("MeanPressureCoefficient")
    if velocity_array is None or velocity_array.GetNumberOfTuples() != point_count:
        raise ProfileLocationError(f"{path}: DimensionlessMeanVelocity is not PointData")
    if cp_array is None or cp_array.GetNumberOfTuples() != point_count:
        raise ProfileLocationError(f"{path}: MeanPressureCoefficient is not PointData")
    cells = grid.GetCells()
    return Volume(
        grid=grid,
        points=_numpy(grid.GetPoints().GetData()),
        velocity=_numpy(velocity_array),
        cp=_numpy(cp_array),
        offsets=_numpy(cells.GetOffsetsArray()).astype(np.int64),
        connectivity=_numpy(cells.GetConnectivityArray()).astype(np.int64),
        cell_types=_numpy(grid.GetCellTypesArray()),
    )


def cell_bounds_in_box(
    volume: Volume, lo: np.ndarray, hi: np.ndarray, chunk: int = 2_000_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw IDs and exact axis-aligned bounds of every cell that meets the box."""

    ids, mins, maxs = [], [], []
    cell_count = volume.offsets.size - 1
    for first in range(0, cell_count, chunk):
        last = min(first + chunk, cell_count)
        start, stop = volume.offsets[first], volume.offsets[last]
        coords = volume.points[volume.connectivity[start:stop]]
        local = volume.offsets[first:last] - start
        cmin = np.minimum.reduceat(coords, local, axis=0)
        cmax = np.maximum.reduceat(coords, local, axis=0)
        meets = np.all((cmax >= lo) & (cmin <= hi), axis=1)
        if meets.any():
            ids.append(np.nonzero(meets)[0] + first)
            mins.append(cmin[meets].astype(np.float64))
            maxs.append(cmax[meets].astype(np.float64))
    if not ids:
        return np.empty(0, np.int64), np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(ids), np.concatenate(mins), np.concatenate(maxs)


def _point_triangles_distance(triangles: np.ndarray, point: np.ndarray) -> float:
    """Minimum Euclidean distance from a point to a set of triangles."""

    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    normal = np.cross(ab, ac)
    area2 = np.einsum("ij,ij->i", normal, normal)
    best = np.inf
    # Projection inside the triangle.
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.einsum("ij,ij->i", np.cross(ap, ac), normal) / area2
        v = np.einsum("ij,ij->i", np.cross(ab, ap), normal) / area2
        plane = np.abs(np.einsum("ij,ij->i", ap, normal)) / np.sqrt(area2)
    inside = (area2 > 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
    if inside.any():
        best = float(plane[inside].min())
    # Distance to the three edges.
    for p0, p1 in ((a, b), (b, c), (c, a)):
        edge = p1 - p0
        length2 = np.einsum("ij,ij->i", edge, edge)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.clip(np.einsum("ij,ij->i", point - p0, edge) / length2, 0.0, 1.0)
        t = np.where(length2 > 0, t, 0.0)
        closest = p0 + t[:, None] * edge
        best = min(best, float(np.sqrt(np.einsum("ij,ij->i", point - closest, point - closest)).min()))
    return best


def _solid_angle_winding(triangles: np.ndarray, point: np.ndarray) -> float:
    """Winding number of a closed triangle surface about a point."""

    a = triangles[:, 0] - point
    b = triangles[:, 1] - point
    c = triangles[:, 2] - point
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", a, c) * lb
        + np.einsum("ij,ij->i", b, c) * la
    )
    return float(2.0 * np.arctan2(numerator, denominator).sum() / (4.0 * math.pi))


class ContainmentKernel:
    """Deterministic point-in-native-cell test without a fallback path."""

    def __init__(self, volume: Volume):
        vtk = _vtk()
        self._vtk = vtk
        self.volume = volume
        self.generic = vtk.vtkGenericCell()
        self._triangles: dict[int, np.ndarray] = {}

    def polyhedron_triangles(self, cell_id: int) -> np.ndarray:
        cached = self._triangles.get(cell_id)
        if cached is not None:
            return cached
        stream = self._vtk.vtkIdList()
        self.volume.grid.GetFaceStream(cell_id, stream)
        values = [stream.GetId(i) for i in range(stream.GetNumberOfIds())]
        face_count, cursor, triangles = values[0], 1, []
        for _ in range(face_count):
            size = values[cursor]
            face = self.volume.points[values[cursor + 1 : cursor + 1 + size]].astype(np.float64)
            cursor += 1 + size
            centre = face.mean(axis=0)
            for i in range(size):
                triangles.append((face[i], face[(i + 1) % size], centre))
        if face_count < 4 or cursor != len(values):
            raise ProfileLocationError(f"native polyhedron {cell_id} is malformed")
        result = np.asarray(triangles, dtype=np.float64)
        self._triangles[cell_id] = result
        return result

    def contains(self, cell_id: int, point: np.ndarray) -> bool:
        if int(self.volume.cell_types[cell_id]) == VTK_POLYHEDRON:
            winding = _solid_angle_winding(self.polyhedron_triangles(cell_id), point)
            if abs(winding) >= WINDING_INSIDE - 1.0e-9:
                return True
            triangles = self.polyhedron_triangles(cell_id)
            return _point_triangles_distance(triangles, point) <= CLOSURE_TOLERANCE_M
        vtk = self._vtk
        self.volume.grid.GetCell(cell_id, self.generic)
        closest = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]
        weights = [0.0] * max(8, self.generic.GetNumberOfPoints())
        sub_id = vtk.reference(0)
        dist2 = vtk.reference(0.0)
        status = self.generic.EvaluatePosition(
            [float(point[0]), float(point[1]), float(point[2])], closest, sub_id, pcoords, dist2, weights
        )
        if status == 1:
            return True
        if status == 0:
            return float(dist2) <= CLOSURE_TOLERANCE_M**2
        return False  # status -1: numerical failure, never treated as containment

    def nearest_vertex(self, cell_id: int, point: np.ndarray) -> tuple[int, float]:
        start, stop = self.volume.offsets[cell_id], self.volume.offsets[cell_id + 1]
        ids = self.volume.connectivity[start:stop]
        distances = np.linalg.norm(self.volume.points[ids].astype(np.float64) - point, axis=1)
        best = np.flatnonzero(distances == distances.min())
        chosen = int(ids[best].min())
        return chosen, float(distances[np.flatnonzero(ids == chosen)[0]])


def resolve_line(
    line: Line,
    kernel: ContainmentKernel,
    cell_ids: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
) -> dict[str, Any]:
    """Map every grid point of the line to a native point, or mark it unsupported."""

    targets, distance = line.targets()
    fixed_axes = [a for a in range(3) if a != line.axis]
    tol = BOUNDS_TOLERANCE_M
    column = np.ones(cell_ids.size, dtype=bool)
    for a in fixed_axes:
        column &= (mins[:, a] - tol <= line.fixed[a]) & (maxs[:, a] + tol >= line.fixed[a])
    column &= (maxs[:, line.axis] + tol >= targets[0, line.axis]) & (
        mins[:, line.axis] - tol <= targets[-1, line.axis]
    )
    col_ids, col_lo, col_hi = cell_ids[column], mins[column, line.axis], maxs[column, line.axis]
    order = np.argsort(col_ids, kind="stable")
    col_ids, col_lo, col_hi = col_ids[order], col_lo[order], col_hi[order]

    sample_cells = np.full(targets.shape[0], -1, dtype=np.int64)
    sample_points = np.full(targets.shape[0], -1, dtype=np.int64)
    snap = np.full(targets.shape[0], np.nan)
    candidates_tested = 0
    for index, target in enumerate(targets):
        t = target[line.axis]
        candidates = col_ids[(col_lo - tol <= t) & (col_hi + tol >= t)]
        for cell_id in candidates:  # ascending, so the first hit is the smallest ID
            candidates_tested += 1
            if kernel.contains(int(cell_id), target):
                sample_cells[index] = int(cell_id)
                sample_points[index], snap[index] = kernel.nearest_vertex(int(cell_id), target)
                break

    # Merge consecutive duplicates inside each supported run, never across a gap.
    coordinate, point_ids, cell_out, sample_start, sample_stop, segments = [], [], [], [], [], []
    unsupported = []
    index = 0
    while index < targets.shape[0]:
        if sample_points[index] < 0:
            unsupported.append(
                {
                    "sample_index": int(index),
                    "coordinate": _round(distance[index]),
                    "reason": "no_containing_native_cell",
                }
            )
            index += 1
            continue
        segment_start = len(point_ids)
        while index < targets.shape[0] and sample_points[index] >= 0:
            run_end = index
            while run_end + 1 < targets.shape[0] and sample_points[run_end + 1] == sample_points[index]:
                run_end += 1
            coordinate.append(_round(distance[index : run_end + 1].mean()))
            point_ids.append(int(sample_points[index]))
            cell_out.append(int(sample_cells[index]))
            sample_start.append(int(index))
            sample_stop.append(int(run_end + 1))
            index = run_end + 1
        segments.append(
            {
                "segment_id": f"supported_{len(segments)}",
                "emitted_index_start": segment_start,
                "emitted_index_stop": len(point_ids),
                "coordinate_start": coordinate[segment_start],
                "coordinate_stop": coordinate[-1],
                "sample_index_start": sample_start[segment_start],
                "sample_index_stop": sample_stop[-1],
            }
        )

    ids = np.asarray(point_ids, dtype=np.int64)
    velocity = (
        np.linalg.norm(kernel.volume.velocity[ids].astype(np.float64), axis=1)
        if ids.size
        else np.empty(0)
    )
    series = {
        "family_id": line.family_id,
        "station_id": line.station_id,
        "quantity_id": "velocity_magnitude_ratio",
        "native_association": "PointData",
        "native_field": "DimensionlessMeanVelocity",
        "coordinate_id": line.coordinate_id,
        "coordinate_unit": "m",
        "line": {
            "axis": "xyz"[line.axis],
            "fixed_m": {"xyz"[a]: _round(line.fixed[a]) for a in fixed_axes},
            "start_m": _round(line.start),
            "stop_m": _round(line.stop),
            "step_m": line.step,
            "grid_sample_count": int(targets.shape[0]),
            **line.anchor,
        },
        "coordinate": coordinate,
        "raw_native_point_id": point_ids,
        "containing_raw_cell_id": cell_out,
        "grid_sample_index_start": sample_start,
        "grid_sample_index_stop": sample_stop,
        "segments": segments,
        "unsupported_samples": unsupported,
        "value": [_round(v) for v in velocity],
    }
    series = _with_identity(series)
    series["diagnostics"] = {
        "candidates_tested": int(candidates_tested),
        "column_cell_count": int(col_ids.size),
        "max_snap_distance_m": _round(np.nanmax(snap)) if np.isfinite(snap).any() else None,
        "unsupported_count": len(unsupported),
    }
    return series


# --------------------------------------------------------------------------
# Case driver
# --------------------------------------------------------------------------


def locate_case(
    case_id: str,
    boundary: Path,
    volume_path: Path | None,
    *,
    ride_height: float | None = None,
    wake_rule: str = DEFAULT_WAKE_HEIGHT_RULE,
    stations: Iterable[float] = STATION_Y_M,
    log=lambda message: None,
) -> dict[str, Any]:
    surface = read_surface(boundary)
    if ride_height is None:
        front, rear = ride_height_from_case_id(case_id)
        if front != rear:
            raise ProfileLocationError(f"{case_id}: front and rear ride heights differ")
        ride_height = front
    if abs(surface.z_min - ride_height) > RIDE_HEIGHT_CHECK_TOLERANCE_M:
        raise ProfileLocationError(
            f"{case_id}: lowest surface point z={surface.z_min:.6f} is not the ride height {ride_height}"
        )
    log(f"{case_id}: surface read, {surface.cell_count} cells")

    sections = [locate_section(surface, y) for y in stations]
    log(f"{case_id}: {len(sections)} sections located")
    centre = min(sections, key=lambda s: abs(s.y))
    reference = {
        "station_id": station_id(centre.y),
        "reference_length_m": _round(math.hypot(*(centre.te - centre.le)[[0, 2]])),
        "moment_reference_point_m": [_round(v) for v in centre.le + 0.25 * (centre.te - centre.le)],
    }

    endplate_te_x = endplate_trailing_edge_x(surface)
    wake_z = wake_height(wake_rule, sections, ride_height, surface)
    lines = ground_gap_lines(sections) + endplate_wake_lines(endplate_te_x, wake_z)

    series = [cp_cut_series(s, surface) for s in sections]
    if volume_path is not None:
        volume = read_volume(volume_path)
        log(f"{case_id}: volume read, {volume.points.shape[0]} points")
        all_targets = np.vstack([line.targets()[0] for line in lines])
        lo = all_targets.min(axis=0) - BOUNDS_TOLERANCE_M
        hi = all_targets.max(axis=0) + BOUNDS_TOLERANCE_M
        cell_ids, mins, maxs = cell_bounds_in_box(volume, lo, hi)
        log(f"{case_id}: {cell_ids.size} candidate cells meet the line box")
        kernel = ContainmentKernel(volume)
        for line in lines:
            series.append(resolve_line(line, kernel, cell_ids, mins, maxs))
        log(f"{case_id}: {len(lines)} volume lines resolved")

    records = [section_record(s, ride_height) for s in sections]
    by_y = {round(s.y, 6): s.sp[2] for s in sections}
    asymmetry = max(
        (abs(z - by_y[-y]) for y, z in by_y.items() if y > 0 and -y in by_y), default=0.0
    )
    summary = {
        "sp_symmetry_max_m": _round(asymmetry),
        "sp_symmetry_pass": bool(asymmetry <= SP_CHECK_SYMMETRY_M),
        "sp_check_pass_count": sum(r["checks"]["sp_z_within_tolerance"] for r in records),
        "sp_z_minus_target_m_range": [
            min(r["checks"]["sp_z_minus_target_m"] for r in records),
            max(r["checks"]["sp_z_minus_target_m"] for r in records),
        ],
        "le_sp_te_order_pass_count": sum(r["checks"]["le_before_sp_before_te"] for r in records),
        "no_endplate_cells_pass_count": sum(r["checks"]["no_endplate_cells"] for r in records),
        "station_count": len(records),
        "volume_resolved": volume_path is not None,
        "unsupported_volume_samples": sum(
            len(s["unsupported_samples"]) for s in series if s["native_association"] == "PointData"
        ),
        "fallback_assignments": 0,  # the kernel has no fallback path
    }
    return {
        "schema": SCHEMA,
        "definition_id": DEFINITION_ID,
        "case_id": case_id,
        "ride_height_m": ride_height,
        "surface_z_min_m": _round(surface.z_min),
        "surface_cell_count": surface.cell_count,
        "wake_height_rule": wake_rule,
        "wake_height_m": _round(wake_z),
        "endplate_te_x_m": _round(endplate_te_x),
        "pitching_moment_reference": reference,
        "stations": records,
        "summary": summary,
        "series": series,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--volume", type=Path)
    parser.add_argument("--ride-height", type=float, help="metres; default from the case ID")
    parser.add_argument("--wake-height-rule", choices=WAKE_HEIGHT_RULES, default=DEFAULT_WAKE_HEIGHT_RULE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:7.1f}s] {message}", flush=True)

    document = locate_case(
        args.case_id,
        args.boundary,
        args.volume,
        ride_height=args.ride_height,
        wake_rule=args.wake_height_rule,
        log=log,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, sort_keys=True, allow_nan=False) + "\n")
    log(f"wrote {args.output}")
    print(json.dumps(document["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
