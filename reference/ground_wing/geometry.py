"""Native Ground-Wing geometry shared by the support builder and the evaluator.

The same functions build the truth support and evaluate a prediction, so the
truth forces and the predicted forces use identical area vectors, centres and
box selection.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from reference.drivaerml.surface_forces import validate_polygon_topology

# The CFD ground floor is a few 1e-5 m below z = 0 in the native files. The box
# starts 1 mm below z = 0, so that the floor points are inside the box.
TRAINING_BOX_M = ((-2.66, -1.5, -0.001), (7.4571, 1.5, 3.0))
SURFACE_FIELDS = {"MeanPressureCoefficient": 1, "MeanWallShearStress": 3}
VOLUME_FIELDS = {"MeanPressureCoefficient": 1, "DimensionlessMeanVelocity": 3}


class GroundWingGeometryError(ValueError):
    """A native file does not match the Ground-Wing geometry contract."""


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def _numpy(array):
    from vtk.util.numpy_support import vtk_to_numpy

    return vtk_to_numpy(array)


def read_boundary(path: Path):
    """Return (polydata, {field: float64 array}) for the native VTP CellData."""

    import vtk

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    polydata = reader.GetOutput()
    count = polydata.GetNumberOfCells()
    if polydata.GetNumberOfVerts() or polydata.GetNumberOfLines() or polydata.GetNumberOfStrips():
        raise GroundWingGeometryError("the native boundary must contain polygons only")
    fields = {}
    for name, components in SURFACE_FIELDS.items():
        array = polydata.GetCellData().GetArray(name)
        if array is None or array.GetNumberOfTuples() != count or array.GetNumberOfComponents() != components:
            raise GroundWingGeometryError(f"{name} is not {components}-component CellData")
        value = _numpy(array).astype(np.float64)
        fields[name] = value.reshape(count) if components == 1 else value.reshape(count, components)
    return polydata, fields


def face_geometry(points: np.ndarray, connectivity: np.ndarray, offsets: np.ndarray):
    """OpenFOAM face area vectors, areas and centres, as in ``reference.drivaerml.surface_forces``.

    The arithmetic is the same as ``surface_geometry_chunk_validated``, with
    one difference: a polygon whose area is exactly 0 (for example a triangle
    with three collinear Float32 points) is accepted. It gets the area vector
    0 and its vertex mean as the centre, so it has no weight and no force.
    """

    starts = offsets[:-1]
    counts = offsets[1:] - starts
    size = counts.size
    vertex_mean = np.zeros((size, 3), dtype=np.float64)
    for local in range(int(counts.max())):
        mask = counts > local
        vertex_mean[mask] += points[connectivity[starts[mask] + local]]
    vertex_mean /= counts[:, None]
    twice_area = np.zeros((size, 3), dtype=np.float64)
    centre_numerator = np.zeros((size, 3), dtype=np.float64)
    centre_weight = np.zeros(size, dtype=np.float64)
    for local in range(int(counts.max())):
        mask = counts > local
        local_starts = starts[mask]
        point = points[connectivity[local_starts + local]]
        point_next = points[connectivity[local_starts + (local + 1) % counts[mask]]]
        twice_area[mask] += np.cross(point - vertex_mean[mask], point_next - vertex_mean[mask])
        triangle_twice_area = np.linalg.norm(np.cross(point_next - point, vertex_mean[mask] - point), axis=1)
        centre_weight[mask] += triangle_twice_area
        centre_numerator[mask] += triangle_twice_area[:, None] * (point + point_next + vertex_mean[mask])
    oriented = 0.5 * twice_area
    areas = np.linalg.norm(oriented, axis=1)
    if not np.all(np.isfinite(areas)) or np.any(areas < 0.0):
        raise GroundWingGeometryError("a native polygon area is not finite")
    zero = areas == 0.0
    weighted = centre_weight > 0.0
    if np.any(~weighted & ~zero):
        raise GroundWingGeometryError("an OpenFOAM face-centre weight is invalid")
    centres = vertex_mean.copy()
    centres[weighted] = centre_numerator[weighted] / (3.0 * centre_weight[weighted, None])
    centres[counts == 3] = vertex_mean[counts == 3]
    oriented[zero] = 0.0
    if not (np.all(np.isfinite(centres)) and np.all(np.isfinite(oriented))):
        raise GroundWingGeometryError("the calculated face geometry is not finite")
    return oriented, areas, centres


def surface_geometry(polydata) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward area vectors, areas and OpenFOAM face centres in raw cell order."""

    polys = polydata.GetPolys()
    points, connectivity, offsets = validate_polygon_topology(
        _numpy(polydata.GetPoints().GetData()).astype(np.float64),
        _numpy(polys.GetConnectivityArray()).astype(np.int64),
        _numpy(polys.GetOffsetsArray()).astype(np.int64),
    )
    oriented, areas, centres = face_geometry(points, connectivity, offsets)
    # The native polygon order gives area vectors into the wing. Flip them.
    return -oriented, areas, centres


def zero_area_cell_ids(areas: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(areas) == 0.0).astype(np.int64)


def box_mask(points: np.ndarray) -> np.ndarray:
    lo, hi = (np.asarray(v, dtype=np.float64) for v in TRAINING_BOX_M)
    p = np.asarray(points, dtype=np.float64)
    return np.all((p >= lo) & (p <= hi), axis=1)


def unpack_mask(packed: np.ndarray, point_count: int) -> np.ndarray:
    mask = np.unpackbits(np.asarray(packed, np.uint8), bitorder="little", count=point_count).astype(bool)
    if mask.shape != (point_count,):
        raise GroundWingGeometryError("the box mask does not cover every native point")
    return mask


def read_volume(path: Path, *, fields: bool = True):
    """Return (points, {field: array}) for the native VTU PointData."""

    import vtk

    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    for i in range(reader.GetNumberOfPointArrays()):
        name = reader.GetPointArrayName(i)
        reader.SetPointArrayStatus(name, 1 if fields and name in VOLUME_FIELDS else 0)
    for i in range(reader.GetNumberOfCellArrays()):
        reader.SetCellArrayStatus(reader.GetCellArrayName(i), 0)
    reader.Update()
    grid = reader.GetOutput()
    count = grid.GetNumberOfPoints()
    points = _numpy(grid.GetPoints().GetData())
    values = {}
    if fields:
        for name, components in VOLUME_FIELDS.items():
            array = grid.GetPointData().GetArray(name)
            if array is None or array.GetNumberOfTuples() != count or array.GetNumberOfComponents() != components:
                raise GroundWingGeometryError(f"{name} is not {components}-component PointData")
            value = _numpy(array)
            values[name] = value.reshape(count) if components == 1 else value.reshape(count, components)
    return points, values, grid.GetNumberOfCells()
