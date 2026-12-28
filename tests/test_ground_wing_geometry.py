"""The evaluator geometry must equal the geometry of the support builder."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
except ModuleNotFoundError as error:
    raise unittest.SkipTest("VTK is required for the Ground-Wing geometry test") from error

from reference.ground_wing import geometry

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_ground_wing_case_support", ROOT / "scripts" / "build_ground_wing_case_support.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _boundary(path: Path) -> None:
    """A closed, non-planar polygon box with triangles, quads and a hexagon."""

    rng = np.random.default_rng(3)
    points = vtk.vtkPoints()
    corners = np.array(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], float
    )
    corners += rng.normal(scale=0.01, size=corners.shape)
    for c in corners:
        points.InsertNextPoint(*c)
    mid = points.InsertNextPoint(0.5, 0.5, 1.02)
    # Cell order goes into the body, as the native Ground-Wing files do.
    faces = [[0, 1, 2, 3], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0], [4, 7, mid], [7, 6, mid], [6, 5, 4, mid]]
    polys = vtk.vtkCellArray()
    for face in faces:
        polys.InsertNextCell(len(face), face)
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(polys)
    n = polydata.GetNumberOfCells()
    cp = numpy_to_vtk(rng.normal(size=n), deep=True)
    cp.SetName("MeanPressureCoefficient")
    shear = numpy_to_vtk(rng.normal(size=(n, 3)), deep=True)
    shear.SetName("MeanWallShearStress")
    polydata.GetCellData().AddArray(cp)
    polydata.GetCellData().AddArray(shear)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(polydata)
    writer.Write()


def _arrays(polydata):
    from vtk.util.numpy_support import vtk_to_numpy

    polys = polydata.GetPolys()
    return (
        vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float64),
        vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64),
        vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64),
    )


class GeometryAgreementTest(unittest.TestCase):
    def test_face_geometry_equals_the_drivaerml_function(self) -> None:
        from reference.drivaerml.surface_forces import surface_geometry_chunk_validated

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boundary_0000_3030.vtp"
            _boundary(path)
            polydata, _ = geometry.read_boundary(path)
        points, connectivity, offsets = _arrays(polydata)
        oriented, areas, centres = geometry.face_geometry(points, connectivity, offsets)
        chunk = surface_geometry_chunk_validated(points, connectivity, offsets, 0, offsets.size - 1)
        np.testing.assert_array_equal(oriented, chunk.oriented_area_vectors_m2)
        np.testing.assert_array_equal(areas, chunk.areas_m2)
        np.testing.assert_array_equal(centres, chunk.centres_m)
        outward, _, _ = geometry.surface_geometry(polydata)
        np.testing.assert_array_equal(outward, -oriented)
        np.testing.assert_allclose(outward.sum(axis=0), 0.0, atol=1e-12)

    def test_zero_area_polygon_has_no_weight_and_no_force(self) -> None:
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0.2), (0, 0, 0.5), (0, 0, 0.7)], float)
        connectivity = np.array([0, 1, 2, 3, 4, 5], np.int64)
        offsets = np.array([0, 3, 6], np.int64)
        oriented, areas, centres = geometry.face_geometry(points, connectivity, offsets)
        self.assertEqual(areas[1], 0.0)
        np.testing.assert_array_equal(oriented[1], 0.0)
        np.testing.assert_allclose(centres[1], points[3:].mean(axis=0))
        np.testing.assert_array_equal(geometry.zero_area_cell_ids(areas), [1])
        self.assertAlmostEqual(areas[0], 0.5)

    def test_builder_uses_the_evaluator_geometry(self) -> None:
        builder = _builder()
        self.assertIs(builder.box_mask, geometry.box_mask)
        self.assertIs(builder.array_sha256, geometry.array_sha256)
        self.assertEqual(builder.TRAINING_BOX_M, geometry.TRAINING_BOX_M)
        self.assertEqual(geometry.TRAINING_BOX_M[0][2], -0.001)

    def test_forces_equal_the_builder(self) -> None:
        builder = _builder()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boundary_0000_3030.vtp"
            _boundary(path)
            polydata, fields = geometry.read_boundary(path)
        arrays = geometry.surface_geometry(polydata)
        from reference.ground_wing import metrics

        point, length = np.array([0.25, 0.0, 0.1]), 0.8
        truth = builder.integrate_forces(
            *arrays, fields["MeanPressureCoefficient"], fields["MeanWallShearStress"], point, length
        )
        mine = metrics.surface_forces(
            fields["MeanPressureCoefficient"], fields["MeanWallShearStress"], *arrays, point, length
        )
        for key in ("cd", "cl", "c_pitch"):
            self.assertAlmostEqual(mine[key], truth[key], delta=1e-12)

    def test_box_mask_round_trip(self) -> None:
        lo, hi = np.array(geometry.TRAINING_BOX_M)
        rng = np.random.default_rng(5)
        points = rng.uniform(lo - 1.0, hi + 1.0, size=(20000, 3)).astype(np.float32)
        points[:3] = [(0, 0, -1.6e-5), (0, 0, -0.002), (0, 0, 3.0)]
        mask = geometry.box_mask(points)
        self.assertEqual(mask[:3].tolist(), [True, False, True])
        packed = np.packbits(mask, bitorder="little")
        np.testing.assert_array_equal(geometry.unpack_mask(packed, len(points)), mask)


if __name__ == "__main__":
    unittest.main()
