from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
except ModuleNotFoundError as error:
    raise unittest.SkipTest("VTK is required for Ground-Wing profile-location fixtures") from error

from reference.ground_wing import profile_locations as pl


def _hex_column(z_ranges, polyhedron_index=None):
    """Unit-square hexahedra stacked in z. One cell can be a VTK_POLYHEDRON."""

    points = vtk.vtkPoints()
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    for index, (z0, z1) in enumerate(z_ranges):
        corners = [
            (0, 0, z0), (1, 0, z0), (1, 1, z0), (0, 1, z0),
            (0, 0, z1), (1, 0, z1), (1, 1, z1), (0, 1, z1),
        ]
        ids = [points.InsertNextPoint(*c) for c in corners]
        if index == polyhedron_index:
            faces = [
                [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
            ]
            stream = vtk.vtkIdList()
            stream.InsertNextId(len(faces))
            for face in faces:
                stream.InsertNextId(len(face))
                for local in face:
                    stream.InsertNextId(ids[local])
            grid.InsertNextCell(pl.VTK_POLYHEDRON, stream)
        else:
            id_list = vtk.vtkIdList()
            for i in ids:
                id_list.InsertNextId(i)
            grid.InsertNextCell(vtk.VTK_HEXAHEDRON, id_list)
    count = grid.GetNumberOfPoints()
    coordinates = np.array([grid.GetPoint(i) for i in range(count)])
    velocity = np.zeros((count, 3))
    velocity[:, 0] = coordinates[:, 2]  # |U| equals the height of the vertex
    array = numpy_to_vtk(velocity, deep=True)
    array.SetName("DimensionlessMeanVelocity")
    grid.GetPointData().AddArray(array)
    cp = numpy_to_vtk(np.zeros(count), deep=True)
    cp.SetName("MeanPressureCoefficient")
    grid.GetPointData().AddArray(cp)
    cells = grid.GetCells()
    from vtk.util.numpy_support import vtk_to_numpy

    return pl.Volume(
        grid=grid,
        points=vtk_to_numpy(grid.GetPoints().GetData()),
        velocity=velocity,
        cp=np.zeros(count),
        offsets=vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64),
        connectivity=vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64),
        cell_types=vtk_to_numpy(grid.GetCellTypesArray()),
    )


def _resolve(volume, line):
    targets, _ = line.targets()
    ids, mins, maxs = pl.cell_bounds_in_box(volume, targets.min(0) - 1e-6, targets.max(0) + 1e-6)
    return pl.resolve_line(line, pl.ContainmentKernel(volume), ids, mins, maxs)


def _vertical_line(start, stop, step, x=0.5, y=0.5):
    return pl.Line(
        family_id="ground_gap_velocity",
        station_id="test",
        axis=2,
        fixed=(x, y, 0.0),
        start=start,
        stop=stop,
        step=step,
        coordinate_id="height_above_ground_m",
    )


class VolumeResolutionTests(unittest.TestCase):
    def test_gap_is_unsupported_and_never_bridged(self):
        # Cells cover z in [0, 2] and [3, 4]. The gap (2, 3) has no cell.
        volume = _hex_column([(0, 1), (1, 2), (3, 4)])
        series = _resolve(volume, _vertical_line(0.0, 4.0, 0.25))
        gap = [s["coordinate"] for s in series["unsupported_samples"]]
        self.assertEqual(gap, [2.25, 2.5, 2.75])
        self.assertTrue(all(s["reason"] == "no_containing_native_cell" for s in series["unsupported_samples"]))
        self.assertEqual(len(series["segments"]), 2)
        first, second = series["segments"]
        self.assertLessEqual(first["coordinate_stop"], 2.0)
        self.assertGreaterEqual(second["coordinate_start"], 3.0)
        # A segment never spans an unsupported sample.
        for segment in series["segments"]:
            self.assertFalse(
                any(
                    segment["sample_index_start"] <= s["sample_index"] < segment["sample_index_stop"]
                    for s in series["unsupported_samples"]
                )
            )

    def test_no_fallback_to_a_nearby_cell(self):
        # The target is 1 mm outside the only cell. A nearest-centre fallback
        # would assign cell 0. The kernel must report no support.
        volume = _hex_column([(0, 1)])
        kernel = pl.ContainmentKernel(volume)
        self.assertFalse(kernel.contains(0, np.array([0.5, 0.5, 1.001])))
        series = _resolve(volume, _vertical_line(1.001, 1.001, 0.001))
        self.assertEqual(series["raw_native_point_id"], [])
        self.assertEqual(len(series["unsupported_samples"]), 1)
        self.assertEqual(series["segments"], [])

    def test_closure_tolerance_is_ten_micrometres_for_every_cell_type(self):
        for polyhedron_index in (None, 0):
            volume = _hex_column([(0, 1)], polyhedron_index=polyhedron_index)
            kernel = pl.ContainmentKernel(volume)
            self.assertTrue(kernel.contains(0, np.array([0.5, 0.5, 1.0 + 5e-6])))
            self.assertFalse(kernel.contains(0, np.array([0.5, 0.5, 1.0 + 2e-5])))

    def test_shared_face_takes_the_smallest_cell_id(self):
        volume = _hex_column([(0, 1), (1, 2)])
        series = _resolve(volume, _vertical_line(1.0, 1.0, 0.001))
        self.assertEqual(series["containing_raw_cell_id"], [0])

    def test_consecutive_duplicates_merge_to_one_native_point(self):
        volume = _hex_column([(0, 1)])
        series = _resolve(volume, _vertical_line(0.0, 1.0, 0.1))
        ids = series["raw_native_point_id"]
        self.assertTrue(all(a != b for a, b in zip(ids, ids[1:])))
        self.assertEqual(series["value"], [0.0, 1.0])
        self.assertTrue(np.all(np.diff(series["coordinate"]) > 0))

    def test_polyhedron_winding_is_deterministic(self):
        volume = _hex_column([(0, 1), (1, 2)], polyhedron_index=1)
        kernel = pl.ContainmentKernel(volume)
        self.assertTrue(kernel.contains(1, np.array([0.5, 0.5, 1.5])))
        self.assertFalse(kernel.contains(1, np.array([0.5, 0.5, 2.1])))
        self.assertFalse(kernel.contains(1, np.array([0.5, 0.5, 0.5])))
        self.assertTrue(kernel.contains(1, np.array([0.5, 0.5, 2.0])))  # on a face
        series = _resolve(volume, _vertical_line(0.0, 2.0, 0.25))
        self.assertEqual(series["unsupported_samples"], [])
        repeat = _resolve(volume, _vertical_line(0.0, 2.0, 0.25))
        self.assertEqual(series["support_identity_sha256"], repeat["support_identity_sha256"])


def _synthetic_wing(n_chord=200):
    """A blunt-TE section extruded over y in [-0.96, 0.96].

    Upper: z = 0.1 + 0.001 x + 0.06 sqrt(x)(1 - x)
    Lower: z = 0.1 - 0.08 sqrt(x)(1 - x), lowest point at x = 1/3.
    """

    x = 0.5 * (1 - np.cos(np.linspace(0.0, math.pi, n_chord)))
    shape = np.sqrt(x) * (1 - x)
    upper = np.column_stack([x, 0.1 + 0.001 * x + 0.06 * shape])
    lower = np.column_stack([x, 0.1 - 0.08 * shape])
    # Closed loop: TE bottom -> lower to LE -> upper to TE top -> base back down.
    loop = np.vstack([lower[::-1], upper[1:]])
    span = np.array([-0.96, 0.96])
    points = vtk.vtkPoints()
    for y in span:
        for px, pz in loop:
            points.InsertNextPoint(px, y, pz)
    n = loop.shape[0]
    polys = vtk.vtkCellArray()
    for i in range(n):
        j = (i + 1) % n
        polys.InsertNextCell(4, [i, j, n + j, n + i])
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(polys)
    cp = numpy_to_vtk(np.arange(n, dtype=np.float64), deep=True)
    cp.SetName("MeanPressureCoefficient")
    polydata.GetCellData().AddArray(cp)
    return polydata


def _surface_from(points, polygons):
    import tempfile
    from pathlib import Path

    vtk_points = vtk.vtkPoints()
    for p in points:
        vtk_points.InsertNextPoint(*p)
    cells = vtk.vtkCellArray()
    for polygon in polygons:
        cells.InsertNextCell(len(polygon), polygon)
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_points)
    polydata.SetPolys(cells)
    cp = numpy_to_vtk(np.arange(len(polygons), dtype=np.float64), deep=True)
    cp.SetName("MeanPressureCoefficient")
    polydata.GetCellData().AddArray(cp)
    directory = tempfile.mkdtemp()
    path = Path(directory) / "s.vtp"
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(polydata)
    writer.Write()
    return pl.read_surface(path)


class ExactCutTests(unittest.TestCase):
    def test_non_convex_polygon_gives_two_segments(self):
        # A U-shaped polygon in the xy plane; y = 0.5 crosses it four times.
        u = [(0, 0, 0), (3, 0, 0), (3, 1, 0), (2, 1, 0), (2, 0.2, 0), (1, 0.2, 0), (1, 1, 0), (0, 1, 0)]
        surface = _surface_from(u, [list(range(8))])
        points, segments, cells = pl._cut(surface, 0.5)
        self.assertEqual(segments.shape, (2, 2))
        self.assertEqual(cells.tolist(), [0, 0])
        xs = sorted(tuple(sorted(points[s, 0])) for s in segments)
        np.testing.assert_allclose(xs, [(0.0, 1.0), (2.0, 3.0)])

    def test_shared_edges_give_identical_points(self):
        # Two quads share the edge (1, 4); the cut points must be the same index.
        pts = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0.3), (2, 1, 0)]
        surface = _surface_from(pts, [[0, 1, 4, 3], [1, 2, 5, 4]])
        points, segments, cells = pl._cut(surface, 0.37)
        self.assertEqual(len(points), 3)
        degree = np.bincount(segments.ravel())
        self.assertEqual(sorted(degree.tolist()), [1, 1, 2])

    def test_vertex_exactly_on_the_plane_is_one_point(self):
        pts = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 0.5, 0.2), (2, 1, 0)]
        surface = _surface_from(pts, [[0, 1, 4, 3], [1, 2, 5, 4]])
        points, segments, cells = pl._cut(surface, 0.5)
        np.testing.assert_allclose(points[np.bincount(segments.ravel()) == 2][0], [1, 0.5, 0.2])


class SectionTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "wing.vtp"
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(_synthetic_wing())
        writer.Write()
        self.surface = pl.read_surface(path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_landmarks(self):
        section = pl.locate_section(self.surface, 0.3)
        np.testing.assert_allclose(section.te[[0, 2]], [1.0, 0.1005], atol=1e-9)
        np.testing.assert_allclose(section.le[0], 0.0, atol=5e-4)
        np.testing.assert_allclose(section.sp[0], 1.0 / 3.0, atol=2e-3)
        expected_z = 0.1 - 0.08 * math.sqrt(1 / 3) * (2 / 3)
        np.testing.assert_allclose(section.sp[2], expected_z, atol=1e-5)
        self.assertLess(section.le[0], section.sp[0])
        self.assertLess(section.sp[0], section.te[0])

    def test_walk_goes_over_the_upper_side_first(self):
        section = pl.locate_section(self.surface, 0.0)
        upper = section.points[1 : section.le_index]
        lower = section.points[section.le_index + 1 : -1]
        self.assertGreater(upper[:, 2].min(), 0.1)
        self.assertLess(lower[:, 2].max(), 0.1 + 1e-6)  # float32 points
        self.assertTrue(np.all(np.diff(section.arc) > 0))

    def test_cp_cut_maps_each_segment_to_its_raw_cell(self):
        section = pl.locate_section(self.surface, -0.5)
        series = pl.cp_cut_series(section, self.surface)
        self.assertEqual(series["value"], [float(c) for c in series["raw_native_cell_id"]])
        self.assertTrue(np.all(np.diff(series["coordinate"]) > 0))

    def test_station_ids(self):
        self.assertEqual(len(pl.STATION_Y_M), 39)
        self.assertEqual(pl.station_id(-0.95), "ym0950")
        self.assertEqual(pl.station_id(0.0), "yp0000")
        self.assertEqual(pl.ride_height_from_case_id("run_0151_3030"), (0.03, 0.03))


if __name__ == "__main__":
    unittest.main()
