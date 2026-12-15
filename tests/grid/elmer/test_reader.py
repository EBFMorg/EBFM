# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ebfm.grid.elmer.mesh import TriangleMesh
from ebfm.grid.elmer.reader import read_dem, read_dem_xios


def _make_mesh(vertex_ids=(1, 2, 3, 4)) -> TriangleMesh:
    """Two triangles sharing the edge between the local vertices 1 and 2."""
    return TriangleMesh(
        x_vertices=np.array([0.0, 1000.0, 0.0, 1000.0]),
        y_vertices=np.array([-2.0e6, -2.0e6, -2.001e6, -2.001e6]),
        z_vertices=np.zeros(4),
        cell_to_vertex=np.array([[0, 1, 2], [1, 3, 2]]),
        vertex_ids=np.array(vertex_ids),
        cell_ids=np.array([1, 2]),
    )


class TestReadDemXios(unittest.TestCase):
    """`read_dem_xios` reads `zs` and `h` per mesh node, laid out as in Elmer/Ice XIOS output (see
    examples/README.md), and averages them per cell."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mesh = _make_mesh()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_dem(self, zs, h) -> Path:
        dem_file = Path(self.tmpdir.name) / "xios_dem.nc"
        with Dataset(dem_file, "w") as nc:
            nc.createDimension("time", None)
            nc.createDimension("nmesh2D_node", len(zs))
            nc.createVariable("zs", "f4", ("time", "nmesh2D_node"))[0, :] = zs
            nc.createVariable("h", "f4", ("time", "nmesh2D_node"))[0, :] = h
        return dem_file

    def test_cell_values_are_means_of_their_vertices(self):
        dem_file = self._write_dem(zs=[100.0, 200.0, 300.0, 400.0], h=[0.0, 3.0, 6.0, 9.0])

        z_cells, h_cells = read_dem_xios(dem_file, self.mesh)

        np.testing.assert_allclose(z_cells, [200.0, 300.0])
        np.testing.assert_allclose(h_cells, [3.0, 6.0])

    def test_values_are_looked_up_by_node_id(self):
        """The file holds the value of node id i at position i - 1, whatever the order of the mesh's vertices."""
        mesh = _make_mesh(vertex_ids=[3, 1, 4, 2])
        dem_file = self._write_dem(zs=[100.0, 200.0, 300.0, 400.0], h=[0.0, 3.0, 6.0, 9.0])

        z_cells, h_cells = read_dem_xios(dem_file, mesh)

        np.testing.assert_allclose(z_cells, [(300.0 + 100.0 + 400.0) / 3, (100.0 + 200.0 + 400.0) / 3])
        np.testing.assert_allclose(h_cells, [(6.0 + 0.0 + 9.0) / 3, (0.0 + 3.0 + 9.0) / 3])

    def test_mesh_with_part_of_the_nodes_reads_only_its_nodes(self):
        """Nodes of the file that are not in the mesh are not read, so their values are not checked either."""
        mesh = _make_mesh(vertex_ids=[2, 3, 5, 6])
        dem_file = self._write_dem(
            zs=[np.nan, 100.0, 200.0, np.nan, 300.0, 400.0], h=[np.nan, 0.0, 3.0, np.nan, 6.0, 9.0]
        )

        z_cells, h_cells = read_dem_xios(dem_file, mesh)

        np.testing.assert_allclose(z_cells, [200.0, 300.0])
        np.testing.assert_allclose(h_cells, [3.0, 6.0])

    def test_missing_node_ids_are_rejected(self):
        cases = {
            "node id beyond the end of the file": [1, 2, 3, 4],
            "node id 0": [0, 1, 2, 3],
        }

        for name, vertex_ids in cases.items():
            with self.subTest(name):
                dem_file = self._write_dem(zs=[100.0, 200.0, 300.0], h=[0.0, 3.0, 6.0])

                with self.assertRaisesRegex(ValueError, "node ids"):
                    read_dem_xios(dem_file, _make_mesh(vertex_ids))

    def test_invalid_vertex_values_are_rejected(self):
        """Missing values, NaN and implausible thicknesses would otherwise decide the glacier mask silently."""
        zs = [100.0, 200.0, 300.0, 400.0]
        h = [0.0, 3.0, 6.0, 9.0]
        cases = {
            "missing zs": (np.ma.masked_array(zs, mask=[0, 1, 0, 0]), h, "`zs` in DEM file"),
            "missing h": (zs, np.ma.masked_array(h, mask=[0, 1, 0, 0]), "`h` in DEM file"),
            "NaN h": (zs, [0.0, np.nan, 6.0, 9.0], "`h` in DEM file"),
            "negative fill value h": (zs, [0.0, -9999.0, 6.0, 9.0], "is outside [0, 10000] m"),
            "too thick h": (zs, [0.0, 3.0, 6.0, 2.0e4], "is outside [0, 10000] m"),
        }

        for name, (case_zs, case_h, message) in cases.items():
            with self.subTest(name):
                dem_file = self._write_dem(zs=case_zs, h=case_h)

                with self.assertRaises(ValueError) as context:
                    read_dem_xios(dem_file, self.mesh)
                self.assertIn(message, str(context.exception))


class TestReadDem(unittest.TestCase):
    """`read_dem` samples `surface(y, x)` at the nearest grid point of each query point."""

    X_AXIS = [0.0, 1000.0, 2000.0]
    Y_AXIS = [0.0, 1000.0]

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_dem(self, surface) -> Path:
        dem_file = Path(self.tmpdir.name) / "dem.nc"
        with Dataset(dem_file, "w") as nc:
            nc.createDimension("x", len(self.X_AXIS))
            nc.createDimension("y", len(self.Y_AXIS))
            nc.createVariable("x", "f8", ("x",))[:] = self.X_AXIS
            nc.createVariable("y", "f8", ("y",))[:] = self.Y_AXIS
            nc.createVariable("surface", "f4", ("y", "x"))[:] = surface
        return dem_file

    def test_missing_values_away_from_the_sampled_points_are_accepted(self):
        surface = np.ma.masked_array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]], mask=[[0, 0, 1], [1, 0, 0]])
        dem_file = self._write_dem(surface)

        z = read_dem(dem_file, xs=np.array([0.0, 1000.0]), ys=np.array([0.0, 1000.0]))

        np.testing.assert_allclose(z, [100.0, 500.0])

    def test_invalid_sampled_values_are_rejected(self):
        """A missing or NaN height at a sampled point would otherwise enter the surface elevation as is."""
        values = [[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]]
        cases = {
            "missing": np.ma.masked_array(values, mask=[[0, 0, 0], [0, 1, 0]]),
            "NaN": [[100.0, 200.0, 300.0], [400.0, np.nan, 600.0]],
        }

        for name, surface in cases.items():
            with self.subTest(name):
                dem_file = self._write_dem(surface)

                with self.assertRaises(ValueError) as context:
                    read_dem(dem_file, xs=np.array([0.0, 1000.0]), ys=np.array([0.0, 1000.0]))
                self.assertIn("`surface` in DEM file", str(context.exception))


if __name__ == "__main__":
    unittest.main()
