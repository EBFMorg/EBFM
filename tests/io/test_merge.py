# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ebfm.io.merge import main, merge_partition_files

_FILL = -9999.0


def _variables(path: Path) -> dict[str, np.ndarray]:
    with Dataset(path) as nc:
        return {name: np.asarray(var[:]) for name, var in nc.variables.items()}


class TestMergeUnstructuredOutputFiles(unittest.TestCase):
    """
    The output files of the partitions of a mesh merge into one, with the cells ordered by column id and every
    vertex once, ordered by vertex id.

    Partition 1 holds the cells 30 and 10, partition 2 the cell 20; they share the vertices 102 and 103.
    """

    NL = 2
    # Cell id -> ids of its vertices
    CELLS = {30: [100, 101, 102], 10: [101, 103, 102], 20: [102, 103, 104]}

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.output = Path(self.tmpdir.name) / "output_1979-01-01T00:00:00Z"
        self.output.mkdir()
        self._write_part(1, [30, 10])
        self._write_part(2, [20])

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_part(self, partition_id: int, cell_ids: list[int]) -> None:
        vertex_ids = sorted({v for cell in cell_ids for v in self.CELLS[cell]}, reverse=True)
        local = {v: i for i, v in enumerate(vertex_ids)}
        with Dataset(self.output / f"part.{partition_id}.nc", "w") as nc:
            nc.createDimension("time", None)
            nc.createDimension("cell", len(cell_ids))
            nc.createDimension("vertex", len(vertex_ids))
            nc.createDimension("nv", 3)
            nc.createDimension("nl", self.NL)
            nc.createVariable("time", "f8", ("time",))[:] = [3.0, 4.0]
            nc.createVariable("column_id", "i8", ("cell",))[:] = cell_ids
            nc.createVariable("x", "f8", ("cell",))[:] = [1000.0 * c for c in cell_ids]
            nc.createVariable("vertex_id", "i8", ("vertex",))[:] = vertex_ids
            nc.createVariable("x_vertex", "f8", ("vertex",))[:] = [10.0 * v for v in vertex_ids]
            nc.createVariable("cell_vertices", "i4", ("cell", "nv"))[:] = [
                [local[v] for v in self.CELLS[c]] for c in cell_ids
            ]
            nc.createVariable("smb", "f4", ("time", "cell"))[:] = [[c + t for c in cell_ids] for t in (0, 1)]
            nc.createVariable("subT", "f4", ("time", "cell", "nl"))[:] = [
                [[c + t + 0.5 * k for k in range(self.NL)] for c in cell_ids] for t in (0, 1)
            ]

    def test_cells_are_ordered_by_column_id(self):
        merge_partition_files(self.output, Path(self.tmpdir.name) / "merged.nc")

        merged = _variables(Path(self.tmpdir.name) / "merged.nc")
        cells = [10, 20, 30]
        np.testing.assert_array_equal(merged["column_id"], cells)
        np.testing.assert_array_equal(merged["x"], [1000.0 * c for c in cells])
        np.testing.assert_array_equal(merged["smb"], [[c + t for c in cells] for t in (0, 1)])
        np.testing.assert_array_equal(
            merged["subT"], [[[c + t + 0.5 * k for k in range(self.NL)] for c in cells] for t in (0, 1)]
        )
        np.testing.assert_array_equal(merged["time"], [3.0, 4.0])

    def test_shared_vertices_appear_once(self):
        merge_partition_files(self.output, Path(self.tmpdir.name) / "merged.nc")

        merged = _variables(Path(self.tmpdir.name) / "merged.nc")
        np.testing.assert_array_equal(merged["vertex_id"], [100, 101, 102, 103, 104])
        np.testing.assert_array_equal(merged["x_vertex"], [1000.0, 1010.0, 1020.0, 1030.0, 1040.0])
        for cell, vertices in zip(merged["column_id"], merged["cell_vertices"]):
            with self.subTest(cell=cell):
                np.testing.assert_array_equal(merged["vertex_id"][vertices], self.CELLS[cell])

    def test_default_file_is_the_output_file_of_the_time(self):
        self.assertEqual(main([str(self.output)]), 0)

        self.assertTrue((Path(self.tmpdir.name) / "output_1979-01-01T00:00:00Z.nc").is_file())


class TestMergeStructuredOutputFiles(unittest.TestCase):
    """
    The output files of the partitions of a 2 x 3 structured grid, with their output variables on their own
    columns, merge into (y, x) fields: one partition has the flat indices 4 and 0, the other 2 and 5, and the cells
    1 and 3 have no column.
    """

    PARTITIONS = {1: [4, 0], 2: [2, 5]}
    NL = 2

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.output = Path(self.tmpdir.name) / "output_1979-01-01T00:00:00Z"
        self.output.mkdir()
        for partition_id, ids in self.PARTITIONS.items():
            self._write_part(partition_id, ids)
        self.merged = Path(self.tmpdir.name) / "merged.nc"

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _smb(ids, time: int) -> np.ndarray:
        """smb at time: 100 * time + the flat index of the column."""
        return 100.0 * time + np.asarray(ids, dtype=float)

    def _subT(self, ids, time: int) -> np.ndarray:
        """subT at time: 100 * time + 10 * the flat index of the column + the layer."""
        return self._smb(10 * np.asarray(ids), time)[:, None] + np.arange(self.NL)

    def _write_part(self, partition_id: int, ids: list[int]) -> None:
        with Dataset(self.output / f"part.{partition_id}.nc", "w") as nc:
            nc.createDimension("time", None)
            nc.createDimension("y", 2)
            nc.createDimension("x", 3)
            nc.createDimension("column", len(ids))
            nc.createDimension("nl", self.NL)
            nc.createVariable("time", "f8", ("time",))[:] = [3.0, 4.0]
            nc.createVariable("column_id", "i8", ("column",))[:] = ids
            nc.createVariable("x", "f8", ("y", "x"))[:] = np.arange(6.0).reshape(2, 3)
            smb = nc.createVariable("smb", "f4", ("time", "column"), fill_value=_FILL)
            smb.units = "m w.e."
            smb[:] = np.stack([self._smb(ids, t) for t in (0, 1)])
            subT = nc.createVariable("subT", "f4", ("time", "column", "nl"), fill_value=_FILL)
            subT[:] = np.stack([self._subT(ids, t) for t in (0, 1)])

    def test_columns_go_to_their_cells(self):
        merge_partition_files(self.output, self.merged)

        merged = _variables(self.merged)
        np.testing.assert_array_equal(merged["column_id"], [0, 2, 4, 5])
        np.testing.assert_array_equal(merged["x"], np.arange(6.0).reshape(2, 3))
        np.testing.assert_array_equal(merged["time"], [3.0, 4.0])
        for t in (0, 1):
            np.testing.assert_array_equal(merged["smb"][t].flat[[0, 2, 4, 5]], self._smb([0, 2, 4, 5], t))
            np.testing.assert_array_equal(
                merged["subT"][t].reshape(6, self.NL)[[0, 2, 4, 5]], self._subT([0, 2, 4, 5], t)
            )

    def test_cells_without_column_are_fill_values(self):
        merge_partition_files(self.output, self.merged)

        with Dataset(self.merged) as nc:
            self.assertEqual(nc["smb"].dimensions, ("time", "y", "x"))
            self.assertEqual(nc["subT"].dimensions, ("time", "y", "x", "nl"))
            self.assertEqual(nc["smb"].units, "m w.e.")
            smb = nc["smb"][:]
            subT = nc["subT"][:]
        np.testing.assert_array_equal(smb.mask.reshape(2, 6)[:, [1, 3]], True)
        np.testing.assert_array_equal(subT.mask.reshape(2, 6, self.NL)[:, [1, 3]], True)
        self.assertFalse(smb.mask.reshape(2, 6)[:, [0, 2, 4, 5]].any())


if __name__ == "__main__":
    unittest.main()
