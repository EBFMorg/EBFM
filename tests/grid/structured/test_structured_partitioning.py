# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ebfm.grid.structured.matlab import read_MATLAB_fields
from ebfm.grid.structured.netcdf import read_NETCDF_grid
from ebfm.grid.structured.partitioning import (
    column_ids,
    partition_column_ids,
    partition_file,
    partition_grid,
    partitioning_dir,
)

MATLAB_GRID = Path(__file__).parents[3] / "examples" / "dem_and_mask.mat"
N_PARTITIONS = 3
_FILL = -9999.0


def _write_netcdf_grid(path: Path) -> None:
    """A 4 x 5 NetCDF grid with 10 active cells: mask > 0 and valid orography. Cell (0, 4) has mask > 0 but no
    orography, so EBFM reads it as inactive."""
    mask = np.array(
        [
            [1.0, 1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
        ]
    )
    orog = 1000.0 + 10.0 * np.arange(mask.size, dtype=float).reshape(mask.shape)
    orog[0, 4] = _FILL
    lon, lat = np.meshgrid(-45.0 + 0.1 * np.arange(5), 72.0 + 0.1 * np.arange(4))
    with Dataset(path, "w") as nc:
        nc.createDimension("y", 4)
        nc.createDimension("x", 5)
        nc.createVariable("orog", "f8", ("y", "x"), fill_value=_FILL)[:] = orog
        nc.createVariable("mask", "f8", ("y", "x"))[:] = mask
        nc.createVariable("latitude", "f8", ("y", "x"))[:] = lat
        nc.createVariable("longitude", "f8", ("y", "x"))[:] = lon


def _fields(path: Path) -> dict[str, np.ndarray]:
    """The 2-D fields of a grid file other than the mask, as EBFM reads them."""
    if path.suffix == ".mat":
        fields = read_MATLAB_fields(path)
    else:
        fields = read_NETCDF_grid(path)
    return {name: values for name, values in fields.items() if name != "mask"}


class TestPartitionGrid(unittest.TestCase):
    """The partitions of a MATLAB or NetCDF grid are copies of it with contiguous blocks of its active cells."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)
        netcdf_grid = tmp / "grid.nc"
        _write_netcdf_grid(netcdf_grid)
        matlab_grid = tmp / MATLAB_GRID.name
        shutil.copy(MATLAB_GRID, matlab_grid)
        self.grids = {"MATLAB": matlab_grid, "NetCDF": netcdf_grid}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_partitioning_lies_next_to_the_grid_file(self):
        for name, grid in self.grids.items():
            with self.subTest(name):
                partitioning = partition_grid(grid, N_PARTITIONS)

                self.assertEqual(partitioning, partitioning_dir(grid, N_PARTITIONS))
                self.assertEqual(partitioning, grid.parent / f"{grid.stem}.partitioning.{N_PARTITIONS}")
                self.assertEqual(
                    sorted(f.name for f in partitioning.iterdir()),
                    [partition_file(partitioning, i, grid).name for i in range(1, N_PARTITIONS + 1)],
                )

    def test_partitions_hold_contiguous_blocks_of_the_active_cells(self):
        for name, grid in self.grids.items():
            with self.subTest(name):
                partitions = partition_column_ids(partition_grid(grid, N_PARTITIONS))

                self.assertEqual(list(partitions), list(range(1, N_PARTITIONS + 1)))
                expected_blocks = np.array_split(column_ids(grid), N_PARTITIONS)
                for ids, expected in zip(partitions.values(), expected_blocks):
                    np.testing.assert_array_equal(ids, expected)

    def test_netcdf_cell_without_orography_is_in_no_partition(self):
        partitions = partition_column_ids(partition_grid(self.grids["NetCDF"], N_PARTITIONS))

        all_ids = np.concatenate(list(partitions.values()))
        self.assertEqual(len(all_ids), 10)
        self.assertNotIn(4, all_ids)  # flat index of cell (0, 4)

    def test_partitions_keep_the_fields_of_the_whole_grid(self):
        for name, grid in self.grids.items():
            with self.subTest(name):
                partitioning = partition_grid(grid, N_PARTITIONS)
                whole = _fields(grid)

                for partition_id in range(1, N_PARTITIONS + 1):
                    part = _fields(partition_file(partitioning, partition_id, grid))
                    for field, values in whole.items():
                        np.testing.assert_array_equal(part[field], values, err_msg=f"{field} of {partition_id}")

    def test_existing_partitioning_is_not_overwritten(self):
        grid = self.grids["NetCDF"]
        partitioning = partition_grid(grid, N_PARTITIONS)

        with self.assertRaises(FileExistsError):
            partition_grid(grid, N_PARTITIONS)
        self.assertEqual(len(list(partitioning.iterdir())), N_PARTITIONS)
        self.assertEqual([p.name for p in grid.parent.iterdir() if p.name.startswith(".")], [])

    def test_rejected(self):
        unknown = Path(self.tmpdir.name) / "grid.txt"
        unknown.touch()
        cases = {
            "unknown file type": (unknown, 2, r"neither a MATLAB"),
            "no partition": (self.grids["NetCDF"], 0, r"at least 1"),
            "more partitions than active cells": (self.grids["NetCDF"], 11, r"10 active cells, too few"),
        }
        for name, (grid, n_partitions, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                partition_grid(grid, n_partitions)
            self.assertFalse(partitioning_dir(grid, n_partitions).exists())


if __name__ == "__main__":
    unittest.main()
