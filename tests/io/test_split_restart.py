# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from restart_fixtures import restart_state, write_restart

from ebfm.core.restart import FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION
from ebfm.grid.elmer.partitioning import partition_elmer_mesh
from ebfm.grid.structured.partitioning import column_ids, partition_grid
from ebfm.io.merge import merge_partition_files
from ebfm.io.split_restart import main, partition_column_ids, split_restart_file

ELMER_MESH = Path(__file__).parents[1] / "data" / "elmer_mesh" / "MESH"
MATLAB_GRID = Path(__file__).parents[2] / "examples" / "dem_and_mask.mat"
N_PARTITIONS = 3


def _variables(path: Path) -> dict[str, np.ndarray]:
    with Dataset(path) as nc:
        return {name: np.asarray(var[:]) for name, var in nc.variables.items()}


class TestSplitRestartFile(unittest.TestCase):
    """
    A restart file of the whole grid splits into the restart files of the partitions of a partitioning, for an
    Elmer mesh and for a MATLAB grid. The rows of the restart file are in no particular order.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)
        shutil.copytree(ELMER_MESH, tmp / "MESH")
        shutil.copy(MATLAB_GRID, tmp / MATLAB_GRID.name)
        self.partitionings = {
            "Elmer mesh": partition_elmer_mesh(tmp / "MESH", N_PARTITIONS),
            "MATLAB grid": partition_grid(tmp / MATLAB_GRID.name, N_PARTITIONS),
        }
        self.restart_files = {}
        for name, partitioning in self.partitionings.items():
            ids = np.concatenate(list(partition_column_ids(partitioning).values()))
            restart_file = tmp / name.replace(" ", "_") / "restart_1979-01-02T00:00:00Z.nc"
            write_restart(restart_file, np.random.default_rng(1).permutation(ids))
            self.restart_files[name] = restart_file

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_partitions_get_the_rows_of_their_columns(self):
        for name, partitioning in self.partitionings.items():
            with self.subTest(name):
                out_dir = split_restart_file(self.restart_files[name], partitioning)

                for partition_id, ids in partition_column_ids(partitioning).items():
                    part = _variables(out_dir / f"part.{partition_id}.nc")
                    np.testing.assert_array_equal(part["column_id"], ids)
                    for variable, values in restart_state(ids).items():
                        if variable != "timelastsnow":
                            np.testing.assert_array_equal(part[variable], values, err_msg=variable)

    def test_matlab_column_ids_are_those_ebfm_reads(self):
        grid = Path(self.tmpdir.name) / MATLAB_GRID.name
        ids = np.concatenate(list(partition_column_ids(self.partitionings["MATLAB grid"]).values()))

        np.testing.assert_array_equal(ids, column_ids(grid))

    def test_default_directory_is_the_partitioning_of_the_restart_time(self):
        restart_file = self.restart_files["Elmer mesh"]

        self.assertEqual(main([str(restart_file), str(self.partitionings["Elmer mesh"])]), 0)

        out_dir = restart_file.parent / "restart_1979-01-02T00:00:00Z" / f"partitioning.{N_PARTITIONS}"
        self.assertEqual(sorted(f.name for f in out_dir.iterdir()), [f"part.{n}.nc" for n in (1, 2, 3)])

    def test_format_version_is_kept(self):
        out_dir = split_restart_file(self.restart_files["Elmer mesh"], self.partitionings["Elmer mesh"])

        for part in out_dir.iterdir():
            with self.subTest(part=part.name), Dataset(part) as nc:
                self.assertEqual(nc.getncattr(FORMAT_VERSION_ATTRIBUTE), RESTART_FORMAT_VERSION)

    def test_split_and_merge_give_back_the_restart_file_ordered_by_column_id(self):
        restart_file = self.restart_files["Elmer mesh"]
        merged = Path(self.tmpdir.name) / "merged.nc"

        merge_partition_files(split_restart_file(restart_file, self.partitionings["Elmer mesh"]), merged)

        original = _variables(restart_file)
        order = np.argsort(original["column_id"])
        for name, values in _variables(merged).items():
            np.testing.assert_array_equal(values, original[name][order], err_msg=name)

    def test_rejected(self):
        partitioning = self.partitionings["Elmer mesh"]
        ids = np.concatenate(list(partition_column_ids(partitioning).values()))
        restart_file = Path(self.tmpdir.name) / "broken.nc"

        def no_column_ids():
            write_restart(restart_file, ids)
            with Dataset(restart_file, "r+") as nc:
                nc.renameVariable("column_id", "renamed")

        cases = {
            "no column ids": (no_column_ids, r"no 'column_id' variable"),
            "fewer columns than the partitioning": (lambda: write_restart(restart_file, ids[1:]), r"holds \d+ columns"),
            "column of another grid": (
                lambda: write_restart(restart_file, np.append(ids[1:], ids.max() + 1)),
                r"no row for column",
            ),
        }
        for name, (write, message) in cases.items():
            with self.subTest(name):
                restart_file.unlink(missing_ok=True)
                write()
                with self.assertRaisesRegex(ValueError, message):
                    split_restart_file(restart_file, partitioning, Path(self.tmpdir.name) / "out")


if __name__ == "__main__":
    unittest.main()
