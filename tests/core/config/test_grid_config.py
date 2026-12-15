# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import tempfile
import unittest
from pathlib import Path

from ebfm.core.cli import parse_cli_args
from ebfm.core.config import GridConfig

_ELMER = ["--elmer-mesh-crs-epsg", "3413", "--netcdf-dem-mesh", "dem.nc"]


class TestPartitionedMesh(unittest.TestCase):
    """A partitioned Elmer mesh is read from its partitioning, which has as many partitions as part.<i>.header files."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mesh = Path(self.tmpdir.name)
        self.partitioning = self.mesh / "partitioning.3"
        self.partitioning.mkdir()
        for partition_id in (1, 2, 3):
            (self.partitioning / f"part.{partition_id}.header").touch()
            (self.partitioning / f"part.{partition_id}.nodes").touch()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_partitioned_mesh(self):
        args = parse_cli_args(["--elmer-mesh", str(self.mesh), *_ELMER])
        args.partitioning, args.partition_id = self.partitioning, 2

        grid_config = GridConfig(args)

        self.assertTrue(grid_config.is_partitioned)
        self.assertEqual(grid_config.num_partitions, 3)
        self.assertEqual(grid_config.partition_id, 2)
        self.assertEqual(grid_config.mesh_file, self.partitioning)

    def test_non_partitioned_mesh(self):
        args = parse_cli_args(["--elmer-mesh", str(self.mesh), *_ELMER])
        args.partitioning = None

        grid_config = GridConfig(args)

        self.assertFalse(grid_config.is_partitioned)
        self.assertEqual(grid_config.num_partitions, 1)
        self.assertEqual(grid_config.mesh_file, self.mesh)


if __name__ == "__main__":
    unittest.main()
