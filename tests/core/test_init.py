# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This file was generated with the help of AI tools.

import shutil
import unittest
import tempfile
from pathlib import Path
from unittest import mock

from datetime import datetime, timezone

import numpy as np
from netCDF4 import Dataset
from pyproj import Geod, Transformer

from ebfm.core import INIT
from ebfm.core.INIT import init_config, init_grid, init_initial_conditions
from ebfm.grid.structured.partitioning import partition_grid
from ebfm.core.FINAL_create_restart_file import main as write_restart_file
from ebfm.core.restart import RestartGeometry
from ebfm.core.cli import parse_cli_args
from ebfm.core.comm import defaultComm
from ebfm.core.comm.distribution import ColumnDistribution
from ebfm.core.config import ColumnDiscretizationConfig, OutputConfig
from ebfm.core.config.output import EBM_OUTPUT_FIELDS, OUTPUT_FIELDS
from ebfm.core.config.grid import GridConfig
from ebfm.core.config.time import TimeConfig
from ebfm.core.restart import (
    COLUMN_ID_VARIABLE,
    FORMAT_VERSION_ATTRIBUTE,
    PER_COLUMN_VARIABLES,
    PER_LAYER_VARIABLES,
    RESTART_FORMAT_VERSION,
    RESTART_VARIABLES,
)
from ebfm.grid.elmer.mesh import TriangleMesh

GPSUM = 5
NL = 4

_MATLAB_MESH = Path(__file__).parents[2] / "examples" / "dem_and_mask.mat"


def _make_column():
    """A discretization matching the restart files written by these tests."""
    return ColumnDiscretizationConfig(nl=NL, split=(2,))


def _make_grid(number_of_columns: int = GPSUM) -> dict:
    """A minimal grid carrying `number_of_columns` columns.

    `init_initial_conditions` derives the column count from the grid via
    `ebfm.core.grid.number_of_columns`, so the mask is what sets it. The surface elevation
    matches that of the restart files built from `_build_out_dict`.
    """
    return {
        "mask": np.ones(number_of_columns, dtype=bool),
        "column_id": np.arange(number_of_columns),
        "z": np.full(number_of_columns, 1.0),
    }


def _make_distribution(grid: dict) -> ColumnDistribution:
    """All columns of the grid on a single rank."""
    return ColumnDistribution(defaultComm, grid["column_id"])


def _build_out_dict() -> dict:
    return {
        "subZ": np.full((GPSUM, NL), 1.0),
        "subW": np.full((GPSUM, NL), 1.0),
        "subD": np.full((GPSUM, NL), 1.0),
        "subS": np.full((GPSUM, NL), 1.0),
        "subT": np.full((GPSUM, NL), 1.0),
        "subTmean": np.full((GPSUM, NL), 1.0),
        "snowmass": np.full((GPSUM,), 1.0),
        "Tsurf": np.full((GPSUM,), 1.0),
        "ys": np.full((GPSUM,), 1.0),
        "timelastsnow": np.array([datetime(1979, 1, 1, tzinfo=timezone.utc)] * GPSUM),
        "alb_snow": np.full((GPSUM,), 1.0),
        "surface_elevation": np.full((GPSUM,), 1.0),
        "mask": np.ones((GPSUM,), dtype=bool),
        "x": np.arange(GPSUM, dtype=np.int32),
        "y": np.arange(GPSUM, dtype=np.int32),
    }


def _write_restart_file(path: Path, with_missing_value: bool = False) -> None:
    io = {"writebootfile": True, "bootfileout": path}
    write_restart_file(_build_out_dict(), io, ColumnDistribution(defaultComm, np.arange(GPSUM)))

    if with_missing_value:
        # Restart files produced by EBFM are always fully populated. To
        # exercise the "contains missing values" guard, reopen the file
        # afterwards and simulate corruption/an incomplete write.
        with Dataset(path, "r+") as ncfile:
            ncfile.variables["subZ"][0, 0] = np.ma.masked


class TestInitFromRestartFile(unittest.TestCase):
    """
    Regression test for a bug where restart-loaded arrays stayed
    `numpy.ma.MaskedArray` (netCDF4's default) instead of plain `ndarray`.

    Mixing masked arrays into the simulation state made numpy's masked-array
    ufuncs silently ignore `where=` when combining masks in LOOP_SNOW's
    compaction() step, so masks from expected divide-by-zero results leaked
    into cells they should not and snowballed across timesteps, eventually
    making `dt_stab` fully masked and tripping
    `assert (dt_stab > 0).all()` even though no real value was <= 0.

    See https://github.com/EBFMorg/EBFM/pull/154 for the fix and discussion.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        _write_restart_file(self.bootfile)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_restart_arrays_are_not_masked(self):
        C = {"alb_ice": 0.5}
        grid = _make_grid()
        io = {"bootfilein": self.bootfile}
        time = {}

        OUT, _, _ = init_initial_conditions(
            C, grid, io, time, _make_column(), _make_distribution(grid), init_with_restart_file=True
        )

        for var_name in ("subZ", "subW", "subD", "subS", "subT", "subTmean", "Tsurf", "ys", "alb_snow"):
            with self.subTest(var_name=var_name):
                self.assertIsInstance(OUT[var_name], np.ndarray)
                self.assertNotIsInstance(OUT[var_name], np.ma.MaskedArray)

    def test_restart_arrays_keep_their_values(self):
        C = {"alb_ice": 0.5}
        grid = _make_grid()
        io = {"bootfilein": self.bootfile}
        time = {}

        OUT, _, _ = init_initial_conditions(
            C, grid, io, time, _make_column(), _make_distribution(grid), init_with_restart_file=True
        )

        np.testing.assert_array_equal(OUT["subZ"], np.full((GPSUM, NL), 1.0))
        np.testing.assert_array_equal(OUT["subD"], np.full((GPSUM, NL), 1.0))

    def test_restart_file_with_missing_values_is_rejected(self):
        bootfile_with_gap = Path(self.tmpdir.name) / "restart_test_missing.nc"
        _write_restart_file(bootfile_with_gap, with_missing_value=True)

        C = {"alb_ice": 0.5}
        grid = _make_grid()
        io = {"bootfilein": bootfile_with_gap}
        time = {}

        with self.assertRaises(AssertionError):
            init_initial_conditions(
                C, grid, io, time, _make_column(), _make_distribution(grid), init_with_restart_file=True
            )


class TestRestartInitGeometry(unittest.TestCase):
    """`restart_init_geometry` chooses the glacier mask and surface elevation a restart resumes on: restart file
    or mesh.

    Elmer/Ice may have moved the surface and the mask away from the mesh, or the mesh may have changed between restart
    legs. Without a choice, a restart stops if the two differ.
    """

    RESTORED_MASK = np.array([True, False, True, False, False])
    MESH_MASK = np.ones((GPSUM,), dtype=bool)
    RESTORED_ELEVATION = 123.0
    MESH_ELEVATION = 500.0

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        out = _build_out_dict()
        out["mask"] = self.RESTORED_MASK
        out["surface_elevation"] = np.full((GPSUM,), self.RESTORED_ELEVATION)
        write_restart_file(
            out,
            {"writebootfile": True, "bootfileout": self.bootfile},
            ColumnDistribution(defaultComm, np.arange(GPSUM)),
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init(self, mesh_mask, mesh_elevation, restart_init_geometry):
        grid = {**_make_grid(), "mask": mesh_mask, "z": mesh_elevation}
        init_initial_conditions(
            {"alb_ice": 0.5},
            grid,
            {"bootfilein": self.bootfile},
            {},
            _make_column(),
            _make_distribution(grid),
            init_with_restart_file=True,
            restart_init_geometry=restart_init_geometry,
        )
        return grid

    def test_restart_takes_the_mask_and_surface_elevation_of_the_restart_file(self):
        grid = self._init(self.MESH_MASK, np.full((GPSUM,), self.MESH_ELEVATION), RestartGeometry.RESTART)

        self.assertEqual(grid["mask"].dtype, bool)
        np.testing.assert_array_equal(grid["mask"], self.RESTORED_MASK)
        np.testing.assert_array_equal(grid["z"], np.full((GPSUM,), self.RESTORED_ELEVATION))

    def test_mesh_keeps_the_mask_and_surface_elevation_of_the_mesh(self):
        grid = self._init(self.MESH_MASK, np.full((GPSUM,), self.MESH_ELEVATION), RestartGeometry.MESH)

        np.testing.assert_array_equal(grid["mask"], self.MESH_MASK)
        np.testing.assert_array_equal(grid["z"], np.full((GPSUM,), self.MESH_ELEVATION))

    def test_matching_mesh_is_accepted_without_a_choice(self):
        grid = self._init(self.RESTORED_MASK, np.full((GPSUM,), self.RESTORED_ELEVATION), restart_init_geometry=None)

        np.testing.assert_array_equal(grid["mask"], self.RESTORED_MASK)
        np.testing.assert_array_equal(grid["z"], np.full((GPSUM,), self.RESTORED_ELEVATION))

    def test_differing_mesh_is_rejected_without_a_choice(self):
        cases = {
            "elevation": (self.RESTORED_MASK, [self.MESH_ELEVATION] * 2 + [self.RESTORED_ELEVATION] * 3, "0", "2"),
            "mask": (self.MESH_MASK, [self.RESTORED_ELEVATION] * GPSUM, "3", "0"),
        }
        for name, (mesh_mask, mesh_elevation, n_mask_differ, n_elevation_differ) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError) as ctx:
                    self._init(mesh_mask, np.array(mesh_elevation), restart_init_geometry=None)

                message = str(ctx.exception)
                self.assertIn(f"in {n_mask_differ} and the surface elevation in {n_elevation_differ} of", message)
                self.assertIn("--restart-init-geometry restart", message)
                self.assertIn("--restart-init-geometry mesh", message)

    def test_cold_start_keeps_the_grid_mask_and_elevation(self):
        grid = {**_make_grid(), "mask": self.MESH_MASK, "z": np.full((GPSUM,), self.MESH_ELEVATION)}
        init_initial_conditions(
            {"alb_ice": 0.5, "Dice": 917.0, "alb_fresh": 0.9},
            grid,
            {"bootfilein": None},
            {"ts": 0.0},
            _make_column(),
            _make_distribution(grid),
            init_with_restart_file=False,
        )

        np.testing.assert_array_equal(grid["mask"], self.MESH_MASK)
        np.testing.assert_array_equal(grid["z"], np.full((GPSUM,), self.MESH_ELEVATION))


class TestInitialLayers(unittest.TestCase):
    """The layers INIT sets up without a restart file."""

    def test_every_column_gets_the_same_layers_whatever_its_mask(self):
        """The glacier mask can change during a coupled run, so the layers must not depend on it."""
        column = ColumnDiscretizationConfig(nl=8, max_subZ=0.1, split=(3, 5))
        grid = {"mask": np.array([True, False, True, False, False])}

        OUT, _, _ = init_initial_conditions(
            INIT.init_constants(),
            grid,
            io={},
            time={"ts": 0.0},
            column=column,
            distribution=ColumnDistribution(defaultComm, np.arange(5)),
            init_with_restart_file=False,
        )

        # Thickness doubles one layer above each split index.
        expected = [0.1, 0.1, 0.2, 0.2, 0.4, 0.4, 0.4, 0.4]
        for i in range(len(grid["mask"])):
            with self.subTest(column=i, mask=grid["mask"][i]):
                np.testing.assert_allclose(OUT["subZ"][i], expected, rtol=1e-12)


class TestRestartFileShapeValidation(unittest.TestCase):
    """
    A restart file must match the configured column discretization.

    The restart branch of `init_initial_conditions` takes its array shapes from the file, while the
    tail shared with the manual branch allocates `subK`, `subCeff` and `subWvol` at the configured
    `(gpsum, nl)`. Without this check a mismatched file leaves `OUT` holding two different column or
    layer counts at once, and nothing downstream reports it usefully: a wrong column count fails on
    the first timestep with an `IndexError` naming neither the file nor the cause, and a wrong layer
    count runs the whole simulation before failing in the output writer -- or completes with no error
    at all when output writing never triggers, writing a fresh restart file as if nothing were wrong.

    The matching case is covered by `TestInitFromRestartFile`, which loads the same files with the
    same grid and column config; those tests fail if this validation is too strict.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        _write_restart_file(self.bootfile)
        self.C = {"alb_ice": 0.5}
        self.io = {"bootfilein": self.bootfile}
        self.time = {}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_restart_file_with_wrong_layer_count_is_rejected(self):
        for nl in (NL - 1, NL + 1):
            with self.subTest(nl=nl):
                column = ColumnDiscretizationConfig(nl=nl, split=(2,))
                with self.assertRaisesRegex(ValueError, r"'subZ'.*must have shape"):
                    init_initial_conditions(
                        self.C,
                        _make_grid(),
                        self.io,
                        self.time,
                        column,
                        _make_distribution(_make_grid()),
                        init_with_restart_file=True,
                    )

    def test_grid_with_a_column_the_file_lacks_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"holds no row for 1 of the 6 columns, e.g. for column id 5"):
            grid = _make_grid(GPSUM + 1)
            init_initial_conditions(
                self.C, grid, self.io, self.time, _make_column(), _make_distribution(grid), init_with_restart_file=True
            )

    def test_restart_file_with_wrong_length_per_column_variable_is_rejected(self):
        # Every per-layer variable matches here, so only the per-column check can catch this.
        bootfile_short = Path(self.tmpdir.name) / "restart_test_short.nc"
        _write_restart_file(bootfile_short)
        with Dataset(bootfile_short, "r+") as ncfile:
            ncfile.createDimension("short", GPSUM - 2)
            ncfile.createVariable("ys_short", "f8", ("short",))[:] = 1.0

        with self.assertRaisesRegex(ValueError, r"'ys_short'.*per-column variable must have shape"):
            init_initial_conditions(
                self.C,
                _make_grid(),
                {"bootfilein": bootfile_short},
                self.time,
                _make_column(),
                _make_distribution(_make_grid()),
                init_with_restart_file=True,
            )

    def _load(self, bootfile):
        return init_initial_conditions(
            self.C,
            _make_grid(),
            {"bootfilein": bootfile},
            self.time,
            _make_column(),
            _make_distribution(_make_grid()),
            init_with_restart_file=True,
        )

    def _write_with(self, name: str, **overrides) -> Path:
        """Write a restart file whose contents differ from a valid one by `overrides`."""
        bootfile = Path(self.tmpdir.name) / f"restart_test_{name}.nc"
        out = _build_out_dict()
        out.update(overrides)
        write_restart_file(
            out, {"writebootfile": True, "bootfileout": bootfile}, ColumnDistribution(defaultComm, np.arange(GPSUM))
        )
        return bootfile

    def test_per_layer_variable_stored_per_column_is_rejected(self):
        # `(GPSUM,)` is a perfectly legal restart shape -- it is what the per-column variables use --
        # so only knowing that `subZ` belongs to the per-layer group can catch this.
        bootfile = self._write_with("sub_z_1d", subZ=np.full((GPSUM,), 1.0))

        with self.assertRaisesRegex(ValueError, r"'subZ'.*must have shape"):
            self._load(bootfile)

    def test_per_column_variable_stored_per_layer_is_rejected(self):
        # The mirror image: `(GPSUM, NL)` is legal for a per-layer variable, wrong for `Tsurf`.
        bootfile = self._write_with("tsurf_2d", Tsurf=np.full((GPSUM, NL), 1.0))

        with self.assertRaisesRegex(ValueError, r"'Tsurf'.*must have shape"):
            self._load(bootfile)

    def test_restart_file_missing_a_required_variable_is_rejected(self):
        # Copy a valid file, dropping `subZ`. Without the manifest check the model only notices when
        # the time loop indexes `OUT["subZ"]`, far from the cause.
        bootfile = Path(self.tmpdir.name) / "restart_test_no_sub_z.nc"
        with Dataset(self.bootfile) as src, Dataset(bootfile, "w", format="NETCDF4") as dst:
            for attribute_name in src.ncattrs():
                dst.setncattr(attribute_name, src.getncattr(attribute_name))
            for dim_name, dimension in src.dimensions.items():
                dst.createDimension(dim_name, len(dimension))
            for var_name, variable in src.variables.items():
                if var_name == "subZ":
                    continue
                dst.createVariable(var_name, variable.dtype, variable.dimensions)[:] = variable[:]

        with self.assertRaisesRegex(ValueError, r"missing the required variable\(s\): subZ"):
            self._load(bootfile)

    def test_variable_outside_the_manifest_is_accepted_at_a_valid_shape(self):
        # Auxiliary variables may be added to a restart file without touching the loader, as long as
        # they carry a recognisable column axis.
        bootfile = Path(self.tmpdir.name) / "restart_test_extra.nc"
        _write_restart_file(bootfile)
        with Dataset(bootfile, "r+") as ncfile:
            ncfile.createVariable("an_extra_diagnostic", "f8", ("ys_dim0",))[:] = 2.0

        OUT, _, _ = self._load(bootfile)

        np.testing.assert_array_equal(OUT["an_extra_diagnostic"], np.full((GPSUM,), 2.0))

    def test_restart_file_with_too_many_dimensions_is_rejected(self):
        bootfile_3d = Path(self.tmpdir.name) / "restart_test_3d.nc"
        _write_restart_file(bootfile_3d)
        with Dataset(bootfile_3d, "r+") as ncfile:
            # Correct column and layer count, but one dimension too many.
            ncfile.createDimension("extra", 2)
            variable = ncfile.createVariable("subZ_3d", "f8", ("subZ_dim0", "subZ_dim1", "extra"))
            variable[:] = 1.0

        with self.assertRaisesRegex(ValueError, r"'subZ_3d' .*has 3 dimensions"):
            init_initial_conditions(
                self.C,
                _make_grid(),
                {"bootfilein": bootfile_3d},
                self.time,
                _make_column(),
                _make_distribution(_make_grid()),
                init_with_restart_file=True,
            )

    def test_restart_file_with_a_scalar_variable_is_accepted(self):
        # A scalar is stored as a 0-d variable, which carries no column or layer axis to check.
        bootfile_scalar = Path(self.tmpdir.name) / "restart_test_scalar.nc"
        _write_restart_file(bootfile_scalar)
        with Dataset(bootfile_scalar, "r+") as ncfile:
            ncfile.createVariable("a_scalar", "f8", ()).assignValue(1.0)

        OUT, _, _ = init_initial_conditions(
            self.C,
            _make_grid(),
            {"bootfilein": bootfile_scalar},
            self.time,
            _make_column(),
            _make_distribution(_make_grid()),
            init_with_restart_file=True,
        )

        self.assertEqual(OUT["a_scalar"], 1.0)


class TestRestartFormatVersion(unittest.TestCase):
    """
    A run resumes only from a restart file of the format version it writes itself.

    Restart files without a format version were written before it existed and count as format version 1. Loading a
    file of the current version is covered by `TestInitFromRestartFile`.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        _write_restart_file(self.bootfile)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _load(self):
        return init_initial_conditions(
            {"alb_ice": 0.5},
            _make_grid(),
            {"bootfilein": self.bootfile},
            {},
            _make_column(),
            _make_distribution(_make_grid()),
            init_with_restart_file=True,
        )

    def test_writer_writes_the_current_format_version(self):
        with Dataset(self.bootfile) as ncfile:
            self.assertEqual(ncfile.getncattr(FORMAT_VERSION_ATTRIBUTE), RESTART_FORMAT_VERSION)

    def test_restart_file_without_format_version_is_rejected(self):
        """Such files are format 1, whose non-glacier columns hold uniform layers that merging would rebuild."""
        with Dataset(self.bootfile, "r+") as ncfile:
            ncfile.delncattr(FORMAT_VERSION_ATTRIBUTE)

        with self.assertRaisesRegex(ValueError, r"has format version 1, but this EBFM version reads and writes"):
            self._load()

    def test_restart_file_of_another_format_version_is_rejected(self):
        for format_version in (RESTART_FORMAT_VERSION - 1, RESTART_FORMAT_VERSION + 1):
            with self.subTest(format_version=format_version):
                with Dataset(self.bootfile, "r+") as ncfile:
                    ncfile.setncattr(FORMAT_VERSION_ATTRIBUTE, format_version)

                with self.assertRaisesRegex(ValueError, rf"has format version {format_version}"):
                    self._load()


def copy_without_column_ids(path: Path, copy: Path) -> None:
    """Copy a restart file without its column ids."""
    with Dataset(path) as source, Dataset(copy, "w") as target:
        for name in source.ncattrs():
            target.setncattr(name, source.getncattr(name))
        for name, dimension in source.dimensions.items():
            if not name.startswith(COLUMN_ID_VARIABLE):
                target.createDimension(name, len(dimension))
        for name, variable in source.variables.items():
            if name != COLUMN_ID_VARIABLE:
                target.createVariable(name, variable.dtype, variable.dimensions)[:] = variable[:]


class TestRestartColumnIds(unittest.TestCase):
    """The rows of a restart file are matched to the columns of the grid by their ids."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        out = _build_out_dict()
        out["Tsurf"] = 250.0 + np.arange(GPSUM)
        write_restart_file(
            out,
            {"writebootfile": True, "bootfileout": self.bootfile},
            ColumnDistribution(defaultComm, np.arange(GPSUM)),
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _load(self, bootfile, column_ids):
        grid = {**_make_grid(), "column_id": column_ids}
        OUT, _, _ = init_initial_conditions(
            {"alb_ice": 0.5},
            grid,
            {"bootfilein": bootfile},
            {},
            _make_column(),
            _make_distribution(grid),
            init_with_restart_file=True,
        )
        return OUT

    def test_writer_orders_the_rows_by_column_id(self):
        # Elmer meshes hold their elements in file order, which need not be the order of their ids
        bootfile = self.bootfile.with_name("unordered.nc")
        out = _build_out_dict()
        out["Tsurf"] = 250.0 + np.arange(GPSUM)
        write_restart_file(
            out,
            {"writebootfile": True, "bootfileout": bootfile},
            ColumnDistribution(defaultComm, np.array([30, 10, 40, 20, 0])),
        )

        with Dataset(bootfile) as ncfile:
            np.testing.assert_array_equal(ncfile.variables[COLUMN_ID_VARIABLE][:], [0, 10, 20, 30, 40])
            np.testing.assert_array_equal(ncfile.variables["Tsurf"][:], 250.0 + np.array([4, 1, 3, 0, 2]))

    def test_rows_follow_the_column_ids_of_the_grid(self):
        OUT = self._load(self.bootfile, np.arange(GPSUM)[::-1])

        np.testing.assert_array_equal(OUT["Tsurf"], 250.0 + np.arange(GPSUM)[::-1])
        self.assertNotIn(COLUMN_ID_VARIABLE, OUT)

    def test_unknown_column_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"holds no row for 1 of the 5 columns, e.g. for column id 99"):
            self._load(self.bootfile, np.array([0, 1, 2, 3, 99]))

    def test_file_without_column_ids_is_rejected(self):
        bootfile = self.bootfile.with_name("without_column_ids.nc")
        copy_without_column_ids(self.bootfile, bootfile)

        with self.assertRaisesRegex(ValueError, r"missing the required variable\(s\): column_id"):
            self._load(bootfile, np.arange(GPSUM))


class TestRestartFileOfTheWholeDomain(unittest.TestCase):
    """
    A restart file holds the columns of the whole domain, ordered by column id, whatever the partitioning of the run
    that wrote it. A rank that computes some of the columns reads their rows, in the order of its column ids.
    """

    FILE_COLUMN_IDS = 10 + np.arange(GPSUM)

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        out = _build_out_dict()
        out["Tsurf"] = 250.0 + np.arange(GPSUM)
        out["subT"] = 250.0 + np.arange(GPSUM)[:, np.newaxis] + np.zeros(NL)
        write_restart_file(
            out,
            {"writebootfile": True, "bootfileout": self.bootfile},
            ColumnDistribution(defaultComm, self.FILE_COLUMN_IDS),
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _load(self, bootfile, column_ids):
        grid = {**_make_grid(len(column_ids)), "column_id": np.asarray(column_ids)}
        OUT, _, _ = init_initial_conditions(
            {"alb_ice": 0.5},
            grid,
            {"bootfilein": bootfile},
            {},
            _make_column(),
            _make_distribution(grid),
            init_with_restart_file=True,
        )
        return OUT

    def test_a_rank_reads_the_rows_of_its_columns(self):
        partitions = {"contiguous": [11, 12, 13], "scattered": [14, 10], "single column": [12]}
        for name, column_ids in partitions.items():
            with self.subTest(name):
                OUT = self._load(self.bootfile, column_ids)

                rows = np.asarray(column_ids) - 10
                np.testing.assert_array_equal(OUT["Tsurf"], 250.0 + rows)
                np.testing.assert_array_equal(OUT["subT"][:, 0], 250.0 + rows)
                self.assertEqual(OUT["subT"].shape, (len(column_ids), NL))


class TestRestartVariableManifest(unittest.TestCase):
    """The writer and the loader must agree on what a restart file contains.

    Both derive it from `ebfm.core.restart.RESTART_VARIABLES`; these tests pin that they cannot
    drift apart, which is the whole point of sharing the manifest.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_writer_writes_exactly_the_manifest_and_the_column_ids(self):
        bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        _write_restart_file(bootfile)

        with Dataset(bootfile) as ncfile:
            self.assertEqual(set(ncfile.variables), {*RESTART_VARIABLES, COLUMN_ID_VARIABLE})

    def test_writer_writes_each_group_at_its_own_shape(self):
        bootfile = Path(self.tmpdir.name) / "restart_test.nc"
        _write_restart_file(bootfile)

        with Dataset(bootfile) as ncfile:
            for var_name in PER_LAYER_VARIABLES:
                with self.subTest(var_name=var_name):
                    self.assertEqual(ncfile.variables[var_name].shape, (GPSUM, NL))
            for var_name in PER_COLUMN_VARIABLES:
                with self.subTest(var_name=var_name):
                    self.assertEqual(ncfile.variables[var_name].shape, (GPSUM,))

    def test_the_two_groups_do_not_overlap(self):
        self.assertEqual(set(PER_LAYER_VARIABLES) & set(PER_COLUMN_VARIABLES), set())
        self.assertEqual(len(RESTART_VARIABLES), len(set(RESTART_VARIABLES)))


class TestOutputConfig(unittest.TestCase):
    """The output options reach the io dict that LOOP_write_to_file reads."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init_io(self, *extra_args):
        """Run init_config with the output directory in the temporary directory and return its io dict."""
        args = parse_cli_args(["--matlab-mesh", str(_MATLAB_MESH), "--output-dir", self._outdir(), *extra_args])
        _, io, _, _ = init_config(TimeConfig(args), GridConfig(args), OutputConfig(args), None, False)
        return io

    def _outdir(self) -> str:
        return str(Path(self.tmpdir.name) / "runs" / "a")

    def test_default_output_dir_is_output_in_working_directory(self):
        output_config = OutputConfig(parse_cli_args(["--matlab-mesh", str(_MATLAB_MESH)]))

        self.assertEqual(output_config.output_dir, Path.cwd() / "Output")

    def test_relative_output_dir_is_relative_to_working_directory(self):
        output_config = OutputConfig(parse_cli_args(["--matlab-mesh", str(_MATLAB_MESH), "--output-dir", "runs/a"]))

        self.assertEqual(output_config.output_dir, Path.cwd() / "runs" / "a")

    def test_output_file_is_named_after_start_time_and_its_directory_is_created(self):
        io = self._init_io("--start-time", "1990-05-01T00:00:00Z", "--end-time", "1990-05-02T00:00:00Z")

        self.assertEqual(io["outfile"], Path(self._outdir()) / "output_1990-05-01T00:00:00Z.nc")
        self.assertTrue(io["outfile"].parent.is_dir())

    def test_existing_output_file_is_not_overwritten(self):
        outfile = self._init_io()["outfile"]
        outfile.write_text("earlier output")

        with self.assertRaises(AssertionError):
            self._init_io()
        self.assertEqual(outfile.read_text(), "earlier output")

    def test_existing_output_file_is_accepted_with_allow_output_overwrite(self):
        outfile = self._init_io()["outfile"]
        outfile.write_text("earlier output")

        self.assertEqual(self._init_io("--allow-output-overwrite")["outfile"], outfile)

    def test_output_fields(self):
        all_names = [field[0] for field in OUTPUT_FIELDS]
        ebm_names = [field[0] for field in EBM_OUTPUT_FIELDS]
        cases = {
            "default": ([], all_names),
            "default, coupled to ICON-Land": (["--couple-to-icon-land"], all_names + ebm_names),
            "selected": (["--output-fields", "smb,subT"], ["smb", "subT"]),
            "skipped": (["--skip-output-fields", "melt"], [name for name in all_names if name != "melt"]),
        }
        for case, (extra_args, expected) in cases.items():
            with self.subTest(case):
                args = parse_cli_args(["--matlab-mesh", str(_MATLAB_MESH), *extra_args])
                self.assertEqual([field[0] for field in OutputConfig(args).output_fields], expected)

    def test_output_dir_untouched_without_output(self):
        self._init_io("--output-fields", "None")
        self.assertFalse(Path(self._outdir()).exists())

        outfile = self._init_io()["outfile"]
        outfile.write_text("earlier output")
        self._init_io("--output-fields", "None")
        self.assertEqual(outfile.read_text(), "earlier output")

    def test_default_output_frequency_is_daily(self):
        io = self._init_io()

        self.assertEqual(io["freqout"], 8)  # time steps of the default PT3H per day

    def test_output_frequency_is_converted_to_time_steps(self):
        cases = {
            "daily, hourly steps": ("P1D", "PT1H", 24),
            "six-hourly, three-hourly steps": ("PT6H", "PT3H", 2),
            "every time step": ("PT3H", "PT3H", 1),
            "weekly, daily steps": ("P1W", "P1D", 7),
        }
        for case, (frequency, time_step, expected) in cases.items():
            with self.subTest(case):
                io = self._init_io("--output-frequency", frequency, "--time-step", time_step)
                self.assertEqual(io["freqout"], expected)


class TestMatlabShadingLookupTable(unittest.TestCase):
    """The shading look-up table must only be pre-computed when shading is enabled.

    Building it is by far the most expensive part of grid initialization (ca. 25 s for
    examples/dem_and_mask.mat), so the test never lets it run: the disabled case skips
    it by design and the enabled case patches the helper and only checks that it is
    called. What the look-up table contains is not affected by this.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init_grid(self, shading_flag):
        args = parse_cli_args(["--matlab-mesh", str(_MATLAB_MESH), shading_flag])
        grid_config = GridConfig(args)
        grid, _, _, _ = init_config(TimeConfig(args), grid_config, OutputConfig(args), Path(self.tmpdir.name), False)
        return init_grid(grid, grid_config, defaultComm)[0]

    def test_shading_disabled_skips_the_lookup_table(self):
        grid = self._init_grid("--no-shading")

        self.assertFalse(grid["has_shading"])
        for key in ("maxgridangle", "az_array", "nr_az_steps", "shading_method"):
            self.assertNotIn(key, grid, f"{key} must not be created when shading is disabled")

    def test_shading_enabled_precomputes_the_lookup_table(self):
        # Swap the helper for a recorder while init_grid runs: this checks that the
        # call happens, without building the (ca. 25 s) look-up table itself.
        with mock.patch.object(INIT, "_precompute_shading_matlab") as precompute:
            grid = self._init_grid("--shading")

        self.assertTrue(grid["has_shading"])
        precompute.assert_called_once()

    def test_lookup_table_is_rejected_in_a_parallel_run(self):
        with self.assertRaises(AssertionError):
            INIT._precompute_shading_matlab({"is_parallel_run": True}, mask_2D=None)


class TestMatlabGridPartitions(unittest.TestCase):
    """The partitions of a MATLAB grid hold contiguous blocks of the serial columns, with their serial geometry."""

    N_PARTITIONS = 3

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.grid_file = Path(self.tmpdir.name) / _MATLAB_MESH.name
        shutil.copy(_MATLAB_MESH, self.grid_file)
        self.partitioning = partition_grid(self.grid_file, self.N_PARTITIONS)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init_grid(self, partition_id=None):
        args = parse_cli_args(["--matlab-mesh", str(self.grid_file), "--no-shading"])
        if partition_id is not None:
            args.partitioning, args.partition_id = self.partitioning, partition_id
        grid_config = GridConfig(args)
        grid, _, _, _ = init_config(TimeConfig(args), grid_config, OutputConfig(args), Path(self.tmpdir.name), False)
        return init_grid(grid, grid_config, defaultComm)[0]

    def test_partitions_make_up_the_serial_grid(self):
        serial = self._init_grid()
        partitions = [self._init_grid(partition_id) for partition_id in range(1, self.N_PARTITIONS + 1)]

        self.assertEqual(
            [len(partition["mask"]) for partition in partitions],
            [len(b) for b in np.array_split(serial["mask"], self.N_PARTITIONS)],
        )
        for key in ("column_id", "x", "y", "z", "lat", "lon", "slope_beta", "slope_gamma"):
            with self.subTest(key=key):
                np.testing.assert_array_equal(np.concatenate([p[key] for p in partitions]), serial[key])
        np.testing.assert_array_equal(np.concatenate([p["ind"][0] for p in partitions]), serial["ind"][0])


class TestElmerGridCoordinates(unittest.TestCase):
    """The columns of a grid built from an Elmer mesh sit at the cell centers of the mesh.

    Without a DEM, a column's elevation is the mean of the z coordinates of its cell's vertices,
    and its slope is that of the plane through them.

    The synthetic mesh lies on the Antarctic Peninsula (EPSG:3031), far from Greenland,
    so coordinates that do not follow the mesh cannot pass by accident.
    """

    _CRS_EPSG = 3031
    _LON = np.array([-65.0, -64.0, -65.0, -64.0])
    _LAT = np.array([-66.0, -66.0, -65.0, -65.0])
    _Z = np.array([100.0, 200.0, 300.0, 400.0])

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mesh = self._make_mesh(self._Z)

    def _make_mesh(self, z_vertices):
        to_mesh_crs = Transformer.from_crs("EPSG:4326", f"EPSG:{self._CRS_EPSG}", always_xy=True)
        x, y = to_mesh_crs.transform(self._LON, self._LAT)
        return TriangleMesh(
            x_vertices=np.asarray(x),
            y_vertices=np.asarray(y),
            z_vertices=z_vertices,
            cell_to_vertex=np.array([[0, 1, 2], [1, 3, 2]]),
            vertex_ids=np.arange(1, 5),
            cell_ids=np.arange(1, 3),
            source_crs_epsg=self._CRS_EPSG,
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init_grid(self, extra_args=()):
        args = parse_cli_args(
            ["--elmer-mesh", self.tmpdir.name, "--elmer-mesh-crs-epsg", str(self._CRS_EPSG), *extra_args]
        )
        grid_config = GridConfig(args)
        grid, _, _, _ = init_config(TimeConfig(args), grid_config, OutputConfig(args), Path(self.tmpdir.name), False)
        with mock.patch.object(INIT, "read_elmer_mesh", return_value=self.mesh):
            return init_grid(grid, grid_config, defaultComm)[0]

    def test_lat_lon_are_the_cell_centers_of_the_mesh(self):
        grid = self._init_grid()

        np.testing.assert_allclose(grid["lat"], np.degrees(self.mesh.lat_cells))
        np.testing.assert_allclose(grid["lon"], np.degrees(self.mesh.lon_cells))
        # Centroids of the two triangles, in degrees east from -180 to 180.
        np.testing.assert_allclose(grid["lat"], [-65.67, -65.33], atol=0.02)
        np.testing.assert_allclose(grid["lon"], [-64.67, -64.33], atol=0.02)

    def test_z_is_the_mean_of_the_vertex_elevations(self):
        grid = self._init_grid()

        np.testing.assert_allclose(grid["z"], [200.0, 300.0])

    def _north_distance(self):
        """Distance (m) of each vertex north of the southernmost ones, along its meridian."""
        _, _, distance = Geod(ellps="WGS84").inv(self._LON, np.full(4, self._LAT.min()), self._LON, self._LAT)
        return distance

    def _east_distance(self):
        """Distance (m) of each vertex east of the westernmost ones, along its parallel."""
        _, _, distance = Geod(ellps="WGS84").inv(np.full(4, self._LON.min()), self._LAT, self._LON, self._LAT)
        return distance

    def test_slope_of_a_plane_rising_to_the_north(self):
        gradient = 0.01
        self.mesh = self._make_mesh(gradient * self._north_distance())
        grid = self._init_grid()

        np.testing.assert_allclose(grid["slope_y"], gradient, rtol=0.02)
        np.testing.assert_allclose(grid["slope_x"], 0.0, atol=0.02 * gradient)
        np.testing.assert_allclose(grid["slope_beta"], np.arctan(gradient), rtol=0.02)
        np.testing.assert_allclose(grid["slope_gamma"], 0.0, atol=0.02)

    def test_slope_of_a_plane_rising_to_the_east(self):
        gradient = 0.01
        self.mesh = self._make_mesh(gradient * self._east_distance())
        grid = self._init_grid()

        np.testing.assert_allclose(grid["slope_x"], gradient, rtol=0.02)
        np.testing.assert_allclose(grid["slope_y"], 0.0, atol=0.02 * gradient)

    def test_flat_mesh_has_exactly_zero_slopes(self):
        self.mesh = self._make_mesh(np.zeros(4))
        grid = self._init_grid()

        for slope_field in ("slope_x", "slope_y", "slope_beta", "slope_gamma"):
            self.assertTrue(np.all(grid[slope_field] == 0.0), slope_field)

    def test_lat_lon_are_the_same_with_a_dem(self):
        with mock.patch.object(INIT, "read_dem", return_value=np.zeros(2)):
            grid = self._init_grid(["--netcdf-dem-mesh", str(Path(self.tmpdir.name) / "dem.nc")])

        np.testing.assert_allclose(grid["lat"], np.degrees(self.mesh.lat_cells))
        np.testing.assert_allclose(grid["lon"], np.degrees(self.mesh.lon_cells))


class TestSlopeAzimuth(unittest.TestCase):
    """
    slope_gamma for slopes along the grid axes, where one gradient component is exactly zero.

    An exactly east- or west-facing cell used to get the azimuth of the opposite direction.
    """

    def test_every_sign_combination(self):
        # (slope_x, slope_y): expected azimuth; a surface faces downhill
        expected = {
            (-1.0, -1.0): -3 * np.pi / 4,  # north-east
            (-1.0, 0.0): -np.pi / 2,  # east
            (-1.0, 1.0): -np.pi / 4,  # south-east
            (0.0, -1.0): np.pi,  # north
            (0.0, 0.0): 0.0,  # flat
            (0.0, 1.0): 0.0,  # south
            (1.0, -1.0): 3 * np.pi / 4,  # north-west
            (1.0, 0.0): np.pi / 2,  # west
            (1.0, 1.0): np.pi / 4,  # south-west
        }
        for (slope_x, slope_y), gamma in expected.items():
            with self.subTest(slope_x=slope_x, slope_y=slope_y):
                result = INIT.slope_azimuth(np.array([slope_x]), np.array([slope_y]))
                np.testing.assert_allclose(result, gamma, rtol=0, atol=1e-15)

    def test_matches_arctan2(self):
        slope_x = np.array([0.3, -0.3, 0.3, -0.3, 0.3, -0.3, 0.0, 0.0, -0.0, 0.3, -0.3])
        slope_y = np.array([0.2, 0.2, -0.2, -0.2, 0.0, 0.0, 0.2, -0.2, -0.2, -0.0, -0.0])
        np.testing.assert_array_equal(INIT.slope_azimuth(slope_x, slope_y), np.arctan2(slope_x, slope_y))

    def test_east_and_west_facing_match_their_limits(self):
        for slope_x in (0.3, -0.3):
            with self.subTest(slope_x=slope_x):
                eps = 1e-12
                gamma = INIT.slope_azimuth(np.array([slope_x] * 4), np.array([eps, 0.0, -0.0, -eps]))
                np.testing.assert_allclose(gamma, np.sign(slope_x) * np.pi / 2, rtol=0, atol=1e-10)

    def test_flat_is_zero(self):
        gamma = INIT.slope_azimuth(np.array([0.0, -0.0, 0.0, -0.0]), np.array([0.0, 0.0, -0.0, -0.0]))
        np.testing.assert_array_equal(gamma, 0.0)


if __name__ == "__main__":
    unittest.main()
