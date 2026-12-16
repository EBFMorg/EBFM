# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This file was generated with the help of AI tools.

import argparse
import unittest
import io
import os
import shutil
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from ebfm.core.cli import (
    _COMMAND_LINE_ONLY_KEYS,
    _config_file_sections,
    build_parser,
    CliDefaults,
    ConfigPriority,
    config_file_from_args,
    extract_active_coupling_features,
    mpi_launcher_size,
    parse_cli_args,
    validate_forcing_parallel_compat,
    validate_grid_parallel_compat,
    validate_output_frequency_time_step_compat,
    validate_partition_count,
    validate_restart_parallel_compat,
    validate_shading_parallel_compat,
    validate_shading_coupling_compat,
    resolve_partitioning,
)

from ebfm.core.comm import mpi_available
from ebfm.core.grid import GridInputType
from ebfm.core.config import FieldValidationLevel, Calendar, TimeConfig, iso8601

# Minimal valid args for each primary grid type.
_MATLAB = ["--matlab-mesh", "mesh.mat"]
_ELMER = ["--elmer-mesh", "mesh/", "--elmer-mesh-crs-epsg", "3413"]
_CARRA2 = ["--netcdf-mesh", "mesh.nc"]


def _parse(*extra: str, base: list[str] = _MATLAB):
    """Call parse_cli_args with base grid args plus any extras."""
    return parse_cli_args(list(base) + list(extra))


class TestPrimaryGridMutualExclusion(unittest.TestCase):
    """Exactly one primary grid option must be provided."""

    def test_matlab_mesh_accepted(self):
        args = parse_cli_args(_MATLAB)
        self.assertEqual(args.matlab_mesh, Path("mesh.mat"))

    def test_elmer_mesh_accepted(self):
        args = parse_cli_args(_ELMER)
        self.assertEqual(args.elmer_mesh, Path("mesh/"))

    def test_carra2_mesh_accepted(self):
        args = parse_cli_args(_CARRA2)
        self.assertEqual(args.netcdf_mesh, Path("mesh.nc"))

    def test_no_grid_option_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            parse_cli_args([])
        self.assertEqual(ctx.exception.code, 2)

    def test_two_grid_options_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            parse_cli_args(_MATLAB + _ELMER)
        self.assertEqual(ctx.exception.code, 2)

    def test_two_grid_options_rejected_matlab_carra(self):
        with self.assertRaises(SystemExit) as ctx:
            parse_cli_args(_MATLAB + _CARRA2)
        self.assertEqual(ctx.exception.code, 2)


class TestFillMissingElevation(unittest.TestCase):
    """--fill-missing-elevation is opt-in and only valid with --netcdf-mesh."""

    def test_off_by_default(self):
        args = parse_cli_args(_CARRA2)
        self.assertFalse(args.fill_missing_elevation)

    def test_accepted_with_netcdf_mesh(self):
        args = parse_cli_args(_CARRA2 + ["--fill-missing-elevation"])
        self.assertTrue(args.fill_missing_elevation)

    def test_rejected_without_netcdf_mesh(self):
        for base in (_MATLAB, _ELMER):
            with self.subTest(base=base[0]):
                with self.assertRaises(SystemExit) as ctx:
                    parse_cli_args(base + ["--fill-missing-elevation"])
                self.assertEqual(ctx.exception.code, 2)


class TestElmerMeshConstraints(unittest.TestCase):
    """Constraints specific to --elmer-mesh."""

    def test_elmer_mesh_without_crs_epsg_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            parse_cli_args(["--elmer-mesh", "mesh/"])
        self.assertEqual(ctx.exception.code, 2)

    def test_elmer_mesh_crs_epsg_3413_accepted(self):
        args = parse_cli_args(["--elmer-mesh", "mesh/", "--elmer-mesh-crs-epsg", "3413"])
        self.assertEqual(args.elmer_mesh_crs_epsg, 3413)

    def test_elmer_mesh_crs_epsg_3031_accepted(self):
        args = parse_cli_args(["--elmer-mesh", "mesh/", "--elmer-mesh-crs-epsg", "3031"])
        self.assertEqual(args.elmer_mesh_crs_epsg, 3031)

    def test_elmer_mesh_crs_epsg_invalid_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            parse_cli_args(["--elmer-mesh", "mesh/", "--elmer-mesh-crs-epsg", "4326"])
        self.assertEqual(ctx.exception.code, 2)


class TestDefaults(unittest.TestCase):
    """Verify default values match CliDefaults."""

    def setUp(self):
        self.args = parse_cli_args(_MATLAB)

    def test_start_time_default(self):
        expected = iso8601(CliDefaults.START_TIME.value)
        self.assertEqual(self.args.start_time, expected)

    def test_end_time_default(self):
        expected = iso8601(CliDefaults.END_TIME.value)
        self.assertEqual(self.args.end_time, expected)

    def test_time_step_default(self):
        self.assertEqual(self.args.time_step, CliDefaults.TIME_STEP_SIZE.value)

    def test_log_level_default(self):
        self.assertEqual(self.args.log_level_console, CliDefaults.LOG_LEVEL_CONSOLE.value)

    def test_component_name_default(self):
        self.assertEqual(self.args.component_name, CliDefaults.COMPONENT_NAME.value)

    def test_local_group_label_defaults_to_component_name(self):
        self.assertEqual(self.args.local_group_label, self.args.component_name)

    def test_field_validation_level_default(self):
        self.assertEqual(self.args.field_validation_level, FieldValidationLevel.FATAL.value)

    def test_with_numba_default_false(self):
        self.assertFalse(self.args.with_numba)

    def test_numba_threads_default_none(self):
        self.assertIsNone(self.args.numba_threads)

    def test_with_gpu_default_false(self):
        self.assertFalse(self.args.with_gpu)

    def test_gpu_vendor_default_auto(self):
        self.assertEqual(self.args.gpu_vendor, "auto")

    def test_no_coupling_by_default(self):
        self.assertFalse(self.args.couple_to_elmer_ice)
        self.assertFalse(self.args.couple_to_icon_atmo)
        self.assertFalse(self.args.couple_to_icon_land)

    def test_netcdf_dem_mesh_default_none(self):
        self.assertIsNone(self.args.netcdf_dem_mesh)

    def test_random_seed_default_none(self):
        self.assertIsNone(self.args.random_seed)

    def test_output_defaults(self):
        self.assertEqual(self.args.output_dir, Path("Output"))
        self.assertFalse(self.args.allow_output_overwrite)
        self.assertEqual(self.args.output_frequency, timedelta(days=1))


class TestOutputOptions(unittest.TestCase):
    """--output-dir / --output-frequency parsing and checks."""

    def test_custom_values_accepted(self):
        args = _parse("--output-dir", "/scratch/run1", "--output-frequency", "PT6H")
        self.assertEqual(args.output_dir, Path("/scratch/run1"))
        self.assertEqual(args.output_frequency, timedelta(hours=6))

    def test_frequency_other_than_positive_fixed_duration_rejected(self):
        cases = {
            "integer": "8",
            "float": "1.5",
            "word": "daily",
            "zero": "PT0S",
            "negative": "-P1D",
            "months vary in length": "P1M",
            "years vary in length": "P1Y",
        }
        for case, value in cases.items():
            with self.subTest(case, value=value):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    _parse("--output-frequency", value)

    def test_frequency_must_be_multiple_of_time_step(self):
        cases = {
            "equal to time step": ("PT3H", "PT3H", True),
            "multiple of time step": ("P1D", "PT3H", True),
            "not a multiple": ("PT4H", "PT3H", False),
            "shorter than time step": ("PT1H", "PT3H", False),
        }
        for case, (frequency, time_step, accepted) in cases.items():
            with self.subTest(case, frequency=frequency, time_step=time_step):
                args = _parse("--output-frequency", frequency, "--time-step", time_step)
                time_config = TimeConfig(args)
                if accepted:
                    validate_output_frequency_time_step_compat(args, time_config)
                else:
                    with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                        validate_output_frequency_time_step_compat(args, time_config)


class TestGpuOptions(unittest.TestCase):
    """--with-gpu / --gpu-vendor parsing and compatibility checks."""

    def test_with_gpu_accepted(self):
        args = _parse("--with-gpu")
        self.assertTrue(args.with_gpu)

    def test_gpu_vendor_accepted(self):
        args = _parse("--with-gpu", "--gpu-vendor", "nvidia")
        self.assertEqual(args.gpu_vendor, "nvidia")

    def test_gpu_vendor_invalid_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse("--with-gpu", "--gpu-vendor", "intel")
        self.assertEqual(ctx.exception.code, 2)

    def test_with_gpu_and_with_numba_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse("--with-gpu", "--with-numba")
        self.assertEqual(ctx.exception.code, 2)

    def test_gpu_vendor_without_with_gpu_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse("--gpu-vendor", "nvidia")
        self.assertEqual(ctx.exception.code, 2)


class TestRestartInitGeometry(unittest.TestCase):
    """--restart-init-geometry chooses between the mask and elevation of the restart file and those of the mesh."""

    _RESTART = ["--restart-dir", "restart/", "--restart-init"]

    def test_both_choices_accepted_with_restart_init(self):
        for choice in ("restart", "mesh"):
            with self.subTest(choice):
                args = _parse(*self._RESTART, "--restart-init-geometry", choice, base=_ELMER)
                self.assertEqual(args.restart_init_geometry, choice)

    def test_no_choice_by_default(self):
        self.assertIsNone(_parse(*self._RESTART).restart_init_geometry)

    def test_unknown_choice_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse(*self._RESTART, "--restart-init-geometry", "dem")
        self.assertEqual(ctx.exception.code, 2)

    def test_rejected_without_restart_init(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse("--restart-init-geometry", "restart")
        self.assertEqual(ctx.exception.code, 2)

    def test_restart_rejected_on_grids_with_a_2d_elevation_field(self):
        # Slopes, shading and the output elevation of these grids come from a 2-D field restart files lack.
        for name, base in {"--matlab-mesh": _MATLAB, "--netcdf-mesh": _CARRA2}.items():
            with self.subTest(name):
                with self.assertRaises(SystemExit) as ctx:
                    _parse(*self._RESTART, "--restart-init-geometry", "restart", base=base)
                self.assertEqual(ctx.exception.code, 2)

    def test_restart_accepted_on_an_elmer_mesh(self):
        args = _parse(*self._RESTART, "--restart-init-geometry", "restart", base=_ELMER)
        self.assertEqual(args.restart_init_geometry, "restart")

    def test_mesh_accepted_on_every_grid(self):
        for name, base in {"--matlab-mesh": _MATLAB, "--netcdf-mesh": _CARRA2, "--elmer-mesh": _ELMER}.items():
            with self.subTest(name):
                args = _parse(*self._RESTART, "--restart-init-geometry", "mesh", base=base)
                self.assertEqual(args.restart_init_geometry, "mesh")


class TestMpiLauncherWithoutMpi4py(unittest.TestCase):
    """Started by an MPI launcher on several processes, EBFM needs mpi4py; otherwise every process runs serially."""

    def _parse(self, environment: dict, mpi_available: bool):
        with patch.dict(os.environ), patch("ebfm.core.cli.mpi_available", mpi_available):
            for variable in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
                os.environ.pop(variable, None)
            os.environ.update(environment)
            self.assertEqual(mpi_launcher_size(), int(next(iter(environment.values()), 1)))
            return parse_cli_args(_MATLAB)

    def test_several_processes_without_mpi4py_rejected(self):
        for environment in ({"OMPI_COMM_WORLD_SIZE": "4"}, {"PMI_SIZE": "2"}):
            with self.subTest(environment=environment), self.assertRaises(SystemExit) as ctx:
                self._parse(environment, mpi_available=False)
            self.assertEqual(ctx.exception.code, 2)

    def test_single_process_without_mpi4py_ok(self):
        for environment in ({}, {"OMPI_COMM_WORLD_SIZE": "1"}):
            with self.subTest(environment=environment):
                self._parse(environment, mpi_available=False)  # must not raise

    def test_several_processes_with_mpi4py_ok(self):
        self._parse({"OMPI_COMM_WORLD_SIZE": "4"}, mpi_available=True)  # must not raise


class TestCheckGridDistribution(unittest.TestCase):
    def test_enabled_by_default(self):
        self.assertTrue(_parse().check_grid_distribution)

    def test_disabled_when_negated(self):
        self.assertFalse(_parse("--no-check-grid-distribution").check_grid_distribution)


class TestLocalGroupLabel(unittest.TestCase):
    """--local-group-label overrides the default derived from --component-name."""

    @unittest.skipUnless(mpi_available, "requires MPI (pip install 'ebfm[mpi]')")
    def test_explicit_local_group_label(self):
        args = _parse("--local-group-label", "my-group")
        self.assertEqual(args.local_group_label, "my-group")

    def test_custom_component_name_propagates_to_local_group_label(self):
        args = _parse("--component-name", "ebfm-north")
        self.assertEqual(args.local_group_label, "ebfm-north")


class TestShadingOption(unittest.TestCase):
    """--shading / --no-shading are optional; absence means SUPPRESS (not present in namespace)."""

    def test_shading_not_present_by_default(self):
        args = _parse()
        self.assertFalse(hasattr(args, "shading"))

    def test_shading_true_when_explicit(self):
        args = _parse("--shading")
        self.assertTrue(args.shading)

    def test_shading_false_when_negated(self):
        args = _parse("--no-shading")
        self.assertFalse(args.shading)


class TestCouplingOptions(unittest.TestCase):
    """Coupling flags and their parsing."""

    def test_couple_to_elmer_ice(self):
        args = _parse("--couple-to-elmer-ice")
        self.assertTrue(args.couple_to_elmer_ice)

    def test_couple_to_icon_atmo(self):
        args = _parse("--couple-to-icon-atmo")
        self.assertTrue(args.couple_to_icon_atmo)
        self.assertFalse(args.couple_to_icon_land)

    def test_couple_to_icon_land(self):
        args = _parse("--couple-to-icon-land")
        self.assertTrue(args.couple_to_icon_land)
        self.assertFalse(args.couple_to_icon_atmo)

    def test_couple_to_icon_prefix_is_ambiguous(self):
        # '--couple-to-icon' used to be accepted as an abbreviation of '--couple-to-icon-atmo';
        # with '--couple-to-icon-land' it is ambiguous and must be rejected.
        with self.assertRaises(SystemExit) as ctx:
            _parse("--couple-to-icon")
        self.assertEqual(ctx.exception.code, 2)

    def test_fake_coupling(self):
        args = _parse("--fake-coupling")
        self.assertTrue(args.fake_coupling)

    def test_field_validation_level_warning(self):
        args = _parse("--field-validation-level", "WARNING")
        self.assertEqual(args.field_validation_level, FieldValidationLevel.WARNING.value)

    def test_field_validation_level_silent(self):
        args = _parse("--field-validation-level", "SILENT")
        self.assertEqual(args.field_validation_level, FieldValidationLevel.SILENT.value)

    def test_invalid_field_validation_level_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            _parse("--field-validation-level", "INVALID")
        self.assertEqual(ctx.exception.code, 2)


class TestExtractActiveCouplingFeatures(unittest.TestCase):
    """extract_active_coupling_features returns CLI flag names for active coupling."""

    def test_no_coupling(self):
        args = _parse()
        self.assertEqual(extract_active_coupling_features(args), [])

    def test_couple_to_elmer_ice(self):
        args = _parse("--couple-to-elmer-ice")
        self.assertIn("--couple-to-elmer-ice", extract_active_coupling_features(args))

    def test_couple_to_icon_atmo(self):
        args = _parse("--couple-to-icon-atmo")
        self.assertIn("--couple-to-icon-atmo", extract_active_coupling_features(args))

    def test_couple_to_icon_land(self):
        args = _parse("--couple-to-icon-land")
        self.assertIn("--couple-to-icon-land", extract_active_coupling_features(args))

    def test_coupler_config(self):
        args = _parse("--coupler-config", "coupler.yaml")
        self.assertIn("--coupler-config", extract_active_coupling_features(args))

    def test_multiple_coupling_flags(self):
        args = _parse("--couple-to-elmer-ice", "--couple-to-icon-atmo", "--couple-to-icon-land")
        features = extract_active_coupling_features(args)
        self.assertIn("--couple-to-elmer-ice", features)
        self.assertIn("--couple-to-icon-atmo", features)
        self.assertIn("--couple-to-icon-land", features)


class TestValidateShadingCouplingCompat(unittest.TestCase):
    """validate_shading_coupling_compat raises a CLI error when shading + coupling are both on."""

    def _make_configs(self, use_shading: bool, defines_coupling: bool):
        grid_config = MagicMock()
        grid_config.use_shading = use_shading
        coupling_config = MagicMock()
        coupling_config.defines_coupling.return_value = defines_coupling
        return grid_config, coupling_config

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def test_no_shading_no_coupling_ok(self):
        grid, coupling = self._make_configs(use_shading=False, defines_coupling=False)
        validate_shading_coupling_compat(grid, coupling)  # must not raise

    def test_shading_without_coupling_ok(self):
        grid, coupling = self._make_configs(use_shading=True, defines_coupling=False)
        validate_shading_coupling_compat(grid, coupling)  # must not raise

    def test_coupling_without_shading_ok(self):
        grid, coupling = self._make_configs(use_shading=False, defines_coupling=True)
        validate_shading_coupling_compat(grid, coupling)  # must not raise

    def test_shading_with_coupling_rejected(self):
        grid, coupling = self._make_configs(use_shading=True, defines_coupling=True)
        with self.assertRaises(SystemExit) as ctx:
            validate_shading_coupling_compat(grid, coupling)
        self.assertEqual(ctx.exception.code, 2)


class TestValidateShadingParallelCompat(unittest.TestCase):
    """validate_shading_parallel_compat raises a CLI error when shading is on in a run on several ranks."""

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def _validate(self, use_shading: bool, comm_size: int):
        validate_shading_parallel_compat(MagicMock(use_shading=use_shading), MagicMock(size=comm_size))

    def test_shading_on_single_rank_ok(self):
        self._validate(use_shading=True, comm_size=1)  # must not raise

    def test_no_shading_on_several_ranks_ok(self):
        self._validate(use_shading=False, comm_size=4)  # must not raise

    def test_shading_on_several_ranks_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self._validate(use_shading=True, comm_size=4)
        self.assertEqual(ctx.exception.code, 2)


class TestValidateGridParallelCompat(unittest.TestCase):
    """validate_grid_parallel_compat rejects a NetCDF grid on several ranks."""

    # name: (grid_type, whether it is rejected on several ranks)
    _CASES = {
        "--matlab-mesh": (GridInputType.MATLAB, False),
        "--netcdf-mesh": (GridInputType.NETCDF, True),
        "--elmer-mesh": (GridInputType.ELMER, False),
        "--elmer-mesh --netcdf-dem-mesh": (GridInputType.CUSTOM, False),
        "--elmer-mesh --netcdf-dem-mesh-unstructured": (GridInputType.ELMERXIOS, False),
    }

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def _validate(self, grid_type, comm_size: int):
        validate_grid_parallel_compat(MagicMock(grid_type=grid_type), MagicMock(size=comm_size))

    def test_single_rank_ok(self):
        for name, (grid_type, _) in self._CASES.items():
            with self.subTest(name):
                self._validate(grid_type, comm_size=1)  # must not raise

    def test_several_ranks(self):
        for name, (grid_type, rejected) in self._CASES.items():
            with self.subTest(name):
                if not rejected:
                    self._validate(grid_type, comm_size=4)  # must not raise
                else:
                    stderr = io.StringIO()
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                        self._validate(grid_type, comm_size=4)
                    self.assertEqual(ctx.exception.code, 2)
                    error = stderr.getvalue().splitlines()[-1]
                    self.assertIn(f"error: {name} ", error)
                    self.assertIn("Only --matlab-mesh and --elmer-mesh", error)


class TestValidateForcingParallelCompat(unittest.TestCase):
    """validate_forcing_parallel_compat raises a CLI error when forcing files are read in a run on several ranks."""

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def _validate(self, forcing_dir, comm_size: int):
        args = _parse(*(["--forcing-dir", forcing_dir] if forcing_dir else []))
        validate_forcing_parallel_compat(args, MagicMock(size=comm_size))

    def test_forcing_on_single_rank_ok(self):
        self._validate(forcing_dir="forcing/", comm_size=1)  # must not raise

    def test_no_forcing_on_several_ranks_ok(self):
        self._validate(forcing_dir=None, comm_size=4)  # must not raise

    def test_forcing_on_several_ranks_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self._validate(forcing_dir="forcing/", comm_size=4)
        self.assertEqual(ctx.exception.code, 2)


class TestValidateRestartParallelCompat(unittest.TestCase):
    """validate_restart_parallel_compat raises a CLI error when restart files are used in a run on several ranks."""

    _RESTART_ARGS = {
        "--restart-dir": ["--restart-dir", "restart/"],
        "--restart-init": ["--restart-init"],
        "--restart-dir --restart-init": ["--restart-dir", "restart/", "--restart-init"],
    }

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def _validate(self, restart_args, comm_size: int, base: list[str] = _MATLAB):
        validate_restart_parallel_compat(_parse(*restart_args, base=base), MagicMock(size=comm_size))

    def test_restart_on_single_rank_ok(self):
        for name, restart_args in self._RESTART_ARGS.items():
            with self.subTest(name):
                self._validate(restart_args, comm_size=1)  # must not raise

    def test_no_restart_on_several_ranks_ok(self):
        self._validate([], comm_size=4)  # must not raise

    def test_restart_on_several_ranks_rejected(self):
        for name, restart_args in self._RESTART_ARGS.items():
            with self.subTest(name), self.assertRaises(SystemExit) as ctx:
                self._validate(restart_args, comm_size=4)
            self.assertEqual(ctx.exception.code, 2)

    def test_restart_on_several_ranks_rejected_for_elmer_mesh(self):
        """An Elmer mesh runs on several ranks, but without restart files."""
        for name, restart_args in self._RESTART_ARGS.items():
            with self.subTest(name), self.assertRaises(SystemExit) as ctx:
                self._validate(restart_args, comm_size=4, base=_ELMER + ["--netcdf-dem-mesh", "dem.nc"])
            self.assertEqual(ctx.exception.code, 2)


class TestValidatePartitionCount(unittest.TestCase):
    """The partitioning of the grid needs one MPI rank per partition."""

    def setUp(self):
        # Ensure _parser is set by running a valid parse first.
        parse_cli_args(_MATLAB)

    def _validate(self, is_partitioned=True, num_partitions=4, comm_size=4):
        grid_config = MagicMock(is_partitioned=is_partitioned, num_partitions=num_partitions)
        validate_partition_count(grid_config, MagicMock(size=comm_size))

    def test_one_rank_per_partition_ok(self):
        self._validate()  # must not raise

    def test_grid_that_is_not_partitioned_ok(self):
        self._validate(is_partitioned=False, num_partitions=1)  # must not raise

    def test_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self._validate(num_partitions=128)
        self.assertEqual(ctx.exception.code, 2)


class TestResolvePartitioning(unittest.TestCase):
    """On N MPI ranks, a run on an Elmer mesh MESH uses its partitioning MESH/partitioning.N, created with
    --create-partitioning."""

    ELMER_MESH = Path(__file__).parents[1] / "data" / "elmer_mesh" / "MESH"

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mesh = Path(self.tmpdir.name) / "MESH"
        shutil.copytree(self.ELMER_MESH, self.mesh)
        self.mesh_args = [
            "--elmer-mesh",
            str(self.mesh),
            "--elmer-mesh-crs-epsg",
            "3413",
            "--netcdf-dem-mesh",
            "dem.nc",
        ]
        self.partitioning = self.mesh / "partitioning.3"
        self.logger = MagicMock()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _resolve(self, *extra_args, grid_args=None, comm_size=3, rank=0):
        args = parse_cli_args([*(self.mesh_args if grid_args is None else grid_args), *extra_args])
        comm = MagicMock(size=comm_size, rank=rank, bcast=lambda value, root: value)
        resolve_partitioning(args, comm, self.logger)
        return args

    def test_missing_partitioning_rejected_with_a_pointer_to_create_partitioning(self):
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()) as stderr:
            self._resolve()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn(str(self.partitioning), stderr.getvalue())
        self.assertIn("--create-partitioning", stderr.getvalue())
        self.assertFalse(self.partitioning.exists())

    def test_existing_partitioning_is_used(self):
        self.partitioning.mkdir()

        args = self._resolve()

        self.assertEqual(args.partitioning, self.partitioning)
        self.assertEqual(list(self.partitioning.iterdir()), [])

    def test_missing_partitioning_is_created_with_create_partitioning(self):
        args = self._resolve("--create-partitioning")

        self.assertEqual(args.partitioning, self.partitioning)
        for partition_id in (1, 2, 3):
            for suffix in ("header", "nodes", "elements"):
                self.assertTrue((self.partitioning / f"part.{partition_id}.{suffix}").is_file())

    def test_creation_error_stops_the_run(self):
        """An error of rank 0 reaches every rank, here too few elements for the partitions."""
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()) as stderr:
            self._resolve("--create-partitioning", comm_size=100_000)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("Could not create the partitioning", stderr.getvalue())

    def test_rank_computes_partition_rank_plus_1(self):
        self.partitioning.mkdir()

        self.assertEqual(self._resolve(rank=2).partition_id, 3)

    def test_partitioned_mesh_requires_netcdf_dem_mesh(self):
        """The elevations of the mesh nodes are only read for the whole mesh."""
        grid_args = ["--elmer-mesh", str(self.mesh), "--elmer-mesh-crs-epsg", "3413"]
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()) as stderr:
            self._resolve("--create-partitioning", grid_args=grid_args)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--netcdf-dem-mesh", stderr.getvalue())
        self.assertFalse(self.partitioning.exists())

    def test_single_rank_reads_the_whole_mesh(self):
        self.assertIsNone(self._resolve(comm_size=1).partitioning)

    def test_structured_grids_are_not_partitioned(self):
        """EBFM splits a MATLAB grid over the ranks; validate_grid_parallel_compat rejects a NetCDF grid there."""
        for grid_args in (_MATLAB, _CARRA2):
            with self.subTest(grid_args[0]):
                self.assertIsNone(self._resolve("--create-partitioning", grid_args=grid_args).partitioning)


class TestCliCalendarArgument(unittest.TestCase):
    def test_calendar_default(self):
        args = parse_cli_args(_MATLAB)
        self.assertEqual(args.calendar, CliDefaults.CALENDAR.value)

    def test_calendar_accepts_all_supported_values(self):
        for calendar in Calendar:
            args = parse_cli_args(_MATLAB + ["--calendar", calendar.value])
            self.assertEqual(args.calendar, calendar.value)

    def test_calendar_rejects_invalid_value(self):
        with self.assertRaises(SystemExit):
            parse_cli_args(_MATLAB + ["--calendar", "invalid_calendar"])


class TestConfigFile(unittest.TestCase):
    """--config-file sets arguments from a TOML file."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ebfm.toml"

    def _parse(self, content: str, *cli: str):
        self.path.write_text(content)
        return parse_cli_args(["--config-file", str(self.path), *cli])

    def _assert_rejected(self, content: str, *cli: str) -> str:
        """Assert that parsing exits with status 2 and return the error message."""
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(stderr):
            self._parse(content, *cli)
        self.assertEqual(ctx.exception.code, 2)
        return stderr.getvalue()

    def test_file_sets_arguments(self):
        args = self._parse(
            "[mesh.matlab]\n"
            'matlab-mesh = "mesh.mat"\n'
            "[physics]\n"
            "shading = false\n"
            "[output]\n"
            "allow-output-overwrite = true\n"
            "[time]\n"
            'start-time = "1990-05-01T00:00:00"\n'
            "[performance]\n"
            "numba-threads = 2\n"
        )
        self.assertEqual(args.matlab_mesh, Path("mesh.mat"))
        self.assertEqual(args.start_time, "1990-05-01T00:00:00")
        self.assertEqual(args.numba_threads, 2)
        self.assertFalse(args.shading)
        self.assertTrue(args.allow_output_overwrite)

    def test_unset_arguments_keep_their_defaults(self):
        args = self._parse('[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n')
        self.assertEqual(args.end_time, iso8601(CliDefaults.END_TIME.value))
        self.assertFalse(args.with_gpu)

    def test_file_and_command_line_combine(self):
        args = self._parse('[time]\nstart-time = "1990-05-01T00:00:00"\n', *_MATLAB)
        self.assertEqual(args.matlab_mesh, Path("mesh.mat"))
        self.assertEqual(args.start_time, "1990-05-01T00:00:00")

    # name: (file content, command line, dest, value on the command line)
    _DIFFERENT_VALUES = {
        "value": (
            '[time]\nstart-time = "1990-05-01T00:00:00"\n',
            _MATLAB + ["--start-time", "1991-05-01T00:00:00"],
            "start_time",
            "1991-05-01T00:00:00",
        ),
        "value in --option=value form": (
            "[diagnostics]\nrandom-seed = 1\n",
            _MATLAB + ["--random-seed=-2"],
            "random_seed",
            -2,
        ),
        "flag switched on": (
            "[output]\nallow-output-overwrite = false\n",
            _MATLAB + ["--allow-output-overwrite"],
            "allow_output_overwrite",
            True,
        ),
        "flag switched off": ("[performance]\nwith-gpu = true\n", _MATLAB + ["--no-with-gpu"], "with_gpu", False),
        "same mesh option": (
            '[mesh.matlab]\nmatlab-mesh = "other.mat"\n',
            _MATLAB,
            "matlab_mesh",
            Path("mesh.mat"),
        ),
        "other mesh option": ('[mesh.netcdf]\nnetcdf-mesh = "mesh.nc"\n', _MATLAB, "netcdf_mesh", None),
    }

    def test_command_line_overrides_file_by_default(self):
        for name, (content, cli, dest, expected) in self._DIFFERENT_VALUES.items():
            with self.subTest(name):
                self.assertEqual(getattr(self._parse(content, *cli), dest), expected)

    @patch("ebfm.core.cli.CONFIG_PRIORITY", ConfigPriority.NONE)
    def test_different_values_rejected_without_priority(self):
        for name, (content, cli, *_) in self._DIFFERENT_VALUES.items():
            with self.subTest(name):
                self.assertIn("disagree", self._assert_rejected(content, *cli))

    def test_same_value_in_file_and_on_command_line_accepted(self):
        cases = {
            "value": ('[time]\nstart-time = "1990-05-01T00:00:00"\n', ["--start-time", "1990-05-01T00:00:00"]),
            "converted value": ('[output]\noutput-frequency = "P1D"\n', ["--output-frequency", "PT24H"]),
            "flag": ("[performance]\nwith-gpu = true\n", ["--with-gpu"]),
            "negated flag": ("[physics]\nshading = false\n", ["--no-shading"]),
            "mesh": ('[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n', []),
        }
        for priority in ConfigPriority:
            for name, (content, cli) in cases.items():
                with self.subTest(name, priority=priority), patch("ebfm.core.cli.CONFIG_PRIORITY", priority):
                    self._parse(content, *_MATLAB, *cli)

    def test_invalid_file_rejected(self):
        cases = {
            "unknown key": "[time]\nfoo = 1\n",
            "key with leading dashes": '[time]\n"--start-time" = "1990-05-01T00:00:00"\n',
            "help": "help = true\n",
            "version": "version = true\n",
            "nested config file": 'config-file = "other.toml"\n',
            "config file out": 'config-file-out = "other.toml"\n',
            "dry run": "dry-run = true\n",
            "flag not a boolean": "[performance]\nwith-gpu = 1\n",
            "value a boolean": "[performance]\nnumba-threads = true\n",
            "value a list": "[performance]\nnumba-threads = [1, 2]\n",
            "unquoted time": "[time]\nstart-time = 1990-05-01T00:00:00\n",
            "invalid choice": '[time]\ncalendar = "julian"\n',
            "invalid type": '[performance]\nnumba-threads = "two"\n',
            "two meshes": '[mesh.netcdf]\nnetcdf-mesh = "a.nc"\n[mesh.elmer]\nelmer-mesh = "b"\n',
            "invalid TOML": "[mesh.matlab]\nmatlab-mesh\n",
        }
        for name, content in cases.items():
            with self.subTest(name):
                self.assertIn(f"--config-file {self.path}:", self._assert_rejected(content, *_MATLAB))

    def test_keys_only_in_their_tables(self):
        cases = {
            "key at the top level": (
                'start-time = "1990-05-01T00:00:00"\n',
                "'start-time' must be in the table [time], not at the top level",
            ),
            "key in another table": (
                '[output]\nstart-time = "1990-05-01T00:00:00"\n',
                "'start-time' must be in the table [time], not in the table [output]",
            ),
            "mesh key in the parent table": (
                '[mesh]\nmatlab-mesh = "mesh.mat"\n',
                "'matlab-mesh' must be in the table [mesh.matlab], not in the table [mesh]",
            ),
            "unknown table": ('[foo]\nstart-time = "1990-05-01T00:00:00"\n', "unknown table [foo]"),
            "unknown subtable": ('[mesh.foo]\nmatlab-mesh = "mesh.mat"\n', "unknown table [mesh.foo]"),
            "table of the default section": ("[options]\nhelp = true\n", "unknown table [options]"),
        }
        for name, (content, message) in cases.items():
            with self.subTest(name):
                self.assertIn(message, self._assert_rejected(content, *_MATLAB))

    def test_missing_file_rejected(self):
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(stderr):
            parse_cli_args(["--config-file", str(self.path)])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn(str(self.path), stderr.getvalue())

    def test_checks_apply_to_arguments_from_file(self):
        message = self._assert_rejected('[mesh.elmer]\nelmer-mesh = "mesh/"\n')
        self.assertIn("--elmer-mesh-crs-epsg is required", message)


def _raise_value_error(message: str):
    raise ValueError(message)


class TestConfigFileFromArgs(unittest.TestCase):
    """config_file_from_args writes the config file that sets the same arguments as a command line."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ebfm.toml"

    def test_file_gives_the_same_arguments(self):
        cases = {
            "mesh only": _MATLAB,
            "elmer mesh": _ELMER + ["--netcdf-dem-mesh-unstructured", "dem.nc"],
            "times": _CARRA2 + ["--start-time", "1990-05-01T00:00:00", "--end-time", "1990-05-02T00:00:00"],
            "time step as number": _MATLAB + ["--time-step", "3"],
            "durations": _MATLAB + ["--time-step", "PT1H", "--output-frequency", "PT6H"],
            "numbers": _MATLAB + ["--numba-threads", "2", "--random-seed=-3"],
            "flags": _CARRA2 + ["--fill-missing-elevation", "--no-shading", "--with-gpu", "--no-with-numba"],
            "choices": _MATLAB + ["--calendar", "year_of_360_days", "--log-level-console", "DEBUG"],
            "string with quotes and spaces": _MATLAB + ["--log-file", 'my "log" file.txt'],
            "argument given twice": _MATLAB + ["--random-seed", "1", "--random-seed", "2"],
        }
        for name, args in cases.items():
            with self.subTest(name):
                self.path.write_text(config_file_from_args(args, _raise_value_error))
                from_file = vars(parse_cli_args(["--config-file", str(self.path)]))
                from_file.pop("config_file")
                expected = vars(parse_cli_args(args))
                expected.pop("config_file")
                self.assertEqual(from_file, expected)

    def test_only_given_arguments_written(self):
        self.assertEqual(
            config_file_from_args(_MATLAB, _raise_value_error), '[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n'
        )

    def test_command_line_only_arguments_left_out(self):
        args = ["--config-file", "other.toml", "--config-file-out", "out.toml", "--dry-run", *_MATLAB]
        self.assertEqual(config_file_from_args(args, _raise_value_error), '[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n')

    def test_tables_in_the_order_of_help(self):
        args = ["--random-seed", "1", "--end-time", "1979-01-03T00:00:00", "--start-time", "1979-01-02T00:00:00"]
        self.assertEqual(
            config_file_from_args(args + _MATLAB, _raise_value_error),
            "[mesh.matlab]\n"
            'matlab-mesh = "mesh.mat"\n'
            "\n"
            "[time]\n"
            'start-time = "1979-01-02T00:00:00"\n'
            'end-time = "1979-01-03T00:00:00"\n'
            "\n"
            "[diagnostics]\n"
            "random-seed = 1\n",
        )

    def test_invalid_arguments_rejected(self):
        cases = {
            "unknown argument": ["--bogus", "1"],
            "invalid choice": ["--calendar", "julian"],
            "invalid type": ["--numba-threads", "two"],
            "two meshes": _MATLAB + _CARRA2,
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                config_file_from_args(args, _raise_value_error)


class TestConfigFileOut(unittest.TestCase):
    """--config-file-out holds the arguments of the run, from the command line and from --config-file."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_content_merges_config_file_and_command_line(self):
        existing = self.dir / "existing.toml"
        existing.write_text(
            '[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n[physics]\nshading = true\n[diagnostics]\nrandom-seed = 2\n'
        )
        args = parse_cli_args(
            ["--config-file", str(existing), "--no-shading", "--config-file-out", str(self.dir / "out.toml")]
        )
        self.assertEqual(
            args.config_file_content,
            '[mesh.matlab]\nmatlab-mesh = "mesh.mat"\n\n[physics]\nshading = false\n\n[diagnostics]\nrandom-seed = 2\n',
        )

    def test_existing_file_rejected(self):
        existing = self.dir / "out.toml"
        existing.touch()
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()):
            parse_cli_args(_MATLAB + ["--config-file-out", str(existing)])
        self.assertEqual(ctx.exception.code, 2)


class TestDryRun(unittest.TestCase):
    """--dry-run is rejected for runs coupled via YAC, where the other components would wait for EBFM."""

    def test_uncoupled_run_accepted(self):
        self.assertTrue(_parse("--dry-run").dry_run)

    def test_fake_coupling_accepted(self):
        self.assertTrue(_parse("--dry-run", "--couple-to-icon-atmo", "--fake-coupling").dry_run)

    def test_coupled_run_rejected(self):
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()):
            _parse("--dry-run", "--couple-to-icon-atmo")
        self.assertEqual(ctx.exception.code, 2)


class TestConfigFileSections(unittest.TestCase):
    """The tables of a config file are the sections of --help."""

    def test_every_key_in_a_section_of_its_own(self):
        sections = _config_file_sections(build_parser())
        self.assertNotIn("options", sections)
        keys = [key for section in sections.values() for key in section]
        self.assertEqual(len(keys), len(set(keys)))

    def test_help_shows_the_sections(self):
        help_text = build_parser().format_help()
        for section in _config_file_sections(build_parser()):
            with self.subTest(section):
                self.assertIn(f"\n{section}:\n", help_text)


class TestFlags(unittest.TestCase):
    """Every flag a config file can set can be switched on and off, so the command line can override it."""

    def test_every_flag_has_a_no_form(self):
        parser = build_parser()
        for action in parser._actions:
            if action.nargs == 0 and action.option_strings[-1].removeprefix("--") not in _COMMAND_LINE_ONLY_KEYS:
                with self.subTest(action.option_strings[0]):
                    self.assertIsInstance(action, argparse.BooleanOptionalAction)

    def test_no_form_switches_flag_off(self):
        self.assertFalse(_parse("--with-gpu", "--no-with-gpu").with_gpu)


class TestCliHelpOutput(unittest.TestCase):
    def test_help_lists_full_parser_options(self):
        buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx:
            with redirect_stdout(buf):
                parse_cli_args(["--help"])

        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("--matlab-mesh", help_text)
        self.assertIn("--elmer-mesh", help_text)
        self.assertIn("--netcdf-mesh", help_text)
        self.assertIn("--calendar", help_text)


class TestTimeConfigCalendar(unittest.TestCase):
    def test_time_config_uses_calendar_from_cli_args(self):
        args = parse_cli_args(_MATLAB + ["--calendar", Calendar.YEAR_OF_365_DAYS.value])
        time_config = TimeConfig(args)
        self.assertEqual(time_config.calendar, Calendar.YEAR_OF_365_DAYS)


class TestTimeConfigStartEndTimes(unittest.TestCase):
    start_time_str = "01-Jan-2020 00:00"
    end_time_str = "31-Dec-2020 23:59"

    start_time_iso = "2020-01-01T00:00:00"
    end_time_iso = "2020-12-31T23:59:59"

    def test_time_config_parses_start_end_times_from_cli_args(self):
        args = parse_cli_args(_MATLAB + ["--start-time", self.start_time_str, "--end-time", self.end_time_str])
        time_config = TimeConfig(args)
        self.assertEqual(time_config.start_time.strftime("%d-%b-%Y %H:%M"), self.start_time_str)
        self.assertEqual(time_config.end_time.strftime("%d-%b-%Y %H:%M"), self.end_time_str)

    def test_time_config_parses_start_end_times_from_cli_args_iso8601(self):

        args = parse_cli_args(_MATLAB + ["--start-time", self.start_time_iso, "--end-time", self.end_time_iso])
        time_config = TimeConfig(args)
        self.assertEqual(time_config.start_time.strftime("%Y-%m-%dT%H:%M:%S"), self.start_time_iso)
        self.assertEqual(time_config.end_time.strftime("%Y-%m-%dT%H:%M:%S"), self.end_time_iso)


class TestTimeConfigTimeStep(unittest.TestCase):
    time_step_iso_in = "P2DT12H"  # 2 days and 12 hours
    time_step_iso_out = "P2DT12H0M0S"  # 2 days and 12 hours
    time_step_days = 2.5

    def test_time_config_parses_time_step_from_cli_args(self):
        args = parse_cli_args(_MATLAB + ["--time-step", str(self.time_step_days)])
        time_config = TimeConfig(args)
        self.assertEqual(time_config.time_step_in_days(), self.time_step_days)
        self.assertEqual(time_config.time_step_iso8601(), self.time_step_iso_out)

    def test_time_config_parses_time_step_from_cli_args_iso8601(self):
        args = parse_cli_args(_MATLAB + ["--time-step", self.time_step_iso_in])
        time_config = TimeConfig(args)
        self.assertEqual(time_config.time_step_in_days(), self.time_step_days)
        self.assertEqual(time_config.time_step_iso8601(), self.time_step_iso_out)


if __name__ == "__main__":
    unittest.main()
