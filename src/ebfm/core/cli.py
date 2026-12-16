# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This file was generated with the help of AI tools.

"""Command-line interface for EBFM.

This module owns the full argument parser, all user-facing option compatibility checks, and the
default values for CLI arguments. Config classes (GridConfig, TimeConfig, …) then use assertions
to enforce internal invariants independently of the CLI layer.
"""

import argparse
import os
from argparse import ArgumentParser, Namespace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path

import isodate

import ebfm.core
import ebfm.core.comm
from ebfm.core import INIT
from ebfm.core.comm import mpi_available
from ebfm.core.config import Calendar, FieldValidationLevel, GridConfig, DEFAULT_TZ, iso8601
from ebfm.core.grid import GridInputType
from ebfm.core.logger import log_levels_map
from ebfm.core.restart import RestartGeometry
import ebfm.grid.elmer.partitioning as elmer_partitioning

# Module-level parser reference, set by parse_cli_args().
# Allows post-parse validation functions to call parser.error() without
# requiring callers outside this module to hold a reference to the parser.
_parser: ArgumentParser | None = None


def _cli_error(msg: str) -> None:
    """Call parser.error() on the module-level parser. Must be called after parse_cli_args()."""
    assert _parser is not None, "_cli_error() called before parse_cli_args()"
    _parser.error(msg)


def mpi_launcher_size() -> int:
    """Number of processes an MPI launcher started, read from the environment it sets; 1 if none is found.

    Covers Open MPI's mpirun (OMPI_COMM_WORLD_SIZE) and PMI-based launchers such as MPICH's mpiexec, Intel MPI and
    srun --mpi=pmi2 (PMI_SIZE). Works without mpi4py.
    """
    for variable in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        value = os.environ.get(variable, "")
        if value.isdigit():
            return int(value)
    return 1


class CliDefaults(Enum):
    START_TIME = datetime(1979, 1, 1, 0, 0, tzinfo=DEFAULT_TZ)
    END_TIME = datetime(1979, 1, 2, 0, 0, tzinfo=DEFAULT_TZ)
    CALENDAR = Calendar.PROLEPTIC_GREGORIAN.value
    FIELD_VALIDATION_LEVEL = FieldValidationLevel.FATAL.value
    TIME_STEP_SIZE = "PT3H"  # = 3 hours
    LOG_LEVEL_CONSOLE = "INFO"
    COMPONENT_NAME = "ebfm"
    OUTPUT_DIR = Path("Output")
    OUTPUT_FREQUENCY = "P1D"  # = daily

    @classmethod
    def default_time_step_size_in_hours(cls) -> float:
        return isodate.parse_duration(cls.TIME_STEP_SIZE.value).total_seconds() / 3600.0


def add_coupling_arguments(parser: ArgumentParser) -> None:
    """Add command line arguments related to coupling with other models via YAC.

    @param[in] parser the argument parser to add the coupling arguments to.
    """

    # Note: If you add arguments to this function, also update check_coupling_features.

    coupling_group = parser.add_argument_group("coupling (requires YAC)")

    coupling_group.add_argument(
        "--couple-to-elmer-ice",
        action="store_true",
        help="Enable coupling with Elmer/Ice models via YAC",
    )

    coupling_group.add_argument(
        "--couple-to-icon-atmo",
        action="store_true",
        help="Enable coupling with the ICON atmosphere via YAC",
    )

    coupling_group.add_argument(
        "--couple-to-icon-land",
        action="store_true",
        help="Enable coupling with ICON-Land (JSBACH) via YAC",
    )

    coupling_group.add_argument(
        "--coupler-config",
        type=Path,
        help="Path to the coupling configuration file (YAC coupler_config.yaml).",
    )

    coupling_group.add_argument(
        "--field-validation-level",
        type=str,
        choices={level.value for level in FieldValidationLevel},
        default=CliDefaults.FIELD_VALIDATION_LEVEL.value,
        help="Level of validation for field exchange type checks. "
        "'FATAL': raise exception on mismatch (default), "
        "'WARNING': log warning on mismatch, "
        "'SILENT': only log at debug level on mismatch.",
    )

    coupling_group.add_argument(
        "--fake-coupling",
        action="store_true",
        help="Use FakeCoupler to provide synthetic data for coupled fields without requiring YAC or actual coupled "
        "models. Useful for testing the coupling infrastructure.",
    )

    coupling_group.add_argument(
        "--component-name",
        type=str,
        default=CliDefaults.COMPONENT_NAME.value,
        help="Identifier for this EBFM instance used by the coupler.",
    )


def extract_active_coupling_features(args: Namespace) -> list[str]:
    """Determine if coupling is required based on the provided command line arguments.

    @param[in] args the parsed command line arguments.

    @return a list of argument names that indicate coupling is required.
    """

    active_coupling_args = []

    if args.couple_to_elmer_ice:
        active_coupling_args.append("--couple-to-elmer-ice")

    if args.couple_to_icon_atmo:
        active_coupling_args.append("--couple-to-icon-atmo")

    if args.couple_to_icon_land:
        active_coupling_args.append("--couple-to-icon-land")

    if args.coupler_config:
        active_coupling_args.append("--coupler-config")

    return active_coupling_args


def parse_cli_args(args: list[str] | None = None) -> Namespace:
    """Build the argument parser, parse args, and validate option compatibility.

    Handles --version early exit before required arguments are enforced.

    All user-facing compatibility checks (e.g. conflicting or dependent options) are performed
    here via parser.error() so users see well-formatted, actionable error messages.

    The parser is stored in this module's _parser variable so that post-parse validation
    functions (resolve_numba_threads, validate_shading_coupling_compat) can issue further
    parser.error() calls without requiring callers to hold a reference to the parser.

    @param[in] args  argument list to parse; defaults to sys.argv[1:] when None
    @returns validated Namespace
    """
    pre_parser = ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--version",
        action="store_true",
        help="Show the EBFM version and exit.",
    )

    # Parse --version early so users can request it without providing required runtime arguments.
    pre_args, _ = pre_parser.parse_known_args(args)
    if pre_args.version:
        ebfm.core.print_version_and_exit()

    global _parser
    parser = ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _parser = parser
    mesh_opts = {
        grid_type: f"--{arg_dest.replace('_', '-')}" for grid_type, arg_dest in GridConfig.mesh_arg_dests.items()
    }
    netcdf_dem_mesh_opt = "--netcdf-dem-mesh"
    fill_missing_elevation_opt = "--fill-missing-elevation"

    parser.add_argument(
        "--version",
        action="store_true",
        help="Show the EBFM version and exit.",
    )

    input_group = parser.add_argument_group("input mesh types")

    primary_grid_group = input_group.add_mutually_exclusive_group(required=True)

    primary_grid_group.add_argument(
        mesh_opts[GridInputType.MATLAB],
        type=Path,
        help="Path to the MATLAB mesh file.",
    )

    primary_grid_group.add_argument(
        mesh_opts[GridInputType.NETCDF],
        type=Path,
        help="Path to the mesh file and climate data for a test on Greenland. ",
    )

    primary_grid_group.add_argument(
        mesh_opts[GridInputType.ELMER],
        type=Path,
        help="Path to the Elmer mesh file.",
    )

    input_group.add_argument(
        fill_missing_elevation_opt,
        action="store_true",
        help=f"Set missing elevations in the {mesh_opts[GridInputType.NETCDF]} file to 0 m. Cells with missing "
        "elevation are never active, but their elevation enters the slope of neighbouring active cells. "
        f"Requires {mesh_opts[GridInputType.NETCDF]}.",
    )

    input_group.add_argument(
        netcdf_dem_mesh_opt,
        type=Path,
        help="Path to the NetCDF mesh file. Optional if using --elmer-mesh. "
        "If --netcdf-dem-mesh is provided elevations will be read from the given NetCDF mesh file.",
    )

    input_group.add_argument(
        "--netcdf-dem-mesh-unstructured",
        type=Path,
        help="Path to an Elmer/Ice XIOS output file with surface elevation (zs) and ice thickness (h) at the nodes "
        f"of the {mesh_opts[GridInputType.ELMER]}, in the order of its mesh.nodes. "
        f"Optional if using {mesh_opts[GridInputType.ELMER]}.",
    )

    grid_types_without_shading = set(GridConfig.mesh_arg_dests.keys()) - GridConfig.grid_types_supporting_shading
    shading_default_info = "(default: True for {}, False for {})".format(
        ", ".join(mesh_opts[g] for g in GridConfig.grid_types_supporting_shading),
        ", ".join(mesh_opts[g] for g in grid_types_without_shading),
    )

    input_group.add_argument(
        "--shading",
        default=argparse.SUPPRESS,
        action=argparse.BooleanOptionalAction,
        help="Enable/disable shading. " + shading_default_info + " Not supported for runs on several MPI ranks.",
    )

    example_restart_file_name = INIT.create_restart_file_name(CliDefaults.START_TIME.value)

    input_group.add_argument(
        "--restart-dir",
        type=Path,
        help="Path to folder with restart files. If --restart-init there must be a restart file in "
        f" the folder must be named after given --start-time (e.g., '{example_restart_file_name}').",
    )

    input_group.add_argument(
        "--restart-init",
        action="store_true",
        help="Initialise from restart file in --restart-dir.",
    )

    input_group.add_argument(
        "--restart-init-geometry",
        choices=[geometry.value for geometry in RestartGeometry],
        help="With --restart-init, continue on the glacier mask and surface elevation of the restart file "
        "('restart') or of the mesh ('mesh'). The two differ if a restart leg reuses the mesh of an earlier leg in "
        "which the surface changed, as it does in a run coupled to Elmer/Ice. Without this option, a restart stops "
        "if they differ. "
        f"'restart' is not supported with {mesh_opts[GridInputType.MATLAB]} and "
        f"{mesh_opts[GridInputType.NETCDF]}.",
    )

    input_group.add_argument(
        "--elmer-mesh-crs-epsg",
        type=int,
        choices={
            3413,  # EPSG code for NSIDC Sea Ice Polar Stereographic North (commonly used for Greenland)
            3031,  # EPSG code for NSIDC Sea Ice Polar Stereographic South (commonly used for Antarctica)
        },
        help="EPSG code of the input Elmer mesh coordinate reference system."
        " Used to convert mesh x/y coordinates to lon/lat."
        " Required when using --elmer-mesh.",
    )

    input_group.add_argument(
        "--forcing-dir",
        type=Path,
        help="Path to the folder containing NetCDF forcing files with meteorological data.",
    )

    output_group = parser.add_argument_group("output file")

    example_output_file_name = INIT.create_output_file_name(CliDefaults.START_TIME.value)

    output_group.add_argument(
        "--output-dir",
        type=Path,
        default=CliDefaults.OUTPUT_DIR.value,
        help="Path to folder for the NetCDF output file, which is named after --start-time "
        f"(e.g., '{example_output_file_name}'). Relative paths are relative to the working directory. The run "
        "stops if the output file already exists, unless --allow-output-overwrite.",
    )

    output_group.add_argument(
        "--allow-output-overwrite",
        action="store_true",
        help="Overwrite an existing output file in --output-dir instead of stopping the run.",
    )

    def parse_output_frequency(value: str) -> timedelta:
        try:
            interval = isodate.parse_duration(value)
        except isodate.ISO8601Error:
            raise argparse.ArgumentTypeError(f"must be an ISO 8601 duration such as P1D, got '{value}'")
        if not isinstance(interval, timedelta):
            raise argparse.ArgumentTypeError(f"must not contain years or months, which vary in length, got '{value}'")
        if interval <= timedelta(0):
            raise argparse.ArgumentTypeError(f"must be positive, got '{value}'")
        return interval

    output_group.add_argument(
        "--output-frequency",
        type=parse_output_frequency,
        default=CliDefaults.OUTPUT_FREQUENCY.value,
        help="Interval between two output records in ISO 8601 format, e.g. P1D for daily or PT6H for six-hourly "
        "output. Must be a multiple of --time-step. Each record holds the mean, sum, or a sample over this "
        "interval, depending on the variable.",
    )

    time_group = parser.add_argument_group("time configuration")

    time_group.add_argument(
        "--start-time",
        type=str,
        help="Start time of the simulation in ISO8601 format",
        default=iso8601(CliDefaults.START_TIME.value),
    )

    time_group.add_argument(
        "--end-time",
        type=str,
        help="End time of the simulation in ISO8601 format",
        default=iso8601(CliDefaults.END_TIME.value),
    )

    def parse_time_step(value: str) -> float | str:
        try:
            return float(value)
        except ValueError:
            return value

    time_group.add_argument(
        "--time-step",
        type=parse_time_step,
        help="Time step of the simulation in ISO8601 format. "
        "Note: The difference between --end-time and --start-time must be divisible by --time-step",
        default=CliDefaults.TIME_STEP_SIZE.value,
    )

    time_group.add_argument(
        "--calendar",
        type=str,
        choices=[cal.value for cal in Calendar],
        help=f"Calendar type for time handling. Supported values: {[cal.value for cal in Calendar]}.",
        default=CliDefaults.CALENDAR.value,
    )

    parallel_group = parser.add_argument_group(
        "parallel runs and distributed meshes (requires MPI; install via: pip install 'ebfm[mpi]')"
    )

    parallel_group.add_argument(
        "--local-group-label",
        type=str,
        default=argparse.SUPPRESS,
        help="MPI group label for the local EBFM communicator. Defaults to --component-name.",
    )

    parallel_group.add_argument(
        "--create-partitioning",
        action="store_true",
        help=f"On N MPI ranks, create the partitioning MESH/partitioning.N of {mesh_opts[GridInputType.ELMER]} MESH "
        "into N partitions if it does not exist. The mesh is split into N contiguous blocks of elements (see "
        "ebfm.grid.elmer.partitioning). Later runs reuse it. Elmer/Ice cannot run on it, so it blocks an Elmer/Ice "
        "run on N ranks with the same mesh directory.",
    )

    parallel_group.add_argument(
        "--check-grid-distribution",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Check before the time loop that every column is held by exactly one MPI rank. The check "
        "communicates the ids of all columns; skip it once a setup is known to distribute its grid correctly.",
    )

    logger_group = parser.add_argument_group("logging configuration")

    logger_group.add_argument(
        "--log-level-console",
        type=str,
        choices=list(log_levels_map.keys()),
        default=CliDefaults.LOG_LEVEL_CONSOLE.value,
        help="Log level for console output. In runs on several MPI ranks, it applies to rank 0; the other ranks "
        "only log warnings and errors to the console.",
    )

    logger_group.add_argument(
        "--log-file",
        type=Path,
        help="If provided, log output will be written to the specified file (one file per MPI rank).",
    )

    diagnostics_group = parser.add_argument_group("diagnostics, reference snapshots, random seed")

    diagnostics_group.add_argument(
        "--print-diagnostics",
        action="store_true",
        default=False,
        help=(
            "Log diagnostic info each timestep via the INFO logger: "
            "gpsum, shading status, and smb / smb_cumulative statistics."
        ),
    )

    diagnostics_group.add_argument(
        "--dump-reference",
        type=str,
        default=None,
        metavar="FILE",
        help=(
            "After the final timestep, save key output arrays "
            "(see defined `_REFERENCE_KEYS`) to FILE as a NumPy .npz archive. "
            "Use tools/compare_snapshots.py to diff two such files."
        ),
    )

    diagnostics_group.add_argument(
        "--random-seed",
        type=int,
        default=None,
        metavar="INT",
        help=(
            "Fix the NumPy random seed before the time loop. Required for reproducible "
            "results when using random climate forcing (e.g. set_random_weather_data), "
            "so that --dump-reference snapshots from two identical runs can be compared."
        ),
    )

    performance_group = parser.add_argument_group("Performance and Numba configuration")

    performance_group.add_argument(
        "--numba-threads",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of Numba threads to use per MPI rank. "
            "Requires numba; install via 'pip install ebfm[performance]'. "
        ),
    )

    performance_group.add_argument(
        "--with-numba",
        action="store_true",
        default=False,
        help=("Enable the parallel Numba kernel. " "Requires numba; install via: pip install 'ebfm[performance]'. "),
    )

    performance_group.add_argument(
        "--with-gpu",
        action="store_true",
        default=False,
        help=(
            "Offload kernels (compaction, heat conduction, percolation) to a GPU "
            "via numba.cuda (NVIDIA) or numba.hip (AMD). Mutually exclusive with --with-numba. "
            "Requires numba with GPU support. Install via: pip install 'ebfm[gpu]' and load the "
            "CUDA/ROCm toolkit on the compute node."
        ),
    )

    performance_group.add_argument(
        "--gpu-vendor",
        type=str,
        choices=("auto", "nvidia", "amd"),
        default="auto",
        help=(
            "GPU vendor to target when using --with-gpu. 'auto' detects the installed numba GPU "
            "stack (numba.cuda for NVIDIA, numba.hip for AMD)."
        ),
    )

    # Add args for features requiring 'import coupling'
    add_coupling_arguments(parser)

    args = parser.parse_args(args)

    # Option compatibility checks — all user-facing, produce actionable error messages.
    if args.fill_missing_elevation and getattr(args, GridConfig.mesh_arg_dests[GridInputType.NETCDF], None) is None:
        parser.error(f"{fill_missing_elevation_opt} requires {mesh_opts[GridInputType.NETCDF]}")

    if args.elmer_mesh and args.elmer_mesh_crs_epsg is None:
        parser.error("--elmer-mesh-crs-epsg is required when using --elmer-mesh")

    if args.with_numba and args.with_gpu:
        parser.error("--with-numba and --with-gpu are mutually exclusive.")

    if args.with_numba:
        from ebfm.core.compute_backend import is_numba_available

        if not is_numba_available():
            parser.error("--with-numba: numba is not installed. Run: pip install 'ebfm[performance]'")

    if args.gpu_vendor != "auto" and not args.with_gpu:
        parser.error("--gpu-vendor requires --with-gpu.")

    if args.restart_init_geometry is not None and not args.restart_init:
        parser.error("--restart-init-geometry requires --restart-init.")

    raster_grid_types = (GridInputType.MATLAB, GridInputType.NETCDF)
    raster_grid_type = next(
        (t for t in raster_grid_types if getattr(args, GridConfig.mesh_arg_dests[t], None) is not None), None
    )
    if args.restart_init_geometry == RestartGeometry.RESTART.value and raster_grid_type is not None:
        parser.error(
            f"--restart-init-geometry restart is not supported with {mesh_opts[raster_grid_type]}: slopes, "
            "shading and the output elevation come from the 2-D elevation field of the grid file, which restart "
            "files do not contain. Use --restart-init-geometry mesh."
        )

    if not hasattr(args, "local_group_label"):
        args.local_group_label = args.component_name

    _mpi_opts = {
        "--local-group-label": hasattr(args, "local_group_label") and args.local_group_label != args.component_name,
    }
    active_mpi_opts = [opt for opt, active in _mpi_opts.items() if active]
    if active_mpi_opts and not mpi_available:
        parser.error(f"{', '.join(active_mpi_opts)} require MPI. Install via: pip install 'ebfm[mpi]'")

    n_launched = mpi_launcher_size()
    if n_launched > 1 and not mpi_available:
        parser.error(
            f"EBFM was started on {n_launched} MPI processes, but mpi4py cannot be imported "
            f"({getattr(ebfm.core.comm, 'mpi_import_error', 'not installed')}), so every process would run the whole "
            "model on its own. Install via: pip install 'ebfm[mpi]'"
        )

    return args


def resolve_numba_threads(args: Namespace, comm, logger) -> int:
    """Return the Numba thread count to use, see compute_backend.resolve_numba_threads().

    Must be called only when args.with_numba is True, on every rank of comm. Emits parser.error() if
    the thread count is outside the range Numba accepts.

    @param[in] args   parsed CLI arguments
    @param[in] comm   MPI communicator (used to find the ranks sharing this node)
    @param[in] logger logger for informational messages
    @returns number of Numba threads to initialise
    """
    from ebfm.core import compute_backend

    try:
        return compute_backend.resolve_numba_threads(args.numba_threads, comm, logger)
    except ValueError as e:
        _cli_error(str(e))


def validate_shading_coupling_compat(grid_config, coupling_config) -> None:
    """Check that shading and coupling are not enabled simultaneously.

    @param[in] grid_config     resolved GridConfig
    @param[in] coupling_config resolved CouplingConfig
    """
    if grid_config.use_shading and coupling_config.defines_coupling():
        _cli_error(
            "Shading routine not implemented for coupled runs. "
            "Please deactivate shading via --no-shading or deactivate coupling."
        )


def validate_shading_parallel_compat(grid_config, comm) -> None:
    """Check that shading is not enabled in a run on several MPI ranks.

    Must be called on every rank of comm.

    @param[in] grid_config resolved GridConfig
    @param[in] comm        EBFM's MPI communicator
    """
    if comm.size == 1:
        # Shading works on a single rank
        return

    if grid_config.use_shading:
        # The shading look-up table is computed for the columns of the whole grid, not for those of a single rank
        _cli_error(
            f"Shading routine not implemented for runs on several MPI ranks ({comm.size} ranks). "
            "Please deactivate shading via --no-shading or run on a single rank. "
            "See https://github.com/EBFMorg/EBFM/issues/183"
        )


def validate_grid_parallel_compat(grid_config, comm) -> None:
    """Check that a run on several MPI ranks uses a grid that runs there.

    EBFM splits a MATLAB grid over the ranks; of an Elmer mesh, each rank computes one partition (see
    resolve_partitioning).

    Must be called on every rank of comm.

    @param[in] grid_config resolved GridConfig
    @param[in] comm        EBFM's MPI communicator
    """
    if comm.size == 1:
        # Every grid runs on a single rank
        return

    if grid_config.grid_type is not GridInputType.NETCDF:
        return

    _cli_error(
        f"--netcdf-mesh is not supported for runs on several MPI ranks ({comm.size} ranks). "
        "Only --matlab-mesh and --elmer-mesh run on several ranks. Please run on a single rank."
    )


def validate_forcing_parallel_compat(args: Namespace, comm) -> None:
    """Check that no forcing files are read in a run on several MPI ranks.

    Must be called on every rank of comm.

    @param[in] args parsed CLI arguments
    @param[in] comm EBFM's MPI communicator
    """
    if args.forcing_dir is not None and comm.size > 1:
        _cli_error(
            f"Forcing files (--forcing-dir) are not supported for runs on several MPI ranks ({comm.size} ranks). "
            "Please run on a single rank."
        )


def validate_output_frequency_time_step_compat(args: Namespace, time_config) -> None:
    """Check that --output-frequency is a multiple of the time step.

    @param[in] args        parsed CLI arguments
    @param[in] time_config resolved TimeConfig
    """
    if args.output_frequency % time_config.time_step:
        _cli_error(
            f"--output-frequency {isodate.duration_isoformat(args.output_frequency)} is not a multiple of the time "
            f"step {isodate.duration_isoformat(time_config.time_step)} (--time-step)."
        )


def validate_restart_parallel_compat(args: Namespace, comm) -> None:
    """Check that no restart files are read or written in a run on several MPI ranks.

    Must be called on every rank of comm.

    @param[in] args parsed CLI arguments
    @param[in] comm EBFM's MPI communicator
    """
    if (args.restart_dir is not None or args.restart_init) and comm.size > 1:
        _cli_error(
            f"Restart files (--restart-dir, --restart-init) are not supported for runs on several MPI ranks "
            f"({comm.size} ranks). Please run on a single rank."
        )


def validate_partition_count(grid_config, comm) -> None:
    """Check that the partitioning of the grid has exactly one partition per MPI rank.

    Must be called on every rank of comm.

    @param[in] grid_config resolved GridConfig
    @param[in] comm        EBFM's MPI communicator
    """
    if not grid_config.is_partitioned or grid_config.num_partitions == comm.size:
        return

    _cli_error(
        f"The partitioning of the grid has {grid_config.num_partitions} partitions, but EBFM runs on {comm.size} MPI "
        "ranks. Each rank computes exactly one partition."
    )


def resolve_partitioning(args: Namespace, comm, logger) -> None:
    """Make a run on N > 1 MPI ranks with an Elmer mesh use the partitioning of the mesh into N partitions.

    The partitioning of an Elmer mesh MESH is MESH/partitioning.N. If it does not exist, rank 0 creates it with
    --create-partitioning, and the run stops with an error otherwise. Sets args.partitioning to it, None on a single
    rank and for a MATLAB or NetCDF grid, and args.partition_id to the partition this rank computes, rank + 1, so must
    be called before GridConfig is built, on every rank of comm.

    @param[in,out] args   parsed CLI arguments
    @param[in]     comm   EBFM's MPI communicator
    @param[in]     logger logger for the partitioning used
    """
    args.partitioning = None
    args.partition_id = comm.rank + 1
    mesh_dir = getattr(args, GridConfig.mesh_arg_dests[GridInputType.ELMER], None)
    if comm.size == 1 or mesh_dir is None:
        # A MATLAB grid is split over the ranks by EBFM, a NetCDF grid is rejected there
        return

    if args.netcdf_dem_mesh is None:
        # The elevations of the mesh nodes are only read for the whole mesh
        _cli_error(f"--elmer-mesh on several MPI ranks ({comm.size} ranks) requires --netcdf-dem-mesh.")

    partitioning = elmer_partitioning.partitioning_dir(mesh_dir, comm.size)
    if not partitioning.is_dir():
        if not args.create_partitioning:
            _cli_error(
                f"EBFM runs on {comm.size} MPI ranks, so it needs a partitioning of the mesh {mesh_dir} with one "
                f"partition per rank, {partitioning}, which does not exist. Pass --create-partitioning to let EBFM "
                "create it there; later runs reuse it. Elmer/Ice cannot run on it, so if Elmer/Ice runs on as many "
                "ranks with this mesh directory, partition the mesh with ElmerGrid instead."
            )
        error = None
        if comm.rank == 0:
            logger.info(f"Creating the partitioning {partitioning} of the mesh...")
            try:
                elmer_partitioning.partition_elmer_mesh(mesh_dir, comm.size)
            except FileExistsError:
                pass  # created by another run in the meantime
            except (OSError, ValueError) as e:
                error = f"Could not create the partitioning {partitioning}: {e}"
        error = comm.bcast(error, root=0)
        if error:
            _cli_error(error)

    if comm.rank == 0:
        logger.info(f"Using the partitioning {partitioning} of the mesh.")
    args.partitioning = partitioning
