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
import json
import os
import sys
import tomllib
from argparse import ArgumentParser, Namespace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, NoReturn
from collections.abc import Callable

import isodate

import ebfm.core
import ebfm.core.comm
from ebfm.core import INIT
from ebfm.core.comm import mpi_available
from ebfm.core.config import Calendar, FieldValidationLevel, GridConfig, DEFAULT_TZ, iso8601
from ebfm.core.config.output import EBM_OUTPUT_FIELDS, OUTPUT_FIELDS
from ebfm.core.grid import GridInputType
from ebfm.core.logger import log_levels_map
from ebfm.core.restart import RestartGeometry
import ebfm.grid.elmer.partitioning as elmer_partitioning
import ebfm.grid.structured.partitioning as structured_partitioning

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


class ConfigPriority(Enum):
    """Which value is used for an argument given both in the config file and on the command line."""

    COMMAND_LINE = "command line"  # the value on the command line
    NONE = "none"  # both values must be the same, otherwise EBFM stops with an error


CONFIG_PRIORITY = ConfigPriority.COMMAND_LINE


def add_coupling_arguments(parser: ArgumentParser) -> None:
    """Add command line arguments related to coupling with other models via YAC.

    @param[in] parser the argument parser to add the coupling arguments to.
    """

    # Note: If you add arguments to this function, also update check_coupling_features.

    coupling_group = parser.add_argument_group("coupling", "Coupling with other models. Requires YAC.")

    coupling_group.add_argument(
        "--couple-to-elmer-ice",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable coupling with Elmer/Ice models via YAC",
    )

    coupling_group.add_argument(
        "--couple-to-icon-atmo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable coupling with the ICON atmosphere via YAC",
    )

    coupling_group.add_argument(
        "--couple-to-icon-land",
        action=argparse.BooleanOptionalAction,
        default=False,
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
        action=argparse.BooleanOptionalAction,
        default=False,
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


def _mesh_opts() -> dict[GridInputType, str]:
    """Command line option of each primary grid type, e.g. '--matlab-mesh' for GridInputType.MATLAB."""
    return {grid_type: f"--{arg_dest.replace('_', '-')}" for grid_type, arg_dest in GridConfig.mesh_arg_dests.items()}


def _parse_output_fields(value: str) -> list[str]:
    """Split the comma-separated field names of --output-fields and --skip-output-fields, 'None' for no field."""
    if value == "None":
        return []
    names = [name.strip() for name in value.split(",")]
    known = [entry[0] for entry in OUTPUT_FIELDS + EBM_OUTPUT_FIELDS]
    unknown = [name for name in names if name not in known]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown field {', '.join(repr(name) for name in unknown)}. Fields are: {', '.join(known)}"
        )
    if len(set(names)) < len(names):
        raise argparse.ArgumentTypeError(f"must name each field only once, got '{value}'")
    return names


def build_parser(add_help: bool = True) -> ArgumentParser:
    """Build the argument parser of EBFM.

    @param[in] add_help whether the parser has the option -h/--help
    @returns the parser
    """
    parser = ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, add_help=add_help)
    mesh_opts = _mesh_opts()
    netcdf_dem_mesh_opt = "--netcdf-dem-mesh"
    fill_missing_elevation_opt = "--fill-missing-elevation"

    parser.add_argument(
        "--version",
        action="store_true",
        help="Show the EBFM version and exit.",
    )

    parser.add_argument(
        "--config-file",
        type=Path,
        help="Path to a TOML file with command line arguments. Each argument is a key named like the argument "
        "without the leading '--', in the table named like its section below, e.g. 'start-time = "
        "\"1990-05-01T00:00:00\"' in the table [time] or 'shading = false' in [physics]. "
        + {
            ConfigPriority.COMMAND_LINE: "Arguments on the command line override those in the file.",
            ConfigPriority.NONE: "An argument given both in the file and on the command line must have the same "
            "value in both.",
        }[CONFIG_PRIORITY],
    )

    parser.add_argument(
        "--config-file-out",
        type=Path,
        metavar="FILE",
        help="Write the arguments of this run, from the command line and from --config-file, to the new config file "
        "FILE, so that 'ebfm --config-file FILE' repeats the run. Defaults are not written. FILE must not exist.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the arguments and stop before the model setup, i.e. before the grid and the forcing are read. "
        "Writes --config-file-out. Not supported for runs coupled via YAC.",
    )

    # The mesh options are in the sections of their mesh types, but only one mesh may be given
    primary_grid_group = parser.add_mutually_exclusive_group(required=True)

    def add_mesh_argument(group: argparse._ArgumentGroup, grid_type: GridInputType, help: str) -> None:
        action = group.add_argument(mesh_opts[grid_type], type=Path, help=help)
        primary_grid_group._group_actions.append(action)

    matlab_group = parser.add_argument_group("mesh.matlab", "MATLAB mesh.")

    add_mesh_argument(matlab_group, GridInputType.MATLAB, "Path to the MATLAB mesh file.")

    netcdf_group = parser.add_argument_group("mesh.netcdf", "NetCDF mesh.")

    add_mesh_argument(
        netcdf_group, GridInputType.NETCDF, "Path to the mesh file and climate data for a test on Greenland."
    )

    netcdf_group.add_argument(
        fill_missing_elevation_opt,
        action=argparse.BooleanOptionalAction,
        default=False,
        help=f"Set missing elevations in the {mesh_opts[GridInputType.NETCDF]} file to 0 m. Cells with missing "
        "elevation are never active, but their elevation enters the slope of neighbouring active cells. "
        f"Requires {mesh_opts[GridInputType.NETCDF]}.",
    )

    elmer_group = parser.add_argument_group("mesh.elmer", "Elmer mesh and its elevation.")

    add_mesh_argument(elmer_group, GridInputType.ELMER, "Path to the Elmer mesh file.")

    elmer_group.add_argument(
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

    elmer_group.add_argument(
        netcdf_dem_mesh_opt,
        type=Path,
        help="Path to the NetCDF mesh file. Optional if using --elmer-mesh. "
        "If --netcdf-dem-mesh is provided elevations will be read from the given NetCDF mesh file.",
    )

    elmer_group.add_argument(
        "--netcdf-dem-mesh-unstructured",
        type=Path,
        help="Path to an Elmer/Ice XIOS output file with surface elevation (zs) and ice thickness (h) at the nodes "
        f"of the {mesh_opts[GridInputType.ELMER]}, stored by node id (node id i at position i - 1). "
        f"Optional if using {mesh_opts[GridInputType.ELMER]}.",
    )

    forcing_group = parser.add_argument_group("forcing", "Meteorological forcing.")

    forcing_group.add_argument(
        "--forcing-dir",
        type=Path,
        help="Path to the folder containing NetCDF forcing files with meteorological data.",
    )

    physics_group = parser.add_argument_group("physics", "Physical processes.")

    grid_types_without_shading = set(GridConfig.mesh_arg_dests.keys()) - GridConfig.grid_types_supporting_shading
    shading_default_info = "(default: True for {}, False for {})".format(
        ", ".join(mesh_opts[g] for g in GridConfig.grid_types_supporting_shading),
        ", ".join(mesh_opts[g] for g in grid_types_without_shading),
    )

    physics_group.add_argument(
        "--shading",
        default=argparse.SUPPRESS,
        action=argparse.BooleanOptionalAction,
        help="Enable/disable shading. " + shading_default_info + " Not supported for runs on several MPI ranks.",
    )

    restart_group = parser.add_argument_group("restart", "Restart files.")

    example_restart_file_name = INIT.create_restart_file_name(CliDefaults.START_TIME.value)

    restart_group.add_argument(
        "--restart-dir",
        type=Path,
        help="Path to folder with restart files. At the end of the run EBFM will create a restart file here. "
        "If --restart-init is set there must be a restart file in this folder named after given --start-time "
        f"(e.g., '{example_restart_file_name}').",
    )

    restart_group.add_argument(
        "--restart-init",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Initialise from restart file in --restart-dir.",
    )

    restart_group.add_argument(
        "--restart-init-geometry",
        choices=[geometry.value for geometry in RestartGeometry],
        help="With --restart-init, continue on the glacier mask and surface elevation of the restart file "
        "('restart') or of the mesh ('mesh'). The two differ if a restart leg reuses the mesh of an earlier leg in "
        "which the surface changed, as it does in a run coupled to Elmer/Ice. Without this option, a restart stops "
        "if they differ. "
        f"'restart' is not supported with {mesh_opts[GridInputType.MATLAB]} and "
        f"{mesh_opts[GridInputType.NETCDF]}.",
    )

    output_group = parser.add_argument_group("output", "NetCDF output file.")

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
        action=argparse.BooleanOptionalAction,
        default=False,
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

    output_fields_group = output_group.add_mutually_exclusive_group()

    output_fields_group.add_argument(
        "--output-fields",
        type=_parse_output_fields,
        metavar="FIELD[,FIELD...]",
        help="Comma-separated names of the fields to write to the output file, e.g. 'smb,Tsurf,subT'. In a config "
        "file, an array of names. 'None', or an empty array in a config file, writes no output file. Without this "
        "option, all fields are written. The time and the grid are always written to the output file. "
        f"Fields: {', '.join(entry[0] for entry in OUTPUT_FIELDS)}. Only with --couple-to-icon-land: "
        f"{', '.join(entry[0] for entry in EBM_OUTPUT_FIELDS)}.",
    )

    output_fields_group.add_argument(
        "--skip-output-fields",
        type=_parse_output_fields,
        metavar="FIELD[,FIELD...]",
        help="Write all fields except these, e.g. 'melt,subT'. Same format and names as --output-fields, with which "
        "it cannot be combined.",
    )

    time_group = parser.add_argument_group("time", "Simulated period and time step.")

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
        "parallel", "Parallel runs and distributed meshes. Requires MPI; install via: pip install 'ebfm[mpi]'."
    )

    parallel_group.add_argument(
        "--local-group-label",
        type=str,
        default=argparse.SUPPRESS,
        help="MPI group label for the local EBFM communicator. Defaults to --component-name.",
    )

    parallel_group.add_argument(
        "--create-partitioning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="On N MPI ranks, create the partitioning of the grid into N partitions if it does not exist: "
        "MESH/partitioning.N for --elmer-mesh MESH, GRID.partitioning.N for --matlab-mesh or --netcdf-mesh "
        "GRID.mat or GRID.nc. The grid is split into N contiguous blocks of cells (see ebfm.grid.elmer.partitioning "
        "and ebfm.grid.structured.partitioning). Later runs reuse it. Elmer/Ice cannot run on it, so it blocks an "
        "Elmer/Ice run on N ranks with the same mesh directory.",
    )

    parallel_group.add_argument(
        "--check-grid-distribution",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Check before the time loop that every column is held by exactly one MPI rank. The check "
        "communicates the ids of all columns; skip it once a setup is known to distribute its grid correctly.",
    )

    logger_group = parser.add_argument_group("logging", "Logging to the console and to files.")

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

    diagnostics_group = parser.add_argument_group("diagnostics", "Diagnostics, reference snapshots, random seed.")

    diagnostics_group.add_argument(
        "--print-diagnostics",
        action=argparse.BooleanOptionalAction,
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

    performance_group = parser.add_argument_group("performance", "Numba and GPU configuration.")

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
        action=argparse.BooleanOptionalAction,
        default=False,
        help=("Enable the parallel Numba kernel. " "Requires numba; install via: pip install 'ebfm[performance]'. "),
    )

    performance_group.add_argument(
        "--with-gpu",
        action=argparse.BooleanOptionalAction,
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

    return parser


_COMMAND_LINE_ONLY_KEYS = ("help", "version", "config-file", "config-file-out", "dry-run")


def _config_file_sections(parser: ArgumentParser) -> dict[str, dict[str, argparse.Action]]:
    """Map each table of a config file, named like its section in --help, to the keys it may set.

    A key is the long option without the leading '--' and maps to its action.
    """
    sections: dict[str, dict[str, argparse.Action]] = {}
    for group in parser._action_groups:
        for action in group._group_actions:
            long_options = [option for option in action.option_strings if option.startswith("--")]
            key = long_options[0].removeprefix("--")
            if key not in _COMMAND_LINE_ONLY_KEYS:
                assert group.title is not None
                sections.setdefault(group.title, {})[key] = action
    return sections


def _config_file_keys(parser: ArgumentParser) -> dict[str, argparse.Action]:
    """Map each key a config file may set to its action, see _config_file_sections."""
    return {key: action for keys in _config_file_sections(parser).values() for key, action in keys.items()}


def _probe_parser(error: Callable[[str], NoReturn]) -> ArgumentParser:
    """Parser that only returns the values of the arguments given, without defaults, and requires none."""
    parser = build_parser(add_help=False)
    parser.error = error  # type: ignore[method-assign, assignment]
    for action in parser._actions:
        action.default = argparse.SUPPRESS
        action.required = False
    for group in parser._mutually_exclusive_groups:
        group.required = False
    return parser


def _given_values(tokens: list[str], error: Callable[[str], NoReturn]) -> dict[str, Any]:
    """Parse tokens and return the values of the arguments they set, by dest, without defaults.

    Tokens of unknown arguments are ignored.
    """
    given, _ = _probe_parser(error).parse_known_args(tokens)
    return vars(given)


def _config_file_tokens(parser: ArgumentParser, path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Translate a config file into command line tokens, one per argument.

    @param[in] parser the parser of EBFM
    @param[in] path   the TOML config file
    @returns the tokens and the values of the arguments the file sets, both by dest
    """

    def error(message: str) -> NoReturn:
        parser.error(f"--config-file {path}: {message}")

    try:
        with open(path, "rb") as f:
            config = tomllib.load(f)
    except OSError as e:
        error(e.strerror or str(e))
    except tomllib.TOMLDecodeError as e:
        error(str(e))

    sections = _config_file_sections(parser)
    section_of = {key: section for section, keys in sections.items() for key in keys}
    entries: list[tuple[str, str, Any]] = []

    def collect(table: dict[str, Any], section: str) -> None:
        for key, value in table.items():
            name = f"{section}.{key}" if section else key
            if isinstance(value, dict):
                if not any(s == name or s.startswith(f"{name}.") for s in sections):
                    error(f"unknown table [{name}]. Tables are the sections of 'ebfm --help': {', '.join(sections)}")
                collect(value, name)
            else:
                entries.append((section, key, value))

    collect(config, "")

    tokens: dict[str, str] = {}
    for section, key, value in entries:
        if key in _COMMAND_LINE_ONLY_KEYS:
            error(f"'{key}' can only be given on the command line")
        if key not in section_of:
            error(f"unknown key '{key}'. Keys are command line arguments without the leading '--', e.g. 'start-time'")
        if section != section_of[key]:
            where = f"in the table [{section}]" if section else "at the top level"
            error(f"'{key}' must be in the table [{section_of[key]}], not {where}")
        action = sections[section][key]
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                error(f"'{key}' must be true or false, got {value!r}")
            tokens[action.dest] = f"--{key}" if value else f"--no-{key}"
        elif action.type is _parse_output_fields:
            if not isinstance(value, list) or not all(isinstance(name, str) and name != "None" for name in value):
                error(f"'{key}' must be an array of field names, got {value!r}")
            tokens[action.dest] = f"--{key}={','.join(value) or 'None'}"
        else:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                error(f"'{key}' must be a string or a number, got {value!r}. Write times as strings, in quotes")
            tokens[action.dest] = f"--{key}={value}"
    return tokens, _given_values(list(tokens.values()), error)


def config_file_from_args(args: list[str], error: Callable[[str], NoReturn]) -> str:
    """Write the config file, as TOML, that sets the same arguments as the command line args, in tables by section.

    Only the arguments given in args are written, so the file leaves the defaults to EBFM. Values are written as
    given in args, so EBFM parses them from the file the same way. Arguments only for the command line, such as
    --config-file, are left out.

    @param[in] args  the command line arguments
    @param[in] error called with the message if args are invalid
    @returns the content of the config file
    """
    # Check types and choices, and reject unknown arguments
    _probe_parser(error).parse_args(args)

    raw_parser = _probe_parser(error)
    for action in raw_parser._actions:
        action.type = None
        action.choices = None
    raw_values = vars(raw_parser.parse_args(args))

    tables = []
    for section, keys in _config_file_sections(build_parser()).items():
        lines = []
        for key, action in keys.items():
            if action.dest not in raw_values:
                continue
            value = raw_values[action.dest]
            if isinstance(action, argparse.BooleanOptionalAction):
                text = "true" if value else "false"
            elif action.type is int:
                text = str(int(value))
            elif action.type is _parse_output_fields:
                text = json.dumps(_parse_output_fields(value))
            else:
                # A JSON string is a valid TOML basic string
                text = json.dumps(value, ensure_ascii=False)
            lines.append(f"{key} = {text}\n")
        if lines:
            tables.append(f"[{section}]\n" + "".join(lines))
    return "\n".join(tables)


def _overridden_dests(parser: ArgumentParser, values: dict[str, Any]) -> set[str]:
    """Dests that values override, including all dests of a mutually exclusive group values set one of."""
    dests = set(values)
    for group in parser._mutually_exclusive_groups:
        group_dests = {action.dest for action in group._group_actions}
        if group_dests & dests:
            dests |= group_dests
    return dests


def _check_config_file_consistency(
    parser: ArgumentParser, path: Path, file_values: dict[str, Any], cli_values: dict[str, Any]
) -> None:
    """Stop with an error if the config file and the command line give an argument different values.

    Two arguments of a mutually exclusive group, e.g. two meshes, one in the file and one on the command line, also
    count as different values.
    """

    def shown(value: Any) -> str:
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, timedelta):
            return isodate.duration_isoformat(value)
        if isinstance(value, list):
            return f"'{','.join(value) or 'None'}'"
        return f"'{value}'"

    option = {action.dest: f"--{key}" for key, action in _config_file_keys(parser).items()}
    conflicts = [
        f"{option[dest]} is {shown(file_values[dest])} in the config file but {shown(cli_values[dest])} on the "
        "command line"
        for dest in sorted(file_values.keys() & cli_values.keys())
        if file_values[dest] != cli_values[dest]
    ]
    for group in parser._mutually_exclusive_groups:
        dests = {action.dest for action in group._group_actions}
        for file_dest in sorted(dests & file_values.keys()):
            for cli_dest in sorted(dests & cli_values.keys() - {file_dest}):
                conflicts.append(
                    f"{option[file_dest]} in the config file is not allowed with {option[cli_dest]} on the command line"
                )
    if conflicts:
        parser.error(f"--config-file {path} and the command line disagree: " + "; ".join(conflicts))


def parse_cli_args(args: list[str] | None = None) -> Namespace:
    """Build the argument parser, parse args, and validate option compatibility.

    Handles --version early exit before required arguments are enforced.

    With --config-file, the arguments in the file are parsed together with args. CONFIG_PRIORITY decides about
    an argument given in both.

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

    if args is None:
        args = sys.argv[1:]

    global _parser
    parser = build_parser()
    _parser = parser
    mesh_opts = _mesh_opts()

    cli_values = _given_values(args, parser.error)
    if "config_file" in cli_values:
        path = cli_values["config_file"]
        file_tokens, file_values = _config_file_tokens(parser, path)
        if CONFIG_PRIORITY is ConfigPriority.COMMAND_LINE:
            overridden = _overridden_dests(parser, cli_values)
        else:
            _check_config_file_consistency(parser, path, file_values, cli_values)
            overridden = set()
        args = [token for dest, token in file_tokens.items() if dest not in overridden] + args

    tokens = args
    args = parser.parse_args(tokens)

    if args.config_file_out is not None:
        if args.config_file_out.exists():
            parser.error(f"--config-file-out {args.config_file_out} already exists.")
        args.config_file_content = config_file_from_args(tokens, parser.error)

    if args.dry_run and extract_active_coupling_features(args) and not args.fake_coupling:
        parser.error(
            "--dry-run is not supported for runs coupled via YAC, since the other components would wait for EBFM. "
            "Add --fake-coupling to check the arguments of a coupled run."
        )

    # Option compatibility checks — all user-facing, produce actionable error messages.
    if args.fill_missing_elevation and getattr(args, GridConfig.mesh_arg_dests[GridInputType.NETCDF], None) is None:
        parser.error(f"--fill-missing-elevation requires {mesh_opts[GridInputType.NETCDF]}")

    if args.elmer_mesh and args.elmer_mesh_crs_epsg is None:
        parser.error("--elmer-mesh-crs-epsg is required when using --elmer-mesh")

    for option, names in (
        ("--output-fields", args.output_fields),
        ("--skip-output-fields", args.skip_output_fields),
    ):
        ebm_fields = [entry[0] for entry in EBM_OUTPUT_FIELDS if entry[0] in (names or [])]
        if ebm_fields and not args.couple_to_icon_land:
            parser.error(f"{option} {','.join(ebm_fields)} requires --couple-to-icon-land.")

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


def write_config_file_out(args: Namespace, comm, logger) -> None:
    """Write the config file of --config-file-out, if given.

    Must be called on every rank of comm; rank 0 writes the file.

    @param[in] args   parsed CLI arguments
    @param[in] comm   EBFM's MPI communicator
    @param[in] logger logger for the file written
    """
    if args.config_file_out is None or comm.rank != 0:
        return
    args.config_file_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.config_file_out, "x") as f:
        f.write(args.config_file_content)
    logger.info(f"Wrote the arguments of this run to the config file {args.config_file_out}.")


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
    """Make a run on N > 1 MPI ranks use the partitioning of its grid into N partitions.

    The partitioning of an Elmer mesh MESH is MESH/partitioning.N, that of a MATLAB or NetCDF grid file GRID.mat or
    GRID.nc is GRID.partitioning.N. If it does not exist, rank 0 creates it with --create-partitioning, and the run
    stops with an error otherwise. Sets args.partitioning to it, None on a single rank, and args.partition_id to the
    partition this rank computes, rank + 1, so must be called before GridConfig is built, on every rank of comm.

    @param[in,out] args parsed CLI arguments
    @param[in]     comm EBFM's MPI communicator
    @param[in]     logger logger for the partitioning used
    """
    args.partitioning = None
    args.partition_id = comm.rank + 1
    if comm.size == 1:
        return

    (grid_type,) = [t for t, dest in GridConfig.mesh_arg_dests.items() if getattr(args, dest, None) is not None]
    grid_path = getattr(args, GridConfig.mesh_arg_dests[grid_type])
    if grid_type is GridInputType.ELMER:
        partitioning = elmer_partitioning.partitioning_dir(grid_path, comm.size)
        create = elmer_partitioning.partition_elmer_mesh
        coupling_hint = (
            " Elmer/Ice cannot run on it, so if Elmer/Ice runs on as many ranks with this mesh directory, partition "
            "the mesh with ElmerGrid instead."
        )
    else:
        partitioning = structured_partitioning.partitioning_dir(grid_path, comm.size)
        create = structured_partitioning.partition_grid
        coupling_hint = ""

    if not partitioning.is_dir():
        if not args.create_partitioning:
            _cli_error(
                f"EBFM runs on {comm.size} MPI ranks, so it needs a partitioning of the grid {grid_path} with one "
                f"partition per rank, {partitioning}, which does not exist. Pass --create-partitioning to let EBFM "
                f"create it there; later runs reuse it.{coupling_hint}"
            )
        error = None
        if comm.rank == 0:
            logger.info(f"Creating the partitioning {partitioning} of the grid...")
            try:
                create(grid_path, comm.size)
            except FileExistsError:
                pass  # created by another run in the meantime
            except (OSError, ValueError) as e:
                error = f"Could not create the partitioning {partitioning}: {e}"
        error = comm.bcast(error, root=0)
        if error:
            _cli_error(error)

    if comm.rank == 0:
        logger.info(f"Using the partitioning {partitioning} of the grid.")
    args.partitioning = partitioning
