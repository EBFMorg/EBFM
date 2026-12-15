# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
"""What a restart file contains, and the checks it has to satisfy.

Single source of truth for the state carried across a restart, shared by the writer
(`FINAL_create_restart_file`) and the loader (`INIT.init_initial_conditions`) so the two cannot
drift apart.

A restart file holds the columns of the whole domain, ordered by their global ids, and these ids in the variable
`column_id`, by which a run matches its rows to its columns. It does not depend on the number of MPI ranks or the
partitioning of the run that wrote it: on several ranks, all ranks write the file together if the netCDF library has
parallel support, and otherwise rank 0 gathers the columns of all ranks and writes it. Every rank reads a
contiguous chunk of the rows, and the ranks exchange them so that each holds the rows of its own columns.
"""

from enum import Enum
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from .comm import Comm, defaultComm
from .comm.redistribute import ContiguousRedistribution


class RestartGeometry(Enum):
    """Which glacier mask and surface elevation a restart continues on, if those of the restart file and the mesh
    differ."""

    RESTART = "restart"
    MESH = "mesh"


# Ids of the columns the rows of a restart file belong to (grid["column_id"])
COLUMN_ID_VARIABLE = "column_id"

# One value per snow/firn column: shape `(gpsum,)`.
PER_COLUMN_VARIABLES = (
    "snowmass",
    "Tsurf",
    "ys",
    "timelastsnow_netCDF",
    "alb_snow",
    "surface_elevation",
    "mask",
    "x",
    "y",
)

# One value per layer of every column: shape `(gpsum, nl)`.
PER_LAYER_VARIABLES = ("subZ", "subW", "subD", "subS", "subT", "subTmean")

# Every variable a restart file carries. The order is the order they are written in.
RESTART_VARIABLES = PER_LAYER_VARIABLES + PER_COLUMN_VARIABLES

# Global attribute holding the format of a restart file. Increase RESTART_FORMAT_VERSION whenever a run can no longer
# resume from a file of the previous format. Files without the attribute were written before it existed (EBFM v0.9.0
# or earlier) and have format 1.
FORMAT_VERSION_ATTRIBUTE = "restart_format_version"
RESTART_FORMAT_VERSION = 3
FORMAT_VERSION_WITHOUT_ATTRIBUTE = 1


def has_parallel_netcdf() -> bool:
    """Whether the netCDF library lets several MPI ranks write to one file of the format NETCDF4."""
    import netCDF4

    return bool(netCDF4.__has_parallel4_support__)


def partition_file_name(partition_id: int) -> str:
    """Name of the file of one partition in a directory of per-partition output files."""
    return f"part.{partition_id}.nc"


def expected_shape(var_name: str, gpsum: int, nl: int) -> tuple[int, ...] | None:
    """
    The shape a named restart variable must have.

    Parameters:
        var_name (str): Name of the variable as stored in the restart file
        gpsum (int): Number of columns
        nl (int): Number of layers per column

    Returns:
        tuple | None: the required shape, or None for a variable outside the manifest
    """
    if var_name in PER_LAYER_VARIABLES:
        return (gpsum, nl)
    if var_name in PER_COLUMN_VARIABLES:
        return (gpsum,)
    return None


def validate_format_version(format_version: int, source: Path) -> None:
    """
    Check that a restart file has the format this EBFM version writes.

    Parameters:
        format_version (int): The file's FORMAT_VERSION_ATTRIBUTE, or FORMAT_VERSION_WITHOUT_ATTRIBUTE if it has none
        source (Path): Restart file being loaded, for the error message

    Raises:
        ValueError: if the format version is not RESTART_FORMAT_VERSION
    """
    if format_version != RESTART_FORMAT_VERSION:
        raise ValueError(
            f"Restart file {source} has format version {format_version}, but this EBFM version reads and writes "
            f"format version {RESTART_FORMAT_VERSION}. Start the run without --restart-init instead."
        )


def validate_variable_shape(var_name: str, shape: tuple[int, ...], gpsum: int, nl: int, source: Path) -> None:
    """
    Check one restart variable against the configured column discretization.

    Variables in the manifest must have exactly the shape their group requires, which is what rules
    out a per-layer array stored per-column or vice versa. Anything else only has to carry a
    recognisable column axis, so a restart file may gain auxiliary variables without changes here.

    Parameters:
        var_name (str): Name of the variable as stored in the restart file
        shape (tuple): Shape the variable actually has in the file
        gpsum (int): Number of columns
        nl (int): Number of layers per column
        source (Path): Restart file the variable came from, for the error message

    Raises:
        ValueError: if the shape does not match
    """
    required = expected_shape(var_name, gpsum, nl)
    if required is not None:
        if shape != required:
            raise ValueError(
                f"Restart variable '{var_name}' in {source} has shape {shape}, " f"but must have shape {required}."
            )
        return

    if len(shape) > 2:
        raise ValueError(
            f"Restart variable '{var_name}' in {source} has {len(shape)} dimensions; "
            "restart files hold per-column and per-layer variables only."
        )
    if len(shape) == 1 and shape != (gpsum,):
        raise ValueError(
            f"Restart variable '{var_name}' in {source} has shape {shape}, "
            f"but every per-column variable must have shape {(gpsum,)}."
        )
    if len(shape) == 2 and shape != (gpsum, nl):
        raise ValueError(
            f"Restart variable '{var_name}' in {source} has shape {shape}, "
            f"but every per-layer variable must have shape {(gpsum, nl)}."
        )


def validate_all_variables_present(var_names, source: Path) -> None:
    """
    Check that a restart file carries every variable the model needs to resume.

    A missing variable is otherwise only noticed when the time loop indexes it, far from the cause.

    Parameters:
        var_names (Iterable[str]): Names present in the restart file
        source (Path): Restart file being loaded, for the error message

    Raises:
        ValueError: if any manifest variable or the column ids are absent
    """
    missing = [name for name in (*RESTART_VARIABLES, COLUMN_ID_VARIABLE) if name not in set(var_names)]
    if missing:
        raise ValueError(f"Restart file {source} is missing the required variable(s): {', '.join(missing)}.")


def read_restart_file(path: Path, nl: int, grid, comm: Comm = defaultComm) -> dict:
    """
    Read the rows of this rank's columns from a restart file.

    The rows are matched to the columns by the `column_id` variable. The grid may hold only some of the columns of the
    file.

    Collective over comm. On several ranks, every rank reads the rows of a contiguous chunk of the columns ordered by
    id, so that the ranks together read the file once, even if the ids of a rank's columns are scattered.

    Parameters:
        path (Path): Restart file to read
        nl (int): Number of layers per column
        grid (dict): This rank's part of the grid
        comm (Comm): Communicator of the ranks that hold the grid

    Returns:
        dict: every variable of the file except `column_id`, with the rows of this rank's columns

    Raises:
        ValueError: if the file does not match the columns
    """
    column_ids = np.asarray(grid["column_id"])
    redistribution = ContiguousRedistribution(comm, column_ids) if comm.size > 1 else None
    if redistribution is not None:
        column_ids = redistribution.column_ids

    with Dataset(path, "r") as ncfile:
        if FORMAT_VERSION_ATTRIBUTE in ncfile.ncattrs():
            format_version = ncfile.getncattr(FORMAT_VERSION_ATTRIBUTE)
        else:
            format_version = FORMAT_VERSION_WITHOUT_ATTRIBUTE
        validate_format_version(format_version, path)
        validate_all_variables_present(ncfile.variables, path)

        file_column_ids = _values(ncfile, COLUMN_ID_VARIABLE, path)
        n_file_columns = len(file_column_ids)
        rows = _rows_by_column_id(file_column_ids, column_ids, path)

        # Read the range of rows that holds the columns. A chunk has gaps only where the grid lacks columns of the file.
        first, last = (rows.min(), rows.max() + 1) if len(rows) else (0, 0)
        variables = {}
        for var_name, var in ncfile.variables.items():
            if var_name == COLUMN_ID_VARIABLE:
                continue
            validate_variable_shape(var_name, var.shape, n_file_columns, nl, path)
            if var.shape == ():
                # A variable without dimensions becomes a Python scalar
                variables[var_name] = _values(ncfile, var_name, path).item()
            else:
                values = _values(ncfile, var_name, path, slice(first, last))[rows - first]
                if redistribution is not None:
                    values = redistribution.redistribute_back(values)
                variables[var_name] = values
    return variables


def _values(ncfile: Dataset, var_name: str, path: Path, rows: slice = slice(None)) -> np.ndarray:
    """The values of rows of a variable of an open restart file, which must have no missing values."""
    var = ncfile.variables[var_name]
    # netCDF4 returns a numpy.ma.MaskedArray whenever the variable defines a fill value, regardless of whether any
    # missing values are actually present.
    var_data = var[:] if var.shape == () else var[rows]
    # Restart files are expected to be fully populated. Mixing masked arrays into the simulation state is unsafe:
    # numpy's masked-array ufuncs silently ignore `where=` when combining masks (only the data respects `where`), so
    # masks can leak into cells they should not and snowball across timesteps. Verify the assumption holds, then drop
    # down to a plain ndarray.
    assert not np.ma.is_masked(
        var_data
    ), f"Restart variable '{var_name}' in {path} contains missing values, which is not supported."
    if isinstance(var_data, np.ma.MaskedArray):
        var_data = var_data.data
    return np.asarray(var_data)


def _rows_by_column_id(file_column_ids, column_ids, path: Path):
    """The row of the file for each of column_ids."""
    sorter = np.argsort(file_column_ids, kind="stable")
    positions = np.minimum(np.searchsorted(file_column_ids, column_ids, sorter=sorter), len(sorter) - 1)
    rows = sorter[positions]

    is_missing = file_column_ids[rows] != column_ids
    if is_missing.any():
        raise ValueError(
            f"Restart file {path} holds no row for {is_missing.sum()} of the {len(column_ids)} columns, e.g. for "
            f"column id {column_ids[is_missing][0]}. It was written for a different grid."
        )
    return rows
