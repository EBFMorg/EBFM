# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from netCDF4 import Dataset, date2num
from pathlib import Path
import numpy as np

import logging

from .comm.gather import ColumnGather
from .comm.redistribute import ContiguousRedistribution
from .restart import (
    COLUMN_ID_VARIABLE,
    FORMAT_VERSION_ATTRIBUTE,
    RESTART_FORMAT_VERSION,
    RESTART_VARIABLES,
    has_parallel_netcdf,
)

logger = logging.getLogger(__name__)


def main(OUT, io, column_gather: ColumnGather, redistribution: ContiguousRedistribution | None = None):
    """
    Write the restart file (boot file) of the whole domain if io["writebootfile"] is set.

    Writes the restart variables of the columns of all ranks, ordered by column id, together with the column ids,
    so that the file does not depend on the partitioning of the run. Sets OUT["timelastsnow_netCDF"], also when no
    restart file is written.

    Collective over the ranks of column_gather if io["writebootfile"] is set. With redistribution and a netCDF library
    with parallel support, the ranks move their columns to contiguous chunks of the columns ordered by id and write
    their chunks to the file together. Otherwise, rank 0 gathers the columns of all ranks and writes the file.

    @param[in] OUT model state of this rank's columns
    @param[in] io I/O settings: writebootfile and bootfileout, whose directory is created if it does not exist
    @param[in] column_gather gathers the columns of all ranks on rank 0
    @param[in] redistribution moves the columns of all ranks to contiguous chunks, None on a single rank
    """
    # float64 even if all times are whole days, for which date2num returns integers
    if len(OUT["timelastsnow"]) == 0:
        # date2num rejects an empty array, which a rank without columns holds
        OUT["timelastsnow_netCDF"] = np.empty(0, dtype=np.float64)
    else:
        OUT["timelastsnow_netCDF"] = np.asarray(
            date2num(
                OUT["timelastsnow"],
                units="days since 1970-01-01 00:00:00",
                calendar="gregorian",
            ),
            dtype=np.float64,
        )

    if not io["writebootfile"]:
        return

    if redistribution is not None and has_parallel_netcdf():
        _write_in_parallel(OUT, io, redistribution)
    else:
        _write_on_rank_0(OUT, io, column_gather)


def _restart_variables(OUT) -> dict[str, np.ndarray]:
    """The restart variables of this rank's columns, with types that netCDF can store."""
    variables = {var_name: np.asarray(OUT[var_name]) for var_name in RESTART_VARIABLES}
    # netCDF has no boolean type
    variables["mask"] = variables["mask"].astype(np.int8)
    return variables


def _write_on_rank_0(OUT, io, gather: ColumnGather) -> None:
    """Gather the columns of all ranks on rank 0, which writes the file."""
    variables = {var_name: gather.gather(values) for var_name, values in _restart_variables(OUT).items()}
    if not gather.is_root:
        return

    # On a single rank, the gather returns the columns in grid order, e.g. Elmer elements in file order
    all_column_ids = np.asarray(gather.column_ids)
    order = np.argsort(all_column_ids, kind="stable")
    variables = {var_name: values[order] for var_name, values in variables.items()}
    variables[COLUMN_ID_VARIABLE] = all_column_ids[order]

    os.makedirs(Path(io["bootfileout"]).parent, exist_ok=True)
    with Dataset(io["bootfileout"], "w", format="NETCDF4") as ncfile:
        ncfile.setncattr(FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION)
        for var_name, values in variables.items():
            _define_variable(ncfile, var_name, values.dtype, values.shape)[:] = values

    logger.info(f"Boot file saved to {io['bootfileout']}")


def _write_in_parallel(OUT, io, redistribution: ContiguousRedistribution) -> None:
    """Move the columns to contiguous chunks ordered by id, which every rank writes to its rows of the file."""
    from mpi4py import MPI

    comm = redistribution.comm
    variables = {
        var_name: redistribution.compute2contiguous(values) for var_name, values in _restart_variables(OUT).items()
    }
    variables[COLUMN_ID_VARIABLE] = redistribution.column_ids

    if comm.rank == 0:
        os.makedirs(Path(io["bootfileout"]).parent, exist_ok=True)
    comm.Barrier()

    # Defining the file, its dimensions and variables is collective; every rank writes its rows independently
    with Dataset(io["bootfileout"], "w", format="NETCDF4", parallel=True, comm=comm, info=MPI.Info()) as ncfile:
        ncfile.setncattr(FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION)
        for var_name, values in variables.items():
            _define_variable(ncfile, var_name, values.dtype, (redistribution.global_columns.count, *values.shape[1:]))
        # Ends the define mode on every rank. The first write would do so too, but a rank with an empty chunk has none.
        ncfile.sync()
        for var_name, values in variables.items():
            if len(values) > 0:
                ncfile[var_name][redistribution.rows] = values

    if comm.rank == 0:
        logger.info(f"Boot file saved to {io['bootfileout']}")


def _define_variable(ncfile: Dataset, var_name: str, dtype, shape: tuple[int, ...]):
    """Define a variable of the open restart file, with one dimension of its own per axis."""
    dims = []
    for dimsize in shape:
        dim_name = f"{var_name}_dim{len(dims)}"
        if dim_name not in ncfile.dimensions:
            ncfile.createDimension(dim_name, dimsize)
        dims.append(dim_name)

    return ncfile.createVariable(var_name, dtype, tuple(dims))
