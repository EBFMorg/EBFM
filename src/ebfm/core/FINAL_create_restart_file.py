# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from netCDF4 import Dataset, date2num
from pathlib import Path
import numpy as np

import logging

from .restart import COLUMN_ID_VARIABLE, FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION, RESTART_VARIABLES

logger = logging.getLogger(__name__)


def main(OUT, io, column_ids: np.ndarray):
    """
    Write the restart file (boot file) if io["writebootfile"] is set.

    Writes the restart variables of the columns, ordered by column id, together with the column ids. Sets
    OUT["timelastsnow_netCDF"], also when no restart file is written.

    @param[in] OUT model state of the columns
    @param[in] io I/O settings: writebootfile and bootfileout, whose directory is created if it does not exist
    @param[in] column_ids ids of the columns (grid["column_id"])
    """
    # float64 even if all times are whole days, for which date2num returns integers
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

    column_ids = np.asarray(column_ids)
    order = np.argsort(column_ids, kind="stable")
    variables = {var_name: np.asarray(OUT[var_name])[order] for var_name in RESTART_VARIABLES}
    # netCDF has no boolean type
    variables["mask"] = variables["mask"].astype(np.int8)
    variables[COLUMN_ID_VARIABLE] = column_ids[order]

    os.makedirs(Path(io["bootfileout"]).parent, exist_ok=True)
    with Dataset(io["bootfileout"], "w", format="NETCDF4") as ncfile:
        ncfile.setncattr(FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION)
        for var_name, values in variables.items():
            _define_variable(ncfile, var_name, values.dtype, values.shape)[:] = values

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
