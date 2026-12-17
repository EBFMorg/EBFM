# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the rows of a restart file read by 3 MPI ranks that hold the columns of a grid unevenly and out of id order.

Usage: mpirun -np 3 python read_restart_file.py <restart file>

Every column is held by one rank, and rank 2 holds none. The file also holds columns that the grid lacks, before,
between and after those of the grid. Checks that every rank gets the rows of its own columns, in their order, with and
without a redistribution, and that with one no rank reads more than a chunk of the file.
"""

import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ebfm.core import restart
from ebfm.core.comm import defaultComm as comm
from ebfm.core.comm.distribution import ColumnDistribution
from ebfm.core.restart import (
    COLUMN_ID_VARIABLE,
    FORMAT_VERSION_ATTRIBUTE,
    PER_COLUMN_VARIABLES,
    PER_LAYER_VARIABLES,
    RESTART_FORMAT_VERSION,
)

assert comm.size == 3, f"Run on 3 ranks, not {comm.size}."
NL = 4

file_column_ids = 10 + np.arange(40)
grid_column_ids = np.delete(file_column_ids, [0, 1, 15, 16, 17, 39])
columns = np.random.default_rng(0).permutation(len(grid_column_ids))
local_ids = grid_column_ids[{0: columns[:5], 1: columns[5:], 2: columns[:0]}[comm.rank]]


def state(ids: np.ndarray) -> dict[str, np.ndarray]:
    """Restart variables whose values derive from the column ids."""
    out = {name: 1000.0 * k + ids for k, name in enumerate(PER_COLUMN_VARIABLES)}
    out.update({name: 1000.0 * k + ids[:, None] + np.arange(NL) / 10 for k, name in enumerate(PER_LAYER_VARIABLES)})
    return out


restart_file = Path(sys.argv[1])
if comm.rank == 0:
    with Dataset(restart_file, "w") as nc:
        nc.setncattr(FORMAT_VERSION_ATTRIBUTE, RESTART_FORMAT_VERSION)
        nc.createDimension("column", len(file_column_ids))
        nc.createDimension("layer", NL)
        nc.createVariable(COLUMN_ID_VARIABLE, "i8", ("column",))[:] = file_column_ids
        for name, values in state(file_column_ids).items():
            nc.createVariable(name, "f8", ("column", "layer")[: values.ndim])[:] = values
comm.Barrier()

rows_read = []
read_values = restart._values


def recorded_values(ncfile, var_name, path, *rows):
    values = read_values(ncfile, var_name, path, *rows)
    if var_name != COLUMN_ID_VARIABLE:
        rows_read.append(len(values))
    return values


restart._values = recorded_values
for with_redistribution in (True, False):
    distribution = ColumnDistribution(comm, local_ids, with_redistribution=with_redistribution)
    assert (distribution.redistribution is not None) == with_redistribution
    rows_read.clear()
    variables = restart.read_restart_file(restart_file, NL, distribution)

    expected = state(local_ids)
    assert sorted(variables) == sorted(expected)
    for name in expected:
        np.testing.assert_array_equal(variables[name], expected[name], err_msg=name)
    if with_redistribution:
        # A third of the range of the grid's column ids, which are consecutive in the file
        n_ids = grid_column_ids[-1] - grid_column_ids[0] + 1
        assert max(rows_read) <= n_ids // comm.size + 1, rows_read

print(f"rank {comm.rank}: ok")
