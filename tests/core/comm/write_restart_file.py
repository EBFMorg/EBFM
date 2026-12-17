# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the restart file written by 3 MPI ranks that hold the columns of a domain unevenly and out of id order.

Usage: mpirun -np 3 python write_restart_file.py <restart file>

Every column is held by one rank, and rank 2 holds none. The ids leave the middle third of their range empty, so rank 1
has no rows to write. With a redistribution, the ranks write together if netCDF4 has parallel support. Without one, and
without parallel support, rank 0 writes alone. Checks that in both cases the file holds the columns of all ranks,
ordered by id, with their values.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ebfm.core.FINAL_create_restart_file import main as write_restart_file
from ebfm.core.comm import defaultComm as comm
from ebfm.core.comm.distribution import ColumnDistribution
from ebfm.core.restart import COLUMN_ID_VARIABLE, PER_COLUMN_VARIABLES, PER_LAYER_VARIABLES

assert comm.size == 3, f"Run on 3 ranks, not {comm.size}."
NL = 4

column_ids = np.concatenate([10 + np.arange(20), 5000 + 3 * np.arange(10)])
columns = np.random.default_rng(0).permutation(len(column_ids))
local_ids = column_ids[{0: columns[:5], 1: columns[5:], 2: columns[:0]}[comm.rank]].astype(np.int32)


def state(ids: np.ndarray) -> dict[str, np.ndarray]:
    """A model state whose values derive from the column ids."""
    ids = ids.astype(np.float64)
    out = {name: 1000.0 * k + ids for k, name in enumerate(PER_COLUMN_VARIABLES)}
    out.update({name: 1000.0 * k + ids[:, None] + np.arange(NL) for k, name in enumerate(PER_LAYER_VARIABLES)})
    out["mask"] = ids % 2 == 0
    out["timelastsnow"] = np.array([datetime(1979, 1, 1, tzinfo=timezone.utc)] * len(ids))
    return out


restart_file = Path(sys.argv[1])
for with_redistribution in (True, False):
    distribution = ColumnDistribution(comm, local_ids, with_redistribution=with_redistribution)
    assert (distribution.redistribution is not None) == with_redistribution
    write_restart_file(state(local_ids), {"writebootfile": True, "bootfileout": restart_file}, distribution)
    comm.Barrier()

    if comm.rank == 0:
        expected = state(column_ids)
        with Dataset(restart_file) as nc:
            np.testing.assert_array_equal(nc[COLUMN_ID_VARIABLE][:], column_ids)
            for name in PER_COLUMN_VARIABLES + PER_LAYER_VARIABLES:
                if name != "timelastsnow_netCDF":
                    np.testing.assert_array_equal(nc[name][:], expected[name], err_msg=name)
        restart_file.unlink()
    comm.Barrier()

print(f"rank {comm.rank}: ok")
