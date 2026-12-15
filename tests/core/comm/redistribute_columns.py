# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check ContiguousRedistribution on 3 MPI ranks that hold the columns of a domain unevenly and out of id order.

Usage: mpirun -np 3 python redistribute_columns.py

Every column is held by one rank, and rank 2 holds none. The ids are not contiguous: they cluster at both ends of
their range, as the flat indices of the glacier cells of a structured grid may. Checks that the chunks are contiguous
rows of the columns ordered by id, in rank order and of equal size, that they hold the values of their columns, and
that moving them back restores the arrays of every rank.
"""

import numpy as np

from ebfm.core.comm import defaultComm as comm
from ebfm.core.comm.redistribute import ContiguousRedistribution

assert comm.size == 3, f"Run on 3 ranks, not {comm.size}."

column_ids = np.concatenate([10 + np.arange(20), 5000 + 3 * np.arange(10)])
rng = np.random.default_rng(0)
columns = rng.permutation(len(column_ids))
local_columns = {0: columns[:18], 1: columns[18:], 2: columns[:0]}[comm.rank]
local_ids = column_ids[local_columns]

redistribution = ContiguousRedistribution(comm, local_ids)
values = redistribution.redistribute(1.5 * local_ids)
layers = redistribution.redistribute(np.stack([local_ids, 2 * local_ids], axis=1).astype(np.int32))

chunk_ids = column_ids[redistribution.rows]
np.testing.assert_array_equal(redistribution.column_ids, chunk_ids)
np.testing.assert_array_equal(values, 1.5 * chunk_ids)
np.testing.assert_array_equal(layers, np.stack([chunk_ids, 2 * chunk_ids], axis=1))
assert layers.dtype == np.int32
assert redistribution.n_columns == len(column_ids)

np.testing.assert_array_equal(redistribution.redistribute_back(values), 1.5 * local_ids)
local_layers = redistribution.redistribute_back(layers)
np.testing.assert_array_equal(local_layers, np.stack([local_ids, 2 * local_ids], axis=1))
assert local_layers.dtype == np.int32

rows = comm.allgather((redistribution.rows.start, redistribution.rows.stop))
assert rows[0][0] == 0 and rows[-1][1] == len(column_ids), rows
assert all(previous[1] == following[0] for previous, following in zip(rows, rows[1:])), rows
assert all(stop - start == len(column_ids) // comm.size for start, stop in rows), rows

print(f"rank {comm.rank}: ok")
