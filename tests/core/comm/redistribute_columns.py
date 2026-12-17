# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check ContiguousRedistribution on 3 MPI ranks that hold the columns of a domain unevenly and out of id order.

Usage: mpirun -np 3 python redistribute_columns.py

Every column is held by one rank, and rank 2 holds none. Checks that the chunks are contiguous rows of the columns
ordered by id, in rank order and of the expected sizes, that they hold the values of their columns, and that moving
them back restores the arrays of every rank.
"""

import numpy as np

from ebfm.core.comm import defaultComm as comm
from ebfm.core.comm.redistribute import ContiguousRedistribution, GlobalColumns

assert comm.size == 3, f"Run on 3 ranks, not {comm.size}."

CONSECUTIVE_IDS = np.arange(30)
# Clustered at both ends of their range, as the flat indices of the glacier cells of a structured grid may be
CLUSTERED_IDS = np.concatenate([10 + np.arange(20), 5000 + 3 * np.arange(10)])

# name: (column ids, io_stride, columns per chunk)
CASES = {
    "consecutive": (CONSECUTIVE_IDS, 1, [10, 10, 10]),
    "consecutive, every 2nd rank": (CONSECUTIVE_IDS, 2, [15, 0, 15]),
    "consecutive, only rank 0": (CONSECUTIVE_IDS, 3, [30, 0, 0]),
    "clustered, empty middle third": (CLUSTERED_IDS, 1, [20, 0, 10]),
    "clustered, only rank 0": (CLUSTERED_IDS, 3, [30, 0, 0]),
}

for name, (column_ids, io_stride, columns_per_chunk) in CASES.items():
    columns = np.random.default_rng(0).permutation(len(column_ids))
    local_ids = column_ids[{0: columns[:18], 1: columns[18:], 2: columns[:0]}[comm.rank]]

    redistribution = ContiguousRedistribution(comm, local_ids, GlobalColumns.from_local_ids(comm, local_ids), io_stride)
    values = redistribution.compute2contiguous(1.5 * local_ids)
    layers = redistribution.compute2contiguous(np.stack([local_ids, 2 * local_ids], axis=1).astype(np.int32))

    chunk_ids = column_ids[redistribution.rows]
    np.testing.assert_array_equal(redistribution.column_ids, chunk_ids, err_msg=name)
    np.testing.assert_array_equal(values, 1.5 * chunk_ids, err_msg=name)
    np.testing.assert_array_equal(layers, np.stack([chunk_ids, 2 * chunk_ids], axis=1), err_msg=name)
    assert layers.dtype == np.int32, name
    assert redistribution.global_columns.count == len(column_ids), name

    np.testing.assert_array_equal(redistribution.contiguous2compute(values), 1.5 * local_ids, err_msg=name)
    local_layers = redistribution.contiguous2compute(layers)
    np.testing.assert_array_equal(local_layers, np.stack([local_ids, 2 * local_ids], axis=1), err_msg=name)
    assert local_layers.dtype == np.int32, name

    rows = comm.allgather((redistribution.rows.start, redistribution.rows.stop))
    assert rows[0][0] == 0 and rows[-1][1] == len(column_ids), (name, rows)
    assert all(previous[1] == following[0] for previous, following in zip(rows, rows[1:])), (name, rows)
    assert [stop - start for start, stop in rows] == columns_per_chunk, (name, rows)

print(f"rank {comm.rank}: ok")
