# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the columns of the ranks of EBFM's communicator from the partitioning of the grid to contiguous chunks of the
columns ordered by id, e.g. for writing a file of the whole domain in parallel."""

import numpy as np
from numpy.typing import NDArray

from ebfm.core.comm import Comm


class ContiguousRedistribution:
    """
    Redistributes per-column arrays from the columns each rank computes to contiguous chunks of all columns.

    Before, every rank holds the columns of its partition, scattered over the range of column ids. After, rank r holds
    the columns of a contiguous range of ids, ordered by id, which are the rows `rows` of the columns of all ranks
    ordered by id. The ranges follow the rank order and hold the same number of columns each, up to one. No rank needs
    the ids of all columns: the ranges are found from counts of ids, summed over the ranks.

    Construction and every redistribution are collective: all ranks of the communicator must take part, in the same
    order.
    """

    def __init__(self, comm: Comm, column_ids: NDArray[np.integer]):
        """
        @param[in] comm communicator whose ranks hold the columns
        @param[in] column_ids ids of the columns this rank holds (grid["column_id"]); no other rank may hold them
        """
        from mpi4py import MPI

        self.comm = comm
        column_ids = np.asarray(column_ids, dtype=np.int64)
        self.n_local_columns = len(column_ids)

        sorted_ids = np.sort(column_ids)
        no_ids = len(column_ids) == 0
        lowest = comm.allreduce(np.iinfo(np.int64).max if no_ids else int(sorted_ids[0]), op=MPI.MIN)
        highest = comm.allreduce(np.iinfo(np.int64).min if no_ids else int(sorted_ids[-1]), op=MPI.MAX)
        self.n_columns = comm.allreduce(len(column_ids), op=MPI.SUM)

        # Rank r + 1 starts at splitters[r], the smallest id with (r + 1) * n_columns // size columns below it, found
        # by bisection on the id. Every rank takes the same steps, since they depend on summed counts only.
        targets = np.arange(1, comm.size, dtype=np.int64) * self.n_columns // comm.size
        low = np.full(comm.size - 1, lowest, dtype=np.int64)
        high = np.full(comm.size - 1, highest + 1, dtype=np.int64)
        while self.n_columns > 0 and np.any(low < high):
            middle = low + (high - low) // 2
            below = np.zeros_like(middle)
            comm.Allreduce(np.searchsorted(sorted_ids, middle).astype(np.int64), below, op=MPI.SUM)
            is_enough = below >= targets
            high = np.where(is_enough, middle, high)
            low = np.where(is_enough, low, middle + 1)
        splitters = low
        destinations = np.searchsorted(splitters, column_ids, side="right")

        # Send the columns ordered by id, so that every rank receives each sender's columns ordered by id
        self._send_order = np.argsort(column_ids, kind="stable")
        self._send_counts = np.bincount(destinations, minlength=comm.size)
        self._recv_counts = np.array(comm.alltoall(self._send_counts.tolist()), dtype=np.int64)

        received_ids = self._alltoallv(column_ids[self._send_order])
        self._recv_order = np.argsort(received_ids, kind="stable")
        self.column_ids = received_ids[self._recv_order]

        n_chunk = len(self.column_ids)
        # Collective on every rank; the result is undefined on rank 0
        first = comm.exscan(n_chunk, op=MPI.SUM)
        first = 0 if comm.rank == 0 else first
        self.rows = slice(first, first + n_chunk)

    def redistribute(self, local: NDArray) -> NDArray:
        """
        Move a per-column array from this rank's columns to its chunk.

        @param[in] local array whose first axis runs over this rank's columns, in the order of its column ids

        @returns the array for the columns of this rank's chunk, ordered by id
        """
        assert (
            local.shape[0] == self.n_local_columns
        ), f"Expected one row per column ({self.n_local_columns}), got an array of shape {local.shape}."
        return self._alltoallv(local[self._send_order])[self._recv_order]

    def _alltoallv(self, send: NDArray) -> NDArray:
        """Send the rows of send to the ranks by self._send_counts, and receive the rows of self._recv_counts."""
        send = np.ascontiguousarray(send)
        values_per_row = int(np.prod(send.shape[1:]))
        recv = np.empty((int(self._recv_counts.sum()), *send.shape[1:]), dtype=send.dtype)
        send_counts = self._send_counts * values_per_row
        recv_counts = self._recv_counts * values_per_row
        self.comm.Alltoallv(
            [send, (send_counts, np.cumsum(send_counts) - send_counts)],
            [recv, (recv_counts, np.cumsum(recv_counts) - recv_counts)],
        )
        return recv
