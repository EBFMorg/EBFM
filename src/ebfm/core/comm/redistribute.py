# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the columns of the ranks of EBFM's communicator from the partitioning of the grid to contiguous chunks of the
columns ordered by id and back, e.g. for writing and reading a file of the whole domain in parallel."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ebfm.core.comm import Comm


@dataclass(frozen=True)
class GlobalColumns:
    """Summary of the columns of all ranks, the same on every rank."""

    count: int
    lowest_id: int
    highest_id: int

    @classmethod
    def from_local_ids(cls, comm: Comm, column_ids: NDArray[np.integer]) -> "GlobalColumns":
        """
        Collective over comm.

        @param[in] comm communicator whose ranks hold the columns
        @param[in] column_ids global ids of the columns this rank holds, may be empty
        """
        column_ids = np.asarray(column_ids, dtype=np.int64)
        # A rank without columns passes values that affect neither the minimum nor the maximum
        limits = np.iinfo(np.int64)
        count = len(column_ids)
        lowest_id = int(column_ids.min(initial=limits.max))
        highest_id = int(column_ids.max(initial=limits.min))
        if comm.size == 1:
            return cls(count, lowest_id, highest_id)

        from mpi4py import MPI

        return cls(
            count=comm.allreduce(count, op=MPI.SUM),
            lowest_id=comm.allreduce(lowest_id, op=MPI.MIN),
            highest_id=comm.allreduce(highest_id, op=MPI.MAX),
        )

    @property
    def id_range(self) -> int:
        """Length of the range of ids, including ids without a column."""
        return self.highest_id - self.lowest_id + 1 if self.count > 0 else 0


class ContiguousRedistribution:
    """
    Redistributes per-column arrays from the columns each rank computes to contiguous chunks of all columns, and back.

    Every rank computes the columns of its partition, scattered over the range of column ids. In the contiguous
    distribution, the r-th I/O rank holds the columns of the r-th of consecutive ranges of ids, ordered by id, which
    are the rows `rows` of the columns of all ranks ordered by id. By default, the ranges are equally long, and the
    chunks of the I/O ranks hold equally many columns, up to one, if no ids are missing in between, as for an Elmer
    mesh. Otherwise they differ in size, e.g. for the glacier cells of a structured grid, and may be empty.

    Every io_stride-th rank is an I/O rank, starting from rank 0. The chunks of all other ranks are empty. With ranks
    placed node by node, io_stride = ranks per node gives one I/O rank per node.

    The ranks need no ids of other ranks to find the chunk of a column, only the lowest and the highest id.

    Construction and every redistribution are collective: all ranks of the communicator must take part, in the same
    order.
    """

    def __init__(
        self,
        comm: Comm,
        column_ids: NDArray[np.integer],
        global_columns: GlobalColumns,
        io_stride: int = 1,
        first_ids: NDArray[np.integer] | None = None,
    ):
        """
        @param[in] comm communicator whose ranks hold the columns
        @param[in] column_ids global ids of the columns this rank holds (grid["column_id"]); no other rank may hold
            them, as ColumnDistribution.validate checks (the columns are independent, so there are no halos)
        @param[in] global_columns summary of the columns of all ranks
        @param[in] io_stride distance between the I/O ranks, 1 if all ranks are I/O ranks
        @param[in] first_ids first id of the range of every I/O rank but the first, in increasing order, the same on
            every rank; by default equally long ranges from global_columns.lowest_id to global_columns.highest_id
        """
        from mpi4py import MPI

        assert io_stride >= 1, f"io_stride must be at least 1, got {io_stride}."

        self.comm = comm
        column_ids = np.asarray(column_ids, dtype=np.int64)
        self.n_local_columns = len(column_ids)

        self.global_columns = global_columns

        # Block partition of the range of ids over the I/O ranks 0, io_stride, 2 * io_stride, ...: by default, the r-th
        # of them owns the ids from lowest_id + (r * id_range) // n_io_ranks on
        n_io_ranks = len(range(0, comm.size, io_stride))
        if first_ids is None:
            first_ids = (
                self.global_columns.lowest_id
                + (np.arange(1, n_io_ranks, dtype=np.int64) * self.global_columns.id_range) // n_io_ranks
            )
        assert len(first_ids) == n_io_ranks - 1, f"Expected {n_io_ranks - 1} first ids, got {len(first_ids)}."
        owners = io_stride * np.searchsorted(first_ids, column_ids, side="right")

        # Send the columns ordered by id, so that every rank receives each sender's columns ordered by id
        self._send_order = np.argsort(column_ids, kind="stable")
        self._send_counts = np.bincount(owners, minlength=comm.size)
        self._recv_counts = np.array(comm.alltoall(self._send_counts.tolist()), dtype=np.int64)

        received_ids = self._alltoallv(column_ids[self._send_order], self._send_counts, self._recv_counts)
        self._recv_order = np.argsort(received_ids, kind="stable")
        self.column_ids = received_ids[self._recv_order]

        n_chunk = len(self.column_ids)
        # Collective on every rank; the result is undefined on rank 0
        first = comm.exscan(n_chunk, op=MPI.SUM)
        first = 0 if comm.rank == 0 else first
        self.rows = slice(first, first + n_chunk)

    def compute2contiguous(self, local: NDArray) -> NDArray:
        """
        Move a per-column array from this rank's columns to its chunk.

        @param[in] local array whose first axis runs over this rank's columns, in the order of its column ids

        @returns the array for the columns of this rank's chunk, ordered by id
        """
        assert (
            local.shape[0] == self.n_local_columns
        ), f"Expected one row per column ({self.n_local_columns}), got an array of shape {local.shape}."
        return self._alltoallv(local[self._send_order], self._send_counts, self._recv_counts)[self._recv_order]

    def contiguous2compute(self, chunk: NDArray) -> NDArray:
        """
        Move a per-column array from this rank's chunk to its columns, the inverse of compute2contiguous.

        @param[in] chunk array whose first axis runs over the columns of this rank's chunk, ordered by id

        @returns the array for this rank's columns, in the order of its column ids
        """
        assert chunk.shape[0] == len(
            self.column_ids
        ), f"Expected one row per column of the chunk ({len(self.column_ids)}), got an array of shape {chunk.shape}."
        send = np.empty_like(chunk)
        send[self._recv_order] = chunk
        received = self._alltoallv(send, self._recv_counts, self._send_counts)
        local = np.empty_like(received)
        local[self._send_order] = received
        return local

    def _alltoallv(self, send: NDArray, send_rows: NDArray, recv_rows: NDArray) -> NDArray:
        """Send send_rows[r] rows of send to every rank r, in rank order, and receive recv_rows[r] rows from it."""
        send = np.ascontiguousarray(send)
        values_per_row = int(np.prod(send.shape[1:]))
        recv = np.empty((int(recv_rows.sum()), *send.shape[1:]), dtype=send.dtype)
        send_counts = send_rows * values_per_row
        recv_counts = recv_rows * values_per_row
        self.comm.Alltoallv(
            [send, (send_counts, np.cumsum(send_counts) - send_counts)],
            [recv, (recv_counts, np.cumsum(recv_counts) - recv_counts)],
        )
        return recv
