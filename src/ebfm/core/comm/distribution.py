# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Which rank of EBFM's communicator holds which columns, and how to combine them on one rank or move them between the
ranks."""

import logging

import numpy as np
from numpy.typing import NDArray

from ebfm.core.comm import Comm

from .gather import ColumnGather
from .redistribute import ContiguousRedistribution, GlobalColumns

logger = logging.getLogger(__name__)


class ColumnDistribution:
    """
    The distribution of the columns over the ranks of EBFM's communicator.

    Construction is collective: all ranks of the communicator must take part.
    """

    comm: Comm
    # Ids of the columns this rank computes, in the order of the grid
    local_column_ids: NDArray[np.integer]
    # Summary of the columns of all ranks
    global_columns: GlobalColumns
    # Collects the columns of all ranks on the root rank
    column_gather: ColumnGather
    # Moves the columns to contiguous chunks ordered by id and back; None on a single rank or if not requested
    redistribution: ContiguousRedistribution | None

    def __init__(self, comm: Comm, column_ids: NDArray[np.integer], *, with_redistribution: bool = False):
        """
        @param[in] comm communicator whose ranks hold the columns
        @param[in] column_ids global ids of the columns this rank holds (grid["column_id"])
        @param[in] with_redistribution whether to create the redistribution on several ranks, the same on every rank
        """
        self.comm = comm
        self.local_column_ids = column_ids
        self.global_columns = GlobalColumns.from_local_ids(comm, column_ids)
        self.column_gather = ColumnGather(comm, column_ids)
        self.redistribution = None
        if with_redistribution and self.is_parallel:
            self.redistribution = ContiguousRedistribution(comm, column_ids, self.global_columns)

    @property
    def is_parallel(self) -> bool:
        """Whether the columns are distributed over several ranks."""
        return self.comm.size > 1

    @property
    def is_root(self) -> bool:
        """Whether this rank receives the columns that column_gather collects."""
        return self.column_gather.is_root

    def mean(self, values: NDArray) -> float:
        """
        Mean of a per-column field over the columns of all ranks, the same on every rank.

        Collective over comm. With a single rank it is np.mean(values). With several ranks it is the sum of the local
        sums divided by the number of columns, which adds the values in a different order, so it can differ from the
        serial mean in the last bits.

        @param[in] values this rank's values of the field, one per column
        """
        if not self.is_parallel:
            return np.mean(values)

        # MPI has no mean reduction; sum and count are reduced together, element-wise
        total, count = self.comm.allreduce(np.array([np.sum(values), len(values)], dtype=np.float64))
        return total / count

    def validate(self) -> None:
        """
        Check that every column is held by exactly one rank.

        Collective over comm. Raises a ValueError on every rank if a column is held by more than one rank.
        """
        if not self.is_parallel:
            return

        column_ids_per_rank = self.comm.gather(self.local_column_ids, root=0)
        n_duplicates = 0
        if self.comm.rank == 0:
            column_ids = np.concatenate(column_ids_per_rank)
            n_duplicates = len(column_ids) - len(np.unique(column_ids))
        n_duplicates = self.comm.bcast(n_duplicates, root=0)

        if n_duplicates > 0:
            raise ValueError(
                f"Some columns are held by more than one of the {self.comm.size} MPI ranks "
                f"({n_duplicates} duplicates). Each column must be held by exactly one rank, i.e. the "
                "grid must be distributed over the ranks."
            )

        if self.comm.rank == 0:
            logger.warning(
                f"Checked that each column is held by exactly one of the {self.comm.size} MPI ranks. The check "
                "communicates the ids of all columns; pass --no-check-grid-distribution to skip it."
            )
