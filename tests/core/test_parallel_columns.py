# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Columns distributed over several MPI ranks are held by exactly one rank each, gathered on one rank or redistributed
in column id order, written to and read from a restart file, and reduced over all ranks."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ebfm.core.comm import defaultComm
from ebfm.core.comm.distribution import ColumnDistribution
from ebfm.core.comm.gather import ColumnGather
from ebfm.core.comm.redistribute import GlobalColumns

COMM_TESTS = Path(__file__).resolve().parent / "comm"
TIMEOUT = 120

requires_mpirun = pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="mpirun or mpi4py not available",
)


def _mpirun(n_ranks: int, script: str, *args: str) -> subprocess.CompletedProcess:
    # Once mpi4py has initialised MPI in this process, the process environment holds the launcher variables of an
    # MPI singleton, and an mpirun inheriting them exits 1 without running anything.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_", "HYDRA_"))}
    cmd = ["mpirun", "-np", str(n_ranks), sys.executable, str(COMM_TESTS / script), *args]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT)


def test_single_rank_gathers_without_communication():
    column_ids = np.array([4, 2, 9])
    values = np.array([1.0, 2.0, 3.0])

    gather = ColumnGather(defaultComm, column_ids)

    assert gather.is_root
    assert gather.gather(values) is values
    assert gather.column_ids is column_ids


@requires_mpirun
def test_gather_on_three_ranks():
    result = _mpirun(3, "gather_columns.py")

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: ok" in result.stdout, result.stdout + result.stderr


@requires_mpirun
def test_redistribution_to_contiguous_chunks_on_three_ranks():
    result = _mpirun(3, "redistribute_columns.py")

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: ok" in result.stdout, result.stdout + result.stderr


@requires_mpirun
def test_restart_file_written_on_three_ranks(tmp_path):
    result = _mpirun(3, "write_restart_file.py", str(tmp_path / "restart.nc"))

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: ok" in result.stdout, result.stdout + result.stderr


@requires_mpirun
def test_restart_file_read_on_three_ranks(tmp_path):
    result = _mpirun(3, "read_restart_file.py", str(tmp_path / "restart.nc"))

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: ok" in result.stdout, result.stdout + result.stderr


def test_domain_mean_on_a_single_rank_is_the_serial_mean():
    values = np.array([61.3, 78.2, 80.1, 72.9])

    assert ColumnDistribution(defaultComm, np.arange(4)).mean(values) == np.mean(values)


@requires_mpirun
def test_domain_mean_on_three_ranks():
    result = _mpirun(3, "domain_mean.py")

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: ok" in result.stdout, result.stdout + result.stderr


def test_single_rank_holds_every_column():
    ColumnDistribution(defaultComm, np.array([4, 2, 9])).validate()  # must not raise


def test_single_rank_needs_no_redistribution():
    distribution = ColumnDistribution(defaultComm, np.array([4, 2, 9], dtype=np.int32), with_redistribution=True)

    assert distribution.is_root
    assert not distribution.is_parallel
    assert distribution.redistribution is None
    assert distribution.global_columns == GlobalColumns(count=3, lowest_id=2, highest_id=9)


@requires_mpirun
@pytest.mark.parametrize(
    "mode, expected",
    [("distinct", "ok"), ("duplicate", "Some columns are held by more than one of the 3 MPI ranks")],
)
def test_grid_distribution_on_three_ranks(mode, expected):
    result = _mpirun(3, "validate_grid_distribution.py", mode)

    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(3):
        assert f"rank {rank}: {expected}" in result.stdout, result.stdout + result.stderr
