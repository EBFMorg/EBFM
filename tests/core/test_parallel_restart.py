# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""A restart chain on several MPI ranks gives exactly the results of a restart chain on a single rank.

Each chain runs two days: the first writes a restart file, the second starts from it. The restart file does not
depend on the number of ranks: a run on several ranks writes the restart file of a run on a single rank, and the
second day continues from it on another number of ranks. The ranks write the restart file together if netCDF4 has
parallel support, and rank 0 writes it alone otherwise. Restart files of a partitioned Elmer mesh are also tested in
test_partitioned_mesh_run.
"""

from pathlib import Path

from test_parallel_runs import (
    CASES,
    _assert_same_results,
    _run,
    assert_same_variables,
    parallel_args,
    requires_mpirun,
)

from ebfm.core.restart import has_parallel_netcdf

_LEG_1 = ["--start-time", "1979-07-01T00:00:00Z", "--end-time", "1979-07-02T00:00:00Z"]
_LEG_2 = ["--start-time", "1979-07-02T00:00:00Z", "--end-time", "1979-07-03T00:00:00Z", "--restart-init"]
RESTART_FILES = ("restart_1979-07-02T00:00:00Z.nc", "restart_1979-07-03T00:00:00Z.nc")


def _leg(args: list[str], leg: list[str], n_ranks: int, chain: Path) -> Path:
    """Run one leg of a restart chain in chain, with the chain's restart directory; return the leg's workdir."""
    workdir = chain / ("leg1" if leg is _LEG_1 else "leg2")
    return _run([*args, *leg, "--restart-dir", str(chain / "restart")], n_ranks, workdir)


def _serial_chain(tmp_path: Path) -> Path:
    for leg in (_LEG_1, _LEG_2):
        _leg(CASES["matlab"], leg, 1, tmp_path / "serial")
    return tmp_path / "serial"


@requires_mpirun
def test_restart_chain_on_4_then_3_ranks_equals_serial_chain(tmp_path):
    serial = _serial_chain(tmp_path)
    args = parallel_args("matlab", tmp_path)

    # Both legs share a restart directory, so that the second leg starts from the restart file of the first
    chain = tmp_path / "np4_then_np3"
    leg_1 = _leg(args, _LEG_1, 4, chain)
    assert sorted(f.name for f in (chain / "restart").iterdir()) == [RESTART_FILES[0]]
    # Rank 0 writes the restart file alone, and warns about it, only if netCDF4 lacks parallel support
    log = "".join(f.read_text() for f in leg_1.glob("ebfm.log*"))
    assert ("netCDF4 has no parallel support" in log) == (not has_parallel_netcdf())
    assert_same_variables(serial / "restart" / RESTART_FILES[0], chain / "restart" / RESTART_FILES[0])

    _leg(args, _LEG_2, 3, chain)
    assert_same_variables(serial / "restart" / RESTART_FILES[1], chain / "restart" / RESTART_FILES[1])
    _assert_same_results(serial / "leg2", chain / "leg2")
