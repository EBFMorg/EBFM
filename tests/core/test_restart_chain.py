# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""A run split into two restart legs gives the results of the same run in one go.

The run covers two daily time steps of the MATLAB example. It snows on the first day, a Monday, the weekday the
random forcing snows on, and the snow albedo decays on the dry second day. The wind speed, the only random field of
the random forcing, is fixed, so that a restarted leg gets the same forcing as the run in one go.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MATLAB_MESH = REPO_ROOT / "examples" / "dem_and_mask.mat"
TIMEOUT = 300

DAY_1, DAY_2, DAY_3 = "1979-01-01T00:00:00Z", "1979-01-02T00:00:00Z", "1979-01-03T00:00:00Z"

# Sums since the start of a run
_NOT_RESTART_STATE = {"smb_cumulative", "surfH"}

_RUN_WITH_CONSTANT_WIND_SPEED = (
    "import numpy as np; np.random.uniform = lambda low, high: 0.5 * (low + high); "
    "from ebfm.main import main; main()"
)


def _run(workdir: Path, name: str, start: str, end: str, *args: str) -> dict[str, np.ndarray]:
    """Run EBFM from start to end in workdir; return its --dump-reference snapshot."""
    cmd = [
        sys.executable,
        "-c",
        _RUN_WITH_CONSTANT_WIND_SPEED,
        "--matlab-mesh",
        str(MATLAB_MESH),
        "--no-shading",
        "--start-time",
        start,
        "--end-time",
        end,
        "--time-step",
        "P1D",
        "--output-dir",
        name,
        "--dump-reference",
        f"{name}.npz",
        *args,
    ]
    result = subprocess.run(cmd, cwd=workdir, env=os.environ, capture_output=True, text=True, timeout=TIMEOUT)
    assert result.returncode == 0, f"{' '.join(cmd)} failed:\n{result.stdout}\n{result.stderr}"
    with np.load(workdir / f"{name}.npz") as reference:
        return dict(reference)


def test_restart_chain_equals_run_in_one_go(tmp_path):
    in_one_go = _run(tmp_path, "in_one_go", DAY_1, DAY_3)
    _run(tmp_path, "leg_1", DAY_1, DAY_2, "--restart-dir", "restart")
    chain = _run(tmp_path, "leg_2", DAY_2, DAY_3, "--restart-dir", "restart", "--restart-init")

    assert sorted(chain) == sorted(in_one_go)
    for key in sorted(in_one_go.keys() - _NOT_RESTART_STATE):
        np.testing.assert_array_equal(chain[key], in_one_go[key], err_msg=key)
