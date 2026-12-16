# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""A coupled run split into two restart legs gives the results of the same run in one go.

The run covers two daily time steps on a small Elmer mesh, coupled to ICON-Land and Elmer/Ice through the
FakeCoupler. Elmer/Ice reports an ice thickness of 0 m and a surface elevation of 1000 m, so the glacier mask turns
from all ones to all zeros with the first exchange, and the elevation from the 0 m of the mesh to 1000 m. The second
leg starts from the restart file of the first and has to resume on both: it sends the ice fraction of that mask to
ICON-Land in its first time step, as the run in one go does in its second, and gets the same snowfall.

The second day is a Monday, the weekday the random forcing snows on, and the snowfall increases with the elevation of
the column. Snowfall is where the elevation shows: the surface temperature comes from ICON-Land, not from the
elevation-dependent air temperature. The wind speed, the only random field of the random forcing, is fixed, so that a
restarted leg gets the same forcing as the run in one go.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ELMER_MESH = REPO_ROOT / "tests" / "data" / "elmer_mesh" / "MESH"
TIMEOUT = 300

DAY_1, DAY_2, DAY_3 = "1979-01-07T00:00:00Z", "1979-01-08T00:00:00Z", "1979-01-09T00:00:00Z"

# Sums since the start of a run
_NOT_RESTART_STATE = {"smb_cumulative", "surfH"}

# Runs EBFM with a constant wind speed and Elmer/Ice reporting no ice, and records the ice fraction sent to ICON-Land
# in ICEFRACT_FILE
_RUN_WITHOUT_ICE = """
import atexit, dataclasses, os
import numpy as np
np.random.uniform = lambda low, high: 0.5 * (low + high)
from ebfm.coupling.couplers.fakeCoupler import FakeCoupler

register = FakeCoupler._register_fake_values
def register_without_ice(self, field_config):
    if field_config.name == "ice_thickness":
        field_config = dataclasses.replace(field_config, value=0.0)
    register(self, field_config)
FakeCoupler._register_fake_values = register_without_ice

sent_icefract = []
put = FakeCoupler._put
def record_icefract(self, component_name, field_name, data):
    if field_name == "icefract":
        sent_icefract.append(np.array(data))
    return put(self, component_name, field_name, data)
FakeCoupler._put = record_icefract
atexit.register(lambda: np.save(os.environ["ICEFRACT_FILE"], np.array(sent_icefract)))

from ebfm.main import main; main()
"""


def _run(workdir: Path, name: str, start: str, end: str, *args: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Run EBFM from start to end in workdir; return its --dump-reference snapshot and the ice fraction per step."""
    cmd = [
        sys.executable,
        "-c",
        _RUN_WITHOUT_ICE,
        "--elmer-mesh",
        str(ELMER_MESH),
        "--elmer-mesh-crs-epsg",
        "3413",
        "--couple-to-icon-land",
        "--couple-to-elmer-ice",
        "--fake-coupling",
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
    icefract_file = workdir / f"{name}_icefract.npy"
    env = {**os.environ, "ICEFRACT_FILE": str(icefract_file)}
    result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    assert result.returncode == 0, f"{' '.join(cmd)} failed:\n{result.stdout}\n{result.stderr}"
    with np.load(workdir / f"{name}.npz") as reference:
        return dict(reference), np.load(icefract_file)


def test_coupled_restart_chain_equals_run_in_one_go(tmp_path):
    in_one_go, icefract_in_one_go = _run(tmp_path, "in_one_go", DAY_1, DAY_3)
    _run(tmp_path, "leg_1", DAY_1, DAY_2, "--restart-dir", "restart")
    chain, icefract_leg_2 = _run(
        tmp_path,
        "leg_2",
        DAY_2,
        DAY_3,
        "--restart-dir",
        "restart",
        "--restart-init",
        "--restart-init-geometry",
        "restart",
    )

    # The mask the first exchange with Elmer/Ice set, not the one of initialization
    np.testing.assert_array_equal(icefract_in_one_go[1], 0.0)
    np.testing.assert_array_equal(icefract_leg_2, icefract_in_one_go[1:])

    assert sorted(chain) == sorted(in_one_go)
    for key in sorted(in_one_go.keys() - _NOT_RESTART_STATE):
        np.testing.assert_array_equal(chain[key], in_one_go[key], err_msg=key)
