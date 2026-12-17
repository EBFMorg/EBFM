# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Content partially generated with the assistance of AI tools.
# Claude Code: Opus 5.5

"""
The firn layers do not depend on the glacier mask.

In a run coupled to Elmer/Ice, ElmerIce.update_mask replaces grid["mask"] every coupling step, so a column can
change between glacier (1) and non-glacier (0) at any time. These tests start from the layers INIT sets up and
change grid["mask"] between LOOP_SNOW steps the same way.
"""

import unittest

import numpy as np

from ebfm.core.comm import defaultComm
from ebfm.core.comm.distribution import ColumnDistribution
from ebfm.core.config import ColumnDiscretizationConfig

DT = 1.0 / 24.0
LAYER_FIELDS = ("subZ", "subD", "subT", "subW", "subS")


def _column_mass(OUT):
    """Ice, snow and water of each column (kg m-2)."""
    return np.sum(OUT["subD"] * OUT["subZ"] + OUT["subW"] + OUT["subS"], axis=1)


class TestGlacierMaskDoesNotChangeLayers(unittest.TestCase):
    def setUp(self):
        from ebfm.core import INIT, LOOP_SNOW

        self.INIT = INIT
        self.LOOP_SNOW = LOOP_SNOW
        self.C = INIT.init_constants()
        self.phys = {"snow_compaction": "firn+snow", "percolation": "normal"}
        self.column = ColumnDiscretizationConfig()

    def _make_case(self, mask):
        """Columns as INIT sets them up, in cold weather without snow, melt or rain."""
        grid = {"mask": np.array(mask, dtype=bool)}
        OUT, IN, _ = self.INIT.init_initial_conditions(
            self.C,
            grid,
            io={},
            time={"ts": 0.0},
            column=self.column,
            distribution=ColumnDistribution(defaultComm, np.arange(len(mask))),
            init_with_restart_file=False,
        )
        gpsum = len(mask)
        for name in ("melt", "moist_deposition", "moist_sublimation", "moist_condensation", "moist_evaporation"):
            OUT[name] = np.zeros(gpsum)
        IN["T"] = np.full(gpsum, self.C["T0"] - 10.0)
        IN["WS"] = np.full(gpsum, 4.0)
        IN["snow"] = np.zeros(gpsum)
        IN["rain"] = np.zeros(gpsum)
        IN["yearsnow"] = np.full((gpsum, self.column.nl), 500.0)
        IN["logyearsnow"] = np.log(IN["yearsnow"])
        return grid, OUT, IN

    def _step(self, grid, OUT, IN):
        self.LOOP_SNOW.main(self.C, OUT, IN, DT, grid, self.phys, self.column)

    def test_flipped_columns_keep_their_layers_and_mass(self):
        """A column that joins or leaves the glacier keeps its layer thicknesses and its mass.

        Nothing in this weather adds or removes mass, and the columns are solid ice, which does not compact, so
        any change comes from the layer management reacting to the mask.
        """
        grid, OUT, IN = self._make_case(mask=[True, False])
        subZ_initial = OUT["subZ"].copy()
        mass_initial = _column_mass(OUT)

        self._step(grid, OUT, IN)
        grid["mask"] = np.array([False, True])
        for _ in range(24):
            self._step(grid, OUT, IN)

        np.testing.assert_array_equal(OUT["subZ"], subZ_initial)
        np.testing.assert_allclose(_column_mass(OUT), mass_initial, rtol=1e-12)

    def test_column_off_the_glacier_still_merges_layers(self):
        """A column that leaves the glacier merges its layers like a glacier column.

        Snowfall pushes the layers down past the split points, which merging has to answer: it refills the deepest
        zone with the thick layers the snowfall shifts push out at the base.
        """
        grid, OUT, IN = self._make_case(mask=[True, True])
        grid["mask"] = np.array([True, False])
        IN["snow"][:] = 0.02  # 0.16 m of fresh snow, two grid shifts per step

        for _ in range(3):
            self._step(grid, OUT, IN)

        for name in LAYER_FIELDS:
            np.testing.assert_array_equal(OUT[name][1], OUT[name][0], err_msg=name)
        deepest_zone = OUT["subZ"][:, self.column.split[-1] - 1 :]
        np.testing.assert_allclose(deepest_zone, 2.0 ** len(self.column.split) * self.column.max_subZ, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
