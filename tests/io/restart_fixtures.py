# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

"""Restart files for the tests of ebfm.io, written by EBFM's restart writer."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ebfm.core.FINAL_create_restart_file import main as write_restart_file
from ebfm.core.restart import PER_COLUMN_VARIABLES, PER_LAYER_VARIABLES

NL = 4


def restart_state(column_ids) -> dict[str, np.ndarray]:
    """A model state whose values derive from the column ids, so that every row identifies its column."""
    ids = np.asarray(column_ids, dtype=np.float64)
    state = {name: 1000.0 * k + ids for k, name in enumerate(PER_COLUMN_VARIABLES)}
    layers = np.arange(NL)
    state.update({name: 1000.0 * k + 10.0 * ids[:, np.newaxis] + layers for k, name in enumerate(PER_LAYER_VARIABLES)})
    # The writer derives timelastsnow_netCDF, in days since 1970-01-01, from timelastsnow
    state["timelastsnow"] = np.array([datetime(1979, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in ids])
    state["timelastsnow_netCDF"] = (datetime(1979, 1, 1) - datetime(1970, 1, 1)).days + ids
    return state


def write_restart(path: Path, column_ids) -> None:
    """Write a restart file of the columns column_ids, in this order."""
    state = restart_state(column_ids)
    write_restart_file(state, {"writebootfile": True, "bootfileout": path}, np.asarray(column_ids))
