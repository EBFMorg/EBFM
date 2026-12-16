# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This file was generated with the help of AI tools.

"""`ebfm --config-file-out FILE ARGS...` and `ebfm --config-file FILE` give the same results.

Each run starts in a folder of its own, so both write their output to the same relative paths.
"""

import os
import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MATLAB_MESH = REPO_ROOT / "examples" / "dem_and_mask.mat"
TIMEOUT = 300

_ARGS = [
    "--matlab-mesh",
    str(MATLAB_MESH),
    "--no-shading",
    "--start-time",
    "1979-01-01T00:00:00",
    "--end-time",
    "1979-01-03T00:00:00",
    "--time-step",
    "PT12H",
    "--output-frequency",
    "P1D",
    "--calendar",
    "year_of_365_days",
    "--random-seed",
    "1",
    "--log-level-console",
    "DEBUG",
    "--log-file",
    "ebfm.log",
    "--print-diagnostics",
    "--dump-reference",
    "reference.npz",
]

# The existing config file sets a part of _ARGS and values the command line overrides
_EXISTING_CONFIG_FILE = """\
[mesh.matlab]
matlab-mesh = "{mesh}"

[physics]
shading = true

[time]
start-time = "1979-01-01T00:00:00"
end-time = "1979-01-10T00:00:00"
calendar = "year_of_365_days"

[diagnostics]
random-seed = 2
"""


def _ebfm(workdir: Path, *args: str) -> None:
    workdir.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "ebfm.main", *args]
    result = subprocess.run(cmd, cwd=workdir, env=os.environ, capture_output=True, text=True, timeout=TIMEOUT)
    assert result.returncode == 0, f"{' '.join(cmd)} failed:\n{result.stdout}\n{result.stderr}"


def _output_file(workdir: Path) -> Path:
    (output_file,) = (workdir / "Output").iterdir()
    return output_file


@pytest.mark.parametrize("with_existing_config_file", [False, True], ids=["command line", "command line and file"])
def test_config_file_out_repeats_the_run(tmp_path, with_existing_config_file):
    args = list(_ARGS)
    if with_existing_config_file:
        existing = tmp_path / "existing.toml"
        existing.write_text(_EXISTING_CONFIG_FILE.format(mesh=MATLAB_MESH))
        args = ["--config-file", str(existing), *args]

    _ebfm(tmp_path / "first", "--config-file-out", "my_file.toml", *args)
    _ebfm(tmp_path / "second", "--config-file", str(tmp_path / "first" / "my_file.toml"))

    with (
        np.load(tmp_path / "first" / "reference.npz") as first,
        np.load(tmp_path / "second" / "reference.npz") as second,
    ):
        assert first.files == second.files
        for key in first.files:
            np.testing.assert_array_equal(first[key], second[key], err_msg=key)

    first_output, second_output = _output_file(tmp_path / "first"), _output_file(tmp_path / "second")
    assert first_output.name == second_output.name
    with netCDF4.Dataset(first_output) as first, netCDF4.Dataset(second_output) as second:
        assert first.variables.keys() == second.variables.keys()
        for name in first.variables:
            np.testing.assert_array_equal(first[name][:], second[name][:], err_msg=name)


def test_dry_run_writes_the_config_file_only(tmp_path):
    _ebfm(tmp_path, "--config-file-out", "my_file.toml", "--dry-run", *_ARGS)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["ebfm.log", "my_file.toml"]
