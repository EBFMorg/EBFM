# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
"""Output configuration for EBFM.

This file provides the configuration of the NetCDF output file for EBFM.
"""

from argparse import Namespace
from datetime import timedelta
from pathlib import Path

# Fields of the output file: name, units, how a record is formed over the output interval, description
OUTPUT_FIELDS = [
    ["smb", "m w.e.", "sum", "Climatic mass balance"],
    ["Tsurf", "K", "mean", "Surface temperature"],
    ["climT", "K", "mean", "Air temperature"],
    ["climP", "m w.e.", "sum", "Precipitation"],
    ["climC", "fraction", "mean", "Cloud cover"],
    ["climRH", "fraction", "mean", "Relative humidity"],
    ["climWS", "m s-1", "mean", "Wind speed"],
    ["climPres", "Pa", "mean", "Air pressure"],
    ["climrain", "m w.e.", "sum", "Rainfall"],
    ["climsnow", "m w.e.", "sum", "Snowfall"],
    ["snowmass", "m w.e.", "mean", "Snow mass"],
    ["smb_cumulative", "m w.e.", "mean", "Cumulative mass balance"],
    ["melt", "m w.e.", "sum", "Melt"],
    ["refr", "m w.e.", "sum", "Refreezing"],
    ["runoff", "m w.e.", "sum", "Runoff"],
    ["runoff_surf", "m w.e.", "sum", "Surface runoff"],
    ["runoff_slush", "m w.e.", "sum", "Slush runoff"],
    ["SWin", "W m^-2", "mean", "Incoming SW radiation"],
    ["SWout", "W m^-2", "mean", "Reflected SW radiation"],
    ["LWin", "W m^-2", "mean", "Incoming LW radiation"],
    ["LWout", "W m^-2", "mean", "Outgoing LW radiation"],
    ["SHF", "W m^-2", "mean", "Sensible heat flux"],
    ["LHF", "W m^-2", "mean", "Latent heat flux"],
    ["GHF", "W m^-2", "mean", "Subsurface heat flux"],
    ["surfH", "m", "sample", "Surface height"],
    ["albedo", "fraction", "mean", "Albedo"],
    ["shade", "fraction", "mean", "Shading (0=not shaded, 1=shaded)"],
    ["subD", "kg m^-3", "sample", "Density"],
    ["subT", "K", "sample", "Temperature"],
    ["subS", "mm w.e.", "sample", "Slush water content"],
    ["subW", "mm w.e.", "sample", "Irreducible water"],
    ["subZ", "m", "sample", "Layer thickness"],
]

# Coupled to ICON-Land: Tsurf/melt are taken from ICON-Land, EBFM's own energy balance is kept as a diagnostic
EBM_OUTPUT_FIELDS = [
    ["ebm_Tsurf", "K", "mean", "Surface temperature of EBFM's own energy balance"],
    ["ebm_melt", "m w.e.", "sum", "Melt of EBFM's own energy balance"],
    ["ebm_Emelt", "W m^-2", "mean", "Melt energy of EBFM's own energy balance"],
]


def select_output_fields(
    candidates: list[list[str]], selected: list[str] | None, skipped: list[str] | None
) -> list[list[str]]:
    """
    Select the fields to write to the output file.

    - Neither selected nor skipped given: all candidates.
    - Only selected given: the candidates named in it, none if it is empty.
    - Only skipped given: the candidates not named in it, all if it is empty.
    - Both given: not allowed.

    @param[in] candidates fields available in this run, as entries of OUTPUT_FIELDS and EBM_OUTPUT_FIELDS
    @param[in] selected   names of the fields to write (--output-fields), None if not given
    @param[in] skipped    names of the fields not to write (--skip-output-fields), None if not given
    @returns the entries of candidates to write, in the order of candidates
    """
    assert selected is None or skipped is None, "Output fields can be either selected or skipped, not both."
    unknown = set(selected or skipped or []) - {field[0] for field in candidates}
    assert not unknown, f"Output fields {sorted(unknown)} are not available in this run."

    if selected is not None:
        return [field for field in candidates if field[0] in selected]
    if skipped is not None:
        return [field for field in candidates if field[0] not in skipped]
    return candidates


class OutputConfig:
    """Configuration of the NetCDF output file."""

    def __init__(self, args: Namespace):
        """
        Initialize output configuration from command line arguments.

        @param[in] args command line arguments
        """
        # Relative paths are relative to the working directory
        self.output_dir: Path = Path.cwd() / args.output_dir
        self.allow_overwrite: bool = args.allow_output_overwrite
        # Interval between two output records
        self.output_frequency: timedelta = args.output_frequency
        # Entries of OUTPUT_FIELDS and EBM_OUTPUT_FIELDS to write. If empty, there is no output file
        self.output_fields: list[list[str]] = select_output_fields(
            OUTPUT_FIELDS + (EBM_OUTPUT_FIELDS if args.couple_to_icon_land else []),
            args.output_fields,
            args.skip_output_fields,
        )
