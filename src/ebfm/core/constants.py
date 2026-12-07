# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

DAYS_PER_YEAR = 365.242199  # Days in a year
SECONDS_PER_HOUR = 3600  # Seconds per hour
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR  # Seconds per day

WATER_DENSITY = 1000.0  # Density of water (kg m-3), used to convert mass fluxes to/from m w.e.

MELTING_POINT = 273.15  # Melting temperature of ice (K)
LATENT_HEAT_OF_FUSION = 0.33e6  # Latent heat of melting/fusion (J kg-1)

# Ice thinner than this is not treated as glacier, both when reading a DEM (INIT) and when the ice thickness is
# received from Elmer/Ice. Shared so the two thresholds cannot drift apart.
MIN_ICE_THICKNESS_GLACIER = 1.0  # Minimum ice thickness to consider a grid cell as glacier (m)

# Plausibility bounds: model states outside them stop the run as corrupted input.
MIN_PLAUSIBLE_SUBSURFACE_TEMPERATURE = 200.0  # Lower bound of subsurface layer temperatures (K)
MIN_PLAUSIBLE_FRESH_SNOW_DENSITY = 3.0  # Lower bound of the fresh snow density (kg m-3)

# Plausible ranges (min, max) of fields received from coupled models, in the units of the field definition.
PLAUSIBLE_SURFACE_TEMPERATURE = (150.0, 350.0)  # Surface temperature (K)
PLAUSIBLE_ICE_THICKNESS = (0.0, 10000.0)  # Ice thickness (m)
