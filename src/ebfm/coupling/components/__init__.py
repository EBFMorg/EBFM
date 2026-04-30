# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

from ...core.config import ComponentId

from .base import Component, ExchangeKeySet  # noqa: F401
from .icon_atmo import IconAtmo
from .icon_land import IconLand
from .elmer_ice import ElmerIce
from .dummy import Dummy

# maps a given ID to the component implementation to be used
id2class = {
    ComponentId.ELMER_ICE: ElmerIce,
    ComponentId.ICON_ATMO: IconAtmo,
    ComponentId.ICON_LAND: IconLand,
    ComponentId.DUMMY: Dummy,
}
