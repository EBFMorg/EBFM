# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

from typing import TYPE_CHECKING
from collections.abc import Mapping
import numpy as np

if TYPE_CHECKING:
    from ebfm.coupling.couplers.base import Coupler

from .base import Component, ExchangeKeySet

from ebfm.coupling.fields import FieldSet, Field, ExchangeType, Timestep
from ebfm.core.config import ComponentId
from ebfm.core.constants import DAYS_PER_YEAR, MIN_ICE_THICKNESS_GLACIER, PLAUSIBLE_ICE_THICKNESS
from ebfm.core.grid import GridDict
from ebfm.core import logging

logger = logging.getLogger(__name__)


class ElmerIce(Component):
    """
    Component class for Elmer/Ice model coupling.
    """

    accepted_exchange_key_sets = (
        # All data is exchanged at once, i.e. the caller has to send and receive everything in a single call.
        ExchangeKeySet(
            name="exchange",
            source_keys={"T_ice", "smb_to_elmer", "runoff_to_elmer"},
            target_keys={
                "surface_elevation",
                "ice_thickness",
                # Enable together with their field definitions and their gets in _exchange below.
                # "dhdx",
                # "dhdy",
            },
        ),
    )

    def __init__(self, coupler: "Coupler", name: str = ComponentId.ELMER_ICE.value):
        super().__init__(coupler, name)

    def get_field_definitions(self) -> FieldSet:
        """
        Get generic field definitions for EBFM coupling to Elmer/Ice.
        """
        timestep = Timestep(value=self.ebfm_time.time_step_iso8601())

        return FieldSet(
            [
                Field(
                    name="T_ice",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="Near surface temperature at Ice surface (in K)",
                    exchange_type=ExchangeType.SOURCE,
                ),
                Field(
                    name="smb_to_elmer",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="Surface mass balance",
                    exchange_type=ExchangeType.SOURCE,
                    unit_conversion=self._map_per_timestep_to_per_year,
                ),
                Field(
                    name="runoff_to_elmer",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="Runoff",
                    exchange_type=ExchangeType.SOURCE,
                    unit_conversion=self._map_per_timestep_to_per_year,
                ),
                Field(
                    name="surface_elevation",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="Surface elevation (in m)",
                    exchange_type=ExchangeType.TARGET,
                ),
                Field(
                    name="ice_thickness",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="Ice thickness (in m)",
                    exchange_type=ExchangeType.TARGET,
                    valid_range=PLAUSIBLE_ICE_THICKNESS,
                ),
                # Field(
                #     name="dhdx",
                #     coupled_component=self,
                #     timestep=timestep,
                #     metadata="Surface slope in x direction",
                #     exchange_type=ExchangeType.TARGET,
                # ),
                # Field(
                #     name="dhdy",
                #     coupled_component=self,
                #     timestep=timestep,
                #     metadata="Surface slope in y direction",
                #     exchange_type=ExchangeType.TARGET,
                # ),
            ]
        )

    def prepare_grid(self, grid: GridDict):
        """
        Make the grid tolerate a surface elevation that changes over time.

        update_surface_elevation lets grid["z"] follow the ice surface, while everything INIT derives from the
        elevation keeps describing the geometry read during initialization. Shading and a 2-D elevation field
        are rejected; slopes are reset to flat columns. One case stays unguarded: grid["mesh"] keeps its
        initial vertex and cell elevations, which the mesh topology in the output file is written from.

        @param[in,out] grid grid EBFM runs on; its slopes are set to zero

        @raises AssertionError if shading or a 2-D elevation field is in use
        """
        # Both shading methods rest on horizon angles that INIT computes once from the initial elevation.
        assert not grid["has_shading"], "Shading does not support a surface elevation that changes over time."

        # A MATLAB grid holds the elevation a second time, on the 2-D grid that structured output is written from.
        assert "z_2D" not in grid, f"A 2-D elevation field is not updated from '{self.name}'."

        # The gradient fields are not exchanged yet (see _exchange), so the slopes cannot follow the surface.
        # Flat columns carry no geometry, which is why an elevation update is admissible at all.
        slope_fields = ("slope_x", "slope_y", "slope_beta", "slope_gamma")
        if any(np.any(grid[slope_field] != 0.0) for slope_field in slope_fields):
            logger.warning(
                f"Treating all columns as flat: the grid slopes are not updated from '{self.name}', so they "
                "would keep describing the initial surface elevation. See https://github.com/EBFMorg/EBFM/issues/195"
            )
            for slope_field in slope_fields:
                grid[slope_field] = np.zeros_like(grid[slope_field])

    def update_surface_elevation(self, grid: GridDict, surface_elevation: np.ndarray):
        """
        Let the EBFM grid follow the ice surface that Elmer/Ice reports back.

        Only the elevation itself follows. The conditions under which that is admissible are checked once
        during setup, see prepare_grid.

        @param[in,out] grid grid whose elevation is updated in place
        @param[in] surface_elevation elevation received from Elmer/Ice, one value per column

        @raises AssertionError if the received elevation does not cover the grid
        """
        assert surface_elevation.shape == grid["z"].shape, (
            f"Component '{self.name}' reported a surface elevation of shape {surface_elevation.shape}, "
            f"expected one value per column, i.e. shape {grid['z'].shape}."
        )

        grid["z"] = surface_elevation

    def update_mask(self, grid: GridDict, ice_thickness: np.ndarray):
        """
        Update the glacier mask from the ice thickness Elmer/Ice reports back.

        A column is glacier (mask = 1) where the ice is at least MIN_ICE_THICKNESS_GLACIER thick. The mask
        controls the ice fraction sent to ICON-Land and whether layer merging/splitting runs on a column. When a
        column changes state, its existing layers are not adapted: a new glacier column starts from the uniform
        layers set up for non-glacier columns, and a column that becomes inactive keeps its double-depth layers
        without merging/splitting. Inactive columns still run the firn model. The array length never changes, only
        the 0/1 values flip.

        @param[in,out] grid grid whose mask is updated in place
        @param[in] ice_thickness ice thickness received from Elmer/Ice, one value per column

        @raises AssertionError if the received thickness does not cover the grid or contains NaN
        """
        assert ice_thickness.shape == grid["mask"].shape, (
            f"Component '{self.name}' reported an ice thickness of shape {ice_thickness.shape}, "
            f"expected one value per column, i.e. shape {grid['mask'].shape}."
        )

        nan = np.isnan(ice_thickness)
        assert not nan.any(), (
            f"Component '{self.name}' reported NaN for ice_thickness at columns {np.flatnonzero(nan)}. "
            "Check the coupling configuration or the ice thickness Elmer/Ice sends."
        )

        grid["mask"] = (ice_thickness >= MIN_ICE_THICKNESS_GLACIER).astype(int)

    def _map_per_timestep_to_per_year(self, x_per_timestep: np.ndarray) -> np.ndarray:
        """
        Convert a rate per EBFM time step to a rate per year, which Elmer/Ice expects.
        """
        x_per_day = x_per_timestep / self.ebfm_time.time_step_in_days()
        return x_per_day * DAYS_PER_YEAR

    def _exchange(
        self,
        data_to_exchange: Mapping[str, np.ndarray],
        fallback_values: Mapping[str, np.ndarray],
        requested_key_set: ExchangeKeySet,
    ) -> dict[str, np.ndarray]:
        """
        Exchange data with Elmer/Ice.

        This component accepts a single key set, so everything is sent and received here.

        @param[in] data_to_exchange read-only Mapping of field names to data to be sent
        @param[in] fallback_values Mapping of field names to fallback values to use if get fails
        @param[in] requested_key_set key set to be communicated, the only one this component accepts

        @returns dictionary of received field data. A requested field is not contained if it is not coupled, or
                 if no data was received for it and no fallback value was given.
        """
        received_data: dict[str, np.ndarray] = {}

        # Put data to Elmer/Ice
        self._put_if_coupled("T_ice", data_to_exchange)
        self._put_if_coupled("smb_to_elmer", data_to_exchange)
        self._put_if_coupled("runoff_to_elmer", data_to_exchange)

        # Get data from Elmer/Ice
        surface_elevation = self._get_if_coupled("surface_elevation", fallback_values=fallback_values)
        if surface_elevation is not None:
            received_data["surface_elevation"] = surface_elevation

        # Get ice thickness to update the glacier mask dynamically.
        ice_thickness = self._get_if_coupled("ice_thickness", fallback_values=fallback_values)
        if ice_thickness is not None:
            received_data["ice_thickness"] = ice_thickness

        # The gradient fields have no field definition yet, so these two gets do nothing. Enabling their field
        # definitions also requires uncommenting them in the accepted key set above, because the target keys a
        # caller requests by default are the coupled fields of this component.
        dhdx = self._get_if_coupled("dhdx", fallback_values=fallback_values)
        if dhdx is not None:
            received_data["dhdx"] = dhdx

        dhdy = self._get_if_coupled("dhdy", fallback_values=fallback_values)
        if dhdy is not None:
            received_data["dhdy"] = dhdy

        return received_data
