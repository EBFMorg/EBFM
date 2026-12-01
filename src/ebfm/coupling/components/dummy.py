# SPDX-FileCopyrightText: 2026 EBFM Authors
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

from ebfm.core import logging

logger = logging.getLogger(__name__)


class Dummy(Component):
    """
    A dummy component for demonstration and testing purposes.
    """

    accepted_exchange_key_sets = (ExchangeKeySet(name="exchange", source_keys=set(), target_keys={"dummy_field"}),)

    def __init__(self, coupler: "Coupler", name: str = ComponentId.DUMMY.value):
        super().__init__(coupler, name)

    def get_field_definitions(self) -> FieldSet:
        """
        Get field definitions for the dummy component.

        We only read data from that component.
        """
        timestep = Timestep(value=self.ebfm_time.time_step_iso8601())

        return FieldSet(
            [
                Field(
                    name="dummy_field",
                    coupled_component=self,
                    timestep=timestep,
                    metadata="A dummy field for testing purposes",
                    exchange_type=ExchangeType.TARGET,
                )
            ]
        )

    def _exchange(
        self,
        data_to_exchange: Mapping[str, np.ndarray],
        fallback_values: Mapping[str, np.ndarray],
        requested_key_set: ExchangeKeySet,
    ) -> dict[str, np.ndarray]:
        """
        Exchange data with the dummy component.

        @param[in] data_to_exchange read-only Mapping of field names to data to be sent
        @param[in] fallback_values Mapping of field names to fallback values to use if get fails
        @param[in] requested_key_set key set to be communicated, one of accepted_exchange_key_sets

        @returns dictionary of received field data
        """
        received_data: dict[str, np.ndarray] = {}

        field_name = "dummy_field"
        dummy_data = self._get_if_coupled(field_name, fallback_values)
        if dummy_data is not None:
            logger.debug(f"Received the following data for {field_name=}: {dummy_data}")
            received_data[field_name] = dummy_data
        else:
            logger.debug(f"No data received for {field_name=} (not coupled or not sent by the component).")

        return received_data
