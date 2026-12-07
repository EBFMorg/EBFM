# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
from collections.abc import Iterable

import numpy as np

from ebfm.core import logging
from ebfm.core.config import CouplingConfig
from ebfm.core.constants import MIN_ICE_THICKNESS_GLACIER

from .base import Coupler, CouplerExitCode, GridDict
from ebfm.coupling.fields import FieldSet, GenericExchangeType
from ebfm.coupling.components import Component, IconAtmo, IconLand, ElmerIce

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FakeFieldConfig:
    """
    Configuration for a single fake field returned by FakeCoupler.

    The scalar ``value`` is broadcast to all grid points when the field
    is requested via :meth:`FakeCoupler.get`.
    """

    """Component this field couples to (e.g. ``"ElmerIce"``)."""
    coupled_component: "Component"

    """Name of the field (e.g. ``"surface_elevation"``)."""
    name: str

    """Scalar fill value used to construct the returned array."""
    value: float = 0.0

    exchange_type: GenericExchangeType = GenericExchangeType.TARGET


# ---------------------------------------------------------------------------
# Default fake values for all known TARGET fields (fields that EBFM receives).
# SOURCE fields sent by EBFM (T_ice, smb, runoff …) are silently discarded by
# put() and therefore need no entry here.
# ---------------------------------------------------------------------------
_DEFAULT_FAKE_FIELDS: tuple[FakeFieldConfig, ...] = (
    # Elmer/Ice -> EBFM
    # ice thickness [m], keeps every column glacier
    FakeFieldConfig(ElmerIce(coupler=None), "ice_thickness", MIN_ICE_THICKNESS_GLACIER),
    # surface elevation [m]
    FakeFieldConfig(ElmerIce(coupler=None), "surface_elevation", 1000.0),
    # ICON atmosphere -> EBFM
    # precipitation rate [kg m-2 s-1]
    FakeFieldConfig(IconAtmo(coupler=None), "pr", 0.0),
    # snowfall rate [kg m-2 s-1]
    FakeFieldConfig(IconAtmo(coupler=None), "pr_snow", 0.0),
    # downward SW radiation [W m-2]
    FakeFieldConfig(IconAtmo(coupler=None), "rsds", 100.0),
    # downward LW radiation [W m-2]
    FakeFieldConfig(IconAtmo(coupler=None), "rlds", 300.0),
    # surface wind speed [m s-1]
    FakeFieldConfig(IconAtmo(coupler=None), "sfcwind", 5.0),
    # cloud cover [fraction]
    FakeFieldConfig(IconAtmo(coupler=None), "clt", 0.5),
    # near-surface temperature [K]
    FakeFieldConfig(IconAtmo(coupler=None), "tas", 260.0),
    # specific humidity [kg kg-1]
    FakeFieldConfig(IconAtmo(coupler=None), "huss", 1e-3),
    # surface pressure [Pa]
    FakeFieldConfig(IconAtmo(coupler=None), "sfcpres", 101325.0),
    # ICON-Land -> EBFM
    # surface temperature [K]
    FakeFieldConfig(IconLand(coupler=None), "t_srf", 260.0),
    # melt [kg m-2 s-1]
    FakeFieldConfig(IconLand(coupler=None), "melt", 0.0),
    # evapotranspiration [kg m-2 s-1]
    FakeFieldConfig(IconLand(coupler=None), "evapotrans", 0.0),
)


class FakeCoupler(Coupler):
    """
    A fake coupler that returns synthetic data instead of real coupled data.

    This coupler is useful for running EBFM standalone without needing the actual
    coupling library (YAC) or coupled models (ICON atmosphere, Elmer/Ice) to be
    running. Unlike NoneCoupler which stands for no active coupling, FakeCoupler
    is intended for testing the coupling infrastructure by providing fake values
    to emulate the presence of coupled models.

    Fake field values are supplied at construction time via a list of
    :class:`FakeFieldConfig` objects.  If none are given, :data:`_DEFAULT_FAKE_FIELDS`
    is used, which provides physically plausible constants for all known TARGET fields.

    Usage example::

        # Use built-in defaults
        coupler = FakeCoupler(coupling_config)

        # Or override specific fields
        coupler = FakeCoupler(coupling_config, fake_fields=[
            FakeFieldConfig("elmer_ice", "surface_elevation", 500.0),
            FakeFieldConfig("icon_atmo", "tas", 270.0),
        ])

        coupler.setup(grid, time)
        data, err = coupler.get("elmer_ice", "surface_elevation")   # returns np.full(n_points, 500.0)
        coupler.put("elmer_ice", "smb_to_elmer", smb_data)   # silently discarded
    """

    def __init__(self, coupling_config: CouplingConfig, fake_fields: Iterable[FakeFieldConfig] = _DEFAULT_FAKE_FIELDS):
        """
        Create a FakeCoupler and pre-load fake field values.

        Does not require YAC or any coupled model to be available.

        @param[in] coupling_config coupling configuration of this component
        @param[in] fake_fields     iterable of :class:`FakeFieldConfig` entries that define
                                   which fields are available and what scalar value they
                                   return.  Defaults to :data:`_DEFAULT_FAKE_FIELDS`.
        """
        logger.debug("Creating FakeCoupler...")
        super().__init__(coupling_config)

        self.field_validation_level = coupling_config.field_validation_level

        # Scalar fill values keyed by (component_name, field_name).
        # Arrays are constructed lazily in get() once _n_points is known.
        self._fake_values: dict[tuple[str, str], float] = {}
        self._n_points: int = 0

        for f in fake_fields:
            self._register_fake_values(f)

        logger.debug(
            f"FakeCoupler created for component '{coupling_config.component_name}' "
            f"with {len(self._fake_values)} fake field(s)."
        )

    def _map_exchange_type(self, exchange_type: GenericExchangeType) -> GenericExchangeType:
        """
        Return the generic exchange type unchanged, since there is no coupling library to map it to.
        """
        return exchange_type

    # TODO: Try to improve this
    def _infer_n_points(self, grid: GridDict) -> int:
        """
        Infer the number of horizontal points represented by ``grid``.

        EBFM exchanges its fields per column, and a column is point data (see the module docstring of
        core.grid), so a plain point count is all a coupler needs. It comes from the per-column entries of
        the grid dictionary, which all share the same length (see core.grid.PER_COLUMN_FIELDS). A grid built
        from an Elmer mesh also carries that mesh in grid["mesh"], but the mesh describes the source geometry
        by vertex and would give a count no coupled field has.

        @param[in] grid GridDict used by Coupler

        @returns inferred number of grid points
        """
        if grid is None:
            return 0

        for key in ("n_points", "mask", "x", "lon", "lat"):
            value = grid.get(key)
            if value is not None:
                try:
                    return int(len(value))
                except TypeError:
                    pass

        raise ValueError(
            "Could not infer number of grid points from the provided grid. "
            "Please ensure that the grid contains one of the following keys: n_points, mask, x, lon, lat."
        )

    @staticmethod
    def get_mpi_handshake_group_name() -> str:
        return "ebfmFakeCoupler"

    def _setup(self, grid: GridDict, field_definitions: FieldSet):
        """
        Store grid size so fake arrays can be sized correctly in :meth:`get`.

        No synchronization with external models is performed.

        @param[in] grid grid used by EBFM where coupling happens
        @param[in] time dictionary with time parameters, e.g. {'tn': 12, 'dt': 0.125}
        """
        self._n_points = self._infer_n_points(grid)

        self._add_couples(field_definitions)

        logger.debug(f"FakeCoupler setup complete ({self._n_points} grid points, no sync performed).")

    def _register_fake_values(self, field_config: FakeFieldConfig):
        """
        Add a FakeFieldConfig to the coupler.

        Also sets corresponding fake values returned by the fake coupler.

        @param[in] field_config FakeFieldConfig to add
        """
        logger.debug(
            f"Adding fake field: {field_config.coupled_component.name}.{field_config.name} = {field_config.value}"
        )
        key = (field_config.coupled_component.name, field_config.name)
        self._fake_values[key] = field_config.value

    def _add_couples(self, field_definitions: FieldSet):
        for field in field_definitions:
            self._fields.add(field)

    def _put(self, component_name: str, field_name: str, data: np.ndarray) -> CouplerExitCode | None:
        """
        Log and discard outgoing data – no actual transfer is performed.

        @param[in] component_name name of the component to put data to
        @param[in] field_name name of the field to put data to
        @param[in] data data that would be sent to the coupled model

        @returns exit code, or None if put successfully completed.
        """
        logger.debug(f"FakeCoupler put: field '{field_name}' -> '{component_name}' (discarded).")
        return None

    def _get(self, component_name: str, field_name: str) -> tuple[np.ndarray | None, CouplerExitCode | None]:
        """
        Return a fake array for the requested field.

        The array is constructed by broadcasting the scalar configured for
        ``(component_name, field_name)`` across all grid points.  If no entry
        exists for the requested pair, an array of zeros is returned.

        @param[in] component_name name of the component to get data from
        @param[in] field_name name of the field to retrieve

        @returns tuple of (fake field data, exit code). Exit code is None if get successfully received data.
        """
        key = (component_name, field_name)
        fill_value = self._fake_values.get(key, 0.0)

        if key not in self._fake_values:
            logger.debug(f"{self._fake_values=}")
            exit_code = CouplerExitCode.NO_DATA_RECEIVED
            logger.debug(
                f"FakeCoupler get: no fake value configured for '{field_name}' from "
                f"'{component_name}', returning {exit_code=}."
            )
            return None, exit_code
        else:
            logger.debug(
                f"FakeCoupler get: returning np.full({self._n_points}, {fill_value}) "
                f"for '{field_name}' from '{component_name}'."
            )
            return np.full(self._n_points, fill_value), None

    def finalize(self):
        """
        Finalize the coupling interface (no-op for FakeCoupler).
        """
        logger.info("FakeCoupler finalized.")
