# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import unittest
from collections.abc import Mapping
import numpy as np

from ebfm.core.config import TimeConfig, CouplingConfig, FieldValidationLevel
from ebfm.core.constants import MIN_ICE_THICKNESS_GLACIER, WATER_DENSITY

from ebfm.coupling.components import Component, ElmerIce, ExchangeKeySet
from ebfm.coupling.components.icon_land import partition_evapotrans
from ebfm.coupling.fields import Field, FieldSet, GenericExchangeType, Timestep
from ebfm.coupling.fields.base import no_conversion
from ebfm.coupling.couplers import FakeCoupler
from ebfm.coupling.couplers.base import CouplerExitCode
from ebfm.coupling.couplers.fakeCoupler import FakeFieldConfig
from ebfm.main import icon_atmo_fallback_values

from argparse import Namespace

from ebfm.core.logger import setup_logging, getLogger

setup_logging(
    # stdout_log_level=log_levels_map["DEBUG"],
    reset_handlers=True,
)
logger = getLogger(__name__)

# TODO: Add tests for coupling components, e.g.:
# - ElmerIce component setup
# - IconAtmo component setup


class RecordingFakeCoupler(FakeCoupler):
    """
    FakeCoupler that records which fields are actually communicated.

    Used to check that an exchange only puts and gets the keys it is supposed to communicate.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.put_fields: list[str] = []
        self.get_fields: list[str] = []

    def put(self, component_name: str, field_name: str, data: np.ndarray) -> CouplerExitCode | None:
        self.put_fields.append(field_name)
        return super().put(component_name, field_name, data)

    def get(self, component_name: str, field_name: str) -> tuple[np.ndarray | None, CouplerExitCode | None]:
        self.get_fields.append(field_name)
        return super().get(component_name, field_name)


class TestExchangeKeySet(unittest.TestCase):
    def test_keys_compare_independently_of_set_type_and_name(self):
        """
        Test that key sets compare by their keys only, so that the key set a component declares matches the one
        requested by a caller of exchange, which is unnamed and built from frozensets.
        """
        accepted = ExchangeKeySet(name="exchange", source_keys={"smb", "runoff"}, target_keys={"surface_elevation"})
        requested = ExchangeKeySet(
            source_keys=frozenset({"runoff", "smb"}), target_keys=frozenset({"surface_elevation"})
        )

        self.assertEqual(requested, accepted)
        self.assertIn(requested, (accepted,))

    def test_keys_of_different_sets_differ(self):
        """
        Test that key sets with different keys are not equal, so that an unexpected key is not accepted.
        """
        accepted = ExchangeKeySet(name="exchange", source_keys={"smb"}, target_keys={"surface_elevation"})

        more_source_keys = ExchangeKeySet(source_keys=frozenset({"smb", "runoff"}), target_keys=accepted.target_keys)
        no_target_keys = ExchangeKeySet(source_keys=accepted.source_keys, target_keys=frozenset())

        self.assertNotEqual(more_source_keys, accepted)
        self.assertNotEqual(no_target_keys, accepted)


class TestIconAtmoComponent(unittest.TestCase):
    # def test_init(self):
    #     ...

    args = Namespace(
        start_time="2025-01-01T00:00:00Z",
        end_time="2025-01-02T00:00:00Z",
        time_step="PT1H",
        calendar="proleptic_gregorian",
        component_name="ebfm",
        couple_to_icon_atmo=True,
        couple_to_icon_land=False,
        couple_to_dummy=False,
        couple_to_elmer_ice=False,
        fake_coupling=True,
        field_validation_level=FieldValidationLevel("FATAL"),
        coupler_config=None,
    )

    time_config = TimeConfig(args=args)

    coupling_config = CouplingConfig(
        args=args,
        time_config=time_config,
    )

    # just fake values to get coupler._n_points set
    grid_dict = {"x": np.array([0])}

    # All TARGET fields defined by IconAtmo, i.e. everything EBFM receives from the ICON atmosphere.
    all_icon_atmo_fields = ["clt", "huss", "pr", "pr_snow", "rlds", "rsds", "sfcpres", "sfcwind", "tas"]

    def test_ebfm_time_is_forwarded_by_setup(self):
        """
        Test that a component reads the EBFM time configuration directly, not through its coupler.

        A component is created in Coupler.__init__, before the time configuration is known, so setup() has to
        hand it over. Until then the component reports the missing time instead of using a stale or default one.
        """
        coupler = FakeCoupler(self.coupling_config, fake_fields={})
        icon_atmo = coupler.get_component("icon_atmo")

        with self.assertRaises(AssertionError):
            icon_atmo.ebfm_time

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        self.assertIs(icon_atmo.ebfm_time, self.time_config)

    def test_exchange(self):
        """
        Test that IconAtmo component can exchange data with a coupler.
        """
        # fake_fields will be set later.
        coupler = FakeCoupler(self.coupling_config, fake_fields={})
        icon_atmo = coupler.get_component("icon_atmo")

        coupler._register_fake_values(
            pr_fake_field := FakeFieldConfig(
                coupled_component=icon_atmo, name="pr", value=1, exchange_type=GenericExchangeType.TARGET
            )
        )
        coupler._register_fake_values(
            pr_snow_fake_field := FakeFieldConfig(
                icon_atmo, name="pr_snow", value=2, exchange_type=GenericExchangeType.TARGET
            )
        )

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        data_to_icon = {}

        # Simulate data exchange
        data_from_icon = icon_atmo.exchange(data_to_icon)

        # Check that the data is received correctly
        self.assertIsNotNone(data_from_icon)
        expected_pr = icon_atmo._map_mass_flux_to_ebfm(np.full(self.grid_dict["x"].shape, pr_fake_field.value))
        self.assertTrue(np.array_equal(data_from_icon["pr"], expected_pr))
        expected_pr_snow = icon_atmo._map_mass_flux_to_ebfm(
            np.full(self.grid_dict["x"].shape, pr_snow_fake_field.value)
        )
        self.assertTrue(np.array_equal(data_from_icon["pr_snow"], expected_pr_snow))

    def test_fallback_values(self):
        """
        Test that fallback values are used when no data is received.
        """
        # fake_fields will be set later.
        coupler = FakeCoupler(self.coupling_config, fake_fields={})
        icon_atmo = coupler.get_component("icon_atmo")

        logger.debug(f"{icon_atmo=}")

        coupler._register_fake_values(
            pr_fake_field := FakeFieldConfig(
                coupled_component=icon_atmo, name="pr", value=1, exchange_type=GenericExchangeType.TARGET
            )
        )

        coupler.setup(
            grid=self.grid_dict,
            time=self.time_config,
        )

        data_to_icon = {}

        fallback_values = {
            "pr": [10],
            "pr_snow": [20],
        }

        # Simulate data exchange
        data_from_icon = icon_atmo.exchange(data_to_icon, fallback_values=fallback_values)

        # Check that the data is received correctly
        self.assertIsNotNone(data_from_icon)
        # For 'pr' data is given; so no fallback should be used.
        expected_pr = icon_atmo._map_mass_flux_to_ebfm(np.full(self.grid_dict["x"].shape, pr_fake_field.value))
        self.assertTrue(np.array_equal(data_from_icon["pr"], expected_pr))
        # For 'pr_snow' data is not given; so fallback should be used.
        print(data_from_icon["pr_snow"])
        print(fallback_values["pr_snow"])
        self.assertTrue(np.array_equal(data_from_icon["pr_snow"], fallback_values["pr_snow"]))

    def test_precipitation_mapped_to_ebfm(self):
        """
        Test that ICON's pr is taken as rainfall and added to the snowfall pr_snow for the total precipitation.
        """
        coupler = FakeCoupler(self.coupling_config)  # provides fake values for all TARGET fields
        icon_atmo = coupler.get_component("icon_atmo")

        rain_rate, snow_rate = 1.0, 2.0
        coupler._register_fake_values(FakeFieldConfig(icon_atmo, name="pr", value=rain_rate))
        coupler._register_fake_values(FakeFieldConfig(icon_atmo, name="pr_snow", value=snow_rate))

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        forcing = icon_atmo.map_forcing_to_ebfm(icon_atmo.exchange({}))

        n_points = self.grid_dict["x"].shape
        expected_rain = icon_atmo._map_mass_flux_to_ebfm(np.full(n_points, rain_rate))
        expected_snow = icon_atmo._map_mass_flux_to_ebfm(np.full(n_points, snow_rate))
        np.testing.assert_allclose(forcing["rain"], expected_rain)
        np.testing.assert_allclose(forcing["snow"], expected_snow)
        np.testing.assert_allclose(forcing["P"], expected_rain + expected_snow)

    def test_fallback_values_keep_forcing(self):
        """
        Test that EBFM keeps its forcing if no data is received from ICON, i.e. that mapping the fallback values
        back to EBFM gives the forcing they were taken from.
        """
        coupler = FakeCoupler(self.coupling_config, fake_fields={})  # nothing is received
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        IN = {
            "rain": np.array([1.0]),
            "snow": np.array([2.0]),
            "P": np.array([3.0]),
            "SWin": np.array([100.0]),
            "LWin": np.array([300.0]),
            "C": np.array([0.5]),
            "WS": np.array([5.0]),
            "T": np.array([260.0]),
            "q": np.array([1e-3]),
            "Pres": np.array([101325.0]),
        }

        forcing = icon_atmo.map_forcing_to_ebfm(icon_atmo.exchange({}, icon_atmo_fallback_values(IN)))

        self.assertEqual(forcing.keys(), IN.keys())
        for name in IN:
            with self.subTest(name=name):
                np.testing.assert_allclose(forcing[name], IN[name])

    def test_exchange_without_target_keys(self):
        """
        Test that omitting target_keys receives all coupled fields and that fallback_values stays the second
        positional argument of exchange (as used in main.py).
        """
        coupler = RecordingFakeCoupler(self.coupling_config)  # provides fake values for all TARGET fields
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        data_from_icon = icon_atmo.exchange({}, {})

        self.assertEqual(sorted(data_from_icon), self.all_icon_atmo_fields)
        self.assertEqual(sorted(coupler.get_fields), self.all_icon_atmo_fields)

    def test_exchange_with_target_keys(self):
        """
        Test that requesting exactly the target keys of the key set IconAtmo accepts works.
        """
        coupler = RecordingFakeCoupler(self.coupling_config)
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        data_from_icon = icon_atmo.exchange({}, target_keys=self.all_icon_atmo_fields)

        self.assertEqual(sorted(data_from_icon), self.all_icon_atmo_fields)
        self.assertEqual(sorted(coupler.get_fields), self.all_icon_atmo_fields)

    def test_exchange_with_unexpected_target_keys(self):
        """
        Test that requesting only a subset of the target keys of IconAtmo is rejected, since IconAtmo cannot
        exchange that subset.
        """
        coupler = RecordingFakeCoupler(self.coupling_config)
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        with self.assertRaises(ValueError) as context:
            icon_atmo.exchange({}, target_keys={"rsds", "tas"})

        message = str(context.exception)
        # The error has to name the missing keys and the key set that would have been accepted.
        self.assertIn("missing target keys", message)
        self.assertIn("'huss'", message)
        self.assertIn("'exchange'", message)
        # Nothing is communicated if the requested keys are rejected.
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])

    def test_exchange_rejects_source_data(self):
        """
        Test that IconAtmo rejects any source data: surface fields like albedo are sent to IconLand
        instead, so IconAtmo itself sends nothing.
        """
        coupler = RecordingFakeCoupler(self.coupling_config)
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        with self.assertRaises(ValueError) as context:
            icon_atmo.exchange({"albedo": 0.5})

        message = str(context.exception)
        self.assertIn("unexpected source keys: {'albedo'}", message)

    def test_exchange_with_unknown_field(self):
        """
        Test that a misspelled field name in data_to_exchange is rejected instead of being silently ignored.
        """
        coupler = RecordingFakeCoupler(self.coupling_config)
        icon_atmo = coupler.get_component("icon_atmo")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        with self.assertRaises(ValueError) as context:
            icon_atmo.exchange({"albdeo": 0.5})

        message = str(context.exception)
        self.assertIn("unexpected source keys: {'albdeo'}", message)


class TestElmerIceComponent(unittest.TestCase):
    args = Namespace(
        start_time="2025-01-01T00:00:00Z",
        end_time="2025-01-02T00:00:00Z",
        time_step="PT1H",
        calendar="proleptic_gregorian",
        component_name="ebfm",
        couple_to_icon_atmo=False,
        couple_to_icon_land=False,
        couple_to_dummy=False,
        couple_to_elmer_ice=True,
        fake_coupling=True,
        field_validation_level=FieldValidationLevel("FATAL"),
        coupler_config=None,
    )

    time_config = TimeConfig(args=args)

    coupling_config = CouplingConfig(
        args=args,
        time_config=time_config,
    )

    # Just fake values to get coupler._n_points set, but complete enough for ElmerIce.prepare_grid, which
    # coupler.setup runs on it.
    grid_dict = {
        "x": np.array([0]),
        "z": np.array([0.0]),
        "has_shading": False,
        "slope_x": np.zeros(1),
        "slope_y": np.zeros(1),
        "slope_beta": np.zeros(1),
        "slope_gamma": np.zeros(1),
    }

    data_to_elmer = {
        "smb_to_elmer": np.array([1.0]),
        "T_ice": np.array([260.0]),
        "runoff_to_elmer": np.array([0.5]),
    }

    def _create_coupler(self, ice_thickness: float = 3.0) -> tuple[RecordingFakeCoupler, FakeFieldConfig]:
        """
        Create a coupler that provides a fake surface elevation and ice thickness for Elmer/Ice.

        @param[in] ice_thickness fake ice thickness (m) the coupler returns for every column
        """
        # fake_fields will be set later.
        coupler = RecordingFakeCoupler(self.coupling_config, fake_fields={})
        elmer_ice = coupler.get_component("elmer_ice")

        coupler._register_fake_values(
            surface_elevation_fake_field := FakeFieldConfig(
                coupled_component=elmer_ice, name="surface_elevation", value=1234.0
            )
        )
        coupler._register_fake_values(
            FakeFieldConfig(coupled_component=elmer_ice, name="ice_thickness", value=ice_thickness)
        )

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        return coupler, surface_elevation_fake_field

    def test_exchange(self):
        """
        Test that ElmerIce sends and receives all its data in a single exchange.
        """
        coupler, surface_elevation_fake_field = self._create_coupler()
        elmer_ice = coupler.get_component("elmer_ice")

        data_from_elmer = elmer_ice.exchange(self.data_to_elmer)

        self.assertEqual(sorted(data_from_elmer), ["ice_thickness", "surface_elevation"])
        expected_surface_elevation = np.full(self.grid_dict["x"].shape, surface_elevation_fake_field.value)
        self.assertTrue(np.array_equal(data_from_elmer["surface_elevation"], expected_surface_elevation))
        np.testing.assert_array_equal(data_from_elmer["ice_thickness"], np.full(self.grid_dict["x"].shape, 3.0))
        self.assertEqual(sorted(coupler.put_fields), ["T_ice", "runoff_to_elmer", "smb_to_elmer"])
        self.assertEqual(sorted(coupler.get_fields), ["ice_thickness", "surface_elevation"])

    def test_implausible_ice_thickness_is_rejected(self):
        """
        Test that a received ice thickness outside PLAUSIBLE_ICE_THICKNESS, e.g. a fill value, stops the run.
        """
        coupler, _ = self._create_coupler(ice_thickness=-9999.0)
        elmer_ice = coupler.get_component("elmer_ice")

        with self.assertRaises(RuntimeError) as context:
            elmer_ice.exchange(self.data_to_elmer)
        self.assertIn("field 'ice_thickness' from component 'elmer_ice'", str(context.exception))

    def test_split_exchange_is_rejected(self):
        """
        Test that ElmerIce rejects a split exchange, since Elmer/Ice expects all data in a single exchange.
        """
        coupler, _ = self._create_coupler()
        elmer_ice = coupler.get_component("elmer_ice")

        # Sending without receiving.
        with self.assertRaises(ValueError) as context:
            elmer_ice.exchange(self.data_to_elmer, target_keys={})
        message = str(context.exception)
        self.assertIn("missing target keys", message)
        self.assertIn("'ice_thickness'", message)
        self.assertIn("'surface_elevation'", message)

        # Receiving without sending.
        with self.assertRaises(ValueError) as context:
            elmer_ice.exchange({}, target_keys={"surface_elevation"})
        self.assertIn("missing source keys: {'T_ice', 'runoff_to_elmer', 'smb_to_elmer'}", str(context.exception))

        # Nothing is communicated if the requested keys are rejected.
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])

    def test_setup_validates_the_grid(self):
        """
        Test that coupler.setup runs the grid validation of its components, so that an incompatible grid is
        rejected before the time loop rather than during the first exchange.
        """
        coupler = RecordingFakeCoupler(self.coupling_config, fake_fields={})
        incompatible_grid = dict(self.grid_dict, has_shading=True)

        with self.assertRaises(AssertionError) as context:
            coupler.setup(grid=incompatible_grid, time=self.time_config)
        self.assertIn("Shading", str(context.exception))

    def test_put_and_get_warn_and_skip_for_an_unregistered_field_name(self):
        """
        Test that put() and get() report a field name that is not registered for the component, instead of the
        backend silently discarding it (put) or returning a result indistinguishable from a legitimately
        uncoupled field (get). "dhdx" is such a name for "elmer_ice": its Field definition is commented out in
        ElmerIce.get_field_definitions.

        A hard failure would be too strict here, because a field can be legitimately absent -- commenting a
        Field out to disable it would then crash every put/get for it, and every caller's data_to_exchange
        would have to be kept in sync to avoid that -- so the operation is skipped with a warning.
        """
        coupler, _ = self._create_coupler()

        with self.assertLogs(level="WARNING") as logs:
            put_result = coupler.put("elmer_ice", "dhdx", np.array([1.0]))
        self.assertEqual(put_result, CouplerExitCode.UNREGISTERED_FIELD)
        self.assertTrue(any("dhdx" in message and "elmer_ice" in message for message in logs.output))

        with self.assertLogs(level="WARNING") as logs:
            data, err = coupler.get("elmer_ice", "dhdx")
        self.assertIsNone(data)
        self.assertEqual(err, CouplerExitCode.UNREGISTERED_FIELD)
        self.assertTrue(any("dhdx" in message and "elmer_ice" in message for message in logs.output))


class ElmerIceGridTestCase(unittest.TestCase):
    """
    Base class providing an ElmerIce component and a grid as INIT builds it for an Elmer-based grid type:
    zero slopes, no 2-D elevation, shading off (shading and coupling are mutually exclusive, see
    cli.validate_shading_coupling_compat).
    """

    GPSUM = 3

    def setUp(self):
        # prepare_grid and update_surface_elevation do not communicate, so they need no coupler.
        self.elmer_ice = ElmerIce(coupler=None)

        self.grid = {
            "z": np.array([100.0, 250.0, 1375.5]),
            "has_shading": False,
        }
        for slope_field in ("slope_x", "slope_y", "slope_beta", "slope_gamma"):
            self.grid[slope_field] = np.zeros(self.GPSUM)


class TestElmerIceGridPreparation(ElmerIceGridTestCase):
    """
    ElmerIce.prepare_grid rejects or flattens the grids whose quantities derived from the initial elevation
    would go stale once update_surface_elevation lets the elevation change.
    """

    def test_compatible_grid_is_accepted(self):
        self.elmer_ice.prepare_grid(self.grid)

    def test_shading_is_rejected(self):
        self.grid["has_shading"] = True

        with self.assertRaises(AssertionError) as context:
            self.elmer_ice.prepare_grid(self.grid)
        self.assertIn("Shading", str(context.exception))

    def test_non_zero_slope_is_flattened(self):
        """
        Test that real slopes are reset to zero with a warning. Zero slopes are why updating the elevation
        alone is admissible; real ones would keep describing the initial geometry, since Elmer/Ice does not
        send dhdx/dhdy.
        """
        for slope_field in ("slope_x", "slope_y", "slope_beta", "slope_gamma"):
            with self.subTest(slope_field=slope_field):
                self.setUp()
                self.grid[slope_field] = np.full(self.GPSUM, 0.01)

                with self.assertLogs(level="WARNING") as logs:
                    self.elmer_ice.prepare_grid(self.grid)
                self.assertIn("flat", "\n".join(logs.output))
                for field in ("slope_x", "slope_y", "slope_beta", "slope_gamma"):
                    np.testing.assert_array_equal(self.grid[field], np.zeros(self.GPSUM))

    def test_zero_slope_is_kept_without_warning(self):
        with self.assertNoLogs(level="WARNING"):
            self.elmer_ice.prepare_grid(self.grid)

    def test_two_dimensional_elevation_is_rejected(self):
        self.grid["z_2D"] = np.zeros((2, 2))

        with self.assertRaises(AssertionError) as context:
            self.elmer_ice.prepare_grid(self.grid)
        self.assertIn("2-D elevation", str(context.exception))


class TestElmerIceSurfaceElevationUpdate(ElmerIceGridTestCase):
    """
    ElmerIce.update_surface_elevation lets the grid follow the ice surface Elmer/Ice reports back.
    """

    def test_elevation_follows_elmer(self):
        surface_elevation = np.array([99.0, 248.5, 1370.0])

        self.elmer_ice.update_surface_elevation(self.grid, surface_elevation)

        self.assertTrue(np.array_equal(self.grid["z"], surface_elevation))

    def test_single_element_elevation_is_rejected(self):
        """
        Test the shape a previous `IN["surface_elevation"][0].ravel()` produced. It broadcasts against every
        per-column field, so without this check it passes through the model unnoticed.
        """
        surface_elevation = self.grid["z"][0].ravel()

        with self.assertRaises(AssertionError) as context:
            self.elmer_ice.update_surface_elevation(self.grid, surface_elevation)
        self.assertIn("one value per column", str(context.exception))


class TestElmerIceMaskUpdate(ElmerIceGridTestCase):
    """
    ElmerIce.update_mask flips the glacier mask where the ice thickness crosses the glacier threshold; the array
    length never changes, only the 0/1 values.
    """

    def setUp(self):
        super().setUp()
        self.grid["mask"] = np.array([1, 1, 0])

    def test_mask_follows_ice_thickness(self):
        self.elmer_ice.update_mask(self.grid, np.array([2.0, 0.5, 10.0]))

        np.testing.assert_array_equal(self.grid["mask"], [1, 0, 1])

    def test_threshold_thickness_is_glacier(self):
        self.elmer_ice.update_mask(self.grid, np.full(self.GPSUM, MIN_ICE_THICKNESS_GLACIER))

        np.testing.assert_array_equal(self.grid["mask"], np.ones(self.GPSUM, dtype=int))

    def test_all_thin_cells_become_inactive(self):
        self.elmer_ice.update_mask(self.grid, np.zeros(self.GPSUM))

        np.testing.assert_array_equal(self.grid["mask"], np.zeros(self.GPSUM, dtype=int))

    def test_single_element_thickness_is_rejected(self):
        with self.assertRaises(AssertionError) as context:
            self.elmer_ice.update_mask(self.grid, np.array([2.0]))
        self.assertIn("one value per column", str(context.exception))

    def test_nan_thickness_is_rejected(self):
        with self.assertRaises(AssertionError) as context:
            self.elmer_ice.update_mask(self.grid, np.array([2.0, np.nan, 10.0]))
        self.assertIn("NaN", str(context.exception))


class SurfaceEnergyBalanceComponent(Component):
    """
    Test component that cannot communicate all of its data in a single exchange.

    Mimics the coupling to a land model: EBFM sends its surface state, the component computes the surface energy
    balance from it and EBFM receives the results in a separate exchange. Sending and receiving in one exchange
    is not accepted, because the results are only available once the surface state has been sent.
    """

    SOURCE_FIELDS = {"icefract", "albedo"}
    TARGET_FIELDS = {"t_srf", "melt"}

    surface_state = ExchangeKeySet(name="surface state", source_keys=SOURCE_FIELDS)
    energy_balance = ExchangeKeySet(name="surface energy balance", target_keys=TARGET_FIELDS)

    accepted_exchange_key_sets = (surface_state, energy_balance)

    def get_field_definitions(self) -> FieldSet:
        timestep = Timestep(value=self.ebfm_time.time_step_iso8601())

        return FieldSet(
            [
                Field(name=name, coupled_component=self, timestep=timestep, exchange_type=GenericExchangeType.SOURCE)
                for name in self.SOURCE_FIELDS
            ]
            + [
                Field(name=name, coupled_component=self, timestep=timestep, exchange_type=GenericExchangeType.TARGET)
                for name in self.TARGET_FIELDS
            ]
        )

    def _exchange(
        self,
        data_to_exchange: Mapping[str, np.ndarray],
        fallback_values: Mapping[str, np.ndarray],
        requested_key_set: ExchangeKeySet,
    ) -> dict[str, np.ndarray]:
        """
        Send the surface state or receive the surface energy balance, depending on the requested key set.
        """
        if requested_key_set == self.surface_state:
            self._put_if_coupled("icefract", data_to_exchange)
            self._put_if_coupled("albedo", data_to_exchange)
            return {}

        # exchange() only calls this for an accepted key set, so the surface energy balance is requested.

        received_data: dict[str, np.ndarray] = {}
        for name in self.TARGET_FIELDS:
            data = self._get_if_coupled(name, fallback_values=fallback_values)
            if data is not None:
                received_data[name] = data
        return received_data


class TestSplitExchange(unittest.TestCase):
    """
    Test a component whose data has to be exchanged in more than one call.
    """

    args = Namespace(
        start_time="2025-01-01T00:00:00Z",
        end_time="2025-01-02T00:00:00Z",
        time_step="PT1H",
        calendar="proleptic_gregorian",
        component_name="ebfm",
        couple_to_icon_atmo=False,
        couple_to_icon_land=False,
        couple_to_dummy=False,
        couple_to_elmer_ice=False,
        fake_coupling=True,
        field_validation_level=FieldValidationLevel("FATAL"),
        coupler_config=None,
    )

    time_config = TimeConfig(args=args)

    coupling_config = CouplingConfig(
        args=args,
        time_config=time_config,
    )

    # just fake values to get coupler._n_points set
    grid_dict = {"x": np.array([0])}

    fake_values = {"t_srf": 270.0, "melt": 1.0}

    surface_state_data = {
        "icefract": np.array([1.0]),
        "albedo": np.array([0.5]),
    }

    def _create_coupler(self) -> tuple[RecordingFakeCoupler, SurfaceEnergyBalanceComponent]:
        """
        Create a coupler with a SurfaceEnergyBalanceComponent attached to it.
        """
        coupler = RecordingFakeCoupler(self.coupling_config, fake_fields={})
        component = SurfaceEnergyBalanceComponent(coupler, name="surface_energy_balance")
        # The component is not part of CouplingConfig, therefore it has to be registered explicitly here.
        coupler._coupled_components[component.name] = component

        for name, value in self.fake_values.items():
            coupler._register_fake_values(FakeFieldConfig(component, name, value))

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        return coupler, component

    def test_exchange_of_source_keys_only(self):
        """
        Test that an exchange with empty target_keys sends the surface state and receives nothing.
        """
        coupler, component = self._create_coupler()

        received_data = component.exchange(self.surface_state_data, target_keys={})

        self.assertEqual(received_data, {})
        self.assertEqual(sorted(coupler.put_fields), ["albedo", "icefract"])
        self.assertEqual(coupler.get_fields, [])

    def test_exchange_of_target_keys_only(self):
        """
        Test that an exchange with empty data_to_exchange receives the surface energy balance and sends nothing.
        """
        coupler, component = self._create_coupler()

        received_data = component.exchange({}, target_keys={"t_srf", "melt"})

        self.assertEqual(sorted(received_data), ["melt", "t_srf"])
        for name, value in self.fake_values.items():
            self.assertTrue(np.array_equal(received_data[name], np.full(self.grid_dict["x"].shape, value)))
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(sorted(coupler.get_fields), ["melt", "t_srf"])

    def test_default_target_keys(self):
        """
        Test that omitting target_keys requests all target keys of the component. For this component that is the
        key set receiving the surface energy balance, so an exchange that only sends has to pass target_keys.
        """
        coupler, component = self._create_coupler()

        self.assertEqual(sorted(component.exchange({})), ["melt", "t_srf"])
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(sorted(coupler.get_fields), ["melt", "t_srf"])

        with self.assertRaises(ValueError) as context:
            component.exchange(self.surface_state_data)
        self.assertIn("unexpected target keys: {'melt', 't_srf'}", str(context.exception))

    def test_combined_exchange_is_rejected(self):
        """
        Test that sending and receiving in one exchange is rejected and that the error names both key sets.
        """
        coupler, component = self._create_coupler()

        with self.assertRaises(ValueError) as context:
            component.exchange(self.surface_state_data, target_keys={"t_srf", "melt"})

        message = str(context.exception)
        self.assertIn("'surface state'", message)
        self.assertIn("'surface energy balance'", message)
        self.assertIn("unexpected target keys: {'melt', 't_srf'}", message)
        self.assertIn("unexpected source keys: {'albedo', 'icefract'}", message)
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])

    def test_incomplete_exchange_is_rejected(self):
        """
        Test that providing only part of the keys of a valid exchange is rejected.
        """
        coupler, component = self._create_coupler()

        with self.assertRaises(ValueError) as context:
            component.exchange({"icefract": np.array([1.0])}, target_keys={})
        self.assertIn("missing source keys: {'albedo'}", str(context.exception))

        with self.assertRaises(ValueError) as context:
            component.exchange({}, target_keys={"melt"})
        self.assertIn("missing target keys: {'t_srf'}", str(context.exception))

        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])


class UnitConvertingComponent(SurfaceEnergyBalanceComponent):
    """
    Test component that declares a unit conversion for one source and one target field.
    """

    UNIT_CONVERSIONS = {"albedo": lambda x: 2 * x, "melt": lambda x: x + 1}

    def get_field_definitions(self) -> FieldSet:
        timestep = Timestep(value="PT1H")

        return FieldSet(
            [
                Field(
                    name=name,
                    coupled_component=self,
                    timestep=timestep,
                    exchange_type=exchange_type,
                    unit_conversion=self.UNIT_CONVERSIONS.get(name, no_conversion),
                )
                for names, exchange_type in (
                    (self.SOURCE_FIELDS, GenericExchangeType.SOURCE),
                    (self.TARGET_FIELDS, GenericExchangeType.TARGET),
                )
                for name in names
            ]
        )


class TestUnitConversions(unittest.TestCase):
    """
    Test that a component converts exactly the fields whose definition declares a unit conversion.
    """

    def setUp(self):
        self.component = UnitConvertingComponent(coupler=None, name="unit_converting")
        self.data = np.array([1.0, 2.0])

    def _convert(self, field_name: str) -> np.ndarray:
        return self.component.get_field_definition(field_name).unit_conversion(self.data)

    def test_declared_source_field_is_converted(self):
        np.testing.assert_array_equal(self._convert("albedo"), [2.0, 4.0])

    def test_undeclared_source_field_is_unchanged(self):
        np.testing.assert_array_equal(self._convert("icefract"), self.data)

    def test_declared_target_field_is_converted(self):
        np.testing.assert_array_equal(self._convert("melt"), [2.0, 3.0])

    def test_undeclared_target_field_is_unchanged(self):
        np.testing.assert_array_equal(self._convert("t_srf"), self.data)

    def test_unknown_field_is_rejected(self):
        with self.assertRaises(KeyError):
            self.component.get_field_definition("no_such_field")


class TestIconLandComponent(unittest.TestCase):
    """
    Test IconLand, whose state (surface_state) and surface energy balance results (energy_balance)
    have to be exchanged in two separate calls: the results are only available once ICON-Land has
    processed the state, so a single combined exchange (as EBFM used before the exchange API
    supported phases) is rejected.
    """

    args = Namespace(
        start_time="2025-01-01T00:00:00Z",
        end_time="2025-01-02T00:00:00Z",
        time_step="PT1H",
        calendar="proleptic_gregorian",
        component_name="ebfm",
        couple_to_icon_atmo=False,
        couple_to_icon_land=True,
        couple_to_dummy=False,
        couple_to_elmer_ice=False,
        fake_coupling=True,
        field_validation_level=FieldValidationLevel("FATAL"),
        coupler_config=None,
    )

    time_config = TimeConfig(args=args)

    coupling_config = CouplingConfig(
        args=args,
        time_config=time_config,
    )

    # just fake values to get coupler._n_points set
    grid_dict = {"x": np.array([0, 1, 2])}

    data_to_icon_land = {
        "icefract": np.array([1.0, 0.0, 1.0]),
        "albedo": np.array([0.8, 0.3, 0.6]),
        "t_sub": np.array([250.0, 255.0, 260.0]),
        "ghf_cond": np.array([1.0, 2.0, 3.0]),
        "hcap_sub": np.array([5e4, 1e5, 1.5e5]),
        "runoff_to_icon_land": np.array([0.0, 1e-3, 2e-3]),
        "smb_to_icon_land": np.array([1e-3, -1e-3, 0.0]),
        "snowmass": np.array([0.5, 0.0, 2.0]),
    }

    def test_field_definitions(self):
        """
        Test that the IconLand component defines icefract as a source field only.
        """
        coupler = FakeCoupler(self.coupling_config, fake_fields={})
        icon_land = coupler.get_component("icon_land")

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        self.assertTrue(coupler.has_coupling_to("icon_land"))
        self.assertFalse(coupler.has_coupling_to("icon_atmo"))
        self.assertTrue(coupler.has_field("icon_land", "icefract", GenericExchangeType.SOURCE))
        self.assertTrue(coupler.has_field("icon_land", "albedo", GenericExchangeType.SOURCE))
        self.assertFalse(coupler.has_field("icon_land", "icefract", GenericExchangeType.TARGET))

        self.assertTrue(coupler.has_field("icon_land", "t_srf", GenericExchangeType.TARGET))
        self.assertTrue(coupler.has_field("icon_land", "melt", GenericExchangeType.TARGET))

        field_names = {field.name for field in icon_land.get_field_definitions()}
        self.assertEqual(
            field_names,
            {
                "icefract",
                "albedo",
                "t_sub",
                "ghf_cond",
                "hcap_sub",
                "runoff_to_icon_land",
                "smb_to_icon_land",
                "snowmass",
                "t_srf",
                "melt",
                "evapotrans",
            },
        )
        for name in ("t_sub", "ghf_cond", "hcap_sub", "runoff_to_icon_land", "smb_to_icon_land", "snowmass"):
            self.assertTrue(coupler.has_field("icon_land", name, GenericExchangeType.SOURCE))

    def _create_coupler(self) -> RecordingFakeCoupler:
        """
        Create a coupler that provides fake surface energy balance results for IconLand.
        """
        coupler = RecordingFakeCoupler(self.coupling_config, fake_fields={})
        icon_land = coupler.get_component("icon_land")

        for name, value in {"t_srf": 260.0, "melt": 2.0, "evapotrans": -1.0}.items():
            coupler._register_fake_values(
                FakeFieldConfig(
                    coupled_component=icon_land, name=name, value=value, exchange_type=GenericExchangeType.TARGET
                )
            )

        coupler.setup(grid=self.grid_dict, time=self.time_config)

        return coupler

    def test_surface_state(self):
        """
        Test that surface_state sends icefract/albedo and the firn state, and receives nothing.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        received_data = icon_land.exchange(self.data_to_icon_land, target_keys=set())

        self.assertEqual(received_data, {})
        self.assertEqual(
            sorted(coupler.put_fields),
            [
                "albedo",
                "ghf_cond",
                "hcap_sub",
                "icefract",
                "runoff_to_icon_land",
                "smb_to_icon_land",
                "snowmass",
                "t_sub",
            ],
        )
        self.assertEqual(coupler.get_fields, [])

    def test_energy_balance(self):
        """
        Test that energy_balance receives the surface energy balance and sends nothing; mass fluxes
        are converted from kg m-2 s-1 to m w.e. per time step.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        data_from_icon_land = icon_land.exchange({}, target_keys={"t_srf", "melt", "evapotrans"})

        self.assertEqual(set(data_from_icon_land), {"t_srf", "melt", "evapotrans"})
        self.assertTrue(np.allclose(data_from_icon_land["t_srf"], 260.0))
        # 2 kg m-2 s-1 over a 1 h time step = 7.2 m w.e. per time step
        self.assertTrue(np.allclose(data_from_icon_land["melt"], 2.0 * 1e-3 * 3600.0))
        self.assertTrue(np.allclose(data_from_icon_land["evapotrans"], -1.0 * 1e-3 * 3600.0))
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(sorted(coupler.get_fields), ["evapotrans", "melt", "t_srf"])

    def test_default_target_keys_is_energy_balance(self):
        """
        Test that omitting target_keys requests all target keys of IconLand, i.e. the surface energy
        balance, so a surface_state exchange has to pass target_keys=set() explicitly (as main.py
        does).
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        self.assertEqual(sorted(icon_land.exchange({})), ["evapotrans", "melt", "t_srf"])

        with self.assertRaises(ValueError) as context:
            icon_land.exchange(self.data_to_icon_land)
        self.assertIn("unexpected target keys", str(context.exception))

    def test_combined_exchange_is_rejected(self):
        """
        Test that sending the state and receiving the results in a single exchange is rejected,
        since the results are only available once ICON-Land has processed the state sent via
        surface_state.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        with self.assertRaises(ValueError) as context:
            icon_land.exchange(self.data_to_icon_land, target_keys={"t_srf", "melt", "evapotrans"})

        message = str(context.exception)
        self.assertIn("'surface state'", message)
        self.assertIn("'surface energy balance'", message)
        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])

    def test_exchange_nothing_received(self):
        """
        Test that energy_balance returns nothing when no fake target values are registered.
        """
        coupler = RecordingFakeCoupler(self.coupling_config, fake_fields={})
        icon_land = coupler.get_component("icon_land")
        coupler.setup(grid=self.grid_dict, time=self.time_config)

        data_from_icon_land = icon_land.exchange({}, target_keys={"t_srf", "melt", "evapotrans"})

        self.assertEqual(data_from_icon_land, {})

    def test_exchange_missing_data(self):
        """
        Test that surface_state without providing all the state fields is rejected before anything
        is communicated.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        with self.assertRaises(ValueError) as context:
            icon_land.exchange({}, target_keys=set())
        self.assertIn("missing source keys", str(context.exception))

        with self.assertRaises(ValueError) as context:
            icon_land.exchange({"icefract": np.ones(3), "albedo": np.ones(3)}, target_keys=set())
        self.assertIn("missing source keys", str(context.exception))

        self.assertEqual(coupler.put_fields, [])
        self.assertEqual(coupler.get_fields, [])

    def test_mass_flux_conversions(self):
        """
        m w.e. per time step <-> kg m-2 s-1 (time step 1 h in this test configuration)
        """
        coupler = FakeCoupler(self.coupling_config, fake_fields={})
        icon_land = coupler.get_component("icon_land")
        coupler.setup(grid=self.grid_dict, time=self.time_config)

        mwe = np.array([3.6e-3])  # 3.6 mm per hour = 1e-3 kg m-2 s-1
        flux = icon_land._map_mass_flux_from_ebfm(mwe)
        np.testing.assert_allclose(flux, [1e-3])
        np.testing.assert_allclose(icon_land._map_mass_flux_to_ebfm(flux), mwe)

    def test_map_energy_balance_to_ebfm(self):
        """
        Test that the received surface energy balance becomes EBFM's output variables: the surface
        temperature is capped at the melting point and the evapotranspiration is partitioned into
        EBFM's moisture terms.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")
        melt = np.array([0.0, 2e-3, 1e-3])
        data_from_icon_land = {
            "t_srf": np.array([260.0, 274.0, 273.15]),  # second value above melting point -> capped
            "melt": melt,
            "evapotrans": np.array([-1e-4, -5e-3, 4e-3]),
        }

        icon_land_data = icon_land.map_energy_balance_to_ebfm(data_from_icon_land)

        np.testing.assert_allclose(icon_land_data["Tsurf"], [260.0, 273.15, 273.15])
        np.testing.assert_allclose(icon_land_data["melt"], melt)
        np.testing.assert_allclose(icon_land_data["moist_sublimation"], [1e-4, 0.0, 0.0])
        np.testing.assert_allclose(icon_land_data["moist_evaporation"], [0.0, 2e-3, 0.0])  # limited by melt
        np.testing.assert_allclose(icon_land_data["moist_condensation"], [0.0, 0.0, 4e-3])
        np.testing.assert_allclose(icon_land_data["moist_deposition"], np.zeros(3))
        # Melt energy of the melt above, spread over the 1 h time step
        np.testing.assert_allclose(icon_land_data["Emelt"], melt * WATER_DENSITY * 0.33e6 / 3600.0)

    def test_map_energy_balance_to_ebfm_without_all_fields(self):
        """
        Test that a field which has not been received is fatal: the firn model cannot be run on a
        partial surface energy balance, and silently falling back to EBFM's own one would change
        the physics of a coupled run without stopping it.
        """
        coupler = self._create_coupler()
        icon_land = coupler.get_component("icon_land")

        with self.assertRaises(RuntimeError) as context:
            icon_land.map_energy_balance_to_ebfm({"t_srf": np.zeros(3), "melt": np.zeros(3)})
        self.assertIn("['evapotrans']", str(context.exception))


class TestPartitionEvapotrans(unittest.TestCase):
    """
    Test the partitioning of ICON-Land's evapotranspiration into EBFM's moisture terms, which
    IconLand.map_energy_balance_to_ebfm applies to the received field.
    """

    def test_partition(self):
        # frozen surface: loss -> sublimation, gain -> deposition
        # melting surface: loss -> evaporation (limited by melt), gain -> condensation
        Tsurf = np.array([250.0, 250.0, 273.15, 273.15, 273.15])
        evapotrans = np.array([-1e-3, 2e-3, -3e-3, 4e-3, -5e-3])
        melt = np.array([0.0, 0.0, 1e-2, 0.0, 1e-3])

        moist = partition_evapotrans(evapotrans, Tsurf, melt)

        np.testing.assert_allclose(moist["moist_sublimation"], [1e-3, 0, 0, 0, 0])
        np.testing.assert_allclose(moist["moist_deposition"], [0, 2e-3, 0, 0, 0])
        np.testing.assert_allclose(moist["moist_evaporation"], [0, 0, 3e-3, 0, 1e-3])  # last one limited by melt
        np.testing.assert_allclose(moist["moist_condensation"], [0, 0, 0, 4e-3, 0])


if __name__ == "__main__":
    unittest.main()
