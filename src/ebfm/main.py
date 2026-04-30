# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

import ebfm.core
import ebfm.core.comm

from ebfm.core import (
    INIT,
    LOOP_general_functions,
    LOOP_climate_forcing,
    LOOP_EBM,
    LOOP_EBM_GHF,
    LOOP_SNOW,
    LOOP_mass_balance,
)
from ebfm.core import LOOP_write_to_file, FINAL_create_restart_file
from ebfm.core.comm.gather import ColumnGather
from ebfm.core.config import CouplingConfig, GridConfig, TimeConfig, ForcingConfig, OutputConfig
from ebfm.core.logger import Logger, setup_logging, log_levels_map, getLogger
from ebfm.core.cli import (
    extract_active_coupling_features,
    parse_cli_args,
    resolve_numba_threads,
    validate_shading_coupling_compat,
    validate_grid_parallel_compat,
    validate_use_part_parallel_compat,
    validate_forcing_parallel_compat,
    validate_restart_parallel_compat,
    validate_shading_parallel_compat,
    validate_output_frequency_time_step_compat,
)

import ebfm.coupling

# logger for this module
logger: Logger
# dedicated logger for diagnostic output (--print-diagnostics)
diagnostics_logger = getLogger("ebfm.diagnostics")


# Whether EBFM's own surface energy balance is evaluated while ICON-Land provides the one that
# drives the model, to be compared with it (OUT["ebm_diagnostics"], written to the output as ebm_*).
# TODO: make this a command line option.
COMPUTE_EBM_DIAGNOSTICS = True


# Arrays saved by --dump-reference
_REFERENCE_KEYS = [
    "smb",
    "smb_cumulative",
    "Tsurf",
    "subT",
    "subD",
    "subZ",
    "subW",
    "subS",
    "surfH",
    "subTmean",
    "runoff_irr",
    "Dens_destr_metam",
    "Dens_overb_pres",
    "Dens_drift",
    # reboot / restart state
    "snowmass",
    "ys",
    "timelastsnow_netCDF",
    "alb_snow",
]


def _format_stats(arr: np.ndarray) -> str:
    """Format min/max/mean statistics of an array for diagnostic log output."""
    return f"min={arr.min():.4e}  max={arr.max():.4e}  mean={arr.mean():.4e}"


def dump_reference(logger, OUT, filepath: str, gather: ColumnGather):
    """
    Save key output arrays to a .npz file for later comparison.

    Collective over gather.comm: the root rank gathers the columns of all ranks and writes them, ordered by column id.
    """
    data = {k: gather.gather(OUT[k]) for k in _REFERENCE_KEYS if k in OUT}
    if not gather.is_root:
        return

    missing = [k for k in _REFERENCE_KEYS if k not in OUT]
    if missing:
        logger.warning(f"[DUMP] Keys not found in OUT and will be skipped: {missing}")
    np.savez(filepath, **data)
    logger.info(f"[DUMP] Reference snapshot saved to '{filepath}' (keys: {list(data.keys())})")


def print_diagnostics(grid, OUT, t, gather: ColumnGather):
    """
    Log key diagnostic values each timestep for performance and correctness analysis.

    Collective over gather.comm: the root rank gathers the columns of all ranks and logs the values of the whole grid.
    """
    smb = gather.gather(OUT["smb"]) if "smb" in OUT else None
    smb_cum = gather.gather(OUT["smb_cumulative"]) if "smb_cumulative" in OUT else None
    if not gather.is_root:
        return

    gpsum = len(gather.column_ids)
    has_shading = grid.get("has_shading", False)

    diagnostics_logger.info(f"[t={t + 1}] gpsum={gpsum}, shading={'on' if has_shading else 'off'}")
    if smb is not None:
        diagnostics_logger.info(f"[t={t + 1}] smb:            {_format_stats(smb)}")
    if smb_cum is not None:
        diagnostics_logger.info(f"[t={t + 1}] smb_cumulative: {_format_stats(smb_cum)}")


def set_random_seed(logger, random_seed: int | None, comm):
    """
    Seed NumPy's random number generator with the same seed on every rank of comm.

    Collective over comm. Without a given seed, a run on several ranks uses a seed drawn on rank 0, so that all ranks
    draw the same random numbers, e.g. the wind speed of the random forcing; a run on a single rank stays unseeded.

    @param[in] random_seed seed from --random-seed, or None
    @param[in] comm EBFM's MPI communicator
    """
    if random_seed is None and comm.size > 1:
        random_seed = int(np.random.SeedSequence().generate_state(1)[0]) if comm.rank == 0 else None
        random_seed = comm.bcast(random_seed, root=0)

    if random_seed is not None:
        np.random.seed(random_seed)
        logger.info(f"NumPy random seed fixed to {random_seed} for reproducibility.")


def icon_atmo_fallback_values(IN) -> dict[str, np.ndarray]:
    """
    Fallback values for the fields received from the ICON atmosphere if no data is received, taken from EBFM's
    current forcing IN. Mapping them with IconAtmo.map_forcing_to_ebfm gives the forcing they were taken from.
    Before the first exchange IN is still NaN, and a plausible initial value is used instead.
    """
    return {
        "rlds": np.where(np.isnan(IN["LWin"]), 0.0, IN["LWin"]),  # TODO: 0 W m-2 is not plausible
        "clt": np.where(np.isnan(IN["C"]), 0.0, IN["C"]),
        "sfcwind": np.where(np.isnan(IN["WS"]), 0.0, IN["WS"]),
        "huss": np.where(np.isnan(IN["q"]), 0.0, IN["q"]),  # TODO: 0 g kg-1 is not plausible
        "sfcpres": np.where(np.isnan(IN["Pres"]), 101500.0, IN["Pres"]),
        "tas": np.where(np.isnan(IN["T"]), 270.0, IN["T"]),
        "rsds": np.where(np.isnan(IN["SWin"]), 0.0, IN["SWin"]),
        "pr": np.where(np.isnan(IN["rain"]), 0.0, IN["rain"]),
        "pr_snow": np.where(np.isnan(IN["snow"]), 0.0, IN["snow"]),
    }


def _main_impl():
    args = parse_cli_args()

    # Bootstrap logging before communicator splitting so early diagnostics are available.
    setup_logging(
        stdout_log_level=log_levels_map[args.log_level_console],
        file=args.log_file,
        reset_handlers=True,
    )
    logger = getLogger(__name__)
    logger.debug("Bootstrap logging initialized with MPI.COMM_WORLD.")

    time_config = TimeConfig(args)

    active_coupling_features = extract_active_coupling_features(args)
    coupling_config = CouplingConfig(args, time_config)
    ebfm.coupling.check_coupling_requirements(coupling_config, active_coupling_features)

    if ebfm.core.comm.mpi_available:
        from ebfm.core.comm import mpi as comm_mpi

        ebfm_comm = comm_mpi.do_comm_splitting(args.local_group_label, coupling_config)
    else:
        ebfm_comm = ebfm.core.comm.defaultComm

    coupler_cls = ebfm.coupling.select_coupler_class(coupling_config)
    coupler = coupler_cls(coupling_config=coupling_config)

    # Reconfigure logging for (now available) EBFM communicator.
    setup_logging(
        stdout_log_level=log_levels_map[args.log_level_console],
        file=args.log_file,
        comm=ebfm_comm,
        reset_handlers=True,
    )

    logger = getLogger(__name__)
    logger.info(f"Starting EBFM version {ebfm.core.get_version()}...")

    forcing_config = ForcingConfig(coupling_config, args)

    # Ensure --use-part is only used in runs on a single rank.
    validate_use_part_parallel_compat(args, ebfm_comm)

    if not hasattr(args, "use_part"):
        # If not provided via command line option --use-part, set to rank + 1 (assuming partition IDs start at 1).
        args.use_part = ebfm_comm.rank + 1

    # Numba is opt-in: only activate when --with-numba is explicitly passed.
    if args.with_numba:
        from ebfm.core.compute_backend import init_numba

        n_threads = resolve_numba_threads(args, ebfm_comm, logger)
        init_numba(n_threads)
    elif args.with_gpu:
        from ebfm.core.compute_backend import init_gpu

        init_gpu(args.gpu_vendor, logger)
    else:
        logger.info(
            "Pass --with-numba to enable the parallel Numba kernels, or --with-gpu to offload them "
            "to a GPU (requires: pip install 'ebfm[performance]' / 'ebfm[gpu]')."
        )

    logger.info("Done parsing command line arguments.")
    logger.debug("Parsed the following command line arguments:")
    for arg, val in vars(args).items():
        logger.debug(f"  {arg}: {val}")

    logger.debug("Reading configuration and checking for consistency.")

    # TODO consider introducing an ebfm_adapter_config.yaml to be parsed alternatively/additionally to command line args
    grid_config = GridConfig(args, ebfm_comm.size, ebfm_comm.rank)

    # Ensure shading routine is only used in uncoupled runs.
    # See https://github.com/EBFMorg/EBFM/issues/11 for details.
    validate_shading_coupling_compat(grid_config, coupling_config)

    # Ensure a run on several ranks uses a partitioned mesh.
    validate_grid_parallel_compat(grid_config, ebfm_comm)

    # Ensure forcing files are only read in runs on a single rank.
    validate_forcing_parallel_compat(args, ebfm_comm)

    # Ensure restart files are only read and written in runs on a single rank.
    validate_restart_parallel_compat(args, ebfm_comm)

    # Ensure shading routine is only used in runs on a single rank.
    validate_shading_parallel_compat(grid_config, ebfm_comm)

    # Ensure every output record covers a whole number of time steps.
    validate_output_frequency_time_step_compat(args, time_config)

    logger.debug("Successfully completed consistency checks.")

    # Model setup & initialization
    time = time_config.to_dict()
    grid, io, phys, column = INIT.init_config(
        time_config, grid_config, OutputConfig(args), args.restart_dir, args.restart_init
    )

    set_random_seed(logger, args.random_seed, ebfm_comm)

    C = INIT.init_constants()
    grid = INIT.init_grid(grid, io, grid_config, ebfm_comm)

    # Rank 0 collects the columns of all ranks, e.g. to write them to the output file or for --dump-reference
    column_gather = ColumnGather(ebfm_comm, grid["column_id"])
    if ebfm_comm.size > 1 and not grid["is_partitioned"]:
        logger.info(f"Rank 0 writes the output of all {ebfm_comm.size} ranks.")

    OUT, IN, OUTFILE = INIT.init_initial_conditions(C, grid, io, time, column, init_with_restart_file=args.restart_init)

    coupler.setup(grid, time_config)

    # Warn once up front, rather than every timestep, about output that is written but not covered by tests.
    is_coupled = not isinstance(coupler, ebfm.coupling.NoneCoupler)
    if is_coupled or grid["is_unstructured"]:
        # TODO: see https://github.com/EBFMorg/EBFM/issues/176
        logger.warning(
            "Writing output to file is only tested for uncoupled runs on a structured grid; "
            "check the contents of the output file."
        )

    # Time-loop
    logger.info("Entering time loop...")
    for t in range(time["tn"]):
        # Print time to screen
        time["TCUR"] = LOOP_general_functions.print_time(t, time["ts"], time["dt"])

        logger.info(f'Time step {t + 1} of {time["tn"]} (dt = {time["dt"]} days)')

        if coupler.has_coupling_to("dummy"):
            dummy = coupler.get_component("dummy")
            logger.info("Data exchange with Dummy component")
            logger.debug("Started...")
            data_to_dummy = {}
            data_from_dummy = dummy.exchange(data_to_dummy)
            logger.debug("Done.")
            logger.debug(f"Received the following data from Dummy component: {data_from_dummy}")
            import matplotlib.pyplot as plt
            from mpl_toolkits.basemap import Basemap
            import numpy as np

            map = Basemap(
                projection="stere",
                lat_0=67,
                lon_0=-12,  # center of Greenland
                llcrnrlat=48,
                urcrnrlat=85,
                llcrnrlon=-55,
                urcrnrlon=30,
                resolution="l",
            )
            map.drawcoastlines()
            map.drawcountries()
            map.drawmapboundary(fill_color="#99ffff")
            map.drawparallels(np.arange(10, 60, 20), labels=[1, 1, 0, 0])
            map.drawmeridians(np.arange(-80, 20, 20), labels=[0, 0, 0, 1])
            map.fillcontinents(color="#cc9966", lake_color="#99ffff")
            # contour data over the map.
            import numpy as np

            logger.debug("Plotting dummy field...")
            logger.debug(f"Grid lon vertices: {grid['mesh'].lon_vertices}")
            logger.debug(f"Grid lat vertices: {grid['mesh'].lat_vertices}")
            logger.debug(f"Data from dummy: {data_from_dummy['dummy_field']}")
            logger.debug(
                f"Data from dummy: {np.min(data_from_dummy['dummy_field'])}, {np.max(data_from_dummy['dummy_field'])}"
            )
            sc = map.scatter(
                grid["mesh"].lon_vertices / np.pi * 180,
                grid["mesh"].lat_vertices / np.pi * 180,
                vmin=-0.005,
                vmax=0.013,  # use same color range like in the dummy component providing data
                c=data_from_dummy["dummy_field"],
                latlon=True,
            )
            map.colorbar(sc, location="bottom", pad="5%")
            plt.title(f"Dummy Field at time step {t + 1}")
            plt.savefig(Path("out") / f"dummy_field_t{t + 1}.png")
        else:
            logger.debug("No coupling to Dummy component, skipping data exchange.")

        # Cache GHF conductance to make it publicly available
        OUT["ghf_k"], OUT["ghf_cond"], OUT["hcap_sub"] = LOOP_EBM_GHF.conductance(OUT)

        # Send the surface/firn state of the EBFM grid cells to ICON-Land (JSBACH). Receiving the
        # resulting surface energy balance is deferred until EBFM has prepared its forcing and run
        # its own energy balance below, so ICON-Land can compute it meanwhile instead of EBFM
        # blocking on ICON-Land right here.
        if coupler.has_coupling_to("icon_land"):
            icon_land = coupler.get_component("icon_land")
            logger.info("Sending state to ICON-Land")
            logger.debug("Started...")
            data_to_icon_land = {
                "icefract": grid["mask"].astype(float),
                "albedo": OUT["albedo"],
                "t_sub": OUT["subT"][:, 1],
                "ghf_cond": OUT["ghf_cond"],
                "hcap_sub": OUT["hcap_sub"],
                "runoff_to_icon_land": OUT["runoff"],
                "smb_to_icon_land": OUT["smb"],
                "snowmass": OUT["snowmass"],
            }
            icon_land.exchange(data_to_icon_land, target_keys=set())
            logger.debug("Done.")

        # Read and prepare climate input
        if coupler.has_coupling_to("icon_atmo"):
            # Exchange data with ICON
            icon_atmo = coupler.get_component("icon_atmo")
            logger.info("Data exchange with ICON")
            logger.debug("Started...")
            data_to_icon_atmo = {}

            fallback_values = icon_atmo_fallback_values(IN)

            data_from_icon_atmo = icon_atmo.exchange(data_to_icon_atmo, fallback_values)

            logger.debug("Done.")
            logger.debug(f"Received the following data from ICON: {data_from_icon_atmo}")

            IN.update(icon_atmo.map_forcing_to_ebfm(data_from_icon_atmo))
            assert not np.isnan(IN["SWin"]).any(), "SWin: NaN received from ICON"
            assert not np.isnan(IN["LWin"]).any(), "LWin: NaN received from ICON"

        # Read/set meteorological forcing
        IN, OUT = LOOP_climate_forcing.main(C, grid, IN, t, time, OUT, forcing_config, column_gather)

        # Run surface energy balance model
        OUT = LOOP_EBM.main(C, OUT, IN, time, grid, coupler)

        # Receive the surface energy balance ICON-Land computed from the state sent above
        if coupler.has_coupling_to("icon_land"):
            icon_land = coupler.get_component("icon_land")
            logger.info("Receiving surface energy balance from ICON-Land")
            logger.debug("Started...")
            data_from_icon_land = icon_land.exchange({}, target_keys={"t_srf", "melt", "evapotrans"})
            logger.debug("Done.")
            for name, values in data_from_icon_land.items():
                logger.debug(
                    f"Received {name} from ICON-Land: min={np.min(values):.4g} mean={np.mean(values):.4g} "
                    f"max={np.max(values):.4g}"
                )
            icon_land_data = icon_land.map_energy_balance_to_ebfm(data_from_icon_land)

            if COMPUTE_EBM_DIAGNOSTICS:
                # EBFM's own surface energy balance, evaluated before ICON-Land's results replace
                # the surface temperature it follows from in OUT
                ebm_diagnostics = LOOP_EBM.melt_and_moisture_fluxes(C, time, OUT)
                OUT["ebm_diagnostics"] = ebm_diagnostics
                logger.debug(
                    "Surface energy balance ICON-Land vs EBFM (mean over the grid): "
                    f"Tsurf {np.mean(icon_land_data['Tsurf']):.2f} vs {np.mean(ebm_diagnostics['Tsurf']):.2f} K, "
                    f"melt {np.mean(icon_land_data['melt']):.3e} vs {np.mean(ebm_diagnostics['melt']):.3e} m w.e."
                )

            # ICON-Land's surface energy balance drives the firn model and the mass balance
            OUT.update(icon_land_data)
        else:
            # EBFM's own surface energy balance drives the firn model and the mass balance
            OUT.update(LOOP_EBM.melt_and_moisture_fluxes(C, time, OUT))

        # Run snow & firn model
        OUT = LOOP_SNOW.main(C, OUT, IN, time["dt"], grid, phys, column)

        # Calculate surface mass balance
        OUT = LOOP_mass_balance.main(OUT, IN, C)

        if args.print_diagnostics:
            print_diagnostics(grid, OUT, t, column_gather)

        if coupler.has_coupling_to("elmer_ice"):
            elmer_ice = coupler.get_component("elmer_ice")
            # Exchange data with Elmer
            logger.info("Data exchange with Elmer/Ice")
            logger.debug("Started...")

            data_to_elmer = {
                "smb_to_elmer": OUT["smb"],
                "T_ice": OUT["T_ice"],
                "runoff_to_elmer": OUT["runoff"],
            }
            data_from_elmer = elmer_ice.exchange(data_to_elmer)
            logger.debug("Done.")
            logger.debug(f"Received the following data from Elmer/Ice: {data_from_elmer}")

            IN["surface_elevation"] = data_from_elmer["surface_elevation"]
            elmer_ice.update_surface_elevation(grid, IN["surface_elevation"])

            # TODO add gradient field later
            # IN['dhdx'] = data_from_elmer('dhdx')
            # IN['dhdy'] = data_from_elmer('dhdy')

        # Needed by FINAL_create_restart_file.main(OUT, io). The grid carries the elevation of the current
        # time step, whether it was read during initialization or received from Elmer/Ice just above.
        OUT["x"] = grid["x"]
        OUT["y"] = grid["y"]
        OUT["surface_elevation"] = grid["z"]

        # Write output to files (for unpartitioned grids only; see the warning emitted before the time loop)
        # TODO: partitioned output should be supported in a dedicated parallel-safe writer.
        if not grid["is_partitioned"]:
            io, OUTFILE = LOOP_write_to_file.main(OUTFILE, io, OUT, grid, t, time, column, column_gather)
        else:
            logger.warning("Skipping writing output to file for partitioned runs.")

    # Write restart file
    # TODO: should be supported for all cases to avoid case distinction here
    if not grid["is_partitioned"]:
        FINAL_create_restart_file.main(OUT, io, args.restart_dir)
    else:
        logger.warning("Skipping writing of restart file for partitioned runs.")

    logger.info("Time loop completed.")

    if args.dump_reference:
        dump_reference(logger, OUT, args.dump_reference, column_gather)

    coupler.finalize()

    logger.info("Closing down EBFM.")


def _exit_status(exit: SystemExit) -> int:
    """The exit status the Python interpreter returns for exit."""
    if exit.code is None:
        return 0
    if isinstance(exit.code, int):
        return exit.code
    return 1


def main():
    try:
        _main_impl()
    except SystemExit as exit:
        # E.g. a usage error: on its own, this process would exit and leave the other processes of an MPMD run waiting
        if _exit_status(exit) != 0 and ebfm.core.comm.mpi_available:
            from ebfm.core.comm import mpi as comm_mpi

            comm_mpi.abort_if_several_processes(_exit_status(exit))
        raise
    except Exception as e:
        logger = getLogger(__name__)
        logger.exception("Fatal Error in EBFM")

        if ebfm.core.comm.mpi_available:
            from ebfm.core.comm import mpi as comm_mpi

            comm_mpi.abort()

        raise e


# Entry point for script execution
if __name__ == "__main__":
    main()
