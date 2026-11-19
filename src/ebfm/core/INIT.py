# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import numpy as np
from pyproj import Transformer
from netCDF4 import num2date

from pathlib import Path
from datetime import datetime, timedelta

from ebfm.grid.elmer.reader import read_elmer_mesh, read_dem, read_dem_xios

from ebfm.grid.elmer.mesh import Mesh
from ebfm.grid.structured.matlab import read_MATLAB_fields
from ebfm.grid.structured.netcdf import read_NETCDF_grid
from .comm import defaultComm
from .comm.gather import ColumnGather
from .config import TimeConfig, GridConfig, ColumnDiscretizationConfig, OutputConfig, iso8601
from .grid import (
    GridInputType,
    GridDict,
    ShadingMethod,
    domain_mean,
    glacier_mask,
    number_of_columns,
    validate_grid,
)
from .restart import partition_file_name, partitioning_name, read_restart_file

from .constants import DAYS_PER_YEAR, LATENT_HEAT_OF_FUSION, MELTING_POINT, SECONDS_PER_DAY, WATER_DENSITY

import logging

logger = logging.getLogger(__name__)


def create_restart_file_name(time: datetime) -> str:
    """
    Creates a restart file name based on the given time.

    Parameters:
        time (datetime): The time to include in the restart file name.

    Returns:
        str: The generated restart file name.
    """
    return create_restart_dir_name(time) + ".nc"


def create_restart_dir_name(time: datetime) -> str:
    """
    Name of the directory that holds the restart files of the partitions of a partitioned grid, in a directory per
    partitioning.

    Parameters:
        time (datetime): The time to include in the directory name.

    Returns:
        str: The restart file name without its suffix.
    """
    return "restart_" + iso8601(time)


def create_output_file_name(time: datetime) -> str:
    """
    Creates an output file name based on the given time.

    Parameters:
        time (datetime): The time to include in the output file name.

    Returns:
        str: The generated output file name.
    """
    return create_output_dir_name(time) + ".nc"


def create_output_dir_name(time: datetime) -> str:
    """
    Name of the directory that holds the output files of the partitions of a partitioned mesh, one per partition.

    Parameters:
        time (datetime): The time to include in the directory name.

    Returns:
        str: The output file name without its suffix.
    """
    return "output_" + iso8601(time)


def _restart_file_to_read(restartdir: Path, time: datetime, n_partitions: int | None) -> Path:
    """
    The restart file to start from at time, or for a run on a partitioned grid, the directory of the restart files
    of the partitions of its partitioning, restart_<time>/partitioning.<n_partitions>.

    A run on a partitioned grid prefers the directory to the file if both exist.
    """
    file = restartdir / create_restart_file_name(time)
    candidates = [file]
    if n_partitions is not None:
        candidates.insert(0, restartdir / create_restart_dir_name(time) / partitioning_name(n_partitions))
    for candidate in candidates:
        if candidate.exists():
            return candidate

    message = f"Restart file {file} does not exist"
    if n_partitions is not None:
        message += f", nor do the restart files of this partitioning, {candidates[0]}"
    other = sorted((restartdir / create_restart_dir_name(time)).glob("partitioning.*"))
    if other:
        message += (
            f". There are restart files of other partitionings: {', '.join(map(str, other))}. Merge them into "
            f"{file.name} with 'python -m ebfm.io.merge {other[0]}'"
        )
        if n_partitions is not None:
            message += " and split that for this partitioning with 'python -m ebfm.io.split_restart'"
    raise AssertionError(message + ".")


def init_config(
    time_config: TimeConfig,
    grid_config,
    output_config: OutputConfig,
    restartdir: Path,
    initialize_from_restart_file: bool,
):
    """
    Set model parameters, specify grid parameters, I/O, and physics settings.

    @param[in] time_config Time configuration object.
    @param[in] grid_config Grid configuration object.
    @param[in] output_config Output file configuration object.
    @param[in] restartdir Path to the directory containing restart files (if initializing from restart file).
    @param[in] initialize_from_restart_file Boolean flag indicating whether to initialize from a restart file.

    @returns:
        grid (dict): Grid-related parameters.
        io (dict): Input/output parameters.
        phys (dict): Model physics settings.
        column_config (ColumnDiscretizationConfig): How each column is divided into layers.
    """

    # ---------------------------------------------------------------------
    # Grid parameters
    # ---------------------------------------------------------------------
    column_config = ColumnDiscretizationConfig()  # validates on construction
    grid: GridDict = {}

    # ---------------------------------------------------------------------
    # Model physics
    # ---------------------------------------------------------------------
    phys = {}
    phys["percolation"] = "normal"  # Water percolation scheme
    # Options:
    #   - 'bucket': tipping-bucket method (all water added at the surface)
    #   - 'normal': normally distributed deep percolation
    #   - 'linear': linearly distributed deep percolation

    phys["snow_compaction"] = "firn+snow"  # Snow and firn compaction scheme
    # Options:
    #   - 'firn_only': apply Ligtenberg et al. (2011) for all snow and firn layers
    #   - 'firn+snow': apply Ligtenberg et al. (2011) for firn and Kampenhout et al. (2017) for seasonal snow

    # ---------------------------------------------------------------------
    # Input/output parameters
    # ---------------------------------------------------------------------
    io = {}

    io["homedir"] = Path(os.getcwd())  # Home directory
    # With a partitioned mesh, every rank writes the output and restart file of its own partition
    partition_id = grid_config.partition_id if grid_config.is_partitioned else None
    n_partitions = grid_config.num_partitions if grid_config.is_partitioned else None
    io["partition_id"] = partition_id
    if partition_id is None:
        io["outfile"] = output_config.output_dir / create_output_file_name(time_config.start_time)
    else:
        io["outfile"] = (
            output_config.output_dir
            / create_output_dir_name(time_config.start_time)
            / partition_file_name(partition_id)
        )
    assert output_config.allow_overwrite or not io["outfile"].exists(), (
        f"Output file {io['outfile']} already exists! Please choose a different output directory or start "
        f"time, or pass --allow-output-overwrite to overwrite it."
    )

    write_restart_file: bool

    if restartdir:
        os.makedirs(restartdir, exist_ok=True)

        write_restart_file = True

        if initialize_from_restart_file:
            io["bootfilein"] = _restart_file_to_read(restartdir, time_config.start_time, n_partitions)

        if partition_id is None:
            io["bootfileout"] = restartdir / create_restart_file_name(time_config.end_time)
        else:
            io["bootfileout"] = (
                restartdir
                / create_restart_dir_name(time_config.end_time)
                / partitioning_name(n_partitions)
                / partition_file_name(partition_id)
            )
        assert not io["bootfileout"].exists(), (
            f"Restart file {io['bootfileout']} already exists! Please choose a different restart directory or end "
            f"time to avoid overwriting existing restart files."
        )
    else:
        write_restart_file = False

    io["writebootfile"] = write_restart_file
    io["freqout"] = output_config.output_frequency // time_config.time_step  # OUTPUT: store every n-th time-step
    assert (
        output_config.output_frequency % time_config.time_step == timedelta()
    ), "Output frequency must be a multiple of the time step."

    # Ensure output and reboot directories exist
    os.makedirs(output_config.output_dir, exist_ok=True)

    # Return the initialized parameters
    return grid, io, phys, column_config


def init_constants():
    """
    Initializes the model constants.
    Returns:
        C (dict): Dictionary containing constant values used in the simulation.
    """

    C = {}

    # ---------------------------------------------------------------------
    # Energy balance model
    # ---------------------------------------------------------------------
    C["alb_fresh"] = 0.83  # Albedo fresh snow (fraction)
    C["alb_ice"] = 0.39  # Albedo ice (fraction)
    C["alb_firn"] = 0.52  # Albedo firn (fraction)
    C["tstar_wet"] = 15  # Albedo decay time-scale wet snow (days)
    C["tstar_dry"] = 30  # Albedo decay time-scale dry snow (days)
    C["tstar_K"] = 7  # Albedo decay time-scale coefficient
    C["dstar"] = 7.0  # Albedo characteristic depth (mm w.e.)
    C["b"] = 0.455  # Constant in LWin formulation
    C["ecl"] = 0.960  # Constant in LWin formulation
    C["p"] = 2  # Exponent in LWin formulation
    C["boltz"] = 5.67e-8  # Stefan-Boltzmann constant (W m-2 K-4)
    C["VP0"] = 610.5  # Vapor pressure at 0 degrees C
    C["Cp"] = 1005.7  # Specific heat of dry air (J kg-1 K-1)
    C["Cw"] = 4187.0  # Specific heat of water (J kg-1 K-1)
    C["Ls"] = 2.83e6  # Latent heat of sublimation/riming (J kg-1)
    C["Lm"] = LATENT_HEAT_OF_FUSION  # Latent heat of melting/fusion (J kg-1)
    C["Lv"] = 2.5e6  # Latent heat of evaporation/condensation (J kg-1)
    C["Rv"] = 462.0  # Specific gas constant water vapor (J kg-1 K-1)
    C["Rd"] = 287.0  # Specific gas constant dry air (J kg-1 K-1)
    C["eps"] = 0.622  # C.Rd/C.Rv
    C["dTacc"] = 0.01  # Threshold dT in solving the energy balance equation (K)
    C["Pref"] = 1015e2  # Reference air pressure (Pa)
    C["Pr"] = 5  # Prandtl number in SHF/LHF formulation
    C["T0"] = MELTING_POINT  # Melting temperature of ice (K)
    C["g"] = 9.81  # Gravitational acceleration (m s-2)
    C["rd"] = 8.314  # Universal gas constant (J mol-1 K-1)
    C["k_aer"] = 0.974  # Aerosol transmissivity exponent
    C["k_turb"] = 0.0004  # Turbulent flux coefficient
    C["turb"] = 0.0025  # Background turbulent exchange coefficient
    C["rainsnowT"] = 273.75  # Temperature of snow to rain transition (K)
    C["Pthres"] = 2.5e-8  # Threshold precipitation to reset time since last snowfall (m w.e. s-1)

    # ---------------------------------------------------------------------
    # Snow model
    # ---------------------------------------------------------------------
    C["Dfreshsnow"] = 350.0  # Density of fresh snow (kg m-3)
    C["Dice"] = 900.0  # Density of ice (kg m-3)
    C["Dfirn"] = 500.0  # Density of firn (kg m-3)
    C["Dwater"] = WATER_DENSITY  # Density of water (kg m-3)
    C["Ec"] = 60000  # Gravitational densification factor
    C["Eg"] = 42400  # Gravitational densification factor
    C["Trunoff"] = 0.001  # Slush runoff time-scale (days)
    C["geothermal_flux"] = 0.0  # Geothermal heat flux (W m-2)
    C["perc_depth"] = 6.0  # Characteristic deep percolation depth (m)

    # ---------------------------------------------------------------------
    # Other constants
    # ---------------------------------------------------------------------
    C["yeardays"] = DAYS_PER_YEAR
    C["dayseconds"] = SECONDS_PER_DAY

    return C


def init_grid(grid: GridDict, config: GridConfig, comm):
    """
    Initializes the GridDict based on the given GridConfig.

    * Depending on provided grid file in GridConfig parses the grid and stores it in GridDict.
    * Adds elevation to the grid if a DEM file is provided in GridConfig.
    * Calculates grid slopes and aspects for shading when grid type is MATLAB.
    * Computes the mean latitude of the whole domain. Collective over comm.

    Parameters:
        grid (GridDict): Dictionary to store grid-related parameters.
        config (GridConfig): Grid configuration object containing settings for grid initialization.
        comm: EBFM's MPI communicator, whose ranks hold the columns of the domain.
    """
    grid["is_parallel_run"] = comm.size > 1
    grid["is_partitioned"] = config.is_partitioned
    grid["is_unstructured"] = config.is_unstructured
    grid["has_shading"] = config.use_shading

    # Read grid from Elmer, elevations from BedMachine
    if config.dem_file and (config.mesh_file != config.dem_file):
        grid_input_type_supporting_dem = [GridInputType.CUSTOM, GridInputType.ELMERXIOS]
        assert (
            config.grid_type in grid_input_type_supporting_dem
        ), f"Additional DEM file can only be specified for {grid_input_type_supporting_dem}."
        mesh = _read_elmer_mesh(config)
        mesh.compute_geometry()

        grid["column_id"] = mesh.cell_ids
        _set_cell_center_coordinates(grid, mesh)

        logger.debug("Reading DEM from file and interpolating to grid...")
        if config.grid_type is GridInputType.CUSTOM:
            logger.debug("... for grid type CUSTOM.")
            mesh.z_cells = read_dem(config.dem_file, mesh.x_cells, mesh.y_cells)
            grid["z"] = mesh.z_cells
        if config.grid_type is GridInputType.ELMERXIOS:
            logger.debug("... for grid type ELMERXIOS.")
            mesh.z_cells, h_cells = read_dem_xios(config.dem_file, mesh)
            grid["z"] = mesh.z_cells
            grid["mask"] = glacier_mask(h_cells)

        if "mask" not in grid:
            grid["mask"] = np.ones_like(grid["x"], dtype=bool)  # treats every grid cell as glacier

        grid["slope_x"] = np.zeros_like(grid["x"])  # test values!
        grid["slope_y"] = np.zeros_like(grid["x"])  # test values!
        grid["slope_beta"] = np.zeros_like(grid["x"])  # test values!
        grid["slope_gamma"] = np.zeros_like(grid["x"])  # test values!
        grid["mesh"] = mesh

        # TODO later add slope
        # dzdx, dzdy = mesh.dzdy, mesh.dzdy
    elif config.grid_type is GridInputType.ELMER:  # Read grid and elevations from Elmer
        mesh = _read_elmer_mesh(config)
        mesh.compute_geometry()

        # assuming mesh.nodes contains DEM data in the z component
        # see README.md for the required preprocessing steps.
        grid["column_id"] = mesh.cell_ids
        _set_cell_center_coordinates(grid, mesh)
        mesh.z_cells = mesh.z_vertices[mesh.cell_to_vertex].mean(axis=1)
        grid["z"] = mesh.z_cells
        grid["slope_x"], grid["slope_y"] = mesh.vertex_surface_gradient()
        grid["slope_beta"] = np.arctan(np.hypot(grid["slope_x"], grid["slope_y"]))
        grid["slope_gamma"] = slope_azimuth(grid["slope_x"], grid["slope_y"])
        grid["mask"] = np.ones_like(grid["x"], dtype=bool)  # treats every grid cell as glacier
        grid["mesh"] = mesh
    elif config.grid_type in (GridInputType.MATLAB, GridInputType.NETCDF):  # Read grid and elevations from a file
        # ---------------------------------------------------------------------
        # Read and process grid information
        # ---------------------------------------------------------------------
        # Read grid data
        if config.grid_type is GridInputType.MATLAB:
            fields = read_MATLAB_fields(config.mesh_file)
            grid["x_2D"], grid["y_2D"], grid["z_2D"] = fields["x"], fields["y"], fields["z"]
            mask_2D = fields["mask"] == 1

            # Calculate latitude & longitude fields (from the original UTM coordinates)
            utm_to_latlon = Transformer.from_crs(f"EPSG:{32600 + config.utmzone}", "EPSG:4326", always_xy=True)
            x_coords = grid["x_2D"].ravel()
            y_coords = grid["y_2D"].ravel()
            lon, lat = utm_to_latlon.transform(x_coords, y_coords)

            # Reshape to 2D arrays matching the input's shape
            grid["lon_2D"] = lon.reshape(grid["x_2D"].shape)
            grid["lat_2D"] = lat.reshape(grid["y_2D"].shape)

        else:
            input_data = read_NETCDF_grid(config.mesh_file, config.fill_missing_elevation)

            grid["x_2D"] = input_data["x"]
            grid["y_2D"] = input_data["y"]
            grid["z_2D"] = input_data["z"]
            mask_2D = input_data["mask"] == 1
            grid["lon_2D"] = input_data["lon"]
            grid["lat_2D"] = input_data["lat"]

        # Columns as flat indices into the 2-D fields. A partition of the grid has the 2-D fields of the whole grid,
        # with only its own cells active.
        ind = np.flatnonzero(mask_2D)
        grid["ind"] = (ind,)
        grid["column_id"] = ind

        # Store 1-D (vectorized) grid information
        grid["mask"] = mask_2D.flat[ind]
        grid["x"] = grid["x_2D"].flat[ind]
        grid["y"] = grid["y_2D"].flat[ind]
        grid["z"] = grid["z_2D"].flat[ind]

        # ---------------------------------------------------------------------
        # Grid slope and aspect
        # ---------------------------------------------------------------------
        # Calculate slope and aspect
        # NOTE: Assumes x varies only along columns and y only along rows (true for the MATLAB grid). NetCDF grids
        # are reprojected to UTM zone 24N (see read_NETCDF_grid) and are not aligned with x and y, so slope and
        # aspect are only approximate for them.
        gradN, gradE = np.gradient(grid["z_2D"], grid["y_2D"][:, 0], grid["x_2D"][0, :])
        slope_rad = np.arctan(np.sqrt(gradN**2 + gradE**2))
        slope_deg = np.degrees(slope_rad)
        aspect = np.arctan2(-gradE, -gradN) * (180 / np.pi)
        aspect[aspect < 0] = 360 + aspect[aspect < 0]
        grid["slope"] = np.tan(np.radians(slope_deg))
        grid["slope_x"] = gradE
        grid["slope_y"] = gradN
        grid["aspect"] = aspect
        grid["slope_2D"] = grid["slope"]
        grid["slope_beta_2D"] = np.arctan(grid["slope"])

        # Convert 2-D fields to 1-D vectors
        grid["slope"] = grid["slope"].flat[ind]
        grid["slope_x"] = grid["slope_x"].flat[ind]
        grid["slope_y"] = grid["slope_y"].flat[ind]
        grid["aspect"] = grid["aspect"].flat[ind]
        grid["lat"] = grid["lat_2D"].flat[ind]
        grid["lon"] = grid["lon_2D"].flat[ind]

        # four individual asserts to avoid overhead when turning on optimization
        assert np.isfinite(grid["slope"]).all(), (
            f"{int((~np.isfinite(grid['slope'])).sum())} of {grid['slope'].size} active grid cells have a "
            "non-finite `slope`. Most likely the DEM has missing elevations adjacent to active cells, "
            "which `np.gradient` spreads one cell into the mask. For --netcdf-mesh, --fill-missing-elevation sets "
            "missing elevations to 0 m."
        )
        assert np.isfinite(grid["slope_x"]).all(), (
            f"{int((~np.isfinite(grid['slope_x'])).sum())} of {grid['slope_x'].size} active grid cells have a "
            "non-finite `slope_x`. Most likely the DEM has missing elevations adjacent to active cells, "
            "which `np.gradient` spreads one cell into the mask."
        )
        assert np.isfinite(grid["slope_y"]).all(), (
            f"{int((~np.isfinite(grid['slope_y'])).sum())} of {grid['slope_y'].size} active grid cells have a "
            "non-finite `slope_y`. Most likely the DEM has missing elevations adjacent to active cells, "
            "which `np.gradient` spreads one cell into the mask."
        )
        assert np.isfinite(grid["aspect"]).all(), (
            f"{int((~np.isfinite(grid['aspect'])).sum())} of {grid['aspect'].size} active grid cells have a "
            "non-finite `aspect`. Most likely the DEM has missing elevations adjacent to active cells, "
            "which `np.gradient` spreads one cell into the mask."
        )

        # Calculate slope_beta and slope_gamma (defining the tilt and orientation of a sloping surface)
        grid["slope_beta"] = np.arctan(grid["slope"])
        grid["slope_gamma"] = slope_azimuth(grid["slope_x"], grid["slope_y"])

        # -----------------------------------------------------------------------------------------------------
        # Pre-compute maximum grid elevation angle for various azimuth angles (needed for shading calculation)
        # NOTE: Only works for grids with E-W and N-S aligned grid cells (e.g. MATLAB grid) and not for
        # unstructured grids (e.g. Elmer mesh) or grids with rotated grid cells (e.g. NetCDF Greenland grid).
        # -----------------------------------------------------------------------------------------------------
        # Skip the (expensive) look-up table when shading is disabled.
        if config.grid_type is GridInputType.MATLAB and grid["has_shading"]:
            _precompute_shading_matlab(grid, mask_2D)

        # TODO introduce object for MATLAB grid similar to the Mesh object for Elmer grids and store in grid["mesh"].
    else:
        raise ValueError(f"Unsupported grid input type {config.grid_type} specified in configuration.")

    # Mean latitude of the whole domain, i.e. over the columns of all MPI ranks, not only those of this rank; the same
    # on every rank. The water vapour transmissivity in LOOP_EBM_SWin depends on it.
    grid["lat_mean_whole_domain"] = domain_mean(grid["lat"], comm)

    validate_grid(grid)

    return grid


def _read_elmer_mesh(config: GridConfig) -> Mesh:
    """The Elmer mesh of this rank: its partition of a partitioned mesh, else the whole mesh."""
    if config.is_partitioned:
        return read_elmer_mesh(
            mesh_root=config.mesh_file,
            is_partitioned=True,
            partition_id=config.partition_id,
            source_crs_epsg=config.elmer_mesh_crs_epsg,
        )
    return read_elmer_mesh(mesh_root=config.mesh_file, source_crs_epsg=config.elmer_mesh_crs_epsg)


def slope_azimuth(slope_x: np.ndarray, slope_y: np.ndarray) -> np.ndarray:
    """
    Azimuth of the direction a sloping surface faces, as used for the incidence angle in LOOP_EBM_SWin.

    0 is south-facing, -pi/2 east-facing, pi/2 west-facing and +-pi north-facing. Flat cells get 0.

    Parameters:
        slope_x (np.ndarray): Surface gradient towards east (dz/dx).
        slope_y (np.ndarray): Surface gradient towards north (dz/dy).
    """
    gamma = np.arctan2(slope_x, slope_y)
    # arctan2(0, -0.0) is pi
    gamma[(slope_x == 0) & (slope_y == 0)] = 0.0
    return gamma


def _set_cell_center_coordinates(grid: GridDict, mesh: Mesh) -> None:
    """Use the cell centers of `mesh` as column locations: x/y in the mesh CRS, lat/lon in degrees (lon -180..180)."""
    grid["x"], grid["y"] = mesh.x_cells, mesh.y_cells
    grid["lat"], grid["lon"] = np.degrees(mesh.lat_cells), np.degrees(mesh.lon_cells)


def _precompute_shading_matlab(grid: GridDict, mask_2D) -> None:
    """Pre-compute the shading look-up table of a MATLAB grid.

    For every azimuth angle, walk outwards from each glacier cell until the domain edge is
    reached and record the largest grid elevation angle seen along the path. The resulting
    table `grid["maxgridangle"]` of shape (gpsum, nr_az_steps) lets the time loop decide
    whether a cell is shaded without repeating the walk. This is the expensive part of grid
    initialization, so it is only called when shading is enabled.

    @param[in,out] grid Grid dictionary, updated with `shading_method`, `nr_az_steps`,
                        `az_array` and `maxgridangle`.
    @param[in] mask_2D 2-D glacier mask, True for glacier cells.
    """
    # The walk starts from every glacier cell of the 2-D grid, not only from the columns of this rank.
    assert not grid["is_parallel_run"], "The shading look-up table cannot be computed in a run on several MPI ranks."

    logger.warning("Using EBFM's internal shading method. Should only be used on regular grids!")

    grid["shading_method"] = ShadingMethod.LUT  # shading based on look-up table (lut)
    grid["nr_az_steps"] = 24  # number of azimuth angles (e.g. 24 = 1 per hour)

    # azimuth angles in radians from -pi to +pi with nr_az_steps number of steps
    grid["az_array"] = np.arange(-np.pi, np.pi, 2 * np.pi / grid["nr_az_steps"])[::-1]

    xl, yl = grid["x_2D"].shape
    dx = grid["x_2D"][0][1] - grid["x_2D"][0][0]  # grid spacing

    # loop over the azimuth angles to determine gridded maximum grid angles per angle
    gpsum = number_of_columns(grid)
    grid["maxgridangle"] = np.full((gpsum, grid["nr_az_steps"]), np.nan)
    for n in range(grid["nr_az_steps"]):
        az = np.full(gpsum, grid["az_array"][n], dtype=float)

        # calculate step sizes (ddx, ddy) in x- and y-directions for all azimuth angles
        ddx, ddy = calculate_step_sizes(az)

        # from every grid cell step in the direction of the azimuth until the grid end is reached
        # and detect maximum grid angle along the path
        i0, j0 = np.where(mask_2D)
        max_angle = np.full(gpsum, -np.inf, dtype=np.float64)
        count = 1
        active = np.ones(gpsum, dtype=bool)
        max_walk_distance = 5e4  # maximum walk distance in meters along the azimuth
        while active.any() and count * dx < max_walk_distance:
            j = np.round(j0 + ddx * count).astype(np.int64)  # column indices of target cells
            i = np.round(i0 + ddy * count).astype(np.int64)  # row indices of target cells

            inbound = (j >= 0) & (j < yl) & (i >= 0) & (i < xl) & active
            if not inbound.any():  # stop when all walks have reached the domain edge
                break

            grid_angle = compute_grid_angle(grid, i, j, inbound)  # calculate grid angle from start to target

            max_angle[inbound] = np.maximum(max_angle[inbound], grid_angle)  # update max grid angle if needed

            active &= (j >= 0) & (j < yl) & (i >= 0) & (i < xl)  # continue walk until domain edge is reached

            count += 1

        # fill lookup table with maximum grid angles for all cells (dim 1) and azimuth angle (dim 2)
        grid["maxgridangle"][:, n] = max_angle
    assert not np.isnan(grid["maxgridangle"]).any(), "maxgridangle: some entries were never set"


def compute_grid_angle(grid: GridDict, i, j, inbound) -> float:
    """
    Calculate the grid angle between a starting cell (x,y,z) and a target cell (x_2D, y_2D and z_2D at [iv, jv])
    """

    iv = i[inbound]
    jv = j[inbound]

    dx = grid["x_2D"][iv, jv] - grid["x"][inbound]
    dy = grid["y_2D"][iv, jv] - grid["y"][inbound]
    distance = np.hypot(dx, dy)

    dz = grid["z_2D"][iv, jv] - grid["z"][inbound]
    return np.arctan(dz / distance)


def calculate_step_sizes(az):
    """
    Calculates horizontal step sizes from grid cell to Sun, used for calculating maximum grid elevation

    Note: ddx<0 is westward, ddx>0 is eastward, ddy<0 is northward, ddy>0 is southward
    """

    ddx = np.empty_like(az, dtype=float)
    ddy = np.empty_like(az, dtype=float)

    is_walk_to_W = (az <= -0.25 * np.pi) & (az > -0.75 * np.pi)
    ddx[is_walk_to_W] = -1.0
    ddy[is_walk_to_W] = -np.tan(0.5 * np.pi + az[is_walk_to_W])

    is_walk_to_N = (az <= 0.25 * np.pi) & (az > -0.25 * np.pi)
    ddx[is_walk_to_N] = np.tan(az[is_walk_to_N])
    ddy[is_walk_to_N] = -1.0

    is_walk_to_E = (az <= 0.75 * np.pi) & (az > 0.25 * np.pi)
    ddx[is_walk_to_E] = 1.0
    ddy[is_walk_to_E] = -np.tan(0.5 * np.pi - az[is_walk_to_E])

    is_walk_to_S = (az > 0.75 * np.pi) | (az <= -0.75 * np.pi)
    ddx[is_walk_to_S] = np.tan(np.pi - az[is_walk_to_S])
    ddy[is_walk_to_S] = 1.0

    return ddx, ddy


def init_initial_conditions(
    C,
    grid: GridDict,
    io,
    time,
    column: ColumnDiscretizationConfig,
    init_with_restart_file: bool,
    restore_elevation_from_restart: bool = False,
    gather: ColumnGather | None = None,
):
    """
    Sets the model's initial conditions at the start of the simulation.

    Parameters:
        C (dict): Dictionary with constants such as `Dice` and `alb_fresh`.
        grid (dict): Dictionary representing the grid.
        io (dict): Dictionary with I/O settings (e.g. bootfilein, bootfileout, homedir).
        time (dict): Dictionary with time-related parameters (e.g. ts).
        column (ColumnDiscretizationConfig): How each column is divided into layers.
        init_with_restart_file (bool): Flag indicating whether to initialize from a restart file or set manually.
        restore_elevation_from_restart (bool): Whether to resume on the surface elevation of the restart file,
            i.e. grid["z"] = OUT["surface_elevation"]. Only meaningful for coupled runs, where Elmer/Ice may
            have updated the elevation beyond the mesh/DEM value of initialization.
        gather (ColumnGather): The columns of all MPI ranks, which read the restart file together; None for the
            columns of a single rank. Collective over its communicator when reading a restart file.

    Returns:
        OUT (dict): Dictionary containing model outputs initialized with default or restart file values.
        IN (dict): Dictionary containing model inputs initialized with default values.
        OUTFILE (dict): Placeholder dictionary for output file management.

    Raises:
        ValueError: if a restart file holds an array that does not match the configured `(gpsum, nl)`.
    """

    OUT = {}  # Dictionary to hold model output variables
    IN = {}  # Dictionary to hold model input variables

    gpsum = number_of_columns(grid)
    nl = column.nl
    logger.info(f"Column discretization: {gpsum} columns of {nl} layers each.")

    ##########################################################
    # Initialize conditions from restart file or set manually
    ##########################################################
    if init_with_restart_file:
        logger.info(f"Initialize from restart file: {io['bootfilein']}...")

        if gather is None:
            gather = ColumnGather(defaultComm, grid["column_id"])
        OUT = read_restart_file(io["bootfilein"], nl, gather, grid, io.get("partition_id"))

        OUT["timelastsnow"] = num2date(
            OUT["timelastsnow_netCDF"],
            units="days since 1970-01-01 00:00:00",
            calendar="gregorian",
        )

        if restore_elevation_from_restart:
            grid["z"] = OUT["surface_elevation"]

    else:
        logger.info("Initialize from manually set conditions...")

        OUT["Tsurf"] = np.full((gpsum,), 273.15)  # Surface temperature (K)
        OUT["subT"] = np.full((gpsum, nl), 265.0)  # Vertical temperatures (K)
        OUT["subTmean"] = OUT["subT"].copy()  # Annual mean vertical layer temperature (K)
        OUT["subW"] = np.zeros((gpsum, nl))  # Vertical irreducible water content (kg)
        OUT["subS"] = np.zeros((gpsum, nl))  # Vertical slush water content (kg)
        OUT["subD"] = np.full((gpsum, nl), C["Dice"])  # Vertical densities (kg m-3)
        OUT["timelastsnow"] = np.full((gpsum,), time["ts"])  # Timestep of last snowfall (days)
        OUT["ys"] = np.full((gpsum,), 500.0)  # Annual snowfall (mm water equivalent)
        OUT["subZ"] = np.full((gpsum, nl), column.max_subZ)  # Vertical layer depths (m)
        OUT["alb_snow"] = np.full((gpsum,), C["alb_fresh"])  # Snow albedo
        OUT["snowmass"] = np.zeros((gpsum,))  # Snow mass (m water equivalent)

        if column.doubledepth:  # Sets layer thicknesses when 'double depth' is active
            mask_indices = np.where(grid["mask"])
            split = column.split - 1
            for n, split_start in enumerate(split[:-1]):
                depth_value = (2.0 ** (n + 1)) * column.max_subZ
                OUT["subZ"][mask_indices[0], split_start : split[n + 1]] = depth_value

            final_depth_value = (2.0 ** len(split)) * column.max_subZ
            OUT["subZ"][mask_indices[0], split[-1] :] = final_depth_value

    ######################################################
    # Declare non-initialized variables in `OUT`
    ######################################################
    OUT["smb_cumulative"] = np.zeros((gpsum,))  # Cumulative climatic mass balance (m w.e.)
    OUT["smb"] = np.zeros((gpsum,))  # Climatic mass balance (m w.e.)
    OUT["runoff"] = np.zeros((gpsum,))  # Runoff from the firn column (m w.e. per timestep)
    OUT["subK"] = np.full((gpsum, nl), np.nan)  # Vertical conductivity (m2 s-1)
    OUT["subCeff"] = np.full((gpsum, nl), np.nan)  # Vertical effective heat capacity (J m-3 K)
    OUT["subWvol"] = np.zeros((gpsum, nl))  # Vertical volumetric water content (fraction)
    OUT["surfH"] = np.zeros((gpsum,))  # Surface height (m)
    OUT["Dfreshsnow"] = np.full((gpsum,), np.nan)  # Fresh snow density (kg m-3)
    OUT["tstar"] = np.full((gpsum,), np.nan)  # Albedo decay timescale (days)
    OUT["runoff_irr_deep_mean"] = np.zeros((gpsum,))  # Runoff irreducible water (m w.e.)
    OUT["albedo"] = np.full((gpsum,), C["alb_ice"])  # Albedo (fraction)

    ######################################################
    # Initialize `IN` (model input variables)
    ######################################################
    IN["T"] = np.full((gpsum,), np.nan)  # Air temperature (K)
    IN["P"] = np.full((gpsum,), np.nan)  # Precipitation (m w.e.)
    IN["snow"] = np.full((gpsum,), np.nan)  # Snow precipitation (m w.e.)
    IN["rain"] = np.full((gpsum,), np.nan)  # Rain precipitation (m w.e.)
    IN["yearsnow"] = np.full((gpsum, nl), np.nan)  # Annual snow precipitation (m w.e.)
    IN["logyearsnow"] = np.full((gpsum, nl), np.nan)  # Log annual snow precipitation (m w.e.)
    IN["C"] = np.full((gpsum,), np.nan)  # Cloud cover fraction
    IN["WS"] = np.full((gpsum,), np.nan)  # Wind speed (m s-1)
    IN["RH"] = np.full((gpsum,), np.nan)  # Relative humidity (fraction)
    IN["q"] = np.full((gpsum,), np.nan)  # Specific humidity (g kg-1)
    IN["VP"] = np.full((gpsum,), np.nan)  # Vapor pressure (Pa)
    IN["Dair"] = np.full((gpsum,), np.nan)  # Air density (kg m-3)
    IN["Pres"] = np.full((gpsum,), np.nan)  # Air pressure (Pa)
    IN["SWin"] = np.full((gpsum,), np.nan)  # Incoming SW radiation (W m-2)
    IN["LWin"] = np.full((gpsum,), np.nan)  # Incoming LW radiation (W m-2)

    OUTFILE = {}  # Placeholder for output to be saved to files

    return OUT, IN, OUTFILE


# Example usage: Initialize constants and print
if __name__ == "__main__":
    constants = init_constants()

    # Print constants to verify
    for key, value in constants.items():
        print(f"{key}: {value}")
