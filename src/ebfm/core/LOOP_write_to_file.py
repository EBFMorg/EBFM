# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset, date2num

from .LOOP_general_functions import is_first_time_step, is_output_time_step, is_final_time_step
from .comm.distribution import ColumnDistribution
from .comm.redistribute import ContiguousRedistribution
from .restart import has_parallel_netcdf

_FILL_VALUE = -9999.0

# Per-cell fields of an unstructured grid in the output file
_CELL_FIELDS = ("x", "y", "z", "lon", "lat")
# Per-vertex fields of the mesh of an unstructured grid in the output file
_VERTEX_FIELDS = ("x_vertices", "y_vertices", "z_vertices", "lon_vertices", "lat_vertices")


def _gather_grid(distribution: ColumnDistribution, grid):
    """
    Grid of the columns of all ranks, on the root rank, as far as the output file needs it.

    Collective over distribution.comm. The cells of an unstructured grid are ordered by column id, the vertices of its
    mesh by vertex id, each vertex once, as in the grid of a run on a single rank.

    @returns the grid on the root rank, None on all other ranks
    """
    if not distribution.is_parallel:
        return grid

    gather = distribution.column_gather
    if not grid["is_unstructured"]:
        # Every rank holds the full 2-D fields. The column ids of a structured grid are the flat indices of the
        # columns in them, so the sorted ids of all ranks are the positions of all columns.
        return {**grid, "ind": gather.column_ids} if gather.is_root else None

    cells = {name: gather.gather(np.asarray(grid[name])) for name in _CELL_FIELDS}
    mesh = grid.get("mesh")
    if mesh is not None:
        # The partitions share the vertices on their borders
        vertex_ids = gather.gather_unordered(np.asarray(mesh.vertex_ids))
        vertices = {name: gather.gather_unordered(np.asarray(getattr(mesh, name))) for name in _VERTEX_FIELDS}
        cell_vertex_ids = gather.gather(np.asarray(mesh.vertex_ids)[mesh.cell_to_vertex])
    if not gather.is_root:
        return None

    output_grid = {**grid, **cells}
    if mesh is not None:
        unique_vertex_ids, first_occurrence = np.unique(vertex_ids, return_index=True)
        output_grid["mesh"] = SimpleNamespace(
            **{name: values[first_occurrence] for name, values in vertices.items()},
            cell_to_vertex=np.searchsorted(unique_vertex_ids, cell_vertex_ids),
        )
    return output_grid


class _ParallelBlock:
    """
    The block of the output file that this rank writes when all ranks write the file together, and the
    redistribution that moves the columns there: a block of cells of an unstructured grid, ordered by column id, or a
    block of rows of the 2-D fields of a structured grid.

    netCDF4 skips writes of nothing, but the writes to a compressed variable are collective, so every rank must write
    something every time: every rank's block holds at least one cell.
    """

    def __init__(self, distribution: ColumnDistribution, grid):
        """
        Collective over distribution.comm.
        """
        comm = distribution.comm
        self.is_unstructured = grid["is_unstructured"]
        if self.is_unstructured:
            self.redistribution = distribution.redistribution or ContiguousRedistribution(
                comm, distribution.local_column_ids, distribution.global_columns
            )
            self.size = len(self.redistribution.column_ids)
        else:
            # The rows of the 2-D fields, in equally many per rank, and the flat indices of their cells as ranges of
            # column ids
            self.shape_2D = grid["x_2D"].shape
            n_rows, n_x = self.shape_2D
            first_rows = np.arange(comm.size + 1, dtype=np.int64) * n_rows // comm.size
            self.rows = slice(first_rows[comm.rank], first_rows[comm.rank + 1])
            self.redistribution = ContiguousRedistribution(
                comm, distribution.local_column_ids, distribution.global_columns, first_ids=first_rows[1:-1] * n_x
            )
            self.size = (self.rows.stop - self.rows.start) * n_x

    def write(self, nc_var, time_index: int, local):
        """
        Write a record of an output variable, collectively over all ranks.

        @param[in] local the variable at this rank's columns, in the order of its column ids
        """
        chunk = self.redistribution.compute2contiguous(local)
        if self.is_unstructured:
            nc_var[time_index, self.redistribution.rows, ...] = chunk
            return

        n_x = self.shape_2D[1]
        block = np.full(((self.rows.stop - self.rows.start) * n_x, *chunk.shape[1:]), _FILL_VALUE)
        block[self.redistribution.column_ids - self.rows.start * n_x] = chunk
        nc_var[time_index, self.rows, ...] = block.reshape(self.rows.stop - self.rows.start, n_x, *chunk.shape[1:])


def _parallel_block(distribution: ColumnDistribution, grid) -> _ParallelBlock | None:
    """
    The block of the output file this rank writes if all ranks write it together, None if rank 0 writes it alone.

    Collective over distribution.comm. The ranks write together on several ranks if netCDF4 has parallel support and
    the file has at least as many cells (unstructured grid) or rows (structured grid) as there are ranks.
    """
    if not distribution.is_parallel or not has_parallel_netcdf():
        return None

    from mpi4py import MPI

    block = _ParallelBlock(distribution, grid)
    every_block_has_cells = distribution.comm.allreduce(block.size > 0, op=MPI.LAND)
    return block if every_block_has_cells else None


def _write_unstructured_grid(nc_file, grid):
    """Write unstructured mesh coordinates and topology to an open NetCDF file."""
    n_cells = grid["x"].shape[0]

    nc_file.createDimension("cell", n_cells)

    x = nc_file.createVariable("x", np.float64, ("cell",))
    y = nc_file.createVariable("y", np.float64, ("cell",))
    z = nc_file.createVariable("z", np.float64, ("cell",))
    lon = nc_file.createVariable("lon", np.float64, ("cell",))
    lat = nc_file.createVariable("lat", np.float64, ("cell",))

    x[:] = grid["x"]
    y[:] = grid["y"]
    z[:] = grid["z"]
    lon[:] = grid["lon"]
    lat[:] = grid["lat"]

    x.units = "m"
    y.units = "m"
    z.units = "m"
    lon.units = "degrees_east"
    lat.units = "degrees_north"

    x.description = "Cell-center x coordinate"
    y.description = "Cell-center y coordinate"
    z.description = "Cell-center surface elevation"
    lon.description = "Cell-center longitude"
    lat.description = "Cell-center latitude"

    mesh = grid.get("mesh")
    if mesh is None:
        return

    n_vertices = mesh.x_vertices.shape[0]
    vertices_per_cell = mesh.cell_to_vertex.shape[1]

    nc_file.createDimension("vertex", n_vertices)
    nc_file.createDimension("nv", vertices_per_cell)

    vx = nc_file.createVariable("x_vertex", np.float64, ("vertex",))
    vy = nc_file.createVariable("y_vertex", np.float64, ("vertex",))
    vz = nc_file.createVariable("z_vertex", np.float64, ("vertex",))
    vlon = nc_file.createVariable("lon_vertex", np.float64, ("vertex",))
    vlat = nc_file.createVariable("lat_vertex", np.float64, ("vertex",))
    cell_vertices = nc_file.createVariable("cell_vertices", np.int32, ("cell", "nv"))

    vx[:] = mesh.x_vertices
    vy[:] = mesh.y_vertices
    vz[:] = mesh.z_vertices
    vlon[:] = np.degrees(mesh.lon_vertices)
    vlat[:] = np.degrees(mesh.lat_vertices)
    cell_vertices[:, :] = mesh.cell_to_vertex.astype(np.int32)

    vx.units = "m"
    vy.units = "m"
    vz.units = "m"
    vlon.units = "degrees_east"
    vlat.units = "degrees_north"

    cell_vertices.description = "Zero-based local vertex indices for each unstructured cell"


def _write_structured_grid(nc_file, grid):
    """Write structured grid dimensions and coordinates to an open NetCDF file."""
    nc_file.createDimension("y", grid["x_2D"].shape[0])
    nc_file.createDimension("x", grid["x_2D"].shape[1])

    x = nc_file.createVariable("x", np.float64, ("y", "x"))
    y = nc_file.createVariable("y", np.float64, ("y", "x"))

    x[:, :] = grid["x_2D"]
    y[:, :] = grid["y_2D"]

    x.units = "m"
    y.units = "m"

    x.description = "Structured grid x coordinate"
    y.description = "Structured grid y coordinate"

    if "z_2D" in grid:
        z = nc_file.createVariable("z", np.float64, ("y", "x"))
        z[:, :] = grid["z_2D"]
        z.units = "m"
        z.description = "Structured grid surface elevation"

    if "lon_2D" in grid and "lat_2D" in grid:
        lon = nc_file.createVariable("lon", np.float64, ("y", "x"))
        lat = nc_file.createVariable("lat", np.float64, ("y", "x"))
        lon[:, :] = grid["lon_2D"]
        lat[:, :] = grid["lat_2D"]
        lon.units = "degrees_east"
        lat.units = "degrees_north"
        lon.description = "Structured grid longitude"
        lat.description = "Structured grid latitude"


def _output_dimensions(varname, grid, column):
    """Return NetCDF dimensions/chunking for a model output variable."""
    if grid["is_unstructured"]:
        if varname.startswith("sub"):
            return ("time", "cell", "nl"), (1, grid["x"].shape[0], column.nl)
        return ("time", "cell"), (1, grid["x"].shape[0])

    if varname.startswith("sub"):
        return ("time", "y", "x", "nl"), (1, grid["x_2D"].shape[0], grid["x_2D"].shape[1], column.nl)
    return ("time", "y", "x"), (1, grid["x_2D"].shape[0], grid["x_2D"].shape[1])


def _write_output_variable(nc_file, varname, var_1D, time_index, grid, column):
    """Write one model output variable to an open NetCDF file."""
    if grid["is_unstructured"]:
        if varname.startswith("sub"):
            nc_file[varname][time_index, :, :] = var_1D
        else:
            nc_file[varname][time_index, :] = var_1D
        return

    if varname.startswith("sub"):
        var_3D = np.full((grid["x_2D"].size, column.nl), _FILL_VALUE)
        var_3D[grid["ind"], :] = var_1D
        var_4D = var_3D.reshape(-1, column.nl).reshape(*grid["x_2D"].shape, column.nl)
        nc_file[varname][time_index, :, :, :] = var_4D
    else:
        var_2D = np.full(grid["x_2D"].shape, _FILL_VALUE)
        var_2D.flat[grid["ind"]] = var_1D
        nc_file[varname][time_index, :, :] = var_2D


def main(OUTFILE, io, OUT, grid, t, time, column, distribution: ColumnDistribution):
    """
    Accumulate the output variables of this time step and write them to a NetCDF file every io["freqout"] steps.

    Structured grids are written on dimensions (time, y, x). Unstructured grids are written on dimensions
    (time, cell), with optional mesh topology if grid["mesh"] is available.

    Collective over distribution.comm: each rank accumulates its own columns, and the file holds the columns of all
    ranks, as the file of a run on a single rank. With a netCDF library with parallel support, the ranks move their
    columns to blocks of the file and write them together. Otherwise, rank 0 gathers the columns of all ranks and
    writes them.
    """
    # Specify variables to be written
    if is_first_time_step(t):
        OUTFILE["varsout"] = [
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
        if "ebm_diagnostics" in OUT:
            # Coupled to ICON-Land: Tsurf/melt are taken from ICON-Land, EBFM's own energy
            # balance is kept as a diagnostic
            OUTFILE["varsout"] += [
                ["ebm_Tsurf", "K", "mean", "Surface temperature of EBFM's own energy balance"],
                ["ebm_melt", "m w.e.", "sum", "Melt of EBFM's own energy balance"],
                ["ebm_Emelt", "W m^-2", "mean", "Melt energy of EBFM's own energy balance"],
            ]

    # Update OUTFILE.TEMP with variables to be stored
    for entry in OUTFILE["varsout"]:
        varname, var_type = entry[0], entry[2]
        if varname == "shade":
            # "shade" is written as a fraction but sourced from the boolean OUT["is_shaded"]
            source = OUT["is_shaded"]
        elif varname.startswith("ebm_"):
            # EBFM's own energy balance, kept as a diagnostic under OUT["ebm_diagnostics"]
            source = OUT["ebm_diagnostics"][varname.removeprefix("ebm_")]
        else:
            source = OUT[varname]
        temp_long = np.float64(source)

        # Initialize TEMP storage
        if t % io["freqout"] == 0:
            OUTFILE.setdefault("TEMP", {})
            OUTFILE["TEMP"][varname] = np.zeros_like(temp_long)

        # Handle type: sample, mean, or sum
        if var_type == "sample":
            if (t + 1 + io["freqout"] // 2) % io["freqout"] == 0:  # TODO: correct?
                OUTFILE["TEMP"][varname] = temp_long
        elif var_type == "mean":
            OUTFILE["TEMP"][varname] += temp_long / io["freqout"]
        elif var_type == "sum":
            OUTFILE["TEMP"][varname] += temp_long

    # Epoch for time variable
    time_units = "days since 1970-01-01 00:00:00"
    time_calendar = "gregorian"

    # The root rank defines the file from the grid of all ranks
    if is_first_time_step(t):
        io["output_grid"] = _gather_grid(distribution, grid)
        io["output_block"] = _parallel_block(distribution, grid)

    # Initialize NetCDF file at the first time step
    if is_first_time_step(t) and distribution.is_root:
        os.makedirs(Path(io["outfile"]).parent, exist_ok=True)

        # Create NetCDF file
        io["nc_file"] = Dataset(io["outfile"], "w", format="NETCDF4")
        io["nc_file"].createDimension("time", None)  # Unlimited time dimension

        if io["output_grid"]["is_unstructured"]:
            _write_unstructured_grid(io["nc_file"], io["output_grid"])
        else:
            _write_structured_grid(io["nc_file"], io["output_grid"])

        io["nc_file"].createDimension("nl", column.nl)  # Vertical layers for `sub` variables

        # Define standard output variables
        for entry in OUTFILE["varsout"]:
            varname = entry[0]
            var_units = entry[1]
            var_desc = entry[3]

            dimensions, chunksizes = _output_dimensions(varname, io["output_grid"], column)

            nc_var = io["nc_file"].createVariable(
                varname=varname,
                datatype=np.float32,
                dimensions=dimensions,
                zlib=True,
                complevel=4,
                fill_value=_FILL_VALUE,
                chunksizes=chunksizes,
            )

            # Assign metadata
            nc_var.units = var_units
            nc_var.description = var_desc

        # Define a time variable to track simulation steps
        nc_time = io["nc_file"].createVariable("time", np.float64, ("time",), zlib=True, fill_value=_FILL_VALUE)
        nc_time.units = time_units
        nc_time.calendar = time_calendar
        nc_time.description = "Time at which data is recorded, in days since 1970-01-01 00:00:00"

    # All ranks reopen the file that the root rank defined, to write their blocks of it together
    if is_first_time_step(t) and io["output_block"] is not None:
        from mpi4py import MPI

        comm = distribution.comm
        if distribution.is_root:
            io["nc_file"].close()
        comm.Barrier()
        io["nc_file"] = Dataset(io["outfile"], "a", parallel=True, comm=comm, info=MPI.Info())
        for entry in OUTFILE["varsout"]:
            io["nc_file"][entry[0]].set_collective(True)
        io["nc_file"]["time"].set_collective(True)

    # Write data to NetCDF at the specified frequency (e.g., for average/summed values)
    if is_output_time_step(t, io):  # TODO: correct?
        time_index = t // io["freqout"]  # Determine the time slice index

        # Calculate time in "days since 1970-01-01"
        time_days_since_1970 = date2num(time["TCUR"], units=time_units, calendar=time_calendar)

        block = io["output_block"]
        if block is not None:
            # Every rank writes the time and its block of each variable, collectively
            io["nc_file"]["time"][time_index] = time_days_since_1970
            for entry in OUTFILE["varsout"]:
                varname = entry[0]
                block.write(io["nc_file"][varname], time_index, OUTFILE["TEMP"][varname])
        else:
            if distribution.is_root:
                io["nc_file"]["time"][time_index] = time_days_since_1970

            # Write variables to NetCDF, gathering one variable at a time to limit the memory needed on the root rank
            for entry in OUTFILE["varsout"]:
                varname = entry[0]
                var_1D = distribution.column_gather.gather(OUTFILE["TEMP"][varname])
                if distribution.is_root:
                    _write_output_variable(io["nc_file"], varname, var_1D, time_index, io["output_grid"], column)

    # Close the NetCDF file at the final time step
    if is_final_time_step(t, time) and (distribution.is_root or io["output_block"] is not None):
        io["nc_file"].close()

    return io, OUTFILE
