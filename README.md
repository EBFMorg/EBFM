<!--
SPDX-FileCopyrightText: 2025 EBFM Authors

SPDX-License-Identifier: BSD-3-Clause
-->

# Energy balance and firn model (EBFM)

[![PyPI version](https://img.shields.io/pypi/v/ebfm)](https://pypi.org/p/ebfm/) ![License](https://img.shields.io/pypi/l/ebfm)

This repository provides a Python implementation of an energy balance and firn model (EBFM).

Using YAC, this model can be coupled to other models.

## Basic installation

### Create virtual environment

You can use an arbitrary location to create your virtual environment.
A common choice is `.venv`. In the following, we will use `$VENV` as a placeholder and the path to the virtual environment `.venv` should be set as follows:

```sh
export VENV=/path/to/your/environment/.venv
```

If you do not already have a virtual environment, you can create one using the following commands, which will additionally install the necessary dependencies specified in `pyproject.toml`:

```sh
python3 -m venv $VENV
source $VENV/bin/activate
```

Check if your virtual environment is activated. You should see the name within parentheses just before your command prompt, in this case it should say `(.venv)`.

If you want to know more about virtual environments, please refer to the [Python documentation](https://docs.python.org/3/library/venv.html). \
If you intend to develop EBFM, please take a look at the [developer notes](https://github.com/wardvp/EBFM/edit/matthias-ibach-patch-1/README.md?pr=%2Fwardvp%2FEBFM%2Fpull%2F23#developer-notes) further down in the `README`.

### Install EBFM

You can then install EBFM directly into you virtual environment by running the following command:

```sh
pip3 install EBFM
```

This will install the basic version of EBFM without coupling.

### Checking your installation

Please check your installation by running `ebfm --help` to print the help message and `ebfm --version` to print the installed version.

## Installation with coupling features

Before installing EBFM with coupling features, you must install YAC with the Python bindings. Similar to the instructions above, we will use a virtual environment to install all required dependencies.
During YAC’s configuration step, set the installation prefix to your virtual environment and enable Python bindings (`--prefix=$VENV` `--enable-python-bindings`).
Make sure to do this *after* creating your virtual environment.

The procedure should look similar to below:

```sh
python3 -m venv $VENV
# configure and install YAC with --prefix=$VENV and --enable-python-bindings
source $VENV/bin/activate
pip3 install EBFM[cpl]
```

Adding `[cpl]` will make sure that additional dependencies needed for coupling, such as `yac`, are present in your virtual environment.

If you see any errors during the process, please make sure that your virtual environment is activated. If this is the case, you should see the name within parentheses just before your command prompt, in this case it should say `(.venv)`.

If during the installation of EBFM it appears that `yac` is missing, please double-check with `pip3 freeze` that the package has been installed properly. For detailed instructions on how to install YAC properly and guidance for troubleshooting, see the YAC documentation on [Python bindings](https://yac.gitlab-pages.dkrz.de/YAC-dev/d7/d9e/pythonbindings.html).

## Running EBFM

### Test experiments

After installation, you are able to perform two basic uncoupled simulations, provided you cloned this repository. Every run produces an output file (e.g. `Output/output_1979-01-01T00:00:00Z.nc`), which contains daily output and can be viewed with tools like Ncview. The first test runs EBFM for all glaciers in Svalbard for 1-Jan-1979 (unless `--start-time` and `--end-time` are set differently) with a synthetic randomized weather forcing:

```sh
ebfm --matlab-mesh examples/dem_and_mask.mat
```

Another test applies EBFM to the Greenland Ice Sheet and forces it with Copernicus CARRA2 meteorological data for the month May 1990 on a 10-km resolution grid:

```sh
ebfm --netcdf-mesh examples/Greenland_CARRA2/grid.nc --fill-missing-elevation --forcing-dir examples/Greenland_CARRA2/forcing --start-time 1990-05-01T00:00:00 --end-time 1990-06-01T00:00:00
```

Two more tests can be done, simulating the Greenland Ice Sheet for a full year (1990) at spatial resolutions of 2.5 km or 10 km. The faster 10-km resolution test requires this [package](https://drive.google.com/file/d/1bZUKxQ7QgQjwwPA8jTHqlJ-mXhwsU_OP/view?usp=sharing), whereas the computationally more expensive high-resolution 2.5-km resolution test requires this downloadable [package](https://drive.google.com/file/d/1fTFMt0QzGTrQFfzOmBC4xk1OonFsH9ZQ/view?usp=sharing). The zip-files need to be extracted so that the `.nc` files are in the `/examples/` folder prior to running the model with the following commands:

```sh
ebfm --netcdf-mesh examples/Greenland_CARRA2/grid.nc --fill-missing-elevation --forcing-dir examples/Greenland_CARRA2/forcing --start-time 1990-01-01T00:00:00 --end-time 1991-01-01T00:00:00
```

for the 10-km resolution experiment, and as:

```sh
ebfm --netcdf-mesh examples/Greenland_CARRA2/grid_fine.nc --fill-missing-elevation --forcing-dir examples/Greenland_CARRA2/forcing_fine --start-time 1990-01-01T00:00:00 --end-time 1991-01-01T00:00:00
```

for the 2.5-km resolution experiment.

Please note that runs become significantly faster (~3 times) when running with performance optimization (see also **Performance and Profiling Runs** below), e.g.:

```sh
ebfm --netcdf-mesh examples/Greenland_CARRA2/grid_fine.nc --fill-missing-elevation --forcing-dir examples/Greenland_CARRA2/forcing_fine --numba-threads 2 --start-time 1990-01-01T00:00:00 --end-time 1991-01-01T00:00:00
```

### Configuration file

`--config-file FILE` reads command line arguments from the [TOML](https://toml.io) file `FILE`. Each key is the name of an argument without the leading `--`, in the table named like the section of the argument in `ebfm --help`, e.g. `start-time` in `[time]` and `matlab-mesh` in `[mesh.matlab]`. Arguments that take a value get a string or a number; flags get `true` or `false`. Times must be strings, in quotes. Relative paths are relative to the working directory, as on the command line. The CARRA2 test for May 1990 above is also given as the configuration file `examples/Greenland_CARRA2/may_1990.toml`:

```toml
[mesh.netcdf]
netcdf-mesh = "examples/Greenland_CARRA2/grid.nc"
fill-missing-elevation = true

[forcing]
forcing-dir = "examples/Greenland_CARRA2/forcing"

[time]
start-time = "1990-05-01T00:00:00"
end-time = "1990-06-01T00:00:00"
```

```sh
ebfm --config-file examples/Greenland_CARRA2/may_1990.toml
```

Arguments can be given both in the file and on the command line. An argument on the command line overrides the same argument in the file, and a mesh option on the command line (e.g. `--elmer-mesh`) overrides any mesh option in the file (e.g. `matlab-mesh`):

```sh
ebfm --config-file examples/Greenland_CARRA2/may_1990.toml --end-time 1990-05-02T00:00:00
```

Every flag has a `--no-` form, e.g. `--no-with-gpu`, so a flag set to `true` in the file can be switched off on the command line. `help`, `version`, `config-file`, `config-file-out` and `dry-run` cannot be set in the file.

`--config-file-out FILE` writes the arguments of a run, from the command line and from `--config-file`, to the new configuration file `FILE`, so that `ebfm --config-file FILE` repeats the run, e.g. to archive the setup of a run or to move a command line to a configuration file. Only the arguments given are written; defaults are left to EBFM. With `--dry-run`, EBFM only checks the arguments, writes `--config-file-out`, and stops before reading the grid and the forcing:

```sh
ebfm --netcdf-mesh examples/Greenland_CARRA2/grid.nc --fill-missing-elevation --start-time 1990-05-01T00:00:00 --config-file-out run.toml --dry-run
ebfm --config-file run.toml
```

### Output fields

By default, EBFM writes all its output fields. `--output-fields` selects the fields to write, `--skip-output-fields` writes all fields except the given ones. Both reduce the size of the output file and cannot be combined. `ebfm --help` lists the names of the fields; the fields `ebm_*` are only available with `--couple-to-icon-land`. The time and the grid are always written:

```sh
ebfm --matlab-mesh examples/dem_and_mask.mat --output-fields smb,Tsurf,subT
ebfm --matlab-mesh examples/dem_and_mask.mat --skip-output-fields melt,subT
```

In a configuration file, the fields are an array:

```toml
[output]
skip-output-fields = ["melt", "subT"]
```

An empty selection, i.e. `output-fields = []` in a configuration file or `--output-fields None` on the command line, writes no output file.

### Mesh data

The arguments `--matlab-mesh`, `--elmer-mesh`, and `--netcdf-mesh` allow to provide different kinds of mesh data.
The arguments `--netcdf-dem-mesh` and `--netcdf-dem-mesh-unstructured` allow to add a Digital Elevation Model (DEM) for `--elmer-mesh` since it comes without elevation information.
EBFM supports the following formats:

For Elmer-based inputs, the argument `--elmer-mesh-crs-epsg` is needed to define the coordinate reference system (CRS)
of the input x/y coordinates. EBFM uses this CRS to convert coordinates to lon/lat (EPSG:4326) internally.

Important: For some larger files we are using Git LFS. Please make sure to [install Git LFS](https://git-lfs.com/).

* MATLAB Mesh: An example is given in `examples/dem_and_mask.mat`. This mesh
  file provides x-y coordinates and elevation data. Please use the argument
  `--matlab-mesh /path/to/your/mesh.mat`.

  Usage example:

  ```sh
  ebfm --matlab-mesh examples/dem_and_mask.mat
  ```

* NetCDF Mesh: A NetCDF file with `latitude`, `longitude`, elevation (`orog` or
  `orography`) and `mask` on a 2D grid. Please use the argument
  `--netcdf-mesh /path/to/your/mesh.nc`.

  Cells with missing elevation are never active. They still enter the slope of
  neighbouring active cells, so EBFM stops if an active cell borders a missing
  elevation. The option `--fill-missing-elevation` sets missing elevations to 0 m
  instead.

  Usage example:

  ```sh
  ebfm --netcdf-mesh examples/Greenland_CARRA2/grid.nc --fill-missing-elevation
  ```

* Elmer Mesh: An Elmer mesh file with x-y coordinates of mesh points and
  elevation data stored in the z-component. Please use the argument
  `--elmer-mesh /path/to/your/elmer/mesh`.

  Usage example:

  ```sh
  ebfm --elmer-mesh examples/greenland_mesh_v0_with_DEM/MESH --elmer-mesh-crs-epsg 3413
  ```

  Note: You can also use `--elmer-mesh examples/greenland_mesh_v0/MESH` here, but this will lead to a very unphysical
  setup with zero elevation in the whole domain. To generate `examples/greenland_mesh_v0_with_DEM/MESH` please refer
  to the section **Amend elevation data to 2D Elmer mesh** below.

* Elmer Mesh with Elevation data from NetCDF: The Elmer mesh file provides x-y
  coordinate. An additioal NetCDF file is given to provide elevation data for
  these x-y coordinates. Please use the arguments `--elmer-mesh /path/to/your/elmer/mesh`
  and `--netcdf-dem-mesh /path/to/your/elevation.nc`

  Usage example:

  ```sh
  ebfm --elmer-mesh examples/greenland_mesh_v0/MESH --netcdf-dem-mesh examples/BedMachineGreenland-v5_lo.nc --elmer-mesh-crs-epsg 3413
  ```

* Elmer Mesh with Elevation data from Elmer/Ice XIOS output: The Elmer mesh file
  provides x-y coordinates. A NetCDF file written by Elmer/Ice through XIOS
  provides the surface elevation `zs` and the ice thickness `h` at the mesh
  nodes. Cells with more than 1 m of ice are treated as glacier. Please use the
  arguments `--elmer-mesh /path/to/your/elmer/mesh` and
  `--netcdf-dem-mesh-unstructured /path/to/your/xios_output.nc`. See
  [`examples/README.md`](examples/README.md) for the required contents of the file.

  Usage example:

  ```sh
  ebfm --elmer-mesh examples/greenland_mesh_v0/MESH --netcdf-dem-mesh-unstructured examples/greenland_mesh_v0/xios_dem.nc --elmer-mesh-crs-epsg 3413
  ```

Note that an Elmer mesh must be provided in a directory following the structure:

```
path/to/your/elmer/MESH/
├── mesh.boundary
├── mesh.elements
├── mesh.header
└── mesh.nodes
```

On N MPI ranks, EBFM expects a partitioning of the mesh into N partitions at
`MESH/partitioning.N`, e.g. as ElmerGrid writes it, or it will raise an error.
The option `--create-partitioning` tells EBFM to create its own partitioning
there in a preprocessing step if necessary (see
[Running on several MPI ranks](#running-on-several-mpi-ranks)). A partitioned
mesh follows the structure:

```
path/to/your/elmer/MESH/
├── mesh.boundary
├── mesh.elements
├── mesh.header
├── mesh.nodes
└── partitioning.4
    ├── part.1.elements
    ├── part.1.header
    ├── part.1.nodes
    ...
    ├── part.4.elements
    ├── part.4.header
    └── part.4.nodes
```

### Getting the example data

A reduced-resolution NetCDF file (`examples/BedMachineGreenland-v5_lo.nc`) is
included directly in this repository and can be used as a drop-in for quick
testing. See [`examples/README.md`](examples/README.md) for details on how it
was derived from the original dataset.

For the full-resolution dataset and the example Elmer mesh (`MESH`), refer to
the [TerraDT testcase repository](https://gitlab.dkrz.de/TerraDT/testcase).
Note that access to that repository may need to be requested and requires
access to the Levante supercomputer at DKRZ.

Once available, you can either copy or symlink the required files into the
`examples/` directory of this repository, or point EBFM to their locations
using the CLI arguments shown above.


### Using `ebfm.grid.elmer.reader` to amend elevation data to `examples/greenland_mesh_v0`

The module `ebfm.grid.elmer.reader` can be run standalone to combine an existing Elmer mesh with a DEM NetCDF file by replacing the z‑coordinates in `mesh.nodes` ahead of time. This can be useful if you want to preprocess a mesh once and reuse it for multiple EBFM runs.

Assuming the example data has been copied into the `examples/` directory as described above, you can run the following command from the repository root:

```sh
python -m ebfm.grid.elmer.reader examples/greenland_mesh_v0/MESH examples/BedMachineGreenland-v5.nc --outpath examples/greenland_mesh_v0_with_DEM/MESH --elmer-mesh-crs-epsg 3413
```

This will write the updated mesh to a new directory. The path `examples/greenland_mesh_v0_with_DEM` should not already exist. The original `examples/greenland_mesh_v0/MESH` directory is copied and left unchanged.

Alternatively, you can modify the mesh directly in place, which overwrites `mesh.nodes`:

```sh
python -m ebfm.grid.elmer.reader examples/greenland_mesh_v0/MESH examples/BedMachineGreenland-v5_lo.nc --in-place --elmer-mesh-crs-epsg 3413
```

The resulting mesh can then be used directly with EBFM similar to the example with the MATLAB file from above:

```sh
ebfm --elmer-mesh examples/greenland_mesh_v0_with_DEM/MESH --elmer-mesh-crs-epsg 3413
```

### Partitioning a grid

Two standalone modules split a grid into N partitions, each a contiguous block
of its columns. They do not overwrite an existing partitioning, and `--output`
writes it to another directory than the default.

* `python -m ebfm.grid.elmer.partitioning MESH N` writes the partitioning of the
  Elmer mesh `MESH` to `MESH/partitioning.N`, in the format of ElmerGrid:
  `part.<i>.header`, `part.<i>.nodes` and `part.<i>.elements` for i = 1 to N.
  EBFM on N ranks runs on it like on a partitioning written by ElmerGrid (see
  [Running on several MPI ranks](#running-on-several-mpi-ranks)):

  ```sh
  python -m ebfm.grid.elmer.partitioning examples/greenland_mesh_v0/MESH 4
  mpirun -n 4 ebfm --elmer-mesh examples/greenland_mesh_v0/MESH --netcdf-dem-mesh examples/BedMachineGreenland-v5_lo.nc --elmer-mesh-crs-epsg 3413
  ```

  The partitions carry no boundary or shared-node files, so Elmer/Ice cannot
  run on them.

* `python -m ebfm.grid.structured.partitioning GRID N` writes the partitioning
  of a MATLAB or NetCDF grid file `GRID.mat` or `GRID.nc` to
  `GRID.partitioning.N/part.<i>.mat` or `part.<i>.nc` next to it. Each partition
  is a copy of the grid file whose mask switches off the active cells of the
  other partitions. EBFM on N ranks runs on it with rank i reading `part.<i+1>`:

  ```sh
  python -m ebfm.grid.structured.partitioning examples/dem_and_mask.mat 4
  mpirun -n 4 ebfm --matlab-mesh examples/dem_and_mask.mat --no-shading
  ```

`--create-partitioning` runs these modules from EBFM if the partitioning does
not exist yet.

### Working with restart files

You may use restart files with EBFM. To create a restart file at the end of a run, please provide a `--restart-dir`:

```sh
ebfm --matlab-mesh examples/dem_and_mask.mat --restart-dir examples/restart
```

You can now use the `--restart-init` option to tell EBFM to use the restart file `examples/restart/restart_1979-01-02T00:00:00.nc` that you just created as a starting point:

```sh
ebfm --matlab-mesh examples/dem_and_mask.mat --restart-dir examples/restart --restart-init --start-time 1979-01-02T00:00:00 --end-time 1979-01-03T00:00:00
```

Note that it is necessary to provide a `--start-time` consistent with the given restart file.

The configuration files `examples/matlab_restart/first_day.toml` and `examples/matlab_restart/second_day.toml` set up the same two runs (see [Configuration file](#configuration-file)). The second differs from the first in its times and in `restart-init`:

```toml
[restart]
restart-dir = "Output/matlab_restart/restart"
restart-init = true
```

```sh
ebfm --config-file examples/matlab_restart/first_day.toml
ebfm --config-file examples/matlab_restart/second_day.toml
```

The legs of a run split into restarts reuse the mesh/DEM of the first leg.
If the surface elevation or the glacier mask changed during a leg, as they do in a run coupled to Elmer/Ice, the mesh/DEM no longer matches the restart file.
A restart then stops with an error unless `--restart-init-geometry` chooses which of the two it continues on.
Pass `--restart-init-geometry restart` to continue on the glacier mask and surface elevation of the restart file, e.g. in runs coupled to Elmer/Ice, or `--restart-init-geometry mesh` to continue on those of the mesh/DEM, e.g. after changing the DEM between restart legs.
`--restart-init-geometry restart` is not supported with `--matlab-mesh` and `--netcdf-mesh`: their slopes, shading and output elevation come from the 2-D elevation field of the grid file, which restart files do not contain.

Restart files carry their format version in the global attribute `restart_format_version`.
EBFM only resumes from restart files of the format version it writes.
Restart files without the attribute were written by EBFM v0.9.0 or earlier and count as format version 1.
Restart files of format version 1 do not work with EBFM v0.10.0 or later.

A restart file holds the columns of the whole grid, ordered by their ids, which it stores in the variable `column_id`: the element ids of an Elmer mesh, or the flat indices of the grid cells of a MATLAB or NetCDF mesh.
EBFM matches the rows of the file to the columns of its grid by these ids and stops with an error if a column of the grid is missing from the file.

### Running on several MPI ranks

EBFM runs on several MPI ranks (requires `pip install 'ebfm[mpi]'`):

```sh
mpirun -np 4 ebfm --matlab-mesh examples/dem_and_mask.mat --create-partitioning --no-shading
```

* On N ranks, EBFM reads the grid from its partitioning into N partitions, one
  per rank: `MESH/partitioning.N` of an Elmer mesh `MESH` (see above), and
  `GRID.partitioning.N` next to a MATLAB or NetCDF grid file `GRID.mat` or
  `GRID.nc`. `--create-partitioning` creates it if it does not exist, by
  splitting the grid into N contiguous blocks of columns.
* The ranks write one output file and one restart file of the whole grid,
  the same as a run on a single rank, see
  [Output and restart files on several ranks](#output-and-restart-files-on-several-ranks).
* The lapse rate of potential temperature is fitted over the columns of all
  ranks, which gathers them on rank 0 every time step. EBFM warns about this at
  startup.
* Not supported on several ranks, and rejected with an error: shading and
  `--forcing-dir`.
* `--no-check-grid-distribution` skips the start-up check that every column is
  held by exactly one rank.

#### Output and restart files on several ranks

How the ranks write the output file and the restart file depends on the
netCDF4 Python package:

* With parallel support, all ranks write each file together. They first
  exchange their columns, so that each rank writes a contiguous block of the
  file: of the cells of an Elmer mesh or the columns of the restart file,
  ordered by column id, or of the rows of the (y, x) fields of a structured
  grid. The output file needs this exchange and a collective write at every
  output step.
* Without parallel support, rank 0 gathers the columns of all ranks and writes
  each file alone, one output variable at a time. Every output step and the
  end of the run wait for rank 0, and the restart file needs the memory for
  the state of all columns on rank 0. EBFM warns about this at startup.

The netCDF4 that pip installs has no parallel support. To check yours, run:

```sh
python -c "import netCDF4; print(netCDF4.__has_parallel4_support__)"
```

To build netCDF4 with parallel support, you need a netCDF-C library built
with parallel support (`nc-config --has-parallel4` prints `yes`) and mpi4py
installed (`pip install 'ebfm[mpi]'`). Set `NETCDF4_DIR` to the directory of
that netCDF-C, which holds its `include` and `lib` directories, and run:

```sh
pip install Cython setuptools
NETCDF4_DIR=/path/to/netcdf-c CC=mpicc pip install --no-build-isolation --no-binary netCDF4 --force-reinstall --no-deps netCDF4
```

`--no-build-isolation` lets the build find mpi4py. With `NETCDF4_DIR` set,
the build does not use another `nc-config` on `PATH`, e.g. that of a serial
netCDF-C. If the build picks up a serial HDF5, also set `HDF5_DIR` to the
parallel HDF5 that netCDF-C was built with.

Reading a restart file needs no parallel support: every rank reads a contiguous
chunk of the rows, and the ranks then exchange them so that each holds the rows
of its own columns.

### Performance and Profiling Runs

Multi-threaded Numba kernels (`--with-numba`), GPU offloading (`--with-gpu`), timing, output comparison and
reproducibility options are described in [docs/Performance.md](docs/Performance.md).

### Coupled simulation

The EBFM code allows coupling to other simulation codes. The following arguments
allow to configure the coupling:

```sh
ebfm ...
  --couple-to-elmer-ice
  --couple-to-icon-atmo
  --couple-to-icon-land
  --coupler-config /path/to/coupling/config.yaml
```

With `--couple-to-icon-land`, EBFM sends the ice-covered fraction of its grid cells
(`icefract`, `albedo`, `t_sub`, `ghf_cond`, `runoff`, `smb`, `snowmass`) to the ICON land model
(ICON-Land/JSBACH) and receives the surface energy balance results of its glacier tile (`t_srf`,
`melt`, `evapotrans`, averaged over the EBFM time step), which then drive the firn model instead
of EBFM's own energy balance (kept as diagnostic `ebm_*`). ICON-Land is coupled as a
separate YAC component (`icon-land`) independent of the ICON atmosphere coupling.
Note that the abbreviation `--couple-to-icon` is ambiguous and no longer accepted.

With `--couple-to-elmer-ice`, EBFM sends `T_ice`, `smb_to_elmer`, and `runoff_to_elmer` to Elmer/Ice and
receives `surface_elevation` and `ice_thickness` from it. All five fields must be declared for the Elmer component
in the coupling configuration (`--coupler-config`); the run stops at startup if `ice_thickness` is missing. The
received ice thickness updates the glacier mask. The mask controls the ice fraction sent to ICON-Land. The firn layers
do not depend on it, so a column that changes state keeps its layers, and columns that become inactive still run the
firn model.

Note that the coupling uses the Python bindings of YAC. Additionally, EBFM must
be run in a MPMD (multiple process multiple data) run.
Follow the install instructions from above and run the example command for a coupled simulation with Elmer/Ice and ICON:

```sh
mpirun -np 4 ebfm \
  --elmer-mesh $MESHES/greenland_mesh_v0/MESH --create-partitioning \
  --netcdf-dem-mesh $DATA/BedMachineGreenland-v5.nc \
  --coupler-config $CPL_CONFIG --couple-to-elmer-ice --couple-to-icon-atmo \
  : \
  -np 2 $ELMER_ROOT/src/elmer_dummy_f.x $MESHES/greenland_mesh_v0/MESH/partitioning.128 128 $CPL_CONFIG \
  : \
  -np 1 $ICON_ROOT/src/icon_dummy.x $MESHES/icon_grid_0054_R02B08_G.nc $DATA/mbe3064_atm_elmer_monmean_1979.nc $DATA/varlist_elmerfile
```

The components do not need the same partitioning of the mesh, since YAC matches
the cells by their global ids: here EBFM runs on 4 ranks on
`MESH/partitioning.4`, which it creates if needed, and the Elmer/Ice dummy on 2
ranks on the 128 partitions of `MESH/partitioning.128`, 64 per rank.

Be aware that the command above requires setting a few environment variables.
Assuming your project is structured following [this repository](https://gitlab.dkrz.de/TerraDT/ebfm_dummy),
the following settings should help getting started:

```sh
export EBFM_DUMMY_REPO=/path/to/TerraDT/ebfm_dummy
export EBFM_REPO=/path/to/this/repo

export CPL_CONFIG=$EBFM_DUMMY_REPO/config/coupling.yaml
export MESHES=$EBFM_DUMMY_REPO/mesh
export DATA=$EBFM_DUMMY_REPO/data

export EBFM_ROOT=$EBFM_REPO
export ELMER_ROOT=$EBFM_DUMMY_REPO/dummies/ELMER
export ICON_ROOT=$EBFM_DUMMY_REPO/dummies/ICON
```

Depending on the binaries that you want to use `$ELMER_ROOT` and/or `$ICON_ROOT`
may be set to point to the non-dummy versions of the codes.

## Running tests

You can use `tox`to run the test suite in an isolated environment. Select the tox environment matching your Python version, e.g., `py313` for Python 3.13:

```sh
tox -e py313
```

This runs all tests in the `tests/` directory.

To run the examples via tox, use:

```sh
tox -e examples
```

Remove build/test artifacts after your run with:

```sh
tox -e clean
```

Note: Replace `py313` with the environment for your installed Python version (e.g., `py310`, `py311`, `py312`). To test across multiple Python versions, you need to have those versions installed on your system. \
Check your current Python version with:

```sh
python3 --version
```

Alternatively, if you prefer to run your tests directly in your current environment:

```sh
pytest -v tests/
```

## Troubleshooting

Numba and GPU runtime problems are covered in [docs/Performance.md](docs/Performance.md#troubleshooting).

### `libnetcdf.so` not found at runtime

*Problem:* `./icon_dummy.x: error while loading shared libraries: libnetcdf.so.15: cannot open shared object file: No such file or directory`
*Solution:* Try rebuilding `icon_dummy.x`
`
### `libyaxt_c.so` not found at runtime

*Problem:* `./icon_dummy.x: error while loading shared libraries: libyaxt_c.so.1: cannot open shared object file: No such file or directory`

*Solution:* `export LD_LIBRARY_PATH='$YAXT_INSTALL_DIR/lib/'

### `#include <proj.h>` not found when building the Elmer dummy

*Problem:*
```sh
...
elmer_grid.c:11:10: fatal error: proj.h: No such file or directory
   11 | #include <proj.h>
      |          ^~~~
compilation terminated.
make: *** [Makefile:48: elmer_grid.o] Error 1
```

*Solution:* `sudo apt-get install libproj-dev`

## Developer notes

### Optional dependencies `[dev]`

Please install the package with the optional dependencies `[dev]` if you are developing (this will automatically
install `pre-commit`).

To concatenate multiple optional dependencies, please run

```sh
pip3 install EBFM[dev,cpl]
```

### pre-commit

This project uses pre-commit hooks for some tasks described in detail below. To setup pre-commit please do the following:

```sh
pipx install pre-commit
pre-commit install
```

**Alternative:** If you are already working in an virtual environment, you can also use `pip3 install pre-commit` instead of `pipx`. Refer to the [documentation of `pipx`](https://pipx.pypa.io/stable/#overview-what-is-pipx) for further information.

As soon as pre-commit is set up, you will not be able to commit if any of the checks fails. With the help of the logging output it should usually be possible to fix the problem.

Note: You can bypass this check with `--no-verify`. Please note that the CI will also run pre-commit and fail if there are problems in any of the checks. Therefore, it is recommended to use the pre-commit hooks locally before pushing code to this repository and only bypass them if there is a good reason.

### Copyright and licensing

This project uses [REUSE](https://reuse.software/) to track information regarding copyright and licensing. Therefore, all files in this repository are required to provide the corresponding information. Please refer to the documentation of REUSE for details.

You can use pre-commit to automatically check if all files in the repository provide the necessary information:

```sh
pre-commit run reuse --all-files
```

### Code formatting

Automated checks for PEP8 compiance are implemented following [^1] with some modifications. You can use pre-commit hooks to automatically format your code with black:

```sh
pre-commit run black --all-files
```

With flake8 you can check whether your code follows all relevant formatting rules:

```sh
pre-commit run flake8 --all-files
```

Please note that black might not be able to automatically fix all problems and therefore flake8 might fail even if you have run black before. In this case, you will have to manually fix the remaining problems.

### Further hints

* Please consider installing EBFM via `pip3 --editable .` if you are developing the package.

----

[^1]: https://ljvmiranda921.github.io/notebook/2018/06/21/precommits-using-black-and-flake8/
