# SPDX-FileCopyrightText: 2025 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from numpy.typing import NDArray
import pyproj


def compute_cell_centers_spherical(lon_vertices, lat_vertices, cell_to_vertex):
    """
    Compute cell centers by averaging vertices on the unit sphere.

    Planar triangles (EPSG 3413) become spherical triangles when mapped to lon/lat.

    Uses spherical averaging to find true geometric centers.
    Args:
        lon_vertices: array of vertex longitudes (radians)
        lat_vertices: array of vertex latitudes (radians)
        cell_to_vertex: array mapping spherical triangles (cells) to their local vertex indices
    Returns:
        lon_centers, lat_centers: arrays of cell center coordinates (radians)
    """
    # Convert lon/lat vertices to 3D unit sphere coordinates (Cartesian), shape (n_vertices, 3)
    assert len(lon_vertices) == len(lat_vertices), f"({len(lon_vertices)=} {len(lat_vertices)=})"
    cart = np.stack(
        [
            np.cos(lat_vertices) * np.cos(lon_vertices),
            np.cos(lat_vertices) * np.sin(lon_vertices),
            np.sin(lat_vertices),
        ],
        axis=1,
    )

    # Sum the vertices of each cell and project back onto the unit sphere
    cart_centers = cart[cell_to_vertex].sum(axis=1)
    cart_centers /= np.linalg.norm(cart_centers, axis=1, keepdims=True)

    lon_centers = np.arctan2(cart_centers[:, 1], cart_centers[:, 0])
    lat_centers = np.arcsin(cart_centers[:, 2])

    return lon_centers, lat_centers


class Mesh:
    """A generic 3D Mesh"""

    # x/y/z-coordinates of vertices in a given projection, ordering follows local ids [0,1,...,n_vertices-1]
    x_vertices: NDArray[np.float64]
    y_vertices: NDArray[np.float64]
    # optional height values of vertices stored in z coordinate
    z_vertices: NDArray[np.float64]
    # EPSG code of the projection of x/y
    source_crs_epsg: int
    # longitude/latitude coordinates of vertices in radians, ordering follows local ids [0,1,...,n_vertices-1];
    # derived by compute_geometry()
    lon_vertices: NDArray[np.float64]
    lat_vertices: NDArray[np.float64]
    # x/y-coordinates of cell centers in a given projection, ordering follows local ids [0,1,...,n_cells-1];
    # derived by compute_geometry()
    x_cells: NDArray[np.float64]
    y_cells: NDArray[np.float64]
    # height values of cells, zero until set from a DEM
    z_cells: NDArray[np.float64]
    # longitude/latitude coordinates of cell centers in radians, ordering follows local ids [0,1,...,n_cells-1];
    # derived by compute_geometry()
    lon_cells: NDArray[np.float64]
    lat_cells: NDArray[np.float64]
    vertex_ids: NDArray[np.int_]  # IDs of vertices, ordering follows local ids [0,1,...,n_vertices-1]
    cell_to_vertex: NDArray[np.int_]  # Mapping from cells to their local vertex IDs
    cell_ids: NDArray[np.int_]  # IDs of cells (triangles), ordering follows local ids [0,1,...,n_cells-1]

    def __init__(
        self,
        x_vertices: NDArray[np.float64],
        y_vertices: NDArray[np.float64],
        z_vertices: NDArray[np.float64],
        cell_to_vertex: NDArray[np.int_],
        vertex_ids: NDArray[np.int_],
        cell_ids: NDArray[np.int_],
        source_crs_epsg: int = 3413,
    ):
        self.x_vertices = x_vertices
        self.y_vertices = y_vertices
        self.z_vertices = z_vertices
        self.vertex_ids = vertex_ids
        self.cell_ids = cell_ids
        self.cell_to_vertex = cell_to_vertex
        self.source_crs_epsg = source_crs_epsg
        # Initialize z_cells to zeros (to be filled/overwritten by DEM)
        n_cells = self.cell_to_vertex.shape[0]
        self.z_cells = np.zeros(n_cells)

    def compute_geometry(self) -> None:
        """
        Derive the lon/lat coordinates of the vertices and the coordinates of the cell centers.

        Separate from reading the mesh because the coordinate transformation is expensive and not every user of a mesh
        needs its result.
        """
        transformer = pyproj.Transformer.from_crs(self.source_crs_epsg, 4326, always_xy=True)
        self.lon_vertices, self.lat_vertices = transformer.transform(self.x_vertices, self.y_vertices, radians=True)

        # Compute cell centers (lon/lat) by averaging vertices on the unit sphere
        self.lon_cells, self.lat_cells = compute_cell_centers_spherical(
            self.lon_vertices, self.lat_vertices, self.cell_to_vertex
        )

        inverse_transformer = pyproj.Transformer.from_crs(4326, self.source_crs_epsg, always_xy=True)
        self.x_cells, self.y_cells = inverse_transformer.transform(self.lon_cells, self.lat_cells, radians=True)

    def vertex_surface_gradient(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Gradient of the plane through the vertices of each cell, as derived from `z_vertices`.

        Only defined for triangular cells, which span exactly one plane. Needs compute_geometry() first.

        Returns:
            dz_deast, dz_dnorth: elevation change per metre towards local east and north
        """
        assert self.cell_to_vertex.shape[1] == 3, "A surface gradient per cell needs triangular cells."
        x = self.x_vertices[self.cell_to_vertex]
        y = self.y_vertices[self.cell_to_vertex]
        z = self.z_vertices[self.cell_to_vertex]

        # Normal of each triangle; the plane z = a*x + b*y + c has a = -n_x/n_z and b = -n_y/n_z.
        edge_1 = np.stack([x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], z[:, 1] - z[:, 0]], axis=1)
        edge_2 = np.stack([x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], z[:, 2] - z[:, 0]], axis=1)
        normal = np.cross(edge_1, edge_2)
        dz_dx = -normal[:, 0] / normal[:, 2]
        dz_dy = -normal[:, 1] / normal[:, 2]

        # Projected x/y are neither aligned with east/north nor true to scale.
        factors = pyproj.Proj(f"EPSG:{self.source_crs_epsg}").get_factors(self.lon_cells, self.lat_cells, radians=True)
        # Angle from grid +y clockwise to true north.
        north_angle = -np.radians(factors.meridian_convergence)
        scale = factors.meridional_scale
        dz_deast = scale * (dz_dx * np.cos(north_angle) - dz_dy * np.sin(north_angle))
        dz_dnorth = scale * (dz_dx * np.sin(north_angle) + dz_dy * np.cos(north_angle))
        return dz_deast, dz_dnorth


class TriangleMesh(Mesh):
    """A 3D Mesh consisting of triangular elements."""

    num_vertices_per_cell = 3

    def __init__(
        self,
        x_vertices: NDArray[np.float64],
        y_vertices: NDArray[np.float64],
        z_vertices: NDArray[np.float64],
        cell_to_vertex: NDArray[np.int_],
        vertex_ids: NDArray[np.int_],
        cell_ids: NDArray[np.int_],
        source_crs_epsg: int = 3413,
    ):
        assert cell_to_vertex.shape[1] == self.num_vertices_per_cell  # a triangle mesh has 3 nodes for all cells
        super().__init__(
            x_vertices,
            y_vertices,
            z_vertices,
            cell_to_vertex,
            vertex_ids,
            cell_ids,
            source_crs_epsg,
        )
