from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from crime_xai.features.grid import make_grid

L_SHAPE = Polygon(
    [(1050, 2030), (1650, 2030), (1650, 2230), (1250, 2230), (1250, 2630), (1050, 2630)]
)


@pytest.fixture
def boundary() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[L_SHAPE], crs="EPSG:26916")


def test_grid_is_snapped_to_cell_size(boundary):
    grid = make_grid(boundary, 200)
    assert (grid.x0, grid.y0) == (1000, 2000)
    assert grid.lookup.shape == (4, 4)


def test_grid_keeps_only_cells_touching_area(boundary):
    grid = make_grid(boundary, 200)
    assert grid.n_cells == 12
    assert grid.cells.geometry.intersects(L_SHAPE).all()
    assert np.all(grid.cells["city_share"].between(0, 1, inclusive="right"))
    assert grid.cells["city_share"].sum() * 200**2 == pytest.approx(L_SHAPE.area)


def test_lookup_is_consistent_with_cells(boundary):
    grid = make_grid(boundary, 200)
    ids = grid.lookup[grid.cells["row"], grid.cells["col"]]
    np.testing.assert_array_equal(ids, grid.cells["cell_id"])
    assert (grid.lookup >= 0).sum() == grid.n_cells


def test_locate_maps_points_to_cell_and_rejects_outside(boundary):
    grid = make_grid(boundary, 200)
    centroids = grid.cells.geometry.centroid
    np.testing.assert_array_equal(
        grid.locate(centroids.x.to_numpy(), centroids.y.to_numpy()), grid.cells["cell_id"]
    )
    outside = grid.locate(np.array([500.0, 1500.0, 9e9]), np.array([2100.0, 2500.0, 2100.0]))
    np.testing.assert_array_equal(outside, [-1, -1, -1])


def test_make_grid_requires_projected_crs():
    with pytest.raises(ValueError, match="projected"):
        make_grid(gpd.GeoDataFrame(geometry=[L_SHAPE], crs="EPSG:4326"), 200)
