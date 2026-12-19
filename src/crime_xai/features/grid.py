from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import shapely


@dataclass(frozen=True, eq=False)
class Grid:
    x0: float
    y0: float
    cell_size: float
    lookup: np.ndarray
    """(n_rows, n_cols) -> cell_id, -1 for cells outside the study area. Row 0 is the south edge."""
    cells: gpd.GeoDataFrame

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    def locate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        col = np.floor((np.asarray(x) - self.x0) / self.cell_size).astype(np.int64)
        row = np.floor((np.asarray(y) - self.y0) / self.cell_size).astype(np.int64)
        n_rows, n_cols = self.lookup.shape
        inside = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
        out = np.full(len(col), -1, dtype=np.int64)
        out[inside] = self.lookup[row[inside], col[inside]]
        return out


def make_grid(boundary: gpd.GeoDataFrame, cell_size: float) -> Grid:
    """Square grid in the boundary's projected CRS, keeping cells that touch the area."""
    if boundary.crs is None or not boundary.crs.is_projected:
        raise ValueError("boundary must be in a projected CRS with metric units")
    area = boundary.union_all()
    xmin, ymin, xmax, ymax = area.bounds
    x0 = np.floor(xmin / cell_size) * cell_size
    y0 = np.floor(ymin / cell_size) * cell_size
    n_cols = int(np.ceil((xmax - x0) / cell_size))
    n_rows = int(np.ceil((ymax - y0) / cell_size))

    rows, cols = np.divmod(np.arange(n_rows * n_cols), n_cols)
    boxes = shapely.box(
        x0 + cols * cell_size,
        y0 + rows * cell_size,
        x0 + (cols + 1) * cell_size,
        y0 + (rows + 1) * cell_size,
    )
    shapely.prepare(area)
    keep = shapely.intersects(area, boxes)
    city_share = shapely.area(shapely.intersection(boxes[keep], area)) / cell_size**2

    lookup = np.full((n_rows, n_cols), -1, dtype=np.int64)
    cell_id = np.arange(keep.sum())
    lookup[rows[keep], cols[keep]] = cell_id
    cells = gpd.GeoDataFrame(
        {"cell_id": cell_id, "row": rows[keep], "col": cols[keep], "city_share": city_share},
        geometry=boxes[keep],
        crs=boundary.crs,
    )
    return Grid(x0=x0, y0=y0, cell_size=cell_size, lookup=lookup, cells=cells)
