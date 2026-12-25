"""Optional infrastructure context features derived from OpenStreetMap vectors.

All features are computed in the projected metric CRS (``EPSG:32646``) and are
explicitly flagged as **optional context** so ablations in Phase 3 can test
whether including infrastructure helps or risks proxy/completeness bias.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from src.data.preprocessing.reprojection import ReferenceGrid

FEATURE_UNITS: dict[str, str] = {
    "road_density_km_per_km2": "km of mapped OSM major roads per km² cell",
    "amenity_count_in_cell": "count of mapped OSM critical amenities (hospitals/schools/clinics/fire stations)",
    "distance_to_waterway_m": "meters to nearest mapped OSM river/canal/stream centerline",
}


def compute_infrastructure_features(
    roads_path: str | Path,
    waterways_path: str | Path,
    amenities_path: str | Path,
    grid: ReferenceGrid,
) -> dict[str, np.ndarray]:
    """Rasterize real OSM vector layers onto ``grid`` to produce spatial features."""
    cell_area_km2 = (grid.resolution_m / 1000.0) ** 2

    # 1. Distance to nearest mapped waterway (meters)
    waterways = gpd.read_file(waterways_path).to_crs(grid.crs)
    if len(waterways) > 0:
        ww_mask = rasterize(
            [(geom, 1) for geom in waterways.geometry if geom is not None and not geom.is_empty],
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        )
        if ww_mask.any():
            dist_m = distance_transform_edt(ww_mask == 0) * grid.resolution_m
        else:
            dist_m = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    else:
        dist_m = np.full((grid.height, grid.width), np.nan, dtype=np.float32)

    # 2. Road density (km / km²) via spatial intersection with grid cell polygons
    roads = gpd.read_file(roads_path).to_crs(grid.crs)
    road_len_m = np.zeros((grid.height, grid.width), dtype=np.float64)
    if len(roads) > 0:
        minx, miny, maxx, maxy = grid.bounds
        res = grid.resolution_m
        # Clip roads to grid bounds first for speed
        clipped_roads = gpd.clip(roads, box(minx, miny, maxx, maxy))
        for geom in clipped_roads.geometry:
            if geom is None or geom.is_empty:
                continue
            gx0, gy0, gx1, gy1 = geom.bounds
            c0 = max(0, int((gx0 - minx) // res))
            c1 = min(grid.width - 1, int((gx1 - minx) // res))
            r0 = max(0, int((maxy - gy1) // res))
            r1 = min(grid.height - 1, int((maxy - gy0) // res))
            for r in range(r0, r1 + 1):
                cell_top = maxy - r * res
                cell_bot = cell_top - res
                for c in range(c0, c1 + 1):
                    cell_left = minx + c * res
                    cell_poly = box(cell_left, cell_bot, cell_left + res, cell_top)
                    seg = geom.intersection(cell_poly)
                    if not seg.is_empty:
                        road_len_m[r, c] += seg.length
    road_density = ((road_len_m / 1000.0) / cell_area_km2).astype(np.float32)

    # 3. Critical amenity count per cell (using centroid for polygon footprints)
    amenities = gpd.read_file(amenities_path).to_crs(grid.crs)
    amenity_count = np.zeros((grid.height, grid.width), dtype=np.float32)
    if len(amenities) > 0:
        minx, _, _, maxy = grid.bounds
        res = grid.resolution_m
        for geom in amenities.geometry:
            if geom is None or geom.is_empty:
                continue
            pt = geom.centroid
            col = int((pt.x - minx) // res)
            row = int((maxy - pt.y) // res)
            if 0 <= row < grid.height and 0 <= col < grid.width:
                amenity_count[row, col] += 1.0

    return {
        "road_density_km_per_km2": road_density,
        "amenity_count_in_cell": amenity_count,
        "distance_to_waterway_m": dist_m.astype(np.float32),
    }
