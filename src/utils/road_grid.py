import sys
import os
import numpy as np
import math
from dataclasses import dataclass, field
from enum import Enum
import random as rndm
import json
import yaml
import pickle
import networkx as nx
import osmnx as ox
import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, MultiPoint
from shapely.ops import split, linemerge, transform, substring
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.neighbors import KDTree
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator, griddata, LinearNDInterpolator
from joblib import Parallel, delayed
import argparse
from functools import partial
from tqdm import tqdm
import gc
import aiohttp
from tqdm.asyncio import tqdm as tqdm_asyncio
import asyncio
import requests
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from multiprocessing import Pool, cpu_count
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection


def build_nuts3_road_grids(gdf_nuts_filtered, graphhopper_url, profile='car', grid_size_m=1000, cache_file=None, n_workers=10, transformer=None, transformer_reverse=None):
    """
    Build road presence grids for all NUTS3 regions with caching.
    
    Returns:
        Dictionary mapping NUTS3 code to list of road cell coordinates
    """
    # Try to load from cache
    if cache_file and os.path.exists(cache_file):
        print(f"Road grid cache found: {cache_file}")
        print(f"Skipping generation, loading from cache...")
        try:
            with open(cache_file, 'rb') as f:
                nuts3_road_grids = pickle.load(f)
            print(f"✓ Loaded {len(nuts3_road_grids)} NUTS3 regions from cache")
            return nuts3_road_grids
        except Exception as e:
            print(f"Cache load failed: {e}, rebuilding...")
       
    nuts3_road_grids = {}
    
    print(f"Building road presence grids ({grid_size_m}m resolution) for NUTS3 regions...")
    print(f"Using parallel processing with {n_workers} workers per region...")
    
    def process_region(row):
        """Process a single NUTS3 region."""
        nuts3_code = row['NUTS_ID']
        geom = row['geometry']
        
        road_cells = _build_road_grid_for_nuts3(
            geom, graphhopper_url, profile, grid_size_m,
            transformer=transformer, transformer_reverse=transformer_reverse
        )
        
        if len(road_cells) > 0:
            return nuts3_code, {
                'cells': road_cells,
                'grid_size_m': grid_size_m
            }
        return nuts3_code, None
    
    # Process regions in parallel using threads (avoids pickling issues)
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_region, row): idx 
                   for idx, row in gdf_nuts_filtered.iterrows()}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building grids"):
            try:
                nuts3_code, region_data = future.result()
                if region_data is not None:
                    nuts3_road_grids[nuts3_code] = region_data
            except Exception as e:
                print(f"Error processing region: {e}")
    
    print(f"Built grids for {len(nuts3_road_grids)} NUTS3 regions")
    
    # Save to cache
    if cache_file:
        print(f"Saving road grids to cache: {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(nuts3_road_grids, f)
        print(f"Cache saved successfully")
    
    return nuts3_road_grids


def plot_nuts3_road_grid(nuts3_code, nuts3_road_grids, gdf_nuts_filtered, save_path=None):
    """
    Plot the road grid for a specific NUTS3 region. Must be called from main thread.
    
    Args:
        nuts3_code: NUTS3 region code to plot
        nuts3_road_grids: Dictionary from build_nuts3_road_grids()
        gdf_nuts_filtered: GeoDataFrame with NUTS3 geometries
        save_path: Optional path to save figure (if None, will display)
    """
    if nuts3_code not in nuts3_road_grids:
        print(f"No road grid data found for {nuts3_code}")
        return
    
    # Get region geometry
    region_row = gdf_nuts_filtered[gdf_nuts_filtered['NUTS_ID'] == nuts3_code]
    if len(region_row) == 0:
        print(f"Region {nuts3_code} not found in GeoDataFrame")
        return
    
    nuts3_geom = region_row.iloc[0]['geometry']
    road_cells = nuts3_road_grids[nuts3_code]['cells']
    
    # For visualization purposes, we don't have candidate_cells stored,
    # so we'll just show the road cells
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot NUTS3 boundary
    if isinstance(nuts3_geom, MultiPolygon):
        for poly in nuts3_geom.geoms:
            x, y = poly.exterior.xy
            ax.plot(x, y, 'k-', linewidth=2, label='NUTS3 boundary' if poly == list(nuts3_geom.geoms)[0] else '')
    elif isinstance(nuts3_geom, Polygon):
        x, y = nuts3_geom.exterior.xy
        ax.plot(x, y, 'k-', linewidth=2, label='NUTS3 boundary')
    
    # Plot road cells (green)
    road_patches = []
    for cell_geom in road_cells:
        if isinstance(cell_geom, Polygon):
            xy = list(cell_geom.exterior.coords)
            road_patches.append(MplPolygon(xy, closed=True))
        elif isinstance(cell_geom, MultiPolygon):
            for poly in cell_geom.geoms:
                xy = list(poly.exterior.coords)
                road_patches.append(MplPolygon(xy, closed=True))
    
    if road_patches:
        road_collection = PatchCollection(road_patches, facecolor='green', 
                                         edgecolor='darkgreen', alpha=0.6, linewidth=0.5)
        ax.add_collection(road_collection)
    
    ax.set_aspect('equal')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(f'Road Grid for {nuts3_code}\nRoad cells: {len(road_cells)}')
    
    # Create custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', edgecolor='darkgreen', alpha=0.6, label='Cells with roads'),
        plt.Line2D([0], [0], color='k', linewidth=2, label='NUTS3 boundary')
    ]
    ax.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
        plt.close()
    else:
        plt.show()


def _build_road_grid_for_nuts3(nuts3_geom, graphhopper_url, profile='car', grid_size_m=1000, transformer=None, transformer_reverse=None):
    """
    Build a low-resolution grid marking which cells contain roads.
    
    Args:
        nuts3_geom: Shapely geometry for NUTS3 region (EPSG:4326)
        graphhopper_url: GraphHopper server URL
        profile: Routing profile
        grid_size_m: Grid cell size in meters (default 1000m = 1km)
        transformer: pyproj Transformer 4326→projected (e.g. 3035)
        transformer_reverse: pyproj Transformer projected→4326
        
    Returns:
        List of cell geometries (Polygon/MultiPolygon) in EPSG:4326
    """
    import math
    from shapely.ops import transform as shapely_transform
    from shapely.geometry import box
    
    # Transform geometry to projected CRS (meters)
    nuts3_geom_proj = shapely_transform(transformer.transform, nuts3_geom)
    
    # Projected CRS bounds
    minx_m, miny_m, maxx_m, maxy_m = nuts3_geom_proj.bounds
    
    # Build grid cells as geometries in meters
    candidate_cells_proj = []
    y = miny_m
    while y < maxy_m:
        x = minx_m
        while x < maxx_m:
            # Create square cell geometry
            cell_square = box(x, y, x + grid_size_m, y + grid_size_m)
            
            # Clip cell to region boundary
            cell_clipped = cell_square.intersection(nuts3_geom_proj)
            
            # Only keep if there's a non-empty intersection
            if not cell_clipped.is_empty and cell_clipped.area > 0:
                candidate_cells_proj.append(cell_clipped)
            
            x += grid_size_m
        y += grid_size_m
    
    # Transform candidate cell geometries to EPSG:4326 for GraphHopper
    candidate_cells_4326 = []
    for cell_geom_proj in candidate_cells_proj:
        cell_geom_4326 = shapely_transform(transformer_reverse.transform, cell_geom_proj)
        candidate_cells_4326.append(cell_geom_4326)
    
    # Test all candidates in parallel using async
    road_cells = []
    if len(candidate_cells_4326) > 0:
        road_cells = asyncio.run(_test_cells_async(
            candidate_cells_4326, graphhopper_url, profile
        ))
    
    return road_cells


async def _test_cells_async(candidate_cells, graphhopper_url, profile, max_concurrent=50):
    """Test multiple cells in parallel using async HTTP requests."""
    async def test_single_cell(session, cell_geom):
        try:
            # Sample a random point within the cell geometry
            random_point = _get_random_point_in_geom(cell_geom, max_attempts=10)
            if random_point is None:
                return None
            
            lon, lat = random_point.x, random_point.y
            
            url = f"{graphhopper_url}/spt"
            params = {
                'profile': profile,
                'point': f"{lat},{lon}",
                'time_limit': '1',
                'reverse_flow': 'false'
            }
            
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=2)) as response:
                if response.status == 200:
                    data = await response.json()
                    if len(data.get('edges', [])) > 0 or len(data.get('vertices', [])) > 1:
                        return cell_geom
            return None
        except:
            return None
    
    # Process cells in batches to limit concurrent requests
    road_cells = []
    connector = aiohttp.TCPConnector(limit=max_concurrent, limit_per_host=max_concurrent)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [test_single_cell(session, cell) for cell in candidate_cells]
        results = await asyncio.gather(*tasks)
        road_cells = [cell for cell in results if cell is not None]
    
    return road_cells


def assign_random_coordinate(nuts3_code, nuts3_geom_lookup, nuts3_road_grids=None):
    """Assign a random coordinate within a NUTS3 region."""
    # If road grid available, sample from road cells
    if nuts3_road_grids and nuts3_code in nuts3_road_grids:
        region = nuts3_road_grids[nuts3_code]
        cells = region.get('cells', [])
        if len(cells) > 0:
            # Pick a random cell geometry
            cell_geom = rndm.choice(cells)
            # Sample a random point within that cell
            pt = _get_random_point_in_geom(cell_geom)
            if pt:
                return pt.x, pt.y
    
    # Fallback to geometry-based sampling
    geom = nuts3_geom_lookup.get(nuts3_code)
    if geom:
        pt = _get_random_point_in_geom(geom)
        if pt:
            return pt.x, pt.y
    return None, None


def _get_random_point_in_geom(geom, max_attempts=100):
    """Get a random point within a geometry."""
    # Ensure there is a list of polygons
    if isinstance(geom, MultiPolygon):
        polygons = list(geom.geoms)
    elif isinstance(geom, Polygon):
        polygons = [geom]
    else:
        return None

    for _ in range(max_attempts):
        # Randomly pick one polygon (weighted by area for MultiPolygon)
        poly = rndm.choice(polygons)
        minx, miny, maxx, maxy = poly.bounds
        p = Point(rndm.uniform(minx, maxx), rndm.uniform(miny, maxy))
        if p.within(poly) or poly.contains(p):  # inside or on border
            return p
    return None  # fallback if no point found