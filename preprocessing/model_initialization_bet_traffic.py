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

# sys.path.append(os.path.abspath('..'))
# sys.path.append('..')
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

pd.set_option('future.no_silent_downcasting', True)

import matplotlib
matplotlib.use("tkAgg")
import matplotlib.pyplot as plt

from src.utils import utils
from src.utils.enums import BETActivity, BETArrival, BETActivityGoal, BETDestination, BETReservationStrategy, BETIntelligence, ChargingContract, CPOBookingIntelligence, CPOEnergyManagementIntelligence, CPOIntelligence
from src.utils import graphhopper_routing


def _build_road_grid_for_nuts3(nuts3_geom, graphhopper_url, profile='car', grid_size_m=1000, n_workers=10):
    """
    Build a low-resolution grid marking which cells contain roads.
    
    Args:
        nuts3_geom: Shapely geometry for NUTS3 region
        graphhopper_url: GraphHopper server URL
        profile: Routing profile
        grid_size_m: Grid cell size in meters (default 1000m = 1km)
        n_workers: Number of parallel workers for testing (default 10)
        
    Returns:
        List of (lon, lat) coordinates for grid cells with roads
    """
    import math
    
    # Get bounding box
    minx, miny, maxx, maxy = nuts3_geom.bounds
    
    # Approximate degrees per meter at this latitude
    lat_center = (miny + maxy) / 2
    meters_per_degree_lat = 111320  # roughly constant
    meters_per_degree_lon = 111320 * math.cos(math.radians(lat_center))
    
    # Grid spacing in degrees
    grid_spacing_lat = grid_size_m / meters_per_degree_lat
    grid_spacing_lon = grid_size_m / meters_per_degree_lon
    
    # Collect all candidate cells first
    candidate_cells = []
    lat = miny
    while lat < maxy:
        lon = minx
        while lon < maxx:
            cell_center_lon = lon + grid_spacing_lon/2
            cell_center_lat = lat + grid_spacing_lat/2
            cell_center = Point(cell_center_lon, cell_center_lat)
            
            # Check if cell center is within NUTS3 geometry
            if cell_center.within(nuts3_geom):
                candidate_cells.append((cell_center_lon, cell_center_lat))
            
            lon += grid_spacing_lon
        lat += grid_spacing_lat
    
    # Test all candidates in parallel
    road_cells = []
    if len(candidate_cells) > 0:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_test_road_exists, lon, lat, graphhopper_url, profile): (lon, lat) 
                      for lon, lat in candidate_cells}
            
            for future in futures:
                lon, lat = futures[future]
                try:
                    if future.result():
                        road_cells.append((lon, lat))
                except:
                    pass
    
    return road_cells


def _test_road_exists(lon, lat, graphhopper_url, profile, timeout=1):
    """Quick test if a road exists near coordinate by attempting self-routing."""
    try:
        url = f"{graphhopper_url}/route"
        # Use GET with pre-configured profile
        # GraphHopper expects lat,lon format
        params = [
            ('profile', profile),
            ('point', f"{lat},{lon}"),
            ('point', f"{lat},{lon}"),
            ('points_encoded', 'false')
        ]
        response = requests.get(url, params=params, timeout=timeout)
        return response.status_code == 200
    except:
        return False


def _build_nuts3_road_grids(gdf_nuts_filtered, graphhopper_url, profile='car', grid_size_m=1000, cache_file=None, n_workers=10):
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
    print(f"Using parallel processing with 10 workers per region...")
    
    for idx, row in tqdm(gdf_nuts_filtered.iterrows(), total=len(gdf_nuts_filtered), desc="Building grids"):
        nuts3_code = row['NUTS_ID']
        geom = row['geometry']
        
        road_cells = _build_road_grid_for_nuts3(geom, graphhopper_url, profile, grid_size_m, n_workers=n_workers)
        
        if len(road_cells) > 0:
            nuts3_road_grids[nuts3_code] = road_cells
    
    print(f"Built grids for {len(nuts3_road_grids)} NUTS3 regions")
    
    # Save to cache
    if cache_file:
        print(f"Saving road grids to cache: {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(nuts3_road_grids, f)
        print(f"Cache saved successfully")
    
    return nuts3_road_grids


def _assign_random_coordinate(nuts3_code, nuts3_geom_lookup, nuts3_road_grids=None):
    """Assign a random coordinate within a NUTS3 region."""
    # If road grid available, sample from road cells
    if nuts3_road_grids and nuts3_code in nuts3_road_grids:
        road_cells = nuts3_road_grids[nuts3_code]
        if len(road_cells) > 0:
            # Pick random cell with road
            lon, lat = rndm.choice(road_cells)
            return lon, lat
    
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
        # Randomly pick one polygon from the MultiPolygon
        poly = rndm.choice(polygons)
        minx, miny, maxx, maxy = poly.bounds
        p = Point(rndm.uniform(minx, maxx), rndm.uniform(miny, maxy))
        if p.within(poly):  # strictly inside, not on border
            return p
    return None  # fallback if no point found


def apply_world_area(df_global_population, params, transformer, transformer_reverse, area_poly, gdf_nuts_filtered):
    """_summary_

    Args:
        df (_type_): _description_
        params (_type_): _description_
        transformer (_type_): _description_
        transformer_reverse (_type_): _description_
        area_poly (_type_): _description_
        gdf_nuts_filtered (_type_): _description_

    Returns:
        _type_: _description_
    """

    area_boundary = area_poly.boundary

    # Filter df to valid trips first
    # Ensure region columns are strings so .str accessor is safe
    df_global_population['origin_region'] = df_global_population['origin_region'].astype(str)
    df_global_population['destination_region'] = df_global_population['destination_region'].astype(str)

    # Filter df to valid trips first
    df = df_global_population[
    (df_global_population['num_tours'].notnull()) & (df_global_population['num_tours'] != 0) & 
    (df_global_population['origin_region'] != df_global_population['destination_region']) &
    ~(df_global_population['origin_region'].str.contains("ZZZ|XXX") | df_global_population['destination_region'].str.contains("ZZZ|XXX"))
    ].copy()

    # Only take the relevant columns (keep `df` around to access optional coord columns)
    df_truck_traffic = df[['origin_region', 'destination_region', 'num_tours']].copy()

    # GraphHopper and grid settings
    graphhopper_url = params.get("graphhopper_url", "http://localhost:8989")
    routing_profile = params.get('routing_profile', 'car')
    grid_size_m = params.get("road_grid_size_m", 2000)
    cache_file = params.get("road_grid_cache", "data/road_network/road_raw/nuts3_road_grids.pkl")
    # custom_model = params.get("graphhopper_custom_model", None)
    n_workers_routing = params.get("n_workers_routing", 10)

    # If the input CSV provided explicit coordinates, prefer them. Otherwise fall back to NUTS3 sampling.
    coord_cols_exist = any(c in df.columns for c in [
        'origin_location_lon', 'origin_location_lat',
        'destination_location_lon', 'destination_location_lat'
    ])

    nuts3_geom_lookup = gdf_nuts_filtered.set_index("NUTS_ID")["geometry"].to_dict()

    if coord_cols_exist:
        # For any rows missing coordinates, fall back to NUTS3 sampling (build grids only if needed)
        missing_origin = df_truck_traffic['origin_location_lon'].isnull().any()
        missing_dest = df_truck_traffic['destination_location_lon'].isnull().any()
        if missing_origin or missing_dest:
            nuts3_road_grids = _build_nuts3_road_grids(gdf_nuts_filtered, graphhopper_url, routing_profile, grid_size_m, cache_file, n_workers_routing)
            print("Filling missing coordinates from NUTS3 road grids...")
            if missing_origin:
                df_truck_traffic.loc[df_truck_traffic['origin_location_lon'].isnull(), ["origin_location_lon", "origin_location_lat"]] = \
                    df_truck_traffic.loc[df_truck_traffic['origin_location_lon'].isnull(), 'origin_region'].apply(lambda nuts_region: _assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)).apply(pd.Series)
            if missing_dest:
                df_truck_traffic.loc[df_truck_traffic['destination_location_lon'].isnull(), ["destination_location_lon", "destination_location_lat"]] = \
                    df_truck_traffic.loc[df_truck_traffic['destination_location_lon'].isnull(), 'destination_region'].apply(lambda nuts_region: _assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)).apply(pd.Series)
    else:
        # If the optional sim-area columns are not present, add them as empty columns.
        simarea_cols_defaults = {
            "tour_idx": None,
            "passes_simarea": None,
            "origin_location_lon": None,
            "origin_location_lat": None,
            "destination_location_lon": None,
            "destination_location_lat": None,
            "distance_before_area_entry": None,
            "distance_after_area_exit": None,
            "route_length_in_area": None,
        }
        for col, default in simarea_cols_defaults.items():
            if col not in df_truck_traffic.columns:
                df_truck_traffic[col] = default

        # Generate from NUTS3 road grid sampling (original behaviour)
        nuts3_road_grids = _build_nuts3_road_grids(gdf_nuts_filtered, graphhopper_url, routing_profile, grid_size_m, cache_file, n_workers_routing)
        print("Assigning random coordinates from road grid cells...")
        df_truck_traffic[["origin_location_lon", "origin_location_lat"]] = df_truck_traffic["origin_region"].apply(
            lambda nuts_region: _assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)
        ).apply(pd.Series)
        df_truck_traffic[["destination_location_lon", "destination_location_lat"]] = df_truck_traffic["destination_region"].apply(
            lambda nuts_region: _assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)
        ).apply(pd.Series)

    # Now it is safe to drop large input frames from memory
    del df
    del df_global_population
    gc.collect()

    # Set tour_idx to the DataFrame index
    df_truck_traffic['tour_idx'] = df_truck_traffic.index

    print("Calculating routes through simulation area...")
    df_truck_traffic = process_routes_with_graphhopper(df_truck_traffic, area_poly, area_boundary, transformer, transformer_reverse, graphhopper_url, routing_profile, n_workers_routing)
    
    return df_truck_traffic


# Process geometry from GraphHopper route data
def process_geometry_for_routes(route_infos, df, area_poly, area_boundary, transformer, transformer_reverse):
    result_rows = []

    for i, route_info in enumerate(tqdm(route_infos, desc="Processing routes")):
        row_index = df.tour_idx.iloc[i]  # Use .iloc for positional indexing

        # Support both dict-style results (router._parse_response) and object-style results
        route_coords = None
        if route_info is None:
            route_coords = None
        elif isinstance(route_info, dict):
            # dict keys: 'route_coordinates' or 'route_coordinates' may be None; also accept 'points'
            route_coords = route_info.get('route_coordinates') or route_info.get('points') or route_info.get('route_coordinates')
        else:
            route_coords = getattr(route_info, 'route_coordinates', None) or getattr(route_info, 'points', None)

        if route_coords is None or len(route_coords) == 0:
            # No route found or error -> return empty/new-format sim-area fields
            result_rows.append({
                "tour_idx": row_index,
                "origin_location_lon": None,
                "origin_location_lat": None,
                "destination_location_lon": None,
                "destination_location_lat": None,
                "distance_before_area_entry": None,
                "distance_after_area_exit": None,
                "route_length_in_area": None,
            })
            continue

        # GraphHopper returns geometry points as (lat, lon), convert to (lon, lat) for LineString
        # Then immediately transform to EPSG:3035 for accurate geometric operations
        coords_4326 = [(lon, lat) for lon, lat in route_coords]
        lons_4326, lats_4326 = zip(*coords_4326)
        xs_3035, ys_3035 = transformer.transform(lons_4326, lats_4326)
        coords_3035 = list(zip(xs_3035, ys_3035))
        
        route_line = LineString(coords_3035)  # Now in EPSG:3035
        origin_point = Point(coords_3035[0])
        destination_point = Point(coords_3035[-1])

        # Skip intersection if bounding boxes do not intersect (now both in EPSG:3035)
        if not route_line.bounds[2] >= area_boundary.bounds[0] or \
           not route_line.bounds[0] <= area_boundary.bounds[2] or \
           not route_line.bounds[3] >= area_boundary.bounds[1] or \
           not route_line.bounds[1] <= area_boundary.bounds[3]:
            # Route and area boundary do not intersect at all -> new-format sim-area fields empty
            result_rows.append({
                "tour_idx": row_index,
                "origin_location_lon": None,
                "origin_location_lat": None,
                "destination_location_lon": None,
                "destination_location_lat": None,
                "distance_before_area_entry": None,
                "distance_after_area_exit": None,
                "route_length_in_area": None,
            })
            continue

        in_area = (
            not route_line.intersection(area_poly).is_empty
            or area_poly.contains(origin_point)
            or area_poly.contains(destination_point)
        )
        if in_area:
            result_rows.append({
                "tour_idx": row_index,
                "origin_location_lon": transformer_reverse.transform(origin_point.x, origin_point.y)[0],
                "origin_location_lat": transformer_reverse.transform(origin_point.x, origin_point.y)[1],
                "destination_location_lon": transformer_reverse.transform(destination_point.x, destination_point.y)[0],
                "destination_location_lat": transformer_reverse.transform(destination_point.x, destination_point.y)[1],
                "distance_before_area_entry": None,
                "distance_after_area_exit": None,
                "route_length_in_area": route_line.length,
            })
            continue
        
        if not in_area:
            result_rows.append({
                "tour_idx": row_index,
                "origin_location_lon": None,
                "origin_location_lat": None,
                "destination_location_lon": None,
                "destination_location_lat": None,
                "distance_before_area_entry": None,
                "distance_after_area_exit": None,
                "route_length_in_area": None,
            })

        # All geometric operations now in EPSG:3035 (route_line, area_poly, area_boundary all in 3035)
        crossings = area_boundary.intersection(route_line)

        sorted_points = []
        if crossings.is_empty:
            pass
        elif isinstance(crossings, Point):
            sorted_points = [crossings]
        elif isinstance(crossings, MultiPoint):
            sorted_points = sorted(crossings.geoms, key=lambda pt: route_line.project(pt))
        else:
            try:
                points = [geom for geom in crossings.geoms if isinstance(geom, Point)]
                sorted_points = sorted(points, key=lambda pt: route_line.project(pt))
            except AttributeError:
                sorted_points = []
        
        entry_coord, exit_coord = None, None
        dist_inbetween, dist_before_entry, dist_after_exit = 0.0, 0.0, 0.0

        row_index = df.index[i]
        if area_poly.contains(origin_point) and area_poly.contains(destination_point):
            dist_inbetween = route_line.length
            # Both points inside - need to transform from 4326 to 3035 for consistency
            origin_x, origin_y = transformer.transform(df.loc[row_index]['origin_location_lon'], df.loc[row_index]['origin_location_lat'])
            dest_x, dest_y = transformer.transform(df.loc[row_index]['destination_location_lon'], df.loc[row_index]['destination_location_lat'])
            entry_coord = (origin_x, origin_y)  # in 3035
            exit_coord = (dest_x, dest_y)  # in 3035
        else:
            if sorted_points:
                if area_poly.contains(origin_point) and not area_poly.contains(destination_point):
                    # Case 1: Origin inside, Destination outside
                    # Coordinates from df are already in 4326 (lon,lat), need to project to 3035
                    origin_x, origin_y = transformer.transform(df.loc[row_index]['origin_location_lon'], df.loc[row_index]['origin_location_lat'])
                    entry_coord = (origin_x, origin_y)  # in 3035
                    exit_coord = sorted_points[-1].coords[0]  # already in 3035
                    exit_proj_dist = route_line.project(Point(exit_coord))
                    entry_proj_dist = route_line.project(Point(entry_coord))
                    # Distance after exit
                    dist_after_exit = substring(route_line, exit_proj_dist, route_line.length).length
                    # Distance inside polygon (origin to exit)
                    dist_inbetween = substring(route_line, entry_proj_dist, exit_proj_dist).length

                elif area_poly.contains(destination_point) and not area_poly.contains(origin_point):
                    # Case 2: Origin outside, Destination inside
                    entry_coord = sorted_points[0].coords[0]  # already in 3035
                    # Destination from df is in 4326, need to project to 3035
                    dest_x, dest_y = transformer.transform(df.loc[row_index]['destination_location_lon'], df.loc[row_index]['destination_location_lat'])
                    exit_coord = (dest_x, dest_y)  # in 3035
                    entry_proj_dist = route_line.project(Point(entry_coord))
                    exit_proj_dist = route_line.project(Point(exit_coord))
                    # Distance before entry
                    dist_before_entry = substring(route_line, 0, entry_proj_dist).length
                    # Distance inside polygon (entry to destination)
                    dist_inbetween = substring(route_line, entry_proj_dist, exit_proj_dist).length

                elif not area_poly.contains(origin_point) and not area_poly.contains(destination_point):
                    # Case 3: Both outside
                    entry_coord = sorted_points[0].coords[0]  # already in 3035
                    exit_coord = sorted_points[-1].coords[0]  # already in 3035
                    entry_proj_dist = route_line.project(Point(entry_coord))
                    exit_proj_dist = route_line.project(Point(exit_coord))
                    # Before entry
                    dist_before_entry = substring(route_line, 0, entry_proj_dist).length
                    # After exit
                    dist_after_exit = substring(route_line, exit_proj_dist, route_line.length).length
                    # In between
                    dist_inbetween = substring(route_line, entry_proj_dist, exit_proj_dist).length

        dist_before = dist_before_entry
        dist_after = dist_after_exit
        
        entry_lon, entry_lat = (None, None)
        exit_lon, exit_lat = (None, None)
        origin_sim_lon, origin_sim_lat = (None, None)
        destination_sim_lon, destination_sim_lat = (None, None)

        if entry_coord:
            entry_lon, entry_lat = transformer_reverse.transform(*entry_coord)
        if exit_coord:
            exit_lon, exit_lat = transformer_reverse.transform(*exit_coord)

        # origin_sim: if origin inside, use origin location; else use entry point when present
        if area_poly.contains(origin_point):
            origin_sim_lon, origin_sim_lat = df.loc[row_index]['origin_location_lon'], df.loc[row_index]['origin_location_lat']
        else:
            if entry_coord:
                origin_sim_lon, origin_sim_lat = entry_lon, entry_lat

        # destination_sim: if destination inside, use destination location; else use exit point when present
        if area_poly.contains(destination_point):
            destination_sim_lon, destination_sim_lat = df.loc[row_index]['destination_location_lon'], df.loc[row_index]['destination_location_lat']
        else:
            if exit_coord:
                destination_sim_lon, destination_sim_lat = exit_lon, exit_lat

        result_rows.append({
            "tour_idx": row_index,
            "origin_location_lon": origin_sim_lon,
            "origin_location_lat": origin_sim_lat,
            "destination_location_lon": destination_sim_lon,
            "destination_location_lat": destination_sim_lat,
            "distance_before_area_entry": dist_before,
            "distance_after_area_exit": dist_after,
            "route_length_in_area": route_line.length,
        })

    return pd.DataFrame(result_rows).set_index("tour_idx")

# Process routes using GraphHopper batch routing
def process_routes_with_graphhopper(df, area_poly, area_boundary, transformer, transformer_reverse, graphhopper_url, routing_profile, n_workers=16):
    """
    Process all routes using GraphHopper batch routing
    
    Args:
        df: DataFrame with origin and destination coordinates
        area_poly: Simulation area polygon
        area_boundary: Simulation area boundary
        transformer: Coordinate transformer
        graphhopper_url: GraphHopper server URL
        routing_profile: Routing profile (e.g., 'cp_truck_40t')
        n_workers: Number of parallel workers for routing (default 16)
    
    Returns:
        Updated DataFrame with route information
    """
    final_df = df.copy()
    
    # Prepare origin-destination pairs for batch routing
    origins = list(zip(df['origin_location_lon'].values, df['origin_location_lat'].values))
    destinations = list(zip(df['destination_location_lon'].values, df['destination_location_lat'].values))
    
    # Use GraphHopper batch routing with progress tracking
    router = graphhopper_routing.GraphHopperRouter(base_url=graphhopper_url, profile=routing_profile, points_encoded=False, instructions=False, calc_points=True, details=None, timeout=60, max_workers=n_workers)
    
    # Route with progress bar - manual implementation for incremental updates
    print(f"Routing {len(origins)} OD pairs using GraphHopper with {n_workers} workers...")
    n = len(origins)
    route_infos = [None] * n
    
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_to_idx = {
            executor.submit(router.route, origins[i], destinations[i]): i
            for i in range(n)
        }
        
        with tqdm(total=n, desc="Routing OD pairs", unit="route") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    route_infos[idx] = future.result()
                except Exception as e:
                    route_infos[idx] = {"error": str(e)}
                pbar.update(1)
    
    # Process geometry
    print("Processing route geometries...")
    batch_result_df = process_geometry_for_routes(
        route_infos, final_df, area_poly, area_boundary, transformer, transformer_reverse
    )

    # Preserve any existing distance values from input before joining.
    preserve_keys = [
        'distance_before_area_entry',
        'distance_after_area_exit'
    ]
    preserved_values = {}
    for c in preserve_keys:
        preserved_values[c] = final_df[c].copy() if c in final_df.columns else None

    # Join batch results into final_df (new sim-area columns may be added)
    batch_result_df = batch_result_df.reindex(final_df.tour_idx)
    # Assign columns directly to avoid pandas "columns overlap" error
    for col in batch_result_df.columns:
        final_df[col] = batch_result_df[col]

    # Merge original and computed values:
    # - If original exists, add it to computed (treat missing as 0).
    # - If original missing, keep computed.
    # - If both missing, keep NaN.
    def sum_preserve(orig_series, comp_series):
        if orig_series is None and comp_series is None:
            return None
        if orig_series is None:
            return comp_series
        if comp_series is None:
            return orig_series
        # avoid FutureWarning about downcasting on .fillna by inferring object dtypes
        s_orig = orig_series.fillna(0)  #.infer_objects(copy=False)
        s_comp = comp_series.fillna(0)  #.infer_objects(copy=False)
        summed = s_orig + s_comp
        # set NaN where both were NaN
        both_na = orig_series.isna() & comp_series.isna()
        summed[both_na] = np.nan
        return summed

    # before-entry distance
    for col in ['distance_before_area_entry']:
        orig = preserved_values.get(col)
        comp = final_df[col] if col in final_df.columns else None
        summed = sum_preserve(orig, comp)
        if summed is not None:
            final_df[col] = summed

    # after-exit distance
    comp_col = 'distance_after_area_exit'
    comp = final_df[comp_col] if comp_col in final_df.columns else None
    orig = preserved_values.get(comp_col)
    summed = sum_preserve(orig, comp)
    if summed is not None:
        final_df[comp_col] = summed

    # Backwards-compatible boolean indicating whether route passes the sim area.
    # Always (re)write/overwrite the `passes_simarea` column based on computed route length.
    if 'route_length_in_area' in final_df.columns:
        final_df['passes_simarea'] = final_df['route_length_in_area'].notnull() & (final_df['route_length_in_area'] > 0)
    else:
        final_df['passes_simarea'] = False
    # Ensure boolean dtype and no missing values (overwrite any existing values from input)
    final_df['passes_simarea'] = final_df['passes_simarea'].fillna(False).astype(bool)

    return final_df


def get_input_files(params, battery_params, transformer): 
    # Load raw traffic data (original input from create_population.py)
    df_trafficflow_load = pd.read_csv(params["truck_traffic_input_file"], delimiter=",")

    required_cols = [
        params["traffic_flow_origin_region_col"],
        params["traffic_flow_destination_region_col"],
        params["traffic_flow_num_tours_col"],
        params["traffic_flow_identifier_col"],
    ]
    optional_cols = [
        "tour_idx",
        "passes_simarea",
        "origin_location_lon",
        "origin_location_lat",
        "destination_location_lon",
        "destination_location_lat",
        "distance_before_area_entry",
        "distance_after_area_exit",
        "route_length_in_area",
    ]
    available_optional = [c for c in optional_cols if c in df_trafficflow_load.columns]

    selected_cols = required_cols + available_optional
    df_traffic = df_trafficflow_load[selected_cols].copy()

    df_traffic.rename(columns={
        params["traffic_flow_origin_region_col"]: "origin_region",
        params["traffic_flow_destination_region_col"]: "destination_region",
        params["traffic_flow_num_tours_col"]: "num_tours",
        params["traffic_flow_identifier_col"]: "id",
    }, inplace=True)
    df_global_population = df_traffic[(df_traffic['num_tours'] != 0)].copy()

    # Remove df_traffic from memory
    del df_traffic
    del df_trafficflow_load
    gc.collect()

    # Load NUTS3 regions for Germany route calculation
    gdf_nuts_load = gpd.read_file(params["nuts_regions"])
    gdf_nuts_load["LEVL_CODE"] = gdf_nuts_load["LEVL_CODE"].astype(int)
    gdf_nuts_filtered = gdf_nuts_load[gdf_nuts_load["LEVL_CODE"] == 3]
    del gdf_nuts_load
    gc.collect()
   
    gdf_border_load = gpd.read_file(params['state_borders'])
    area_names = params['simulation_area_name']
    gdf_border_proj = gdf_border_load.to_crs("EPSG:3035")
    combined_poly = gdf_border_proj[gdf_border_proj["name"].str.lower().isin([s.lower() for s in area_names])].union_all()
    # Keep in EPSG:3035 for accurate geometric operations (intersections, distances)
    gdf_sim_geoseries = gpd.GeoSeries([combined_poly], crs="EPSG:3035")
    del gdf_border_load
    del gdf_border_proj
    gc.collect()

    return df_global_population, gdf_nuts_filtered, gdf_sim_geoseries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Model Initialization', description="Creates lists and preliminary files for the agent simulation.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    # with open("configs/model_parameters.yaml", 'r') as file:
    with open(args.config, 'r') as file:
        params = yaml.safe_load(file)
    with open(params["truck_params"], 'r') as truck_file:
        truck_params = yaml.safe_load(truck_file)
    with open(params["battery_properties"], 'r') as battery_file:
        battery_params = yaml.safe_load(battery_file)   
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    transformer_reverse = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    # Get the input files and convert them to metric european crs EPSG:3035
    print("Loading input files...")
    df_global_population, gdf_nuts_filtered, gdf_sim_geoseries = get_input_files(params, battery_params, transformer)
    
    print("Routing traffic through simulation area...")
    simulation_area_poly = gdf_sim_geoseries.iloc[0]
    df_truck_flows_simulation = apply_world_area(df_global_population, params, transformer, transformer_reverse, simulation_area_poly, gdf_nuts_filtered)
    
    # Filter to only routes that pass through simulation area
    # df_truck_flows_simulation = df_truck_flows_simulation[df_truck_flows_simulation['passes_simarea'] == True].copy()
    
    df_truck_flows_simulation.to_csv(utils.find_free_filename(params['truck_traffic_simarea_file_name']), index=False)