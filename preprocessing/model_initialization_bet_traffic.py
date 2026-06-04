import sys
import os
import numpy as np
import math
import yaml
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, MultiPoint
from shapely.ops import split, linemerge, transform, substring
from pyproj import Transformer
import argparse
from tqdm import tqdm
import gc
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import matplotlib
matplotlib.use("tkAgg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import utils
from src.utils.enums import BETActivity, BETArrival, BETActivityGoal, BETDestination, BETReservationStrategy, BETIntelligence, ChargingContract, CPOBookingIntelligence, CPOEnergyManagementIntelligence, CPOIntelligence
from src.utils.graphhopper_routing import GraphHopperRouter
from src.utils.road_grid import build_nuts3_road_grids, assign_random_coordinate

def apply_world_area(df_global_population, params, transformer, transformer_reverse, area_poly, gdf_nuts_filtered):
    """Assign coordinates, route through GraphHopper, and clip truck flows to the simulation area polygon."""

    area_boundary = area_poly.boundary

    # Filter df to valid trips first
    # Ensure region columns are strings so .str accessor is safe
    df_global_population['origin_region'] = df_global_population['origin_region'].astype(str)
    df_global_population['destination_region'] = df_global_population['destination_region'].astype(str)

    # Filter df to valid trips first
    df = df_global_population[
    (df_global_population['num_tours_total'].notnull()) & (df_global_population['num_tours_total'] != 0) & 
    (df_global_population['origin_region'] != df_global_population['destination_region']) &
    ~(df_global_population['origin_region'].str.contains("ZZZ|XXX") | df_global_population['destination_region'].str.contains("ZZZ|XXX"))
    ].copy()

    # Include optional columns if they exist in the input (exclude tour_idx, is regenerated later)
    base_cols = ['origin_region', 'destination_region', 'num_tours_total', 'num_tours_loaded', 'num_tours_unloaded']
    optional_route_cols = [
        'passes_simarea',
        'origin_location_lon', 'origin_location_lat',
        'destination_location_lon', 'destination_location_lat',
        'distance_before_area_entry', 'distance_after_area_exit',
        'route_length_in_area'
    ]
    available_cols = base_cols + [c for c in optional_route_cols if c in df.columns]
    df_truck_traffic = df[available_cols].copy()

    # Coerce numeric route columns to float — input CSV may contain strings like "[]"
    # from a previous partial/buggy run, which would otherwise corrupt arithmetic later.
    for _col in ['distance_before_area_entry', 'distance_after_area_exit', 'route_length_in_area']:
        if _col in df_truck_traffic.columns:
            df_truck_traffic[_col] = pd.to_numeric(df_truck_traffic[_col], errors='coerce')

    # GraphHopper and grid settings
    graphhopper_url = params.get("graphhopper_url", "http://localhost:8989")
    routing_profile = params.get('routing_profile', 'car')
    grid_size_m = params.get("road_grid_size_m", 1000)
    cache_file = params.get("road_grid_cache", "data/road_network/nuts3_road_grids.pkl")
    # custom_model = params.get("graphhopper_custom_model", None)
    n_workers_routing = params.get("n_workers_routing", 10)

    # Create the graphhopper router instance once
    router = GraphHopperRouter(
        base_url=graphhopper_url, 
        profile=routing_profile,
        timeout=5, 
        max_workers=n_workers_routing
    )

    # If the input CSV provided explicit coordinates, prefer them. Otherwise fall back to NUTS3 sampling.
    coord_cols_exist = any(c in df_truck_traffic.columns for c in [
        'origin_location_lon', 'origin_location_lat',
        'destination_location_lon', 'destination_location_lat'
    ])

    nuts3_geom_lookup = gdf_nuts_filtered.set_index("NUTS_ID")["geometry"].to_dict()

    if coord_cols_exist: # and df_truck_traffic['passes_simarea'] is not False:
        # For any rows missing coordinates, fall back to NUTS3 sampling (build grids only if needed)
        missing_origin = df_truck_traffic['origin_location_lon'].isnull().any()
        missing_dest = df_truck_traffic['destination_location_lon'].isnull().any()
        if missing_origin or missing_dest:
            nuts3_road_grids = build_nuts3_road_grids(
                gdf_nuts_filtered, graphhopper_url, profile=routing_profile, grid_size_m=grid_size_m,
                cache_file=cache_file, n_workers=n_workers_routing,
                transformer=transformer, transformer_reverse=transformer_reverse,
                router=router
            )
            print("Filling missing coordinates from NUTS3 road grids...")
            if missing_origin:
                df_truck_traffic.loc[df_truck_traffic['origin_location_lon'].isnull(), ["origin_location_lon", "origin_location_lat"]] = \
                    df_truck_traffic.loc[df_truck_traffic['origin_location_lon'].isnull(), 'origin_region'].apply(lambda nuts_region: assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)).apply(pd.Series)
            if missing_dest:
                df_truck_traffic.loc[df_truck_traffic['destination_location_lon'].isnull(), ["destination_location_lon", "destination_location_lat"]] = \
                    df_truck_traffic.loc[df_truck_traffic['destination_location_lon'].isnull(), 'destination_region'].apply(lambda nuts_region: assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)).apply(pd.Series)
    else:
        # If the optional sim-area columns are not present, add them as empty columns.
        simarea_cols_defaults = {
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

        # Generate from NUTS3 road grid sampling (original behavior)
        nuts3_road_grids = build_nuts3_road_grids(
            gdf_nuts_filtered, graphhopper_url, profile=routing_profile, grid_size_m=grid_size_m,
            cache_file=cache_file, n_workers=n_workers_routing,
            transformer=transformer, transformer_reverse=transformer_reverse,
            router=router
        )
        print("Assigning random coordinates from road grid cells...")
        df_truck_traffic[["origin_location_lon", "origin_location_lat"]] = df_truck_traffic["origin_region"].apply(
            lambda nuts_region: assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)
        ).apply(pd.Series)
        df_truck_traffic[["destination_location_lon", "destination_location_lat"]] = df_truck_traffic["destination_region"].apply(
            lambda nuts_region: assign_random_coordinate(nuts_region, nuts3_geom_lookup, nuts3_road_grids)
        ).apply(pd.Series)

    # Now it is safe to drop large input frames from memory
    del df
    del df_global_population
    gc.collect()

    # Set tour_idx to the DataFrame index (insert as first column for consistency)
    df_truck_traffic.insert(0, 'tour_idx', df_truck_traffic.index)

    print("Calculating routes through simulation area...")
    # Generate temporary output filename for incremental saves
    batch_output_file = params.get('truck_traffic_simarea_output_file', 'data/initialization/truck_tours_raw/df_truck_flows.csv')
    batch_size = params.get('routing_batch_size', 2000)
    
    df_truck_traffic = process_routes_with_graphhopper(
        params,
        df_truck_traffic, 
        area_poly, 
        area_boundary, 
        transformer, 
        transformer_reverse, 
        graphhopper_url, 
        routing_profile, 
        n_workers_routing,
        batch_size=batch_size,
        output_file=batch_output_file
    )
    
    return df_truck_traffic


def _process_single_route(i, params, route_info, df, area_poly, area_boundary, transformer, transformer_reverse):
    """Process a single route geometry. Helper function for parallel processing."""
    row_index = df.tour_idx.iloc[i]

    # Support both dict-style results (router._parse_response) and object-style results
    route_coords = None
    if route_info is None:
        route_coords = None
    elif isinstance(route_info, dict):
        route_coords = route_info.get('route_coordinates') or route_info.get('points') or route_info.get('route_coordinates')
    else:
        route_coords = getattr(route_info, 'route_coordinates', None) or getattr(route_info, 'points', None)

    if route_coords is None or len(route_coords) == 0:
        return {
            "tour_idx": row_index,
            "origin_location_lon": None,
            "origin_location_lat": None,
            "destination_location_lon": None,
            "destination_location_lat": None,
            "distance_before_area_entry": None,
            "distance_after_area_exit": None,
            "route_length_in_area": None,
        }

    # GraphHopper returns geometry points as (lat, lon, elevation), convert to (lon, lat) for LineString
    # Then immediately transform to EPSG:3035 for accurate geometric operations
    if params['enable_elevation_data']:
        coords_4326 = [(lon, lat) for lon, lat, _ in route_coords]
    else:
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
        return {
            "tour_idx": row_index,
            "origin_location_lon": None,
            "origin_location_lat": None,
            "destination_location_lon": None,
            "destination_location_lat": None,
            "distance_before_area_entry": None,
            "distance_after_area_exit": None,
            "route_length_in_area": None,
        }

    in_area = (
        not route_line.intersection(area_poly).is_empty
        or area_poly.contains(origin_point)
        or area_poly.contains(destination_point)
    )
    
    if not in_area:
        return {
            "tour_idx": row_index,
            "origin_location_lon": None,
            "origin_location_lat": None,
            "destination_location_lon": None,
            "destination_location_lat": None,
            "distance_before_area_entry": None,
            "distance_after_area_exit": None,
            "route_length_in_area": None,
        }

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

    offset_before_entry_m = params.get('boundary_offset_before_entry_m', 0.0)
    offset_after_exit_m   = params.get('boundary_offset_after_exit_m',  0.0)

    # Use iloc for positional access since iterating by position
    if area_poly.contains(origin_point) and area_poly.contains(destination_point):
        dist_inbetween = route_line.length
        # Both points inside - need to transform from 4326 to 3035 for consistency
        origin_x, origin_y = transformer.transform(df.iloc[i]['origin_location_lon'], df.iloc[i]['origin_location_lat'])
        dest_x, dest_y = transformer.transform(df.iloc[i]['destination_location_lon'], df.iloc[i]['destination_location_lat'])
        entry_coord = (origin_x, origin_y)  # in 3035
        exit_coord = (dest_x, dest_y)  # in 3035
    else:
        if sorted_points:
            if area_poly.contains(origin_point) and not area_poly.contains(destination_point):
                # Case 1: Origin inside, Destination outside
                origin_x, origin_y = transformer.transform(df.iloc[i]['origin_location_lon'], df.iloc[i]['origin_location_lat'])
                entry_coord = (origin_x, origin_y)  # in 3035
                entry_proj_dist = route_line.project(Point(entry_coord))
                boundary_exit_dist = route_line.project(sorted_points[-1])
                exit_proj_dist = min(route_line.length, boundary_exit_dist + offset_after_exit_m)
                exit_coord = route_line.interpolate(exit_proj_dist).coords[0]  # in 3035
                dist_after_exit = substring(route_line, exit_proj_dist, route_line.length).length
                dist_inbetween = substring(route_line, entry_proj_dist, exit_proj_dist).length

            elif area_poly.contains(destination_point) and not area_poly.contains(origin_point):
                # Case 2: Origin outside, Destination inside
                boundary_entry_dist = route_line.project(sorted_points[0])
                entry_proj_dist = max(0.0, boundary_entry_dist - offset_before_entry_m)
                entry_coord = route_line.interpolate(entry_proj_dist).coords[0]  # in 3035
                dest_x, dest_y = transformer.transform(df.iloc[i]['destination_location_lon'], df.iloc[i]['destination_location_lat'])
                exit_coord = (dest_x, dest_y)  # in 3035
                exit_proj_dist = route_line.project(Point(exit_coord))
                dist_before_entry = substring(route_line, 0, entry_proj_dist).length
                dist_inbetween = substring(route_line, entry_proj_dist, exit_proj_dist).length

            elif not area_poly.contains(origin_point) and not area_poly.contains(destination_point):
                # Case 3: Both outside
                boundary_entry_dist = route_line.project(sorted_points[0])
                entry_proj_dist = max(0.0, boundary_entry_dist - offset_before_entry_m)
                entry_coord = route_line.interpolate(entry_proj_dist).coords[0]  # in 3035
                boundary_exit_dist = route_line.project(sorted_points[-1])
                exit_proj_dist = min(route_line.length, boundary_exit_dist + offset_after_exit_m)
                exit_coord = route_line.interpolate(exit_proj_dist).coords[0]  # in 3035
                dist_before_entry = substring(route_line, 0, entry_proj_dist).length
                dist_after_exit = substring(route_line, exit_proj_dist, route_line.length).length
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
        origin_sim_lon, origin_sim_lat = df.iloc[i]['origin_location_lon'], df.iloc[i]['origin_location_lat']
    else:
        if entry_coord:
            origin_sim_lon, origin_sim_lat = entry_lon, entry_lat

    # destination_sim: if destination inside, use destination location; else use exit point when present
    if area_poly.contains(destination_point):
        destination_sim_lon, destination_sim_lat = df.iloc[i]['destination_location_lon'], df.iloc[i]['destination_location_lat']
    else:
        if exit_coord:
            destination_sim_lon, destination_sim_lat = exit_lon, exit_lat

    return {
        "tour_idx": row_index,
        "origin_location_lon": origin_sim_lon,
        "origin_location_lat": origin_sim_lat,
        "destination_location_lon": destination_sim_lon,
        "destination_location_lat": destination_sim_lat,
        "distance_before_area_entry": dist_before,
        "distance_after_area_exit": dist_after,
        "route_length_in_area": dist_inbetween,
    }


# Process geometry from GraphHopper route data
def process_geometry_for_routes(params, route_infos, df, area_poly, area_boundary, transformer, transformer_reverse, n_workers=10):
    """Process route geometries in parallel using ThreadPoolExecutor."""
    result_rows = []
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(_process_single_route, i, params, route_info, df, area_poly, area_boundary, transformer, transformer_reverse): i
            for i, route_info in enumerate(route_infos)
        }
        
        # Collect results with progress bar
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing routes"):
            result_rows.append(future.result())
    
    return pd.DataFrame(result_rows).set_index("tour_idx")


# Process routes using GraphHopper batch routing
def process_routes_with_graphhopper(params, df, area_poly, area_boundary, transformer, transformer_reverse, graphhopper_url, routing_profile, n_workers=10, batch_size=2000, output_file=None):
    """
    Process all routes using GraphHopper batch routing in manageable batches
    
    Args:
        df: DataFrame with origin and destination coordinates
        area_poly: Simulation area polygon
        area_boundary: Simulation area boundary
        transformer: Coordinate transformer
        graphhopper_url: GraphHopper server URL
        routing_profile: Routing profile (e.g., 'cp_truck_40t')
        n_workers: Number of parallel workers for routing (default 10)
        batch_size: Number of routes to process per batch (default 2000)
        output_file: Optional file path to save results incrementally
    
    Returns:
        Updated DataFrame with route information
    """
    total_routes = len(df)
    num_batches = math.ceil(total_routes / batch_size)
    
    print(f"Processing {total_routes} routes in {num_batches} batches of {batch_size}...")
    
    # Initialize router once
    router = GraphHopperRouter(
        base_url=graphhopper_url, 
        profile=routing_profile, 
        points_encoded=False, 
        instructions=False, 
        calc_points=True,
        elevation=params['enable_elevation_data'],
        details=None, 
        timeout=50, 
        max_workers=n_workers
    )
    
    # Track if this is the first write (for CSV header)
    first_write = True
    
    # Process in batches
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, total_routes)
        
        print(f"\n=== Batch {batch_idx + 1}/{num_batches} (routes {start_idx} to {end_idx-1}) ===")
        
        # Get batch subset
        batch_df = df.iloc[start_idx:end_idx].copy()
        
        # Prepare origin-destination pairs for this batch
        origins = list(zip(batch_df['origin_location_lon'].values, batch_df['origin_location_lat'].values))
        destinations = list(zip(batch_df['destination_location_lon'].values, batch_df['destination_location_lat'].values))
        
        # Route batch with progress bar
        print(f"Routing {len(origins)} OD pairs using GraphHopper with {n_workers} workers...")
        n = len(origins)
        
        # Use router's batch method with progress tracking
        with tqdm(total=n, desc=f"Routing batch {batch_idx + 1}/{num_batches}", unit="route") as pbar:
            route_infos = router.route_batch(
                origins, 
                destinations, 
                progress_callback=lambda x: pbar.update(x)
            )
        
        # Process geometry for this batch
        print(f"Processing route geometries for batch {batch_idx + 1}/{num_batches}...")
        batch_result_df = process_geometry_for_routes(
            params, route_infos, batch_df, area_poly, area_boundary, transformer, transformer_reverse, n_workers=n_workers
        )
        
        # Preserve existing distance values from input
        preserved_before = batch_df['distance_before_area_entry'].copy() if 'distance_before_area_entry' in batch_df.columns else None
        preserved_after = batch_df['distance_after_area_exit'].copy() if 'distance_after_area_exit' in batch_df.columns else None
        
        # Join batch results using tour_idx
        for col in batch_result_df.columns:
            batch_df[col] = batch_result_df[col]
        
        # Add original distances to computed distances where original exists
        if preserved_before is not None:
            preserved_before = pd.to_numeric(preserved_before, errors='coerce')
            has_original = preserved_before.notna()
            batch_df.loc[has_original, 'distance_before_area_entry'] = (
                preserved_before[has_original] + pd.to_numeric(batch_df.loc[has_original, 'distance_before_area_entry'], errors='coerce').fillna(0)
            )

        if preserved_after is not None:
            preserved_after = pd.to_numeric(preserved_after, errors='coerce')
            has_original = preserved_after.notna()
            batch_df.loc[has_original, 'distance_after_area_exit'] = (
                preserved_after[has_original] + pd.to_numeric(batch_df.loc[has_original, 'distance_after_area_exit'], errors='coerce').fillna(0)
            )
        
        # Update passes_simarea boolean
        if 'route_length_in_area' in batch_df.columns:
            batch_df['passes_simarea'] = batch_df['route_length_in_area'].notnull() & (batch_df['route_length_in_area'] > 0)
        else:
            batch_df['passes_simarea'] = False
            
        batch_df['passes_simarea'] = batch_df['passes_simarea'].fillna(False).astype(bool)
        
        # Set distance columns to None where route doesn't pass through simulation area
        not_passing = batch_df['passes_simarea'] == False
        batch_df.loc[not_passing, ['distance_before_area_entry', 'distance_after_area_exit', 'route_length_in_area']] = None

        # Filter out routes that do not pass through the simulation area
        batch_df = batch_df[batch_df['passes_simarea'] == True].copy()
        
        # Save batch to CSV if output file specified
        if output_file:
            mode = 'w' if first_write else 'a'
            header = first_write
            batch_df.to_csv(output_file, mode=mode, header=header, index=False)
            print(f"Saved batch {batch_idx + 1}/{num_batches} to {output_file}")
            first_write = False
        
        # Free memory
        del batch_df
        del batch_result_df
        del route_infos
        gc.collect()
    
    # If output file was used, read back the complete result
    if output_file:
        print(f"\nReading complete results from {output_file}...")
        final_df = pd.read_csv(output_file)
        return final_df
    
    # Otherwise return original df (shouldn't happen in normal flow)
    return df


def get_input_files(params):
    """Load truck traffic flows, NUTS3 regions, and simulation area border from the configured file paths."""
    # Load raw traffic data (original input from create_population.py)
    df_trafficflow_load = pd.read_csv(params["truck_traffic_simarea_input_file"], delimiter=",")

    required_cols = [
        params["traffic_flow_origin_region_col"],
        params["traffic_flow_destination_region_col"],
        params["traffic_flow_num_tours_total_col"],
        params["traffic_flow_num_tours_loaded_col"],
        params["traffic_flow_num_tours_unloaded_col"]
        # params["traffic_flow_identifier_col"],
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
        params["traffic_flow_num_tours_total_col"]: "num_tours_total",
        params["traffic_flow_num_tours_loaded_col"]: "num_tours_loaded",
        params["traffic_flow_num_tours_unloaded_col"]: "num_tours_unloaded"
        # params["traffic_flow_identifier_col"]: "id",
    }, inplace=True)
    
    # If optional routing columns exist, only keep routes that pass through the original area (the previous time this script was run, a specific area was defined)
    if 'passes_simarea' in df_traffic.columns:
        df_global_population = df_traffic[(df_traffic['num_tours_total'] != 0) & (df_traffic['passes_simarea'] == True)].copy()
    else:
        df_global_population = df_traffic[(df_traffic['num_tours_total'] != 0)].copy()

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
    combined_poly = gdf_border_proj[gdf_border_proj["ISO3166-2"].str.lower().isin([s.lower() for s in area_names])].union_all()
    # Keep in EPSG:3035 for accurate geometric operations (intersections, distances)
    gdf_sim_geoseries = gpd.GeoSeries([combined_poly], crs="EPSG:3035")
    del gdf_border_load
    del gdf_border_proj
    gc.collect()

    return df_global_population, gdf_nuts_filtered, gdf_sim_geoseries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Model Initialization', description="Creates lists and preliminary files for the agent simulation.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    # parser.add_argument("--vehicle_profile", required=True, nargs="+", choices=["man_etgx", "daimler_eactros", "volvo_fhelectric", "scania_45r"], help="One or more truck profiles to use.")
    args = parser.parse_args()

    # with open("configs/model_parameters.yaml", 'r') as file:
    with open(args.config, 'r') as file:
        params = yaml.safe_load(file)
    # with open(params["truck_params"], 'r') as truck_file:
    #     truck_params = yaml.safe_load(truck_file)
    # with open(params["battery_properties"], 'r') as battery_file:
    #     battery_params = yaml.safe_load(battery_file)   
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    transformer_reverse = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    # Get the input files and convert them to metric european crs EPSG:3035
    print("Loading input files...")
    df_global_population, gdf_nuts_filtered, gdf_sim_geoseries = get_input_files(params)
    
    print("Routing traffic through simulation area...")
    simulation_area_poly = gdf_sim_geoseries.iloc[0]
    df_truck_flows_simulation = apply_world_area(df_global_population, params, transformer, transformer_reverse, simulation_area_poly, gdf_nuts_filtered)
    
    # Filter to only routes that pass through simulation area
    # df_truck_flows_simulation = df_truck_flows_simulation[df_truck_flows_simulation['passes_simarea'] == True].copy()
    
    # df_truck_flows_simulation.to_csv(utils.find_free_filename(params['truck_traffic_simarea_file_name']), index=False)