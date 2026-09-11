# IMport necessary libraries
import pandas as pd
import math
import numpy as np
from tqdm import tqdm
from shapely.geometry import LineString
from .graphhopper_routing import GraphHopperRouter
from typing import List, Dict, Any
import os
import sys
import ast

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import StationType

def routing_with_graphhopper_batch(
        df,
        router,
        batch_size=2000,
        n_workers=10,
        output_file=None
    ) -> pd.DataFrame:
    """
    Process all routes using GraphHopper batch routing in manageable batches
    
    Args:
        df: DataFrame with origin and destination coordinates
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
    
    # Track if this is the first write (for CSV header)
    first_write = True
    
    # Accumulate batch dataframes if no output file
    accumulated_batches = [] if output_file is None else None
    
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

        # Extract route information from results
        route_points = []
        route_distances = []
        route_times = []
        route_segments = []
        edge_ids = []
        road_environments = []
        route_success = []
        
        for route_info in route_infos:
            failed = route_info is None or (isinstance(route_info, dict) and 'error' in route_info)
            if failed:
                route_points.append(None)
                route_distances.append(None)
                route_times.append(None)
                edge_ids.append(None)
                route_segments.append(None)
                road_environments.append(None)
                route_success.append(False)
            elif isinstance(route_info, list):
                # Multiple alternatives - store one value per alternative
                route_points.append([r.get('route_coordinates') for r in route_info])
                route_distances.append([r.get('total_distance_m') for r in route_info])
                route_times.append([r.get('total_time_ms') for r in route_info])
                edge_ids.append([r.get('edge_ids') for r in route_info])
                road_environments.append([r.get('road_environment') for r in route_info])
                segs_per_alt = []
                for r in route_info:
                    segs = r.get('segments')
                    if segs is not None:
                        segs_per_alt.append([[seg[0], seg[1], seg[2], seg[3] / 1000] for seg in segs])
                    else:
                        segs_per_alt.append(None)
                route_segments.append(segs_per_alt)
                route_success.append(True)
            else:
                # Single route
                route_points.append(route_info.get('route_coordinates'))
                route_distances.append(route_info.get('total_distance_m'))
                route_times.append(route_info.get('total_time_ms'))
                edge_ids.append(route_info.get('edge_ids'))
                road_environments.append(route_info.get('road_environment'))
                segments = route_info.get('segments')
                if segments is not None:
                    route_segments.append([[seg[0], seg[1], seg[2], seg[3] / 1000] for seg in segments])
                else:
                    route_segments.append(None)
                route_success.append(True)
        
        # Add route information to batch dataframe
        batch_df['route_coordinates'] = route_points
        batch_df['route_distance_m'] = route_distances
        batch_df['route_time_ms'] = route_times
        batch_df['edge_ids'] = edge_ids
        batch_df['route_segments'] = route_segments
        batch_df['road_environment'] = road_environments
        batch_df['route_success'] = route_success

        # Save batch to CSV if output file specified
        if output_file:
            mode = 'w' if first_write else 'a'
            header = first_write
            batch_df.to_csv(output_file, mode=mode, header=header, index=False)
            print(f"Saved batch {batch_idx + 1}/{num_batches} to {output_file}")
            first_write = False
        else:
            # Accumulate batch in memory
            accumulated_batches.append(batch_df.copy())
        
        # # Free memory
        # del batch_df
        # del route_infos
        # gc.collect()
    
    # If output file was used, read back the complete result
    if output_file:
        print(f"\nReading complete results from {output_file}...")
        final_df = pd.read_csv(output_file)

        # Parse route_coordinates if stored as strings (from CSV), handling NaN values
        def safe_literal_eval(val):
            """Parse a string as a Python literal, returning None on failure or empty input."""
            if pd.isna(val) or val == '' or val == 'nan':
                return None
            try:
                return ast.literal_eval(val)
            except (ValueError, SyntaxError):
                return None
        
        if final_df['route_coordinates'].dtype == 'object':
            final_df['route_coordinates'] = final_df['route_coordinates'].apply(safe_literal_eval)
        if final_df['route_segments'].dtype == 'object':
            final_df['route_segments'] = final_df['route_segments'].apply(safe_literal_eval)
        if 'edge_ids' in final_df.columns and final_df['edge_ids'].dtype == 'object':
            final_df['edge_ids'] = final_df['edge_ids'].apply(safe_literal_eval)
        if 'road_environment' in final_df.columns and final_df['road_environment'].dtype == 'object':
            final_df['road_environment'] = final_df['road_environment'].apply(safe_literal_eval)

        return final_df
    else:
        # Concatenate accumulated batches
        print(f"\nConcatenating {len(accumulated_batches)} batches...")
        final_df = pd.concat(accumulated_batches, ignore_index=True)
        return final_df


def routing_with_graphhopper_single(
        origin_lon: float,
        origin_lat: float,
        destination_lon: float,
        destination_lat: float,
        router: GraphHopperRouter
    ) -> Dict[str, Any]:
    """
    Process a single route using GraphHopper routing
    
    Args:
        origin_lon: Origin longitude
        origin_lat: Origin latitude
        destination_lon: Destination longitude
        destination_lat: Destination latitude
        router: Initialized GraphHopperRouter instance
        
    Returns:
        Dictionary with route information:
        {
            'route_coordinates': List of [lon, lat, elevation] or encoded string,
            'total_distance_m': float,
            'total_time_ms': float,
            'segments': [[from, to, distance_m, time_s, elevation], ...],
            'success': bool,
            'error': str (if failed)
        }
    """
    # Route single OD pair
    route_info = router.route_single((origin_lon, origin_lat), (destination_lon, destination_lat))
    
    if route_info is None or 'error' in route_info:
        # Route failed
        return {
            'route_coordinates': None,
            'route_distance_m': None,
            'route_time_ms': None,
            'edge_ids': None,
            'route_segments': None,
            'road_environment': None,
            'route_success': False
        }
    
    # Route succeeded - extract and process data
    segments = route_info.get('segments')
    if segments is not None:
        # Convert segment times from ms to seconds
        segments_s = [[seg[0], seg[1], seg[2], seg[3] / 1000] for seg in segments]
    else:
        segments_s = None
    
    return {
        'route_coordinates': route_info.get('route_coordinates'),
        'route_distance_m': route_info.get('route_distance_m'),
        'route_time_ms': route_info.get('route_time_ms'),
        'edge_ids': route_info.get('edge_ids'),
        'route_segments': segments_s,
        'road_environment': route_info.get('road_environment'),
        'route_success': True
    }


# def process_route_with_graphhopper_batch(routes_list: pd.DataFrame, transformer, transformer_reverse, params: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
#     """
#     Process route segments from GraphHopper batch results into structured segment information
    
#     Args:
#         routes_list: DataFrame with route information from routing_with_graphhopper_batch
#         params: Configuration parameters
        
#     Returns:
#         List of route segment lists. Each route is a list of segment dicts with:
#         {
#             'cum_time_in': float,   # Cumulative time at start (seconds)
#             'cum_time_out': float,  # Cumulative time at end (seconds)
#             'cum_dist_in': float,   # Cumulative distance at start (meters)
#             'cum_dist_out': float   # Cumulative distance at end (meters)
#             'stations': List[Dict]   # Charging stations mapped to this segment
#         }
#     """
#     routes_info = []
    
#     for idx, row in routes_list.iterrows():
#         if not row['route_success']:
#             # Failed route - append empty list
#             routes_info.append([])
#             continue
        
#         segments = row['route_segments']
#         coordinates = row['route_coordinates']
        
#         if segments is None or coordinates is None:
#             routes_info.append([])
#             continue
        
#         # Extract lon, lat for LineString (2D)
#         coords_2d = [(coord[0], coord[1]) for coord in coordinates]
#         line_4326 = LineString(coords_2d)
        
#         # Transform LineString to EPSG:3035 for accurate metric distances
#         line_3035 = shapely_transform(transformer.transform, line_4326)
        
#         # Process segments with cumulative values
#         route_segments_info = []
#         cum_time = 0.0
#         cum_dist = 0.0
        
#         for seg_idx, seg in enumerate(segments):
#             # Segments from GraphHopper: [id_in, id_out, distance_m, time_s]
#             id_in, id_out, distance_m, time_s = seg
#             id_in, id_out = int(id_in), int(id_out)
            
#             # Use LineString interpolate to find points at cumulative distances
#             # Clamp distances to line length to avoid errors
#             total_length = line_3035.length
#             dist_in_clamped = min(cum_dist, total_length)
#             dist_out_clamped = min(cum_dist + distance_m, total_length)
            
#             # Interpolate points at these distances
#             point_in = line_3035.interpolate(dist_in_clamped)
#             point_out = line_3035.interpolate(dist_out_clamped)
            
#             # Transform back to EPSG:4326 to match with original coordinates
#             lon_in, lat_in = transformer_reverse.transform(point_in.x, point_in.y)
#             lon_out, lat_out = transformer_reverse.transform(point_out.x, point_out.y)
            
#             # Find closest coordinate points to get elevations
#             def find_closest_coord(lon, lat):
#                 min_dist = float('inf')
#                 closest_idx = 0
#                 for i, coord in enumerate(coordinates):
#                     dist = (coord[0] - lon)**2 + (coord[1] - lat)**2
#                     if dist < min_dist:
#                         min_dist = dist
#                         closest_idx = i
#                 return closest_idx
            
#             idx_in = find_closest_coord(lon_in, lat_in)
#             idx_out = find_closest_coord(lon_out, lat_out)
            
#             # Store as list for memory efficiency: [cum_time_in, cum_time_out, cum_dist_in, cum_dist_out]
#             segment_info = [cum_time, cum_time + time_s, cum_dist, cum_dist + distance_m, []]
            
#             route_segments_info.append(segment_info)
            
#             # Update cumulative values
#             cum_time += time_s
#             cum_dist += distance_m
        
#         routes_info.append(route_segments_info)
    
#     return routes_info


def process_route_with_graphhopper(
        transformer,
        transformer_reverse,
        enable_elevation_data: bool,
        route_coordinates: List[List[float]], 
        route_segments: List[List[float]],
        road_environment: List[List[float]] = None,
        edge_ids: List[int] = None,
        route_geometry_3035 = None
    ) -> List[Dict[str, Any]]:
    """
    Process a single route's segments into structured segment information
    
    Args:
        route_coordinates: List of [lon, lat, elevation] coordinate points
        route_segments: List of segments [[id_in, id_out, distance_m, time_s], ...]
        road_environment: Optional list of road environment details per segment
        route_geometry_3035: Optional pre-transformed LineString in EPSG:3035 (for performance)
        edge_ids: Optional list of edge IDs corresponding to route segments
        
    Returns:
        List of segments, where each segment is a list:
        [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, stations]
        Indices: 0=seg_idx, 1=edge_id, 2=cum_time_in(s), 3=cum_time_out(s), 4=cum_dist_in(m), 5=cum_dist_out(m), 
                 6=elevation_in(m), 7=elevation_out(m), 8=stations
    """
    if route_segments is None:
        return []
    
    # Build ferry lookup: determine which coordinate index ranges are ferries
    # road_environment format: [[from_idx, to_idx, environment_type], ...]
    ferry_ranges = []
    if road_environment is not None:
        for env_segment in road_environment:
            if len(env_segment) >= 3 and env_segment[2] == "ferry":
                ferry_ranges.append((int(env_segment[0]), int(env_segment[1])))
    
    # Helper function to check if a segment overlaps with any ferry range
    def is_ferry_segment(id_in: int, id_out: int) -> bool:
        """Check if segment [id_in, id_out) overlaps with any ferry range"""
        for ferry_start, ferry_end in ferry_ranges:
            # Check for any overlap: segment overlaps if id_in < ferry_end AND id_out > ferry_start
            if id_in < ferry_end and id_out > ferry_start:
                return True
        return False
    
    if enable_elevation_data:
        # Always extract coords_2d for downstream use
        coords_2d = [(coord[0], coord[1]) for coord in route_coordinates]
        # Use pre-transformed geometry if provided, otherwise transform now using transformer
        if route_geometry_3035 is not None:
            line_3035 = route_geometry_3035
            # extract coordinates already in EPSG:3035 from provided geometry
            coords_3035 = list(line_3035.coords)
        else:
            # Transform all coordinates to EPSG:3035 using the provided transformer
            coords_3035 = [transformer.transform(lon, lat) for lon, lat in coords_2d]
            line_3035 = LineString(coords_3035)
        # Pre-extract elevations for faster lookup
        elevations = [coord[2] if len(coord) > 2 else 0.0 for coord in route_coordinates]

        # Work in projected coordinates (meters) for nearest-neighbor distance
        coords_3035_array = np.array(coords_3035)

    # Helper function to find closest coordinate and get elevation (uses meters)
    def get_elevation_at_point(x, y):
        """Return the elevation at the given EPSG:3035 coordinate by nearest-neighbor lookup."""
        dists = (coords_3035_array[:, 0] - x)**2 + (coords_3035_array[:, 1] - y)**2
        # dists = (coords_3035_array[last_idx:len(coords_3035_array)-1, 0] - x)**2 + (coords_3035_array[last_idx:len(coords_3035_array)-1, 1] - y)**2
        closest_idx = np.argmin(dists)
        return elevations[closest_idx]
    
    # Process segments with cumulative values
    route_segments_info = []
    cum_time = 0.0
    cum_dist = 0.0
    seg_idx = 0

    for seg in route_segments:
        # Segments: [id_in, id_out, distance_m, time_s]
        id_in, id_out, distance_m, time_s = seg
        id_in, id_out = int(id_in), int(id_out)

        seg_edge_id = edge_ids[seg_idx] if edge_ids is not None and seg_idx < len(edge_ids) else None
        
        no_road_driving = False
        # Set distance to 0.0 for ferry segments
        if is_ferry_segment(id_in, id_out):
            # distance_m = 0.0
            no_road_driving = True
        
        if enable_elevation_data:
            # Use LineString interpolate to find points at cumulative distances
            total_length = line_3035.length
            dist_in_clamped = min(cum_dist, total_length)
            dist_out_clamped = min(cum_dist + distance_m, total_length)
            # Interpolate points at these distances (in EPSG:3035)
            point_in_3035 = line_3035.interpolate(dist_in_clamped)
            point_out_3035 = line_3035.interpolate(dist_out_clamped)
            # Get elevations at segment endpoints
            elevation_in = get_elevation_at_point(point_in_3035.x, point_in_3035.y)
            elevation_out = get_elevation_at_point(point_out_3035.x, point_out_3035.y)
            # Transform points back to EPSG:4326 using transformer
            # lon_in, lat_in = transformer_reverse.transform(point_in_3035.x, point_in_3035.y)
            # lon_out, lat_out = transformer_reverse.transform(point_out_3035.x, point_out_3035.y)
        else:
            elevation_in = 0.0
            elevation_out = 0.0
            # Transform points back to EPSG:4326 using transformer
            # lon_in, lat_in = transformer_reverse.transform(point_in_3035.x, point_in_3035.y)
            # lon_out, lat_out = transformer_reverse.transform(point_out_3035.x, point_out_3035.y)
        
        # Store as list for memory efficiency: [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, no_road_driving, stations]
        segment_info = [seg_idx, seg_edge_id, cum_time, cum_time + time_s, cum_dist, cum_dist + distance_m, elevation_in, elevation_out, no_road_driving, []]
        
        route_segments_info.append(segment_info)
        
        # Update cumulative values
        cum_time += time_s
        cum_dist += distance_m
        seg_idx += 1
    
    return route_segments_info

# def map_stations_to_segments(segments: Sequence[Sequence[Any]], stations: List[Any]):
#     # build array of segment right-hand cumulative distances
#     cum_out = np.array([seg[4] for seg in segments], dtype=float)  # cum_dist_out
#     cum_in = np.array([seg[3] for seg in segments], dtype=float)   # cum_dist_in

#     # ensure stations are numeric and sort by distance
#     def get_d(st):
#         d = st[3] if not isinstance(st, dict) else st.get('dist_along_route', None)
#         return float(d) if d is not None else np.nan
#     stations_sorted = sorted(stations, key=get_d)

#     # prepare output copy of segments (shallow copy of lists)
#     segs_out = [list(seg) for seg in segments]
#     for i in range(len(segs_out)):
#         if len(segs_out[i]) <= 11:
#             segs_out[i] = segs_out[i] + [[]]  # ensure stations list exists

#     # vectorized mapping using searchsorted
#     dists = np.array([get_d(s) for s in stations_sorted], dtype=float)
#     # index = first cum_out >= d  -> gives candidate segment
#     idxs = np.searchsorted(cum_out, dists, side='right')
#     # clamp indices to valid range
#     idxs = np.clip(idxs, 0, len(segs_out)-1)

#     for st, idx in zip(stations_sorted, idxs):
#         d = get_d(st)
#         seg = segs_out[idx]
#         # check if d inside segment bounds, else skip or attach to nearest segment
#         if seg[3] <= d <= seg[4]:
#             span = seg[4] - seg[3]
#             frac = (d - seg[3]) / span if span > 0 else 0.0
#             time_span = seg[2] - seg[1]
#             time_at = seg[1] + frac * time_span
#             # create new station annotation (don't mutate original)
#             if isinstance(st, dict):
#                 new_st = dict(st)
#                 new_st.update({'time_along_route_s': time_at, 'fraction_on_segment': frac})
#             else:
#                 new_st = list(st)
#                 # ensure fields 4 and 5 exist
#                 if len(new_st) <= 5:
#                     new_st = new_st + [None] * (6 - len(new_st))
#                 new_st[4] = time_at
#                 new_st[5] = frac
#             seg[11].append(new_st)

#     return segs_out


def map_stations_to_segments(segments, stations, station_type=StationType.public_cpo.value):
    """Map charging stations to route segments.
    Segment format: [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, no_road_driving, stations]
    Indices: 0=seg_idx, 1=edge_id, 2=cum_time_in, 3=cum_time_out, 4=cum_dist_in, 5=cum_dist_out, 6=elevation_in, 7=elevation_out, 8=no_road_driving, 9=stations
    Station/parking lot format (list): [id, lat, lon, dist_along_route, time_along_route_s,
    fraction_on_segment, detour_time, detour_distance, type, detour_time_back, detour_distance_back]
    Indices: 0=id, 1=lat, 2=lon, 3=dist_along_route, 4=time_along_route_s, 5=fraction_on_segment,
    6=detour_time, 7=detour_distance, 8=type (cpo=1 or parking_lot=0), 9=detour_time_back,
    10=detour_distance_back

    Indices 6/7 are the leg from the route to the station, 9/10 the leg back onto the route. They
    are asymmetric in general (exit and re-entry ramps differ), so the return leg is carried
    explicitly rather than reconstructed by doubling the outbound one. The back-leg fields are
    appended after `type` on purpose, so every existing index-based read of 0..8 stays valid.

    `stations` is the candidate array from find_charging_stations_along_route:
    [id, lon, lat, dist_along_route, detour_time, detour_distance, detour_time_back,
    detour_distance_back].

    Each touched segment's station list is left sorted by dist_along_route. That matters because
    this function is called twice per route - once for charging stations, once for parking lots -
    onto the same segment objects, so appending alone would leave a segment as
    [cpos..., parkings...]: each group ordered, but not merged. bet_charging_reachability walks a
    segment's stations in sequence and emits them to passed_charging_stations in that order, and
    the planners read consecutive rows as consecutive stops along the route - the DP's
    `mainline_dt = stations[i+1, 3] - stations[i, 3]` and
    `drive_soc_steps = set_soc_index(stations[i, 4] - stations[i+1, 4])`. An unmerged list makes
    both negative wherever a parking lot sits just behind a charging station, crediting the HOS
    clocks and the battery for driving instead of charging them (measured before this sort: 0.9% of
    consecutive pairs stepped backwards, worst -792 m, a third of agents affected). Harmless while
    every detour was zero, not once the legs are real.
    """
    seg_idx = 0
    n = len(segments)

    if stations is None or n == 0:
        return segments

    dists_stations = np.array([s[3] for s in stations], dtype=float)
    dist_seg_out = np.array([seg[5] for seg in segments], dtype=float)  # cum_dist_out

    idxs = np.searchsorted(dist_seg_out, dists_stations, side='left')
    idxs = np.clip(idxs, 0, n - 1)

    touched_segments = set()

    for s in range(len(stations)):
        d = stations[s][3]  # dist_along_route
        t_detour = float(stations[s][4])         # time detour, route -> station
        d_detour = float(stations[s][5])         # distance detour, route -> station
        t_detour_back = float(stations[s][6])    # time detour, station -> route
        d_detour_back = float(stations[s][7])    # distance detour, station -> route
        seg_idx = idxs[s]

        if seg_idx == n:
            continue  # station beyond route end

        seg = segments[seg_idx]
        
        if seg[4] <= d <= seg[5]:  # cum_dist_in <= d <= cum_dist_out
            # fraction within segment
            dist_span = seg[5] - seg[4]  # cum_dist_out - cum_dist_in
            f = (d - seg[4]) / dist_span if dist_span > 0 else 0.0  # (d - cum_dist_in) / dist_span

            # interpolate arrival time
            time_span = seg[3] - seg[2]  # cum_time_out - cum_time_in
            # compute time and fraction station location
            time_at = float(seg[2] + f * time_span)
            frac = float(f)

            sid = int(stations[s][0])
            lon = float(stations[s][1])
            lat = float(stations[s][2])

            st = [sid, lat, lon, d, time_at, frac, t_detour, d_detour, station_type, t_detour_back, d_detour_back]  # station info with mapping details
            # attach copied station to segment
            seg[9].append(st)
            touched_segments.add(seg_idx)

    # Re-merge by position along the route (see docstring). Only the segments this call appended
    # to need it, and fewer than 5% of a route's segments carry any station at all.
    for seg_idx in touched_segments:
        stations_on_segment = segments[seg_idx][9]
        if len(stations_on_segment) > 1:
            stations_on_segment.sort(key=lambda st: st[3])

    return segments