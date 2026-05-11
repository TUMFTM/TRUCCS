import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
import csv
import io
import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def build_station_map_forth(stations, router, time_limit=180):
    """Build a mapping of route edge IDs to reachable station IDs using reverse-flow SPT queries."""
    station_reachability_forth = {}
    for station in stations:
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse_flow=True,
            time_limit=time_limit,
            columns=('edge_id', 'longitude', 'latitude')
        )
        
        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid_value = row.get('edge_id', row.get('edgeId'))
            lon_value = row.get('longitude', row.get('lon'))
            lat_value = row.get('latitude', row.get('lat'))
            if eid_value is None or lon_value is None or lat_value is None:
                raise KeyError(f"Unexpected SPT CSV header: {reader.fieldnames}")

            eid = int(eid_value)
            lon = float(lon_value)
            lat = float(lat_value)
            if eid not in station_reachability_forth:
                station_reachability_forth[eid] = {
                    'edge_lon': lon,
                    'edge_lat': lat,
                    'station_ids': set()
                }
            station_reachability_forth[eid]['station_ids'].add(station['id'])
    return station_reachability_forth

def build_station_map_back(stations, router, time_limit=180):
    """Build a mapping of route edge IDs to reachable station IDs using forward-flow SPT queries."""
    station_reachability_back = {}
    for station in stations:
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse_flow=False,
            time_limit=time_limit,
            columns=('edge_id', 'longitude', 'latitude')
        )
        
        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid_value = row.get('edge_id', row.get('edgeId'))
            lon_value = row.get('longitude', row.get('lon'))
            lat_value = row.get('latitude', row.get('lat'))
            if eid_value is None or lon_value is None or lat_value is None:
                raise KeyError(f"Unexpected SPT CSV header: {reader.fieldnames}")

            eid = int(eid_value)
            lon = float(lon_value)
            lat = float(lat_value)
            if eid not in station_reachability_back:
                station_reachability_back[eid] = {
                    'edge_lon': lon,
                    'edge_lat': lat,
                    'station_ids': set()
                }
            station_reachability_back[eid]['station_ids'].add(station['id'])
    return station_reachability_back


def station_candidates_along_route(route_edge_ids, station_reachability_forth, station_reachability_back, stations_np, router, calculate_detour=True):
    """Return candidate stations reachable from any edge on the route using pre-built SPT reachability maps."""
    if stations_np is None or len(stations_np) == 0:
        return None

    found_station_ids_forth = set()
    found_station_ids_back = set()

    found_stations_forth = {}
    found_stations_back = {}

    # Validate route_edge_ids
    if route_edge_ids is None or not hasattr(route_edge_ids, '__iter__') or isinstance(route_edge_ids, str):
        print(f"Warning: Invalid route_edge_ids: {type(route_edge_ids)}. Returning empty results.")
        return None
    
    get_forth = station_reachability_forth.get
    get_back = station_reachability_back.get

    for eid in route_edge_ids:
        try:
            eid_int = int(eid)
        except (ValueError, TypeError):
            continue

        s_forth = get_forth(eid_int)
        if s_forth:
            found_station_ids_forth.update(s_forth['station_ids'])
            for s_id in s_forth['station_ids']:
                found_stations_forth.setdefault(s_id, set()).add(eid_int)

        s_back = get_back(eid_int)
        if s_back:
            found_station_ids_back.update(s_back['station_ids'])
            for s_id in s_back['station_ids']:
                found_stations_back.setdefault(s_id, set()).add(eid_int)
            # found_edge_ids_back.add(eid_int)

    # Take intersection of forth and back reachable stations to ensure they are along the route
    found_station_ids = found_station_ids_forth & found_station_ids_back

    # Keep only stations that are reachable in both directions.
    found_stations_forth = {
        s_id: edge_ids for s_id, edge_ids in found_stations_forth.items() if s_id in found_station_ids
    }
    found_stations_back = {
        s_id: edge_ids for s_id, edge_ids in found_stations_back.items() if s_id in found_station_ids
    }
    
    if not found_station_ids:
        return None

    station_ids = stations_np[:, 0]
    mask = np.isin(station_ids, list(found_station_ids))
    stations_np_update = stations_np[mask]

    # Calculate the minimal detour to the each station from the route using the reachable edges in both directions
    if router is None:
        print("Warning: Router is None. Cannot calculate detour times. Returning stations without detour times.")
        # Create output numpy array from stations_np_update with detour time set to NaN.
        output_array = []
        for station in stations_np_update:
            s_id = station[0]
            if s_id in found_station_ids:
                output_array.append([s_id, station[1], station[2], station[3], station[4], np.nan, np.nan])
        return np.array(output_array)
    
    detour_times, detour_distance = calculate_shortest_detour(
        router=router,
        stations_np_update=stations_np_update,
        station_reachability_forth=station_reachability_forth,
        station_reachability_back=station_reachability_back,
        found_stations_forth=found_stations_forth,
        found_stations_back=found_stations_back,
        calculate_detour=calculate_detour
    )

    # Create output numpy array from stations_np_update and detour_times
    detour_times_dict = dict(detour_times)
    detour_distance_dict = dict(detour_distance)
    output_array = []
    for station in stations_np_update:
        s_id = station[0]
        if s_id in detour_times_dict:
            output_array.append([s_id, station[1], station[2], station[3], station[4], detour_times_dict.get(s_id, float('inf')), detour_distance_dict.get(s_id, float('inf'))])

    if not output_array:
        return None

    return np.array(output_array)


def calculate_shortest_detour(router, stations_np_update, station_reachability_forth, station_reachability_back, found_stations_forth, found_stations_back, calculate_detour=True):
    """Compute the shortest detour time to each candidate station using closest reachable route edges (includes both ways to the CPO and back to the route)."""
    # Calculate the shortest detour time for each candidate station based on the reachable edges in both directions
    # Only take the lon and lat from found_edge_ids_forth and found_edge_ids_back to calculate detour time, as they represent the actual edges along the route that are reachable from the station
    
    detour_times = []
    detour_distance = []
    if not calculate_detour:
        return [(station_id, np.nan) for station_id in stations_np_update[:, 0]]
    
    for station in stations_np_update:
        station_id = station[0]
        station_detour_time_forth = float('inf')
        station_detour_time_back = float('inf')
        station_detour_distance_forth = float('inf')
        
        # Align station id dtype with lookup dict keys.
        if station_id in found_stations_forth:
            station_key_forth = station_id
        else:
            try:
                station_key_forth = int(station_id)
            except (TypeError, ValueError):
                station_key_forth = station_id

        if station_id in found_stations_back:
            station_key_back = station_id
        else:
            try:
                station_key_back = int(station_id)
            except (TypeError, ValueError):
                station_key_back = station_id

        # Forth calculation: Get the closest reachable edge, that is on the route and within the time limit and calculate the detour time from the edge to that station
        found_edge_ids_forth = found_stations_forth.get(station_key_forth, set())
        if found_edge_ids_forth:
            origins = [
                (station_reachability_forth[eid]['edge_lon'], station_reachability_forth[eid]['edge_lat'])
                for eid in found_edge_ids_forth
            ]
            destinations = [(station[1], station[2])] * len(found_edge_ids_forth)  # station lon, lat

            route_infos = router.route_batch(
                origins,
                destinations,
                progress_callback=None
            )

            if not route_infos:
                route_infos = []

            # Only take the minimum detour time from all reachable edges in the forth direction and extract the corresponding distance as well.
            if route_infos:
                valid_route_infos_forth = [
                    route_info
                    for route_info in route_infos
                    if isinstance(route_info, dict) and 'error' not in route_info
                ]
                if valid_route_infos_forth:
                    # print(f"Station {station_id}: Valid detour times forth: {valid_times_forth}")
                    # print(f"Station {station_id}: Corresponding edge IDs forth: {found_edge_ids_forth}")
                    best_route_info_forth = min(valid_route_infos_forth, key=lambda r: r.get('total_time_ms', float('inf')))
                    detour_time_forth = best_route_info_forth.get('total_time_ms', float('inf')) / 1000.0  # Convert ms to seconds
                    detour_distance_forth = best_route_info_forth.get('total_distance_m', float('inf'))
                    if detour_time_forth < station_detour_time_forth:
                        station_detour_time_forth = detour_time_forth
                        station_detour_distance_forth = detour_distance_forth

        station_detour_time = station_detour_time_forth * 2.0  # Approximate total detour time by doubling the forth detour time, since we only calculate the forth direction for performance reasons.
        station_detour_distance = station_detour_distance_forth * 2.0  # Approximate total detour distance by doubling the forth detour distance, since we only calculate the forth direction for performance reasons.
        detour_times.append((station_id, station_detour_time))
        detour_distance.append((station_id, station_detour_distance))

    return detour_times, detour_distance


def find_charging_stations_along_route(route_edge_ids, route_coordinates, stations_np, station_reachability_forth, station_reachability_back, route_geometry_3035=None, router=None, calculate_detour=True) -> np.ndarray:
    """Return all charging stations reachable as a detour from the given route with their detour times."""
    if route_geometry_3035 is not None:
        # Use pre-transformed geometry if provided
        route_line_meters = route_geometry_3035
    else:
        # Create GeoDataFrame with route line and transform to EPSG:3035
        route_coordinates = [(coord[0], coord[1]) for coord in route_coordinates] # (lon, lat)
        gdf_route = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[LineString(route_coordinates)]).to_crs(epsg=3035)
        route_line_meters = gdf_route.geometry.iloc[0]
    
    # Build station map
    # station_reachability = build_station_map(stations=station_df.to_dict('records'), router=router)

    # Get station candidates within buffer
    candidates = station_candidates_along_route(
        route_edge_ids=route_edge_ids,
        station_reachability_forth=station_reachability_forth,
        station_reachability_back=station_reachability_back,
        stations_np=stations_np,
        router=router,
        calculate_detour=calculate_detour
    )

    # Distance calculation
    if candidates is not None and len(candidates) > 0:
        dist_along_route = np.array(
            [route_line_meters.project(Point(xi, yi))
              for xi, yi in zip(candidates[:, 3], candidates[:, 4])
        ])
        
        # Remove transformed coordinates
        candidates = np.delete(candidates, [3, 4], axis=1)
        # Add distance along route as new column in column 3 (after id, lon, lat)
        candidates = np.insert(candidates, 3, dist_along_route, axis=1)
        # Convert detour time to seconds
        candidates[:, 4] = candidates[:, 4]
        # candidates = np.column_stack((candidates, dist_along_route))
        # Sort by distance along route
        sorted_indices = np.argsort(candidates[:, 3])   # Sort by the new distance column
        candidates = candidates[sorted_indices]

        # Keep numeric array [id, lon, lat, dist] (float dtype) for performance
        candidates = candidates.astype(float)

    else:
        candidates = None

    return candidates


def find_charging_stations_along_route_fast(route_edge_ids, route_line_3035, station_reachability, df_stations_transformed):
    """
    Optimized version that uses pre-transformed geometries to avoid repeated coordinate transformations.
    
    Args:
        route_edge_ids: List of edge IDs along the route
        route_line_3035: Pre-transformed LineString geometry in EPSG:3035
        station_reachability: Pre-built station reachability map
        df_stations_transformed: DataFrame with pre-transformed station coordinates (includes geometry_3035 column)
    
    Returns:
        DataFrame with stations along route, including dist_along_route
    """
    # Get station candidates within buffer
    candidates = station_candidates_along_route(
        route_edge_ids=route_edge_ids,
        station_reachability=station_reachability,
        station_df=df_stations_transformed
    )
    
    # Distance calculation and sort by detour time
    if not candidates.empty:
        # Use pre-transformed geometries
        candidates = candidates.copy()
        candidates['dist_along_route'] = candidates['geometry_3035'].apply(
            lambda p: route_line_3035.project(p)
        )
        
        # Sort and finalize
        df_final = candidates[['id', 'lon', 'lat', 'dist_along_route']].sort_values(by='dist_along_route').reset_index(drop=True)
    else:
        df_final = pd.DataFrame()
    
    return df_final
