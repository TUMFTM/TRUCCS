import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
import csv
import io
import sys
import os
import numpy as np
from collections import defaultdict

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


def station_candidates_along_route(route_edge_ids, station_reachability_forth, station_reachability_back, stations_np, router, calculate_detour=True, max_detour_time=0.0):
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
                output_array.append([s_id, station[1], station[2], station[3], station[4], np.nan, np.nan, np.nan, np.nan])  # Add NaN for detour time, distance, and origin coordinates
        return np.array(output_array)
    
    detour_times, detour_distance, station_origins_lon, station_origins_lat = calculate_shortest_detour(
        router=router,
        stations_np_update=stations_np_update,
        station_reachability_forth=station_reachability_forth,
        station_reachability_back=station_reachability_back,
        found_stations_forth=found_stations_forth,
        found_stations_back=found_stations_back,
        calculate_detour=calculate_detour,
        max_detour_time=max_detour_time
    )

    # Create output numpy array from stations_np_update and detour_times
    detour_times_dict = dict(detour_times)
    detour_distance_dict = dict(detour_distance)
    station_origins_lon_dict = dict(station_origins_lon)
    station_origins_lat_dict = dict(station_origins_lat)

    output_array = []
    for station in stations_np_update:
        s_id = station[0]
        if s_id in detour_times_dict:
            output_array.append([s_id, station[1], station[2], station[3], station[4], detour_times_dict.get(s_id, 0.0), detour_distance_dict.get(s_id, 0.0), station_origins_lon_dict.get(s_id, float('inf')), station_origins_lat_dict.get(s_id, float('inf'))])

    if not output_array:
        return None

    return np.array(output_array)


def calculate_shortest_detour(router, stations_np_update, station_reachability_forth, station_reachability_back, found_stations_forth, found_stations_back, calculate_detour=True, max_detour_time=0.0):
    """Compute the shortest detour time to each candidate station using closest reachable route edges (includes both ways to the CPO and back to the route)."""
    station_ids = stations_np_update[:, 0]

    if not calculate_detour:
        detour_times = [(s_id, max_detour_time) for s_id in station_ids]
        detour_distance = [(s_id, max_detour_time * 72 / 3.6) for s_id in station_ids]
        station_origins_lon = [(s_id, float('inf')) for s_id in station_ids]
        station_origins_lat = [(s_id, float('inf')) for s_id in station_ids]
        return detour_times, detour_distance, station_origins_lon, station_origins_lat

    # Collect all OD pairs for every station in one pass so we can issue
    # a single route_batch call instead of one call per station.
    all_origins = []
    all_destinations = []
    pair_station_ids = []

    for station in stations_np_update:
        station_id = station[0]
        try:
            station_key = station_id if station_id in found_stations_forth else int(station_id)
        except (TypeError, ValueError):
            station_key = station_id

        for eid in found_stations_forth.get(station_key, set()):
            edge = station_reachability_forth.get(eid)
            if edge is None:
                continue
            all_origins.append((edge['edge_lon'], edge['edge_lat']))
            all_destinations.append((station[1], station[2]))
            pair_station_ids.append(station_id)

    # Single parallelised batch call across all stations and all their candidate edges.
    all_route_infos = router.route_batch(all_origins, all_destinations, progress_callback=None) if all_origins else []

    # Group results back by station id.
    station_route_infos: dict = defaultdict(list)
    for route_info, s_id in zip(all_route_infos, pair_station_ids):
        station_route_infos[s_id].append(route_info)

    detour_times = []
    detour_distance = []
    station_origins_lon = []
    station_origins_lat = []

    for station in stations_np_update:
        station_id = station[0]
        valid = [r for r in station_route_infos.get(station_id, []) if isinstance(r, dict) and 'error' not in r]

        if valid:
            best = min(valid, key=lambda r: r.get('total_time_ms', 0.0))
            d_time = best.get('total_time_ms', 0.0) / 1000.0
            d_dist = best.get('total_distance_m', 0.0)
            o_lon = best.get('origin_lon', float('inf'))
            o_lat = best.get('origin_lat', float('inf'))
        else:
            d_time = 0.0
            d_dist = 0.0
            o_lon = float('inf')
            o_lat = float('inf')

        detour_times.append((station_id, d_time))
        detour_distance.append((station_id, d_dist))
        station_origins_lon.append((station_id, o_lon))
        station_origins_lat.append((station_id, o_lat))

    return detour_times, detour_distance, station_origins_lon, station_origins_lat


def find_charging_stations_along_route(route_edge_ids, route_coordinates, stations_np, station_reachability_forth, station_reachability_back, route_geometry_3035=None, router=None, calculate_detour=True, max_detour_time=0.0) -> np.ndarray:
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
        calculate_detour=calculate_detour,
        max_detour_time=max_detour_time
    )

    # Distance calculation
    if candidates is not None and len(candidates) > 0:
        if calculate_detour:
            # Tours, that have infinity as origin coordinates, should be calculated with the station coordinates
            dist_along_route = np.array([
                route_line_meters.project(Point(sx, sy)) if np.isinf(ox) or np.isinf(oy)
                else route_line_meters.project(Point(ox, oy))
                for sx, sy, ox, oy in zip(candidates[:, 3], candidates[:, 4], candidates[:, 7], candidates[:, 8])
            ])
        else:
            dist_along_route = np.array([route_line_meters.project(Point(xi, yi)) for xi, yi in zip(candidates[:, 3], candidates[:, 4])])  # Use station coordinates for distance calculation if detour is not calculated
        
        # Remove transformed coordinates
        candidates = np.delete(candidates, [3, 4, 7, 8], axis=1)
        # Add distance along route as new column in column 3 (after id, lon, lat) -> final format: [id, lon, lat, dist_along_route, detour_time, detour_distance]
        candidates = np.insert(candidates, 3, dist_along_route, axis=1)
        # candidates = np.column_stack((candidates, dist_along_route))
        # Sort by distance along route
        sorted_indices = np.argsort(candidates[:, 3])   # Sort by the new distance column
        candidates = candidates[sorted_indices]

        # Keep numeric array [id, lon, lat, dist] (float dtype) for performance
        candidates = candidates.astype(float)

    else:
        candidates = None

    return candidates