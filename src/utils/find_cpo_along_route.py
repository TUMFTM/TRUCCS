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
    station_reachability_forth = {}
    for station in stations:
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse_flow=True,
            time_limit=time_limit,
            columns="edge_id"
        )
        
        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid = int(row['edge_id'])
            if eid not in station_reachability_forth:
                station_reachability_forth[eid] = set()
            station_reachability_forth[eid].add(station['id'])
    return station_reachability_forth

def build_station_map_back(stations, router, time_limit=180):
    station_reachability_back = {}
    for station in stations:
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse_flow=False,
            time_limit=time_limit,
            columns="edge_id"
        )
        
        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid = int(row['edge_id'])
            if eid not in station_reachability_back:
                station_reachability_back[eid] = set()
            station_reachability_back[eid].add(station['id'])
    return station_reachability_back


def station_candidates_along_route(route_edge_ids, station_reachability_forth, station_reachability_back, stations_np):
    if stations_np is None or len(stations_np) == 0:
        return None

    found_station_ids_forth = set()
    found_station_ids_back = set()
    # Validate route_edge_ids
    if route_edge_ids is None or not hasattr(route_edge_ids, '__iter__') or isinstance(route_edge_ids, str):
        print(f"Warning: Invalid route_edge_ids: {type(route_edge_ids)}. Returning empty results.")
        return None
    
    # for eid in route_edge_ids:
    #     try:
    #         # Convert to int for consistent comparison with station_reachability keys
    #         eid_int = int(eid)
    #         # Only consider stations that are reachable in both directions (forth and back) to ensure they are truly along the route
    #         if eid_int in station_reachability_forth:
    #             # This segment is within x mins to these stations
    #             found_station_ids_forth.update(station_reachability_forth[eid_int])
    #         if eid_int in station_reachability_back:
    #             # This segment is within x mins from these stations
    #             found_station_ids_back.update(station_reachability_back[eid_int])
    #     except (ValueError, TypeError):
    #         # Skip invalid edge IDs
    #         continue
    get_forth = station_reachability_forth.get
    get_back = station_reachability_back.get

    for eid in route_edge_ids:
        try:
            eid_int = int(eid)
        except (ValueError, TypeError):
            continue

        s_forth = get_forth(eid_int)
        if s_forth:
            found_station_ids_forth.update(s_forth)

        s_back = get_back(eid_int)
        if s_back:
            found_station_ids_back.update(s_back)

    # Take intersection of forth and back reachable stations to ensure they are along the route
    found_station_ids = found_station_ids_forth & found_station_ids_back
    
    if not found_station_ids:
        return None

    station_ids = stations_np[:, 0]
    mask = np.isin(station_ids, list(found_station_ids))
    return stations_np[mask]

    # # Return the station records as a DataFrame
    # # if found_station_ids:
    # #     return station_df[station_df['id'].isin(found_station_ids)].copy()
    # # Adapt for numpy array input and return numpy array
    # if found_station_ids:
    #     mask = [station[0] in found_station_ids for station in stations_np]
    #     filtered_stations = stations_np[mask]
    #     return filtered_stations
    # else:
    #     return None



def find_charging_stations_along_route(route_edge_ids, route_coordinates, stations_np, station_reachability_forth, station_reachability_back, route_geometry_3035=None) -> np.ndarray:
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
        stations_np=stations_np
    )
    
    # Distance calculation and sort by detour time
    if candidates is not None and len(candidates) > 0:
        dist_along_route = np.array(
            [route_line_meters.project(Point(xi, yi))
              for xi, yi in zip(candidates[:, 3], candidates[:, 4])
        ])
        
        candidates = np.column_stack((candidates, dist_along_route))
        # Remove transformed coordinates
        candidates = np.delete(candidates, [3, 4], axis=1)
        # Sort by distance along route
        sorted_indices = np.argsort(candidates[:, -1])
        candidates = candidates[sorted_indices]

        # Keep numeric array [id, lon, lat, dist] (float dtype) for performance
        candidates = candidates.astype(float)
    else:
        candidates = None

    #     # project stations (x, y) onto route line to get distance along route
    #     station_points = [Point(x, y) for x, y in zip(candidates[:,3], candidates[:,4])]



    #     # If stations already contain pre-transformed geometry (geometry_3035), use it
    #     if 'geometry_3035' in candidates.columns:
    #         candidates = candidates.copy()
    #         candidates['dist_along_route'] = candidates['geometry_3035'].apply(lambda p: route_line_meters.project(p))
    #         df_final = candidates.sort_values(by='dist_along_route').reset_index(drop=True)
    #     else:
    #         # Create GeoDataFrame with station points and transform to EPSG:3035
    #         gdf_candidates = gpd.GeoDataFrame(
    #             candidates,
    #             geometry=gpd.points_from_xy(candidates['lon'], candidates['lat']),
    #             crs="EPSG:4326"
    #         ).to_crs(epsg=3035)

    #         # Calculate distance along route for each station
    #         candidates['dist_along_route'] = gdf_candidates.geometry.apply(
    #             lambda p: route_line_meters.project(p)
    #         )

    #         # Sort and finalize
    #         df_final = candidates.sort_values(by='dist_along_route').reset_index(drop=True)
    # else:
    #     df_final = pd.DataFrame()
    
    # # Remove geometry column if exists
    # if 'geometry_3035' in df_final.columns:
    #     df_final = df_final.drop(columns=['geometry_3035'])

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
