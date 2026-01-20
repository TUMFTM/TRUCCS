import requests
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
from pyproj import Transformer
import csv
import io
import gc
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# station_reachability = { edge_id: {station_id_1, station_id_2} }
station_reachability = {}

def build_station_map(stations, router, time_limit=180):
    for station in stations:
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse=True,
            time_limit=time_limit,
            columns="edge_id"
        )
        
        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid = int(row['edge_id'])
            if eid not in station_reachability:
                station_reachability[eid] = set()
            station_reachability[eid].add(station['id'])
    return station_reachability


def station_candidates_along_route(route_edge_ids, station_reachability, station_df):
    # Using a set for O(1) lookup speed
    found_station_ids = set()
    # Validate route_edge_ids
    if route_edge_ids is None or not hasattr(route_edge_ids, '__iter__') or isinstance(route_edge_ids, str):
        print(f"Warning: Invalid route_edge_ids: {type(route_edge_ids)}. Returning empty results.")
        return pd.DataFrame()
    
    for eid in route_edge_ids:
        try:
            # Convert to int for consistent comparison with station_reachability keys
            eid_int = int(eid)
            if eid_int in station_reachability:
                # This segment is within x mins of these stations
                found_station_ids.update(station_reachability[eid_int])
        except (ValueError, TypeError):
            # Skip invalid edge IDs
            continue
    
    # Return the station records as a DataFrame
    if found_station_ids:
        return station_df[station_df['id'].isin(found_station_ids)].copy()
    else:
        return pd.DataFrame()



def find_charging_stations_along_route(route_edge_ids, route_coordinates, router, station_df, station_reachability, route_geometry_3035=None):
    if route_geometry_3035 is not None:
        # Use pre-transformed geometry if provided
        route_line_meters = route_geometry_3035
    else:
        # Create GeoDataFrame with route line and transform to EPSG:3035
        gdf_route = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[LineString(route_coordinates)]).to_crs(epsg=3035)
        route_line_meters = gdf_route.geometry.iloc[0]
    
    # Build station map
    # station_reachability = build_station_map(stations=station_df.to_dict('records'), router=router)

    # Get station candidates within buffer
    candidates = station_candidates_along_route(
        route_edge_ids=route_edge_ids,
        station_reachability=station_reachability,
        station_df=station_df
    )
    
    # Distance calculation and sort by detour time
    if not candidates.empty:
        # Create GeoDataFrame with station points and transform to EPSG:3035
        gdf_candidates = gpd.GeoDataFrame(
            candidates,
            geometry=gpd.points_from_xy(candidates['lon'], candidates['lat']),
            crs="EPSG:4326"
        ).to_crs(epsg=3035)

        # Calculate distance along route for each station
        candidates['dist_along_route'] = gdf_candidates.geometry.apply(
            lambda p: route_line_meters.project(p)
        )

        # Sort and finalize
        df_final = candidates.sort_values(by='dist_along_route').reset_index(drop=True)
    else:
        df_final = pd.DataFrame()
    
    return df_final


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
