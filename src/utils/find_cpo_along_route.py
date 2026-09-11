import geopandas as gpd
from shapely.geometry import LineString, Point
import csv
import io
import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def build_station_map(stations, router, time_limit=180, reverse_flow=True):
    """Build a mapping of route edge IDs to the stations reachable from/to that edge, together
    with the travel time and distance of that leg.

    reverse_flow=True builds the *forth* map: the SPT runs on the reversed graph, so an entry
    (eid -> {station_id: (time_s, distance_m)}) means "leaving the route at eid, the station is
    time_s/distance_m away". reverse_flow=False builds the *back* map, where the same entry means
    "from the station, route edge eid is time_s/distance_m away".

    time/distance are read straight out of the SPT rather than re-routed afterwards: the shortest
    path tree already computed exactly these values for every edge it covers, so asking for the
    two extra columns costs nothing and removes the need for a per-(station, edge) routing call.
    Edges are keyed with the cheapest leg seen for each station, since the tree can report the
    same edge id more than once.
    """
    reachability = {}
    for station in stations:
        s_id = station['id']
        res = router.spt(point=(station['lon'], station['lat']),
            profile='cp_truck_40t',
            reverse_flow=reverse_flow,
            time_limit=time_limit,
            columns=('edge_id', 'time', 'distance')
        )

        # Parse SPT output
        f = io.StringIO(res.text)
        reader = csv.DictReader(f)
        for row in reader:
            eid_value = row.get('edge_id', row.get('edgeId'))
            time_value = row.get('time')
            dist_value = row.get('distance')
            if eid_value is None or time_value is None or dist_value is None:
                raise KeyError(f"Unexpected SPT CSV header: {reader.fieldnames}")

            eid = int(eid_value)
            if eid < 0:
                # The virtual edge the station itself snapped to. It can never appear in a
                # route's edge_ids, so keeping it would only bloat the map.
                continue

            leg_time = float(time_value) / 1000.0    # SPT reports milliseconds
            leg_distance = float(dist_value)

            per_edge = reachability.setdefault(eid, {})
            best = per_edge.get(s_id)
            if best is None or leg_time < best[0]:
                per_edge[s_id] = (leg_time, leg_distance)
    return reachability


def station_candidates_along_route(route_edge_ids, station_reachability_forth, station_reachability_back, stations_np, calculate_detour=True):
    """Return candidate stations reachable as a detour from the route, with both detour legs
    resolved separately.

    A station is admitted when the route has at least one edge from which the station can be
    reached (forth map) and at least one edge that can be reached from the station (back map).
    Both maps were built with the SPT time_limit set to cpo_max_detour_time /
    parking_max_detour_time, so admission already bounds each leg individually - which is the
    intended semantics: the budget is per detour, not for the round trip. A station on the
    opposite carriageway of a divided highway is therefore deliberately kept (a truck can loop
    via the nearest interchange to reach it); it just has to carry its real cost, which is what
    the two legs recorded here express. Nothing caps their sum.

    The two legs are asymmetric in general - the exit and re-entry ramps of a service area are
    not the same road - so they are returned as separate values rather than one number doubled
    downstream.
    """
    if stations_np is None or len(stations_np) == 0:
        return None

    # Validate route_edge_ids
    if route_edge_ids is None or not hasattr(route_edge_ids, '__iter__') or isinstance(route_edge_ids, str):
        print(f"Warning: Invalid route_edge_ids: {type(route_edge_ids)}. Returning empty results.")
        return None

    get_forth = station_reachability_forth.get
    get_back = station_reachability_back.get

    # Cheapest usable route edge per station and per leg. The SPT maps already carry the leg's
    # time/distance, so the shortest detour is a min() over the route's own edges.
    best_forth = {}
    best_back = {}

    for eid in route_edge_ids:
        try:
            eid_int = int(eid)
        except (ValueError, TypeError):
            continue

        s_forth = get_forth(eid_int)
        if s_forth:
            for s_id, leg in s_forth.items():
                best = best_forth.get(s_id)
                if best is None or leg[0] < best[0]:
                    best_forth[s_id] = leg

        s_back = get_back(eid_int)
        if s_back:
            for s_id, leg in s_back.items():
                best = best_back.get(s_id)
                if best is None or leg[0] < best[0]:
                    best_back[s_id] = leg

    # Keep only stations that are reachable in both directions.
    found_station_ids = best_forth.keys() & best_back.keys()

    if not found_station_ids:
        return None

    station_ids = stations_np[:, 0]
    mask = np.isin(station_ids, list(found_station_ids))
    stations_np_update = stations_np[mask]

    if len(stations_np_update) == 0:
        return None

    output_array = []
    for station in stations_np_update:
        s_id = station[0]
        if calculate_detour:
            forth_time, forth_distance = best_forth[s_id]
            back_time, back_distance = best_back[s_id]
        else:
            forth_time = forth_distance = back_time = back_distance = 0.0
        output_array.append([
            s_id, station[1], station[2], station[3], station[4],
            forth_time, forth_distance, back_time, back_distance
        ])

    return np.array(output_array)


def find_charging_stations_along_route(route_edge_ids, route_coordinates, stations_np, station_reachability_forth, station_reachability_back, route_geometry_3035=None, calculate_detour=True) -> np.ndarray:
    """Return all charging stations reachable as a detour from the given route, with the distance
    along the route at which the detour is taken and both detour legs.

    Output format: [id, lon, lat, dist_along_route, detour_time, detour_distance,
    detour_time_back, detour_distance_back], sorted by dist_along_route.

    dist_along_route is the projection of the station's own position onto the route line. That is
    deliberately not the route exit the detour starts from: it is the point at which the vehicle
    is modelled as leaving *and* rejoining the route for this stop, and the off-route travel it
    costs is carried by the two detour legs instead of being folded into the position.

    Projecting the ramps instead was considered and rejected. Writing off/on for the off- and
    on-ramp positions along the route, P for the projection and F/B for the two legs, a real truck
    covers off + F + B + (P - on) by the time it reaches P, and this model covers P + F + B. The
    difference is exactly (on - off): P cancels, so the error does not depend on how far off-route
    the station is, how long its detour is, or which carriageway it is on - only on how far apart
    the two ramps are, which is a few hundred metres for a service area and similarly small for a
    far-carriageway stop reached and left via the same interchange. The route position after the
    stop is P in both cases, so nothing accumulates across stops; what remains is an ordering
    effect, in that the (P - off) stretch of mainline is driven before the stop rather than after.

    Projecting the ramps would buy back only that same (on - off), and would cost a second route
    position per stop plus a genuine modelling ambiguity: since on != off, a stop can have its
    on-ramp *behind* its off-ramp, and the vehicle would then have to either drive the mainline
    backwards or skip it. Not worth trading a bounded offset for that.
    """
    if route_geometry_3035 is not None:
        # Use pre-transformed geometry if provided
        route_line_meters = route_geometry_3035
    else:
        # Create GeoDataFrame with route line and transform to EPSG:3035
        route_coordinates = [(coord[0], coord[1]) for coord in route_coordinates] # (lon, lat)
        gdf_route = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[LineString(route_coordinates)]).to_crs(epsg=3035)
        route_line_meters = gdf_route.geometry.iloc[0]

    # Get station candidates reachable from the route, with both detour legs
    candidates = station_candidates_along_route(
        route_edge_ids=route_edge_ids,
        station_reachability_forth=station_reachability_forth,
        station_reachability_back=station_reachability_back,
        stations_np=stations_np,
        calculate_detour=calculate_detour
    )

    # Distance calculation
    if candidates is not None and len(candidates) > 0:
        dist_along_route = np.array([
            route_line_meters.project(Point(xi, yi))
            for xi, yi in zip(candidates[:, 3], candidates[:, 4])
        ])

        # Drop the projected station coordinates and put the distance along the route in their
        # place -> [id, lon, lat, dist_along_route, detour_time, detour_distance,
        # detour_time_back, detour_distance_back]
        candidates = np.column_stack((candidates[:, 0:3], dist_along_route, candidates[:, 5:9]))

        # Sort by distance along route
        candidates = candidates[np.argsort(candidates[:, 3])]

        # Keep numeric array (float dtype) for performance
        candidates = candidates.astype(float)

    else:
        candidates = None

    return candidates
