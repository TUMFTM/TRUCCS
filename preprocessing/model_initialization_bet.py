import sys
import os
import numpy as np
import math
import json
import yaml
import pandas as pd
import geopandas as gpd
import pyarrow.parquet as pq
import pyarrow as pa
from shapely.geometry import LineString, Point, MultiPoint
from pyproj import Transformer
from datetime import datetime, timedelta
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.enums import StationType

# simple tick helper to measure elapsed time between calls
_last_tick_time = None
def tick(msg=None):
    """Return a short timing string showing elapsed time since last tick.
    Call `tick()` once to initialize (returns 0 elapsed), then subsequent
    calls return time since previous call and reset the timer.
    """
    global _last_tick_time
    now = time.time()
    if _last_tick_time is None:
        _last_tick_time = now
        return f"[0.000s] {msg or ''}"
    elapsed = now - _last_tick_time
    _last_tick_time = now
    return f"[{elapsed:.3f}s] {msg or ''}"
import argparse
from tqdm import tqdm
import gc
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use("tkAgg")
import matplotlib.pyplot as plt

from src.utils import utils
from src.utils.graphhopper_routing import GraphHopperRouter
from src.utils.process_routes_graphhopper import routing_with_graphhopper_batch, process_route_with_graphhopper, map_stations_to_segments
from src.utils.find_cpo_along_route import find_charging_stations_along_route, build_station_map


"""BET"""
def create_bet_df(transformer, transformer_reverse, params, df_charging_infrastructure, df_truck_tours, df_parkings, gdf_sim_geoseries, agent_id_start=0, writer_state=None): #em_trq, em_rpm, powertrain_efficiency):
    """
    Create BET agent dataframe with routes from GraphHopper

    No local graph needed - GraphHopper on workstation has full Europe OSM data

    agent_id_start/writer_state let this be called repeatedly (e.g. once per resampling round
    when tours get rejected post-truncation - see the __main__ retry loop) while continuing
    agent_id numbering and appending to the same output Parquet file instead of overwriting it.
    writer_state is a small mutable dict ({'writer': pq.ParquetWriter | None}) shared across calls;
    pass the same dict on every round and close writer_state['writer'] yourself once all rounds
    are done. Returns (agent_id_end, n_rejected): the next free agent_id, and how many input tours
    were dropped (unroutable, or too short once truncated for a too-long intermediate excursion
    outside the simulation area) so the caller can decide whether to resample replacements.
    """
    if writer_state is None:
        writer_state = {'writer': None}
    
    
    # ## Powertrain properties -> Not needed at the moment
    # # Scale the efficiency map according to the maximum torque given for the truck electric machine
    # em_scaling_factor = truck_params['torque_max'] / powertrain_efficiency_map['rear_motor_torque'].max()
    # sorted_df_powertrain_efficiency_map = powertrain_efficiency_map.sort_values(by='engine_rpm')
    
    # em_trq_scaled = sorted_df_powertrain_efficiency_map['rear_motor_torque'] * em_scaling_factor
    # powertrain_efficiency = np.array(list(zip(sorted_df_powertrain_efficiency_map['engine_rpm'], em_trq_scaled, sorted_df_powertrain_efficiency_map['Eff_T2W'])))

    # # Get the maximum torque over rpm from the efficiency map
    # percent_step = 0.075
    # bin_centers = np.array([245, 495, 737, 980, 1225, 1470, 1965, 2455, 3200, 3910, 4900, 5870, 6870, 7900, 9400, 10650, 12150, 13600])
    # results = []
    # for center in bin_centers:
    #     lower = center * (1.0 - percent_step)
    #     upper = center * (1.0 + percent_step)
    #     subset = sorted_df_powertrain_efficiency_map[(sorted_df_powertrain_efficiency_map['engine_rpm'] >= lower) & (sorted_df_powertrain_efficiency_map['engine_rpm'] < upper)]
    #     if not subset.empty:
    #         max_row = subset.loc[subset['rear_motor_torque'].idxmax()]
    #         results.append((max_row['engine_rpm'], max_row['rear_motor_torque']))
    # max_torque_array = np.array(results)


    # ## Battery properties:
    # # Import Battery properties
    # battery_resistance_internal_data = pd.read_csv(battery_params['R_int'], header=0)
    # battery_ocv_charge_data = pd.read_csv(battery_params['OCV_charge'], header=0)
    # battery_ocv_discharge_data = pd.read_csv(battery_params['OCV_discharge'], header=0)
    # battery_charging_data = pd.read_csv(battery_params['CCCV'], header=0)

    # # battery_r_int_curve = np.array(list(zip(battery_resistance_internal_data['SOC'], battery_resistance_internal_data[params['temp_R_int']])))
    # # battery_ocv_charge_curve = np.array(list(zip(battery_ocv_charge_data['SOC'], battery_ocv_charge_data['OCV'])))
    # # battery_ocv_discharge_curve = np.array(list(zip(battery_ocv_discharge_data['SOC'], battery_ocv_discharge_data['OCV'])))
    # C_rate_max_ccs = truck_params['charging_power_max'][ChargerType.ccs.value] / truck_params['battery_capacity']
    # C_rate_max_mcs = truck_params['charging_power_max'][ChargerType.mcs.value] / truck_params['battery_capacity']
    # # C_rate_max_lpc = truck_params['charging_power_max'][2] / truck_params['battery_capacity']

    # cell_n_total = math.ceil(truck_params['battery_capacity'] / (battery_params["cell_Q_nom"] * battery_params["cell_U_nom"]))
    # cell_n_serial = math.floor(truck_params["vehicle_voltage"] * 1.25 / battery_params["cell_U_max"])
    # cell_n_parallel = math.ceil(cell_n_total / cell_n_serial)
    # Q_battery = cell_n_parallel * battery_params["cell_Q_nom"]
    # U_battery_nominal = cell_n_serial * battery_params["cell_U_nom"]
    # U_battery_min = cell_n_serial * battery_params["cell_U_min"]
    # U_battery_max = cell_n_serial * battery_params["cell_U_max"]
    

    # # Charging curves scaled to max charging power
    # battery_charging_curve = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[params['charging_curve_ccs']] * C_rate_max_ccs, battery_charging_data[params['charging_curve_mcs']] * C_rate_max_mcs)))

    # # Acceleration distribution:
    # df_acceleration_distribution["lower"] = df_acceleration_distribution["speed_bin"].str.extract(r"\[(.*?),")[0].astype(float)
    # df_acceleration_distribution["upper"] = df_acceleration_distribution["speed_bin"].str.extract(r",(.*?)\)")[0].astype(float)
    # acceleration_distribution = np.array(list(zip(df_acceleration_distribution["lower"], df_acceleration_distribution["upper"], df_acceleration_distribution['avg_acc_pos'], df_acceleration_distribution['avg_acc_neg'])))

    # Amount of requested BET
    number_bet = len(df_truck_tours)

    # # Maximum possible payload
    # payload_max = truck_params['vehicle_mass_max'] - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])
    
    # Calculate the routes for the trucks using GraphHopper (Europe OSM on workstation)
    # No local graph needed - GraphHopper works directly with coordinates
    n_workers = params.get('n_workers_routing', 10)  # Default to 10 parallel workers
    batch_size = params.get('routing_batch_size', 2000)  # Default batch size
    bet_initialization_enable_route_processing = params.get('bet_initialization_enable_route_processing', True)

    
    ## Generate from NUTS3 road grid sampling (original behavior)
    # GraphHopper and grid settings
    graphhopper_url = params.get("graphhopper_url", "http://localhost:8989")
    routing_profile = params.get('routing_profile', 'car')
    multiple_route_alternatives = params.get('multiple_route_alternatives', 0)
    max_detour_time = params.get("cpo_max_detour_time", 300)  # seconds
    max_detour_time_parking_lot = params.get("parking_max_detour_time", 180)  # seconds
    enable_elevation_data = params.get('enable_elevation_data', False)
    calculate_detour = params.get('calculate_detour', True)
    calculate_detour_parking_lots = params.get('calculate_detour_parking_lots', False)
    # Simplified for find_longest_inarea_stretch only: the state-border geometry this comes from
    # has ~159k vertices, and area_boundary.intersection()/area_poly.contains() would otherwise
    # run against that full resolution for every single route - real cost across the whole
    # population when max_intermediate_area_excursion_km only needs km-scale precision anyway.
    # A 500m tolerance cuts that to ~1.4k vertices with no meaningful effect on which routes get
    # flagged. Kept local to this function; nothing else uses simulation_area_poly here.
    simulation_area_poly = gdf_sim_geoseries.iloc[0].simplify(500)
    area_boundary = simulation_area_poly.boundary
    max_intermediate_excursion_m = params.get('max_intermediate_area_excursion_km', 200) * 1000
    # Same offsets applied to the route's overall entry/exit in model_initialization_bet_traffic.py -
    # see find_longest_inarea_stretch's docstring for why they're applied to intermediate crossings too.
    boundary_offset_before_entry_m = params.get('boundary_offset_before_entry_m', 0.0)
    boundary_offset_after_exit_m = params.get('boundary_offset_after_exit_m', 0.0)

    # Initialize GraphHopper router once
    graphhopper_router = GraphHopperRouter(
        base_url=graphhopper_url, 
        profile=routing_profile, 
        points_encoded=False,
        instructions=False, 
        calc_points=True,
        alternative_route=multiple_route_alternatives,
        elevation=enable_elevation_data,
        details=['distance', 'time', 'edge_id', 'road_environment'],
        timeout=50, 
        max_workers=n_workers
    )

    # Build station map once if route processing is enabled
    if bet_initialization_enable_route_processing:
        print(tick("Building station reachability maps for charging stations..."))
        station_reachability_forth = build_station_map(
            stations=df_charging_infrastructure.to_dict('records'),
            router=graphhopper_router,
            time_limit=max_detour_time,
            reverse_flow=True
        )

        station_reachability_back = build_station_map(
            stations=df_charging_infrastructure.to_dict('records'),
            router=graphhopper_router,
            time_limit=max_detour_time,
            reverse_flow=False
        )
        
        # Pre-transform station geometries to EPSG:3035 to avoid repeated transforms later
        lon = df_charging_infrastructure['lon'].to_numpy(dtype=float)
        lat = df_charging_infrastructure['lat'].to_numpy(dtype=float)
        xs, ys = transformer.transform(lon, lat)
        ids = df_charging_infrastructure['id'].to_numpy(dtype=int)

        # Build a 2D float array: [id, lon, lat, x3035, y3035]
        stations_np = np.column_stack((ids.astype(float), lon, lat, xs, ys))
        print(tick("Done..."))

        # Build parking lot array if parking mapping is enabled
        if params.get('enable_parkings', False):
            print(tick("Building station reachability maps for parking lots..."))
            parking_reachability_forth = build_station_map(
                stations=df_parkings.to_dict('records'),
                router=graphhopper_router,
                time_limit=max_detour_time_parking_lot,
                reverse_flow=True
            )

            parking_reachability_back = build_station_map(
                stations=df_parkings.to_dict('records'),
                router=graphhopper_router,
                time_limit=max_detour_time_parking_lot,
                reverse_flow=False
            )
            
            # Pre-transform station geometries to EPSG:3035 to avoid repeated transforms later
            lon_parking = df_parkings['lon'].to_numpy(dtype=float)
            lat_parking = df_parkings['lat'].to_numpy(dtype=float)
            xs_parking, ys_parking = transformer.transform(lon_parking, lat_parking)
            ids_parking = df_parkings['id'].to_numpy(dtype=int)

            # Build a 2D float array: [id, lon, lat, x3035, y3035]
            parking_lots_np = np.column_stack((ids_parking.astype(float), lon_parking, lat_parking, xs_parking, ys_parking))
            print(tick("Done..."))
        else:
            parking_reachability_forth = None
            parking_reachability_back = None
            parking_lots_np = None

        # Worker pool for process_single_route, created once for the whole run (reused across
        # every chunk below) with an initializer instead of per-task args: station_reachability_
        # forth/back (and everything else here) are identical for every route in this run, so
        # shipping them into each worker once via initargs - rather than pickling them into
        # process_args on every single task - cuts what used to be O(total_tours) copies of these
        # (potentially large) structures down to O(n_workers). See process_single_route/
        # _init_route_worker.
        route_executor = ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_route_worker,
            initargs=(
                transformer, transformer_reverse, stations_np, parking_lots_np,
                enable_elevation_data, station_reachability_forth, station_reachability_back,
                parking_reachability_forth, parking_reachability_back,
                calculate_detour, calculate_detour_parking_lots,
                multiple_route_alternatives,
                simulation_area_poly, area_boundary, max_intermediate_excursion_m,
                boundary_offset_before_entry_m, boundary_offset_after_exit_m,
            )
        )
    else:
        route_executor = None

    # Process in chunks to manage memory
    # chunk_size = params.get('bet_initialization_chunk_size', 5000)
    total_tours = len(df_truck_tours)
    n_chunks = (total_tours + batch_size - 1) // batch_size
    
    print(f"Processing {total_tours} tours in {n_chunks} chunks of size {batch_size}...")
    
    # Initialize accumulators for results
    # Store chunk results to disk to avoid high memory usage
    temp_dir = params.get('bet_initialization_temp_dir', 'data/initialization/tmp_bet_chunks')
    os.makedirs(temp_dir, exist_ok=True)
    chunk_files = []
    valid_tour_indices = []
    n_rejected = 0

    for chunk_idx in range(n_chunks):
        start_idx = chunk_idx * batch_size
        end_idx = min((chunk_idx + 1) * batch_size, total_tours)
        print(f"\nProcessing chunk {chunk_idx + 1}/{n_chunks} (tours {start_idx} to {end_idx})...")
        
        # Get chunk and reset index for alignment
        df_chunk = df_truck_tours.iloc[start_idx:end_idx].copy().reset_index(drop=True)
        
        # Create a dataframe for origin and destination coordinates for routing
        df_routing_coords = pd.DataFrame({
            'tour_id': df_chunk.index,
            'origin_location_lon': df_chunk['origin_location_lon'],
            'origin_location_lat': df_chunk['origin_location_lat'],
            'destination_location_lon': df_chunk['destination_location_lon'],
            'destination_location_lat': df_chunk['destination_location_lat']
        })
        
        # Calculate routes in batches
        routes_list_chunk = routing_with_graphhopper_batch(
            df=df_routing_coords,
            router=graphhopper_router,
            batch_size=batch_size,
            n_workers=n_workers,
            output_file=None  # Don't save intermediate chunks
        )


        # Get not routable entries and remove them
        routable_mask = routes_list_chunk['route_success']
        df_chunk_valid = df_chunk[routable_mask].reset_index(drop=False)
        routes_list_chunk_valid = routes_list_chunk[routable_mask].reset_index(drop=True)
        # Unroutable tours are rejected same as ones that fail the length re-check below, so
        # they get resampled too (see the __main__ retry loop) instead of silently shrinking
        # the population the way this used to.
        n_rejected += int((~routable_mask).sum())

        # Store original indices for later filtering (convert chunk-relative to global)
        global_indices = (df_chunk_valid['index'] + start_idx).tolist()
        # Not extended into valid_tour_indices yet - only rows that also survive the
        # post-truncation min_route_distance/min_route_distance_total re-check below are kept.
        # df_chunk_valid = df_chunk_valid.drop(columns=['index'])

        # Extract routing results
        # With multiple alternatives, route_coordinates is [[alt1_coords, alt2_coords, ...], ...]
        # Without alternatives, route_coordinates is a flat list of coordinate points
        is_multi_route = multiple_route_alternatives > 0
        if is_multi_route:
            chunk_origin_locations = [(route[0][0][0], route[0][0][1]) for route in routes_list_chunk_valid['route_coordinates']]
            chunk_destination_locations = [(route[0][-1][0], route[0][-1][1]) for route in routes_list_chunk_valid['route_coordinates']]
            chunk_route_lengths_m = [dists[0] for dists in routes_list_chunk_valid['route_distance_m'].tolist()]
        else:
            chunk_origin_locations = [(route[0][0], route[0][1]) for route in routes_list_chunk_valid['route_coordinates']]
            chunk_destination_locations = [(route[-1][0], route[-1][1]) for route in routes_list_chunk_valid['route_coordinates']]
            chunk_route_lengths_m = routes_list_chunk_valid['route_distance_m'].tolist()
        # chunk_route_coordinates_list = routes_list_chunk_valid['route_coordinates'].tolist()
        # Process route segments if enabled
        if bet_initialization_enable_route_processing:
            # Pre-transform all routes (and all alternatives) to EPSG:3035 in a vectorized batch
            print(f"Pre-transforming {len(routes_list_chunk_valid)} routes to EPSG:3035...")
            all_linestrings = []
            truck_alt_offsets = []  # (start_idx, n_alts) per truck
            for coords_entry in routes_list_chunk_valid['route_coordinates']:
                alternatives = coords_entry if is_multi_route else [coords_entry]
                truck_alt_offsets.append((len(all_linestrings), len(alternatives)))
                for coords in alternatives:
                    coords_2d = [(c[0], c[1]) for c in coords]
                    all_linestrings.append(LineString(coords_2d))

            # Batch transform all LineStrings at once (vectorized)
            gdf_routes = gpd.GeoDataFrame(geometry=all_linestrings, crs="EPSG:4326").to_crs(epsg=3035)

            # Assign transformed geometries back: list of geoms per truck for multi-route, single geom otherwise
            route_geometries_3035 = []
            for start, n_alts in truck_alt_offsets:
                geoms = gdf_routes.geometry.iloc[start:start + n_alts].tolist()
                route_geometries_3035.append(geoms if is_multi_route else geoms[0])
            routes_list_chunk_valid['route_geometry_3035'] = route_geometries_3035

            print(tick(f"Processing route segments with GraphHopper using {n_workers} workers..."))

            # Per-task args now only carry what actually varies per route - everything constant
            # across the whole run lives in each worker's _worker_ctx (see route_executor's
            # initializer above / _init_route_worker).
            process_args = [
                (idx, routes_list_chunk_valid.iloc[idx].to_dict())
                for idx in range(len(routes_list_chunk_valid))
            ]

            results = list(tqdm(
                route_executor.map(process_single_route, process_args),
                total=len(process_args),
                desc=f"Processing routes (chunk {chunk_idx + 1}/{n_chunks})"
            ))

            # Sort results by index and extract processed segments
            results.sort(key=lambda x: x[0])
            chunk_route_segments = [result[1] for result in results]
            # Length/origin/destination of the alternative process_single_route actually
            # selected, which is the only place that knows selected_idx - the values read off
            # route_distance_m/route_coordinates above are alternative 0's. They override that
            # row's route_length_m/origin+destination_location below for every successfully
            # processed row (None only on process_single_route's exception path). extra_dist_*_m
            # is 0.0 unless find_longest_inarea_stretch also reduced the row to a single in-area
            # stretch, in which case it is folded into distance_before_entry/distance_after_exit.
            chunk_selected_lengths = [result[3] for result in results]
            chunk_selected_destinations = [result[4] for result in results]
            chunk_selected_origins = [result[5] for result in results]
            chunk_extra_before = [result[6] for result in results]
            chunk_extra_after = [result[7] for result in results]
        else:
            chunk_route_segments = [routes_list_chunk_valid.at[idx, 'route_segments'] for idx in range(len(routes_list_chunk_valid))]
            chunk_selected_lengths = [None] * len(routes_list_chunk_valid)
            chunk_selected_destinations = [None] * len(routes_list_chunk_valid)
            chunk_selected_origins = [None] * len(routes_list_chunk_valid)
            chunk_extra_before = [0.0] * len(routes_list_chunk_valid)
            chunk_extra_after = [0.0] * len(routes_list_chunk_valid)

        # Re-check min_route_distance/min_route_distance_total against each tour's *final*
        # length/before/after: the selected alternative's length, plus the original
        # distance_before_entry/distance_after_exit with any newly-excluded stretch folded in
        # (see process_single_route). Rows that no longer clear the thresholds are dropped here
        # instead of written out, and reported back via n_rejected so the caller can resample
        # replacements (see the __main__ retry loop).
        #
        # min_route_distance is measured against the distance actually *driven* in the area, so
        # no-road segments (ferries) do not count towards it: the truck spends no energy and passes
        # no station while it is a passenger, so a tour that only clears the threshold by way of a
        # sea crossing contributes nothing to charging demand. That also drops pure crossings (the
        # Sassnitz-Swinoujscie ferry produced two in a 1000-agent population), whose road distance
        # is 0 - they can never satisfy soc_exit either, leaving the planner returning an empty
        # plan on every retry for the whole tour.
        dist_before_chunk = df_chunk_valid['dist_before_entry'].tolist()
        dist_after_chunk = df_chunk_valid['dist_after_exit'].tolist()
        min_route_distance_m = params['min_route_distance'] * 1000
        min_route_distance_total_m = params['min_route_distance_total'] * 1000

        final_before_chunk = []
        final_after_chunk = []
        keep_mask = []
        for idx in range(len(routes_list_chunk_valid)):
            selected_len = chunk_selected_lengths[idx]
            if selected_len is not None:
                chunk_route_lengths_m[idx] = selected_len
                chunk_origin_locations[idx] = chunk_selected_origins[idx]
                chunk_destination_locations[idx] = chunk_selected_destinations[idx]
            # 0.0 unless the row was also reduced to a single in-area stretch
            final_before = dist_before_chunk[idx] + chunk_extra_before[idx]
            final_after = dist_after_chunk[idx] + chunk_extra_after[idx]
            final_before_chunk.append(final_before)
            final_after_chunk.append(final_after)
            total_len = final_before + chunk_route_lengths_m[idx] + final_after
            # seg[8] is no_road_driving, seg[4]/seg[5] its cumulative distance in/out. An empty
            # segment list means route processing is off, in which case there is nothing to
            # subtract and the selected alternative's full in-area length is checked as before.
            # total_len keeps counting the crossing: it stands for how long the whole tour is, not
            # for how much of it is driven inside the area.
            segments = chunk_route_segments[idx]
            segments = segments if isinstance(segments, (list, tuple)) else []
            road_length_m = (sum(seg[5] - seg[4] for seg in segments if not seg[8]) if segments
                             else chunk_route_lengths_m[idx])
            keep_mask.append(road_length_m >= min_route_distance_m
                             and total_len >= min_route_distance_total_m)

        n_rejected += sum(1 for k in keep_mask if not k)
        global_indices = [g for g, k in zip(global_indices, keep_mask) if k]
        valid_tour_indices.extend(global_indices)
        chunk_origin_locations = [v for v, k in zip(chunk_origin_locations, keep_mask) if k]
        chunk_destination_locations = [v for v, k in zip(chunk_destination_locations, keep_mask) if k]
        chunk_route_lengths_m = [v for v, k in zip(chunk_route_lengths_m, keep_mask) if k]
        chunk_route_segments = [v for v, k in zip(chunk_route_segments, keep_mask) if k]
        final_before_chunk = [v for v, k in zip(final_before_chunk, keep_mask) if k]
        final_after_chunk = [v for v, k in zip(final_after_chunk, keep_mask) if k]

        # Save minimal chunk results to disk (origin/destination coords, route length, route
        # segments, and the final distance_before_entry/distance_after_exit reflecting any
        # in-area-stretch reduction, since those can no longer be recovered from the original
        # per-tour dist_before_entry/dist_after_exit alone once a tour has been truncated)
        chunk_orig_indices = global_indices
        chunk_df = pd.DataFrame({
            'orig_index': chunk_orig_indices,
            'origin_lon': [c[0] for c in chunk_origin_locations],
            'origin_lat': [c[1] for c in chunk_origin_locations],
            'dest_lon': [c[0] for c in chunk_destination_locations],
            'dest_lat': [c[1] for c in chunk_destination_locations],
            'route_length_m': chunk_route_lengths_m,
            'dist_before_entry_final': final_before_chunk,
            'dist_after_exit_final': final_after_chunk,
            'route_segments_json': [json.dumps(s) for s in chunk_route_segments]
        })
        chunk_file = os.path.join(temp_dir, f'bet_chunk_{chunk_idx}.parquet')
        chunk_df.to_parquet(chunk_file, index=False, compression='snappy')
        chunk_files.append(chunk_file)
        
        # Clean up chunk data
        if bet_initialization_enable_route_processing:
            del gdf_routes, results, process_args
        del df_chunk, df_routing_coords, df_chunk_valid, routable_mask, routes_list_chunk, routes_list_chunk_valid, chunk_df
        gc.collect()

    if route_executor is not None:
        route_executor.shutdown()

    # Filter df_truck_tours to only valid (routable) tours
    df_truck_tours = df_truck_tours.loc[valid_tour_indices].reset_index(drop=True)
    number_bet = len(df_truck_tours)
    print(tick(f"\nCompleted processing all chunks. Total valid tours: {number_bet}"))

    # Build final df_bet_agents by streaming chunk files and writing to Parquet
    output_file = params.get('bet_list', 'data/initialization/bet_list.parquet')
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # mapping from original index to new (filtered) index
    orig_to_new = {orig: new for new, orig in enumerate(valid_tour_indices)}

    # Extract arrays/slices from filtered df_truck_tours for later use
    # battery_cell_type = df_truck_tours['battery_cell_type'].tolist()
    # vehicle_voltage = df_truck_tours['vehicle_voltage'].tolist()
    payload = df_truck_tours['payload'].astype(float).to_numpy()
    velocity_avg = df_truck_tours['velocity_avg'].astype(float).to_numpy()  # m/s
    start_time = df_truck_tours['start_time'].tolist()
    # distance_before_entry/distance_after_exit are NOT read from df_truck_tours here - each
    # chunk file already carries the final, per-tour values (dist_before_entry_final/
    # dist_after_exit_final), which fold in any in-area-stretch reduction (see create_bet_df's
    # chunk loop above / process_single_route); the original df_truck_tours columns alone can't
    # reflect that for a truncated tour.

    global_agent_counter = agent_id_start

    for chunk_file in chunk_files:
        cdf = pd.read_parquet(chunk_file)
        n_rows = len(cdf)
        positions = [orig_to_new[int(x)] for x in cdf['orig_index'].tolist()]

        # Slices from filtered df_truck_tours for these positions
        # vehicle_profile_slice = [vehicle_profile[pos] for pos in positions]
        # start_time_slice = [start_time[pos] for pos in positions]
        # payload_slice = [payload[pos] for pos in positions]
        # time_driving_initial_slice = [time_driving_initial[pos] for pos in positions]
        # time_driving_total_initial_slice = [time_driving_total_initial[pos] for pos in positions]
        # soc_initial_slice = [soc_initial[pos] for pos in positions]
        # velocity_avg_slice = [velocity_avg[pos] for pos in positions]

        df_chunk_out = pd.DataFrame({
            'agent_id': list(range(global_agent_counter, global_agent_counter + n_rows)),
            # 'battery_cell_type': [battery_cell_type[pos] for pos in positions],
            # 'vehicle_voltage': [vehicle_voltage[pos] for pos in positions],
            'start_time': [start_time[pos] for pos in positions],
            'origin_location': list(zip(cdf['origin_lon'].tolist(), cdf['origin_lat'].tolist())),
            'destination_location': list(zip(cdf['dest_lon'].tolist(), cdf['dest_lat'].tolist())),
            'distance_before_entry': cdf['dist_before_entry_final'].tolist(),
            'distance_after_exit': cdf['dist_after_exit_final'].tolist(),
            'route_segments': cdf['route_segments_json'].tolist(),
            'distance_to_destination': cdf['route_length_m'].tolist(),
            'velocity_avg': [velocity_avg[pos] for pos in positions],
            'payload': [payload[pos] for pos in positions],
        })

        # Write or append to Parquet. writer_state is shared across repeated create_bet_df calls
        # (one per resampling round - see the __main__ retry loop) so agent rows from every round
        # land in the same file; the caller closes writer_state['writer'] once all rounds are done.
        table = pa.Table.from_pandas(df_chunk_out)
        if writer_state['writer'] is None:
            writer_state['writer'] = pq.ParquetWriter(output_file, table.schema, compression='snappy')
        writer_state['writer'].write_table(table)

        global_agent_counter += n_rows
        del cdf, df_chunk_out, table
        gc.collect()

    # Remove the temporary chunk files directory
    for chunk_file in chunk_files:
        os.remove(chunk_file)
    os.rmdir(temp_dir)
    print(f"\nBET agent initialization completed. Total agents created so far: {global_agent_counter}, rejected this round: {n_rejected}")
    return global_agent_counter, n_rejected
    


def build_od_pool(df, avg_velocity_bins, params):
    """Filter the raw OD-pair traffic flows down to the weighted pool that sample_tours draws
    tour instances from, and compute how many tour instances (n_bet) the population should have.

    Split out of create_truck_population so a resampling round (see the __main__ retry loop,
    triggered when a tour gets rejected post-truncation for a too-long intermediate excursion
    outside the simulation area - see find_intermediate_excursion_cut_point) can draw replacement
    tours from the exact same distribution without redoing this filtering/weighting step.
    """
    df_transport_population = df[(df['num_tours_total'] != 0) &
                                 (df['passes_simarea'] == True) &
                                 ((df['route_length_in_area']) >= params["min_route_distance"] * 1000) &
                                 ((df['route_length_in_area']) + (df['distance_before_area_entry']) + (df['distance_after_area_exit']) >= params["min_route_distance_total"] * 1000)
                                 ].copy()

    # Calculate traffic flows per day
    df_transport_population_day = df_transport_population.copy()
    df_transport_population_day['num_tours_total'] = df_transport_population_day['num_tours_total'] / params["working_days"]
    # Calculate average velocity depending on total length of the route
    df_transport_population_day['avg_velocity'] = _get_avg_speed(avg_velocity_bins, (df_transport_population_day['route_length_in_area'] + df_transport_population_day['distance_before_area_entry'] + df_transport_population_day['distance_after_area_exit']))

    ## Calculate probability of truck tour happening, depending of amount of tours per day and origin/destination pair and the total amount of tours per day in the simulation area
    total_trips_per_day = math.ceil(df_transport_population_day['num_tours_total'].sum())
    if params['bet_share_electrified'] is not None:
        n_bet = math.ceil(total_trips_per_day * params['bet_share_electrified'])
    elif params['n_bet'] is not None:
        n_bet = params["n_bet"] if params['n_bet'] <= total_trips_per_day else total_trips_per_day
    else:
        n_bet = total_trips_per_day
    print("Amount of BET (n_bet) is set to: ", n_bet)

    return df_transport_population_day, n_bet


def sample_tours(df_transport_population_day, n, df_payload_distribution, start_time_dist_df, params):
    """Draw n tour instances (with replacement, weighted by num_tours_total) from the OD-pair
    pool built by build_od_pool, and assign payload/start-time to each. Returns a DataFrame in
    the same shape create_truck_population used to return directly, so it can be used both for
    the initial population and for resampling replacement tours in a later round."""
    # Randomly sample n tours according to their weights (fractional tours per day).
    # Weighted sampling with replace=True preserves low-frequency OD pairs that were
    # silently dropped by the old integer-expansion + replace=False approach.
    weights = df_transport_population_day['num_tours_total'].values
    probs = weights / weights.sum()
    sampled_indices = np.random.choice(df_transport_population_day.index, size=n, replace=True, p=probs)
    df_valid_sampled = df_transport_population_day.loc[sampled_indices].reset_index(drop=True)

    # Calculate payload distribution and select randomly from that bimodal distribution
    df_valid_sampled = _generate_payload_distribution(df_valid_sampled, df_payload_distribution, params)

    # # Plot the histogram
    # plt.figure(figsize=(6, 4))
    # plt.hist(payload_array/1000, bins=50, color='#6e7e8d', edgecolor='#303c49')
    # # plt.title("Histogram gesampelte Nutzlasten")
    # # Axis font size
    # plt.xticks(fontsize=12)
    # plt.yticks(fontsize=12)
    # # Make both figure and axes backgrounds fully transparent
    # fig = plt.gcf()
    # fig.patch.set_alpha(0)            # Transparent figure background
    # plt.gca().set_facecolor((1, 1, 1, 0))  # Transparent axes background
    # plt.xlabel("Payload [t]", fontsize=14)
    # plt.ylabel("Frequency", fontsize=14)
    # plt.grid(True, linestyle='--', alpha=0.5)
    # plt.show()


    # soc/time_driving/start_time-offset for each agent all depend on battery capacity,
    # which can be overridden per simulation run independently of this preprocessing run
    # (e.g. battery-capacity sweeps) - so they're recomputed in main.py's
    # initialize_bet_agents against the truck's *runtime* battery capacity instead of
    # being calculated here. Route-alternative selection (see compute_max_station_gap)
    # no longer needs an SOC estimate either, so nothing here depends on battery capacity.
    # consumption_parametrization is likewise not computed here anymore: it depends on
    # which vehicle profile a tour gets, and that assignment now happens at simulation
    # init (see main.py's initialize_bet_agents) based on the run's vehicle_profile_shares,
    # not on a profile baked into bet_list at preprocessing time.
    velocity_avg = df_valid_sampled['avg_velocity'].tolist()  # m/s


    start_hours = start_time_dist_df["hour"].to_numpy()
    start_probability = start_time_dist_df["p"].to_numpy()
    # Normalize to make a proper PDF
    start_probability = start_probability / start_probability.sum()

    # Sample start time hour for each BET
    chosen_hours = np.random.choice(start_hours, size=len(df_valid_sampled), p=start_probability)

    # Sample start time secons within the chosen hour
    seconds_within_hour = np.random.uniform(low=0, high=3600, size=len(df_valid_sampled))

    # Final start times, sampled as raw time-of-day seconds. The offset for time already
    # spent driving before entering the simulation area (time_global_spent_before_entry)
    # is NOT folded in here: it depends on battery capacity, which can be overridden per
    # simulation run independently of this preprocessing run, so it's applied at
    # simulation init instead (see main.py's initialize_bet_agents).
    time_seconds = chosen_hours * 3600 + seconds_within_hour

    # Convert to datetime objects
    start_time_list = [datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S") + timedelta(seconds=sec) for sec in time_seconds]

    return pd.DataFrame({
        'start_time': start_time_list,
        'origin_region': df_valid_sampled['origin_region'].tolist(),
        'destination_region': df_valid_sampled['destination_region'].tolist(),
        'origin_location_lon': df_valid_sampled['origin_location_lon'].astype(float).tolist(),
        'origin_location_lat': df_valid_sampled['origin_location_lat'].astype(float).tolist(),
        'destination_location_lon': df_valid_sampled['destination_location_lon'].astype(float).tolist(),
        'destination_location_lat': df_valid_sampled['destination_location_lat'].astype(float).tolist(),
        'payload': df_valid_sampled['payload'].astype(float).tolist(),
        'velocity_avg': [float(x) for x in velocity_avg],
        'route_length_in_area': df_valid_sampled['route_length_in_area'].astype(float).tolist(),
        'dist_before_entry': df_valid_sampled['distance_before_area_entry'].astype(float).tolist(),
        'dist_after_exit': df_valid_sampled['distance_after_area_exit'].astype(float).tolist(),
    })


def _generate_payload_distribution(df_valid_sampled, df_payload_distribution, params):
    """Sample payload values for each agent from a distance-binned bimodal distribution."""
    ## Calculate payload, based on bimodal distribution (empty tours and full tours)

    # Parse low and high
    df_payload_distribution["low"] = df_payload_distribution["Streckenlaenge"].str.extract(r"(\d+)").astype(float) * 1000
    df_payload_distribution["high"] = df_payload_distribution["Streckenlaenge"].str.extract(r"bis (\d+)").astype(float) * 1000

    # Handle last open-ended container
    df_payload_distribution.loc[df_payload_distribution["Streckenlaenge"].str.contains("und mehr"), "high"] = np.inf

    # Sort containers by low
    df_payload_distribution = df_payload_distribution.sort_values("low")

    # Rename the columns of df_payload_distribution
    df_payload_distribution.rename(columns={
        'Anteil Lastfahrten': 'probability_loaded_tour',
        'Entfernungsstufe': 'distance_id',
        'Durchschnittliche Payload pro Lastfahrt [t]': 'payload_mean'},
        inplace=True
    )
    df_payload_distribution['payload_mean'] = df_payload_distribution['payload_mean'] * 1000    # convert from tons to kg
    df_payload_distribution['st_deviation'] = df_payload_distribution['payload_mean'] * params['payload_std_factor']
    
    # Assign container id to each row
    bins = list(df_payload_distribution["low"]) + [df_payload_distribution["high"].iloc[-1]]
    labels = df_payload_distribution["distance_id"]
    # df_valid_sampled['Total_Length'] = df_valid_sampled['Route_Length'] + df_valid_sampled['Route_Length_Before_SimArea'] + df_valid_sampled['Route_Length_After_SimArea']
    df_valid_sampled["distance_container"] = pd.cut((df_valid_sampled['route_length_in_area'] + df_valid_sampled['distance_before_area_entry'] + df_valid_sampled['distance_after_area_exit']), bins=bins, labels=labels, include_lowest=True)
    df_valid_sampled["distance_container"] = df_valid_sampled["distance_container"].astype(int)

    # Merge df_valid_sampled with container info
    df_valid_sampled = df_valid_sampled.merge(df_payload_distribution[["distance_id", "payload_mean", "st_deviation"]],
                                            left_on="distance_container",
                                            right_on="distance_id",
                                            how="left"
                                            )


    # group by origin-destination pair and apply the loaded or unoaded tour sampling based on the probability of a loaded tour based on origin-destination pair and distance container
    def assign_loaded(group):
        """Randomly assign loaded/unloaded flags within an O-D group based on the group's loaded-tour fraction."""
        n = len(group)
        # num_tours_total was divided by working_days but num_tours_loaded is still
        # the annual count — recover the annual denominator before computing the fraction.
        annual_total = group["num_tours_total"].iloc[0] * params["working_days"]
        loaded_fraction = group["num_tours_loaded"].iloc[0] / max(annual_total, 1)
        n_loaded = min(round(loaded_fraction * n), n)
        loaded_flags = np.array([True] * n_loaded + [False] * (n - n_loaded))
        np.random.shuffle(loaded_flags)
        group = group.copy()
        group["is_loaded"] = loaded_flags
        return group
    
    loaded_tours = (df_valid_sampled.groupby(["origin_region", "destination_region"], group_keys=False).apply(assign_loaded))
    df_valid_sampled["is_loaded"] = loaded_tours["is_loaded"]
    
    # probability_loaded = np.where(df_valid_sampled["num_tours_total"] > 0, df_valid_sampled["num_tours_loaded"] / df_valid_sampled["num_tours_total"], 0.0)
    # df_valid_sampled["is_loaded"] = np.random.rand(len(df_valid_sampled)) < probability_loaded
    
    # Not capped against a vehicle's payload_max here: that depends on battery mass, which
    # is derived from battery_energy_netto and can be overridden per simulation run
    # independently of this preprocessing run (e.g. battery-capacity sweeps). The cap is
    # applied at simulation init instead, against the truck's *runtime* payload_max (see
    # main.py's initialize_bet_agents).
    raw_payload = np.random.normal(df_valid_sampled["payload_mean"].values, df_valid_sampled["st_deviation"].values)
    df_valid_sampled["payload"] = np.where(df_valid_sampled["is_loaded"].values, raw_payload, 0.0)
    df_valid_sampled["payload"] = df_valid_sampled["payload"].clip(lower=0.0)

    return df_valid_sampled


# Get avg_speed for a given distance
def _get_avg_speed(avg_velocity_bins, distances):
    """Look up average speed for each distance value from the velocity bin table, forward-filling any empty bins."""
    distances = distances.to_numpy() if hasattr(distances, "to_numpy") else np.asarray(distances)

    lows = np.array([b["low"] for b in avg_velocity_bins], dtype=float)
    raw = np.array([b["avg_speed"] if b["avg_speed"] is not None else np.nan for b in avg_velocity_bins], dtype=float)

    for i in range(1, len(raw)):
        if np.isnan(raw[i]):
            raw[i] = raw[i - 1]

    idx = np.searchsorted(lows, distances, side='right') - 1
    idx = np.clip(idx, 0, len(lows) - 1)
    return raw[idx]


_worker_ctx = {}


def _init_route_worker(transformer, transformer_reverse, stations_np, parking_lots_np,
                        enable_elevation_data, station_reachability_forth, station_reachability_back,
                        parking_reachability_forth, parking_reachability_back,
                        calculate_detour, calculate_detour_parking_lots,
                        multiple_route_alternatives,
                        simulation_area_poly, area_boundary, max_intermediate_excursion_m,
                        boundary_offset_before_entry_m, boundary_offset_after_exit_m):
    """ProcessPoolExecutor initializer for route_executor (see create_bet_df): stashes everything
    that's constant across every route in this run - the reachability maps in particular can be
    large - as process-global state in _worker_ctx, once per worker process. process_single_route
    then only receives (idx, route) per call instead of these being pickled through the task queue
    on every single call, which used to dominate wall-clock for this step.

    No router is shipped in: station matching resolves both detour legs out of the reachability
    maps (see build_station_map), so the workers no longer issue routing requests of their own,
    and cpo_max_detour_time/parking_max_detour_time are only needed where those maps are built."""
    global _worker_ctx
    _worker_ctx = dict(
        transformer=transformer, transformer_reverse=transformer_reverse,
        stations_np=stations_np, parking_lots_np=parking_lots_np,
        enable_elevation_data=enable_elevation_data,
        station_reachability_forth=station_reachability_forth,
        station_reachability_back=station_reachability_back,
        parking_reachability_forth=parking_reachability_forth,
        parking_reachability_back=parking_reachability_back,
        calculate_detour=calculate_detour,
        calculate_detour_parking_lots=calculate_detour_parking_lots,
        multiple_route_alternatives=multiple_route_alternatives,
        simulation_area_poly=simulation_area_poly, area_boundary=area_boundary,
        max_intermediate_excursion_m=max_intermediate_excursion_m,
        boundary_offset_before_entry_m=boundary_offset_before_entry_m,
        boundary_offset_after_exit_m=boundary_offset_after_exit_m,
    )


def _alt_route_length(route_distance_m, alt_idx):
    """GraphHopper's reported length of one route alternative.

    route_distance_m is a per-alternative list when alternatives were requested and a bare
    float otherwise, so callers cannot index it unconditionally."""
    if isinstance(route_distance_m, (list, tuple)):
        return route_distance_m[alt_idx]
    return route_distance_m


def process_single_route(args):
    """Process a single route with charging station mapping. Everything other than (idx, route)
    comes from _worker_ctx, populated once per worker by _init_route_worker - see its docstring."""
    idx, route = args
    ctx = _worker_ctx
    transformer = ctx['transformer']
    transformer_reverse = ctx['transformer_reverse']
    stations_np = ctx['stations_np']
    parking_lots_np = ctx['parking_lots_np']
    enable_elevation_data = ctx['enable_elevation_data']
    station_reachability_forth = ctx['station_reachability_forth']
    station_reachability_back = ctx['station_reachability_back']
    parking_reachability_forth = ctx['parking_reachability_forth']
    parking_reachability_back = ctx['parking_reachability_back']
    calculate_detour = ctx['calculate_detour']
    calculate_detour_parking_lots = ctx['calculate_detour_parking_lots']
    multiple_route_alternatives = ctx['multiple_route_alternatives']
    simulation_area_poly = ctx['simulation_area_poly']
    area_boundary = ctx['area_boundary']
    max_intermediate_excursion_m = ctx['max_intermediate_excursion_m']
    boundary_offset_before_entry_m = ctx['boundary_offset_before_entry_m']
    boundary_offset_after_exit_m = ctx['boundary_offset_after_exit_m']

    try:
        route_dict = route if isinstance(route, dict) else (route.to_dict() if hasattr(route, 'to_dict') else dict(route))
        route_geometry_3035 = route_dict.get('route_geometry_3035', None)
        is_multi_route = multiple_route_alternatives > 0

        # Build per-alternative lists; for single-route, wrap in a list for uniform handling
        if is_multi_route:
            n_alts = len(route_dict['route_coordinates'])
            coords_list = route_dict['route_coordinates']
            segs_list = route_dict['route_segments']
            road_env_list = route_dict.get('road_environment') or [None] * n_alts
            edge_ids_list = route_dict.get('edge_ids') or [None] * n_alts
            geom_list = route_geometry_3035 if isinstance(route_geometry_3035, list) else [route_geometry_3035] * n_alts
        else:
            n_alts = 1
            coords_list = [route_dict['route_coordinates']]
            segs_list = [route_dict['route_segments']]
            road_env_list = [route_dict.get('road_environment')]
            edge_ids_list = [route_dict.get('edge_ids')]
            geom_list = [route_geometry_3035]

        # Process all alternatives: compute segments and find charging stations for each
        all_raw_segments = []
        all_segments_with_stations = []
        for alt_idx in range(n_alts):
            alt_raw = process_route_with_graphhopper(
                transformer, transformer_reverse, enable_elevation_data,
                route_coordinates=coords_list[alt_idx],
                route_segments=segs_list[alt_idx],
                road_environment=road_env_list[alt_idx],
                edge_ids=edge_ids_list[alt_idx],
                route_geometry_3035=geom_list[alt_idx]
            )
            all_raw_segments.append(alt_raw)

            alt_stations = find_charging_stations_along_route(
                route_edge_ids=edge_ids_list[alt_idx],
                route_coordinates=coords_list[alt_idx],
                stations_np=stations_np,
                station_reachability_forth=station_reachability_forth,
                station_reachability_back=station_reachability_back,
                route_geometry_3035=geom_list[alt_idx],
                calculate_detour=calculate_detour
            )
            alt_with_stations = map_stations_to_segments(
                segments=alt_raw,
                stations=alt_stations,
                station_type=StationType.public_cpo.value
            )
            all_segments_with_stations.append(alt_with_stations)

        # Select the alternative that leaves the smallest largest gap between charging
        # stations along the route (ties broken by whichever has more stations). This is
        # purely geometric/detour-based, independent of any per-agent SOC or battery
        # assumption - actual SOC/HOS feasibility is the simulation's job at runtime, not
        # preprocessing's; this only decides which single GraphHopper alternative gets
        # committed to bet_list, since the simulation can't switch alternatives later.
        selected_idx = 0
        if is_multi_route:
            route_lengths = route_dict.get('route_distance_m')
            best_key = None
            for alt_idx in range(n_alts):
                alt_length = _alt_route_length(route_lengths, alt_idx)
                max_gap, n_stations = compute_max_station_gap(all_segments_with_stations[alt_idx], alt_length)
                key = (max_gap, -n_stations)
                if best_key is None or key < best_key:
                    best_key = key
                    selected_idx = alt_idx

        route_segments_with_stations = all_segments_with_stations[selected_idx]
        selected_raw_segments = all_raw_segments[selected_idx]

        # Map parking lots to the selected route's raw segments
        if parking_lots_np is not None:
            parking_lots_along_route = find_charging_stations_along_route(
                route_edge_ids=edge_ids_list[selected_idx],
                route_coordinates=coords_list[selected_idx],
                stations_np=parking_lots_np,
                station_reachability_forth=parking_reachability_forth,
                station_reachability_back=parking_reachability_back,
                route_geometry_3035=geom_list[selected_idx],
                calculate_detour=calculate_detour_parking_lots
            )
            route_segments_with_parkings = map_stations_to_segments(
                segments=selected_raw_segments,
                stations=parking_lots_along_route,
                station_type=StationType.public_parking.value
            )
        else:
            route_segments_with_parkings = None

        # Length and endpoints of the alternative that was actually selected above. The caller
        # reads route_distance_m/route_coordinates off alternative 0 (it cannot know
        # selected_idx, which is decided here), so these have to be reported back for *every*
        # row, not only for the truncated ones below: a row that keeps alternative 0's length
        # while carrying alternative k's segments hands the simulation two different routes.
        # The movement model's horizon is distance_to_destination and the planner's is
        # len(route_segments); when they disagree the truck exhausts one while the other still
        # shows tens of km to go, and drive() then re-fires "arrived at planned stop" every tick
        # without ever advancing. Deriving the length from the segment list rather than from
        # GraphHopper's reported distance makes distance_to_destination == route_segments[-1][5]
        # hold by construction, which is the invariant the two horizons actually need.
        selected_length_m = (route_segments_with_stations[-1][5] if route_segments_with_stations
                             else _alt_route_length(route_dict.get('route_distance_m'), selected_idx))
        selected_origin = (coords_list[selected_idx][0][0], coords_list[selected_idx][0][1])
        selected_destination = (coords_list[selected_idx][-1][0], coords_list[selected_idx][-1][1])

        # If the selected alternative has an intermediate excursion outside the simulation area
        # longer than max_intermediate_excursion_m (e.g. a detour through a neighboring country
        # with no mapped charging infrastructure - see find_longest_inarea_stretch's docstring),
        # reduce both segment lists to whichever in-area stretch is actually longest (not
        # necessarily the first one, if the route crosses the border more than once) and
        # re-index them relative to that stretch's own start. Distance that used to be part of
        # the route but now falls before/after the kept stretch is folded into
        # extra_dist_before_m/extra_dist_after_m instead of being discarded, so the caller adds
        # it to distance_before_entry/distance_after_exit rather than zeroing them.
        extra_dist_before_m = 0.0
        extra_dist_after_m = 0.0
        stretch = find_longest_inarea_stretch(
            geom_list[selected_idx], transformer_reverse,
            simulation_area_poly, area_boundary, max_intermediate_excursion_m,
            boundary_offset_before_entry_m, boundary_offset_after_exit_m
        )
        if stretch is not None:
            start_dist_m, end_dist_m, start_lon, start_lat, end_lon, end_lat, total_length_m = stretch
            route_segments_with_stations = _trim_and_reindex_segments(route_segments_with_stations, start_dist_m, end_dist_m)
            if route_segments_with_parkings is not None:
                route_segments_with_parkings = _trim_and_reindex_segments(route_segments_with_parkings, start_dist_m, end_dist_m)
            selected_length_m = route_segments_with_stations[-1][5] if route_segments_with_stations else max(end_dist_m - start_dist_m, 0.0)
            selected_origin = (start_lon, start_lat)
            selected_destination = (end_lon, end_lat)
            extra_dist_before_m = start_dist_m
            extra_dist_after_m = max(total_length_m - end_dist_m, 0.0)

        return (idx, route_segments_with_stations, route_segments_with_parkings, selected_length_m, selected_destination, selected_origin, extra_dist_before_m, extra_dist_after_m)
    except Exception as e:
        print(f"Error processing route {idx}: {e}")
        return (idx, route['route_segments'], None, None, None, None, 0.0, 0.0)


def compute_max_station_gap(route_segments, route_length=None):
    """Return (max_gap_m, n_stations) for a route's mapped charging stations: the largest
    uncovered distance between consecutive stations along the route, including the gap
    from the route start to the first station and (if route_length is known) from the
    last station to the route end. Used to pick between GraphHopper route alternatives -
    purely geometric, no SOC/battery assumption involved.
    Station tuple indices: 0=id, 1=lat, 2=lon, 3=dist_along_route, 4=time_along_route_s,
    5=fraction_on_segment, 6=detour_time, 7=detour_distance, 8=type (cpo=1, parking_lot=0),
    9=detour_time_back, 10=detour_distance_back.

    A gap is the distance actually driven between two consecutive charging opportunities: the
    route distance between their positions, plus the return leg of the station being left and the
    outbound leg of the one being approached. The detours are therefore kept out of the positions
    and added per gap - folding them into the position and diffing instead subtracts the leaving
    station's own detour, which is harmless only while every detour is zero."""
    positions = []
    detour_out = []
    detour_back = []
    for segment in route_segments:
        if segment[9] and segment[9][0][8] == 1:  # first charging station tagged to this segment
            station = segment[9][0]
            positions.append(station[3])
            detour_out.append(station[7])
            detour_back.append(station[10])

    if not positions:
        return (route_length if route_length is not None else float('inf')), 0

    # Route start -> first station, then station i -> station i+1 for each consecutive pair
    gaps = [positions[0] + detour_out[0]]
    for i in range(len(positions) - 1):
        gaps.append((positions[i + 1] - positions[i]) + detour_back[i] + detour_out[i + 1])
    if route_length is not None:
        # Last station -> route end
        gaps.append(max(route_length - positions[-1], 0.0) + detour_back[-1])
    return max(gaps), len(positions)


def find_longest_inarea_stretch(route_line, transformer_reverse, area_poly, area_boundary, max_excursion_m, offset_before_entry_m=0.0, offset_after_exit_m=0.0):
    """Return (start_dist_m, end_dist_m, start_lon, start_lat, end_lon, end_lat, total_length_m)
    marking the longest stretch of the route that stays within the simulation area, if the route
    has at least one intermediate excursion outside the area longer than max_excursion_m (e.g. a
    detour through a neighboring country with no mapped charging infrastructure) - else None,
    meaning the route doesn't need to be reduced to a single in-area stretch.

    route_line is the route's geometry already in the same projected CRS as area_poly/area_boundary
    (EPSG:3035) - the caller (process_single_route) already has this precomputed as
    geom_list[selected_idx] from create_bet_df's batched, vectorized gdf_routes.to_crs() transform,
    so this deliberately doesn't re-transform the raw lon/lat coordinates itself (that would redo,
    per route and via a much slower per-call path, work already done once for the whole chunk).

    offset_before_entry_m/offset_after_exit_m mirror boundary_offset_before_entry_m/
    boundary_offset_after_exit_m (model_initialization_bet_traffic.py): the kept stretch's start/end
    are pushed outward past the literal border crossing by these amounts (clamped to the route's
    own bounds) for the same reason those are applied to the route's overall entry/exit - an exact
    political-border cut is an arbitrary place to start/end a simulated leg, so a small buffer is
    kept consistent with how the route's true origin/destination boundary crossing is already
    handled, applied here too since this crossing is otherwise treated no differently.

    This is deliberately independent of distance_before_area_entry/distance_after_area_exit
    (model_initialization_bet_traffic.py): those only look at the route's very first and very
    last crossing of the area boundary, so a route that enters, exits, and re-enters is recorded
    as if it stayed inside the whole time, and a route crossing the border more than twice would
    have its longest in-area run picked arbitrarily (whichever happens to be first) rather than
    correctly. This instead considers every boundary crossing and every resulting in-area
    interval, keeping whichever is actually longest regardless of where it falls along the route.
    """
    if route_line is None or len(route_line.coords) < 2:
        return None

    crossings = area_boundary.intersection(route_line)
    if crossings.is_empty:
        return None
    if isinstance(crossings, Point):
        sorted_points = [crossings]
    elif isinstance(crossings, MultiPoint):
        sorted_points = sorted(crossings.geoms, key=lambda pt: route_line.project(pt))
    else:
        try:
            sorted_points = sorted((g for g in crossings.geoms if isinstance(g, Point)), key=lambda pt: route_line.project(pt))
        except AttributeError:
            return None
    if not sorted_points:
        return None

    total_length_m = route_line.length
    boundaries = [0.0] + [route_line.project(p) for p in sorted_points] + [total_length_m]
    intervals = []  # (start, end, inside)
    for i in range(len(boundaries) - 1):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]
        if seg_end <= seg_start:
            continue
        midpoint = route_line.interpolate((seg_start + seg_end) / 2.0)
        intervals.append((seg_start, seg_end, area_poly.contains(midpoint)))

    # Only step in if a genuine excursion exists (an outside interval longer than max_excursion_m)
    # - a route that merely brushes the boundary for a few hundred meters shouldn't get carved up.
    has_real_excursion = any((not inside) and (end - start) > max_excursion_m for start, end, inside in intervals)
    if not has_real_excursion:
        return None

    inside_intervals = [(start, end) for start, end, inside in intervals if inside]
    if not inside_intervals:
        return None  # pathological: route never actually enters the area

    start_dist_m, end_dist_m = max(inside_intervals, key=lambda p: p[1] - p[0])
    start_dist_m = max(0.0, start_dist_m - offset_before_entry_m)
    end_dist_m = min(total_length_m, end_dist_m + offset_after_exit_m)

    start_point = route_line.interpolate(start_dist_m)
    end_point = route_line.interpolate(end_dist_m)
    start_lon, start_lat = transformer_reverse.transform(start_point.x, start_point.y)
    end_lon, end_lat = transformer_reverse.transform(end_point.x, end_point.y)
    return start_dist_m, end_dist_m, start_lon, start_lat, end_lon, end_lat, total_length_m


def _trim_and_reindex_segments(segments, start_dist_m, end_dist_m):
    """Keep only the segments within [start_dist_m, end_dist_m) (cum_dist_in-based) and re-index
    them (and the distance/time fields embedded in each segment, including any mapped stations)
    to be relative to start_dist_m/the segment's own start, instead of the original route start -
    required since the kept stretch found by find_longest_inarea_stretch need not start at
    seg_idx 0 / cum_dist 0 the way a route that's merely truncated at its far end would.
    Segment format: [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out,
    elevation_in, elevation_out, no_road_driving, stations]. Station format (within a segment's
    stations list): [id, lat, lon, dist_along_route, time_along_route_s, fraction_on_segment,
    detour_time, detour_distance, type, detour_time_back, detour_distance_back] -
    dist_along_route/time_along_route_s are absolute (same scale as cum_dist/cum_time) and so need
    the same shift. The detour fields are relative to the station and so are left untouched.
    """
    kept = [seg for seg in segments if start_dist_m <= seg[4] < end_dist_m]
    if not kept:
        return []

    offset_dist = kept[0][4]
    offset_time = kept[0][2]
    reindexed = []
    for new_idx, seg in enumerate(kept):
        new_seg = list(seg)
        new_seg[0] = new_idx
        new_seg[2] -= offset_time
        new_seg[3] -= offset_time
        new_seg[4] -= offset_dist
        new_seg[5] -= offset_dist
        shifted_stations = []
        for st in new_seg[9]:
            st = list(st)
            st[3] -= offset_dist
            st[4] -= offset_time
            shifted_stations.append(st)
        new_seg[9] = shifted_stations
        reindexed.append(new_seg)
    return reindexed


def get_input_files(params, transformer):
    """Load traffic tours, charging infrastructure, and NUTS3 geodata required for BET initialisation.

    Vehicle/battery profiles are no longer loaded here: which profile each tour gets is decided
    at simulation init time from the run's vehicle_profile_shares config (see main.py's
    initialize_bet_agents), not baked into bet_list at preprocessing time.
    """

    # ## Import battery properties
    # try:
    #     if battery_profile is not None and len(battery_profile) > 0:
    #         battery_profiles = {}
    #         for profile in battery_profile:
    #             profile_path = os.path.join(params["battery_profiles_path"], profile + ".yaml")
    #             battery_profiles[profile] = BatteryModelSimple(profile_path)

    # except Exception as e:
    #     print(f"Error loading battery profiles: {e}")
    #     print("Please provide minimum 1 valid battery profiles. The battery properties are essential for the simulation.")
    #     # Kill the simulation if the battery profiles cannot be loaded, as the battery properties are essential for the simulation
    #     sys.exit(1)



    # Import BET population initialization data
    bet_population_initialization = pd.read_csv(params['data_bet_population_initialization'], index_col=0)
    # Import start time distribution for the BET
    start_time_dist_df = pd.read_csv(params.get('data_bet_start_time_distribution', ''), header=0)
    # Import payload distribution for the BET
    df_payload_distribution = pd.read_csv(params['data_bet_payload_distribution'], header=0)
    # Import acceleration distribution for the BET
    df_acceleration_distribution = pd.read_csv(params['data_bet_acceleration_distribution'], header=0)
    # Import average velocity distribution for the BET
    df_vel = pd.read_csv(params['data_bet_velocity_avg_distribution'], header=0)
    
    # Import powertrain efficiency map
    powertrain_efficiency_map = pd.read_csv(params['powertrain_efficiency_map'], header=0)
    
    ## Charging Infrastructure Data
    # Import general charging infrastructure data
    # df_charging_infrastructure = pd.read_csv(params['data_charging_infrastructure'])
    cpo_list = pd.read_parquet(params['cpo_list'])
    # Only keep the relevant columns id, lon, lat
    cpo_list["lon"] = cpo_list["location"].str[0]
    cpo_list["lat"] = cpo_list["location"].str[1]

    cpo_list['agent_id'] = cpo_list['agent_id']
    df_charging_infrastructure = cpo_list[['agent_id', 'lon', 'lat']].copy()
    # Rename agent_id to id
    df_charging_infrastructure.rename(columns={'agent_id': 'id'}, inplace=True)
    del cpo_list

    ## If selected, import parking lot data as well
    if params['enable_parkings']:
        parking_lots = pd.read_parquet(params['parking_list'])
        parking_lots["lon"] = parking_lots["location"].str[0]
        parking_lots["lat"] = parking_lots["location"].str[1]
        df_parkings = parking_lots[['agent_id', 'lon', 'lat']].copy().rename(columns={'agent_id': 'id'})
        del parking_lots
    else:
        df_parkings = None

    ## Import and process global simulation area data
    gdf_border_load = gpd.read_file(params['state_borders'])
    gdf_border_proj = gdf_border_load.to_crs("EPSG:3035")

    # Filter and combine all specified simulation areas into one geometry (use EPSG:3035 for accurate union)
    area_names = params['simulation_area_name']
    combined_poly = gdf_border_proj[gdf_border_proj["ISO3166-2"].str.lower().isin([s.lower() for s in area_names])].union_all()
    # Create GeoSeries with the combined polygon in EPSG:3035
    gdf_sim_geoseries = gpd.GeoSeries([combined_poly], crs="EPSG:3035")

    ## Import NUTS3 regions and filter to simulation area
    gdf_nuts_load = gpd.read_file(params["nuts_regions"])
    gdf_nuts_load["LEVL_CODE"] = gdf_nuts_load["LEVL_CODE"].astype(int)
    gdf_nuts_filtered = gdf_nuts_load[gdf_nuts_load["LEVL_CODE"] == 3]
    del gdf_nuts_load
    gc.collect()

    # --- Preprocess bins into numeric ranges ---
    avg_velocity_bins = []
    for _, row in df_vel.iterrows():
        avg_velocity_bins.append({
            "low": row["interval_left"],
            "high": row["interval_right"],
            "avg_speed": row["avg_speed_kmh"] / 3.6     # in m/s
        })

    return df_charging_infrastructure, gdf_sim_geoseries, powertrain_efficiency_map, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered, df_parkings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Model Initialization', description="Creates lists and preliminary files for the agent simulation.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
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
    print(tick("Loading input files..."))
    df_charging_infrastructure, gdf_sim_geoseries, powertrain_efficiency_map, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered, df_parkings = get_input_files(params, transformer)

    print(tick("Creating BETs with timetable and payload depending of demanded number of BET..."))
    od_pool, n_bet = build_od_pool(bet_population_initialization, avg_velocity_bins, params)
    df_truck_tours_simulation = sample_tours(od_pool, n_bet, df_payload_distribution, start_time_dist_df, params)
    df_truck_tours_simulation.to_csv(utils.find_free_filename("data/initialization/truck_tours_simarea/df_truck_tours_simulation.csv"))

    print(tick("Creating BET population..."))
    # No local graph needed - GraphHopper on workstation has full Europe OSM data
    # A tour can come back rejected from create_bet_df (unroutable, or too short once truncated
    # for a too-long intermediate excursion outside the simulation area - see
    # find_intermediate_excursion_cut_point) - resample that many replacements from the same
    # weighted OD pool and reprocess just those, so the final population still lands on n_bet
    # instead of silently shrinking. Capped in case a replacement keeps landing on tours that
    # also get rejected.
    max_resample_rounds = 5
    writer_state = {'writer': None}
    agent_id_counter = 0
    tours_to_process = df_truck_tours_simulation
    for round_idx in range(max_resample_rounds):
        agent_id_counter, n_rejected = create_bet_df(
            transformer, transformer_reverse, params, df_charging_infrastructure, tours_to_process, df_parkings,
            gdf_sim_geoseries, agent_id_start=agent_id_counter, writer_state=writer_state
        )
        if n_rejected == 0:
            break
        print(tick(f"Round {round_idx + 1}: {n_rejected} tour(s) rejected - resampling replacements from the same OD pool..."))
        tours_to_process = sample_tours(od_pool, n_rejected, df_payload_distribution, start_time_dist_df, params)
    else:
        print(f"Warning: still {n_rejected} tour(s) short after {max_resample_rounds} resampling rounds; final population is smaller than the requested n_bet.")

    if writer_state['writer'] is not None:
        writer_state['writer'].close()
    # Multi-day simulations reuse this same bet_list.parquet for every day: the simulation
    # reloads it and shifts start_time to each day's date at runtime (see Charging_Market.step
    # in src/main.py), so no separate per-day file needs to be pre-generated here.

    print(tick("Model initialization completed."))