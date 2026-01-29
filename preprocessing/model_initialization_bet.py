import sys
import os
import numpy as np
import math
import ast
import json
import yaml
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, MultiPoint
from shapely.ops import split, linemerge, transform, substring
from pyproj import Transformer
from scipy.stats import norm, skewnorm, truncnorm
from datetime import datetime, timedelta
import time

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
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("tkAgg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import utils
from src.utils.graphhopper_routing import GraphHopperRouter
from src.utils.process_routes_graphhopper import routing_with_graphhopper_batch, process_route_with_graphhopper, map_stations_to_segments
from src.utils.find_cpo_along_route import find_charging_stations_along_route, build_station_map
from src.utils.road_grid import build_nuts3_road_grids, assign_random_coordinate
from src.utils.enums import ChargerType, StopType
from src.utils.enums import BETActivity, BETArrival, BETActivityGoal, BETDestination, BETReservationStrategy, BETReservationChargerTypeFlexibility, BETIntelligence, ChargingContract, CPOBookingIntelligence, CPOEnergyManagementIntelligence, CPOIntelligence


"""BET"""
# agent_id, start_time, battery_capacity, charging_curve, charging_power_max, mass, payload_max, electric_machine_map, velocity_max, height, width, length, c_w, rolling_resistance, behaviour_intelligence, reservability, charging_contract, activity, arrival, activity_goal, start_location, goal_location, current_location, network_state, route, traveled_distance, traveled_time_since_last_stop, total_traveled_time, distance_to_goal, time_to_goal, time_parking, time_charging, time_queueing, time_pausing, charging_power, velocity, payload, eta, soc, soc_min, soh, soc_goal, charge_price_accept, charging_break_duration_accept, pausing_goal

def create_bet_df(transformer, transformer_reverse, params, truck_params, battery_params, df_charging_infrastructure, df_truck_tours, powertrain_efficiency_map, battery_resistance_internal_data, battery_ocv_charge_data, battery_ocv_discharge_data, battery_charging_data, df_acceleration_distribution, gdf_nuts_filtered): #em_trq, em_rpm, powertrain_efficiency):
    """
    Create BET agent dataframe with routes from GraphHopper
    
    No local graph needed - GraphHopper on workstation has full Europe OSM data
    """
    
    # em_trq_map = em_trq.to_numpy()
    # em_rpm_map = em_rpm.to_numpy()
    # powertrain_efficiency_map = powertrain_efficiency.to_numpy()
    
    # Scale the efficiency map according to the maximum torque given for the truck electric machine
    em_scaling_factor = truck_params['torque_max'] / powertrain_efficiency_map['rear_motor_torque'].max()
    sorted_df_powertrain_efficiency_map = powertrain_efficiency_map.sort_values(by='engine_rpm')
    # em_trq_map = sorted_df_powertrain_efficiency_map['rear_motor_torque'].to_numpy() * em_scaling_factor
    # em_rpm_map = sorted_df_powertrain_efficiency_map['engine_rpm'].to_numpy()
    # powertrain_efficiency = sorted_df_powertrain_efficiency_map['Eff_T2W'].to_numpy()
    
    em_trq_scaled = sorted_df_powertrain_efficiency_map['rear_motor_torque'] * em_scaling_factor
    powertrain_efficiency = np.array(list(zip(sorted_df_powertrain_efficiency_map['engine_rpm'], em_trq_scaled, sorted_df_powertrain_efficiency_map['Eff_T2W'])))

    # Get the maximum torque over rpm from the efficiency map
    percent_step = 0.075
    bin_centers = np.array([245, 495, 737, 980, 1225, 1470, 1965, 2455, 3200, 3910, 4900, 5870, 6870, 7900, 9400, 10650, 12150, 13600])
    results = []
    for center in bin_centers:
        lower = center * (1.0 - percent_step)
        upper = center * (1.0 + percent_step)
        subset = sorted_df_powertrain_efficiency_map[(sorted_df_powertrain_efficiency_map['engine_rpm'] >= lower) & (sorted_df_powertrain_efficiency_map['engine_rpm'] < upper)]
        if not subset.empty:
            max_row = subset.loc[subset['rear_motor_torque'].idxmax()]
            results.append((max_row['engine_rpm'], max_row['rear_motor_torque']))
    max_torque_array = np.array(results)


    # print(sorted_df_powertrain_efficiency_map.)
    # with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #     print(sorted_df_powertrain_efficiency_map)

    # print(max_torque_array)

    # Battery inner resistsance and ocv
    # battery_r_int = battery_resistance_internal_data['R_Ch(T=298.15)'].to_numpy()
    # battery_r_soc = battery_resistance_internal_data['SOC'].to_numpy()
    # battery_ocv = battery_ocv_data['OCV'].to_numpy()
    # battery_ocv_soc = battery_ocv_data['SOC'].to_numpy()
    # battery_charging = battery_charging_data['C_rate'].to_numpy()
    # battery_charging_soc = battery_charging_data['SOC'].to_numpy()


    # Battery properties:
    battery_r_int_curve = np.array(list(zip(battery_resistance_internal_data['SOC'], battery_resistance_internal_data[params['temp_R_int']])))
    battery_ocv_charge_curve = np.array(list(zip(battery_ocv_charge_data['SOC'], battery_ocv_charge_data['OCV'])))
    battery_ocv_discharge_curve = np.array(list(zip(battery_ocv_discharge_data['SOC'], battery_ocv_discharge_data['OCV'])))
    # battery_charging_curve = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[battery_params['charging_curve']])))
    C_rate_max_ccs = truck_params['charging_power_max'][ChargerType.ccs.value] / truck_params['battery_capacity']
    C_rate_max_mcs = truck_params['charging_power_max'][ChargerType.mcs.value] / truck_params['battery_capacity']
    # C_rate_max_lpc = truck_params['charging_power_max'][2] / truck_params['battery_capacity']

    # battery_charging_curve = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[params['charging_curve_ccs']] * C_rate_max_ccs, battery_charging_data[params['charging_curve_mcs']] * C_rate_max_mcs, battery_charging_data[params['charging_curve_lpc']] * C_rate_max_lpc)))
    battery_charging_curve = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[params['charging_curve_ccs']] * C_rate_max_ccs, battery_charging_data[params['charging_curve_mcs']] * C_rate_max_mcs)))
    # battery_charging_curve_ccs = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[params['charging_curve']] * C_rate_max_ccs, battery_charging_data[params['charging_curve']] * C_rate_max_mcs))).T
    # battery_charging_curve_mcs = np.array(list(zip(battery_charging_data['SOC'], battery_charging_data[params['charging_curve']] * C_rate_max_mcs))).T

    cell_n_total = math.ceil(truck_params['battery_capacity'] / (battery_params["cell_Q_nom"] * battery_params["cell_U_nom"]))
    cell_n_serial = math.floor(truck_params["vehicle_voltage"] * 1.25 / battery_params["cell_U_max"])
    cell_n_parallel = math.ceil(cell_n_total / cell_n_serial)
    Q_battery = cell_n_parallel * battery_params["cell_Q_nom"]
    U_battery_nominal = cell_n_serial * battery_params["cell_U_nom"]
    U_battery_min = cell_n_serial * battery_params["cell_U_min"]
    U_battery_max = cell_n_serial * battery_params["cell_U_max"]
    # I_discharge_max = 
    # I_charge_ccs_max = C_rate_max_ccs * Q_battery
    # I_charge_mcs_max = C_rate_max_mcs * Q_battery

    # Acceleration distribution:
    df_acceleration_distribution["lower"] = df_acceleration_distribution["speed_bin"].str.extract(r"\[(.*?),")[0].astype(float)
    df_acceleration_distribution["upper"] = df_acceleration_distribution["speed_bin"].str.extract(r",(.*?)\)")[0].astype(float)
    acceleration_distribution = np.array(list(zip(df_acceleration_distribution["lower"], df_acceleration_distribution["upper"], df_acceleration_distribution['avg_acc_pos'], df_acceleration_distribution['avg_acc_neg'])))
    

    # Amount of requested BET
    number_bet = len(df_truck_tours)

    # Maximum possible payload
    payload_max = truck_params['vehicle_mass_max'] - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])

    # # Calculate initial BET SOC depending on the traveled distance before entering the simulation area
    # soc_start = ([params['soc_initial']] * number_bet)
    # delta_soc_before_entry = [(dist * truck_params['consumption_parametrization']) / truck_params['battery_capacity'] for dist in df_truck_tours['dist_before_entry']]

    # # Calculate adjusted SOC after pre-entry distance and potential pre-charging
    # soc_adjusted = []
    # for dist, delta_soc in zip(df_truck_tours['dist_before_entry'], delta_soc_before_entry):
    #     # Calculate number of full pre-entry charge stops
    #     n_charge_stops_before_entry = math.floor(delta_soc / params["soc_min_preprocess"])
    #     # Estimate distance covered using charging stops before entering simulation
    #     dist_pre_charging = (n_charge_stops_before_entry * params["soc_min_preprocess"] * truck_params["battery_capacity"] / truck_params['consumption_parametrization'])
    #     # Calculate effective SOC at simulation start
    #     soc_initial = params["soc_initial"] - ((dist - dist_pre_charging) * truck_params['consumption_parametrization'] / truck_params["battery_capacity"])
    #     soc_adjusted.append(max(0.0, min(1.0, soc_initial)))  # Keep SOC in [0, 1] bounds

    # # Replace soc_start with adjusted values
    # soc_initial = soc_adjusted
    
    # GraphHopper on workstation expects EPSG:4326 (lat/lon) coordinates
    # Keep original coordinates for GraphHopper routing
    # origin_coords_array = list(zip(df_truck_tours['origin_location_lon'], df_truck_tours['origin_location_lat']))  # (lon, lat)
    # destination_coords_array = list(zip(df_truck_tours['destination_location_lon'], df_truck_tours['destination_location_lat']))  # (lon, lat)
    
    # Calculate the routes for the trucks using GraphHopper (Europe OSM on workstation)
    # No local graph needed - GraphHopper works directly with coordinates
    # Use more workers for faster routing (adjust based on server capacity)
    n_workers = params.get('n_workers_routing', 10)  # Default to 10 parallel workers
    batch_size = params.get('routing_batch_size', 2000)  # Default batch size
    bet_initialization_enable_routing = params.get('bet_initialization_enable_routing', True)
    bet_initialization_enable_route_processing = params.get('bet_initialization_enable_route_processing', True)


    # Assign random origin and destination coordinates for routes starting / ending inside the simulation area
    
    ## Generate from NUTS3 road grid sampling (original behaviour)
    # GraphHopper and grid settings
    graphhopper_url = params.get("graphhopper_url", "http://localhost:8989")
    routing_profile = params.get('routing_profile', 'car')
    max_detour_time=params.get("cpo_max_detour_time", 120)
    enable_elevation_data = params.get('enable_elevation_data', False)
    
    # Initialize GraphHopper router once
    graphhopper_router = GraphHopperRouter(
        base_url=graphhopper_url, 
        profile=routing_profile, 
        points_encoded=False,
        instructions=False, 
        calc_points=True,
        elevation=enable_elevation_data,
        details=['distance', 'time', 'edge_id', 'road_environment'],
        timeout=50, 
        max_workers=n_workers
    )
    
    # Build station map once if route processing is enabled
    if bet_initialization_enable_route_processing:
        station_reachability = build_station_map(
            stations=df_charging_infrastructure.to_dict('records'), 
            router=graphhopper_router,
            time_limit=max_detour_time
        )
        # Pre-transform station geometries to EPSG:3035 to avoid repeated transforms later
        lon = df_charging_infrastructure['lon'].to_numpy(dtype=float)
        lat = df_charging_infrastructure['lat'].to_numpy(dtype=float)
        xs, ys = transformer.transform(lon, lat)
        ids = df_charging_infrastructure['id'].to_numpy(dtype=int)

        # Build a 2D float array: [id, lon, lat, x3035, y3035]
        stations_np = np.column_stack((ids.astype(float), lon, lat, xs, ys))

    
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

        # Store original indices for later filtering
        valid_tour_indices.extend(df_chunk_valid['index'].tolist())
        # df_chunk_valid = df_chunk_valid.drop(columns=['index'])
        
        # Extract routing results
        chunk_origin_locations = [(route[0][0], route[0][1]) for route in routes_list_chunk_valid['route_coordinates']]
        chunk_destination_locations = [(route[-1][0], route[-1][1]) for route in routes_list_chunk_valid['route_coordinates']]
        chunk_route_lengths_m = routes_list_chunk_valid['route_distance_m'].tolist()
        # chunk_route_coordinates_list = routes_list_chunk_valid['route_coordinates'].tolist()
        # Process route segments if enabled
        if bet_initialization_enable_route_processing:
            # Pre-transform all routes to EPSG:3035 in a vectorized batch (much faster)
            print(f"Pre-transforming {len(routes_list_chunk_valid)} routes to EPSG:3035...")
            route_linestrings_4326 = []
            for coords in routes_list_chunk_valid['route_coordinates']:
                coords_2d = [(c[0], c[1]) for c in coords]
                route_linestrings_4326.append(LineString(coords_2d))
            
            # Batch transform using geopandas (vectorized)
            gdf_routes = gpd.GeoDataFrame(geometry=route_linestrings_4326, crs="EPSG:4326").to_crs(epsg=3035)
            routes_list_chunk_valid['route_geometry_3035'] = gdf_routes.geometry.tolist()
            print(f"Processing route segments with GraphHopper using {n_workers} workers...")
            
            # Prepare arguments for parallel processing: pass required objects per task (no initializer)
            process_args = [
                (
                    transformer,
                    transformer_reverse,
                    idx,
                    routes_list_chunk_valid.iloc[idx].to_dict(),
                    stations_np,
                    enable_elevation_data,
                    station_reachability
                )
                for idx in range(len(routes_list_chunk_valid))
            ]

            # Process routes in parallel without initializer (objects passed per task)
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                results = list(tqdm(
                    executor.map(process_single_route, process_args),
                    total=len(process_args),
                    desc=f"Processing routes (chunk {chunk_idx + 1}/{n_chunks})"
                ))
            
            # Sort results by index and extract processed segments
            results.sort(key=lambda x: x[0])
            chunk_route_segments = [result[1] for result in results]
        else:
            chunk_route_segments = [routes_list_chunk_valid.at[idx, 'route_segments'] for idx in range(len(routes_list_chunk_valid))]
        # Save minimal chunk results to disk (origin/destination coords, route length, route segments)
        chunk_orig_indices = df_chunk_valid['index'].tolist()
        chunk_df = pd.DataFrame({
            'orig_index': chunk_orig_indices,
            'origin_lon': [c[0] for c in chunk_origin_locations],
            'origin_lat': [c[1] for c in chunk_origin_locations],
            'dest_lon': [c[0] for c in chunk_destination_locations],
            'dest_lat': [c[1] for c in chunk_destination_locations],
            'route_length_m': chunk_route_lengths_m,
            'route_segments_json': [json.dumps(s) for s in chunk_route_segments]
        })
        chunk_file = os.path.join(temp_dir, f'bet_chunk_{chunk_idx}.parquet')
        chunk_df.to_parquet(chunk_file, index=False, compression='snappy')
        chunk_files.append(chunk_file)
        
        # Clean up chunk data
        del gdf_routes, df_chunk, df_routing_coords, df_chunk_valid, routable_mask, routes_list_chunk, routes_list_chunk_valid, chunk_df, results, process_args
        gc.collect()
    
    # Filter df_truck_tours to only valid (routable) tours
    df_truck_tours = df_truck_tours.loc[valid_tour_indices].reset_index(drop=True)
    number_bet = len(df_truck_tours)
    print(f"\nCompleted processing all chunks. Total valid tours: {number_bet}")

    # Build final df_bet_agents by streaming chunk files and writing to Parquet
    output_file = params.get('bet_list', 'data/initialization/bet_list.parquet')
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # mapping from original index to new (filtered) index
    orig_to_new = {orig: new for new, orig in enumerate(valid_tour_indices)}

    # Extract arrays/slices from filtered df_truck_tours for later use
    payload = df_truck_tours['payload'].astype(float).to_numpy()
    consumption_parametrization = df_truck_tours['consumption_parametrization'].to_numpy()    # kWh/km
    velocity_avg = df_truck_tours['velocity_avg'].astype(float).to_numpy()  # m/s
    start_time = df_truck_tours['start_time'].tolist()
    soc_initial = df_truck_tours['soc_initial'].tolist()
    time_driving_initial = df_truck_tours['time_driving_initial'].tolist()
    time_driving_total_initial = df_truck_tours['time_driving_total_initial'].tolist()
    distance_before_entry = df_truck_tours['dist_before_entry'].tolist()
    distance_after_exit = df_truck_tours['dist_after_exit'].tolist()
    preferred_charger_type = params['preferred_charger_type']

    parquet_writer = None
    first_write = True
    global_agent_counter = 0

    for chunk_file in chunk_files:
        cdf = pd.read_parquet(chunk_file)
        n_rows = len(cdf)
        positions = [orig_to_new[int(x)] for x in cdf['orig_index'].tolist()]

        # Slices from filtered df_truck_tours for these positions
        start_time_slice = [start_time[pos] for pos in positions]
        payload_slice = [payload[pos] for pos in positions]
        time_driving_initial_slice = [time_driving_initial[pos] for pos in positions]
        time_driving_total_initial_slice = [time_driving_total_initial[pos] for pos in positions]
        soc_initial_slice = [soc_initial[pos] for pos in positions]
        velocity_avg_slice = [velocity_avg[pos] for pos in positions]

        df_chunk_out = pd.DataFrame({
            'agent_id': list(range(global_agent_counter, global_agent_counter + n_rows)),
            'start_time': start_time_slice,
            'origin_location': list(zip(cdf['origin_lon'].tolist(), cdf['origin_lat'].tolist())),
            'destination_location': list(zip(cdf['dest_lon'].tolist(), cdf['dest_lat'].tolist())),
            'distance_before_entry': [distance_before_entry[pos] for pos in positions],
            'distance_after_exit': [distance_after_exit[pos] for pos in positions],
            'route_segments': cdf['route_segments_json'].tolist(),
            'distance_to_destination': cdf['route_length_m'].tolist(),
            'total_day_driving_time': time_driving_total_initial_slice,
            'time_driving': time_driving_initial_slice,
            'soc': soc_initial_slice,
            'velocity_avg': velocity_avg_slice,
            'payload': payload_slice
        })

        # Add repeated/static fields
        df_chunk_out['battery_properties'] = [[truck_params['battery_capacity'], truck_params['efficiency_charging'], cell_n_total, cell_n_parallel, cell_n_serial, Q_battery, U_battery_nominal, U_battery_min, U_battery_max, battery_params['cell_Q_nom'], battery_params['cell_U_nom'], battery_params['cell_U_min'], battery_params['cell_U_max'], C_rate_max_ccs, C_rate_max_mcs]] * n_rows
        df_chunk_out['charging_curve'] = [json.dumps(battery_charging_curve.tolist()) for _ in range(n_rows)]
        df_chunk_out['charging_power_max'] = [truck_params['charging_power_max']] * n_rows
        df_chunk_out['mass'] = [truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty']] * n_rows
        df_chunk_out['payload_max'] = [payload_max] * n_rows
        df_chunk_out['electric_machine_map'] = [json.dumps(max_torque_array.tolist()) for _ in range(n_rows)]
        df_chunk_out['efficiency_drivetrain'] = [truck_params['efficiency_drivetrain']] * n_rows
        df_chunk_out['power_em_max'] = [[truck_params['power_em_continuous'], truck_params['power_em_peak']]] * n_rows
        df_chunk_out['power_aux_consumers'] = [truck_params['power_aux_consumers']] * n_rows
        df_chunk_out['acceleration_distribution'] = [json.dumps(acceleration_distribution.tolist()) for _ in range(n_rows)]
        df_chunk_out['battery_resistance_internal'] = [json.dumps(battery_r_int_curve.tolist()) for _ in range(n_rows)]
        df_chunk_out['battery_charge_ocv'] = [json.dumps(battery_ocv_charge_curve.tolist()) for _ in range(n_rows)]
        df_chunk_out['battery_discharge_ocv'] = [json.dumps(battery_ocv_discharge_curve.tolist()) for _ in range(n_rows)]
        df_chunk_out['velocity_max'] = [truck_params['velocity_max']] * n_rows
        df_chunk_out['height'] = [truck_params['vehicle_height']] * n_rows
        df_chunk_out['width'] = [truck_params['vehicle_width']] * n_rows
        df_chunk_out['length'] = [truck_params['vehicle_length']] * n_rows
        df_chunk_out['c_w'] = [truck_params['c_w']] * n_rows
        df_chunk_out['c_rr'] = [truck_params['c_rr']] * n_rows
        df_chunk_out['rotational_mass_factor'] = [truck_params['rotational_mass_factor']] * n_rows
        df_chunk_out['behaviour_intelligence'] = [params['bet_behaviour_intelligence']] * n_rows
        df_chunk_out['bet_reservation_strategy'] = [params['bet_reservation_strategy']] * n_rows
        df_chunk_out['reservation_policy'] = [params['reservation_policy']] * n_rows
        df_chunk_out['charging_contract'] = [params['charging_contract']] * n_rows
        df_chunk_out['charger_plugging_time'] = [[params['charger_plugging_in_time'], params['charger_plugging_out_time']]] * n_rows
        df_chunk_out['pausing_regulation'] = [[params['driving_time_max_day'] * 60 * 60, params['driving_time_max_without_break'] * 60 * 60, params['pausing_time_full'] * 60 * 60, params['pausing_time_split_first'] * 60 * 60, params['pausing_time_split_second'] * 60 * 60, params['overnight_time_break_min'] * 60 * 60]] * n_rows
        df_chunk_out['time_of_day'] = [datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")] * n_rows
        df_chunk_out['activity'] = [params['initial_activity']] * n_rows
        df_chunk_out['arrival'] = [-1] * n_rows
        df_chunk_out['activity_goal'] = [params['initial_activity_goal']] * n_rows
        df_chunk_out['traveled_distance'] = [0.0] * n_rows
        df_chunk_out['time_to_goal'] = [0.0] * n_rows
        df_chunk_out['time_parking'] = [0.0] * n_rows
        df_chunk_out['time_charging'] = [0.0] * n_rows
        df_chunk_out['time_queueing'] = [0.0] * n_rows
        df_chunk_out['time_resting'] = [0.0] * n_rows
        df_chunk_out['time_idling'] = [0.0] * n_rows
        df_chunk_out['charging_power'] = [0.0] * n_rows
        df_chunk_out['velocity'] = [0.0] * n_rows
        df_chunk_out['consumption_parametrization'] = [consumption_parametrization[pos] for pos in positions]
        df_chunk_out['eta'] = [0.0] * n_rows
        df_chunk_out['soc_min'] = [params['soc_min']] * n_rows
        df_chunk_out['soc_destination'] = [params['soc_destination']] * n_rows
        df_chunk_out['soh'] = [params['soh_initial']] * n_rows
        df_chunk_out['soc_goal'] = [params['soc_goal_charging']] * n_rows
        df_chunk_out['charging_stats'] = [[preferred_charger_type, -1, -1, -1]] * n_rows
        df_chunk_out['charge_price_accept'] = [params['charge_price_accept']] * n_rows
        df_chunk_out['charging_break_duration_accept'] = [params['charging_break_duration_accept']] * n_rows
        df_chunk_out['pausing_goal'] = [params['pausing_goal']] * n_rows
        df_chunk_out['preferred_charger_type'] = [preferred_charger_type] * n_rows

        # Write or append to Parquet
        table = pa.Table.from_pandas(df_chunk_out)
        if first_write:
            parquet_writer = pq.ParquetWriter(output_file, table.schema, compression='snappy')
            parquet_writer.write_table(table)
            first_write = False
        else:
            parquet_writer.write_table(table)

        global_agent_counter += n_rows
        del cdf, df_chunk_out, table
        gc.collect()

    if parquet_writer is not None:
        parquet_writer.close()
        
    # else:
    #     origin_locations = [(row['origin_location_lon'], row['origin_location_lat']) for _, row in df_truck_tours.iterrows()]
    #     destination_locations = [(row['destination_location_lon'], row['destination_location_lat']) for _, row in df_truck_tours.iterrows()]
    #     route_segments_with_stations_list = [None] * number_bet
    #     route_coordinates_list = [None] * number_bet


    

    # Routes are already coordinate lists from GraphHopper - no need for node lookup
    # start_locations and goal_locations already set above from route coordinates

    # traveled_edge_proportions = [0.0] * number_bet
    # route_next_point_ids = [1] * number_bet

    # # Routes are coordinate points from GraphHopper
    # last_points = [route[0] if len(route) > 1 else None for route in routes]
    # next_points = [route[1] if len(route) > 1 else None for route in routes]

    print("Creating BET agent dataframe...")
    # Final df_bet_agents has been written to Parquet in streaming mode above.
    # Load into memory only if requested and small enough.
    max_in_mem = params.get('max_bet_in_memory', 200000)
    if number_bet <= max_in_mem:
        df_bet_agents = pd.read_parquet(output_file)
        return df_bet_agents
    else:
        print(f"Saved df_bet_agents to {output_file} ({number_bet} rows). Not loading into memory.")
        return None


def create_truck_population(df, df_payload_distribution, avg_velocity_bins, start_time_dist_df, params):    
    # Filter for not empty rows and minimum route length
    # df_transport_population = df[(df['Trips'] != 0) & (df['Passes_SimArea'] == True) & ((df['Route_Length']) >= params["min_route_distance"] * 1000)].copy()
    df_transport_population = df[(df['num_tours'] != 0) & (df['passes_simarea'] == True) & ((df['route_length_in_area']) >= params["min_route_distance"] * 1000)].copy()

    # Calculate traffic flows per day
    df_transport_population_day = df_transport_population.copy()
    df_transport_population_day['num_tours'] = df_transport_population_day['num_tours'] / params["working_days"]

    ## Calculate probability of truck tour happening, depending of amount of tours per day and origin/destination pair and the total amount of tours per day in the simulation area
    total_trips_per_day = math.ceil(df_transport_population_day['num_tours'].sum())
    df_transport_population_day['probability'] = df_transport_population_day['num_tours'] / total_trips_per_day
    ## Calculate average velocity depending on total length of the route
    df_transport_population_day['avg_velocity'] = _get_avg_speed(avg_velocity_bins, (df_transport_population_day['route_length_in_area'] + df_transport_population_day['distance_before_area_entry'] + df_transport_population_day['distance_after_area_exit']))
    ### Create population with start and end region and time
    n_bet = params["n_bet"]
    if n_bet == 'none' or n_bet > total_trips_per_day:
        n_bet = total_trips_per_day
        print("Requested amount of BET (n_bet) is too large for the number of BET in the specified area. Reducing it to maximum BETs in the area: ", total_trips_per_day)
    

    # Precompute sampling
    df_valid = df_transport_population_day[df_transport_population_day['num_tours'] > 0]
    sampled_indices = np.random.choice(
        df_valid.index,
        size=n_bet,
        p=df_valid['num_tours'].values / df_valid['num_tours'].sum(),
        # p=df_valid['Trips'].values,
        replace=True
    )
    df_valid_sampled = df_valid.loc[sampled_indices].reset_index(drop=True)
    del df
    del df_transport_population
    del df_valid
    del df_transport_population_day
    gc.collect()


    # Calculate payload distribution and select randomly from that bimodal distribution
    payload_array = _generate_payload_distribution(df_valid_sampled, df_payload_distribution, params)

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


    # Caluclate the consumption dependency of the payload
    # - differenmtiation between highway and urban (<50km/h). Nach Speth et al 2023: con_urban = 2/3*con_highway
    # - linear correlation bewteen consumption and GVW nach Zähringer:
    #       -> Highway: con_highway(GVW) = 0.371904469 kWh/km + 0.024356869*GVW
    #       -> Urban:   con_urban(GVW) = con_highway(GVW) * 2/3 = (0.371904469 kWh/km + 0.024356869*GVW) * 2/3
    # consumption_parametrization_m = (truck_params['consumption_parametrization'] + truck_params['consumption_dependency_payload'] * (payload_array - (truck_params['consumption_parametrization_mass'] - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])))) / 1000 # kWh/m

    consumption_parametrization_highway = (truck_params['consumption_zero_mass'] + truck_params['consumption_slope_mass'] * (payload_array + truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])) / 1000 # kWh/m
    consumption_parametrization_urban = consumption_parametrization_highway * truck_params['consumption_urban_factor']
    # Build per-sample [urban, highway] consumption parametrization in kWh/m
    # `consumption_parametrization_highway` and `consumption_parametrization_urban` are arrays
    # (kWh/m) computed above; combine them into a list of [urban, highway] pairs
    consumption_parametrization_m = np.column_stack((
        consumption_parametrization_urban,
        consumption_parametrization_highway
    )).tolist()

    # Calculate additional driving time for pre-entry distance and potential pre-pauses
    # `_calc_pre_route_stats` expects a per-sample scalar consumption (kWh/m).
    # Pass the highway consumption array (one scalar per sample) so downstream
    # values remain numeric and `float(consumption_parametrization[pos])` works.
    pre_route_stats = _calc_pre_route_stats(df_valid_sampled, params, consumption_parametrization_highway)
    # output: pre_route_state = [[time_driving_before_entry, time_driving_total_before_entry, time_total_before_entry, soc_init, velocity_avg, time_global_spent_before_entry]...]
    
    time_driving_before_entry = [entry[0] for entry in pre_route_stats]
    time_driving_total_before_entry = [entry[1] for entry in pre_route_stats]
    time_total_before_entry = [entry[2] for entry in pre_route_stats]
    soc_init = ([float(entry[3]) for entry in pre_route_stats])
    # consumption_parametrization = [entry[4] for entry in pre_route_stats]   # kWh/km
    velocity_avg = [entry[4] for entry in pre_route_stats]  # m/s
    time_global_spent_before_entry = np.array([entry[5] for entry in pre_route_stats])  # s


    start_hours = start_time_dist_df["hour"].to_numpy()
    start_probability = start_time_dist_df["p"].to_numpy()
    # Normalize to make a proper PDF
    start_probability = start_probability / start_probability.sum()

    # Sample start time hour for each BET
    chosen_hours = np.random.choice(start_hours, size=len(df_valid_sampled), p=start_probability)

    # Sample start time secons within the chosen hour
    seconds_within_hour = np.random.uniform(low=0, high=3600, size=len(df_valid_sampled))

    # Final start times
    time_seconds = chosen_hours * 3600 + seconds_within_hour

    # Take time driven before entry into account and if start time is after midnight of the simulation day, move it to the beginning of the day
    time_seconds_adjusted = time_seconds + time_global_spent_before_entry
    time_seconds_adjusted = np.mod(time_seconds_adjusted, 24 * 3600)  # wrap around to stay within the day

    # # Round to nearest dt seconds
    # time_seconds_rounded = (time_seconds_adjusted // params['dt']) * params['dt']
    # Convert to datetime objects
    start_time_list = [datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S") + timedelta(seconds=sec) for sec in time_seconds_adjusted]
    # start_time_list = time_seconds_rounded.tolist()


    '''
    # Sample start times from empirical distribution (per-second resolution)
    # start_time_simulation = datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")
    start_time_earliest = datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")
    # start_time_latest = datetime.strptime(params['start_time_latest'], "%Y-%m-%d %H:%M:%S")

    # Load empirical distribution file (two columns: hour, probability)
    try:
        hours = start_time_dist_df.iloc[:, 0].to_numpy().astype(float)           # hours (0..24)
        probs = start_time_dist_df.iloc[:, 1].to_numpy().astype(float)
    except Exception:
        # fallback: construct a normal (Gaussian) shaped PDF over the day
        # try to obtain mean/std from params, fall back to sensible defaults
        try:
            if isinstance(params.get('start_time_mean'), str):
                mean_dt = datetime.strptime(params['start_time_mean'], "%Y-%m-%d %H:%M:%S")
                mean_hour = mean_dt.hour + mean_dt.minute / 60.0 + mean_dt.second / 3600.0
            else:
                mean_hour = float(params.get('start_time_mean_hour', 8.0))
        except Exception:
            mean_hour = float(params.get('start_time_mean_hour', 8.0))

        std_hours = float(params.get('start_time_deviation', 3.0))  # hours
        # evaluate PDF on a reasonably fine hourly grid (0.1 h resolution)
        hours = np.linspace(0.0, 24.0, 241)
        probs = norm.pdf(hours, loc=mean_hour, scale=std_hours)
        probs = np.clip(probs, 0.0, None)
        if probs.sum() == 0:
            probs = np.ones_like(probs) / len(probs)
        else:
            probs = probs / probs.sum()

    # Ensure sorted ascending by hour
    order = np.argsort(hours)
    hours = hours[order]
    probs = probs[order]
    # Normalize probabilities (treat given values as PDF samples)
    probs = np.clip(probs, 0.0, None)
    if probs.sum() == 0:
        probs = np.ones_like(probs) / len(probs)
    else:
        probs = probs / probs.sum()

    # Interpolate PDF to per-second grid (0 .. 24*3600-1)
    hours_sec = hours * 3600.0
    sec_grid = np.arange(0, 24 * 3600, 1, dtype=float)  # one-second resolution
    pdf_sec = np.interp(sec_grid, hours_sec, probs, left=probs[0], right=probs[-1])
    pdf_sec = np.clip(pdf_sec, 0.0, None)
    # Normalize to make a proper PDF over seconds
    pdf_sum = pdf_sec.sum()
    if pdf_sum <= 0:
        pdf_sec = np.ones_like(pdf_sec) / pdf_sec.size
    else:
        pdf_sec = pdf_sec / pdf_sum

    # Build CDF and sample by inverse transform (vectorized)
    cdf_sec = np.cumsum(pdf_sec)
    cdf_sec /= cdf_sec[-1]
    rand_u = np.random.rand(n_bet)
    sampled_seconds_of_day = np.interp(rand_u, cdf_sec, sec_grid).astype(int)

    # Add pre-route time (seconds) and clamp/round to dt, anchored on simulation date
    time_total_before_entry_arr = np.array(time_total_before_entry).astype(int)
    if time_total_before_entry_arr.size < n_bet:
        time_total_before_entry_arr = np.pad(time_total_before_entry_arr, (0, n_bet - time_total_before_entry_arr.size), 'constant', constant_values=0)
    sampled_seconds = sampled_seconds_of_day[:n_bet] + time_total_before_entry_arr[:n_bet]

    # Anchor sampling to the simulated day (00:00 .. 24:00 of the simulated day).
    # Use start_time_earliest (e.g. "2025-01-02 00:00:00") as the midnight anchor so
    # starts fall within that calendar day regardless of simulation start at 22:00 previous day.
    base_midnight = datetime.combine(start_time_earliest.date(), datetime.min.time())
    day_end = base_midnight + timedelta(days=1)  # exclusive end (midnight next day)

    start_time_list = []
    # for s in sampled_seconds:
    #     # seconds are interpreted relative to simulated day midnight
    #     dt_candidate = base_midnight + timedelta(seconds=int(s))
    #     # clamp into the simulated day window [base_midnight, day_end)
    #     if dt_candidate < base_midnight:
    #         dt_candidate = base_midnight
    #     if dt_candidate >= day_end:
    #         # place at latest second within the day (or use start_time_latest if defined)
    #         dt_candidate = day_end - timedelta(seconds=1)
    #     # round down to nearest multiple of params['dt'] seconds from base_midnight
    #     offset_sec = int((dt_candidate - base_midnight).total_seconds())
    #     rounded = (offset_sec // params['dt']) * params['dt']
    #     dt_candidate = base_midnight + timedelta(seconds=rounded)
    #     start_time_list.append(dt_candidate)

    seconds_in_day = 24 * 3600
    for s in sampled_seconds:
        # Interpret seconds relative to simulated day midnight and wrap around days:
        # times >= 24h are placed at 00:00 + overflow seconds (i.e. modulo 24h).
        sec = int(s) % seconds_in_day
        # round down to nearest multiple of params['dt']
        rounded = (sec // params['dt']) * params['dt']
        dt_candidate = base_midnight + timedelta(seconds=rounded)
        start_time_list.append(dt_candidate)
    '''
    # hours = np.array([st.hour + st.minute / 60.0 + st.second / 3600.0 for st in start_time_list])
    # plt.figure(figsize=(10, 4))
    # plt.hist(hours, bins=48, range=(0, 24), color='#2b8cbe', edgecolor='k')
    # plt.xlabel('Hour of day')
    # plt.ylabel('Number of BET starts')
    # plt.title('Intermediate: Histogram of sampled BET start times')
    # plt.grid(True, linestyle='--', alpha=0.4)
    # plt.show()

    # ## Define Start times
    # start_time_simulation = datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")
    # start_time_earliest = datetime.strptime(params['start_time_earliest'], "%Y-%m-%d %H:%M:%S")
    # start_time_latest = datetime.strptime(params['start_time_latest'], "%Y-%m-%d %H:%M:%S")
    # start_time_mean = datetime.strptime(params['start_time_mean'], "%Y-%m-%d %H:%M:%S")
    # # Convert deviation from hours → seconds
    # std_seconds = params['start_time_deviation'] * 3600
    # # Sample offsets around the mean (in seconds)
    # time_offsets = np.random.normal(loc=0, scale=std_seconds, size=n_bet).astype(int)
    # # Clip to minimum offset, so that the BET do not start before the earliest start time (simulation start time)
    # min_offset = (start_time_simulation + timedelta(seconds=(params['start_time_flexibility'] * 3600)) - start_time_mean).total_seconds()
    # time_offsets = np.maximum(time_offsets, min_offset)
    # # if params['start_time_flexibility']:
    # #     min_offset = (start_time_simulation + timedelta(seconds=(params['start_time_flexibility'] * 3600)) - start_time_mean).total_seconds()
    # #     time_offsets = np.maximum(time_offsets, min_offset)
    # # else:
    # #     min_offset = (start_time_simulation - start_time_mean).total_seconds()
    # #     max_offset = (start_time_latest - start_time_mean).total_seconds()
    # #     time_offsets = np.clip(time_offsets, min_offset, max_offset)
    # # # max_offset = (start_time_latest - start_time_mean).total_seconds()
    # # # time_offsets = np.clip(time_offsets, min_offset, max_offset)
    
    # # Round to nearest multiple of dt
    # start_seconds = (time_offsets // params['dt']) * params['dt']


    # # total_timesteps = int((start_time_latest - start_time_earliest).total_seconds() // params['dt'])

    # # # Gaussian sample around the mean (in seconds offset from earliest)
    # # mean_time_offset = (start_time_mean - start_time_earliest).total_seconds()
    # # time_offsets = np.random.normal(loc=mean_time_offset, scale=std_seconds, size=n_bet).astype(int)
    # # # # Clip offsets to within the allowed range
    # # # time_offsets = np.clip(time_offsets, 0, (start_time_latest - start_time_earliest).total_seconds())
    # # # Round to nearest multiple of dt
    # # start_seconds = (time_offsets // params['dt']) * params['dt']

    # # # ## Define Start times
    # # # start_time_earliest = datetime.strptime(params['start_time_earliest'], "%Y-%m-%d %H:%M:%S")
    # # # start_time_latest = datetime.strptime(params['start_time_latest'], "%Y-%m-%d %H:%M:%S")
    # # # start_time_mean     = datetime.strptime(params['start_time_mean'], "%Y-%m-%d %H:%M:%S")
    # # # # Convert deviation from hours → seconds
    # # # std_seconds = params['start_time_deviation'] * 3600
    # # # # Gaussian sample around the mean (in seconds offset from earliest)
    # # # start_time_mean_seconds = start_time_mean.total_seconds()
    # # # start_time_sampled = np.random.normal(loc=start_time_mean_seconds, scale=std_seconds, size=n_bet).astype(int)
    # # # # # Clip offsets to within the allowed range
    # # # # start_time_sampled = np.clip(start_time_sampled, start_time_earliest.total_seconds(), start_time_latest.total_seconds())
    # # # # Round to nearest multiple of dt
    # # # start_seconds = (start_time_sampled // params['dt']) * params['dt']


    route_data_list = []
    for i, pos in enumerate(range(len(df_valid_sampled))):
        # pos = index_to_position[idx]
        # row = df_valid_sampled.loc[[idx]]
        row = df_valid_sampled.iloc[pos]
        start_time = start_time_list[pos]
        # start_time = start_time_mean + timedelta(seconds=int(start_seconds[i])) + timedelta(seconds=int(time_total_before_entry[pos]))
        time_driving_initial = int(time_driving_before_entry[pos])
        time_driving_total_initial = int(time_driving_total_before_entry[pos])
        soc_initial = float(soc_init[pos])
        # Store consumption as [urban, highway] in kWh/km (convert from kWh/m)
        consumption_param = [consumption_parametrization_m[pos][0] * 1000.0, consumption_parametrization_m[pos][1] * 1000.0]  # kWh/km
        velocity_avg_param = float(velocity_avg[pos])
        # origin_region = None if row['distance_before_area_entry'] > 0 else row["origin_region"]
        # destination_region = None if row['distance_after_area_exit'] > 0 else row["destination_region"]
        origin_region = row["origin_region"]
        destination_region = row["destination_region"]
        origin_lon = float(row["origin_location_lon"])
        origin_lat = float(row["origin_location_lat"])
        dest_lon = float(row["destination_location_lon"])
        dest_lat = float(row["destination_location_lat"])
        route_length_in_area = float(row["route_length_in_area"])
        distance_before_entry = float(row["distance_before_area_entry"])
        distance_after_exit = float(row["distance_after_area_exit"])

        # Append to the global list
        route_data_list.append({
            'start_time': start_time,
            'time_driving_initial': time_driving_initial,
            'time_driving_total_initial': time_driving_total_initial,
            'soc_initial': soc_initial,
            'origin_region': origin_region,
            'destination_region': destination_region,
            'origin_location_lon': origin_lon,
            'origin_location_lat': origin_lat,
            'destination_location_lon': dest_lon,
            'destination_location_lat': dest_lat,
            'payload': payload_array[i],
            'consumption_parametrization': consumption_param, # kWh/km
            'velocity_avg': velocity_avg_param,  # m/s
            'route_length_in_area': route_length_in_area,
            'dist_before_entry': distance_before_entry,
            'dist_after_exit': distance_after_exit
        })

    return pd.DataFrame(route_data_list)


def _generate_payload_distribution(df_valid_sampled, df_payload_distribution, params):
    ## Calculate payload, based on bimodal distribution (empty tours and full tours)
    # Maximum payload of the truck
    max_payload = truck_params['vehicle_mass_max'] - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])
    min_payload = params["min_payload"]

    # Parse low and high
    df_payload_distribution["low"] = df_payload_distribution["Streckenlaenge"].str.extract(r"(\d+)").astype(float) * 1000
    df_payload_distribution["high"] = df_payload_distribution["Streckenlaenge"].str.extract(r"bis (\d+)").astype(float) * 1000

    # Handle last open-ended container
    df_payload_distribution.loc[df_payload_distribution["Streckenlaenge"].str.contains("und mehr"), "high"] = np.inf

    # Sort containers by low
    df_payload_distribution = df_payload_distribution.sort_values("low")

    # Rename the columns of df_payload_distribution
    df_payload_distribution.rename(columns={'Anteil Lastfahrten': 'probability_loaded_tour', 'Entfernungsstufe': 'distance_id', 'Durchschnittliche Payload pro Lastfahrt [t]': 'payload_mean'}, inplace=True)
    df_payload_distribution['payload_mean'] = df_payload_distribution['payload_mean'] * 1000    # convert from tons to kg
    df_payload_distribution['st_deviation'] = df_payload_distribution['payload_mean'] * params['payload_std_factor']
    
    # Assign container id to each row
    bins = list(df_payload_distribution["low"]) + [df_payload_distribution["high"].iloc[-1]]
    labels = df_payload_distribution["distance_id"]
    # df_valid_sampled['Total_Length'] = df_valid_sampled['Route_Length'] + df_valid_sampled['Route_Length_Before_SimArea'] + df_valid_sampled['Route_Length_After_SimArea']
    df_valid_sampled["distance_container"] = pd.cut((df_valid_sampled['route_length_in_area'] + df_valid_sampled['distance_before_area_entry'] + df_valid_sampled['distance_after_area_exit']), bins=bins, labels=labels, include_lowest=True)
    df_valid_sampled["distance_container"] = df_valid_sampled["distance_container"].astype(int)

    
    # print(df_valid_sampled["distance_container"].value_counts())

    # Merge df_valid_sampled with container info
    df_valid_sampled = df_valid_sampled.merge(df_payload_distribution[["distance_id", "probability_loaded_tour", "payload_mean", "st_deviation"]],
                                            left_on="distance_container",
                                            right_on="distance_id",
                                            how="left"
                                            )

    # Function for truncated normal distribution
    def truncated_normal(mean, std, lower, upper, size):
        a, b = (lower - mean) / std, (upper - mean) / std
        return truncnorm.rvs(a, b, loc=mean, scale=std, size=size)


    # Decide which rows get payload > 0 depending on distance container
    active_mask = np.random.rand(len(df_valid_sampled)) < df_valid_sampled["probability_loaded_tour"].to_numpy()  # True if payload is non-zero

    # Vectorized truncated normal sampling only for active rows/trucks
    payload_array = np.zeros(len(df_valid_sampled))
    payload_array[active_mask] = truncated_normal(
        mean=df_valid_sampled["payload_mean"].to_numpy()[active_mask],
        std=df_valid_sampled["st_deviation"].to_numpy()[active_mask],
        lower=min_payload,
        upper=max_payload,
        size=active_mask.sum()
    )

    # n_containers = 15
    # fig, axes = plt.subplots(3, 5, figsize=(20, 12), sharey=True)
    # axes = axes.flatten()

    # for i in range(1, n_containers + 1):
    #     ax = axes[i - 1]
        
    #     # Select only the masses for this container
    #     masses = payload_array[df_valid_sampled["distance_container"] == i]
        
    #     # Plot histogram
    #     ax.hist(masses, bins=20, color='skyblue', edgecolor='black')
    #     ax.set_title(f"Container {i}")
    #     ax.set_xlabel("Mass")
    #     ax.set_ylabel("Frequency")
    #     ax.grid(True, linestyle='--', alpha=0.5)

    # plt.tight_layout()
    # plt.show()

    return payload_array

    # ## Calculate payload, based on bimodal distribution (empty tours and full tours)
    # # Maximum payload of the truck
    # max_payload = 42000.0 - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])
    # mean_empty = params["mean_payload_empty"] * max_payload
    # # mean_full = params["mean_payload_full"] * max_payload
    # mean_full = params["mean_payload_full"]
    # std_dev_full = params["std_dev_payload_full"]
    # std_dev_empty = params["std_dev_payload_empty"]

    # # Create bimodal distribution (for empty runs and loaded runs). The loaded runs have a skewed peak
    # n_full = int(params["prob_weight_full"] * samples)
    # n_empty = samples - n_full

    # peak_empty = norm.rvs(loc=mean_empty, scale=std_dev_empty, size=n_empty)  # Very sharp (small stddev)
    # # Use skewnorm with negative skew to get left skew
    # # The "a" parameter controls the skew: negative = left skew
    # skewness = params["skewness_factor"]
    # peak_loaded = skewnorm.rvs(a=skewness, loc=mean_full, scale=std_dev_full, size=n_full)

    # # Combine both distributions
    # payload_dist = np.concatenate([peak_empty, peak_loaded])

    # # Clip the data between params["min_payload"] and max_payload
    # return np.clip(payload_dist, params["min_payload"], max_payload)

# --- Function: get avg_speed for a given distance ---
def _get_avg_speed(avg_velocity_bins, distances):
    distances = distances.to_numpy() if hasattr(distances, "to_numpy") else np.asarray(distances)
    speeds = np.full(len(distances), None, dtype=object)  # pre-fill with None

    # Pre-compute a fallback avg_speed for each bin: 
    # if None, use the last valid avg_speed from a lower bin
    filled_bins = []
    last_valid_speed = None
    for b in avg_velocity_bins:
        if b["avg_speed"] is not None:
            last_valid_speed = b["avg_speed"]
        filled_bins.append({
            "low": b["low"],
            "high": b["high"],
            "avg_speed": last_valid_speed
        })

    # Assign values
    for b in filled_bins:
        if b["avg_speed"] is None:
            continue
        mask = (distances >= b["low"]) & (distances <= b["high"])
        speeds[mask] = b["avg_speed"]

    return speeds


def _calc_pre_route_stats(df, params, consumption_parametrization_m):
    soc_initial = params["soc_initial"]
    pre_route_state = []  #[time_total_before_entry, initial_soc]
    # velocity_avg = params["velocity_avg"] / 3.6
    # consumption_parametrization_m = truck_params['consumption_parametrization'] / 1000  # kWh/m
    battery_capacity = truck_params["battery_capacity"]
    # # Assume 9h allowed driving per day and 4.5h driving at once with a necessary break of 45min 
    # max_dist_per_day = velocity_avg * params['driving_time_max_day'] * 60 * 60
    # dist_drivable_without_break = velocity_avg * params['driving_time_max_without_break'] * 60 * 60
    # dist_drivable_without_charging = ((1.0 - params["soc_min_preprocess"]) * battery_capacity) / consumption_parametrization_m
    pausing_time_full = params['pausing_time_full'] * 60 * 60
    soc_goal_charging_preprocess = params['soc_goal_charging_preprocess']
    soc_min_preprocess = params["soc_min_preprocess"]
    delta_t = params['dt']
    idx_row = 0
    
    for dist in df['distance_before_area_entry']:
        velocity_avg = df.iloc[idx_row]['avg_velocity']
        # Assume 9h allowed driving per day and 4.5h driving at once with a necessary break of 45min 
        dist_drivable_without_break_day = velocity_avg * params['driving_time_max_day'] * 60 * 60
        dist_drivable_without_break = velocity_avg * params['driving_time_max_without_break'] * 60 * 60
        # consumption_parametrization_m = truck_params['consumption_parametrization'] / 1000  # kWh/m
        consumption_parametrization = consumption_parametrization_m[idx_row]
        dist_drivable_without_charging_initial = ((soc_initial - soc_min_preprocess) * battery_capacity) / consumption_parametrization
        dist_drivable_without_charging_onroute = ((soc_goal_charging_preprocess - soc_min_preprocess) * battery_capacity) / consumption_parametrization

        local_soc_initial = soc_initial
        if dist == 0.0: #dist is None or 0.0
            time_driving_before_entry = 0.0
            time_driving_total_before_entry = 0.0
            time_total_before_entry = 0.0
            soc_init = local_soc_initial
            time_global_spent_before_entry = 0.0
        else:
            # Ignore the part of the route, wich needs to be driven on previous days
            # Assumption, that it gets fully recharged over night
            time_global_spent_before_entry = 0.0
            while dist >= dist_drivable_without_break_day:
                time_global_spent_before_entry += 3600 * params['driving_time_max_day'] + pausing_time_full
                dist -= dist_drivable_without_break_day
            # Calculate number of full pre-entry charge stops and pausing stops
            # Assumption of full break of 45min and full recharge to soc_goal_charging_preprocess
            if dist_drivable_without_break < dist_drivable_without_charging_initial:
                # Initial pausing break is the limiting factor
                if dist >= dist_drivable_without_break:
                    # Driving time after the necessary on-route charging stop
                    time_driving_before_entry = (dist - dist_drivable_without_break) / velocity_avg
                    # Driving time of the full day
                    time_driving_total_before_entry = dist / velocity_avg
                    # print(f"Driving time total before entry: {time_driving_total_before_entry/3600}, driving time before entry: {time_driving_before_entry/3600}.")
                    time_total_before_entry = time_driving_total_before_entry + pausing_time_full
                    # Assume always fully recharged within every break
                    local_soc_initial = soc_goal_charging_preprocess - ((dist - dist_drivable_without_break) * consumption_parametrization / battery_capacity)

                else:
                    time_driving_before_entry = dist / velocity_avg
                    time_driving_total_before_entry = time_driving_before_entry
                    time_total_before_entry = time_driving_before_entry
                    local_soc_initial = soc_initial - (dist * consumption_parametrization / battery_capacity)

            elif dist_drivable_without_break >= dist_drivable_without_charging_initial:
                # Initial charging break is the limiting factor
                if dist < dist_drivable_without_charging_initial:
                    time_driving_before_entry = dist / velocity_avg
                    time_driving_total_before_entry = time_driving_before_entry
                    time_total_before_entry = time_driving_before_entry
                    # print(f"Driving time total before entry: {time_driving_total_before_entry/3600}, driving time before entry: {time_driving_before_entry/3600}.")
                    local_soc_initial = soc_initial - (dist * consumption_parametrization / battery_capacity)
                
                else:
                    dist_remaining = dist - dist_drivable_without_charging_initial
                    time_driving_before_entry = dist_drivable_without_charging_initial / velocity_avg
                    time_driving_total_before_entry = time_driving_before_entry
                    time_total_before_entry = time_driving_before_entry
                    if dist_drivable_without_break >= dist_drivable_without_charging_onroute:
                        # Charging is the limiting factor on-route
                        dist_limiting = dist_drivable_without_charging_onroute
                        # print(dist_drivable_without_break, dist_drivable_without_charging_onroute, consumption_parametrization, velocity_avg)
                    else:
                        # Pausing is the limiting factor on-route
                        dist_limiting = dist_drivable_without_break
                    # print(dist_remaining, dist_limiting)
                    while True:
                        if dist_remaining > dist_limiting: # and time_driving_total_before_entry <= dist_drivable_without_break_day: dist is already smaller than dist_drivable_without_break_day
                            dist_remaining -= dist_limiting
                            time_driving_before_entry = 0.0
                            time_driving_total_before_entry += dist_limiting / velocity_avg
                            time_total_before_entry += pausing_time_full + (dist_limiting / velocity_avg)
                        else:
                            time_driving_before_entry = dist_remaining / velocity_avg
                            time_driving_total_before_entry += dist_remaining / velocity_avg
                            time_total_before_entry += pausing_time_full + (dist_remaining / velocity_avg)
                            break
                    
                    local_soc_initial = soc_goal_charging_preprocess - (dist_remaining * consumption_parametrization / battery_capacity)

            time_global_spent_before_entry += time_total_before_entry
            time_driving_before_entry = round(time_driving_before_entry / delta_t) * delta_t
            time_driving_total_before_entry = round(time_driving_total_before_entry / delta_t) * delta_t
            time_total_before_entry = round(time_total_before_entry / delta_t) * delta_t
            soc_init = max(0.0, min(1.0, local_soc_initial))  # Keep SOC in [0, 1] bounds
        
        pre_route_state.append([time_driving_before_entry, time_driving_total_before_entry, time_total_before_entry, soc_init, velocity_avg, time_global_spent_before_entry])
        idx_row += 1
    
    return pre_route_state


def process_single_route(args):
    """Process a single route with charging station mapping"""
    transformer, transformer_reverse, idx, route, stations_np, enable_elevation_data, station_reachability = args

    try:
        # route may be a pandas Series or a dict depending on how it's passed; handle both
        if isinstance(route, dict):
            route_dict = route
        else:
            try:
                route_dict = route.to_dict()
            except Exception:
                route_dict = dict(route)
        
        # Get pre-transformed geometry if available
        route_geometry_3035 = route_dict.get('route_geometry_3035', None)
        # Track timing for this route
        # print(tick(f"Start route {idx} with {len(route_coordinates)} coordinates"))
        # Process route segments
        # Outout: route_segments = [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, stations]
        route_segments = process_route_with_graphhopper(
            transformer,
            transformer_reverse,
            enable_elevation_data,
            route_coordinates=route_dict['route_coordinates'],
            route_segments=route_dict['route_segments'],
            road_environment=route_dict.get('road_environment'),
            edge_ids=route_dict.get('edge_ids'),
            route_geometry_3035=route_geometry_3035
        )

        # print(tick(f"Finished route processing {idx}"))
        # print(tick(f"Start charging station search {idx}"))
        # Find charging stations along the route
        stations_along_route = find_charging_stations_along_route(
            route_edge_ids=route_dict.get('edge_ids'),
            route_coordinates=route_dict['route_coordinates'],
            stations_np=stations_np,
            station_reachability=station_reachability,
            route_geometry_3035=route_geometry_3035
        )
        # print(tick(f"Finished charging station search {idx}"))
        # print(tick(f"Start charging station mapping initialization {idx}"))
        # Map charging stations to route segments
        route_segments_with_stations = map_stations_to_segments(
            segments=route_segments,
            stations=stations_along_route
        )

        # Mapping charging stations to route segments
        # print(f"Route {idx}: Mapping charging stations to route segments...")
        # stations_list = [
        #     [int(row['id']), float(row['lat']), float(row['lon']), float(row['dist_along_route']), 0.0, 0.0]
        #     for _, row in stations_along_route.iterrows()
        # ]
        # print(tick(f"Finished charging station mapping initialization {idx}"))
        # print(tick(f"Start charging station mapping {idx}"))
        
        # print(f"Route {idx}: Route segments: {route_segments_with_stations}")
        # print(tick(f"Finished charging station mapping {idx}"))
        # del route_coordinates
        # del route_segments
        # del stations_along_route
        # gc.collect()
        
        return (idx, route_segments_with_stations)
    except Exception as e:
        print(f"Error processing route {idx}: {e}")
        return (idx, route['route_segments'])


def get_input_files(params, battery_params, transformer):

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

    # Import Battery properties
    battery_resistance_internal_data = pd.read_csv(battery_params['R_int'], header=0)
    battery_ocv_charge_data = pd.read_csv(battery_params['OCV_charge'], header=0)
    battery_ocv_discharge_data = pd.read_csv(battery_params['OCV_discharge'], header=0)
    battery_charging_data = pd.read_csv(battery_params['CCCV'], header=0)
    
    ## Charging Infrastructure Data
    # Import general charging infrastructure data
    # df_charging_infrastructure = pd.read_csv(params['data_charging_infrastructure'])
    cpo_list = pd.read_parquet(params['cpo_list'])
    # Only keep the relevant columns id, lon, lat
    cpo_list["lon"] = cpo_list["location"].str[0]
    cpo_list["lat"] = cpo_list["location"].str[1]
    # In MESA Agent indexation starts at 1 -> add +1 to agent_id
    cpo_list['agent_id'] = cpo_list['agent_id'] + 1
    df_charging_infrastructure = cpo_list[['agent_id', 'lon', 'lat']].copy()
    # Rename agent_id to id
    df_charging_infrastructure.rename(columns={'agent_id': 'id'}, inplace=True)
    del cpo_list

    new_cpo_nodes = pd.read_csv(params['charging_infrastructure_cpo'], delimiter=',', index_col=0)
    new_cpo_nodes[['lon', 'lat']] = new_cpo_nodes.apply(lambda row: pd.Series(transformer.transform(row['lon'], row['lat'])), axis=1)

    ## Import and process global simulation area data
    gdf_border_load = gpd.read_file(params['state_borders'])
    gdf_border_proj = gdf_border_load.to_crs("EPSG:3035")

    # Filter and combine all specified simulation areas into one geometry (use EPSG:3035 for accurate union)
    area_names = params['simulation_area_name']
    combined_poly = gdf_border_proj[gdf_border_proj["name"].str.lower().isin([s.lower() for s in area_names])].union_all()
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

    return df_charging_infrastructure, new_cpo_nodes, gdf_sim_geoseries, powertrain_efficiency_map, battery_resistance_internal_data, battery_ocv_charge_data, battery_ocv_discharge_data, battery_charging_data, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered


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
    df_charging_infrastructure, new_cpo_nodes, gdf_sim_geoseries, powertrain_efficiency_map, battery_resistance_internal_data, battery_ocv_charge_data, battery_ocv_discharge_data, battery_charging_data, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered = get_input_files(params, battery_params, transformer)

    print("Creating BETs with timetable and payload depending of demanded number of BET...")
    df_truck_tours_simulation = create_truck_population(bet_population_initialization, df_payload_distribution, avg_velocity_bins, start_time_dist_df, params)
    df_truck_tours_simulation.to_csv(utils.find_free_filename("data/initialization/truck_tours_raw/df_truck_tours_simulation.csv"))

    print("Creating BET population...")
    # No local graph needed - GraphHopper on workstation has full Europe OSM data
    create_bet_df(transformer, transformer_reverse, params, truck_params, battery_params, df_charging_infrastructure, df_truck_tours_simulation, powertrain_efficiency_map, battery_resistance_internal_data, battery_ocv_charge_data, battery_ocv_discharge_data, battery_charging_data, df_acceleration_distribution, gdf_nuts_filtered) #em_trq, em_rpm, powertrain_efficiency_map)