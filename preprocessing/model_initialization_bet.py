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
from shapely.geometry import LineString
from pyproj import Transformer
from datetime import datetime, timedelta
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.vehicle.vehicle_class import VehicleClass
from src.models.battery.battery_class import BatteryCellClass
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
from src.utils.find_cpo_along_route import find_charging_stations_along_route, build_station_map_forth, build_station_map_back


"""BET"""
# agent_id, start_time, battery_capacity, charging_curve, charging_power_max, mass, payload_max, electric_machine_map, velocity_max, height, width, length, c_w, rolling_resistance, behavior_intelligence, reservability, charging_contract, activity, arrival, activity_goal, start_location, goal_location, current_location, network_state, route, traveled_distance, traveled_time_since_last_stop, total_traveled_time, distance_to_goal, time_to_goal, time_parking, time_charging, time_queueing, time_pausing, charging_power, velocity, payload, eta, soc, soc_min, soh, soc_goal, charge_price_accept, charging_break_duration_accept, pausing_goal

def create_bet_df(transformer, transformer_reverse, params, df_charging_infrastructure, df_truck_tours, df_parkings): #em_trq, em_rpm, powertrain_efficiency):
    """
    Create BET agent dataframe with routes from GraphHopper
    
    No local graph needed - GraphHopper on workstation has full Europe OSM data
    """
    
    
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
        station_reachability_forth = build_station_map_forth(
            stations=df_charging_infrastructure.to_dict('records'), 
            router=graphhopper_router,
            time_limit=max_detour_time
        )

        station_reachability_back = build_station_map_back(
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
        print(tick("Done..."))

        # Build parking lot array if parking mapping is enabled
        if params.get('enable_parkings', False):
            print(tick("Building station reachability maps for parking lots..."))
            parking_reachability_forth = build_station_map_forth(
                stations=df_parkings.to_dict('records'), 
                router=graphhopper_router,
                time_limit=max_detour_time_parking_lot
            )

            parking_reachability_back = build_station_map_back(
                stations=df_parkings.to_dict('records'), 
                router=graphhopper_router,
                time_limit=max_detour_time_parking_lot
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

        # Store original indices for later filtering (convert chunk-relative to global)
        global_indices = (df_chunk_valid['index'] + start_idx).tolist()
        valid_tour_indices.extend(global_indices)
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

            # Get route specific truck parameters for reachability checks
            soc_start = df_chunk_valid['soc_initial'].tolist()
            soc_min = df_chunk_valid['soc_min'].tolist()
            soc_recharging_goal = params['soc_goal_charging']
            consumption_parametrization = [(row[0] + row[1]) / 2.0 for row in df_chunk_valid['consumption_parametrization']]
            battery_energy = df_chunk_valid['battery_energy_netto'].tolist()

            print(tick(f"Processing route segments with GraphHopper using {n_workers} workers..."))

            # Prepare arguments for parallel processing: pass required objects per task (no initializer)
            process_args = [
                (
                    transformer,
                    transformer_reverse,
                    idx,
                    routes_list_chunk_valid.iloc[idx].to_dict(),
                    stations_np,
                    parking_lots_np,
                    enable_elevation_data,
                    station_reachability_forth,
                    station_reachability_back,
                    parking_reachability_forth,
                    parking_reachability_back,
                    graphhopper_router,
                    calculate_detour,
                    calculate_detour_parking_lots,
                    max_detour_time,
                    max_detour_time_parking_lot,
                    multiple_route_alternatives,
                    soc_start,
                    soc_min,
                    soc_recharging_goal,
                    consumption_parametrization,
                    battery_energy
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
        chunk_orig_indices = global_indices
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
        if bet_initialization_enable_route_processing:
            del gdf_routes, results, process_args
        del df_chunk, df_routing_coords, df_chunk_valid, routable_mask, routes_list_chunk, routes_list_chunk_valid, chunk_df
        gc.collect()
    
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
    vehicle_profile = df_truck_tours['vehicle_profile'].tolist()
    # battery_cell_type = df_truck_tours['battery_cell_type'].tolist()
    # vehicle_voltage = df_truck_tours['vehicle_voltage'].tolist()
    payload = df_truck_tours['payload'].astype(float).to_numpy()
    consumption_parametrization = df_truck_tours['consumption_parametrization'].to_numpy()    # kWh/km
    velocity_avg = df_truck_tours['velocity_avg'].astype(float).to_numpy()  # m/s
    start_time = df_truck_tours['start_time'].tolist()
    soc_initial = df_truck_tours['soc_initial'].tolist()
    time_driving_initial = df_truck_tours['time_driving_initial'].tolist()
    time_driving_total_initial = df_truck_tours['time_driving_total_initial'].tolist()
    distance_before_entry = df_truck_tours['dist_before_entry'].tolist()
    distance_after_exit = df_truck_tours['dist_after_exit'].tolist()
    # preferred_charger_type = params['preferred_charger_type']

    parquet_writer = None
    first_write = True
    global_agent_counter = 0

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
            'vehicle_profile': [vehicle_profile[pos] for pos in positions],
            # 'battery_cell_type': [battery_cell_type[pos] for pos in positions],
            # 'vehicle_voltage': [vehicle_voltage[pos] for pos in positions],
            'start_time': [start_time[pos] for pos in positions],
            'origin_location': list(zip(cdf['origin_lon'].tolist(), cdf['origin_lat'].tolist())),
            'destination_location': list(zip(cdf['dest_lon'].tolist(), cdf['dest_lat'].tolist())),
            'distance_before_entry': [distance_before_entry[pos] for pos in positions],
            'distance_after_exit': [distance_after_exit[pos] for pos in positions],
            'route_segments': cdf['route_segments_json'].tolist(),
            'distance_to_destination': cdf['route_length_m'].tolist(),
            'total_day_driving_time': [time_driving_total_initial[pos] for pos in positions],
            'time_driving': [time_driving_initial[pos] for pos in positions],
            'soc': [soc_initial[pos] for pos in positions],
            'velocity_avg': [velocity_avg[pos] for pos in positions],
            'payload': [payload[pos] for pos in positions],
            'consumption_parametrization': [consumption_parametrization[pos] for pos in positions]
        })

        # Add repeated/static fields
        # df_chunk_out['battery_properties'] = [[truck_params['battery_capacity'], truck_params['efficiency_charging'], cell_n_total, cell_n_parallel, cell_n_serial, Q_battery, U_battery_nominal, U_battery_min, U_battery_max, battery_params['cell_Q_nom'], battery_params['cell_U_nom'], battery_params['cell_U_min'], battery_params['cell_U_max'], C_rate_max_ccs, C_rate_max_mcs]] * n_rows
        # df_chunk_out['consumption_parametrization'] = [consumption_parametrization[pos] for pos in positions]
        # df_chunk_out['charging_curve'] = [json.dumps(battery_charging_curve.tolist()) for _ in range(n_rows)]
        # df_chunk_out['charging_power_max'] = [truck_params['charging_power_max']] * n_rows
        # df_chunk_out['mass'] = [truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty']] * n_rows
        # df_chunk_out['payload_max'] = [payload_max] * n_rows
        # # df_chunk_out['electric_machine_map'] = [json.dumps(max_torque_array.tolist()) for _ in range(n_rows)]
        # df_chunk_out['efficiency_charging'] = [truck_params['efficiency_charging']] * n_rows
        # df_chunk_out['efficiency_drivetrain'] = [truck_params['efficiency_drivetrain']] * n_rows
        # df_chunk_out['power_em_max'] = [[truck_params['power_em_continuous'], truck_params['power_em_peak']]] * n_rows
        # df_chunk_out['power_aux_consumers'] = [truck_params['power_aux_consumers']] * n_rows
        # df_chunk_out['acceleration_distribution'] = [json.dumps(acceleration_distribution.tolist()) for _ in range(n_rows)]
        # # df_chunk_out['battery_resistance_internal'] = [json.dumps(battery_r_int_curve.tolist()) for _ in range(n_rows)]
        # # df_chunk_out['battery_charge_ocv'] = [json.dumps(battery_ocv_charge_curve.tolist()) for _ in range(n_rows)]
        # # df_chunk_out['battery_discharge_ocv'] = [json.dumps(battery_ocv_discharge_curve.tolist()) for _ in range(n_rows)]
        # df_chunk_out['velocity_max'] = [truck_params['velocity_max']] * n_rows
        # df_chunk_out['height'] = [truck_params['vehicle_height']] * n_rows
        # df_chunk_out['width'] = [truck_params['vehicle_width']] * n_rows
        # df_chunk_out['length'] = [truck_params['vehicle_length']] * n_rows
        # df_chunk_out['c_w'] = [truck_params['c_w']] * n_rows
        # df_chunk_out['c_rr'] = [truck_params['c_rr']] * n_rows
        # df_chunk_out['rotational_mass_factor'] = [truck_params['rotational_mass_factor']] * n_rows
        # # df_chunk_out['behavior_intelligence'] = [params['bet_behavior_intelligence']] * n_rows
        # # df_chunk_out['bet_reservation_strategy'] = [params['bet_reservation_strategy']] * n_rows
        # # df_chunk_out['reservation_policy'] = [params['reservation_policy']] * n_rows
        # # df_chunk_out['charging_contract'] = [params['charging_contract']] * n_rows
        # # df_chunk_out['charger_plugging_time'] = [[params['charger_plugging_in_time'], params['charger_plugging_out_time']]] * n_rows
        # # df_chunk_out['pausing_regulation'] = [[params['driving_time_max_day'] * 60 * 60, params['driving_time_max_without_break'] * 60 * 60, params['pausing_time_full'] * 60 * 60, params['pausing_time_split_first'] * 60 * 60, params['pausing_time_split_second'] * 60 * 60, params['overnight_time_break_min'] * 60 * 60]] * n_rows
        # # df_chunk_out['time_of_day'] = [datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")] * n_rows
        # # df_chunk_out['activity'] = [params['initial_activity']] * n_rows
        # # df_chunk_out['arrival'] = [-1] * n_rows
        # # df_chunk_out['activity_goal'] = [params['initial_activity_goal']] * n_rows
        # # df_chunk_out['traveled_distance'] = [0.0] * n_rows
        # # df_chunk_out['time_to_goal'] = [0.0] * n_rows
        # # df_chunk_out['time_parking'] = [0.0] * n_rows
        # # df_chunk_out['time_charging'] = [0.0] * n_rows
        # # df_chunk_out['time_queueing'] = [0.0] * n_rows
        # # df_chunk_out['time_resting'] = [0.0] * n_rows
        # # df_chunk_out['time_idling'] = [0.0] * n_rows
        # # df_chunk_out['charging_power'] = [0.0] * n_rows
        # # df_chunk_out['velocity'] = [0.0] * n_rows
        # # df_chunk_out['eta'] = [0.0] * n_rows
        # # df_chunk_out['soc_min'] = [params['soc_min']] * n_rows
        # # df_chunk_out['soc_destination'] = [params['soc_destination']] * n_rows
        # # df_chunk_out['soh'] = [params['soh_initial']] * n_rows
        # # df_chunk_out['soc_goal'] = [params['soc_goal_charging']] * n_rows
        # # df_chunk_out['break_stats'] = [[preferred_charger_type, -1, -1, -1]] * n_rows
        # # df_chunk_out['charge_price_accept'] = [params['charge_price_accept']] * n_rows
        # # df_chunk_out['charging_break_duration_accept'] = [params['charging_break_duration_accept']] * n_rows
        # # df_chunk_out['pausing_goal'] = [params['pausing_goal']] * n_rows
        # # df_chunk_out['preferred_charger_type'] = [preferred_charger_type] * n_rows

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
    
    # Remove the temporary chunk files directory
    for chunk_file in chunk_files:
        os.remove(chunk_file)
    os.rmdir(temp_dir)
    print(f"\nBET agent initialization completed. Total agents created: {global_agent_counter}")
    return
    


def create_truck_population(vehicle_profiles, vehicle_profile_df, df, df_payload_distribution, avg_velocity_bins, start_time_dist_df, params):
    """Sample and configure a BET agent population from truck traffic flows and return the initialised agent DataFrame."""
    # Filter for not empty rows and minimum route length
    # df_transport_population = df[(df['Trips'] != 0) & (df['Passes_SimArea'] == True) & ((df['Route_Length']) >= params["min_route_distance"] * 1000)].copy()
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

    # Randomly sample n_bet tours according to their weights (fractional tours per day).
    # Weighted sampling with replace=True preserves low-frequency OD pairs that were
    # silently dropped by the old integer-expansion + replace=False approach.
    weights = df_transport_population_day['num_tours_total'].values
    probs = weights / weights.sum()
    sampled_indices = np.random.choice(df_transport_population_day.index, size=n_bet, replace=True, p=probs)
    df_valid_sampled = df_transport_population_day.loc[sampled_indices].reset_index(drop=True)

    # Randomly assign vehicle profiles to tours
    vehicle_profile_names = list(vehicle_profiles.keys())
    if len(vehicle_profiles) > 1:
        df_valid_sampled['vehicle_profile'] = np.random.choice(vehicle_profile_names, size=len(df_valid_sampled))
    else:
        df_valid_sampled['vehicle_profile'] = vehicle_profile_names[0]

    # # Use only entries with positive remaining counts to avoid negative probabilities
    # selected_indices = []
    # for _ in range(n_bet):
    #     weights = df_transport_population_day['num_tours_total'].values
    #     # consider only positive weights
    #     valid_mask = weights > 0
    #     if not valid_mask.any():
    #         break  # No more tours to select
    #     available_indices = df_transport_population_day.index[valid_mask]
    #     valid_weights = weights[valid_mask]
    #     probabilities_tours = valid_weights / valid_weights.sum()
    #     chosen_idx = np.random.choice(available_indices, p=probabilities_tours)
    #     selected_indices.append(chosen_idx)
    #     df_transport_population_day.at[chosen_idx, 'num_tours_total'] -= 1  # Decrement the count
    
    # df_valid_sampled = df_transport_population_day.loc[selected_indices].reset_index(drop=True)


    '''
    df_transport_population_day['probability'] = df_transport_population_day['num_tours_total'] / total_trips_per_day
    ## Calculate average velocity depending on total length of the route
    df_transport_population_day['avg_velocity'] = _get_avg_speed(avg_velocity_bins, (df_transport_population_day['route_length_in_area'] + df_transport_population_day['distance_before_area_entry'] + df_transport_population_day['distance_after_area_exit']))
    ### Create population with start and end region and time
    n_bet = params["n_bet"]
    if n_bet == 'none' or n_bet > total_trips_per_day:
        n_bet = total_trips_per_day
        print("Requested amount of BET (n_bet) is too large for the number of BET in the specified area. Reducing it to maximum BETs in the area: ", total_trips_per_day)
    

    # Precompute sampling
    df_valid = df_transport_population_day[df_transport_population_day['num_tours_total'] > 0]
    sampled_indices = np.random.choice(
        df_valid.index,
        size=n_bet,
        p=df_valid['num_tours_total'].values / df_valid['num_tours_total'].sum(),
        # p=df_valid['Trips'].values,
        replace=True
    )
    df_valid_sampled = df_valid.loc[sampled_indices].reset_index(drop=True)
    del df
    del df_transport_population
    del df_valid
    del df_transport_population_day
    gc.collect()
    '''

    df_valid_sampled = df_valid_sampled.join(vehicle_profile_df, on="vehicle_profile")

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


    # Caluclate the consumption dependency of the payload
    # - differenmtiation between highway and urban (<50km/h). Nach Speth et al 2023: con_urban = 2/3*con_highway
    # - linear correlation bewteen consumption and GVW nach Zähringer:
    #       -> Highway: con_highway(GVW) = 0.371904469 kWh/km + 0.024356869*GVW
    #       -> Urban:   con_urban(GVW) = con_highway(GVW) * 2/3 = (0.371904469 kWh/km + 0.024356869*GVW) * 2/3
    # consumption_parametrization_m = (truck_params['consumption_parametrization'] + truck_params['consumption_dependency_payload'] * (payload_array - (truck_params['consumption_parametrization_mass'] - (truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])))) / 1000 # kWh/m
    
    # Consumption parametrization in kWh/m, depending on payload and mass
    consumption_parametrization_highway = (df_valid_sampled['consumption_zero_mass'] + df_valid_sampled['consumption_slope_mass'] * (df_valid_sampled['payload'] + df_valid_sampled['mass_empty'])) / 1000
    consumption_parametrization_urban = consumption_parametrization_highway * df_valid_sampled['consumption_urban_factor']
    # consumption_parametrization_highway = (truck_params['consumption_zero_mass'] + truck_params['consumption_slope_mass'] * (payload_array + truck_params['vehicle_mass_empty'] + truck_params['trailer_mass_empty'])) / 1000 # kWh/m
    # consumption_parametrization_urban = consumption_parametrization_highway * truck_params['consumption_urban_factor']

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

    return pd.DataFrame({
        'vehicle_profile': df_valid_sampled['vehicle_profile'].tolist(),
        'start_time': start_time_list,
        'time_driving_initial': [int(x) for x in time_driving_before_entry],
        'time_driving_total_initial': [int(x) for x in time_driving_total_before_entry],
        'soc_initial': [float(x) for x in soc_init],
        'soc_min': [float(params['soc_min'])] * len(df_valid_sampled),
        'origin_region': df_valid_sampled['origin_region'].tolist(),
        'destination_region': df_valid_sampled['destination_region'].tolist(),
        'origin_location_lon': df_valid_sampled['origin_location_lon'].astype(float).tolist(),
        'origin_location_lat': df_valid_sampled['origin_location_lat'].astype(float).tolist(),
        'destination_location_lon': df_valid_sampled['destination_location_lon'].astype(float).tolist(),
        'destination_location_lat': df_valid_sampled['destination_location_lat'].astype(float).tolist(),
        'payload': df_valid_sampled['payload'].astype(float).tolist(),
        'consumption_parametrization': [[x[0] * 1000.0, x[1] * 1000.0] for x in consumption_parametrization_m],
        'battery_energy_netto': df_valid_sampled['battery_energy_netto'].astype(float).tolist(),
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
    
    raw_payload = np.random.normal(df_valid_sampled["payload_mean"].values, df_valid_sampled["st_deviation"].values)
    df_valid_sampled["payload"] = np.where(df_valid_sampled["is_loaded"].values, raw_payload, 0.0)
    df_valid_sampled["payload"] = df_valid_sampled["payload"].clip(lower=0.0, upper=df_valid_sampled["payload_max"])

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


def _calc_pre_route_stats(df, params, consumption_parametrization_m):
    """Compute pre-route SOC, driving time, and distance statistics for each BET before it enters the simulation area."""
    soc_initial = params["soc_initial"]
    pausing_time_full = params['pausing_time_full'] * 3600.0
    soc_goal = params['soc_goal_charging_preprocess']
    soc_min = params["soc_min_preprocess"]
    delta_t = params['dt']

    dist_all = df['distance_before_area_entry'].to_numpy(dtype=float)
    velocity = df['avg_velocity'].to_numpy(dtype=float)
    battery_energy = df['battery_energy_netto'].to_numpy(dtype=float)
    c = np.asarray(consumption_parametrization_m, dtype=float)

    t_day_s = params['driving_time_max_day'] * 3600.0
    t_break_s = params['driving_time_max_without_break'] * 3600.0
    t_overnight_s = params['overnight_time_break_min'] * 3600.0
    t_threshold_overnight_s = params['time_threshold_overnight_break'] * 3600.0

    d_day = velocity * t_day_s
    d_break = velocity * t_break_s
    d_charge_init = (soc_initial - soc_min) * battery_energy / c
    d_charge_onroute = (soc_goal - soc_min) * battery_energy / c

    # Strip full days from each distance; each full day ends with an overnight rest
    n_full_days = np.floor(dist_all / d_day).astype(int)
    time_global = n_full_days * (t_day_s + pausing_time_full + t_overnight_s)
    dist = dist_all - n_full_days * d_day

    n = len(dist)
    td_before = np.zeros(n)
    td_total = np.zeros(n)
    tt_total = np.zeros(n)
    soc_out = np.full(n, soc_initial)

    nz = dist > 0.0

    # Case A: break is limiting (d_break < d_charge_init)
    A = nz & (d_break < d_charge_init)
    A1 = A & (dist >= d_break)
    A2 = A & (dist < d_break)

    if A1.any():
        after_break = dist[A1] - d_break[A1]
        td_before[A1] = after_break / velocity[A1]
        td_total[A1] = dist[A1] / velocity[A1]
        tt_total[A1] = td_total[A1] + pausing_time_full
        soc_out[A1] = soc_goal - after_break * c[A1] / battery_energy[A1]

    if A2.any():
        val = dist[A2] / velocity[A2]
        td_before[A2] = val
        td_total[A2] = val
        tt_total[A2] = val
        soc_out[A2] = soc_initial - dist[A2] * c[A2] / battery_energy[A2]

    # Case B: charging is limiting (d_break >= d_charge_init)
    B = nz & (d_break >= d_charge_init)
    B1 = B & (dist < d_charge_init)
    B2 = B & (dist >= d_charge_init)

    if B1.any():
        val = dist[B1] / velocity[B1]
        td_before[B1] = val
        td_total[B1] = val
        tt_total[B1] = val
        soc_out[B1] = soc_initial - dist[B1] * c[B1] / battery_energy[B1]

    if B2.any():
        d_lim = np.where(d_break[B2] >= d_charge_onroute[B2], d_charge_onroute[B2], d_break[B2])
        sub = dist[B2] - d_charge_init[B2]
        n_stops = (sub // d_lim).astype(int)
        final_rem = sub - n_stops * d_lim
        t_init = d_charge_init[B2] / velocity[B2]
        td_before[B2] = final_rem / velocity[B2]
        td_total[B2] = t_init + sub / velocity[B2]
        tt_total[B2] = t_init + sub / velocity[B2] + (n_stops + 1) * pausing_time_full
        soc_out[B2] = soc_goal - final_rem * c[B2] / battery_energy[B2]

    td_before = np.round(td_before / delta_t) * delta_t
    td_total = np.round(td_total / delta_t) * delta_t
    tt_total = np.round(tt_total / delta_t) * delta_t
    soc_out = np.clip(soc_out, 0.0, 1.0)

    # When partial-day driving time is close to the daily maximum, an overnight
    # rest is required before the vehicle can continue into the simulation area.
    overnight_needed = nz & (td_total >= t_day_s - t_threshold_overnight_s)
    tt_total = np.where(overnight_needed, tt_total + t_overnight_s, tt_total)

    time_global = time_global + tt_total

    return list(zip(
        td_before.tolist(),
        td_total.tolist(),
        tt_total.tolist(),
        soc_out.tolist(),
        velocity.tolist(),
        time_global.tolist()
    ))


def process_single_route(args):
    """Process a single route with charging station mapping"""
    transformer, transformer_reverse, idx, route, stations_np, parking_lots_np, enable_elevation_data, station_reachability_forth, station_reachability_back, parking_reachability_forth, parking_reachability_back, router, calculate_detour, calculate_detour_parking_lots, max_detour_time, max_detour_time_parking_lot, multiple_route_alternatives, soc_initial, soc_min, soc_recharging_goal, consumption_parametrization, battery_energy = args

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
                router=router,
                calculate_detour=calculate_detour,
                max_detour_time=max_detour_time
            )
            alt_with_stations = map_stations_to_segments(
                segments=alt_raw,
                stations=alt_stations,
                station_type=StationType.public_cpo.value
            )
            all_segments_with_stations.append(alt_with_stations)

        # Select best alternative: first where all stations are reachable, fallback to first
        selected_idx = 0
        if is_multi_route:
            for alt_idx in range(n_alts):
                if check_station_reachability_and_alternatives(
                    all_segments_with_stations[alt_idx],
                    soc_initial[idx], soc_min[idx], soc_recharging_goal, consumption_parametrization[idx], battery_energy[idx]
                ):
                    selected_idx = alt_idx
                    break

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
                router=router,
                calculate_detour=calculate_detour_parking_lots,
                max_detour_time=max_detour_time_parking_lot
            )
            route_segments_with_parkings = map_stations_to_segments(
                segments=selected_raw_segments,
                stations=parking_lots_along_route,
                station_type=StationType.public_parking.value
            )
        else:
            route_segments_with_parkings = None

        return (idx, route_segments_with_stations, route_segments_with_parkings)
    except Exception as e:
        print(f"Error processing route {idx}: {e}")
        return (idx, route['route_segments'])


def process_multiday_simulation(bet_agents_path, bet_agents_output_path, number_of_days):
    """Duplicate a single-day BET agent parquet file across multiple days by shifting start times."""
    bet_list = pq.ParquetFile(bet_agents_path)
    writer = None
    for batch in bet_list.iter_batches(batch_size=100000):
        df_batch = batch.to_pandas()
        for day in range(1, number_of_days):
            df_day = df_batch.copy()
            df_day['start_time'] = pd.to_datetime(df_day['start_time']) + pd.Timedelta(days=day)
            table = pa.Table.from_pandas(df_day)
            if writer is None:
                writer = pq.ParquetWriter(bet_agents_output_path, table.schema, compression='snappy')
            writer.write_table(table)
    if writer is not None:
        writer.close()


def check_station_reachability_and_alternatives(route_segments, soc_initial, soc_min, soc_recharging_goal, consumption_parametrization, battery_energy):
    """Check if stations along the route are reachable within detour limits."""
    # Use average velocity and consumption parametrization to estimate arrival SOC
    #0=id, 1=lat, 2=lon, 3=dist_along_route, 4=time_along_route_s, 5=fraction_on_segment, 6=detour_time, 7=detour_distance, 8=type (cpo=1 or parking_lot=0)
    # Find all charging station along the route
    soc_running = soc_initial
    for segment in route_segments:
        if segment[8] and segment[8][0][8] == 1:  # If there are charging stations in this segment
            # Take 
            station = segment[8][0]  # Take the first station along this segment for reachability check
            distance_to_station = station[3] + station[7]  # distance along the route to the station including detour from highway
            delta_soc = distance_to_station * (consumption_parametrization / 1000) / battery_energy  # Estimate SOC drop to reach the station, soc/km approximation through energy consumption parametrization and battery energy
            arrival_soc = soc_running - delta_soc  # Estimate SOC upon arrival at the station
            if arrival_soc < soc_min:
                return False
            else:
                soc_running = soc_recharging_goal  # Assume full recharge at the station for the next segment
    return True


def _create_battery_profiles(params, battery_type, vehicle_voltage, battery_energy_netto, n_battery_packs):
    """Load battery cell YAML and build a scaled BatteryCellClass for the given pack configuration."""
    # profile_name = f"{battery_type}_{vehicle_voltage}V_{battery_capacity}kWh"
    profile_path = os.path.join(params["battery_profiles_path"], battery_type + ".yaml")
    with open(profile_path, 'r') as battery_file:
        profile_data = yaml.safe_load(battery_file)
    
    print(f"Creating battery profile for {battery_type} with {vehicle_voltage}V and {battery_energy_netto}kWh netto energy across {n_battery_packs} packs.")
    
    battery_pack_energy_netto = battery_energy_netto / n_battery_packs
    # voltage_cell_max = profile_data['cell_voltage_max']
    voltage_cell_nom = profile_data['cell_voltage_nom']
    n_cell_serial = math.floor(vehicle_voltage / voltage_cell_nom)
    energy_cell = profile_data['cell_capacity_nom'] * voltage_cell_nom / 1000.0  # in kWh
    n_cell_total = battery_pack_energy_netto / energy_cell
    n_cell_parallel = math.ceil(n_cell_total / n_cell_serial)
    n_cell_total = n_cell_serial * n_cell_parallel  # Adjust total cells to fit in serial and parallel configuration
    # Real battery capacity based on the number of cells that fit in serial and parallel
    capacity_pack_real = n_cell_parallel * profile_data['cell_capacity_nom']   # in Ah
    # Limit the capacity by soc limits:
    soc_max = profile_data['soc_max']
    soc_min = soc_max - (battery_pack_energy_netto / vehicle_voltage * 1000.0) / capacity_pack_real
    # voltage_max = n_cell_serial * profile_data['cell_voltage_max']
    
    # Load lookup tables for OCV and internal resistance based on the SOC and convert to numpy arrays for faster interpolation later (resistance_internal_data = [SOC, R_int], ocv_charge_data = [SOC, OCV])
    resistance_internal = np.array(
        pd.read_csv(
            profile_data['resistance_internal'],
            header=0
            # usecols=['soc', params['resistance_internal']]
        ).sort_values('soc').values
    )
    ocv_charge = np.array(pd.read_csv(profile_data['ocv_charge'], header=0).sort_values('soc').values)
    # ocv_discharge = np.array(pd.read_csv(profile_data['ocv_discharge'], header=0).sort_values('soc').values)

    # Scale the OCV and internal resistance to the pack level
    resistance_internal[:, 2] = (resistance_internal[:, 2] * n_cell_serial) / (n_cell_parallel * n_battery_packs)  # Scale by number of cells in serial and parallel
    ocv_charge[:, 1] = ocv_charge[:, 1] * n_cell_serial
    # ocv_discharge[:, 1] = ocv_discharge[:, 1] * n_cell_serial
    # Map the curves to the actual SOC limits of the battery pack and set the new SOC range to 0-100%
    resistance_internal = resistance_internal[(resistance_internal[:, 0] >= soc_min) & (resistance_internal[:, 0] <= soc_max)]
    ocv_charge = ocv_charge[(ocv_charge[:, 0] >= soc_min) & (ocv_charge[:, 0] <= soc_max)]
    # ocv_discharge = ocv_discharge[(ocv_discharge[:, 0] >= soc_min) & (ocv_discharge[:, 0] <= soc_max)]
    # Normalize SOC to 0-100%
    resistance_internal[:, 0] = (resistance_internal[:, 0] - soc_min) / (soc_max - soc_min)
    ocv_charge[:, 0] = (ocv_charge[:, 0] - soc_min) / (soc_max - soc_min)
    ocv_discharge = ocv_charge.copy()  # Use the same curve for discharge for now
    # ocv_discharge[:, 0] = (ocv_discharge[:, 0] - soc_min) / (soc_max - soc_min)

    battery_profile = BatteryCellClass(
        battery_mass=profile_data['cell_mass'] * n_cell_total * n_battery_packs / profile_data['cell_to_pack_ratio'],   # in kg
        battery_capacity=capacity_pack_real * n_battery_packs * (soc_max - soc_min),   # in Ah
        pack_capacity=capacity_pack_real * (soc_max - soc_min),  # in Ah
        pack_voltage_min=ocv_discharge[0, 1],  # in V
        pack_voltage_nom=profile_data['cell_voltage_nom'] * n_cell_serial,  # in V
        pack_voltage_max=ocv_charge[-1, 1],  # in V
        resistance_internal=resistance_internal,
        ocv_charge=ocv_charge,
        ocv_discharge=ocv_discharge,
        n_cell_total=n_cell_total,
        n_cell_serial=n_cell_serial,
        n_cell_parallel=n_cell_parallel,
        n_battery_packs=n_battery_packs,
        soc_min=soc_min,
        soc_max=soc_max,
        cell_capacity_nom=profile_data['cell_capacity_nom'],
        cell_voltage_nom=profile_data['cell_voltage_nom'],
        cell_voltage_min=profile_data['cell_voltage_min'],
        cell_voltage_max=profile_data['cell_voltage_max'],
        soc_threshold_charging_stop=profile_data['soc_threshold_charging_stop']
    )
    return battery_profile


def get_input_files(params, transformer, truck_profiles):
    """Load truck profiles, traffic tours, charging infrastructure, and NUTS3 geodata required for BET initialisation."""
    print("Loading truck profiles...")
    try:
        if truck_profiles is not None and len(truck_profiles) > 0:
            vehicle_profiles = {}
            for profile in truck_profiles:
                profile_path = os.path.join(params["truck_profiles_path"], profile + ".yaml")
                with open(profile_path, 'r') as truck_file:
                    profile_data = yaml.safe_load(truck_file)
                
                vehicle_profiles[profile] = VehicleClass(
                        height=profile_data['vehicle_height'],
                        width=profile_data['vehicle_width'],
                        length=profile_data['vehicle_length'],
                        c_w=profile_data['c_w'],
                        c_rr=profile_data['c_rr'],
                        rotational_mass_factor=profile_data['rotational_mass_factor'],
                        mass_empty=profile_data['vehicle_mass_empty']+profile_data['trailer_mass_empty'],
                        mass_max=profile_data['vehicle_mass_max'],
                        payload_max=profile_data['vehicle_mass_max'] - (profile_data['vehicle_mass_empty'] + profile_data['trailer_mass_empty']),
                        consumption_zero_mass=profile_data['consumption_zero_mass'],
                        consumption_slope_mass=profile_data['consumption_slope_mass'],
                        consumption_urban_factor=profile_data['consumption_urban_factor'],
                        battery_energy_netto=profile_data['battery_energy_netto'],
                        charging_power_max=profile_data['charging_power_max'],
                        mcs_enabled=profile_data['mcs_enabled'],
                        efficiency_charging=profile_data['efficiency_charging'],
                        efficiency_drivetrain=profile_data['efficiency_drivetrain'],
                        power_em_continuous=profile_data['power_em_continuous'],
                        power_em_max=profile_data['power_em_max'],
                        power_aux_consumers=profile_data['power_aux_consumers'],
                        velocity_max=profile_data['velocity_max'],
                        battery_cell_type=profile_data['battery_cell_type'],
                        vehicle_voltage=profile_data['vehicle_voltage'],
                        number_battery_packs=profile_data['number_battery_packs'],
                        acceleration_distribution=None #profile_data['acceleration_distribution']
                    )
        print("Loaded truck profiles successfully.")
    except Exception as e:
        print(f"Error loading truck profiles: {e}")
        print("The chosen truck profiles could not be loaded.")
        # Kill the simulation if the truck profiles cannot be loaded, as the vehicle properties are essential for the simulation
        sys.exit(1)

    # Calculate battery pack specs based on the battery cell type and the battery capacity of the truck profile
    battery_specs = {
            (
                vehicle_profiles[profile].battery_cell_type,
                vehicle_profiles[profile].vehicle_voltage,
                vehicle_profiles[profile].battery_energy_netto,
                vehicle_profiles[profile].number_battery_packs
            )
            for profile in vehicle_profiles.keys()
        }
    battery_profiles = {
        f"{bt}_{vv}V_{energy}kWh": _create_battery_profiles(params, bt, vv, energy, n_battery_packs)
        for bt, vv, energy, n_battery_packs in battery_specs
    }
    
    # Adapt the maximum payload and empty mass of the vehicle profiles based on the battery pack mass, assuming that the battery pack mass reduces the maximum payload and increases the empty mass by the same amount
    for profile_name, vehicle in vehicle_profiles.items():
        battery_profile = battery_profiles[f"{vehicle.battery_cell_type}_{vehicle.vehicle_voltage}V_{vehicle.battery_energy_netto}kWh"]
        vehicle.mass_empty += battery_profile.battery_mass
        vehicle.payload_max -= battery_profile.battery_mass


    vehicle_profile_df = (pd.DataFrame.from_dict({k: vars(v) for k, v in vehicle_profiles.items()}, orient="index"))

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

    return df_charging_infrastructure, gdf_sim_geoseries, powertrain_efficiency_map, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered, vehicle_profiles, vehicle_profile_df, df_parkings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Model Initialization', description="Creates lists and preliminary files for the agent simulation.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument("--vehicle_profile", required=True, nargs="+", choices=["man_etgx", "daimler_eactros", "volvo_fhelectric", "scania_45r"], help="One or more truck profiles to use.")
    # parser.add_argument("--battery_profile", nargs="+", choices=["battery_standard"], help="One or more battery models to use for the BET agents.")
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
    df_charging_infrastructure, gdf_sim_geoseries, powertrain_efficiency_map, bet_population_initialization, df_payload_distribution, df_acceleration_distribution, avg_velocity_bins, start_time_dist_df, gdf_nuts_filtered, vehicle_profiles, vehicle_profile_df, df_parkings = get_input_files(params, transformer, args.vehicle_profile)

    print(tick("Creating BETs with timetable and payload depending of demanded number of BET..."))
    df_truck_tours_simulation = create_truck_population(vehicle_profiles, vehicle_profile_df, bet_population_initialization, df_payload_distribution, avg_velocity_bins, start_time_dist_df, params)
    df_truck_tours_simulation.to_csv(utils.find_free_filename("data/initialization/truck_tours_simarea/df_truck_tours_simulation.csv"))

    print(tick("Creating BET population..."))
    # No local graph needed - GraphHopper on workstation has full Europe OSM data
    create_bet_df(transformer, transformer_reverse, params, df_charging_infrastructure, df_truck_tours_simulation, df_parkings)

    # If multiday is enabled: Load the created dataframe, copy its entries for the number of simulated days and adjust start times accordingly
    if params['simulate_number_of_days'] is not None and params['simulate_number_of_days'] > 1:
        print(tick("Creating multiday BET population..."))
        bet_agents_path = params['bet_list']
        # Add suffix to output path (_multiday):
        bet_agents_output_path = params['bet_list_next_day']    #bet_agents_path.replace(".parquet", f"_multiday.parquet")
        # bet_agents_output_path = utils.find_free_filename(params['bet_list'])
        process_multiday_simulation(bet_agents_path, bet_agents_output_path, number_of_days=params['simulate_number_of_days'])
    
    print(tick("Model initialization completed."))