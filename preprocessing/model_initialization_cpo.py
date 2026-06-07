import sys
import os
import numpy as np
import random as rndm
import yaml
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer
from datetime import datetime
import argparse
import matplotlib
matplotlib.use("tkAgg")
import xml.etree.ElementTree as ET

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import utils


"""CPO"""
# agent_id, location, network_node, site_power_max, charging_power_max, eigenverbrauchskurve, n_cp, n_queue_spots, n_parking_spots, booking_intelligence, energy_management_intelligence, behavior_intelligence, additional_services, n_cp_available, n_queueing, n_parking, n_arrival, current_eigenconsumtion, current_charging_power, current_available_power_site, charge_points, queue_spots, parking_spots, arrived_list, total_energy_charged, charging_price, reservation_price

def create_cpo_df(df_charging_infrastructure, transformer, params, simulation_area_poly, df_parking_lots=None):
    """Filter charging infrastructure to the simulation area and build the CPO agent initialisation DataFrame."""
    # Only implement the CPO located inside the simulation world area
    # new_cpo_nodes = df_new_cpo_nodes[['node_id', 'lon', 'lat']].to_numpy()  # Convert to numpy array
    # # Create Point geometries
    # new_cpo_nodes['point'] = new_cpo_nodes.apply(lambda row: Point(row['lon'], row['lat']), axis=1)

    # # Filter by whether the point is within the polygon
    # mask = new_cpo_nodes['point'].apply(simulation_area_poly.contains)

    # # Get matching indices
    # cpo_node_ids = new_cpo_nodes[mask].index.tolist()

    cpo_node_ids = []

    # Iterate through all CPOs
    for cpo_id in range(df_charging_infrastructure.shape[0]):
        x = transformer.transform(df_charging_infrastructure.iloc[cpo_id]['lon'], df_charging_infrastructure.iloc[cpo_id]['lat'])[0]
        y = transformer.transform(df_charging_infrastructure.iloc[cpo_id]['lon'], df_charging_infrastructure.iloc[cpo_id]['lat'])[1]

        # x = new_cpo_nodes.at[cpo_id, 'lon']  # x = lon (projected)
        # y = new_cpo_nodes.at[cpo_id, 'lat']  # y = lat (projected)
        point = Point(x, y)
        if simulation_area_poly.contains(point):
            cpo_node_ids.append(cpo_id)
    
    print(f"Number of CPOs in the specified area: {len(cpo_node_ids)}")
    # [x_min, y_min] = transformer.transform(params["lon_min_world"], params["lat_min_world"])
    # [x_max, y_max] = transformer.transform(params["lon_max_world"], params["lat_max_world"])
    
    # for cpo_id in range(0, df_charging_infrastructure.shape[0]):
    #     if x_min <= new_cpo_nodes[cpo_id, 1] <= x_max and y_min <= new_cpo_nodes[cpo_id, 2] <= y_max:
    #         cpo_node_ids.append(cpo_id) #[cpo_id, x, y])


    # Check if a specified number of cpo is requested
    if params["n_cpo"] != None:
        if params["n_cpo"] <= len(cpo_node_ids):
            n_cpo_simulation = params["n_cpo"]
            cpo_node_ids = rndm.sample(cpo_node_ids, params["n_cpo"])
        else:
            print("Requested amount of CPO (n_cpo) is too large for the number of CPO in the specified area. Reducing it to maximum CPOs in the area.")


    # site_power_max = [(params['CIS_expansion_factor'] * float(df_charging_infrastructure.iloc[cpo_id, 5])) for cpo_id in cpo_node_ids]     # in [kVA]
    site_power_max = [float(df_charging_infrastructure.at[cpo_id, 'netzanschlussleistung_2035_kva']) for cpo_id in cpo_node_ids]     # in [kVA]

    # Take the name of the CPO from the infrastructure file, and search for it in the parking lots file to get the number of parking spots at that CPO. If no match is found, set it to the number specified in the parameters.
    if df_parking_lots is not None:
        # Match each CPO to a parking lot by exact station_id / parking_id comparison and remove matched
        # lots from df_parking_lots so they are not double-counted as standalone lots later.
        parking_lookup = {
            row["parking_id"]: (idx, row["n_parking_spots"])
            for idx, row in df_parking_lots.iterrows()
        }

        n_parking_spots_list = []
        indices_to_drop = set()
        for cpo_id in cpo_node_ids:
            station_id = df_charging_infrastructure.at[cpo_id, 'station_id']
            if station_id in parking_lookup:
                idx, spots = parking_lookup[station_id]
                n_parking_spots_list.append(spots)
                indices_to_drop.add(idx)
            else:
                if df_charging_infrastructure.at[cpo_id, 'status'] == 'operating':
                    n_parking_spots_list.append(params["n_parking_spots_operating_cpo"])
                else:
                    n_parking_spots_list.append(params["n_parking_spots"])
        df_parking_lots.drop(list(indices_to_drop), inplace=True)
    else:
        n_parking_spots_list = [params["n_parking_spots"]] * len(cpo_node_ids)

    """
    # Number of charge points depending on CCS/MCS and grid connection power of site
    n_cp_mcs_power_site = [(params['share_mcs_cp'] * site_power * params['power_factor_mcs']) / (params['mcs_power_max']) for site_power in site_power_max]
    n_cp_mcs = [math.ceil(n * params['share_charger_oversupply_mcs']) for n in n_cp_mcs_power_site]

    # n_cp_ccs_power_site = [((1-params['share_mcs_cp']) * site_power * params['power_factor_ccs']) / (params['ccs_power_max']) for site_power in site_power_max]
    # n_cp_ccs = [math.ceil(n * params['share_charger_oversupply_ccs']) for n in n_cp_ccs_power_site]
    n_cp_ccs = [math.ceil(0 * site_power) for site_power in site_power_max]  # No CCS charge points for now

    # n_cp_lpc = [math.ceil((params['share_power_lpc_charger'] * site_power * params['power_factor_lpc']) / (params['lpc_power_max'])) for site_power in site_power_max]

    n_cp_ccs_power_site = [((1-params['share_mcs_cp']) * site_power * params['power_factor_ccs']) / (params['ccs_power_max']) for site_power in site_power_max]
    n_cp_lpc = [math.ceil(n * params['share_charger_oversupply_ccs']) for n in n_cp_ccs_power_site]

    # n_cp_mcs = [params["number_cp_mcs"] for cpo_id in cpo_node_ids]
    # if n_cp_mcs * params['mcs_power_max'] / params['power_factor'] > site_power_max:
    #     n_cp_mcs = math.floor(site_power_max / (params['mcs_power_max'] / params['power_factor']))

    # n_cp_ccs = (site_power_max - n_cp_mcs * params['mcs_power_max'] / params['power_factor']) / (params['ccs_power_max'] / params['power_factor'])
    n_cp = [[ccs, mcs, lpc] for ccs, mcs, lpc in zip(n_cp_ccs, n_cp_mcs, n_cp_lpc)]
    
    share_hpc_with_reservability = params['share_hpc_with_reservability']
    share_lpc_with_reservability = params['share_lpc_with_reservability']
    reservation_type = params['cpo_reservation_type']  # 'adhoc_only', 'reservation_only', 'adhoc_and_reservation'

    n_cp_available = [[ccs, mcs, lpc] for ccs, mcs, lpc in zip(n_cp_ccs, n_cp_mcs, n_cp_lpc)]
    
    charge_points = []
    for site_id, (n_ccs, n_mcs, n_lpc) in enumerate(zip(n_cp_ccs, n_cp_mcs, n_cp_lpc)):
        site_charge_points = []

        # Calculate number of reservable charge points for each type
        n_ccs_reservable = int(round(n_ccs * share_hpc_with_reservability))
        n_mcs_reservable = int(round(n_mcs * share_hpc_with_reservability))
        n_lpc_reservable = int(round(n_lpc * share_lpc_with_reservability))

        i, j, k = 0, 0, 0
        cp_id = 0

        # Add CCS charge points
        for i in range(int(n_ccs)):
            if reservation_type == 'reservation_only':
                reservability = 1 if i < n_ccs_reservable else 0
            elif reservation_type == 'adhoc_and_reservation':
                reservability = 2 if i < n_ccs_reservable else 0
            else:   # 'adhoc_only':
                reservability = 0
            site_charge_points.append([
                # i,                          # local charge point ID
                cp_id,
                0,                          # type (0 = CCS)
                params['ccs_power_max'],
                params['ccs_power_max'],
                0.0, 0, -1, 0.0,
                reservability               # 0: only ad-hoc, 1: only reservation, 2: ad-hoc and reservation
            ])
            cp_id += 1

        # Add MCS charge points (continue local ID counter)
        for j in range(int(n_mcs)):
            if reservation_type == 'reservation_only':
                reservability = 1 if j < n_mcs_reservable else 0
            elif reservation_type == 'adhoc_and_reservation':
                reservability = 2 if j < n_mcs_reservable else 0
            else:   # 'adhoc_only':
                reservability = 0
            site_charge_points.append([
                # i + j + 1 if i != 0 else j,  # continue local ID
                cp_id,
                1,                          # group/type (1 = MCS)
                params['mcs_power_max'],
                params['mcs_power_max'],
                0.0, 0, -1, 0.0,
                reservability               # 0: only ad-hoc, 1: only reservation, 2: ad-hoc and reservation
            ])
            cp_id += 1

        # Add lpc/overnight charge points
        for k in range(int(n_lpc)):
            if reservation_type == 'reservation_only':
                reservability = 1 if k < n_lpc_reservable else 0
            elif reservation_type == 'adhoc_and_reservation':
                reservability = 2 if k < n_lpc_reservable else 0
            else:   # 'adhoc_only':
                reservability = 0
            site_charge_points.append([
                # i + j + k + 1 if (i !=0 or j != 0) else k,  # local charge point ID
                cp_id,
                2,                              # type (2 = LPC (CCS))
                params['lpc_power_max'],
                params['lpc_power_max'],
                0.0, 0, -1, 0.0,
                reservability                   # 0: only ad-hoc, 1: only reservation, 2: ad-hoc and reservation
            ])
            cp_id += 1

        charge_points.append(site_charge_points)
    """

    n_queue_spots = params['n_queue_spots']
    # n_parking_spots = params['n_parking_spots']

    df_cpo_agents = pd.DataFrame({
        # Let agent_id start at 1:
        "agent_id": [i + 1 for i in range(len(cpo_node_ids))],      #In MESA Agent indexation starts at 1
        "location": [[float(df_charging_infrastructure.at[cpo_id, 'lon']), float(df_charging_infrastructure.at[cpo_id, 'lat'])] for cpo_id in cpo_node_ids],
        "site_power_max": site_power_max,                     # in [kVA]
        "charging_power_max": site_power_max,
        "eigenverbrauchskurve": [0.0] * len(cpo_node_ids),
        # "n_cp": n_cp,
        "n_queue_spots": [n_queue_spots] * len(cpo_node_ids),
        "n_parking_spots": n_parking_spots_list,
        # "booking_intelligence": [CPOBookingIntelligence.booking_adhoc_only.name] * len(cpo_node_ids),
        "parking_lot_booking_intelligence": [params["parking_lot_booking_intelligence"]] * len(cpo_node_ids),
        "booking_intelligence": [params["booking_intelligence"]] * len(cpo_node_ids),
        "reservation_strategy": [params["reservation_strategy"]] * len(cpo_node_ids),
        "reservation_misuse_policy": [params["reservation_misuse_policy"]] * len(cpo_node_ids),
        "reservation_assignment_policy": [params["reservation_assignment_policy"]] * len(cpo_node_ids),
        "energy_management_intelligence": [params["energy_management_intelligence"]] * len(cpo_node_ids),
        # 'behavior_intelligence': [params["cpo_behavior_intelligence"]] * len(cpo_node_ids),
        "additional_services": [0.0] * len(cpo_node_ids),
        "free_time_before_reservation_threshold": [[params["free_time_before_reservation_threshold_ccs"], params["free_time_before_reservation_threshold_mcs"], params["free_time_before_reservation_threshold_lpc"]]] * len(cpo_node_ids),
        "time_split_reservation_schedule": [params['time_split_reservation_schedule'] * 60] * len(cpo_node_ids),  # in [seconds]
        "time_of_day": [datetime.strptime(params['start_time_simulation'], "%Y-%m-%d %H:%M:%S")] * len(cpo_node_ids),
        # "n_cp_available": n_cp_available,                           # [n_cp_available] * len(cpo_node_ids),
        "n_queueing": [0] * len(cpo_node_ids),
        "n_parking": [0] * len(cpo_node_ids),
        "n_arrival": [0] * len(cpo_node_ids),
        "current_eigenconsumtion": [0.0] * len(cpo_node_ids),
        "current_charging_power": [0.0] * len(cpo_node_ids),
        "current_available_power_site": site_power_max,
        "waiting_time_approx": [[0.0, 0.0, 0.0]] * len(cpo_node_ids),   # Approximated waiting time for free charge point [CCS, MCS, LPC]
        # "charge_points": charge_points,                                 # (0: ID, 1: CCS(0)/MCS(1)/LPC(2), 2: max power [kWh], 3: current max power [kWh], 4: avg power used in timestep [kWh], 5: availability (free(0), occupied(1), booked(2)), 6: bet_unique_id (BET which is at that CP or has booked it, -1 if no bet), 7: time of current charge activity, 8: reservability (0: only ad-hoc, 1: only reservation, 2: ad-hoc and reservation)
        # "charge_points_overnight": charge_points_overnight,             # (ID, Overnight(2), max power [kWh], current max power [kWh], avg power used in timestep [kWh], availability (free(0), occupied(1), booked(2)), bet_unique_id (BET which is at that CP or has booked it, -1 if no bet), time of current charge activity)
        # "queue_spots_mcs": [queue_spots] * len(cpo_node_ids),         # (ID, bet_uid (BET which is at that queue spot), time of current queueing activity)
        # "queue_spots_ccs": [queue_spots] * len(cpo_node_ids),
        # "parking_spots": [parking_spots] * len(cpo_node_ids),           # (ID, availability (free(0), taken(1), booked(2)), bet_id (BET which is at that parking spot or booked it), time of current parking activity)
        # "arrived_list": [arrived_list] * len(cpo_node_ids),           # (bet_uid (BET which is at that queue spot))
        "total_energy_charged": [0.0] * len(cpo_node_ids),
        # "charging_price": [[params['charging_price_ccs'], params['charging_price_mcs'], params['charging_price_lpc']]] * len(cpo_node_ids),
        # "reservation_price": [0.0] * len(cpo_node_ids),
        "status": [df_charging_infrastructure.at[cpo_id, 'status'] for cpo_id in cpo_node_ids],
        "charge_points": [df_charging_infrastructure.iloc[cpo_id][['ccs_min_400', 'mcs_min_1000', 'ccs_min_150']].tolist() for cpo_id in cpo_node_ids],
    })

    # df_cpo_agents.to_csv(utils.find_free_filename("data/initialization/cpo_list.csv"), index=False)
    df_cpo_agents.to_parquet(utils.find_free_filename(params['cpo_list']), index=False)

    return df_cpo_agents, df_parking_lots


def create_parking_lot_df(df_parking_lots, params, idx_min=0):
    """Create a DataFrame for parking lots that are not located at CPOs."""
    # If number of parking spots == 0, remove it from the dataframe
    df_parking_lots = df_parking_lots[df_parking_lots["n_parking_spots"] > 0]
    
    df_parking_lot_agents = pd.DataFrame({
        "agent_id": [i + idx_min for i in range(df_parking_lots.shape[0])],      #In MESA Agent indexation starts at 1
        "location": [[float(lon), float(lat)] for lon, lat in zip(df_parking_lots["lon"], df_parking_lots["lat"])],
        "n_parking_spots": df_parking_lots["n_parking_spots"],
        "additional_services": [0.0] * len(df_parking_lots),
        "n_queue_spots": [params['n_queue_spots']] * len(df_parking_lots),
    })

    df_parking_lot_agents.to_parquet(utils.find_free_filename(params['parking_list']), index=False)
    
    return df_parking_lot_agents


def read_parking_lots(params, simulation_area_poly):
    NS = {"d2": "http://datex2.eu/schema/2/2_0"}
    _transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)

    tree = ET.parse(
        params['data_parking_lots'],
        parser=ET.XMLParser(encoding="iso-8859-1"),
    )
    xml_root = tree.getroot()

    XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"
    records = []
    for record in xml_root.findall(".//d2:parkingRecord", NS):
        if record.get(XSI_TYPE) != "InterUrbanParkingSite":
            continue

        parking_id = record.get("id")
        if parking_id is None:
            continue

        lat_el = record.find("d2:parkingLocation/d2:pointByCoordinates/d2:pointCoordinates/d2:latitude", NS)
        lon_el = record.find("d2:parkingLocation/d2:pointByCoordinates/d2:pointCoordinates/d2:longitude", NS)

        if lat_el is None or lon_el is None:
            continue
        lat, lon = float(lat_el.text), float(lon_el.text)
        x, y = _transformer.transform(lon, lat)
        if not simulation_area_poly.contains(Point(x, y)):
            continue

        lorry_group = record.find("d2:parkingNumberOfSpaces", NS)
        n_spots = int(lorry_group.text) if lorry_group is not None else 0

        records.append({
            "parking_id": parking_id,
            "n_parking_spots": n_spots,
            "lon": lon,
            "lat": lat,
        })

    df_parking_lots = pd.DataFrame(records)

    return df_parking_lots


def get_input_files(params):
    """Load charging infrastructure CSV and derive the simulation area polygon from state border geodata."""
    # G_simulation = ox.load_graphml(filepath=params['G_simulation'])
    # G_simulation = ox.project_graph(G_simulation, to_crs="EPSG:3035")
    # G_global = ox.load_graphml(filepath=params['G_global'])
    # G_global = ox.project_graph(G_global, to_crs="EPSG:3035")
    
    df_charging_infrastructure = pd.read_csv(params['data_charging_infrastructure'], delimiter=',')
    
    # new_cpo_nodes = pd.read_csv(params['charging_infrastructure_cpo'], delimiter=',', index_col=0)
    # new_cpo_nodes[['lon', 'lat']] = new_cpo_nodes.apply(lambda row: pd.Series(transformer.transform(row['lon'], row['lat'])), axis=1)

    # gdf_simulation_area = gpd.read_file(params['state_borders'])
    # area_names = params['simulation_area_name']
    # combined_poly = gdf_simulation_area[gdf_simulation_area["name"].str.lower().isin([s.lower() for s in area_names])].union_all()

    # gdf_proj = gpd.GeoSeries([combined_poly], crs="EPSG:4326").to_crs(G_simulation.graph['crs'])
    # simulation_area_poly = gdf_proj.iloc[0]
    gdf_border_load = gpd.read_file(params['state_borders'])
    gdf_border_proj = gdf_border_load.to_crs("EPSG:3035")

    area_names = params['simulation_area_name']
    combined_poly = gdf_border_proj[gdf_border_proj["ISO3166-2"].str.lower().isin([s.lower() for s in area_names])].union_all()
    gdf_sim_geoseries = gpd.GeoSeries([combined_poly], crs="EPSG:3035")
    simulation_area_poly = gdf_sim_geoseries.iloc[0]
    # # Plot area
    # fig, ax = plt.subplots()
    # gdf_border_proj.plot(ax=ax, color='lightgrey', edgecolor='black')
    # gdf_sim_geoseries.plot(ax=ax, color='none', edgecolor='red')
    # plt.show()

    df_parking_lots = None
    if params['enable_parking_lots_cpo']:
        df_parking_lots = read_parking_lots(params, simulation_area_poly)

    return df_charging_infrastructure, simulation_area_poly, df_parking_lots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Model Initialization', description="Creates lists and preliminary files for the agent simulation.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    # with open("configs/model_parameters.yaml", 'r') as file:
    with open(args.config, 'r') as file:
        params = yaml.safe_load(file)  
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    transformer_reverse = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    # Get the input files and convert them to metric european crs EPSG:3035
    print("Loading input files...")
    df_charging_infrastructure, simulation_area_poly, df_parking_lots = get_input_files(params)

    print("Creating CPO population...")
    df_cpo_agents, df_parking_lots = create_cpo_df(df_charging_infrastructure, transformer, params, simulation_area_poly, df_parking_lots)

    if params['enable_parkings'] and df_parking_lots is not None:
        print("Creating parking lot data...")
        create_parking_lot_df(df_parking_lots, params, len(df_cpo_agents)+1)