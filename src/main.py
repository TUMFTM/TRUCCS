import os
import math
import gc
import yaml

import numpy as np
import pandas as pd
import argparse
from pyproj import Transformer
from tqdm import tqdm
import cProfile, pstats

import mesa
from mesa import Model
from mesa.space import ContinuousSpace

from agents.bet_agent.bet_agent import BET
from agents.cpo_agent.cpo_agent import CPO
from agents.parking_agent.parking_agent import PARKING
from agents.parking_agent import parking_lot_logic

from utils.enums import ChargerType, BreakType, CPAvailability
from utils.enums import BETActivity, BETActivityGoal
from utils.enums import BETActivity

from utils import logger
from utils.config_validation import validate_reservation_config
from utils.module_selection import validate_module_selection
from agents.bet_agent.bet_config import BETConfig
from agents.cpo_agent.cpo_config import CPOConfig
from agents.parking_agent.parking_config import ParkingConfig
from utils import utils
from utils.utils import serialize_cell, malloc_trim
from utils.pre_route_stats import calc_pre_route_stats
from utils.virtual_corridor import CorridorSettings, VirtualStation

from models.charge_stop_planning.model_reservation_methods import ReservationRequestMessage, ReservationConfirmationMessage, ReservationRejectionMessage, ReservationModelController, ReservationResponseMessage, ReservationCancellationMessage, ParkingReservationRequestMessage, ParkingReservationResponseMessage, ParkingReservationConfirmationMessage, ParkingReservationCancellationMessage
from utils.graphhopper_routing import GraphHopperRouter
from models.vehicle.vehicle_class import VehicleClass
from models.vehicle.vehicle_model_set import VehicleModelSet
from models.battery.battery_class import BatteryCellClass, size_usable_soc_window
from models.environment.traffic import DelayModel


class Charging_Market(Model): #ModelDF):
    def __init__(self, config, movement=True, seed=None):
        super().__init__(seed=seed)
        print("Initializing simulation...")
        self.movement = movement
        # Fail before the (slow) list loading if a selected module does not exist or the reservation block is inconsistent.
        validate_module_selection(config)
        validate_reservation_config(config)

        # Load the initialization files
        # cpo_list = pd.read_csv(config['cpo_list'])
        # bet_list = pd.read_csv('data/initialization/bet_list.csv')
        cpo_list = pd.read_parquet(config['cpo_list'])
        bet_list = pd.read_parquet(config['bet_list'])

        # Assign each tour a vehicle profile from the run's vehicle_profile_shares config
        # (e.g. {man_etgx: 0.6, daimler_eactros: 0.4}), rather than reading one baked in by
        # preprocessing - preprocessing no longer assigns vehicle profiles or writes a
        # 'vehicle_profile' column to bet_list.parquet. Assignment is fixed per agent_id
        # (seeded, so it's reproducible) and stored on self so that multi-day reloads of
        # bet_list.parquet (see step()) reapply the same mapping instead of re-rolling it -
        # a given agent always drives the same truck on every day it appears.
        self.vehicle_profile_shares = config['vehicle_profile_shares']
        profile_names = list(self.vehicle_profile_shares.keys())
        profile_weights = np.array(list(self.vehicle_profile_shares.values()), dtype=float)
        if not np.isclose(profile_weights.sum(), 1.0, atol=1e-6):
            raise ValueError(
                f"vehicle_profile_shares must sum to 1.0 (100%), got {profile_weights.sum()!r} "
                f"for {dict(zip(profile_names, profile_weights.tolist()))}."
            )
        vehicle_profile_rng = np.random.default_rng(config.get('vehicle_profile_assignment_seed', 42))
        unique_agent_ids = bet_list['agent_id'].unique()
        self.agent_vehicle_profile = dict(zip(
            unique_agent_ids,
            vehicle_profile_rng.choice(profile_names, size=len(unique_agent_ids), p=profile_weights)
        ))
        bet_list['vehicle_profile'] = bet_list['agent_id'].map(self.agent_vehicle_profile)

        ## Get the number of agent in the simulation
        if config.get('n_bet') and config.get('n_bet', 0) < len(bet_list):
            self.n_bet = int(config['n_bet'])
        elif config.get('bet_share_electrified'):
            bet_share = float(config['bet_share_electrified'])
            if len(bet_list) < bet_share * config.get('n_total_trucks'):
                self.n_bet = len(bet_list)
            else:
                self.n_bet = int(bet_share * config.get('n_total_trucks'))
        else:
            self.n_bet = len(bet_list)
        # self.n_bet = len(bet_list)
        print(f"Number of BET agents in the simulation: {self.n_bet}")
        self.n_cpo = len(cpo_list)
        self.n_agents = self.n_bet + self.n_cpo

        # Seed for downsampling bet_list to n_bet agents:
        # Set to a fixed integer to keep the same sampled agents/trips across scenarios (e.g. diesel baseline vs. electrified runs)
        # Set to null/None in the config to draw an unseeded random sample every run
        self.bet_list_sample_seed = config.get('bet_list_sample_seed', 42)
        # Amount added to bet_list_sample_seed per day (multiplied by the day's 0-based offset from day 1) so each day's reload draws a different tour subset within one multi-day run, while staying reproducible across runs/scenarios that share the same base seed.
        # Set to 0 to reuse the same subset every day. Has no effect if bet_list_sample_seed is null, since that already draws a fresh random sample every call.
        self.seed_day_offset = config.get('seed_day_offset', 0)

        # Reduce bet_list if necessary
        if self.n_bet < len(bet_list):
            bet_list = bet_list.sample(n=self.n_bet, random_state=self._bet_sample_seed_for_day(0)).reset_index(drop=True).copy()
            print(f"Reduced BET list to {self.n_bet} agents for the simulation.")


        if config.get('enable_parkings', False):
            parking_list = pd.read_parquet(config['parking_list'])
            self.n_parking_lots = len(parking_list)

        ## Create GraphHopper Router instance
        self.graphhopper_router = GraphHopperRouter(
            base_url=config["graphhopper_url"], 
            profile=config["routing_profile"], 
            points_encoded=False,
            instructions=False, 
            calc_points=True,
            elevation=config['enable_elevation_data'],
            details=['distance', 'time'], 
            timeout=30, 
            max_workers=config["n_workers_routing"]
        )

        ## Create vehicle types
        # if truck_profiles contains specific truck profiles, load these
        print("Loading truck profiles...")
        def _create_truck_profiles(profile):
            """Load truck profile YAML and return a configured VehicleClass instance."""
            profile_path = os.path.join(config["truck_profiles_path"], profile + ".yaml")
            with open(profile_path, 'r') as truck_file:
                profile_data = yaml.safe_load(truck_file)
            
            vehicle_class = VehicleClass(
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
                charging_power_max=tuple(float(p) for p in profile_data['charging_power_max']),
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
                powertrain_type=profile_data['powertrain_type']
                # battery_profile=f"{profile_data['battery_cell_type']}_{profile_data['vehicle_voltage']}V_{profile_data['battery_energy_netto']}kWh"
            )
            if vehicle_class.powertrain_type == 'electric':
                # Battery C-rate hull curve (fastest C-rate the cell chemistry can ever accept, vs. SOC), shared across all vehicle profiles
                c_rate_hull_data = np.array(pd.read_csv(config['data_battery_c_rate_curve'], header=0).sort_values('soc').values)
                c_rate_hull_soc = c_rate_hull_data[:, 0]
                if config.get('c_rate_derating', 'c_rate_is') == 'c_rate_2035':
                    c_rate_hull_c_rate = c_rate_hull_data[:, 2]
                else:
                    c_rate_hull_c_rate = c_rate_hull_data[:, 1]
                vehicle_class.charging_curve = vehicle_class.create_charging_curve(c_rate_hull_soc, c_rate_hull_c_rate)
            
            if VehicleModelSet.registry.get(config['bet_vehicle_model']).needs_acceleration_distribution:
                # Average acceleration/deceleration per speed bin [m/s], shared across all vehicle profiles.
                acceleration_profile_data = pd.read_csv(config['data_bet_acceleration_distribution'], header=0)
                vehicle_class.acceleration_distribution = vehicle_class.create_acceleration_distribution(acceleration_profile_data)

            return vehicle_class

        ## Creaste battery types
        # get every battery type (battery_type + vehicle_voltage + battery_energy_netto) from the bet_list and load the corresponding battery profiles if not already loaded with the truck profiles
        def _create_battery_profiles(battery_type, vehicle_voltage, battery_energy_netto, n_battery_packs):
            """Load battery cell YAML and build a scaled BatteryCellClass for the given pack configuration."""
            if battery_type == "none":
                # ICE trucks carry no real battery pack, battery_capacity and pack_voltage_nom must
                # still be real floats: both are passed into the numba-compiled discharge loop, which
                # needs concrete float64s to type-check even though ICE's zero consumption always
                # yields delta_soc == 0.
                return BatteryCellClass(battery_mass=0.0, n_battery_packs=0, battery_capacity=1.0,
                                        pack_voltage_nom=1.0)
            profile_path = os.path.join(config["battery_profiles_path"], battery_type + ".yaml")
            with open(profile_path, 'r') as battery_file:
                profile_data = yaml.safe_load(battery_file)
            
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
            # OCV curve at pack level (cell voltage scaled by the cells in series), needed first to size the usable SOC window
            ocv_charge = np.array(pd.read_csv(profile_data['ocv_charge'], header=0).sort_values('soc').values)
            ocv_charge[:, 1] = ocv_charge[:, 1] * n_cell_serial
            # Limit the capacity by soc limits: the usable window below soc_max holds exactly the net pack energy,
            # and pack_voltage_nom is the mean voltage over it (see size_usable_soc_window)
            soc_max = profile_data['soc_max']
            soc_min, pack_voltage_nom = size_usable_soc_window(ocv_charge[:, 0], ocv_charge[:, 1], capacity_pack_real, battery_pack_energy_netto, soc_max)

            # Load lookup tables for OCV and internal resistance based on the SOC and convert to numpy arrays for faster interpolation later (resistance_internal_data = [SOC, R_int], ocv_charge_data = [SOC, OCV])
            resistance_internal = np.array(
                pd.read_csv(
                    profile_data['resistance_internal'],
                    header=0,
                    # usecols=['soc', config['resistance_internal']]
                ).sort_values('soc').values
            )
            # ocv_discharge = np.array(pd.read_csv(profile_data['ocv_discharge'], header=0).sort_values('soc').values)
            
            # Scale the OCV and internal resistance to the pack level
            resistance_internal[:, 1] = (resistance_internal[:, 1] * n_cell_serial) / (n_cell_parallel * n_battery_packs)  # Scale by number of cells in serial and parallel
            resistance_internal[:, 2] = (resistance_internal[:, 2] * n_cell_serial) / (n_cell_parallel * n_battery_packs)  # Scale by number of cells in serial and parallel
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
                pack_voltage_nom=pack_voltage_nom,  # in V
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
            

        self.vehicle_types = {
            profile: _create_truck_profiles(profile)
            for profile, share in self.vehicle_profile_shares.items()
            if share > 0
        }

        # Build unique battery specs from the vehicle profiles in vehicle_profile_shares
        battery_specs = {
            (
                vehicle.battery_cell_type,
                vehicle.vehicle_voltage,
                vehicle.battery_energy_netto,
                vehicle.number_battery_packs
            )
            for vehicle in self.vehicle_types.values()
        }
        self.battery_types = {
            f"{bt}_{vv}V_{energy}kWh": _create_battery_profiles(bt, vv, energy, n_battery_packs)
            for bt, vv, energy, n_battery_packs in battery_specs
        }

        # Adapt the maximum payload and empty mass of the vehicle profiles based on the battery pack mass, assuming that the battery pack mass reduces the maximum payload and increases the empty mass by the same amount
        for _, vehicle in self.vehicle_types.items():
            battery_profile = self.battery_types[f"{vehicle.battery_cell_type}_{vehicle.vehicle_voltage}V_{vehicle.battery_energy_netto}kWh"]
            vehicle.mass_empty += battery_profile.battery_mass
            vehicle.payload_max -= battery_profile.battery_mass

        
        self.timestep = 0
        self.stepsize = config["dt"]  # in seconds
        self.config = config
        # Fleet-wide BET settings, parsed and unit-converted once; shared by every BET agent
        self.bet_config = BETConfig.from_dict(config)
        # Virtual charging corridor beyond the simulation-area boundary:
        # None when both sides are off. The shared stand-in station behind its rows needs the CPO prices and is created once the CPO agents exist
        self.virtual_corridor = CorridorSettings.from_config(config)
        self.virtual_station = None
        self.data_storing_frequency = self.config['data_storing_frequency']
        self._steps_since_storing = 0  # Steps collected by state_datacollector since the last flush
        self.storing_frequency_model = self.config.get('storing_frequency_model', 1000)
        self.max_steps = int(config["simulate_number_of_days"] * 24 * 3600 / config["dt"])
        self.simulate_number_of_days = config['simulate_number_of_days']
        # 1-based index of the simulated day whose BET cohort gets logged (and from whose start
        # CPO/parking logging runs through to the end of the simulation). Clamped to 1 for
        # single-day runs, where every agent is naturally "day 1".
        self.log_day_index = config.get('log_day_index', 2) if self.simulate_number_of_days and self.simulate_number_of_days > 1 else 1
        self.log_day_start = (self.log_day_index - 1) * 24 * 3600
        # Tracks which BET agent unique_ids were created for each simulated day (1-based),
        # so logging/filtering/early-stop can be based on an agent's own cohort rather than
        # the current simulation time (day-2 stragglers still count as day-2 into day 3, etc).
        self.bet_cohort_ids = {}
        # Next additional day (as an offset in days from day 1) whose BET cohort still needs
        # to be initialized; day 1 is created synchronously below.
        self.next_bet_day_to_init = 1
        # self.rounded_n_bet = round(self.n_bet / self.config['data_storing_frequency']) * self.config['data_storing_frequency']
        self.real_world_delay = config.get('real_world_delay', False)

        self.g_force = self.config["g_force"]
        self.rho_air = self.config["rho_air"]

        ## Initialize the delay model, if requested
        self.delay_model = None
        if self.real_world_delay:
            self.delay_model = DelayModel(argparse.Namespace(real_world_delay_data_path=config.get('real_world_delay_data_path')))
        
        ## Create the space
        # Transform bounding box coordinates from EPSG:4326 to EPSG:3035
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        x_min_world, y_min_world = transformer.transform(config["lon_min_world"], config["lat_min_world"])
        x_max_world, y_max_world = transformer.transform(config["lon_max_world"], config["lat_max_world"])

        # self.space = ContinuousSpace([[x_min_world, x_max_world], [y_min_world, y_max_world]], torus=True, random=self.random, n_agents=self.n_agents)
        self.space = ContinuousSpace(x_max=x_max_world, y_max=y_max_world, torus=True, x_min=x_min_world, y_min=y_min_world)

        ## Initialize state logging
        # Per-type flags and day_activity flags are only effective if enable_agent_logging is also True; each type is
        # additionally gated by its own flag (enable_bet_logging, enable_cpo_logging, enable_parking_logging, enable_day_activity_logging).
        self.enable_agent_logging = config.get('enable_agent_logging', True)
        self.enable_bet_logging = self.enable_agent_logging and config.get('enable_bet_logging', True)
        self.enable_cpo_logging = self.enable_agent_logging and config.get('enable_cpo_logging', True)
        self.enable_parking_logging = self.enable_agent_logging and config.get('enable_parking_logging', True)
        self.enable_day_activity_logging = self.enable_agent_logging and config.get('enable_day_activity_logging', True)
        self.cpo_property_reporter, self.bet_property_reporter, self.parking_property_reporter = logger.create_property_log_reporters()
        # self.cpo_property_reporter = logger.create_cpo_property_log_reporters()
        # self.bet_property_reporter = logger.create_bet_property_log_reporters()
        self.bet_state_reporter, self.cpo_state_reporter, self.parking_state_reporter = logger.create_state_log_reporters(
            bet_columns=config.get('bet_state_log_columns')
        )

        self.property_type_reporter = {}
        if self.enable_bet_logging:
            self.property_type_reporter[BET] = self.bet_property_reporter
        if self.enable_cpo_logging:
            self.property_type_reporter[CPO] = self.cpo_property_reporter
        if self.enable_parking_logging:
            self.property_type_reporter[PARKING] = self.parking_property_reporter
        # self.property_type_reporter_cpo = {CPO: self.cpo_property_reporter}
        # self.property_type_reporter_bet = {BET: self.bet_property_reporter}
        self.state_type_reporter = {}
        if self.enable_bet_logging:
            self.state_type_reporter[BET] = self.bet_state_reporter
        if self.enable_cpo_logging:
            self.state_type_reporter[CPO] = self.cpo_state_reporter
        if self.enable_parking_logging:
            self.state_type_reporter[PARKING] = self.parking_state_reporter

        self.property_datacollector = mesa.DataCollector(agenttype_reporters = self.property_type_reporter)
        # Split into two DataCollectors so each agent type can be flushed independently,
        # keeping peak memory to one type's data at a time instead of both simultaneously.
        # BET rows are restricted to the log-day cohort at collection time (not just at flush),
        # since day-1/day-3 stragglers overlapping the log day would otherwise be collected into
        # memory every step only to be discarded again on flush.
        self.state_datacollector = logger.CohortFilteredDataCollector(
            agenttype_reporters = self.state_type_reporter,
            filtered_agent_type = BET,
            cohort_ids_fn = lambda: self.bet_cohort_ids.get(self.log_day_index, ()),
        )

        # filtered_bet_state_reporter = {key: (lambda attr: (lambda a: getattr(a, attr) if getattr(a, "tracked", False) else None))(value) for key, value in self.bet_state_reporter.items()}
        # self.state_datacollector_bet = mesa.DataCollector(agent_reporters = filtered_bet_state_reporter)

        self.model_reporter, self.day_activity_reporter = logger.create_model_log_reporters(self)
        self.model_datacollector = mesa.DataCollector(model_reporters = self.model_reporter)

        # Separate log-day-only model log: counts every currently live BET agent (day-1
        # stragglers included), not just the log day's own cohort, but only while the log
        # day's own 24h window is running.
        self.log_day_end = self.log_day_start + 24 * 3600
        self.day_activity_datacollector = mesa.DataCollector(model_reporters = self.day_activity_reporter)
        self._day_activity_flushed = not self.enable_day_activity_logging

        ## Initialize reservation controller
        self.reservationrequestmessage = ReservationRequestMessage
        self.reservationresponsemessage = ReservationResponseMessage
        self.reservationconfirmationmessage = ReservationConfirmationMessage
        self.reservationrejectionmessage = ReservationRejectionMessage
        self.reservationmodelcontroller = ReservationModelController
        self.reservationcancellationmessage = ReservationCancellationMessage

        self.parkingreservationrequestmessage = ParkingReservationRequestMessage
        self.parkingreservationresponsemessage = ParkingReservationResponseMessage
        self.parkingreservationconfirmationmessage = ParkingReservationConfirmationMessage
        self.parkingreservationcancellationmessage = ParkingReservationCancellationMessage

        ## Create the agents
        print("Creating agents...")
        # The order of initialization is important: 1. CPO agents, 2. Parking agents, 3. BET agents
        self.initialize_cpo_agents(config, cpo_list, pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(config['timezone_simulation']).timestamp())
        if config.get('enable_parkings', False):
            self.initialize_parking_agents(config, parking_list, pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(config['timezone_simulation']).timestamp())
        else:
            self.parking_by_id = None
        self.initialize_bet_agents(config, bet_list, pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(config['timezone_simulation']).timestamp(), day_index=1)

        ## Log initial agent's states
        if self.timestep >= self.log_day_start:
            if self.enable_agent_logging:
                self.state_datacollector.collect(self)
            self.model_datacollector.collect(self)

        self.n_stuck_daily_driving_time = 0
        self.n_stuck_driving_time = 0
        self.n_stuck_soc = 0
        self.n_arrived = 0
        self.n_stuck_soc_distance_traveled_avg = 0.0
        self.n_stuck_time_driving_distance_traveled_avg = 0.0
        self.n_stuck_daily_time_driving_distance_traveled_avg = 0.0

        # HOS audit: stops whose credited break was longer than the time actually rested (see
        # BehaviorModelBase._credited_break_type). Kept for the whole run, not reset per day.
        self.n_break_credit_checks = 0
        self.n_break_credit_short = 0

        gc.collect()
        malloc_trim()

        print("Initialization finished")


    def _bet_sample_seed_for_day(self, day_offset):
        """Return the random_state to use for sampling bet_list on a given day (0-based offset
        from day 1), or None if bet_list_sample_seed is unset (fully random sampling every call)."""
        if self.bet_list_sample_seed is None:
            return None
        return int(self.bet_list_sample_seed) + int(self.seed_day_offset) * day_offset


    def initialize_parking_agents(self, config, parking_list, time_of_day):
        """Create parking lot agents from the given list, write their property log, and clean up memory."""
        # Fleet-wide parking settings, parsed and unit-converted once (agents/parking_agent/parking_config.py)
        self.parking_config = ParkingConfig.from_dict(config)
        PARKING.create_agents(self,
                              self.n_parking_lots,
                              config = self.config,
                              parking_config = self.parking_config,
                              # Parsing/np.array-wrapping deferred to PARKING.__init__ (one row at a time),
                              # same reasoning as BET's route_segments/origin_location above.
                              position = parking_list['location'].tolist(),
                              n_parking_spots = parking_list['n_parking_spots'].tolist(),
                              time_of_day = time_of_day,
                              )
        del parking_list
        parking_list = None
        gc.collect()
        malloc_trim()

        self.parking_by_id = {agent.unique_id: agent for agent in self.agents if isinstance(agent, PARKING)}
        if self.enable_parking_logging:
            self.property_datacollector_parking = mesa.DataCollector(agenttype_reporters = self.property_type_reporter)
            self.property_datacollector_parking.collect(self)
            self.parking_property_log = self.property_datacollector_parking.get_agenttype_vars_dataframe(PARKING)
            for col in self.parking_property_log:
                if self.parking_property_log[col].dtype == object:
                    self.parking_property_log[col] = self.parking_property_log[col].apply(serialize_cell)
            self.parking_property_log.to_parquet(utils.find_free_filename(self.config["parking_property_log"]), compression="zstd")
            del self.parking_property_log
            del self.property_datacollector_parking
            self.property_datacollector_parking = None
            self.parking_property_log = None

        gc.collect()
        malloc_trim()

        return

    def initialize_cpo_agents(self, config, cpo_list, time_of_day):
        """Create CPO agents from the given list, write their property log, and clean up memory."""
        # Fleet-wide CPO settings, parsed and unit-converted once (agents/cpo_agent/cpo_config.py)
        self.cpo_config = CPOConfig.from_dict(config)
        CPO.create_agents(self,
                        self.n_cpo,
                        self.space,
                        config = self.config,
                        cpo_config = self.cpo_config,
                        # Parsing/np.array-wrapping deferred to CPO.__init__ (one row at a time),
                        # same reasoning as BET's route_segments/origin_location above.
                        position = cpo_list['location'].tolist(),
                        site_power_max = cpo_list['site_power_max'].tolist(),
                        charging_power_max = cpo_list['charging_power_max'].tolist(),
                        eigenverbrauchskurve = cpo_list['eigenverbrauchskurve'].tolist(),
                        n_queue_spots = cpo_list['n_queue_spots'].tolist(),
                        n_parking_spots = cpo_list['n_parking_spots'].tolist(),
                        additional_services = cpo_list['additional_services'].tolist(),
                        time_of_day = time_of_day,
                        current_available_power_site = cpo_list['current_available_power_site'].tolist(),
                        waiting_time_approx = cpo_list['waiting_time_approx'].tolist(),
                        station_status = cpo_list['status'].tolist(),
                        station_charge_points = cpo_list['charge_points'].tolist(),
        )
        del cpo_list
        cpo_list = None
        gc.collect()
        malloc_trim()

        ## Dict to store the agents by unique_id (for internal charging operations)
        self.cpo_by_id = {agent.unique_id: agent for agent in self.agents if isinstance(agent, CPO)}
        if self.virtual_corridor is not None:
            self.virtual_station = VirtualStation.from_config(config, list(self.cpo_by_id.values()), model=self)
            # print(f"Virtual charging corridor enabled (after_exit={self.virtual_corridor.after_exit}, "
            #       f"before_entry={self.virtual_corridor.before_entry}, spacing {self.virtual_corridor.spacing_m / 1000:.0f} km, "
            #       f"window {self.virtual_corridor.max_driving_time_s / 3600:.2f} h, "
            #       f"price CCS/MCS/LPC {['%.3f' % p for p in self.virtual_station.charging_price]} EUR/kWh).")

        if self.enable_cpo_logging:
            # self.property_datacollector_cpo = mesa.DataCollector(agent_reporters = self.cpo_property_reporter)
            self.property_datacollector_cpo = mesa.DataCollector(agenttype_reporters = self.property_type_reporter)
            self.property_datacollector_cpo.collect(self)
            self.cpo_property_log = self.property_datacollector_cpo.get_agenttype_vars_dataframe(CPO)
            for col in self.cpo_property_log:
                if self.cpo_property_log[col].dtype == object:
                    self.cpo_property_log[col] = self.cpo_property_log[col].apply(serialize_cell)
            self.cpo_property_log.to_parquet(utils.find_free_filename(self.config["cpo_property_log"]), compression="zstd")
            del self.cpo_property_log
            del self.property_datacollector_cpo
            self.property_datacollector_cpo = None
            self.cpo_property_log = None

        gc.collect()
        malloc_trim()

        return

    def initialize_bet_agents(self, config, bet_list, time_of_day, day_index):
        """Create BET agents from the given list, write their property log, and clean up memory."""
        existing_bet_ids = set(self.bet_by_id.keys()) if hasattr(self, 'bet_by_id') else set()

        # Battery capacity, payload_max and consumption parametrization all depend on the truck's vehicle profile. vehicle_profile itself is assigned per agent_id in __init__/step
        battery_energy_lookup = {profile: vt.battery_energy_netto for profile, vt in self.vehicle_types.items()}
        payload_max_lookup = {profile: vt.payload_max for profile, vt in self.vehicle_types.items()}
        mass_empty_lookup = {profile: vt.mass_empty for profile, vt in self.vehicle_types.items()}
        consumption_zero_mass_lookup = {profile: vt.consumption_zero_mass for profile, vt in self.vehicle_types.items()}
        consumption_slope_mass_lookup = {profile: vt.consumption_slope_mass for profile, vt in self.vehicle_types.items()}
        consumption_urban_factor_lookup = {profile: vt.consumption_urban_factor for profile, vt in self.vehicle_types.items()}

        battery_energy = bet_list['vehicle_profile'].map(battery_energy_lookup).to_numpy(dtype=float)
        payload_max = bet_list['vehicle_profile'].map(payload_max_lookup).to_numpy(dtype=float)
        mass_empty = bet_list['vehicle_profile'].map(mass_empty_lookup).to_numpy(dtype=float)
        consumption_zero_mass = bet_list['vehicle_profile'].map(consumption_zero_mass_lookup).to_numpy(dtype=float)
        consumption_slope_mass = bet_list['vehicle_profile'].map(consumption_slope_mass_lookup).to_numpy(dtype=float)
        consumption_urban_factor = bet_list['vehicle_profile'].map(consumption_urban_factor_lookup).to_numpy(dtype=float)

        # bet_list['payload'] is sampled from a demand distribution in preprocessing without
        # any vehicle-specific cap, so cap it here against the runtime payload_max.
        payload = np.minimum(bet_list['payload'].to_numpy(dtype=float), payload_max)

        # Consumption parametrization (urban/highway kWh) depends on payload and vehicle profile
        consumption_highway = consumption_zero_mass + consumption_slope_mass * (payload + mass_empty)
        consumption_urban = consumption_highway * consumption_urban_factor
        consumption_parametrization = np.column_stack((consumption_urban, consumption_highway))
        consumption_highway_per_m = consumption_highway / 1000.0

        time_driving, total_day_driving_time, soc, time_global_spent_before_entry = calc_pre_route_stats(
            dist_before_entry=bet_list['distance_before_entry'].to_numpy(dtype=float),
            velocity=bet_list['velocity_avg'].to_numpy(dtype=float),
            battery_energy=battery_energy,
            consumption_per_m=consumption_highway_per_m,
            params=self.config,
        )

        # Add time offset to raw sampled time-of-day from the bet_list['start_time']
        start_time_raw = pd.to_datetime(bet_list['start_time'], format="%Y-%m-%d %H:%M:%S")
        base_date = start_time_raw.dt.normalize()
        time_of_day_seconds = (start_time_raw - base_date).dt.total_seconds().to_numpy()
        wrapped_seconds = np.mod(time_of_day_seconds + np.asarray(time_global_spent_before_entry), 24 * 3600)
        start_time_final = base_date + pd.to_timedelta(wrapped_seconds, unit='s')

        BET.create_agents(self,
                        self.n_bet,
                        self.space,
                        config = self.config,
                        bet_config = self.bet_config,
                        graphhopper_router = self.graphhopper_router,
                        vehicle_type = bet_list['vehicle_profile'].tolist(),
                        start_time = [t.tz_localize(config['timezone_simulation']).timestamp() for t in start_time_final],
                        distance_before_entry = bet_list['distance_before_entry'].tolist(),
                        distance_after_exit = bet_list['distance_after_exit'].tolist(),
                        velocity_avg = bet_list['velocity_avg'].tolist(),
                        bet_booking_logic = config['bet_booking_logic'],  #bet_list['behavior_intelligence'].tolist(), #config['truck_intelligence'],
                        bet_planning_logic = config['bet_planning_logic'],
                        reservation_policy = config['reservation_policy'],   #bet_list['reservation_policy'].tolist(),
                        charging_contract = config['charging_contract'],
                        bet_parking_lot_reservation = config['bet_parking_lot_reservation'],
                        charger_plugging_time = [config['charger_plugging_in_time'], config['charger_plugging_out_time']],
                        time_of_day = time_of_day, #[pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").timestamp() for _ in range(self.n_bet)],  # pd.to_datetime(bet_list['time_of_day'], format="%Y-%m-%d %H:%M:%S").tolist(),
                        origin_location = bet_list['origin_location'].tolist(),
                        destination_location = bet_list['destination_location'].tolist(),
                        route_segments = bet_list['route_segments'].tolist(),
                        distance_to_destination = bet_list['distance_to_destination'].tolist(),
                        total_day_driving_time = total_day_driving_time,
                        time_driving = time_driving,
                        payload = payload.tolist(),
                        consumption_parametrization = consumption_parametrization.tolist(),
                        soc = soc,
                        # For the entry-side virtual corridor (bet_agent._apply_pre_entry_corridor):
                        # the sampled local start time before the pre-entry shift, so the agent can
                        # re-derive its start time from the corridor's elapsed pre-entry time.
                        start_time_raw = start_time_raw.tolist(),
        )
        del bet_list
        bet_list = None
        gc.collect()
        malloc_trim()

        # Dict to store the agents by unique_id
        self.bet_by_id = {agent.unique_id: agent for agent in self.agents if isinstance(agent, BET)}

        # Tag which BET unique_ids belong to this day's cohort -> logging/filtering/early-stop can be based on an agent's own cohort
        self.bet_cohort_ids[day_index] = set(self.bet_by_id.keys()) - existing_bet_ids

        if day_index != self.log_day_index:
            return

        if self.enable_bet_logging:
            self.property_datacollector_bet = mesa.DataCollector(agenttype_reporters = self.property_type_reporter)
            # self.property_datacollector = mesa.DataCollector(agenttype_reporters = self.property_type_reporter)
            self.property_datacollector_bet.collect(self)
            self.bet_property_log = self.property_datacollector_bet.get_agenttype_vars_dataframe(BET)
            # Restrict to this call's own bet agent cohort:
            self.bet_property_log = self.bet_property_log[self.bet_property_log.index.get_level_values("AgentID").isin(self.bet_cohort_ids[day_index])]

            for col in self.bet_property_log:
                if self.bet_property_log[col].dtype == object:
                    self.bet_property_log[col] = self.bet_property_log[col].apply(serialize_cell)
            self.bet_property_log.to_parquet(utils.find_free_filename(self.config["bet_property_log"]), compression="zstd")
            del self.bet_property_log
            del self.property_datacollector_bet
            self.property_datacollector_bet = None
            self.bet_property_log = None
            
        gc.collect()
        malloc_trim()

        return

    def _update_storing_frequency(self):
        """(Re)compute the state-log flush interval (in steps) from the currently active agent counts,
        so storing gets less frequent as trucks leave the simulation. BET counts only the log-day
        cohort's still-active agents (the only ones state_datacollector logs, see
        CohortFilteredDataCollector); the largest logged agent type sets the pace."""
        n_bet_agents = len(self.bet_cohort_ids.get(self.log_day_index, set()) & self.bet_by_id.keys())
        n_cpo_agents = len(self.agents_by_type[CPO])
        n_parking_agents = len(self.agents_by_type[PARKING]) if self.config.get('enable_parkings', False) else 0
        n_logged_agents = max(
            n_bet_agents if self.enable_bet_logging else 0,
            n_cpo_agents if self.enable_cpo_logging else 0,
            n_parking_agents if self.enable_parking_logging else 0,
        )

        self.storing_frequency = math.ceil(self.data_storing_frequency / n_logged_agents) if n_logged_agents > 0 else 250

    def step(self, n_steps):
        """Execute one simulation timestep: planning, CPO/BET agent steps, data collection, and intermediate storing."""
        # If multiday simulation and a new day boundary is reached, reload bet_list.parquet and create the next day's BET cohort with start_time shifted to that day's date
        while (self.simulate_number_of_days and self.simulate_number_of_days > 1
               and self.next_bet_day_to_init < self.simulate_number_of_days
               and self.timestep >= self.next_bet_day_to_init * 24 * 3600):
            day_offset = self.next_bet_day_to_init
            day_index = day_offset + 1

            bet_list_reloaded = pd.read_parquet(self.config["bet_list"])
            # Reapply the fixed agent_id -> vehicle_profile assignment from __init__, so an agent that reappears in a later day's cohort still drives the same truck
            bet_list_reloaded['vehicle_profile'] = bet_list_reloaded['agent_id'].map(self.agent_vehicle_profile)

            # Reduce bet_list if necessary
            if self.n_bet < len(bet_list_reloaded):
                bet_list_reloaded = bet_list_reloaded.sample(n=self.n_bet, random_state=self._bet_sample_seed_for_day(day_offset)).reset_index(drop=True).copy()

            # Shift start_time to this day's date, keeping each agent's original time-of-day
            start_time_dt = pd.to_datetime(bet_list_reloaded['start_time'], format="%Y-%m-%d %H:%M:%S")
            time_of_day_component = start_time_dt - start_time_dt.dt.normalize()
            base_date = pd.to_datetime(self.config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").normalize()
            shifted_start_time = base_date + pd.Timedelta(days=day_offset) + time_of_day_component
            bet_list_reloaded['start_time'] = shifted_start_time.dt.strftime("%Y-%m-%d %H:%M:%S")

            self.initialize_bet_agents(self.config, bet_list_reloaded, pd.to_datetime(self.config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(self.config['timezone_simulation']).timestamp() + day_offset * 24 * 3600, day_index=day_index)
            self.next_bet_day_to_init += 1

        # Execute charge point planning for every BET if enabled, also do reservation functionality for every BET if enabled
        self.agents_by_type[BET].shuffle_do("charging_stop_planning_step")
        # Executes the step method for every agentset in self.agents
        self.agents_by_type[CPO].shuffle_do("step")
        self.agents_by_type[PARKING].shuffle_do("step")
        self.agents_by_type[BET].shuffle_do("step")

        # Do data storing
        def data_storing_inner(self):
            """Trigger intermediate or final data writes at configured step intervals."""
            ## Do intermediate data storing after specific amount of stored rows (steps)
            self._update_storing_frequency()
            if self.enable_agent_logging:
                self._steps_since_storing += 1
            if self._steps_since_storing >= self.storing_frequency:
                # print("Intermediate storing of logged data to file...")
                self.data_storing()
                # print("Continue simulation...")
            
            if self.steps % self.storing_frequency_model == 0:
                # print("Intermediate storing of logged model data to file...")
                self.data_storing_model()
                # print("Continue simulation...")

            ## Check if last step is done
            if self.steps == n_steps and self._steps_since_storing > 0:
                self.data_storing()

            if self.steps == n_steps and not self.steps % self.storing_frequency_model == 0:
                self.data_storing_model()

        # Only collect data from the start of the day of interest (log_day_index) onward. For single-day runs log_day_start is 0. CPO/parking get logged from here on until the end of simulation. BET rows are already restricted to the log-day cohort by state_datacollector itself (see CohortFilteredDataCollector).
        if self.timestep >= self.log_day_start:
            if self.enable_agent_logging:
                self.state_datacollector.collect(self)
            self.model_datacollector.collect(self)
            data_storing_inner(self)

        # Log-day-only, all-agent activity log only collects while inside the log day's 24h window, then flush once and stop once that window has passed
        if self.enable_day_activity_logging:
            if self.log_day_start <= self.timestep < self.log_day_end:
                self.day_activity_datacollector.collect(self)
                if self.steps % self.storing_frequency_model == 0:
                    self.data_storing_day_activity()
            elif not self._day_activity_flushed and self.timestep >= self.log_day_end:
                self.data_storing_day_activity()
                self._day_activity_flushed = True

        self.timestep += self.stepsize
        return
    

    def _login_charge_point(self, bet_agent, cpo_agent, cp_to_connect, charger_type: ChargerType) -> None:
        """Connect a BET agent to a charge point and update the CPO availability counters.

        Refused, leaving the charge point free, in the two cases where the BET is in no position
        to use it. Both are the same thing from the CPO's side -- handing a charger to a truck that
        is not waiting for one -- and both used to be written straight into the agent anyway:

          - It already holds another charge point. break_stats carries a single (station, cp) pair,
            so connecting a second one overwrote the first and orphaned it: that charge point stayed
            CPAvailability.occupied with no remaining path able to reach _logout_charge_point for it.
          - Its activity_goal is not charging-shaped, i.e. it is driving, parking or resting
            somewhere else. Connecting it regardless forced activity to prepare_charging while
            activity_goal stayed e.g. driving, and no branch of step_behavior_model dispatches that
            pair, so the truck idled for the rest of the run still holding the slot (measured in the
            15% run: 208 BETs, entered a median 41 min after they had left that station's queue).

        charger_type_connected is what identifies a held charge point: it is written only here and
        cleared only in _logout_charge_point/_logout_parking_lot, whereas break_stats' station/cp
        pair is shared with parking spots and so cannot answer the question on its own.

        Callers have already taken the id out of the queue by this point, so a refusal just leaves
        the charge point for the next BET rather than stranding anything.

        Returns whether the BET was connected, so callers that branch on it -- cpo_agent's
        login_adhoc_cp, and through it the open-plan behavior model -- can tell a refusal from a
        successful connection instead of reporting every attempt as charging.
        """
        if bet_agent.break_stats.charger_type_connected != ChargerType.none:
            held = (bet_agent.break_stats.station_id, bet_agent.break_stats.cp_id_connected)
            if held != (cpo_agent.unique_id, cp_to_connect):
                return False
        if bet_agent.activity_goal in (BETActivityGoal.driving, BETActivityGoal.parking,
                                       BETActivityGoal.resting, BETActivityGoal.idle):
            return False

        bet_agent.login_cp = True
        bet_agent.break_stats.station_id = cpo_agent.unique_id
        bet_agent.break_stats.cp_id_connected = cp_to_connect

        if charger_type == ChargerType.ccs: # == 'ccs':
            bet_agent.break_stats.charger_type_connected = ChargerType.ccs
            cpo_agent.n_cp_available[int(ChargerType.ccs.value)] -= 1
        elif charger_type == ChargerType.mcs: # == 'mcs':
            bet_agent.break_stats.charger_type_connected = ChargerType.mcs
            cpo_agent.n_cp_available[int(ChargerType.mcs.value)] -= 1
        elif charger_type == ChargerType.lpc: # == 'lpc':
            bet_agent.break_stats.charger_type_connected = ChargerType.lpc
            cpo_agent.n_cp_available[int(ChargerType.lpc.value)] -= 1
        # Set on every path, not per charger type: an LPC connection used to leave activity at
        # whatever the BET arrived in (driving_to_station, queueing, ...), which is not a state any
        # of the charging branches of step_behavior_model picks up. With the goal check above, the
        # only goals that reach this point are onroute_break and overnight_break -- exactly the two
        # the dispatch handles -- so every connection made here lands in a dispatchable state.
        if bet_agent.activity_goal == BETActivityGoal.overnight_break:
            bet_agent.activity = BETActivity.prepare_charging_overnight
        else:
            bet_agent.activity = BETActivity.prepare_charging

        bet_agent.hos_state.start_charging()
        cp = cpo_agent.charge_points[cp_to_connect]
        cp.power_avg = 0.0
        cp.availability = CPAvailability.occupied
        cp.bet_unique_id = bet_agent.unique_id
        cp.time_charging = 0.0
        cp.occupied_since = cpo_agent.time_of_day

        return True


    def _logout_charge_point(self, bet_agent, cpo_agent_id, cp_connected) -> None:
        """Disconnect a BET agent from a charge point and restore CPO availability counters."""
        cpo_agent = self.cpo_by_id.get(cpo_agent_id)
        bet_agent.break_stats.station_id = -1
        bet_agent.break_stats.cp_id_connected = -1
        bet_agent.break_stats.charger_type_connected = ChargerType.none
        cp = cpo_agent.charge_points[cp_connected]
        cp.power_avg = 0.0
        cp.availability = CPAvailability.free
        cp.bet_unique_id = -1
        cp.time_charging = 0.0
        cp.occupied_since = -1.0
        if cp.charger_type == ChargerType.ccs:
            cpo_agent.n_cp_available[int(ChargerType.ccs.value)] += 1
        elif cp.charger_type == ChargerType.mcs:
            cpo_agent.n_cp_available[int(ChargerType.mcs.value)] += 1
        elif cp.charger_type == ChargerType.lpc:
            cpo_agent.n_cp_available[int(ChargerType.lpc.value)] += 1

        return


    def _turn_off_charge_point(self, bet_agent, cpo_agent_id, cp_connected) -> None:
        """Reset charge point power state without releasing the slot (e.g. after CV-phase ends)."""
        cpo_agent = self.cpo_by_id.get(cpo_agent_id)
        bet_agent.turnoff_cp = False
        bet_agent.hos_state.time_charging = 0.0
        bet_agent.charging_power = 0.0
        cp = cpo_agent.charge_points[cp_connected]
        cp.power_avg = 0.0
        cp.time_charging = 0.0
        return
    

    def _login_cpo_queue(self, bet_agent, cpo_agent, charger_type: ChargerType) -> None:
        """Add a BET agent to the CPO queue for the given charger type.

        Idempotent per (agent, queue): a BET occupies one queue slot, and two paths can both try
        to enqueue it for the same stop -- register_reserved_cp's missed-window branch, then
        bet_agent.queueing()'s give-up on the same (still uncancelled) reservation one tick later.
        Appending twice put the same id in queue_spots_* twice (observed: every id duplicated in a
        60-entry LPC queue), which double-counts it in cpo_agent.calc_waiting_time_approximation
        and leaves n_queueing unable to return to 0 via _logout_cpo_queue.
        """
        queues = (cpo_agent.queue_spots_ccs, cpo_agent.queue_spots_mcs, cpo_agent.queue_spots_lpc)
        queue = None
        if charger_type == ChargerType.ccs:
            queue = cpo_agent.queue_spots_ccs
        elif charger_type == ChargerType.mcs:
            queue = cpo_agent.queue_spots_mcs
        elif charger_type == ChargerType.lpc:
            queue = cpo_agent.queue_spots_lpc

        # Idempotent across the whole station, not just this one deque. A BET waiting here for a
        # different charger type is the same single queueing vehicle, so a change of type has to
        # move it rather than register it a second time: leaving the earlier entry in place is how
        # a BET ended up in several of this station's queues at once (measured in the 15% run:
        # 9004 BETs in more than one queue, up to seven), each of which assign_queue would later
        # serve independently.
        already_queued = any(bet_agent.unique_id in q for q in queues)
        for other in queues:
            if other is not queue:
                while bet_agent.unique_id in other:
                    other.remove(bet_agent.unique_id)

        bet_agent.hos_state.time_queueing = 0.0
        bet_agent.login_queue = True
        bet_agent.queue_replan_done = False
        if queue is not None and bet_agent.unique_id not in queue:
            queue.append(bet_agent.unique_id)
        if not already_queued:
            cpo_agent.n_queueing += 1
        # The activity has to be set on every path, not just for the two break-shaped goals: a
        # pure charging stop (StopType.charging_only / BreakType.no_break) carries
        # BETActivityGoal.charging, and leaving the activity untouched for it meant the agent
        # stayed in whatever state it arrived in -- driving_to_station -- which re-runs
        # drive_to_station()/register_reserved_cp() on every tick instead of waiting in the queue.
        if bet_agent.activity_goal == BETActivityGoal.overnight_break:
            bet_agent.activity = BETActivity.queueing_overnight
        else:
            bet_agent.activity = BETActivity.queueing
        return
    
    def _logout_cpo_queue(self, bet_agent, cpo_agent, charger_type: ChargerType) -> None:
        """Remove a BET agent from the CPO queue and decrement the queue counter.

        The removal from queue_spots_* belongs here and not only in cpo_agent.assign_queue.
        assign_queue is the path where the CPO *serves* a queued BET, so leaving the removal to it
        alone meant a BET that walked away from a queue stayed registered at the station it had
        abandoned -- and the one-shot re-decision in _replan_from_queue is exactly that walk-away.
        assign_queue then popped the stale id minutes later and handed a charge point to a truck
        already driving elsewhere, which held the slot for the rest of the run (measured in the 15%
        run: 2625 of 5716 charge points, and 208 BETs left in an activity/activity_goal pair that
        step_behavior_model cannot dispatch).

        All three deques are swept rather than the one matching `charger_type`: the caller passes
        the type from its current plan, which is not necessarily the type the BET was enqueued
        under, and a leftover entry in the other queue is the whole failure being fixed here.

        n_queueing is decremented unconditionally, mirroring the single increment in
        _login_cpo_queue. assign_queue's ad-hoc branch popleft()s the id before calling this, so
        making the decrement conditional on the id still being in a deque would skip it there.
        """
        bet_id = bet_agent.unique_id
        for queue in (cpo_agent.queue_spots_ccs, cpo_agent.queue_spots_mcs, cpo_agent.queue_spots_lpc):
            while bet_id in queue:
                queue.remove(bet_id)
        cpo_agent.n_queueing -= 1
        return

    def _login_reserved_queue(self, bet_agent, cpo_agent, charger_type: ChargerType, charger_idx: int) -> None:
        """Add a BET agent to the CPO reserved queue for its designated charge point.

        n_queueing is only incremented when the entry is genuinely new, mirroring the guard in
        _logout_reserved_queue: cpo_reserved_queue is a set, so re-registering the same
        (agent, cp) pair added nothing to it while still counting another queueing vehicle
        (observed: n_queueing = 19056 at a station holding 47 real entries).
        """
        key = (int(bet_agent.unique_id), int(charger_idx))
        newly_queued = key not in cpo_agent.cpo_reserved_queue

        bet_agent.hos_state.time_queueing = 0.0
        bet_agent.login_queue = True
        bet_agent.queue_replan_done = False
        cpo_agent.cpo_reserved_queue.add(key)
        if newly_queued:
            cpo_agent.n_queueing += 1
        # Every break type has to land in a queueing activity, not just the break-shaped ones. A
        # reserved pure charging stop (StopType.charging_only / BreakType.no_break) matched neither branch, so the agent
        # kept the activity it arrived with -- driving_to_station -- and step_behavior_model then
        # re-ran drive_to_station() -> register_reserved_cp() -> here on every tick until its
        # window opened. Measured on a 2000-BET run: 69321 agent-steps (578 agent-hours) spent
        # spinning in driving_to_station, all of them BreakType.no_break, up to 2.3 h per stop,
        # during which the truck neither rests nor accumulates queueing time.
        if bet_agent.planned_charging_stop.break_type == BreakType.full_rest:   # End-of-day stop / overnight stop
            bet_agent.activity = BETActivity.queueing_overnight
        else:
            bet_agent.activity = BETActivity.queueing
        return
    
    def _logout_reserved_queue(self, cpo_agent, bet_id, cp_id) -> None:
        """Remove a BET agent from the CPO reserved queue and decrement the queue counter.

        The reserved-queue entry can already be gone by the time this is called: the CPO's
        own assign_reserved_bet() may have removed it in an earlier tick (fulfilling the
        reservation) before the BET's stale planned_charging_stop triggers a give-up here.
        Only decrement the counter if the entry was actually still present.
        """
        key = (int(bet_id), int(cp_id))
        if key in cpo_agent.cpo_reserved_queue:
            cpo_agent.cpo_reserved_queue.remove(key)
            cpo_agent.n_queueing -= 1
        return
    
    def _free_parking_spot_for(self, station_id, bet_agent, duration=None, preferred=None):
        """A parking spot at `station_id` this truck may take now for `duration`, or None.

        Reservation-aware (parking_lot_logic.free_spot_for): with a parking schedule the spot must
        be reservation-free for the whole stay, or be the truck's own booking (`preferred`).
        """
        lot = self.cpo_by_id.get(station_id) if self.cpo_by_id is not None else None
        if lot is None and self.parking_by_id is not None:
            lot = self.parking_by_id.get(station_id)
        if lot is None:
            return None
        return parking_lot_logic.free_spot_for(lot, bet_agent, duration=duration, preferred=preferred)

    def _login_parking_lot(self, parking_agent, bet_id, spot_idx) -> None:
        """Occupy a parking spot and update the agent's counters.

        Refused, leaving the spot free, when the BET is in no position to take it. The parking
        counterpart of _login_charge_point's precondition, and refused for the same reason: an
        assignment written straight into the agent moves a truck that is somewhere else entirely,
        since this overwrites break_stats and sets BETActivity.parking unconditionally.

          - The BET has left the model. The spot used to be filled with its id regardless (only the
            agent-side updates were guarded), so it stayed occupied with nothing able to release it.
          - It is still plugged into a charge point. break_stats holds one (station, spot) pair, so
            taking a parking spot orphans the charge point exactly as a second charger connection
            would. The legitimate path, _do_parking_after_charging_step, calls _logout_charge_point
            first and so passes this check.
          - It already holds a parking spot, here or elsewhere.

        Returns whether the BET was parked.
        """
        bet_agent = self.bet_by_id.get(int(bet_id))
        if bet_agent is None:
            return False
        if bet_agent.break_stats.charger_type_connected != ChargerType.none:
            return False
        if bet_agent.activity == BETActivity.parking or bet_id in parking_agent.parking_spots:
            return False

        parking_agent.parking_spots[spot_idx] = bet_id
        parking_agent.parking_spots_available -= 1
        parking_agent.n_parking += 1
        bet_agent.activity = BETActivity.parking
        bet_agent.hos_state.start_parking()
        bet_agent.break_stats.station_id = parking_agent.unique_id
        bet_agent.break_stats.cp_id_connected = spot_idx
        return True

    def _logout_parking_lot(self, parking_agent, bet_agent) -> None:
        """Release a BET's parking spot and update the agent's counters."""
        bet_agent.reparked_after_charging = False
        used_spot = next(
            (i for i, v in enumerate(parking_agent.parking_spots) if v == bet_agent.unique_id), None
        )
        if used_spot is not None:
            parking_agent.parking_spots[used_spot] = None
            parking_agent.parking_spots_available += 1
            parking_agent.n_parking -= 1
            bet_agent.hos_state.time_parking = 0.0
            bet_agent.break_stats.station_id = -1
            bet_agent.break_stats.cp_id_connected = -1
            bet_agent.break_stats.charger_type_connected = ChargerType.none
        return

    def _login_parking_lot_queue(self, parking_agent, bet_agent) -> None:
        """Add a BET to the parking lot's arrival queue.

        Idempotent, like _login_cpo_queue: several paths can enqueue the same BET for the same stop
        (request_parking_lot_spot on arrival, then continue_no_parking_available's accept-the-wait
        branch), and appending twice put the id in queue_spots_parking twice -- double-counted in
        the lot's waiting-time estimate and impossible to bring back to zero via one logout.
        """
        already_queued = bet_agent.unique_id in parking_agent.queue_spots_parking
        if not already_queued:
            parking_agent.queue_spots_parking.append(bet_agent.unique_id)
            parking_agent.n_queueing_parking += 1
        if bet_agent.planned_charging_stop.stop_type != BreakType.full_rest: # Onroute stop
            bet_agent.activity = BETActivity.queueing
        else:
            bet_agent.activity = BETActivity.queueing_overnight
        bet_agent.login_queue = True
        bet_agent.queue_replan_done = False
        bet_agent.hos_state.time_queueing = 0.0
        return

    def _logout_parking_lot_queue(self, parking_agent, bet_agent) -> None:
        """Remove a BET from the parking lot's arrival queue.

        Parking-side counterpart of _logout_cpo_queue, and it had the same two faults. The id was
        never taken out of queue_spots_parking -- only assign_spots' popleft() did that, i.e. only
        when the lot actually served the BET -- so a truck that walked away from the queue (the
        one-shot re-decision in _replan_from_queue) stayed registered and was later assigned a spot
        it never drove to, arriving as BETActivity.parking from wherever it really was. And
        assign_spots did not call this at all, so n_queueing_parking was incremented on every
        enqueue and decremented only on the walk-away path: measured on run 104, the counter read 26
        across the network while the deques held 0 entries.
        """
        bet_id = bet_agent.unique_id
        queue = parking_agent.queue_spots_parking
        while bet_id in queue:
            queue.remove(bet_id)
        # Unconditional, matching the single increment in _login_parking_lot_queue: assign_spots
        # popleft()s the id before calling this, so gating on `was_queued` would skip the decrement
        # on exactly the path that serves a BET.
        parking_agent.n_queueing_parking -= 1
        return

    def _login_parking_lot_reserved_queue(self, parking_agent, bet_agent, spot_id) -> None:
        """Add a BET with a confirmed reservation to the reserved waiting queue."""
        parking_agent.parking_reserved_queue.add((int(bet_agent.unique_id), int(spot_id)))
        parking_agent.n_queueing_parking += 1
        if bet_agent.planned_charging_stop.stop_type != BreakType.full_rest: # Onroute stop
            bet_agent.activity = BETActivity.queueing
        else:
            bet_agent.activity = BETActivity.queueing_overnight
        return

    def _logout_parking_lot_reserved_queue(self, parking_agent, bet_id, spot_id) -> None:
        """Remove a BET from the reserved waiting queue (called on spot assignment)."""
        parking_agent.n_queueing_parking -= 1
        parking_agent.parking_reserved_queue.discard((int(bet_id), int(spot_id)))
        return

    def _check_parking_lot_availability(self, parking_agent_id) -> bool:
        """Return True if the standalone parking lot has at least one free spot."""
        parking_agent = self.parking_by_id.get(parking_agent_id)
        if parking_agent is None:
            parking_agent = self.cpo_by_id.get(parking_agent_id)
        return parking_agent is not None and parking_agent.parking_spots_available > 0


    def _log_day_cohort_finished(self) -> bool:
        """Return True once the log-day BET cohort has fully started and none of it remains active."""
        if not self.simulate_number_of_days or self.simulate_number_of_days <= 1:
            return False
        # Wait until the log day's own 24h window has fully elapsed, so its whole cohort has
        # had a chance to be created and start driving, before treating an empty cohort as "done".
        if self.timestep < self.log_day_index * 24 * 3600:
            return False
        log_day_bet_ids = self.bet_cohort_ids.get(self.log_day_index)
        if not log_day_bet_ids:
            return False
        return log_day_bet_ids.isdisjoint(self.bet_by_id.keys())

    def data_storing(self):
        """Flush collected agent state data to parquet files and reset the state datacollector."""
        if self.enable_agent_logging:
            # BET rows are already restricted to the log-day cohort at collection time by
            # state_datacollector (CohortFilteredDataCollector), so no post-hoc filtering needed here.
            if self.enable_bet_logging:
                self._data_storing_bet()
            if self.enable_cpo_logging:
                self._data_storing_cpo()
            if self.enable_parking_logging:
                self._data_storing_parking()

            del self.state_datacollector
            self.state_datacollector = None
            self._steps_since_storing = 0

            if self.steps is not self.max_steps:
                self.state_datacollector = logger.CohortFilteredDataCollector(
                    agenttype_reporters = self.state_type_reporter,
                    filtered_agent_type = BET,
                    cohort_ids_fn = lambda: self.bet_cohort_ids.get(self.log_day_index, ()),
                )

            # gc.collect()

        return

    def _data_storing_bet(self) -> None:
        self.bet_state_log = self.state_datacollector.get_agenttype_vars_dataframe(BET)
        for col in self.bet_state_log.columns:
            if self.bet_state_log[col].dtype == object:
                self.bet_state_log[col] = self.bet_state_log[col].apply(serialize_cell)
        self.bet_state_log.to_parquet(utils.find_free_filename(self.config["bet_state_log"]), compression="zstd")
        del self.bet_state_log

    def _data_storing_cpo(self) -> None:
        self.cpo_state_log = self.state_datacollector.get_agenttype_vars_dataframe(CPO)
        for col in self.cpo_state_log.columns:
            if self.cpo_state_log[col].dtype == object:
                self.cpo_state_log[col] = self.cpo_state_log[col].apply(serialize_cell)
        self.cpo_state_log.to_parquet(utils.find_free_filename(self.config["cpo_state_log"]), compression="zstd")
        del self.cpo_state_log

    def _data_storing_parking(self) -> None:
        self.parking_state_log = self.state_datacollector.get_agenttype_vars_dataframe(PARKING)
        for col in self.parking_state_log.columns:
            if self.parking_state_log[col].dtype == object:
                self.parking_state_log[col] = self.parking_state_log[col].apply(serialize_cell)
        self.parking_state_log.to_parquet(utils.find_free_filename(self.config["parking_state_log"]), compression="zstd")
        del self.parking_state_log

        
    def data_storing_model(self):
        """Flush collected model-level variables to a parquet file and reset the model datacollector."""
        # self.model_log = self.state_datacollector.get_agenttype_vars_dataframe(CPO)
        self.model_log = self.model_datacollector.get_model_vars_dataframe()
        # self.model_log.to_csv(utils.find_free_filename(config["model_log"]), index=False)
        self.model_log.to_parquet(utils.find_free_filename(self.config["model_log"]), compression="zstd")
        del self.model_log
        del self.model_datacollector
        gc.collect()

        if self.steps is not self.max_steps:
            self.model_datacollector = mesa.DataCollector(model_reporters = self.model_reporter)

        return


    def data_storing_day_activity(self):
        """Flush the log-day (all-agent) BET activity log to parquet and reset the datacollector."""
        day_activity_log = self.day_activity_datacollector.get_model_vars_dataframe()
        day_activity_log.to_parquet(utils.find_free_filename(self.config["day_activity_log"]), compression="zstd")
        del day_activity_log
        gc.collect()

        if not self._day_activity_flushed:
            self.day_activity_datacollector = mesa.DataCollector(model_reporters = self.day_activity_reporter)

        return


    def _compute_bet_activity(self, accumulator_attr, id_filter=None):
        """Shared per-activity BET agent counter. If id_filter is None, counts every live BET
        agent; otherwise restricts the count to unique_ids present in id_filter."""
        # Cache the static index metadata once instead of rebuilding it from the BETActivity
        # enum on every tick (this reporter runs unconditionally every step). The required
        # O(n_bet) scan below stays as-is: it produces a live snapshot needed for the
        # accumulated postprocessing log and can't be avoided without incrementally tracking
        # every agent.activity assignment across the codebase.
        if not hasattr(self, "_bet_activity_index"):
            activities = list(BETActivity)
            self._bet_activity_index = {act: i for i, act in enumerate(activities)}
            self._bet_activity_arrived_depot_idx = self._bet_activity_index[BETActivity.arrived_depot]
            self._bet_activity_arrived_destination_idx = self._bet_activity_index[BETActivity.arrived_destination]
            self._bet_activity_stuck_idx = self._bet_activity_index[BETActivity.stuck]

        if not hasattr(self, accumulator_attr):
            setattr(self, accumulator_attr, [0] * len(self._bet_activity_index))

        activity_to_idx = self._bet_activity_index
        arrived_depot_idx = self._bet_activity_arrived_depot_idx
        arrived_destination_idx = self._bet_activity_arrived_destination_idx
        stuck_idx = self._bet_activity_stuck_idx
        counts = [0] * len(activity_to_idx)

        for agent in self.agents_by_type[BET]:
            if id_filter is not None and agent.unique_id not in id_filter:
                continue
            idx = activity_to_idx.get(agent.activity, None)
            if idx is not None:
                counts[idx] += 1

        # Accumulate stuck and arrived_depot
        accumulated = getattr(self, accumulator_attr)
        accumulated[arrived_depot_idx] += counts[arrived_depot_idx]
        accumulated[arrived_destination_idx] += counts[arrived_destination_idx]
        accumulated[stuck_idx] += counts[stuck_idx]

        # For other activities, just use current counts
        for i in range(len(activity_to_idx)):
            if i != arrived_depot_idx and i != stuck_idx and i != arrived_destination_idx:
                accumulated[i] = counts[i]

        return accumulated

    def compute_bet_activity(self):
        """Return accumulated per-activity BET agent counts for model-level logging, restricted
        to the log-day cohort: other BET agents may still be alive (day-1 stragglers, or a later
        day's cohort once it spawns) and shouldn't be mixed into this day's profile."""
        log_day_bet_ids = self.bet_cohort_ids.get(self.log_day_index, set())
        return self._compute_bet_activity("_bet_activity_accumulated", id_filter=log_day_bet_ids)

    def compute_bet_activity_all(self):
        """Return accumulated per-activity counts across every currently live BET agent,
        regardless of cohort (day-1 stragglers included), for the log-day-only activity log."""
        return self._compute_bet_activity("_bet_activity_accumulated_all", id_filter=None)


    def run_model(self, n_steps):
        """Run the model for the given number of steps with a progress bar."""
        for step in tqdm(range(n_steps), desc="Running model..."):
            self.step(n_steps)
            # Check only every 1000 steps to keep the cohort membership check cheap.
            if step % 1000 == 0 and self._log_day_cohort_finished():
                print(f"All BET agents from log day {self.log_day_index} have left the simulation at timestep {self.timestep}. Stopping early.")
                self.data_storing()
                self.data_storing_model()
                break

        print("Simulation finished.")
        print(f"Total stuck by driving time: {self.n_stuck_driving_time}, average distance traveled in simulation area until stuck: {self.n_stuck_time_driving_distance_traveled_avg/1000:.2f} km")
        print(f"Total stuck by daily driving time: {self.n_stuck_daily_driving_time}, average distance traveled in simulation area until stuck: {self.n_stuck_daily_time_driving_distance_traveled_avg/1000:.2f} km")
        print(f"Total stuck by SOC: {self.n_stuck_soc}, average distance traveled in simulation area until stuck: {self.n_stuck_soc_distance_traveled_avg/1000:.2f} km")
        print(f"Total arrived at destination: {self.n_arrived}")
        if self.n_break_credit_checks:
            print(f"HOS break credit audit: {self.n_break_credit_short} of {self.n_break_credit_checks} "
                  f"credited breaks were longer than the time actually rested "
                  f"({self.n_break_credit_short / self.n_break_credit_checks:.2%}); credited as planned")

        return

    def run_model_profiling(self, n_steps):
        """Run the model with periodic cProfile snapshots to identify performance bottlenecks."""
        # Function for debugging and find slowest bottlenecks in the code
        profile_every = 50  # Profile every 50 steps
        top_n = 30          # Show top 30 slowest functions

        project_root = os.getcwd()
        project_files = []
        for root, dirs, files in os.walk(project_root):
            for f in files:
                if f.endswith(".py"):
                    project_files.append(os.path.join(root, f))

        for step in tqdm(range(n_steps), desc="Running model..."):
            if step % profile_every == 0:
                profiler = cProfile.Profile()
                profiler.enable()
                self.step(n_steps)
                profiler.disable()

                print(f"\n=== Profiler results at step {step} (project functions only, top {top_n} by cumulative time) ===")
                stats = pstats.Stats(profiler)
                # Filter to functions defined in project files using their full paths, then sort
                # by cumulative time, BEFORE stripping dirs for display. strip_dirs() rewrites
                # filenames to bare basenames in place, so filtering after it would compare
                # basenames against full project-file paths and match nothing.
                project_items = [
                    (func, entry) for func, entry in stats.stats.items()
                    if any(os.path.abspath(func[0]).startswith(os.path.abspath(f)) for f in project_files)
                ]
                project_items.sort(key=lambda item: item[1][3], reverse=True)  # entry[3] == cumulative time
                for (filename, lineno, funcname), (cc, nc, tt, ct, callers) in project_items[:top_n]:
                    print(f"{os.path.basename(filename)}:{lineno}({funcname}) | cumulative time: {ct:.6f}s, total time: {tt:.6f}s, calls: {nc}")
                print("="*50)
            else:
                self.step(n_steps)
        return
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Agent Based Simulation', description="Agent Based Simulation of the BET charging market in a specified area.")
    parser.add_argument("--config", required=True, help="Path to the main configuration file (YAML) containing the general parameters for the simulation, such as the number of agents, simulation duration, data logging frequency, etc.")
    # parser.add_argument("--vehicle_profile", required=True, nargs="+", choices=["man_etgx", "daimler_eactros", "volvo_fhelectric", "scania_45r"], help="One or more truck profiles to use.")
    # parser.add_argument("--battery_profile", required=True, nargs="+", choices=["battery_standard"], help="One or more battery models to use for the BET agents.")
    args = parser.parse_args()

    with open(args.config, 'r') as file:
        config = yaml.safe_load(file)
    # with open(config["truck_params"], 'r') as truck_file:
    #     truck_params = yaml.safe_load(truck_file)
    # model_seed (optional): fixes the agent activation order (shuffle_do) and every model.random
    # draw, making a run reproducible. Unset = a fresh seed per run, as before.
    model = Charging_Market(config, seed=config.get('model_seed'))
    steps = int(config["simulate_number_of_days"] * 24 * 3600 / config["dt"])

    Charging_Market.run_model(model, steps)
    # Charging_Market.run_model_profiling(model, steps)