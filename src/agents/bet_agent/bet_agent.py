import array
import numpy as np
import pandas as pd
import sys
import os
from mesa.agent import Agent

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import _parse_value
from utils.enums import ChargerType, StationType, BreakStatus
from utils.dataclasses import PlannedChargingStop, HOSState, BreakStats, BETBehavior
from utils.enums import BETActivity, BETActivityGoal, ChargingContract, BETReservationPolicy

from utils.virtual_corridor import plan_pre_entry_state

from models.battery.battery_model import BatteryModelBase
from models.vehicle.vehicle_model_set import VehicleModelSet
from agents.bet_agent.bet_config import BETConfig
from agents.bet_agent.plan_supervisor import PlanSupervisor
from agents.bet_agent.behavior_model.behavior_model_base import BehaviorModelBase
from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
from agents.bet_agent.reservation_model.bet_reservation_base import BETReservationBase

# The pluggable modules of a BET are looked up by name in the registry of their base class:
#   bet_planning_logic  -> BETPlanningBase      (agents/bet_agent/planning_model/planning_strategies)
#   bet_behavior_model  -> BehaviorModelBase    (agents/bet_agent/behavior_model)
#   bet_booking_logic   -> BETReservationBase   (agents/bet_agent/reservation_model)
#   bet_vehicle_model   -> VehicleModelSet      (models/vehicle)
#   battery_model       -> BatteryModelBase     (models/battery)
# To add a variant, put a subclass with a `name` into the folder (see utils/registry.py).


class BET(Agent):
    def __init__(self, model, space, config, bet_config: BETConfig, graphhopper_router, vehicle_type, start_time, distance_before_entry, distance_after_exit, velocity_avg, bet_booking_logic, bet_planning_logic, reservation_policy, charging_contract, bet_parking_lot_reservation, charger_plugging_time, time_of_day, origin_location, destination_location, route_segments, distance_to_destination, total_day_driving_time, time_driving, payload, consumption_parametrization, soc,
                 start_time_raw=None):
        super().__init__(model)
        self.space = space
        # Fleet-wide settings, parsed once in main.py (BETConfig.from_dict) and shared by every BET.
        # The raw dict is kept for the few readers outside this class that still index it directly
        # (utils.virtual_corridor, the reservation controller).
        self.config = config
        cfg = bet_config
        self.cfg = cfg
        # Create the vehicle instance based on the vehicle type
        self.vehicle_class = self.model.vehicle_types[vehicle_type]
        self.dt = cfg.dt

        self.login_cp = False
        self.turnoff_cp = False
        self.login_queue = False
        # Reset with login_queue on every queue entry: the re-decision in queueing() is
        # once per queue episode, not once per tour.
        self.queue_replan_done = False
        self.pausing_split_done = False
        # Set by continue_no_cp_available/continue_no_parking_available right before calling
        # drive_from_station() to redirect toward a different station without ever having
        # stopped anywhere -- see drive_from_station's docstring for why this is needed.
        self.skip_plan_reset_on_detour_return = False
        self.enable_parkings = cfg.enable_parkings
        self.delay_factor = None
        self.calculate_detour = cfg.calculate_detour
        self.station_detour_time_max = cfg.station_detour_time_max

        # Value of time for the truck (e.g., labor cost)
        self.value_of_time_truck_eur_per_s = cfg.value_of_time_truck_eur_per_s

        # SOC threshold after which the next charging stop should be planned on route 
        self.soc_planning = cfg.soc_planning
        # Reservation related parameters (all times in [s]; derivations and fallbacks in BETConfig)
        self.reservation_start_buffer = cfg.reservation_start_buffer
        self.reservation_duration_buffer = cfg.reservation_duration_buffer
        self.max_reservable_candidates = cfg.max_reservable_candidates
        self.max_free_blocks_to_check_per_cp = cfg.max_free_blocks_to_check_per_cp
        self.reservation_yield_timer = cfg.reservation_yield_timer
        # Flexibility of start time at the beginning of the simulation [s]
        self.start_time_flexibility = cfg.start_time_flexibility
        # Time threshold before the start time, at which the BET starts with planning the charging stop
        self.planning_time_before_start_threshold = cfg.planning_time_before_start_threshold
        # Allow charging planning or reservation during disposition/waiting times
        self.bet_charging_planning_during_disposition = cfg.bet_charging_planning_during_disposition
        # Set if on-route charging allows using overnight chargers when there are large queues at the HP-chargers
        self.allow_low_power_chargers = cfg.allow_low_power_chargers
        self.allow_hpc_overnight_chargers_bet = cfg.allow_hpc_overnight_chargers_bet

        # Allow BETs to move away from the CP after charging and rest at the parking slots of this CPO, if their pausing goal is not yet fulfilled after charging and they fulfill certain conditions (e.g., enough remaining time until pausing goal, parking slots available at the CPO). Under an active reservation system, the unused remainder of the reservation is cancelled when reparking.
        self.allow_reparking_after_charging = cfg.allow_reparking_after_charging
        # Per charger type [CCS, MCS, LPC]; only consulted when allow_reparking_after_charging is on.
        self.reparking_allowed_charger_types = cfg.reparking_allowed_charger_types
        self.remaining_rest_time_threshold_reparking = cfg.remaining_rest_time_threshold_reparking
        self.reparked_after_charging = False  # True while the BET rests at a parking spot it moved to after charging (see parking())

        # Enable charging at the destination/depot
        self.destination_charging_enabled = cfg.destination_charging_enabled
        # Enable extended stops, which allow the BET to extend its break duration to reach the soc_goal at charging stops, 
        self.enable_extended_stops = cfg.enable_extended_stops

        # Time discretization for advanced vehicle model [s] with acceleration calculation
        self.vehicle_model_simulation_stepsize = cfg.vehicle_model_simulation_stepsize
        self.battery_model_substeps = cfg.battery_model_substeps

        # Hours of Service regulation [s]
        self.driving_time_max_day = cfg.driving_time_max_day
        self.driving_time_max_without_break = cfg.driving_time_max_without_break
        self.pausing_time_full = cfg.pausing_time_full
        self.pausing_time_split_first = cfg.pausing_time_split_first
        self.pausing_time_split_second = cfg.pausing_time_split_second
        self.overnight_time_break_min = cfg.overnight_time_break_min

        # Create the battery instance based on the battery properties
        battery_class = f"{self.vehicle_class.battery_cell_type}_{self.vehicle_class.vehicle_voltage}V_{self.vehicle_class.battery_energy_netto}kWh"
        self.battery_class = self.model.battery_types[battery_class]

        if cfg.battery_model is not None:
            self.battery_model = BatteryModelBase.registry.get(cfg.battery_model)(self)


        '''Properties'''
        # Round to nearest dt seconds
        self.start_time = (start_time // self.dt) * self.dt
        # The start the tour is scheduled for. start_time itself may be moved within
        # start_time_flexibility to meet a reserved window (BETReservationController._shift_tour_start),
        # always measured from this anchor so that repeated replanning cannot drift beyond it.
        self.start_time_scheduled = self.start_time
        self.distance_before_entry = distance_before_entry
        self.distance_after_exit = distance_after_exit
        # self.electric_machine_map = PchipInterpolator(electric_machine_map[:, 0], electric_machine_map[:, 1], extrapolate=True)
        # self.efficiency_charging = efficiency_charging
        # self.efficiency_drivetrain = efficiency_drivetrain
        # self.power_em_max = power_em_max
        # self.power_aux_consumers = power_aux_consumers
        # self.acceleration_distribution = acceleration_distribution
        # [m/s] -- the tour list already stores it in m/s (preprocessing/model_initialization_bet.py,
        # `avg_velocity ... # m/s`), and main.py feeds the same column to calc_pre_route_stats as m/s.
        # It used to be divided by 3.6 here as if it were km/h, which logged 5.87 m/s (21 km/h) for
        # every truck; nothing but the property log read it, so no behaviour depended on it.
        self.velocity_avg = float(velocity_avg)

        self.bet_behavior = BETBehavior(
                booking_logic=bet_booking_logic,
                charging_planning_system=BETPlanningBase,                           # Placeholder, set below
                reservation_system=None,                                            # Placeholder, set below
                behavior_model=BehaviorModelBase,                                   # Placeholder, set below
                charging_contract=ChargingContract[charging_contract],
                reservation_policy=BETReservationPolicy[reservation_policy],
                parking_lot_reservation=bet_parking_lot_reservation
            )

        self.bet_vehicle_model = cfg.bet_vehicle_model
        self.charger_plugging_time = charger_plugging_time
        # Shared read-only instances from the fleet config (never mutated per agent)
        self.pausing_regulation = cfg.pausing_regulation
        self.soc_limits = cfg.soc_limits

        
        '''State'''
        self.time_of_day = time_of_day
        self.activity = BETActivity.waiting_for_start
        self.activity_goal = BETActivityGoal.driving
        self.origin_location = np.array(_parse_value(origin_location))
        self.destination_location = np.array(_parse_value(destination_location))
        # self.position = tuple(current_location)

        self.time_driving_initial = time_driving
        self.total_time_driving_initial = total_day_driving_time
        
        if self.total_time_driving_initial > self.pausing_regulation.driving_time_without_break_max:
            break_status_initial = BreakStatus.full_break_done
        else:
            break_status_initial = BreakStatus.no_break_done

        self.hos_state = HOSState(
            time_driving_total=total_day_driving_time,
            time_driving=time_driving,
            time_driving_station=0.0,
            time_to_goal=0.0,
            time_parking=0.0,
            time_charging=0.0,
            time_queueing=0.0,
            time_resting=0.0,
            time_idling=0.0,
            break_status=break_status_initial
        )

        self.traveled_distance = 0.0
        self.distance_to_destination = distance_to_destination
        self.number_of_stops_made = 0
        self.charging_power = 0.0
        self.velocity = 0.0
        self.dt_carryover = None
        self.payload = payload
        self.eta = 0.0
        if not self.destination_charging_enabled:
            self.soc = soc
        else:
            if self.distance_before_entry != 0.0:
                self.soc = soc
            else:
                self.soc = self.soc_limits.soc_goal_charging_stop_overnight
        self.soh = cfg.soh_initial
        self.charge_price_accept = cfg.charge_price_accept
        self.waiting_duration_max = cfg.waiting_duration_max
        self.waiting_duration_max_parking = cfg.waiting_duration_max_parking
        self.break_stats = BreakStats()
        
        # Allow replanning of charging stop, if the BET cannot reach the CPO in time with the current velocity prediction (e.g., due to traffic congestion or other unexpected events)
        self.allow_charging_stop_replanning = cfg.allow_charging_stop_replanning
        self.charging_stop_replanning_frequency = cfg.charging_stop_replanning_frequency
        self.enable_replanning_during_queueing = cfg.enable_replanning_during_queueing
        self.charge_stop_planning_tour = cfg.charge_stop_planning_tour
        # Station types that end a tour: reaching one is the destination, so a planning strategy
        # building a tour stop by stop stops there rather than looking for anything beyond it.
        self.terminal_station_types = frozenset({StationType.depot_parking, StationType.depot_cpo, StationType.exit_node})
        # Safety bound on those advance-and-repeat planning loops, so a stop that fails to move the
        # truck on cannot spin for ever.
        self.max_tour_stops = cfg.max_tour_stops
        self.planned_charging_stop = PlannedChargingStop()
        # Shape of the last plan (see PlanSupervisor._record_plan_shape):
        # how many stops it planned, and the follow-up stop it intended after stop[0].
        # Only stop[0] is executed under next_tour_stop, so this is the only record of
        # what the discarded tail contained.
        self.last_plan_n_stops = 0
        self.last_plan_next_station = -1
        self.last_plan_next_break = -1
        self.last_plan_next_dist = -1.0
        self.last_plan_next_time = -1.0
        self.charging_stops_route = []
        self.reservation_inbox = []
        
        self.planning_time_horizon = cfg.planning_time_horizon
        self.velocity_prediction_time_horizon = cfg.velocity_prediction_time_horizon

        # Calculate consumption parametrization:
        if self.vehicle_class.powertrain_type not in ('electric', 'ice'):
            raise ValueError(f"Invalid vehicle type: {self.vehicle_class.powertrain_type}. Must be 'electric' or 'ice'.")
        if self.vehicle_class.powertrain_type == 'ice':
            self.soc = 1.0  # ICE trucks never charge; soc isn't a meaningful physical quantity for them
        if self.config.get('consumption_parametrization') is None:
            consumption_parametrization_highway = (self.vehicle_class.consumption_zero_mass + self.vehicle_class.consumption_slope_mass * (self.payload + self.vehicle_class.mass_empty))   # kWh/km
            consumption_parametrization_urban = consumption_parametrization_highway * self.vehicle_class.consumption_urban_factor
            self.consumption_parametrization = np.array([consumption_parametrization_urban, consumption_parametrization_highway])
            del consumption_parametrization_highway, consumption_parametrization_urban  # free memory
            consumption_parametrization_urban = None
            consumption_parametrization_highway = None
        elif self.vehicle_class.powertrain_type == 'electric':
            self.consumption_parametrization = np.array(config['consumption_parametrization'])  # [consumption_urban, consumption_highway] in kWh/km
        else:
            self.consumption_parametrization = np.array([0.0, 0.0])  # [consumption_urban, consumption_highway] in kWh/km
        
        self.soc_initial = self.soc

        # Handle the route information for driving segments
        self.graphhopper_router = graphhopper_router

        # Set driving state vector: [seg_idx, velocity, acceleration, elevation_grade, proportion_segment_traveled]
        self.route_state = [0.0, 0.0, 0.0, 0.0, 0.0]
        # route_segments arrives as a raw JSON string (parsing is deferred to here, one agent at a
        # time, rather than done for all n_bet agents up front in main.py - mesa's create_agents
        # holds whatever list it's given alive for its whole agent-construction loop, so a
        # pre-parsed list would keep a second, much larger, copy of every agent's route resident
        # throughout initialization).
        # Each row is [seg_idx, edge_id, cum_time_in, cum_time_out, cum_dist_in, cum_dist_out,
        # elevation_in, elevation_out, no_road_driving, stations]. The trailing `stations` list is
        # non-empty on <5% of segments (measured), so instead of keeping ~1800 mostly-empty Python
        # lists alive per agent for its whole lifetime, the 9 numeric fields move to route_segments
        # and the sparse `stations` entries move to route_cpo_info, keyed by seg_idx.
        # route_segments is a list of array.array('d', ...) rows rather than a numpy 2D array:
        # numpy's per-access view-construction overhead made single-row indexing (the access
        # pattern used everywhere in bet_movement.py/bet_charging_reachability.py) ~4x slower than
        # the original plain list - array.array keeps the same compact double-precision storage
        # without that overhead, and supports the same seg[k] indexing the rest of the code uses.
        route_segments = _parse_value(route_segments)
        self.route_segments = [array.array('d', seg[:9]) for seg in route_segments]
        self.route_cpo_info = {i: seg[9] for i, seg in enumerate(route_segments) if seg[9]}
        del route_segments

        # Reservation system, planner and the behavior model that executes the plans
        self.bet_behavior.reservation_system = BETReservationBase.registry.get(self.bet_behavior.booking_logic)(self)

        planner_class = BETPlanningBase.registry.get(bet_planning_logic)
        self.bet_behavior.charging_planning_system = planner_class(self)
        if cfg.behavior_model == 'planner_default':
            behavior_model_class = planner_class.default_behavior_model_class
        else:
            behavior_model_class = BehaviorModelBase.registry.get(cfg.behavior_model)
        self.bet_behavior.behavior_model = behavior_model_class(self)
        self.planner_config = cfg.planner_config  # the planner's own settings (BETPlanningBase.parse_config), None if it has none

        # Plan supervision (planning trigger, pre-arrival rechecks, arrival rejection)
        self.bet_behavior.plan_supervisor = PlanSupervisor(self)

        # Virtual charging corridor beyond the simulation-area boundary (utils.virtual_corridor).
        # Read by the reachability scan, which appends the corridor rows in place of the exit node.
        # Only planners that declare supports_virtual_corridor get it; the others keep the plain
        # exit-node terminal.
        corridor = getattr(self.model, 'virtual_corridor', None)
        self.virtual_corridor = corridor if (corridor is not None and planner_class.supports_virtual_corridor) else None

        # Adapt vehicle model and driving functionality
        vehicle_model_set = VehicleModelSet.registry.get(self.bet_vehicle_model)
        self.driving_function = vehicle_model_set.movement_class(self)
        self.tour_simulation_function = vehicle_model_set.reachability_class(self)
        self.vehicle_model = vehicle_model_set.vehicle_model_class(self)

        if (self.virtual_corridor is not None and self.virtual_corridor.before_entry
                and float(self.distance_before_entry) > 0.0):
            self._apply_pre_entry_corridor(start_time_raw)


    def _apply_pre_entry_corridor(self, start_time_raw) -> None:
        """Overwrite the entry state with utils.virtual_corridor.plan_pre_entry_state's result.

        `start_time_raw` (the tour's sampled local start time, before the pre-entry shift) lets the
        start time be re-derived with the corridor's elapsed pre-entry time the same way main.py
        derives it from the modulo model's: time of day plus elapsed time, wrapped into the day.
        Without it the start time keeps the modulo model's shift. A planner that returns no plan
        leaves everything as it was.
        """
        state = plan_pre_entry_state(self, self.virtual_corridor)
        if state is None:
            return
        self.hos_state.time_driving = state['time_driving']
        self.hos_state.time_driving_total = state['time_driving_total']
        self.hos_state.break_status = state['break_status']
        self.time_driving_initial = state['time_driving']
        self.total_time_driving_initial = state['time_driving_total']
        if self.vehicle_class.powertrain_type == 'electric':
            self.soc = state['soc']
            self.soc_initial = self.soc
        self.pre_entry_corridor_stops = int(state['n_stops'])

        if start_time_raw is not None:
            raw = pd.Timestamp(start_time_raw)
            time_of_day_s = (raw - raw.normalize()).total_seconds()
            wrapped_s = (time_of_day_s + state['time_global_spent_before_entry']) % (24 * 3600)
            start_local = raw.normalize() + pd.to_timedelta(wrapped_s, unit='s')
            start_epoch = start_local.tz_localize(self.config['timezone_simulation']).timestamp()
            self.start_time = (start_epoch // self.dt) * self.dt
            self.start_time_scheduled = self.start_time


    def charging_stop_planning_step(self, cached_charging_stops=None) -> None:
        """Per-tick planning entry point, scheduled from main.py via shuffle_do (mesa agent
        scheduling). The logic lives in PlanSupervisor; this is the agent-side hook."""
        self.bet_behavior.plan_supervisor.charging_stop_planning_step(cached_charging_stops=cached_charging_stops)

    def step(self) -> None:
        """Advance the BET agent by one simulation timestep, removing it if it has arrived or is stuck."""
        if self.time_of_day < self.start_time:
            self.time_of_day += self.dt
            return
        
        # Check if agent arrived at depot/destination
        if self.activity == BETActivity.arrived_depot or self.activity == BETActivity.arrived_destination:

            if self.unique_id in self.model.bet_cohort_ids.get(self.model.log_day_index, ()):
                self.model.n_arrived += 1

            self.bet_behavior.reservation_system.cancel_pending_route_reservations()

            # Update array-like agent attributes
            self.time_of_day += self.dt
            # Remove the agent from the model to save resources
            self.remove()
            # Update bet_by_id dictionary in the model to remove reference to the removed agent
            if self.unique_id in self.model.bet_by_id:
                self.model.bet_by_id.pop(self.unique_id, None)
            # Remove agent from memory to save resources, as it is not active anymore and won't be reactivated
            del self
            self = None
            return

        # Check if agent is stuck
        elif self.activity == BETActivity.stuck:
            # Update array-like agent attributes
            self.time_of_day += self.dt

            # print(f"BET agent {self.unique_id}: Planned charging stop: {self.planned_charging_stop}, activity: {self.activity}, time of day: {self.time_of_day}, time driving: {self.hos_state.time_driving/3600:.2f}h, total day driving time: {self.hos_state.time_driving_total/3600:.2f}h, soc: {self.soc:.2f}, distance to destination: {self.distance_to_destination / 1000:.2f}, distance before entry: {self.distance_before_entry / 1000:.2f}, time driving at entry: {self.time_driving_initial/3600:.2f}h, total time driving at entry: {self.total_time_driving_initial/3600:.2f}h, soc at entry: {self.soc_initial:.2f}, start coordinates: {self.origin_location}, destination: {self.destination_location}.")
            if self.unique_id in self.model.bet_cohort_ids.get(self.model.log_day_index, ()):
                self._handle_stuck_cohort_agent_logs()

            # Cancel reservation if the agent is stuck and has a reservation, to free up the charging capacity for other agents, as the agent won't be able to reach the CPO in time anymore and won't be able to use the reservation
            reservation_system = self.bet_behavior.reservation_system
            if not self.planned_charging_stop.station_found == -1:
                reservation_system.cancel_planned_reservation()
            # Same for the stops still queued behind it: a stuck agent is about to be removed from
            # the model, so nothing would ever release those slots afterwards.
            reservation_system.cancel_pending_route_reservations()

            # Remove the agent from the model to save resources
            self.remove()
            # Update bet_by_id dictionary in the model to remove reference to the removed agent
            if self.unique_id in self.model.bet_by_id:
                self.model.bet_by_id.pop(self.unique_id, None)
            # Remove agent from memory to save resources, as it is not active anymore and won't be reactivated
            del self
            self = None
            return

        else:   # self.network_state[2] != self.network_state[1]: # and self.activity.name != 'stuck':
            if self.model.real_world_delay and self.delay_factor is None:
                self.delay_factor = self.model.delay_model.get_delay_factor(self)
                vehicle_tour_length = (self.distance_before_entry + self.traveled_distance + self.distance_to_destination + self.distance_after_exit) / 1000
                # print(f"BET agent {self.unique_id} delay factor: {self.delay_factor:.2f}, vehicle tour length: {vehicle_tour_length:.2f} km, distance to destination: {self.distance_to_destination / 1000:.2f} km.")

            self.bet_behavior.behavior_model.step_behavior_model()
            # print(f"BET agent {self.unique_id} at time {self.time_of_day}: activity {self.activity}, soc {self.soc:.2f}, time driving {self.hos_state.time_driving/3600:.2f}h, total day driving time {self.hos_state.time_driving_total_rest/3600:.2f}h.")
            # Check if battery is completely discharged
            if self.activity == BETActivity.driving:
                if self.soc <= self.soc_limits.soc_stuck:
                    self.activity = BETActivity.stuck
                # Check if allowed driving time is over
                if self.hos_state.time_driving >= self.pausing_regulation.driving_time_without_break_max:
                    self.activity = BETActivity.stuck
                # Check if allowed daily driving time is over
                if self.hos_state.time_driving_total >= self.pausing_regulation.driving_time_without_rest_max:
                    self.activity = BETActivity.stuck
            
            # Update array-like agent attributes
            self.time_of_day += self.dt
            return


    def _handle_stuck_cohort_agent_logs(self) -> None:
        if self.soc <= self.soc_limits.soc_stuck:
            self.model.n_stuck_soc += 1
            self.model.n_stuck_soc_distance_traveled_avg = (self.model.n_stuck_soc_distance_traveled_avg * (self.model.n_stuck_soc - 1) + self.traveled_distance) / self.model.n_stuck_soc if self.model.n_stuck_soc > 0 else self.traveled_distance
        elif self.hos_state.time_driving >= self.pausing_regulation.driving_time_without_break_max:
            self.model.n_stuck_driving_time += 1
            self.model.n_stuck_time_driving_distance_traveled_avg = (self.model.n_stuck_time_driving_distance_traveled_avg * (self.model.n_stuck_driving_time - 1) + self.traveled_distance) / self.model.n_stuck_driving_time if self.model.n_stuck_driving_time > 0 else self.traveled_distance
        elif self.hos_state.time_driving_total >= self.pausing_regulation.driving_time_without_rest_max:
            self.model.n_stuck_daily_driving_time += 1
            self.model.n_stuck_daily_time_driving_distance_traveled_avg = (self.model.n_stuck_daily_time_driving_distance_traveled_avg * (self.model.n_stuck_daily_driving_time - 1) + self.traveled_distance) / self.model.n_stuck_daily_driving_time if self.model.n_stuck_daily_driving_time > 0 else self.traveled_distance
        return


    def reparking_allowed_for(self, charger_type) -> bool:
        """Whether a truck charged on `charger_type` may move to a parking spot for the rest of its
        stop: the global switch first, then the per-type list (reparking_allowed_charger_types)."""
        if not self.allow_reparking_after_charging:
            return False
        if not isinstance(charger_type, ChargerType) or charger_type == ChargerType.none:
            return False
        return self.reparking_allowed_charger_types[charger_type.value]

