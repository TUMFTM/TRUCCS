import json
import dataclasses as _dc
import numpy as np
from typing import Dict, Tuple
import os
from collections import deque
from enum import Enum

import mesa


class NumpyLogger:
    """Logs arbitrary values by row in a delimited tabular format. All the rows
    logged by each rank are concatenated on a write into multiple rows.

    Args:
        comm: the communicator to reduce over
        fpath: the file to write the data to
        headers: the header values for each column
        delimiter: the seperator to use to seperate the column values
    """
    def __init__(self, fpath: str, num_agents, max_log_ticks, state_dtype): #, headers: List[str], delimiter: str = ','):
        self._fpath_agent = fpath
        self._state_update_dtype = state_dtype
        self._local_state_array = np.empty((0,), dtype=state_dtype)
        self._local_state_list = []

        self._fpath = util.find_free_filename(fpath)
        parent = os.path.dirname(self._fpath)
        if not os.path.exists(parent):
            os.makedirs(parent)

        self._agent_state_log = np.empty((max_log_ticks, num_agents), dtype=state_dtype)


    def log_row(self, agent_id, args):
        """Logs the specified values as a row in the tabular output.

        Each value in the argument list is written to a column in the
        order they appear in the argument list.

        Args:
            args: variable length argument list containing the values to log.
                The order of the values should correspond to the headers argument
                in the constructor.

        Examples:
            The following will log the value of the tick, person_id variables, and 12, and 24
            as a row in the tabular data.

            >>> logger.log_row(tick, person_id, 12, 24)
        """
        self._local_state_list.append((agent_id, tuple(args)))

    def concatenate_global_states(self, tick):
        """Gather per-rank local state lists into the global state log array."""
        self._global_state_list = self._comm.gather(self._local_state_list, root=0)

        for rank_data in self._global_state_list:
            for agent_id, agent_state in rank_data:
                self._agent_state_log[int(tick), agent_id] = agent_state

        self._local_state_list.clear()


    def write(self):
        """Writes all the currently logged rows to a file by gathering all the
        rows from all ranks, concatenating them, and writing the total collection of rows to
        the file specified in the constructor. This is a collective
        operation and must be called by all ranks in the communicator.
        """
        np.save(self._fpath_agent, self._agent_state_log)


    def close(self):
        """Closes this TabularLogger, writing any rows of
        data to the file.
        """
        self.write()


# def create_property_log_reporters():
#     # cpo_property_reporter = {'position': 'position',
#     #                         'network_node': 'network_node',
#     #                         'site_power_max': 'site_power_max',
#     #                         'charging_power_max': 'charging_power_max',
#     #                         'eigenverbrauchskurve': 'eigenverbrauchskurve',
#     #                         'n_cp': 'n_cp',
#     #                         'n_queue_spots': 'n_queue_spots',
#     #                         'n_parking_spots': 'n_parking_spots',
#     #                         'booking_intelligence': 'booking_intelligence',
#     #                         'reservation_strategy': 'reservation_strategy',
#     #                         'reservation_misuse_policy': 'reservation_misuse_policy',
#     #                         'reservation_assignment_policy': 'reservation_assignment_policy',
#     #                         'energy_management_intelligence': 'energy_management_intelligence',
#     #                         'additional_services': 'additional_services',
#     #                         'free_time_before_reservation_threshold': 'free_time_before_reservation_threshold',
#     #                         "charging_price": 'charging_price',                                # in €/kWh
#     #                         'reservation_price': 'reservation_price',
#     # }

#     cpo_property_reporter = {'position': lambda agent: agent.position.copy() if isinstance(agent.position, np.ndarray) else list(agent.position) if isinstance(agent.position, (list, tuple)) else agent.position,
#                             'network_node': 'network_node',
#                             'site_power_max': 'site_power_max',
#                             'charging_power_max': 'charging_power_max',
#                             'eigenverbrauchskurve': lambda agent: agent.eigenverbrauchskurve.copy() if isinstance(agent.eigenverbrauchskurve, np.ndarray) else list(agent.eigenverbrauchskurve) if isinstance(agent.eigenverbrauchskurve, (list, tuple)) else agent.eigenverbrauchskurve,
#                             'n_cp': lambda agent: agent.n_cp.copy() if isinstance(agent.n_cp, np.ndarray) else list(agent.n_cp) if isinstance(agent.n_cp, (list, tuple)) else agent.n_cp,
#                             'n_queue_spots': 'n_queue_spots',
#                             'n_parking_spots': 'n_parking_spots',
#                             'booking_intelligence': 'booking_intelligence',
#                             'reservation_strategy': 'reservation_strategy',
#                             'reservation_misuse_policy': 'reservation_misuse_policy',
#                             'reservation_assignment_policy': 'reservation_assignment_policy',
#                             'energy_management_intelligence': 'energy_management_intelligence',
#                             'additional_services': 'additional_services',
#                             'free_time_before_reservation_threshold': lambda agent: agent.free_time_before_reservation_threshold.copy() if isinstance(agent.free_time_before_reservation_threshold, np.ndarray) else list(agent.free_time_before_reservation_threshold) if isinstance(agent.free_time_before_reservation_threshold, (list, tuple)) else agent.free_time_before_reservation_threshold,
#                             "charging_price": lambda agent: agent.charging_price.copy() if isinstance(agent.charging_price, np.ndarray) else list(agent.charging_price) if isinstance(agent.charging_price, (list, tuple)) else agent.charging_price,
#                             'reservation_price': lambda agent: agent.reservation_price.copy() if isinstance(agent.reservation_price, np.ndarray) else list(agent.reservation_price) if isinstance(agent.reservation_price, (list, tuple)) else agent.reservation_price,
#     }

#     # bet_property_reporter = {'start_time': 'start_time',
#     #                     'enters_simarea': 'enters_simarea',
#     #                     'distance_before_entry': 'distance_before_entry',
#     #                     'exits_simarea': 'exits_simarea',
#     #                     'distance_after_exit': 'distance_after_exit',
#     #                     'battery_properties': 'battery_properties',
#     #                     'charging_power_max': 'charging_power_max',
#     #                     'mass': 'mass',
#     #                     'payload_max': 'payload_max',
#     #                     'consumption_parametrization': 'consumption_parametrization',
#     #                     'velocity_max': 'velocity_max',
#     #                     'velocity_avg': 'velocity_avg',
#     #                     'height': 'height',
#     #                     'width': 'width',
#     #                     'length': 'length',
#     #                     'c_w': 'c_w',
#     #                     'c_rr': 'c_rr',
#     #                     'behavior_intelligence': 'behavior_intelligence',
#     #                     'reservability': 'reservability',
#     #                     'reservation_policy': 'reservation_policy',
#     #                     'charging_contract': 'charging_contract',
#     #                     'charger_plugging_time': 'charger_plugging_time',
#     #                     'pausing_regulation': 'pausing_regulation',
#     #                     # Moved from states to properties:
#     #                     'start_location': 'start_location',
#     #                     'goal_location': 'goal_location',
#     #                     'route': 'route',
#     #                     'soc_min': 'soc_min',
#     #                     'soc_premature_charging_limit': 'soc_premature_charging_limit',
#     #                     'soc_destination': 'soc_destination',
#     #                     'soh': 'soh',
#     #                     'soc_goal_charging': 'soc_goal_charging',
#     #                     'charging_duration_max': 'charging_duration_max',
#     #                     'time_planning': 'time_planning',
#     #                     'soc_planning': 'soc_planning',
#     #                     'data_charging_curve': 'data_charging_curve',
#     #                     'data_electric_machine_map': 'data_electric_machine_map',
#     #                     # 'data_electric_machine_efficiency_map': 'data_electric_machine_efficiency_map',
#     #                     'efficiency_drivetrain': 'efficiency_drivetrain',
#     #                     'power_em_max': 'power_em_max',
#     #                     'acceleration_distribution': 'acceleration_distribution',
#     #                     'data_battery_resistance_internal': 'data_battery_resistance_internal',
#     #                     'data_battery_charge_ocv': 'data_battery_charge_ocv',
#     #                     'data_battery_discharge_ocv': 'data_battery_discharge_ocv',
#     #                     'charge_price_accept': 'charge_price_accept',
#     #                     'charging_break_duration_accept': 'charging_break_duration_accept',
#     #                     'waiting_duration_max': 'waiting_duration_max',
#     # }

#     bet_property_reporter = {
#         'start_time': 'start_time',
#         'enters_simarea': 'enters_simarea',
#         'distance_before_entry': 'distance_before_entry',
#         'exits_simarea': 'exits_simarea',
#         'distance_after_exit': 'distance_after_exit',
#         'battery_properties': lambda agent: agent.battery_properties.copy() if isinstance(agent.battery_properties, np.ndarray) else list(agent.battery_properties) if isinstance(agent.battery_properties, (list, tuple)) else agent.battery_properties,
#         'charging_power_max': lambda agent: agent.charging_power_max.copy() if isinstance(agent.charging_power_max, np.ndarray) else list(agent.charging_power_max) if isinstance(agent.charging_power_max, (list, tuple)) else agent.charging_power_max,
#         'mass': 'mass',
#         'payload_max': 'payload_max',
#         'consumption_parametrization': 'consumption_parametrization',
#         'velocity_max': 'velocity_max',
#         'velocity_avg': 'velocity_avg',
#         'height': 'height',
#         'width': 'width',
#         'length': 'length',
#         'c_w': 'c_w',
#         'c_rr': 'c_rr',
#         'behavior_intelligence': 'behavior_intelligence',
#         'reservability': 'reservability',
#         'reservation_policy': 'reservation_policy',
#         'charging_contract': 'charging_contract',
#         'charger_plugging_time': lambda agent: agent.charger_plugging_time.copy() if isinstance(agent.charger_plugging_time, np.ndarray) else list(agent.charger_plugging_time) if isinstance(agent.charger_plugging_time, (list, tuple)) else agent.charger_plugging_time,
#         'pausing_regulation': lambda agent: agent.pausing_regulation.copy() if isinstance(agent.pausing_regulation, np.ndarray) else list(agent.pausing_regulation) if isinstance(agent.pausing_regulation, (list, tuple)) else agent.pausing_regulation,
#         'start_location': lambda agent: agent.start_location.copy() if isinstance(agent.start_location, np.ndarray) else list(agent.start_location) if isinstance(agent.start_location, (list, tuple)) else agent.start_location,
#         'goal_location': lambda agent: agent.goal_location.copy() if isinstance(agent.goal_location, np.ndarray) else list(agent.goal_location) if isinstance(agent.goal_location, (list, tuple)) else agent.goal_location,
#         'route': lambda agent: agent.route.copy() if isinstance(agent.route, np.ndarray) else list(agent.route) if isinstance(agent.route, (list, tuple)) else agent.route,
#         'soc_min': 'soc_min',
#         'soc_premature_charging_limit': 'soc_premature_charging_limit',
#         'soc_destination': 'soc_destination',
#         'soh': 'soh',
#         'soc_goal_charging': 'soc_goal_charging',
#         'charging_duration_max': 'charging_duration_max',
#         'time_planning': 'time_planning',
#         'soc_planning': 'soc_planning',
#         'data_charging_curve': lambda agent: agent.data_charging_curve.copy() if isinstance(agent.data_charging_curve, np.ndarray) else list(agent.data_charging_curve) if isinstance(agent.data_charging_curve, (list, tuple)) else agent.data_charging_curve,
#         'data_electric_machine_map': lambda agent: agent.data_electric_machine_map.copy() if isinstance(agent.data_electric_machine_map, np.ndarray) else list(agent.data_electric_machine_map) if isinstance(agent.data_electric_machine_map, (list, tuple)) else agent.data_electric_machine_map,
#         # 'data_electric_machine_efficiency_map': ... (add if needed)
#         'efficiency_drivetrain': 'efficiency_drivetrain',
#         'power_em_max': 'power_em_max',
#         'acceleration_distribution': lambda agent: agent.acceleration_distribution.copy() if isinstance(agent.acceleration_distribution, np.ndarray) else list(agent.acceleration_distribution) if isinstance(agent.acceleration_distribution, (list, tuple)) else agent.acceleration_distribution,
#         'data_battery_resistance_internal': lambda agent: agent.data_battery_resistance_internal.copy() if isinstance(agent.data_battery_resistance_internal, np.ndarray) else list(agent.data_battery_resistance_internal) if isinstance(agent.data_battery_resistance_internal, (list, tuple)) else agent.data_battery_resistance_internal,
#         'data_battery_charge_ocv': lambda agent: agent.data_battery_charge_ocv.copy() if isinstance(agent.data_battery_charge_ocv, np.ndarray) else list(agent.data_battery_charge_ocv) if isinstance(agent.data_battery_charge_ocv, (list, tuple)) else agent.data_battery_charge_ocv,
#         'data_battery_discharge_ocv': lambda agent: agent.data_battery_discharge_ocv.copy() if isinstance(agent.data_battery_discharge_ocv, np.ndarray) else list(agent.data_battery_discharge_ocv) if isinstance(agent.data_battery_discharge_ocv, (list, tuple)) else agent.data_battery_discharge_ocv,
#         'charge_price_accept': lambda agent: agent.charge_price_accept.copy() if isinstance(agent.charge_price_accept, np.ndarray) else list(agent.charge_price_accept) if isinstance(agent.charge_price_accept, (list, tuple)) else agent.charge_price_accept,
#         'charging_break_duration_accept': lambda agent: agent.charging_break_duration_accept.copy() if isinstance(agent.charging_break_duration_accept, np.ndarray) else list(agent.charging_break_duration_accept) if isinstance(agent.charging_break_duration_accept, (list, tuple)) else agent.charging_break_duration_accept,
#         'waiting_duration_max': lambda agent: agent.waiting_duration_max.copy() if isinstance(agent.waiting_duration_max, np.ndarray) else list(agent.waiting_duration_max) if isinstance(agent.waiting_duration_max, (list, tuple)) else agent.waiting_duration_max,
#     }

#     property_reporter = {'position': 'position',
#                         'network_node': 'network_node',
#                         'site_power_max': 'site_power_max',
#                         'charging_power_max': 'charging_power_max',
#                         'eigenverbrauchskurve': 'eigenverbrauchskurve',
#                         'n_cp': 'n_cp',
#                         'n_queue_spots': 'n_queue_spots',
#                         'n_parking_spots': 'n_parking_spots',
#                         'booking_intelligence': 'booking_intelligence',
#                         'energy_management_intelligence': 'energy_management_intelligence',
#                         'additional_services': 'additional_services',
#                         'start_time': 'start_time',
#                         'battery_properties': 'battery_properties',
#                         'data_charging_curve': 'data_charging_curve',
#                         'charging_power_max': 'charging_power_max',
#                         'mass': 'mass',
#                         'payload_max': 'payload_max',
#                         'consumption_parametrization': 'consumption_parametrization',
#                         'data_electric_machine_map': 'data_electric_machine_map',
#                         'data_electric_machine_efficiency_map': 'data_electric_machine_efficiency_map',
#                         'data_battery_resistance_internal': 'data_battery_resistance_internal',
#                         'data_battery_charge_ocv': 'data_battery_charge_ocv',
#                         'data_battery_discharge_ocv': 'data_battery_discharge_ocv',
#                         'velocity_max': 'velocity_max',
#                         'velocity_avg': 'velocity_avg',
#                         'height': 'height',
#                         'width': 'width',
#                         'length': 'length',
#                         'c_w': 'c_w',
#                         'rolling_resistance': 'rolling_resistance',
#                         'behavior_intelligence': 'behavior_intelligence',
#                         'reservability': 'reservability',
#                         'charging_contract': 'charging_contract',
#                         'charger_plugging_time': 'charger_plugging_time',
#                         'pausing_regulation': 'pausing_regulation'
#     }

#     return cpo_property_reporter, bet_property_reporter #, property_reporter

# def create_state_log_reporters():
#     bet_state_reporter = {#'time_of_day': 'time_of_day',
#                         'activity': 'activity',
#                         'arrival': 'arrival',
#                         'activity_goal': 'activity_goal',
#                         # 'start_location': 'start_location',
#                         # 'goal_location': 'goal_location',
                        
#                         # 'position': 'position',
#                         'position': lambda agent: agent.position.copy() if isinstance(agent.position, np.ndarray) else list(agent.position) if isinstance(agent.position, (list, tuple)) else agent.position,
#                         # 'network_state': 'network_state',
#                         'network_state': lambda agent: agent.network_state.copy() if isinstance(agent.network_state, np.ndarray) else list(agent.network_state) if isinstance(agent.network_state, (list, tuple)) else agent.network_state,
                        
#                         # 'route': 'route',
#                         'traveled_distance': 'traveled_distance',
#                         'distance_to_destination': 'distance_to_destination',
#                         'total_day_driving_time': 'total_day_driving_time',
#                         'time_driving': 'time_driving',
#                         'time_to_goal': 'time_to_goal',
#                         'time_parking': 'time_parking',
#                         'time_charging': 'time_charging',
#                         'time_queueing': 'time_queueing',
#                         'time_resting': 'time_resting',
#                         'time_idling': 'time_idling',
#                         'charging_power': 'charging_power',
#                         'velocity': 'velocity',
#                         'payload': 'payload',
#                         # 'eta': 'eta',
#                         'soc': 'soc',
#                         # 'soc_min': 'soc_min',
#                         # 'soc_premature_charging_limit': 'soc_premature_charging_limit',
#                         # 'soc_destination': 'soc_destination',
#                         # 'soh': 'soh',
#                         # 'soc_goal': 'soc_goal',

#                         # 'break_stats': 'break_stats',
#                         'break_stats': lambda agent: agent.break_stats.copy() if isinstance(agent.break_stats, np.ndarray) else list(agent.break_stats) if isinstance(agent.break_stats, (list, tuple)) else agent.break_stats,
                        
#                         # 'charge_price_accept': 'charge_price_accept',
#                         # 'charging_break_duration_accept': 'charging_break_duration_accept',
#                         # 'pausing_goal': 'pausing_goal'

#                         # 'planned_charging_stop': 'planned_charging_stop',
#                         'planned_charging_stop': lambda agent: agent.planned_charging_stop.copy() if isinstance(agent.planned_charging_stop, np.ndarray) else list(agent.planned_charging_stop) if isinstance(agent.planned_charging_stop, (list, tuple)) else agent.planned_charging_stop,

#                         # 'charge_price_accept': 'charge_price_accept',
#                         # 'charging_break_duration_accept': 'charging_break_duration_accept',
#                         'pausing_goal': 'pausing_goal',
#     }
        
#     cpo_state_reporter = {#"time_of_day": "time_of_day",
#                         # "n_cp_available": 'n_cp_available',
#                         "n_cp_available": lambda agent: agent.n_cp_available.copy() if isinstance(agent.n_cp_available, np.ndarray) else list(agent.n_cp_available) if isinstance(agent.n_cp_available, (list, tuple)) else agent.n_cp_available,
#                         "n_queueing": 'n_queueing',
#                         "n_parking": 'n_parking',
#                         "n_arrival": 'n_arrival',
#                         "current_eigenconsumtion": 'current_eigenconsumtion',
#                         "current_charging_power": 'current_charging_power',
#                         "current_available_power_site": 'current_available_power_site',
#                         # "waiting_time_approx": 'waiting_time_approx',
#                         "waiting_time_approx": lambda agent: agent.waiting_time_approx.copy() if isinstance(agent.waiting_time_approx, np.ndarray) else list(agent.waiting_time_approx) if isinstance(agent.waiting_time_approx, (list, tuple)) else agent.waiting_time_approx,
#                         # "charge_points": 'charge_points',                                 #list[int, int, float, float, int, int, float] #list[float]         # (ID, CCS(0)/MCS(1), max power, current power, availability (free(0), taken(1), booked(2)), bet_uid (BET which is at that CP or booked it), time of current charge activity)
#                         # "queue_spots_mcs": 'queue_spots_mcs',                                     #list[int, float]#list[float]                                     # (bet_uid (BET which is at that queue spot), time of current queueing activity)
#                         # "queue_spots_ccs": 'queue_spots_ccs',
#                         # "queue_spots_lpc": 'queue_spots_lpc',
#                         "charge_points": lambda agent: agent.charge_points.copy() if isinstance(agent.charge_points, np.ndarray) else list(agent.charge_points) if isinstance(agent.charge_points, (list, tuple)) else agent.charge_points,
#                         "queue_spots_mcs": lambda agent: list(agent.queue_spots_mcs) if isinstance(agent.queue_spots_mcs, deque) else agent.queue_spots_mcs.copy() if isinstance(agent.queue_spots_mcs, (np.ndarray, list)) else agent.queue_spots_mcs,
#                         "queue_spots_ccs": lambda agent: list(agent.queue_spots_ccs) if isinstance(agent.queue_spots_ccs, deque) else agent.queue_spots_ccs.copy() if isinstance(agent.queue_spots_ccs, (np.ndarray, list)) else agent.queue_spots_ccs,
#                         "queue_spots_lpc": lambda agent: list(agent.queue_spots_lpc) if isinstance(agent.queue_spots_lpc, deque) else agent.queue_spots_lpc.copy() if isinstance(agent.queue_spots_lpc, (np.ndarray, list)) else agent.queue_spots_lpc,
#                         # "parking_spots": 'parking_spots',                                 #list[int, int, int, float]#list[float]                             # (ID, availability (free(0), taken(1), booked(2)), bet_id (BET which is at that parking spot or booked it), time of current parking activity)
#                         # "total_energy_charged": 'total_energy_charged',
#                         # "charging_price": 'charging_price',                                # in €/kWh
#                         # "reservation_price": 'reservation_price' 
#     }
    
#     state_reporter = {#'time_of_day': 'time_of_day',
#                         'activity': 'activity',
#                         'arrival': 'arrival',
#                         'activity_goal': 'activity_goal',
#                         'start_location': 'start_location',
#                         'goal_location': 'goal_location',
#                         'position': 'position',
#                         'network_state': 'network_state',
#                         'route':  'route',
#                         'traveled_distance': 'traveled_distance',
#                         'distance_to_destination': 'distance_to_destination',
#                         'time_driving': 'time_driving',
#                         'time_to_goal': 'time_to_goal',
#                         'time_parking': 'time_parking',
#                         'time_charging': 'time_charging',
#                         'time_queueing': 'time_queueing',
#                         'time_resting': 'time_resting',
#                         'time_idling': 'time_idling',
#                         'charging_power': 'charging_power',
#                         'velocity': 'velocity',
#                         'payload': 'payload',
#                         'eta': 'eta',
#                         'soc': 'soc',
#                         'soc_min': 'soc_min',
#                         'soc_premature_charging_limit': 'soc_premature_charging_limit',
#                         'soc_destination': 'soc_destination',
#                         'soh': 'soh',
#                         'soc_goal_charging': 'soc_goal_charging',
#                         'break_stats': 'break_stats',
#                         'charge_price_accept': 'charge_price_accept',
#                         'charging_break_duration_accept': 'charging_break_duration_accept',
#                         'pausing_goal': 'pausing_goal',
#                         "time_of_day": "time_of_day",
#                         "n_cp_available": 'n_cp_available',
#                         "n_queueing": 'n_queueing',
#                         "n_parking": 'n_parking',
#                         "n_arrival": 'n_arrival',
#                         "current_eigenconsumtion": 'current_eigenconsumtion',
#                         "current_charging_power": 'current_charging_power',
#                         "current_available_power_site": 'current_available_power_site',
#                         "waiting_time_approx": 'waiting_time_approx',
#                         "charge_points": 'charge_points',                                 #list[int, int, float, float, int, int, float] #list[float]         # (ID, CCS(0)/MCS(1), max power, current power, availability (free(0), taken(1), booked(2)), bet_uid (BET which is at that CP or booked it), time of current charge activity)
#                         "queue_spots_mcs": 'queue_spots_mcs',                                     #list[int, float]#list[float]                                     # (bet_uid (BET which is at that queue spot), time of current queueing activity)
#                         "queue_spots_ccs": 'queue_spots_ccs',
#                         "parking_spots": 'parking_spots',                                 #list[int, int, int, float]#list[float]                             # (ID, availability (free(0), taken(1), booked(2)), bet_id (BET which is at that parking spot or booked it), time of current parking activity)
#                         # "arrived_list": 'arrived_list',                                   #list[int] must be appendable, depending on howmany BETs arrived  # (bet_uid (BET which is at that queue spot))
#                         "total_energy_charged": 'total_energy_charged',
#                         "charging_price": 'charging_price',                                # in €/kWh
#                         "reservation_price": 'reservation_price'
#     }

#     return bet_state_reporter, cpo_state_reporter   #, state_reporter


class _EnumEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


# Cache of field names per dataclass type, used by _astuple_fast below.
_dataclass_fields_cache: dict = {}


def _astuple_fast(x):
    """Flatten a flat (non-nested), slots-based dataclass into a plain tuple.

    dataclasses.astuple() recursively copy.deepcopy()s every field, which is
    unnecessary here (the result is immediately json.dumps'd, never mutated) and
    dominates cost on hot dataclasses like BreakStats/PlannedChargingStop that are
    serialized once per BET agent on every logged tick. Plain getattr is enough
    since none of these dataclasses nest further dataclasses/lists/dicts.
    """
    cls = type(x)
    field_names = _dataclass_fields_cache.get(cls)
    if field_names is None:
        field_names = tuple(f.name for f in _dc.fields(cls))
        _dataclass_fields_cache[cls] = field_names
    return tuple(getattr(x, name) for name in field_names)


def serialize_array(x):
    """Serialize a numpy array, list, tuple, deque, or dataclass to a JSON string."""
    if isinstance(x, np.ndarray):
        return json.dumps(x.tolist())
    elif isinstance(x, (list, tuple, deque)):
        return json.dumps(list(x), cls=_EnumEncoder)
    elif _dc.is_dataclass(x) and not isinstance(x, type):
        return json.dumps(_astuple_fast(x), cls=_EnumEncoder)
    else:
        return json.dumps(x, cls=_EnumEncoder)

def create_property_log_reporters():
    """Return reporter dicts that extract static CPO and BET property values for the property log."""
    cpo_property_reporter = {
        'position': lambda agent: serialize_array(agent.position),
        'site_power_max': 'site_power_max',
        'charging_power_max': 'charging_power_max',
        'eigenverbrauchskurve': lambda agent: serialize_array(agent.eigenverbrauchskurve),
        'n_cp': lambda agent: serialize_array(agent.n_cp),
        'n_queue_spots': 'n_queue_spots',
        'n_parking_spots': 'n_parking_spots',
        'booking_intelligence': 'booking_intelligence',
        'reservation_strategy': 'reservation_strategy',
        'reservation_misuse_policy': 'reservation_misuse_policy',
        'reservation_assignment_policy': 'reservation_assignment_policy',
        'energy_management_intelligence': 'energy_management_intelligence',
        'additional_services': 'additional_services',
        'free_time_before_reservation_threshold': lambda agent: serialize_array(agent.free_time_before_reservation_threshold),
        "charging_price": lambda agent: serialize_array(agent.charging_price),
        'reservation_price': lambda agent: serialize_array(agent.reservation_price),
        'max_cp_blocking_time_approximation': lambda agent: serialize_array(agent.max_cp_blocking_time_approximation),
    }

    bet_property_reporter = {
        'start_time': 'start_time',
        'distance_before_entry': 'distance_before_entry',
        'distance_after_exit': 'distance_after_exit',
        # 'battery_properties': lambda agent: serialize_array(agent.battery_properties),
        # 'charging_power_max': lambda agent: serialize_array(agent.charging_power_max),
        'mass_empty': lambda agent: agent.vehicle_class.mass_empty,  #'mass',
        'mass_max': lambda agent: agent.vehicle_class.mass_max,
        'battery_energy_netto': lambda agent: agent.vehicle_class.battery_energy_netto,
        'charging_power_max': lambda agent: serialize_array(agent.vehicle_class.charging_power_max),
        'mcs_enabled': lambda agent: agent.vehicle_class.mcs_enabled,
        'efficiency_drivetrain': lambda agent: agent.vehicle_class.efficiency_drivetrain,
        'efficiency_charging': lambda agent: agent.vehicle_class.efficiency_charging,
        'power_em_continuous': lambda agent: agent.vehicle_class.power_em_continuous,
        'power_em_max': lambda agent: agent.vehicle_class.power_em_max,
        'power_aux_consumers': lambda agent: agent.vehicle_class.power_aux_consumers,
        'battery_cell_type': lambda agent: agent.vehicle_class.battery_cell_type,
        'vehicle_voltage': lambda agent: agent.vehicle_class.vehicle_voltage,
        'battery_voltage_min': lambda agent: agent.battery_class.pack_voltage_min,
        'battery_voltage_nom': lambda agent: agent.battery_class.pack_voltage_nom,
        'battery_voltage_max': lambda agent: agent.battery_class.pack_voltage_max,
        'n_battery_cells': lambda agent: agent.battery_class.n_cell_total,
        'n_battery_cells_serial': lambda agent: agent.battery_class.n_cell_serial,
        'n_battery_cells_parallel': lambda agent: agent.battery_class.n_cell_parallel,
        'battery_soc_min': lambda agent: agent.battery_class.soc_min,
        'battery_soc_max': lambda agent: agent.battery_class.soc_max,
        'battery_cell_capacity_nom': lambda agent: agent.battery_class.cell_capacity_nom,
        'battery_cell_voltage_nom': lambda agent: agent.battery_class.cell_voltage_nom,
        'battery_cell_voltage_min': lambda agent: agent.battery_class.cell_voltage_min,
        'battery_cell_voltage_max': lambda agent: agent.battery_class.cell_voltage_max,
        'payload_max': lambda agent: agent.vehicle_class.payload_max,
        'payload': 'payload',
        'powertrain_type': lambda agent: agent.vehicle_class.powertrain_type,
        'consumption_parametrization': 'consumption_parametrization',
        'velocity_max': lambda agent: agent.vehicle_class.velocity_max,
        'velocity_avg': 'velocity_avg',
        'height': lambda agent: agent.vehicle_class.height,
        'width': lambda agent: agent.vehicle_class.width,
        'length': lambda agent: agent.vehicle_class.length,
        'c_w': lambda agent: agent.vehicle_class.c_w,
        'c_rr': lambda agent: agent.vehicle_class.c_rr,
        'behavior_intelligence': lambda agent: agent.bet_behavior.behavior_intelligence,
        'bet_reservation_strategy': lambda agent: type(agent.bet_behavior.reservation_system).__name__ if agent.bet_behavior.reservation_system is not None else None,
        'reservation_policy': lambda agent: agent.bet_behavior.reservation_policy,
        'charging_contract': lambda agent: agent.bet_behavior.charging_contract,
        'charger_plugging_time': lambda agent: serialize_array(agent.charger_plugging_time),
        'pausing_regulation': lambda agent: serialize_array(agent.pausing_regulation),
        'soc_limits': lambda agent: serialize_array(agent.soc_limits),
        'soh': 'soh',
        'charging_duration_max': 'charging_duration_max',
        'time_planning': 'time_planning',
        'soc_planning': 'soc_planning',
        'charge_price_accept': lambda agent: serialize_array(agent.charge_price_accept),
        'charging_break_duration_accept': lambda agent: serialize_array(agent.charging_break_duration_accept),
        'waiting_duration_max': lambda agent: serialize_array(agent.waiting_duration_max),
        'origin_location': lambda agent: serialize_array(agent.origin_location),
        'destination_location': lambda agent: serialize_array(agent.destination_location),
        # 'acceleration_distribution': lambda agent: serialize_array(agent.vehicle_class.acceleration_distribution),
        'route_segments': lambda agent: serialize_array(agent.route_segments),
        
        # 'acceleration_distribution': lambda agent: serialize_array(agent.acceleration_distribution),

        # 'route_coordinates': lambda agent: serialize_array(agent.route_coordinates),
        # 'data_battery_resistance_internal': lambda agent: serialize_array(agent.data_battery_resistance_internal),
        # 'data_battery_charge_ocv': lambda agent: serialize_array(agent.data_battery_charge_ocv),
        # 'data_battery_discharge_ocv': lambda agent: serialize_array(agent.data_battery_discharge_ocv),
        # 'data_electric_machine_efficiency_map': ... (add if needed)
        # 'data_charging_curve': lambda agent: serialize_array(agent.data_charging_curve),
        # 'data_electric_machine_map': lambda agent: serialize_array(agent.data_electric_machine_map),
    }

    parking_property_reporter = {
        'position': lambda agent: serialize_array(agent.position),
        'n_parking_spots': 'n_parking_spots',
    }

    return cpo_property_reporter, bet_property_reporter, parking_property_reporter


def create_state_log_reporters():
    """Return reporter dicts that extract per-timestep BET and CPO state values for the state log."""
    bet_state_reporter = {
        # 'time': 'time_of_day',
        'start_time': 'start_time',
        'activity': 'activity',
        'arrival': 'arrival',
        'activity_goal': 'activity_goal',
        # 'position': lambda agent: serialize_array(agent.position),
        'route_state': lambda agent: serialize_array(agent.route_state),
        'traveled_distance': 'traveled_distance',
        'distance_to_destination': 'distance_to_destination',
        'time_driving_station': lambda agent: agent.hos_state.time_driving_station,
        'total_day_driving_time': lambda agent: agent.hos_state.time_driving_total,
        'time_driving': lambda agent: agent.hos_state.time_driving,
        'time_to_goal': lambda agent: agent.hos_state.time_to_goal,
        'time_parking': lambda agent: agent.hos_state.time_parking,
        'time_charging': lambda agent: agent.hos_state.time_charging,
        'time_queueing': lambda agent: agent.hos_state.time_queueing,
        'time_resting': lambda agent: agent.hos_state.time_resting,
        'time_idling': lambda agent: agent.hos_state.time_idling,
        'charging_power': 'charging_power',
        'velocity': 'velocity',
        'soc': 'soc',
        'break_stats': lambda agent: serialize_array(agent.break_stats),
        'planned_charging_stop': lambda agent: "" if agent.planned_charging_stop is None else serialize_array(agent.planned_charging_stop),
        'pausing_goal': 'pausing_goal',
        'delay_factor': 'delay_factor',
    }
        
    cpo_state_reporter = {
        # "time": "time_of_day",
        "n_cp_available": lambda agent: serialize_array(agent.n_cp_available),
        "n_queueing": 'n_queueing',
        "n_parking": 'n_parking',
        "n_arrival": 'n_arrival',
        "current_eigenconsumtion": 'current_eigenconsumtion',
        "current_charging_power": 'current_charging_power',
        "current_available_power_site": 'current_available_power_site',
        "waiting_time_approx": lambda agent: serialize_array(agent.waiting_time_approx),
        "charge_points": lambda agent: serialize_array([[cp.cp_id, cp.charger_type.value, cp.power_max, cp.power_is, cp.power_avg, cp.availability.value, cp.bet_unique_id, cp.time_charging, cp.reservability.value] for cp in agent.charge_points]),
        "queue_spots_ccs": lambda agent: serialize_array(list(agent.queue_spots_ccs)),
        "queue_spots_mcs": lambda agent: serialize_array(list(agent.queue_spots_mcs)),
        "queue_spots_lpc": lambda agent: serialize_array(list(agent.queue_spots_lpc)),
        "cpo_reserved_queue": lambda agent: serialize_array(list(agent.cpo_reserved_queue)) if hasattr(agent, "cpo_reserved_queue") else "",
        # "reservation_schedule": lambda agent: serialize_array(agent.reservation_system.reservation_schedule),
    }

    parking_state_reporter = {
        'parking_spots': lambda agent: serialize_array([list(agent.parking_spots)]),
        'parking_spots_available': 'parking_spots_available',
        'n_queueing_parking': 'n_queueing_parking',
        'n_parking': 'n_parking',
        'queue_spots_parking': lambda agent: serialize_array(list(agent.queue_spots_parking)),
    }
    
    return bet_state_reporter, cpo_state_reporter, parking_state_reporter


def model_log_reporter():
    """Return a reporter dict that extracts global model-level metrics for the model log."""
    model_reporter = {"bet_activity": "bet_activity"}
    return model_reporter


class CohortFilteredDataCollector(mesa.DataCollector):
    """DataCollector that restricts one agent type's agenttype-reporter rows to a
    caller-supplied subset of unique_ids, instead of every currently live agent of
    that type. Multi-day simulations keep previous days' stragglers alive alongside
    a new day's cohort, so collecting unfiltered would record (and later discard)
    rows for agents outside the cohort actually logged, every step, for as long as
    the cohorts overlap."""

    def __init__(self, *args, filtered_agent_type=None, cohort_ids_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._filtered_agent_type = filtered_agent_type
        self._cohort_ids_fn = cohort_ids_fn

    def _record_agenttype(self, model, agent_type):
        if agent_type is not self._filtered_agent_type:
            return super()._record_agenttype(model, agent_type)

        cohort_ids = self._cohort_ids_fn()
        rep_funcs = self.agenttype_reporters[agent_type].values()

        def get_reports(agent):
            _prefix = (agent.model.steps, agent.unique_id)
            return _prefix + tuple(rep(agent) for rep in rep_funcs)

        agents = (a for a in model.agents_by_type[agent_type] if a.unique_id in cohort_ids)
        return map(get_reports, agents)