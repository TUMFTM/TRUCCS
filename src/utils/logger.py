import array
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


class _EnumEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, array.array):
            return list(obj)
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


# Set LOG_SERIALIZE_VERIFY=1 to make every serialize_memo cache hit re-encode its value and
# assert the result is byte-identical to the string it is about to reuse. Intended for a full
# verification run after adding or changing a state-log reporter, not for production runs.
_SERIALIZE_VERIFY = bool(os.environ.get('LOG_SERIALIZE_VERIFY'))


def _normalize(x):
    """Plain-Python form of a reporter value -- exactly what gets JSON-encoded below.

    Split out of serialize_array so serialize_memo can compare normalized values instead of
    re-encoding them. Containers are copied, one level deep, so a cached snapshot can never
    alias a container the simulation goes on to mutate in place: that would make the memo
    report "unchanged" for ever and silently freeze the column. One level is enough for every
    reporter today (charge_points and parking_spots are the only nested ones, and both build
    their inner lists fresh on each call) -- LOG_SERIALIZE_VERIFY is what catches a future
    reporter that nests deeper.
    """
    if isinstance(x, np.ndarray):
        return x.tolist()                       # already a fresh nested structure
    if isinstance(x, (list, tuple, deque)):
        out = list(x)
        for i, item in enumerate(out):
            if type(item) is list:
                out[i] = item.copy()
        return out
    if _dc.is_dataclass(x) and not isinstance(x, type):
        return _astuple_fast(x)                 # flat by contract: primitives and enums only
    return x


def _dumps(value):
    """JSON-encode an already-normalized value.

    The empty-list shortcut is worth its line: measured over a one-day run, 52% of all
    serialize calls are on an empty container, and json.dumps([]) costs ~0.74 us against
    ~0.04 us for returning the literal. The output is identical.
    """
    if type(value) is list and not value:
        return "[]"
    return json.dumps(value, cls=_EnumEncoder)


def serialize_array(x):
    """Serialize a numpy array, list, tuple, deque, or dataclass to a JSON string."""
    return _dumps(_normalize(x))


def serialize_memo(agent, key, x):
    """serialize_array(x) for a state-log reporter, reusing this agent's previous string when
    the value has not changed since its last collect.

    State-log values are overwhelmingly static between consecutive collects -- measured over a
    one-day run, 99.6-100% unchanged for every list-valued CPO/parking reporter and 75-99.8%
    for the BET ones -- and comparing normalized values is much cheaper than re-encoding them.
    A hit costs 4-8x less than the encode it replaces; a miss costs between nothing and 17%
    extra, so this pays as long as more than roughly a fifth of values are unchanged.

    It is an equality check rather than a dirty flag, so a value that did change simply misses
    and is re-encoded: no path can emit a stale string.

    Returning the *same* string object on a hit matters as much as the time saved. json.dumps
    allocates a fresh string every call and the collector retains those until the next flush,
    so identical values used to cost one object per agent per step; now they share one. Over a
    one-day 60-BET run that is ~2.1 GB of duplicate strings against ~1.5 MB retained here.

    The cache lives on the agent, so it is dropped with the agent -- each day's new BET cohort
    starts empty -- and it is sized by agents x reporters, not by run length.
    """
    value = _normalize(x)
    cache = getattr(agent, '_log_serial_cache', None)
    if cache is None:
        cache = agent._log_serial_cache = {}
    cached = cache.get(key)
    if cached is not None and cached[0] == value:
        if _SERIALIZE_VERIFY and _dumps(value) != cached[1]:
            raise AssertionError(
                f"serialize_memo reused a stale string for {key!r} on agent {agent.unique_id}")
        return cached[1]
    serialized = _dumps(value)
    cache[key] = (value, serialized)
    return serialized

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
        'cpo_booking_logic': lambda agent: agent.cpo_behavior.cpo_booking_logic,
        'reservation_strategy': lambda agent: type(agent.reservation_controller).__name__ if agent.reservation_controller is not None else None,
        'reservation_misuse_policy': lambda agent: agent.cpo_behavior.reservation_misuse_policy,
        'reservation_assignment_policy': lambda agent: agent.cpo_behavior.reservation_assignment_policy,
        'cpo_energy_management': lambda agent: agent.cpo_behavior.cpo_energy_management,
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
        'booking_logic': lambda agent: agent.bet_behavior.booking_logic,
        'bet_reservation_strategy': lambda agent: type(agent.bet_behavior.reservation_system).__name__ if agent.bet_behavior.reservation_system is not None else None,
        'reservation_policy': lambda agent: agent.bet_behavior.reservation_policy,
        'charging_contract': lambda agent: agent.bet_behavior.charging_contract,
        'charger_plugging_time': lambda agent: serialize_array(agent.charger_plugging_time),
        'pausing_regulation': lambda agent: serialize_array(agent.pausing_regulation),
        'soc_limits': lambda agent: serialize_array(agent.soc_limits),
        'soh': 'soh',
        'soc_planning': 'soc_planning',
        'charge_price_accept': lambda agent: serialize_array(agent.charge_price_accept),
        'waiting_duration_max': lambda agent: serialize_array(agent.waiting_duration_max),
        'origin_location': lambda agent: serialize_array(agent.origin_location),
        'destination_location': lambda agent: serialize_array(agent.destination_location),
        # 'acceleration_distribution': lambda agent: serialize_array(agent.vehicle_class.acceleration_distribution),
        'route_segments': lambda agent: serialize_array(agent.route_segments),
        'route_cpo_info': lambda agent: serialize_array(agent.route_cpo_info),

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


def create_state_log_reporters(bet_columns: list | None = None):
    """Return reporter dicts that extract per-timestep BET and CPO state values for the state log.

    bet_columns: if given, restrict the returned BET reporter to just these keys, skipping
    collection/serialization/writing of the rest (e.g. to avoid the cost of the serialize_array
    fields like route_state/break_stats when a caller only needs a couple of scalar columns).
    None (default) returns every field, unchanged.
    """
    bet_state_reporter = {
        # 'time': 'time_of_day',
        'start_time': 'start_time',
        'activity': 'activity',
        'activity_goal': 'activity_goal',
        # 'position': lambda agent: serialize_array(agent.position),
        'route_state': lambda agent: serialize_memo(agent, 'route_state', agent.route_state),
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
        'break_stats': lambda agent: serialize_memo(agent, 'break_stats', agent.break_stats),
        'planned_charging_stop': lambda agent: "" if agent.planned_charging_stop is None else serialize_memo(agent, 'planned_charging_stop', agent.planned_charging_stop),
        'planning_status': 'last_planning_status',
        'plan_n_stops': 'last_plan_n_stops',
        'plan_next_station': 'last_plan_next_station',
        'plan_next_break': 'last_plan_next_break',
        'plan_next_time': 'last_plan_next_time',
        'delay_factor': 'delay_factor',
    }

    if bet_columns is not None:
        unknown = set(bet_columns) - bet_state_reporter.keys()
        if unknown:
            raise ValueError(f"Unknown bet_state_log column(s): {sorted(unknown)}. "
                              f"Valid columns: {sorted(bet_state_reporter.keys())}")
        bet_state_reporter = {k: v for k, v in bet_state_reporter.items() if k in bet_columns}

    cpo_state_reporter = {
        # "time": "time_of_day",
        "n_cp_available": lambda agent: serialize_memo(agent, "n_cp_available", agent.n_cp_available),
        "n_queueing": 'n_queueing',
        "n_parking": 'n_parking',
        "n_arrival": 'n_arrival',
        "current_eigenconsumtion": 'current_eigenconsumtion',
        "current_charging_power": 'current_charging_power',
        "current_available_power_site": 'current_available_power_site',
        "waiting_time_approx": lambda agent: serialize_memo(agent, "waiting_time_approx", agent.waiting_time_approx),
        "charge_points": lambda agent: serialize_memo(agent, "charge_points", [[cp.cp_id, cp.charger_type.value, cp.power_max, cp.power_is, cp.power_avg, cp.availability.value, cp.bet_unique_id, cp.time_charging, cp.reservability.value] for cp in agent.charge_points]),
        # The deques go in unwrapped: _normalize copies them anyway, so the list() these used to
        # build was a second copy. cpo_reserved_queue keeps its list() -- it is a set, which
        # _normalize deliberately does not handle (JSON has no set, and the ordering has to stay
        # the caller's explicit choice).
        "queue_spots_ccs": lambda agent: serialize_memo(agent, "queue_spots_ccs", agent.queue_spots_ccs),
        "queue_spots_mcs": lambda agent: serialize_memo(agent, "queue_spots_mcs", agent.queue_spots_mcs),
        "queue_spots_lpc": lambda agent: serialize_memo(agent, "queue_spots_lpc", agent.queue_spots_lpc),
        "cpo_reserved_queue": lambda agent: serialize_memo(agent, "cpo_reserved_queue", list(agent.cpo_reserved_queue)) if hasattr(agent, "cpo_reserved_queue") else "",
        # A CPO runs its own parking lot -- same deque, same assign_spots, same waiting-time
        # estimate as a PARKING agent -- but only n_parking above was ever reported, so its queue
        # and capacity were invisible in the output while CPO sites hold 16771 of the network's
        # spots against 30545 at public lots. Mirrors the parking_state_reporter entries below so
        # the two lot types can be analysed with the same code.
        "n_queueing_parking": 'n_queueing_parking',
        "parking_spots_available": 'parking_spots_available',
        "parking_spots": lambda agent: serialize_memo(agent, "parking_spots", [list(agent.parking_spots)]),
        "queue_spots_parking": lambda agent: serialize_memo(agent, "queue_spots_parking", agent.queue_spots_parking),
        "waiting_time_approx_parking": 'waiting_time_approx_parking',
        # "reservation_schedule": lambda agent: serialize_array(agent.reservation_system.reservation_schedule),
    }

    parking_state_reporter = {
        'parking_spots': lambda agent: serialize_memo(agent, 'parking_spots', [list(agent.parking_spots)]),
        'parking_spots_available': 'parking_spots_available',
        'n_queueing_parking': 'n_queueing_parking',
        'n_parking': 'n_parking',
        'queue_spots_parking': lambda agent: serialize_memo(agent, 'queue_spots_parking', agent.queue_spots_parking),
    }
    
    return bet_state_reporter, cpo_state_reporter, parking_state_reporter


def create_model_log_reporters(model):
    """Return reporter dicts for the two model-level BET activity logs: one restricted to
    the log day's own cohort (model_reporter/model_log), one across every currently live BET
    agent including day-1 stragglers (day_activity_reporter/day_activity_log). The actual
    per-activity counting (compute_bet_activity/compute_bet_activity_all) stays on the model
    itself, since it caches accumulator state on the model instance."""
    model_reporter = {"Step": lambda m: m.steps, "bet_activity": model.compute_bet_activity}
    day_activity_reporter = {"Step": lambda m: m.steps, "bet_activity_all": model.compute_bet_activity_all}
    return model_reporter, day_activity_reporter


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