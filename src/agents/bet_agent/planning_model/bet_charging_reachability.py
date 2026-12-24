import array
import functools
import numpy as np
import os
import sys
from abc import ABC, abstractmethod
from utils.enums import StationType

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Three "tour simulators", one per bet_vehicle_model, that walk the agent's pre-routed segments up
# to the planning horizon and return one row per station encountered (see get_reachable_station).
#
# BETChargingReachabilityBasicModel: the segment geometry (length, duration, velocity, cumulative
# distance/time, time-horizon truncation point) is pure kinematics that never depends on which
# battery model is plugged in, so that part is computed in bulk with numpy instead of a per-segment
# Python loop. SOC itself is computed by battery_model.battery_discharging_loop(), one call for the
# whole remaining route instead of one battery_discharging() call per segment - each battery model
# class (BatteryModelNominalVoltage/CRate/OCV, in battery_model.py) provides its own
# battery_discharging_loop as a numba-compiled, per-segment-looped counterpart of its own
# battery_discharging, so this works correctly for any of them without special-casing here, and a
# change to the battery physics only has to be made in battery_model.py.
#
# BETChargingReachabilityLongitudinalModel and BETChargingReachabilityAccelerationModel both drive their
# SOC calculation through power_demand_model.vehicle_model_dt, which is a per-segment Python-loop-shaped
# hot path (scalar branching for regenerative-braking cases, math.atan/sin/cos), so vectorizing
# their geometry the same way BasicModel's was would still leave that dominant per-segment cost
# unchanged - out of scope here. All three classes accept an optional stop_predicate callable and
# return as soon as a newly-appended CPO row satisfies it, instead of always simulating to the time
# horizon/route end - see get_reachable_station's docstring and _rest_stop_has_reachable_followup
# (bet_planning_heuristic.py), the caller that needs this.
from utils.virtual_corridor import corridor_rows_after_exit, route_mean_velocity

__all__ = [
    'BaseChargingReachability',
    'BETChargingReachabilityBasicModel',
    'BETChargingReachabilityLongitudinalModel',
    'BETChargingReachabilityAccelerationModel',
]


_DBG_SCANS = bool(os.environ.get('DBG_SCANS'))


class BaseChargingReachability(ABC):
    def __init__(self, agent):
        self.agent = agent  # the agent whose state we will update

    @abstractmethod
    def get_reachable_station(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, exclude_station_id=None) -> None:
        """Simulate driving along the route and return passed charging stations"""
        pass

    def _check_destination_depot_or_exit(self):
        """Return True if the agent's destination is a depot, False if it is an exit of the simulation area."""
        # Check if destination is a depot or exit of simulation area and check the final SOC if it is sufficient
        if self.agent.distance_after_exit > 0.0:
            # Destination is exit of simulation area
            return False
        else:
            # Destination is depot
            return True


def _detour_delta_soc(agent, cpo_info, soc_at_cpo, velocity):
    """SOC consumed on each detour leg: (route -> station, station -> route).

    The two legs are separate route measurements (cpo_info 6/7 in, 9/10 out - see
    build_station_map in find_cpo_along_route.py) and generally asymmetric, because the exit and
    re-entry ramps of a service area are different roads. So each leg is integrated over its own
    time at its own average speed instead of one being doubled.

    Both legs start from soc_at_cpo, the SOC at the station's route-exit point. For the return leg
    that is an approximation - the truck actually leaves with whatever it recharged - but the
    recharge is not known yet at scan time. Consumption depends only weakly on SOC, so this
    error is much smaller than the leg asymmetry it replaces.

    Each leg is integrated by the agent's own vehicle model (delta_soc_constant_speed: constant
    speed, flat terrain), the same call BehaviorModelBase.drive_to_station/drive_from_station make
    when the leg is driven, so the planned and the driven detour agree. `velocity` is the current
    mainline speed, used only as the fallback when a leg has zero measured distance.
    """
    if not agent.calculate_detour:
        return 0.0, 0.0

    legs = []
    for t_idx, d_idx in ((6, 7), (9, 10)):
        leg_time = float(cpo_info[t_idx])
        leg_distance = float(cpo_info[d_idx])
        if leg_time <= 0.0:
            legs.append(0.0)
            continue
        velocity_detour = leg_distance / leg_time if leg_distance > 0.0 else velocity
        legs.append(float(agent.power_demand_model.delta_soc_constant_speed(velocity_detour, soc_at_cpo, leg_time)))
    return legs[0], legs[1]


def _terminal_rows(reach, seg_idx, traveled_distance, current_time, soc, time_horizon):
    """The row(s) a scan appends once it has reached the end of the route, shared by the three
    scan variants (they used to carry three copies of the same block).

    Without the virtual corridor this is exactly the old single row: depot_cpo / depot_parking at
    a domestic destination (by destination_charging_enabled), exit_node at the border. With
    ``virtual_corridor_after_exit`` on and a foreign destination, the exit node is replaced by the
    corridor rows from utils.virtual_corridor.corridor_rows_after_exit: virtual public_cpo
    stations beyond the border and a depot_cpo terminal at the foreign destination or at the
    driving-time cut, whichever comes first (see that module for why). Rows beyond the planning
    horizon are dropped there, so a horizon-truncated corridor ends without a terminal, the same
    way a horizon-truncated route does.

    The corridor is integrated by the agent's own vehicle model (delta_soc_constant_speed), the
    same call _detour_delta_soc makes.
    """
    agent = reach.agent
    seg_idx = int(seg_idx)
    destination_depot = reach._check_destination_depot_or_exit()
    settings = getattr(agent, 'virtual_corridor', None)

    if not destination_depot and settings is not None and settings.after_exit:
        def discharge(soc_now, velocity, dt):
            return agent.power_demand_model.delta_soc_constant_speed(velocity, soc_now, dt)
        return corridor_rows_after_exit(
            settings=settings,
            distance_after_exit_m=float(agent.distance_after_exit),
            route_end_distance=float(traveled_distance),
            route_end_time=float(current_time),
            soc_at_end=float(soc),
            velocity=route_mean_velocity(agent.route_segments),
            # One past the last real segment: the movement model matches a planned stop by
            # seg_idx, so a virtual stop can never be "arrived at" -- the route end comes first.
            seg_idx_virtual=len(agent.route_segments),
            time_horizon=float(time_horizon),
            discharge=discharge,
        )

    if destination_depot:
        station_id = StationType.depot_cpo.value if agent.destination_charging_enabled else StationType.depot_parking.value
    else:
        station_id = StationType.exit_node.value
    return [(
        station_id,
        seg_idx,
        traveled_distance,
        current_time,
        float(soc),
        0.0,   # detour_time
        0.0,   # detour_distance
        0.0,   # delta_soc for detour
        station_id,   # type (cpo or parking_lot or else)
        0.0,   # detour_time_back
        0.0,   # detour_distance_back
        0.0,   # delta_soc for detour back
    )]


def _cached_scan(scan):
    """Memoize get_reachable_station for the duration of one simulation step.

    A scan is a pure function of the route geometry, route_cpo_info, the battery/vehicle model and the four arguments below -- nothing a planner or the reservation controller does in between two calls can change any of them. So identical arguments within one step must produce an identical list, and recomputing it is pure waste.

    Two deliberate limits:

      stop_predicate is never served or stored. Such a scan stops at the first row satisfying
      the predicate, so it is a truncated prefix, and its caller
      (_stop_has_reachable_followup) reads rows[-1] as "the row that matched" -- handing it a
      full scan would silently make it test the terminal row instead.

      The cache is dropped whenever the agent's volatile state moves. The key covers only the arguments; the acceleration model additionally reads agent.velocity and agent.traveled_distance, and all three models are only meaningful at one point in time, so (time_of_day, velocity, traveled_distance) is carried as a validity token rather than trusting the key alone. That bounds every cache entry to a single simulation step, which is exactly the scope of one planning event.

    With DBG_SCANS set, the class-level counters _scan_count (route simulations actually run)
    and _scan_served_count (calls answered from the cache) record the hit rate; they cost
    nothing when it is unset.
    """
    @functools.wraps(scan)
    def wrapper(self, planning_start_route_state=None, planning_start_soc=None,
                planning_time_horizon=None, battery_energy=None, stop_predicate=None):
        if stop_predicate is not None:
            return scan(self, planning_start_route_state, planning_start_soc,
                        planning_time_horizon, battery_energy, stop_predicate)

        agent = self.agent
        route_state = planning_start_route_state if planning_start_route_state is not None else agent.route_state
        key = (
            int(route_state[0]),
            float(route_state[4]),
            float(planning_time_horizon) if planning_time_horizon is not None else float('inf'),
            float(battery_energy) if battery_energy is not None else float(agent.vehicle_class.battery_energy_netto),
            float(planning_start_soc) if planning_start_soc is not None else float(agent.soc),
        )
        token = (agent.time_of_day, agent.velocity, agent.traveled_distance)

        cache = getattr(self, '_scan_cache', None)
        if cache is None or self._scan_cache_token != token:
            cache = self._scan_cache = {}
            self._scan_cache_token = token

        rows = cache.get(key)
        if rows is not None:
            if _DBG_SCANS:
                cls = type(self)
                cls._scan_served_count = getattr(cls, '_scan_served_count', 0) + 1
            # Rows are tuples, but the list is handed to callers that may filter or extend it
            # in place; a shallow copy keeps the cached scan immutable at negligible cost.
            return list(rows)

        if _DBG_SCANS:
            cls = type(self)
            cls._scan_count = getattr(cls, '_scan_count', 0) + 1
        rows = scan(self, planning_start_route_state, planning_start_soc,
                    planning_time_horizon, battery_energy, None)
        if rows is None:
            return rows
        cache[key] = rows
        return list(rows)

    return wrapper


class BETChargingReachabilityBasicModel(BaseChargingReachability):
    """Partially-vectorized tour simulator for the basic (constant-consumption) vehicle model:
    segment geometry and the time-horizon truncation point are
    computed in bulk with numpy (battery-model-agnostic pure kinematics); SOC integration itself is
    delegated to battery_model.battery_discharging_loop(), which every battery model class
    implements, so this works correctly for any of them without needing to special-case or
    duplicate their formula. Charging-station (CPO) fractions are sparse (<5% of segments, per
    bet_agent.py), so those are resolved with the original per-station logic (calling the scalar
    battery_discharging, same as before), seeded with the bulk-computed distance/time and the
    loop-computed SOC at the start of their segment.
    """

    def __init__(self, agent):
        super().__init__(agent)
        # route_segments is fixed for the agent's whole lifetime (set once in
        # bet_agent.py.__init__, before this constructor runs), so the bulk float64 conversion is
        # done once here rather than once per get_reachable_station call -- this method can be
        # called ~dozens of times per single planning decision (e.g. once per rest_only candidate
        # via _rest_stop_has_reachable_followup in bet_planning_heuristic.py). Concatenating the
        # array.array rows first and handing numpy one flat buffer (np.frombuffer) is ~10x faster
        # than np.asarray(list_of_array_array), which falls back to per-element Python access.
        # route_segments itself stays a list of array.array rows rather than being stored as numpy
        # directly -- see the comment in bet_agent.py.__init__: numpy's per-row view-construction
        # overhead made the single-row indexing used throughout bet_movement.py ~4x slower there.
        flat = array.array('d')
        for seg in agent.route_segments:
            flat.extend(seg)
        self._seg_arr_full = np.frombuffer(flat, dtype=np.float64).reshape(len(agent.route_segments), 9)

    @_cached_scan
    def get_reachable_station(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, stop_predicate=None) -> None:
        """stop_predicate, if given, is called with each newly-appended row (see _append_cpo_station
        for the tuple layout) as soon as it's added; the scan returns immediately once it returns
        True instead of continuing to the time horizon/route end. Used by callers like
        _rest_stop_has_reachable_followup (bet_planning_heuristic.py) that only need the first row
        satisfying some condition (e.g. station type plus SOC/HOS feasibility), not the full list -
        the predicate itself decides what "found" means, so this stays correct even when a plain
        "first station of this type" shortcut would not be (see that caller for why)."""
        planning_start_route_state = planning_start_route_state if planning_start_route_state is not None else self.agent.route_state
        time_horizon = planning_time_horizon if planning_time_horizon is not None else float('inf')

        soc0 = planning_start_soc if planning_start_soc is not None else self.agent.soc
        current_seg_idx = int(planning_start_route_state[0])
        proportion_traveled0 = planning_start_route_state[4]

        n_total = len(self.agent.route_segments)
        n = n_total - current_seg_idx
        passed_charging_stations = []
        passed_station_ids = set()

        if n <= 0:
            return passed_charging_stations

        seg_arr = self._seg_arr_full[current_seg_idx:]

        cum_dist_in = seg_arr[:, 4]
        cum_dist_out = seg_arr[:, 5]
        cum_time_in = seg_arr[:, 2]
        cum_time_out = seg_arr[:, 3]

        seg_len = cum_dist_out - cum_dist_in
        seg_dur = cum_time_out - cum_time_in
        valid = seg_len >= 1e-2  # 0.01 m threshold for minimum segment length, matches the old loop

        dur_positive = seg_dur > 0
        velocity = np.zeros(n, dtype=np.float64)
        velocity[dur_positive] = seg_len[dur_positive] / seg_dur[dur_positive]

        # Amount of distance/time actually consumed while passing through each segment: the full
        # segment for every row except the very first, which is scaled down by the
        # already-traveled proportion - but ONLY when the first segment is not itself "tiny": the
        # old loop's tiny-segment branch never looks at proportion_traveled at all, so if the
        # agent's current segment happens to be tiny, proportion_traveled is effectively discarded
        # for that segment (matched here for fidelity, however unlikely in real route data).
        dist_travel = seg_len.copy()
        time_travel = np.where(dur_positive, seg_dur, np.where(valid, 0.0, seg_dur))
        if valid[0]:
            dist_travel[0] = seg_len[0] * (1 - proportion_traveled0)
            time_travel[0] = time_travel[0] * (1 - proportion_traveled0)

        prop_at_start = np.zeros(n, dtype=np.float64)
        prop_at_start[0] = proportion_traveled0

        cum_time_end = np.cumsum(time_travel)
        cum_dist_end = np.cumsum(dist_travel)
        cum_time_start = cum_time_end - time_travel
        cum_dist_start = cum_dist_end - dist_travel

        # First (only among VALID segments, matching the old loop where only the `if segment_length
        # >= 1e-2` branch ever checks the time horizon) index whose cumulative time exceeds the
        # horizon - everything from there on is unreachable within planning_time_horizon. This is
        # pure kinematics (no soc dependency), so it can be found before running the SOC loop below.
        crossing = valid & (cum_time_end > time_horizon)
        crossing_idx = np.flatnonzero(crossing)
        idx_truncate = int(crossing_idx[0]) if crossing_idx.size else n

        # SOC at the start of each segment up to idx_truncate, via battery_discharging_loop (see class docstring and battery_model.py) instead of one battery_discharging() call per segment.
        # no_road_driving segments (ferry / sea crossing) take time and move the truck along the route, so they stay in `valid` for the kinematics -- but the truck rides across as a passenger and spends no charge, which is what bet_movement's _handle_no_road_segment implements. Only the SOC integration may skip them, hence a separate mask rather than a change to `valid`. Without this the planner bills every crossing as if it were driven, over-estimating consumption by the whole ferry.
        driving = valid & (seg_arr[:, 8] == 0.0)

        substeps = self.agent.battery_model_substeps
        power_req = self.agent.power_demand_model.power_from_consumption_array(velocity[:idx_truncate])
        cum_soc_start, soc = self.agent.battery_model.battery_discharging_loop(
            power_req, time_travel[:idx_truncate], driving[:idx_truncate], soc0, substeps)
        # `soc` is the SOC at the start of segment idx_truncate (truncated case) or at the end of
        # the route (idx_truncate == n, the call above already covered every segment).

        route_cpo_info = self.agent.route_cpo_info
        relevant_cpo_seg_idxs = sorted(
            k for k in route_cpo_info if current_seg_idx <= k < current_seg_idx + idx_truncate
        )

        for seg_idx in relevant_cpo_seg_idxs:
            i = seg_idx - current_seg_idx
            if not valid[i]:
                continue
            segment_length = seg_len[i]
            velocity_i = velocity[i]
            proportion_traveled = prop_at_start[i]
            traveled_distance_at_start = cum_dist_start[i]
            current_time_at_start = cum_time_start[i]
            soc_at_start = cum_soc_start[i]

            for cpo_info in route_cpo_info[seg_idx]:
                cpo_fraction = cpo_info[5]
                if cpo_fraction >= proportion_traveled and cpo_info[0] not in passed_station_ids:
                    distance_to_cpo = (cpo_fraction - proportion_traveled) * segment_length
                    time_to_cpo = distance_to_cpo / velocity_i if velocity_i > 0 else 0.0
                    self._append_cpo_station(
                        seg_idx, cpo_info, soc_at_start, velocity_i, time_to_cpo,
                        traveled_distance_at_start + distance_to_cpo,
                        current_time_at_start + time_to_cpo,
                        passed_charging_stations, passed_station_ids)
                    if stop_predicate is not None and stop_predicate(passed_charging_stations[-1]):
                        return passed_charging_stations

        if idx_truncate < n:
            # Partial traversal of the segment where the time horizon is exceeded.
            i = idx_truncate
            segment_length = seg_len[i]
            velocity_i = velocity[i]
            proportion_traveled = prop_at_start[i]
            traveled_distance_at_start = cum_dist_start[i]
            current_time_at_start = cum_time_start[i]
            soc_at_start = soc  # SOC at the start of segment idx_truncate, per the loop above

            time_available = time_horizon - current_time_at_start
            distance_driven = velocity_i * time_available

            cpo_list = route_cpo_info.get(current_seg_idx + i)
            if cpo_list:
                for cpo_info in cpo_list:
                    cpo_fraction = cpo_info[5]
                    if proportion_traveled <= cpo_fraction <= proportion_traveled + distance_driven / segment_length and cpo_info[0] not in passed_station_ids:
                        distance_to_cpo = (cpo_fraction - proportion_traveled) * segment_length
                        time_to_cpo = distance_to_cpo / velocity_i if velocity_i > 0 else 0.0
                        self._append_cpo_station(
                            current_seg_idx + i, cpo_info, soc_at_start, velocity_i, time_to_cpo,
                            traveled_distance_at_start + distance_to_cpo,
                            current_time_at_start + time_to_cpo,
                            passed_charging_stations, passed_station_ids)
                        if stop_predicate is not None and stop_predicate(passed_charging_stations[-1]):
                            return passed_charging_stations
            # else: no CPO on the partial segment - the old loop still advances soc by the
            # available time, but does not use that soc afterward (the function returns right
            # after breaking out of the loop), so it is not needed here.
            return passed_charging_stations

        # Reached the end of the route within the time horizon - report the destination. `soc` is
        # already the final SOC here: idx_truncate == n means the loop above ran over every
        # segment (range(idx_truncate) == range(n)).
        last_i = n - 1
        seg_idx = current_seg_idx + last_i
        traveled_distance = cum_dist_end[last_i]
        current_time = cum_time_end[last_i]

        passed_charging_stations.extend(_terminal_rows(self, seg_idx, traveled_distance, current_time, soc, time_horizon))
        return passed_charging_stations

    def _append_cpo_station(self, seg_idx, cpo_info, soc, velocity, time_to_cpo,
                             traveled_distance_to_cpo, time_along_route_to_cpo,
                             passed_charging_stations, passed_station_ids):
        delta_soc = self.agent.power_demand_model.delta_soc_constant_speed(velocity, soc, time_to_cpo)
        soc_at_cpo = soc + delta_soc

        delta_soc_detour, delta_soc_detour_back = self._detour_delta_soc(cpo_info, soc_at_cpo, velocity)

        passed_charging_stations.append((
            cpo_info[0],
            seg_idx,
            traveled_distance_to_cpo,
            time_along_route_to_cpo,
            float(soc_at_cpo),
            float(cpo_info[6]),               # detour_time, route -> station
            float(cpo_info[7]),               # detour_distance, route -> station
            float(delta_soc_detour),          # delta_soc for that leg
            cpo_info[8],                      # type (cpo or parking_lot)
            float(cpo_info[9]),               # detour_time_back, station -> route
            float(cpo_info[10]),              # detour_distance_back, station -> route
            float(delta_soc_detour_back),     # delta_soc for that leg
        ))
        passed_station_ids.add(cpo_info[0])

    def _detour_delta_soc(self, cpo_info, soc_at_cpo, velocity):
        return _detour_delta_soc(self.agent, cpo_info, soc_at_cpo, velocity)


class BETChargingReachabilityLongitudinalModel(BaseChargingReachability):
    @_cached_scan
    def get_reachable_station(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, stop_predicate=None) -> None:
        """Simulate driving with a power-based (no acceleration) model and return all reachable charging stations.

        stop_predicate, if given, is called with each newly-appended row as soon as it's added; the
        scan returns immediately once it returns True instead of continuing to traverse the remaining
        segments (see BETChargingReachabilityBasicModel.get_reachable_station's docstring)."""
        # Use provided values or fall back to agent state
        planning_start_route_state = planning_start_route_state if planning_start_route_state is not None else self.agent.route_state
        time_horizon = planning_time_horizon if planning_time_horizon is not None else float('inf')

        # Driving simulation with vehicle longitudinal model neglecting acceleration and segment wise energy consumption
        frontal_area = self.agent.vehicle_class.height * self.agent.vehicle_class.width     # Frontal area (m²)
        rho_air = self.agent.model.rho_air                # Air density (kg/m³)
        gravitational_acc = self.agent.model.g_force      # Gravitational acceleration (m/s^2)
        soc = planning_start_soc if planning_start_soc is not None else self.agent.soc  # Initialize SOC
        passed_charging_stations = []  # Track all passed charging stations: (station_id, seg_idx, dist_along_route, time_along_route, soc)
        passed_station_ids = set()  # Track station IDs to avoid duplicates
        traveled_distance = 0.0
        current_time = 0.0
        current_seg_idx = int(planning_start_route_state[0])
        proportion_traveled = planning_start_route_state[4]

        # Process segments sequentially
        for seg_idx in range(current_seg_idx, len(self.agent.route_segments)):
            segment = self.agent.route_segments[seg_idx]
            segment_length = segment[5] - segment[4]  # end_dist - start_dist
            if segment[8]:  # no_road_driving (ferry / sea crossing)
                # The truck rides across as a passenger: time passes and the route advances, but no
                # charge is spent. That is what bet_movement._handle_no_road_segment implements
                # ("soc ... intentionally not updated"), so the scan has to match it -- billing the
                # crossing as driving would over-estimate consumption by the whole ferry and make
                # the planner insert charging stops the truck does not need.
                ferry_duration = segment[3] - segment[2]
                if seg_idx == current_seg_idx:
                    # route_state[4] is the elapsed fraction of the ferry's duration, not distance
                    ferry_duration *= (1 - proportion_traveled)
                    ferry_distance = segment_length * (1 - proportion_traveled)
                else:
                    ferry_distance = segment_length
                proportion_traveled = 0.0
                if current_time + ferry_duration > time_horizon:
                    break
                traveled_distance += ferry_distance
                current_time += ferry_duration
            elif segment_length >= 1e-1:   # 0.1 m threshold for minimum segment length
                velocity = segment_length / (segment[3] - segment[2]) if (segment[3] - segment[2]) > 0 else 0.0
                segment_elevation_grade = np.arctan((segment[7] - segment[6]) / (segment[5] - segment[4])) if (segment[5] - segment[4]) > 0 else 0.0

                # Calculate remaining length and time for current segment
                if seg_idx == current_seg_idx:
                    remaining_time = (segment_length * (1 - proportion_traveled)) / velocity if velocity > 0 else 0.0
                else:
                    remaining_time = segment_length / velocity if velocity > 0 else 0.0
                    proportion_traveled = 0.0

                # Check if max driving time is exceeded
                if current_time + remaining_time > time_horizon:
                    # Calculate how far one can travel in the remaining time
                    time_available = time_horizon - current_time
                    _, delta_soc_available, distance_driven = self.agent.power_demand_model.vehicle_model_dt(
                        velocity_is=velocity,
                        soc=soc,
                        velocity_target=None,
                        acceleration=0.0,
                        elevation_grade=segment_elevation_grade,
                        dt=time_available
                    )

                    # Station indices: 0=id, 1=lat, 2=lon, 3=dist_along_route, 4=time_along_route_s, 5=fraction_on_segment
                    # Check for CPOs on this partial segment
                    if self.agent.route_cpo_info.get(seg_idx):
                        for cpo_info in self.agent.route_cpo_info.get(seg_idx):
                            cpo_fraction = cpo_info[5]
                            if proportion_traveled <= cpo_fraction <= proportion_traveled + distance_driven / segment_length:
                                if cpo_info[0] not in passed_station_ids:
                                    # Calculate SOC at this CPO
                                    # As the consumption per km is constant on the whole segment -> linear correlation to the SOC
                                    distance_to_cpo = (cpo_fraction - proportion_traveled) * segment_length
                                    time_to_cpo = distance_to_cpo / velocity if velocity > 0 else 0.0
                                    _, delta_soc, _ = self.agent.power_demand_model.vehicle_model_dt(
                                        velocity_is=velocity,
                                        soc=soc,
                                        velocity_target=None,
                                        acceleration=0.0,
                                        elevation_grade=segment_elevation_grade,
                                        dt=time_to_cpo
                                    )

                                    soc_at_cpo = soc + delta_soc

                                    # SOC for both detour legs (route -> station, station -> route); they are
                                    # separate measurements and asymmetric, so neither is a doubling of the other.
                                    delta_soc_detour, delta_soc_detour_back = _detour_delta_soc(
                                        self.agent, cpo_info, soc_at_cpo, velocity)

                                    passed_charging_stations.append((
                                        cpo_info[0],
                                        seg_idx,
                                        traveled_distance + distance_to_cpo,    #distance_to_cpo,    # cpo_info[3] - planning_start_distance_along_route,
                                        current_time + time_to_cpo,              #time_to_cpo,        #cpo_info[4] - planning_start_time_along_route,
                                        float(soc_at_cpo),
                                        float(cpo_info[6]),         # detour_time, route -> station
                                        float(cpo_info[7]),         # detour_distance, route -> station
                                        float(delta_soc_detour),    # delta_soc for that leg
                                        cpo_info[8],                 # station type
                                        float(cpo_info[9]),         # detour_time_back, station -> route
                                        float(cpo_info[10]),         # detour_distance_back, station -> route
                                        float(delta_soc_detour_back),    # delta_soc for that leg
                                    ))
                                    passed_station_ids.add(cpo_info[0])
                                    if stop_predicate is not None and stop_predicate(passed_charging_stations[-1]):
                                        return passed_charging_stations
                    else:
                        soc += delta_soc_available
                    break

                # Check for CPOs on this segment
                if self.agent.route_cpo_info.get(seg_idx):
                    for cpo_info in self.agent.route_cpo_info.get(seg_idx):
                        cpo_fraction = cpo_info[5]
                        if cpo_fraction >= proportion_traveled:
                            if cpo_info[0] not in passed_station_ids:
                                # Calculate SOC at this CPO
                                # As the consumption per km is constant on the whole segment -> linear correlation to the SOC
                                distance_to_cpo = (cpo_fraction - proportion_traveled) * segment_length
                                time_to_cpo = distance_to_cpo / velocity if velocity > 0 else 0.0
                                _, delta_soc, distance_driven = self.agent.power_demand_model.vehicle_model_dt(
                                    velocity_is=velocity,
                                    soc=soc,
                                    velocity_target=None,
                                    acceleration=0.0,
                                    elevation_grade=segment_elevation_grade,
                                    dt=time_to_cpo,
                                )

                                soc_at_cpo = soc + delta_soc
                                # soc_at_cpo = soc - delta_soc * (distance_driven - distance_to_cpo) / distance_driven

                                # SOC for both detour legs (route -> station, station -> route); they are
                                # separate measurements and asymmetric, so neither is a doubling of the other.
                                delta_soc_detour, delta_soc_detour_back = _detour_delta_soc(
                                    self.agent, cpo_info, soc_at_cpo, velocity)

                                passed_charging_stations.append((
                                    cpo_info[0],
                                    seg_idx,
                                    traveled_distance + distance_to_cpo,    #distance_to_cpo,
                                    current_time + time_to_cpo,              #time_to_cpo,
                                    float(soc_at_cpo),
                                    float(cpo_info[6]),         # detour_time, route -> station
                                    float(cpo_info[7]),         # detour_distance, route -> station
                                    float(delta_soc_detour),    # delta_soc for that leg
                                    cpo_info[8],                 # type (cpo or parking_lot or else)
                                    float(cpo_info[9]),         # detour_time_back, station -> route
                                    float(cpo_info[10]),         # detour_distance_back, station -> route
                                    float(delta_soc_detour_back),    # delta_soc for that leg
                                ))
                                passed_station_ids.add(cpo_info[0])
                                if stop_predicate is not None and stop_predicate(passed_charging_stations[-1]):
                                    return passed_charging_stations

                # Advance past this whole segment regardless of whether it had CPOs on it -
                # candidates above are recorded relative to traveled_distance/current_time as they
                # were at the START of this segment, so skipping this update (as if the segment
                # never happened) would leave every later segment's distance/time/SOC understated
                # by this segment's length.
                _, delta_soc, distance_driven = self.agent.power_demand_model.vehicle_model_dt(
                    velocity_is=velocity,
                    soc=soc,
                    velocity_target=None,
                    acceleration=0.0,
                    elevation_grade=segment_elevation_grade,
                    dt=remaining_time,
                )
                soc += delta_soc
                traveled_distance += distance_driven
                current_time += remaining_time
            else:
                traveled_distance += segment_length
                current_time += segment[3] - segment[2]

            # Check if this is the last segment
            if seg_idx == len(self.agent.route_segments) - 1:
                # Destination depot / exit node -- or, on a corridor tour, the virtual stations
                # beyond the border and their terminal (see _terminal_rows).
                passed_charging_stations.extend(_terminal_rows(
                    self, seg_idx, traveled_distance, current_time, soc, time_horizon))
                break

        return passed_charging_stations


class BETChargingReachabilityAccelerationModel(BaseChargingReachability):
    ## Not validated and under construction, but for convenience already included here
    @_cached_scan
    def get_reachable_station(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, stop_predicate=None) -> None:
        """Simulate driving with full longitudinal dynamics and return all reachable charging stations.

        stop_predicate, if given, is called with each newly-appended row as soon as it's added; the
        scan returns immediately once it returns True instead of continuing to traverse the remaining
        route (see BETChargingReachabilityBasicModel.get_reachable_station's docstring)."""
        # Use provided values or fall back to agent state
        planning_start_route_state = planning_start_route_state if planning_start_route_state is not None else self.agent.route_state

        t_rem = planning_time_horizon if planning_time_horizon is not None else float('inf')
        frontal_area = self.agent.vehicle_class.height * self.agent.vehicle_class.width     # Frontal area (m²)
        rho_air = self.agent.model.rho_air                # Air density (kg/m³)
        gravitational_acc = self.agent.model.g_force      # Gravitational acceleration (m/s^2)
        soc = planning_start_soc if planning_start_soc is not None else self.agent.soc  # Initialize SOC
        passed_charging_stations = []  # Track all passed charging stations: (station_id, seg_idx, dist_along_route, time_along_route, soc)
        passed_station_ids = set()  # Track station IDs to avoid duplicates
        traveled_distance = 0.0
        traveled_distance_planning_start = self.agent.traveled_distance
        current_time = 0.0
        seg_idx = int(planning_start_route_state[0])
        proportion_traveled = planning_start_route_state[4]
        velocity = self.agent.velocity  # Initialize velocity
        epsilon = 1e-3

        while t_rem > 0:
            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]

            if seg[8]:  # no_road_driving (ferry / sea crossing)
                ferry_duration = seg[3] - seg[2]
                ferry_geo_dist = seg[5] - seg[4]
                dt_ferry = min(t_rem, ferry_duration) if ferry_duration > 0 else 0.0
                t_rem -= dt_ferry
                current_time += dt_ferry
                traveled_distance += ferry_geo_dist
                seg_idx += 1
                if seg_idx >= len(self.agent.route_segments):
                    break
                continue

            seg_length = seg[5] - seg[4]
            seg_vel = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            elevation_grade = np.arctan((seg[7] - seg[6]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0

            if self.agent.route_cpo_info.get(seg_idx):
                # Default: assume no station on segment (or none ahead)
                dist_target = seg[5] - traveled_distance_planning_start
                has_station = False
                chosen_cpo_info = None
                for cpo_info in self.agent.route_cpo_info.get(seg_idx):
                    cpo_fraction = cpo_info[5]
                    if proportion_traveled <= cpo_fraction:
                        if cpo_info[0] not in passed_station_ids:
                            dist_station = seg[4] + (seg[5] - seg[4]) * cpo_fraction - traveled_distance_planning_start
                            dist_target = dist_station
                            has_station = True
                            chosen_cpo_info = cpo_info
                            break
            else:
                dist_target = seg[5] - traveled_distance_planning_start
                has_station = False

            remaining = dist_target - traveled_distance

            if seg_vel <= 0.0:
                seg_idx += 1
                if seg_idx >= len(self.agent.route_segments):
                    traveled_distance = seg[5] - traveled_distance_planning_start
                    proportion_traveled = 1.0
                    velocity = 0.0
                    break
                else:
                    traveled_distance = seg[5] - traveled_distance_planning_start
                    proportion_traveled = float((traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                    # continue with remaining t_rem
                    if t_rem <= 0.0:
                        break
                    continue

            dt_possible = remaining / velocity if velocity > 0 else t_rem

            # Check if in "Cruise-Control" (velocity_is == velocity_target)
            if abs(velocity - seg_vel) <= 0.001 and dist_target > 0.0:
                dt = min(t_rem, dt_possible)
                acc = 0.0
            else:
                # Substepping for acceleration/deceleration phases
                dt = min(t_rem, self.agent.vehicle_model_simulation_stepsize, dt_possible)
                acc = self.agent.power_demand_model.get_avg_acc_for_speed(self.agent.vehicle_class.acceleration_distribution, velocity, np.sign(seg_vel - velocity))

            velocity, delta_soc, traveled_distance_step = self.agent.power_demand_model.vehicle_model_dt(
                velocity_is=velocity,
                soc=soc,
                velocity_target=seg_vel,
                acceleration=acc,
                elevation_grade=elevation_grade,
                dt=dt,
            )

            traveled_distance += traveled_distance_step
            current_time += dt
            soc += delta_soc
            t_rem -= dt

            if dist_target - traveled_distance <= epsilon: # or seg_vel == 0.0:
                # already at the target: treat as arrival
                if has_station and chosen_cpo_info is not None:
                    soc_at_cpo = float(soc)
                    proportion_traveled = chosen_cpo_info[5]
                    station_seg_idx = seg_idx  # segment the station actually sits on, before advancing the search
                    seg_idx += 1

                    # SOC for both detour legs (route -> station, station -> route); they are
                    # separate measurements and asymmetric, so neither is a doubling of the other.
                    # chosen_cpo_info, not cpo_info: cpo_info is the loop's last-seen station and
                    # is not necessarily the one being appended here.
                    delta_soc_detour, delta_soc_detour_back = _detour_delta_soc(
                        self.agent, chosen_cpo_info, soc_at_cpo, velocity)

                    passed_charging_stations.append((
                        chosen_cpo_info[0],
                        station_seg_idx,
                        traveled_distance,  #distance_to_cpo,
                        # Mainline arrival time at the station's route-exit point, matching what the other builders record. The detour itself is not folded in here - it is carried by the detour_time/detour_time_back columns instead.
                        current_time,                #time_to_cpo,
                        soc_at_cpo,
                        float(chosen_cpo_info[6]),  # detour_time, route -> station
                        float(chosen_cpo_info[7]),  # detour_distance, route -> station
                        float(delta_soc_detour),    # delta_soc for that leg
                        chosen_cpo_info[8],          # station type
                        float(chosen_cpo_info[9]),  # detour_time_back, station -> route
                        float(chosen_cpo_info[10]),  # detour_distance_back, station -> route
                        float(delta_soc_detour_back),    # delta_soc for that leg
                    ))
                    passed_station_ids.add(chosen_cpo_info[0])
                    if stop_predicate is not None and stop_predicate(passed_charging_stations[-1]):
                        return passed_charging_stations
                    continue
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments) - 1:
                        seg_idx = min(seg_idx, len(self.agent.route_segments) - 1)  # clamp: stored seg_idx must stay a valid route_segments index
                        proportion_traveled = 1.0
                        # Destination depot / exit node -- or, on a corridor tour, the virtual
                        # stations beyond the border and their terminal (see _terminal_rows).
                        # t_rem is the horizon still unspent, so the absolute horizon is
                        # current_time + t_rem.
                        passed_charging_stations.extend(_terminal_rows(
                            self, seg_idx, traveled_distance, current_time, soc, current_time + t_rem))
                        break
                    else:
                        proportion_traveled = float((traveled_distance - self.agent.route_segments[seg_idx][4] - traveled_distance_planning_start) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                        if t_rem <= 0:
                            break
                        continue

        return passed_charging_stations
