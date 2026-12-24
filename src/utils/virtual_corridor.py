"""Virtual charging corridor beyond the simulation-area boundary.

Routes of cross-border tours are cut at the border. Without the corridor the exit node is the end of the plan, so the breaks and charges a truck needs shortly after the border are never planned and stations near the border are underused. The corridor adds uncapacitated virtual stations at a fixed spacing beyond the border (and before it for entering trucks), following the assumption of Speth et al. (2025, Transp. Res. A 193, 104383). The chain is cut after ``virtual_corridor_max_driving_time_h`` of driving.

A virtual station is a row in the planner's station list of type ``StationType.public_cpo`` with an id below ``VIRTUAL_STATION_ID_BASE``. Planners resolve it to the shared :class:`VirtualStation` object, which provides the CPO attributes they read (plug counts, powers, prices, waiting times) from the config. Virtual stops are only planned, never executed: the truck leaves the simulation at its route end first.

The plan of a corridor tour ends at the foreign destination or at the cut point of the chain. Both are typed ``depot_cpo``, so ``soc_exit`` is not applied on these tours.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from utils.enums import StationType

# Virtual station ids are VIRTUAL_STATION_ID_BASE - k for the k-th station beyond the border
# (k >= 1). Anything at or below the base is virtual; the real sentinels (-1/-2/-3 for
# depot/exit rows) and every CPO/parking id (positive) stay well clear of it.
VIRTUAL_STATION_ID_BASE = -1000

# An "uncapacitated" station: enough plugs and spots that no planner ever sees them as scarce.
_UNCAPACITATED = 10_000

# Default for virtual_corridor_waiting_time when the key is missing or ~: the 75th percentile of the
# real network's published waits, per charger type (see parse_virtual_waiting_time).
WAITING_TIME_DEFAULT = 'p75'

_PERCENTILE_RE = re.compile(r'^p(\d+(?:\.\d+)?)$')


def parse_virtual_waiting_time(value):
    """Parse the config value ``virtual_corridor_waiting_time``.

    Args:
        value: A number or a list ``[CCS, MCS, LPC]`` for a fixed wait in minutes, ``'mean'`` for the mean published wait of the real network, ``'p<q>'`` (e.g. ``'p75'``) for its q-th percentile, or None for ``WAITING_TIME_DEFAULT``.

    Returns:
        A tuple ``(fixed_s, percentile, is_mean)`` of which exactly one is set: the fixed waits in seconds as an array of three, the percentile as a float, or True for the mean.

    Raises:
        ValueError: If the value has none of the accepted forms.
    """
    if value is None:
        value = WAITING_TIME_DEFAULT
    if isinstance(value, str):
        text = value.strip().lower()
        if text == 'mean':
            return None, None, True
        m = _PERCENTILE_RE.match(text)
        if m and 0.0 <= float(m.group(1)) <= 100.0:
            return None, float(m.group(1)), False
        raise ValueError("virtual_corridor_waiting_time must be minutes (one number or [CCS, MCS, LPC]), "
                         f"'mean', or 'p<0-100>' such as 'p75'; got {value!r}.")
    if isinstance(value, bool):
        raise ValueError(f"virtual_corridor_waiting_time must not be a boolean, got {value!r}.")
    if isinstance(value, (int, float)):
        return np.full(3, float(value) * 60.0), None, False
    try:
        fixed = [float(w) * 60.0 for w in value]
    except TypeError:
        raise ValueError(f"virtual_corridor_waiting_time: unsupported value {value!r}.") from None
    if len(fixed) != 3:
        raise ValueError("virtual_corridor_waiting_time as a list must have three entries [CCS, MCS, LPC] (minutes).")
    return np.asarray(fixed, dtype=float), None, False


def is_virtual_station_id(station_id) -> bool:
    """Return True if ``station_id`` is the id of a virtual corridor station."""
    try:
        return int(station_id) <= VIRTUAL_STATION_ID_BASE
    except (TypeError, ValueError):
        return False


def virtual_station_id(k: int) -> int:
    """Return the id of the k-th virtual station of a corridor (k starts at 1)."""
    return VIRTUAL_STATION_ID_BASE - int(k)


@dataclass(frozen=True)
class CorridorSettings:
    """Corridor parameters of a run, parsed once from the config.

    Attributes:
        after_exit: Plan past the exit node over virtual stations.
        before_entry: Plan the last driving day before entry over virtual stations.
        spacing_m: Distance between virtual stations in metres.
        max_driving_time_s: Driving time after which the corridor is cut, in seconds.
    """
    after_exit: bool
    before_entry: bool
    spacing_m: float
    max_driving_time_s: float

    @property
    def enabled(self) -> bool:
        """True if the corridor is active on at least one side."""
        return self.after_exit or self.before_entry

    @classmethod
    def from_config(cls, config) -> "CorridorSettings | None":
        """Build the settings from the model config.

        Returns:
            The settings, or None if both ``virtual_corridor_after_exit`` and
            ``virtual_corridor_before_entry`` are off.

        Raises:
            ValueError: If the spacing or the maximum driving time is not positive.
        """
        after_exit = bool(config.get('virtual_corridor_after_exit', False))
        before_entry = bool(config.get('virtual_corridor_before_entry', False))
        if not (after_exit or before_entry):
            return None
        spacing_km = float(config.get('virtual_corridor_spacing_km', 60.0))
        if spacing_km <= 0.0:
            raise ValueError(f"virtual_corridor_spacing_km must be positive, got {spacing_km!r}.")
        # Default window: the maximum consecutive driving time, i.e. one HOS break cycle.
        max_h = config.get('virtual_corridor_max_driving_time_h')
        if max_h is None:
            max_h = config['driving_time_max_without_break']
        max_h = float(max_h)
        if max_h <= 0.0:
            raise ValueError(f"virtual_corridor_max_driving_time_h must be positive, got {max_h!r}.")
        return cls(after_exit=after_exit, before_entry=before_entry,
                   spacing_m=spacing_km * 1000.0, max_driving_time_s=max_h * 3600.0)


class VirtualStation:
    """Stand-in for the CPO agent behind every virtual corridor row.

    One instance per model is shared by all virtual rows. It provides the attributes the planners
    read from a real CPO, with values that make the station uncapacitated. It has no reservation
    controller, so stops there are planned as unreserved arrivals.
    """

    def __init__(self, config, charging_price, model=None, waiting_time=None):
        """Set up the station attributes.

        Args:
            config: Model config, read for the charger powers and charger-usage flags.
            charging_price: Price per charger type ``[CCS, MCS, LPC]`` in EUR/kWh.
            model: The simulation model. Needed if the waiting time is taken from the real network.
            waiting_time: Raw ``virtual_corridor_waiting_time`` config value, see parse_virtual_waiting_time.
        """
        self._model = model
        self._fixed_waiting_time_s, self._waiting_time_percentile, self._waiting_time_is_mean = \
            parse_virtual_waiting_time(waiting_time)
        self.unique_id = VIRTUAL_STATION_ID_BASE
        self.config = {
            'ccs_power_max': float(config['ccs_power_max']),
            'mcs_power_max': float(config['mcs_power_max']),
            'lpc_power_max': float(config['lpc_power_max']),
        }
        self.ccs_power_max = self.config['ccs_power_max']
        self.mcs_power_max = self.config['mcs_power_max']
        self.lpc_power_max = self.config['lpc_power_max']
        # [CCS, MCS, LPC]: every type the run knows is offered, uncapacitated.
        self.n_cp = [_UNCAPACITATED, _UNCAPACITATED, _UNCAPACITATED]
        self.n_parking_spots = _UNCAPACITATED
        self.charging_price = [float(p) for p in charging_price]
        self.charging_price_info_flag = True
        self.waiting_time_approx_flag = True
        self.allow_hpc_overnight_chargers_cpo = bool(config.get('allow_hpc_overnight_chargers_cpo', True))
        self.allow_lpc_onroute_charger_cpo = bool(config.get('allow_lpc_onroute_charger_cpo', True))
        # No reservation product: the price columns stay at their "no estimate" zeros and the
        # reservation controller treats the station as one without a reservation system.
        self.reservation_price = None
        self.reservation_controller = None

    @staticmethod
    def waiting_time_remaining_for(bet_id, charger_type_val):
        """Return None: a virtual station has no queue to report a remaining wait for."""
        return None

    @property
    def waiting_time_approx(self):
        """Expected waiting time per charger type ``[CCS, MCS, LPC]`` in seconds.

        The fixed value from the config if one is set, otherwise the mean or percentile of the waits the real stations currently publish. A wait of zero would bias planners towards stopping at virtual stations.
        """
        if self._fixed_waiting_time_s is not None:
            return self._fixed_waiting_time_s
        return self._network_wait()

    @property
    def waiting_time_approx_parking(self) -> float:
        """Expected waiting time for a parking spot in seconds.

        Zero if a fixed charger waiting time is configured, otherwise the mean of the parking waits the real stations currently publish.
        """
        if self._fixed_waiting_time_s is not None:
            return 0.0
        model = self._model
        cpos = getattr(model, 'cpo_by_id', None) if model is not None else None
        if not cpos:
            return 0.0
        vals = [float(c.waiting_time_approx_parking) for c in cpos.values()
                if getattr(c, 'waiting_time_approx_flag', False) and np.isfinite(c.waiting_time_approx_parking)]
        return float(np.mean(vals)) if vals else 0.0

    def _network_wait(self):
        """Compute the waiting time per charger type from the real network.

        Returns:
            An array ``[CCS, MCS, LPC]`` in seconds with the mean or the configured percentile of the finite waits published by the real stations, or zeros if none are published.
        """
        model = self._model
        cpos = getattr(model, 'cpo_by_id', None) if model is not None else None
        if not cpos:
            return np.zeros(3, dtype=float)
        waits = np.array([np.asarray(c.waiting_time_approx, dtype=float) for c in cpos.values()
                          if getattr(c, 'waiting_time_approx_flag', False)], dtype=float)
        if waits.size == 0:
            return np.zeros(3, dtype=float)
        waits = waits.reshape(-1, 3)
        out = np.zeros(3, dtype=float)
        for k in range(3):
            # inf marks "no such plug" at a station; only published, finite waits count.
            col = waits[:, k]
            col = col[np.isfinite(col)]
            if col.size:
                out[k] = float(col.mean()) if self._waiting_time_is_mean \
                    else float(np.percentile(col, self._waiting_time_percentile))
        return out

    @classmethod
    def from_config(cls, config, cpo_agents=(), model=None) -> "VirtualStation":
        """Build the virtual station from the model config.

        Args:
            config: Model config. ``virtual_corridor_charging_price`` (one value or ``[CCS, MCS, LPC]``) sets the price and ``virtual_corridor_waiting_time`` the waiting time.
            cpo_agents: The CPO agents of the run. Their mean price per charger type is used if no price is configured.
            model: The simulation model, passed on to the station.

        Returns:
            The virtual station.

        Raises:
            ValueError: If the configured price or waiting time has an invalid form.
        """
        waiting = config.get('virtual_corridor_waiting_time')
        parse_virtual_waiting_time(waiting)   # validate early, with the config key in the message
        override = config.get('virtual_corridor_charging_price')
        if override is not None:
            if isinstance(override, (int, float)):
                price = [float(override)] * 3
            else:
                price = [float(p) for p in override]
                if len(price) != 3:
                    raise ValueError("virtual_corridor_charging_price must be one number or three [CCS, MCS, LPC].")
        else:
            prices = np.array([list(a.charging_price) for a in cpo_agents], dtype=float) if cpo_agents else np.empty((0, 3))
            if len(prices):
                price = prices.mean(axis=0).tolist()
            else:
                price = [_scalar_price(config['charging_price_ccs']),
                         _scalar_price(config['charging_price_mcs']),
                         _scalar_price(config['charging_price_lpc'])]
        return cls(config, price, model=model, waiting_time=waiting)


def _scalar_price(value) -> float:
    """Return a CPO price config entry as one number: the value itself or the mean of a range."""
    if isinstance(value, (list, tuple)):
        return float(sum(value) / len(value))
    return float(value)


def route_mean_velocity(route_segments, fallback_m_s: float = 22.0) -> float:
    """Return the mean speed of a route in metres per second.

    This is the speed the corridor is driven at. It is the total distance of the route divided by
    its total time.

    Args:
        route_segments: The route segments of the agent.
        fallback_m_s: Speed returned if the route is empty or has no distance or time.
    """
    if route_segments:
        last = route_segments[-1]
        total_dist = float(last[5])
        total_time = float(last[3])
        if total_dist > 0.0 and total_time > 0.0:
            return total_dist / total_time
    return fallback_m_s


def corridor_rows_after_exit(*, settings: CorridorSettings, distance_after_exit_m: float,
                             route_end_distance: float, route_end_time: float, soc_at_end: float,
                             velocity: float, seg_idx_virtual: int, time_horizon: float,
                             discharge) -> list[tuple]:
    """Build the station rows for the stretch beyond the exit node.

    Virtual stations are placed every ``spacing_m`` beyond the border, up to half a spacing before the end of the corridor. The corridor ends at the foreign destination or after the maximum driving time, whichever comes first, and is closed by one terminal row of type ``depot_cpo``.

    Args:
        settings: Corridor settings.
        distance_after_exit_m: Distance from the exit node to the destination in metres.
        route_end_distance: Distance from the planning origin to the route end in metres.
        route_end_time: Driving time from the planning origin to the route end in seconds.
        soc_at_end: SOC at the route end.
        velocity: Driving speed beyond the border in metres per second.
        seg_idx_virtual: Segment index given to all rows, one past the last real segment.
        time_horizon: Planning horizon in seconds. Rows beyond it are dropped, including the terminal row.
        discharge: Function ``discharge(soc, velocity, dt)`` returning the SOC change (negative) of driving ``dt`` seconds.

    Returns:
        The rows in the layout of the reachability scan, or an empty list if there is no stretch beyond the exit node.
    """
    rows: list[tuple] = []
    if distance_after_exit_m <= 0.0 or velocity <= 0.0:
        return rows

    window_m = settings.max_driving_time_s * velocity
    corridor_end_m = min(float(distance_after_exit_m), window_m)
    spacing = settings.spacing_m

    dist_along = 0.0        # beyond the border [m]
    time_along = 0.0        # beyond the border [s]
    soc = float(soc_at_end)

    def advance_to(target_m):
        nonlocal dist_along, time_along, soc
        step_m = target_m - dist_along
        if step_m <= 0.0:
            return
        dt = step_m / velocity
        soc = soc + float(discharge(soc, velocity, dt))
        dist_along = target_m
        time_along += dt

    k = 0
    while True:
        pos = (k + 1) * spacing
        # Stop the chain half a spacing before the terminal: the terminal itself is the next
        # opportunity there (foreign depot, or the open end that stands for the next station).
        if pos > corridor_end_m - spacing * 0.5:
            break
        advance_to(pos)
        if route_end_time + time_along > time_horizon:
            return rows
        rows.append((
            virtual_station_id(k + 1),
            seg_idx_virtual,
            route_end_distance + dist_along,
            route_end_time + time_along,
            float(soc),
            0.0,    # detour_time
            0.0,    # detour_distance
            0.0,    # delta_soc for detour
            StationType.public_cpo.value,
            0.0,    # detour_time_back
            0.0,    # detour_distance_back
            0.0,    # delta_soc for detour back
        ))
        k += 1

    advance_to(corridor_end_m)
    if route_end_time + time_along > time_horizon:
        return rows
    terminal = StationType.depot_cpo.value
    rows.append((
        terminal,
        seg_idx_virtual,
        route_end_distance + dist_along,
        route_end_time + time_along,
        float(soc),
        0.0, 0.0, 0.0,
        terminal,
        0.0, 0.0, 0.0,
    ))
    return rows


def plan_pre_entry_state(agent, settings: CorridorSettings):
    """Compute the state at entry of a truck coming from abroad from a plan over the corridor.

    Replaces the estimate of calc_pre_route_stats for this agent. Whole driving days before the border are stripped, each ending with an overnight rest and a recharge. The remaining partial day is planned by the agent's own planner over the virtual stations before the border and the real stations within ``settings.max_driving_time_s`` after it. The plan is then replayed up to the border.

    Args:
        agent: The BET agent.
        settings: Corridor settings.

    Returns:
        A dict with ``time_driving``, ``time_driving_total`` and ``time_global_spent_before_entry`` in seconds, ``break_status``, ``soc`` as a fraction and
        ``n_stops``, the number of stops before the border. None if the truck starts inside the area or the planner returns no plan; the caller then keeps the calc_pre_route_stats state.
    """
    import copy
    from utils.dataclasses import HOSState
    from utils.enums import BreakStatus, StopType

    config = agent.config
    dbe = float(agent.distance_before_entry)
    if dbe <= 0.0:
        return None
    velocity = route_mean_velocity(agent.route_segments)
    t_day_s = float(config['driving_time_max_day']) * 3600.0
    pausing_time_full_s = float(config['pausing_time_full']) * 3600.0
    t_overnight_s = float(config['overnight_time_break_min']) * 3600.0
    soc_overnight = float(config['soc_goal_charging_overnight'])
    soc_origin = soc_overnight if config.get('destination_charging_enabled', False) else float(config['soc_initial'])

    d_day = velocity * t_day_s
    n_full_days = int(math.floor(dbe / d_day))
    d_partial = dbe - n_full_days * d_day
    time_full_days = n_full_days * (t_day_s + pausing_time_full_s + t_overnight_s)
    soc_start = soc_origin if n_full_days == 0 else soc_overnight
    is_electric = getattr(agent.vehicle_class, 'powertrain_type', 'electric') == 'electric'

    if d_partial <= 1.0:
        return dict(time_driving=0.0, time_driving_total=0.0, break_status=BreakStatus.no_break_done,
                    soc=soc_start if is_electric else 1.0, time_global_spent_before_entry=time_full_days, n_stops=0)

    def discharge(soc_now, dt):
        if not is_electric:
            return 0.0
        return float(agent.power_demand_model.delta_soc_constant_speed(velocity, soc_now, dt))

    # Virtual chain up to the border.
    rows = []
    soc, dist, time = soc_start, 0.0, 0.0
    for k, pos in enumerate(corridor_positions_before_entry(settings=settings, distance_before_entry_m=d_partial), start=1):
        dt = (pos - dist) / velocity
        soc += discharge(soc, dt)
        dist, time = pos, time + dt
        rows.append((virtual_station_id(k), -1, pos, time, float(soc), 0.0, 0.0, 0.0,
                     StationType.public_cpo.value, 0.0, 0.0, 0.0))
    dt = (d_partial - dist) / velocity
    soc_border = soc + discharge(soc, dt)
    t_border = time + dt

    # The real route from the entry point, within the driving-time window, re-based onto the
    # chain's origin. The scan's SOC column is seeded with the no-charging SOC at the border, so
    # the whole list shares one anchor.
    window_s = float(settings.max_driving_time_s)
    real = agent.tour_simulation_function.get_reachable_station(
        planning_start_route_state=[0, 0.0, 0.0, 0.0, 0.0],
        planning_start_soc=soc_border if is_electric else 1.0,
        planning_time_horizon=window_s,
        battery_energy=agent.vehicle_class.battery_energy_netto,
    ) or []
    for r in real:
        rows.append((r[0], r[1], float(r[2]) + d_partial, float(r[3]) + t_border, float(r[4]),
                     r[5], r[6], r[7], r[8], r[9], r[10], r[11]))
    terminal_types = (StationType.depot_cpo.value, StationType.depot_parking.value, StationType.exit_node.value)
    if not rows or int(rows[-1][8]) not in terminal_types:
        # Horizon cut inside the area: open end at the window's edge, typed depot_cpo (SOC floor
        # soc_min with destination charging), the same convention as the exit-side cut.
        last = rows[-1] if rows else None
        last_dist = float(last[2]) if last is not None else d_partial
        last_time = float(last[3]) if last is not None else t_border
        last_soc = float(last[4]) if last is not None else soc_border
        dt = max(0.0, t_border + window_s - last_time)
        end_soc = last_soc + discharge(last_soc, dt)
        terminal = StationType.depot_cpo.value
        rows.append((terminal, -1, last_dist + dt * velocity, t_border + window_s, float(end_soc),
                     0.0, 0.0, 0.0, terminal, 0.0, 0.0, 0.0))

    planner = agent.bet_behavior.charging_planning_system
    hos0 = HOSState()
    # Priced the way the truck's own first solve will be: the pre-entry corridor stands in for the
    # tour the truck drove before the border under the same booking logic.
    plan = planner.plan_over_rows(rows, hos0=hos0, base_time=0.0,
                                  reservation_pricing=agent.bet_behavior.reservation_system.pricing)
    if not plan:
        return None

    # Replay the stops before the border. The planners set
    # stop_start_time = base_time + mainline time to the stop + one-way detour + the dwell and
    # round-trip detours of every earlier stop, so the mainline time of each stop -- and with it
    # whether it lies before the border -- can be recovered planner-independently.
    hos = copy.copy(hos0)
    cum_delay = 0.0
    last_mainline_t = 0.0
    soc_gain = 0.0
    n_stops = 0
    for action in plan:
        if action.stop_type == StopType.no_stop:
            continue
        stop = action.stop
        mainline_t = action.stop_start_time - cum_delay - stop.detour_time
        if mainline_t >= t_border - 1e-6:
            break
        leg = mainline_t - last_mainline_t
        hos.time_driving += leg + stop.detour_time
        hos.time_driving_total += leg + stop.detour_time
        hos.reset_after_break(action.break_type)
        hos.time_driving += stop.detour_time_back
        hos.time_driving_total += stop.detour_time_back
        soc_gain += action.soc_delta_recharged + stop.delta_soc_detour + stop.delta_soc_detour_back
        last_mainline_t = mainline_t
        cum_delay += action.stop_duration + stop.total_detour_time
        n_stops += 1
    leg = t_border - last_mainline_t
    hos.time_driving += leg
    hos.time_driving_total += leg

    soc_entry = min(1.0, max(0.0, soc_border + soc_gain)) if is_electric else 1.0
    return dict(time_driving=float(hos.time_driving), time_driving_total=float(hos.time_driving_total),
                break_status=hos.break_status, soc=float(soc_entry),
                time_global_spent_before_entry=float(time_full_days + t_border + cum_delay), n_stops=n_stops)


def corridor_positions_before_entry(*, settings: CorridorSettings, distance_before_entry_m: float) -> list[float]:
    """Return the positions of the virtual stations before the border.

    The last station lies one spacing before the border and the others one spacing apart before
    it.

    Args:
        settings: Corridor settings.
        distance_before_entry_m: Length of the stretch before the border in metres.

    Returns:
        The positions in metres from the start of the stretch, in driving order.
    """
    if distance_before_entry_m <= 0.0:
        return []
    spacing = settings.spacing_m
    positions = []
    k = 0
    while True:
        pos = distance_before_entry_m - (k + 1) * spacing
        if pos <= 0.0:
            break
        positions.append(pos)
        k += 1
    positions.reverse()
    return positions
