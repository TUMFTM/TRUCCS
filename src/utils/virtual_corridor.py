"""Virtual charging corridor beyond the simulation-area boundary.

Why this exists
---------------
A third of the tours in the population cross the German border (35 % enter from abroad, 34 %
leave). Their routes are cut at the border, so for the planners the exit node used to be the end
of the world: a truck only had to arrive there above ``soc_exit`` with legal driving clocks, and
whatever break or charge it would have needed a few kilometres further on never existed. Measured
on the itec_full_paper batch this produced a systematic utilization gradient -- 0.32 mean plug
occupancy within 25 km of the border against 0.75 in the interior -- carried almost entirely by
missing full rests: 80 % of the stops exiting trucks made within 100 km of the border were
no-break top-ups to reach soc_exit, their rest happened abroad and unsimulated. Not a traffic
effect (passes per plug and stops per pass are flat with border distance), a truncation effect.

The corridor replaces the hard cut with the assumption Speth et al. (2025, Transp. Res. A 193,
104383) make for the same reason ("otherwise the infrastructure in the transit country Germany is
overestimated"): uncapacitated charging opportunities exist outside Germany, and a cross-border
tour is planned up to the first of them rather than up to the border. Here they are synthetic
station rows at a fixed spacing along the truck's straight-line continuation, the first one a
full spacing beyond the border (so the real border stations keep their catchment; Speth et al.
2022 instead place a location 25 km before and after the border for a 50 km network), and the
chain is cut after
``virtual_corridor_max_driving_time_h`` of driving -- by default the maximum consecutive driving
time, because every break the German network could plausibly absorb falls inside that window and
4.5 h at highway speed is also about one battery cycle.

What a virtual station is
-------------------------
A row in the planner's station list with ``StationType.public_cpo`` and a sentinel id below
``VIRTUAL_STATION_ID_BASE``. Every planner resolves station rows to a live CPO agent through a
``_station_agent``-style lookup; for a virtual id that lookup returns the one shared
:class:`VirtualStation` object below, which exposes the attributes the planners read off a CPO
(plug counts, powers, prices, waiting times, parking spots, charger-usage flags) with
"uncapacitated, no queue" values from config. Keeping the type ``public_cpo`` means none of the
station-type branches in the planners change; keeping the id negative means every execution-side
guard (``station_id <= 0`` in bet_agent.py, the reservation controller) already treats it as
"nothing to book, nothing to plug into". A virtual stop is never executed: its ``seg_idx`` is one
past the last real route segment, so the movement model can never match it, and the truck
reaches its route end -- and leaves the simulation -- first. Only the *plan* changes.

The terminal row
----------------
The DP needs a terminal row to return a complete plan. With the corridor on, a cross-border tour
ends either at the foreign destination (when it lies inside the driving-time window) or at the
window's cut point. Both are typed ``depot_cpo``: with destination charging enabled its SOC floor
is ``soc_min``, which is the intended "open end" -- the truck may reach the cut point nearly
empty and with its clocks anywhere below the limits, because by assumption the next virtual
charger is at most a spacing further. ``soc_exit`` is therefore not applied on corridor tours;
what the truck holds at the physical border is whatever gets it to its next stop abroad.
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
    """Parse ``virtual_corridor_waiting_time`` into ``(fixed_s, percentile, is_mean)``.

    * a number, or ``[CCS, MCS, LPC]`` -> fixed wait in minutes: ``fixed_s`` is the [s] array;
    * ``'mean'`` -> the real network's mean published wait per charger type at planning time;
    * ``'p<q>'`` (e.g. ``'p75'``, ``'p90.5'``) -> the q-th percentile of those waits;
    * ``None`` -> ``WAITING_TIME_DEFAULT``.
    Exactly one of the three results is set (``fixed_s`` array, ``percentile`` float, ``is_mean``)."""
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
    """True for the sentinel ids of virtual corridor stations."""
    try:
        return int(station_id) <= VIRTUAL_STATION_ID_BASE
    except (TypeError, ValueError):
        return False


def virtual_station_id(k: int) -> int:
    """Sentinel id of the k-th (1-based) virtual station along a corridor."""
    return VIRTUAL_STATION_ID_BASE - int(k)


@dataclass(frozen=True)
class CorridorSettings:
    """Run-wide corridor parameters, parsed once from the config (see model_parameters.yaml)."""
    after_exit: bool
    before_entry: bool
    spacing_m: float
    max_driving_time_s: float

    @property
    def enabled(self) -> bool:
        return self.after_exit or self.before_entry

    @classmethod
    def from_config(cls, config) -> "CorridorSettings | None":
        """None when both sides are switched off, so callers can test a single attribute."""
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

    One instance per model, shared by all virtual rows: they are all the same assumption. It
    carries exactly the attributes the planners read off a real CPO (see
    BETPlanningControllerDynamicProgramming._pack_stations, BETPlanningControllerFarthestReachable
    ._best_action_at / set_stop_activity, BETPlanningBase.select_charger,
    BETPlanningUtils.calculate_break_power_max, StopCandidate.estimated_*), with values that make
    the station uncapacitated and queue-free. It has no reservation controller, so the reservation
    controller books a stop there as an unreserved arrival -- which it never executes anyway.
    """

    def __init__(self, config, charging_price, model=None, waiting_time=None):
        """``waiting_time`` is the raw ``virtual_corridor_waiting_time`` config value (see
        parse_virtual_waiting_time); the network statistics need ``model`` for its CPO agents."""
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
        return None

    @property
    def waiting_time_approx(self):
        """Expected waiting time per charger type [s].

        A virtual station is uncapacitated, but pricing it as queue-free would bias every planner
        towards stopping abroad: the last virtual station before the border, or the first one
        after it, would beat any real border station that publishes a wait. So unless
        ``virtual_corridor_waiting_time`` fixes it in minutes, a virtual stop is charged a statistic
        of the real network's currently published waits per charger type (finite values only; 0
        while nothing is published): a percentile (``'p75'``, "abroad is as busy as the busier
        stations here") or the mean (``'mean'``).
        """
        if self._fixed_waiting_time_s is not None:
            return self._fixed_waiting_time_s
        return self._network_wait()

    @property
    def waiting_time_approx_parking(self) -> float:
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
        """Per charger type, the configured percentile of the published waits of the real stations
        offering that type (linear interpolation between stations, numpy's default), or their mean.
        Note that with few stations queueing at any instant, a percentile below the idle share is
        exactly 0, while the mean is small but positive; which one biases the planners less is a
        modelling choice."""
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
        """Price defaults to the mean of the run's CPO prices per charger type, so a virtual stop is
        neither a bargain nor a penalty against the real network; ``virtual_corridor_charging_price``
        (one value or [CCS, MCS, LPC]) overrides it. ``virtual_corridor_waiting_time`` is minutes
        (one value or [CCS, MCS, LPC]), ``'mean'`` or ``'p<q>'`` (see parse_virtual_waiting_time)."""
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
    """A CPO price config entry is a number or a [low, high] sampling range; take its midpoint."""
    if isinstance(value, (list, tuple)):
        return float(sum(value) / len(value))
    return float(value)


def route_mean_velocity(route_segments, fallback_m_s: float = 22.0) -> float:
    """Mainline speed the corridor is driven at: the route's own average (GraphHopper distance
    over GraphHopper time), which is what the truck did inside the area. The agent's
    ``velocity_avg`` (the tour list's population-wide average, one value for every truck) is
    deliberately not used: the route's own speed is the better continuation of it."""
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
    """Station rows for the stretch beyond the exit node, in the reachability scan's row layout.

    ``route_end_distance`` / ``route_end_time`` / ``soc_at_end`` are the scan's values at the
    route end (relative to its planning origin, like every other row). ``discharge(soc, velocity,
    dt)`` returns the (negative) SOC change of driving ``dt`` seconds at ``velocity`` from ``soc``
    -- the caller hands in whichever consumption model its scan uses.

    Rows: virtual public_cpo stations at ``k*spacing`` (k >= 1) beyond the border while that is
    at least half a spacing short of the foreign destination and inside the driving-time window,
    then one ``depot_cpo`` terminal at ``min(destination, window cut)``. Rows past
    ``time_horizon`` are dropped -- and if the terminal itself falls outside it, no terminal is
    appended, which is the scan's existing "horizon truncated the route" semantics (the DP then
    returns its best partial plan).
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
    """Entry state (HOS clocks, SOC, elapsed time before entry) of a truck coming from abroad,
    from a plan over the pre-entry virtual corridor -- the entry-side counterpart of
    corridor_rows_after_exit, replacing calc_pre_route_stats' modulo-cycle model for this agent.

    The stretch before the border is split like calc_pre_route_stats does: whole driving days
    are stripped (each ends with an overnight rest and a recharge to soc_goal_charging_overnight),
    and only the final partial day is planned. That day starts with zero clocks, from the origin
    SOC (soc_goal_charging_overnight if destination charging is enabled, else soc_initial) when
    it is the first day, otherwise from soc_goal_charging_overnight. Its station list is the
    virtual chain (last station a full spacing before the border, see
    corridor_positions_before_entry) followed by the real scan over the first
    ``settings.max_driving_time_s`` of the route inside the area, closed by an open-end depot_cpo
    terminal when the scan did not reach one itself. The agent's own planner solves it through
    ``plan_over_rows``, and the plan is replayed up to the border to read off the state there.

    Distances are driven at the route's own mean speed (route_mean_velocity), so the day
    stripping can differ from the modulo model's, which uses the tour list's velocity column.

    Returns a dict with time_driving, time_driving_total, break_status, soc,
    time_global_spent_before_entry (all in the agent's units: seconds, SOC fraction) and n_stops,
    or None when the planner returned no plan -- the caller then keeps the modulo-model state.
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
        _, _, delta_soc = agent.battery_model.battery_discharging(
            power_req_total=None, soc_start=soc_now, vehicle_velocity=velocity,
            dt=dt, substeps=agent.battery_model_substeps)
        return float(delta_soc)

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

    # Replay the stops before the border. Both DP variants and the farthest-reachable walk set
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
    """Positions [m] of the virtual stations on the approach to the border, measured from the start
    of the pre-entry stretch, mirrored from the exit side: the last one sits a full spacing before
    the border, the others a spacing apart before it, none earlier than the stretch start."""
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
