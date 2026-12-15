import copy
import os
import sys
from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import BreakType, ChargerType, CPReservationPriceLogic, ReservationPricing, StationType, StopType
from utils.dataclasses import StopAction, StopCandidate, HOSState
from utils.virtual_corridor import is_virtual_station_id
from utils.registry import Pluggable, Registry
from agents.bet_agent.planning_model.bet_planning_utils import BETPlanningUtils
from agents.bet_agent.behavior_model.behavior_model_planned_charger import BehaviorModelPlannedCharger

class BETPlanningBase(Pluggable, ABC):
    """Base class for BET charging planning. Subclasses must implement calc_charging_stops,
    which also qualifies them as a charging_planning_system that can be delegated to.

    Selected with the config key bet_planning_logic: a subclass with a `name` in a file of
    planning_strategies/ is selectable under that name (see utils/registry.py)."""
    registry = Registry('bet_planning_logic', 'agents/bet_agent/planning_model/planning_strategies')

    # What BET.__init__ wires up around this planner. A subclass overrides these instead of the
    # agent knowing each planner by name.
    # Behavior model that executes this planner's plans when the config leaves the choice to the
    # planner (bet_behavior_model: 'planner_default').
    default_behavior_model_class = BehaviorModelPlannedCharger
    # Whether the planner's station lookups understand virtual corridor rows
    # (utils.virtual_corridor), i.e. resolve a virtual station id to model.virtual_station.
    # Without it the truck keeps the plain exit-node terminal, whatever virtual_corridor_* says.
    supports_virtual_corridor = False

    @classmethod
    def parse_config(cls, config):
        """Settings of this planner, parsed once per run from the run configuration and shared
        by every truck as agent.planner_config (BETConfig.planner_config). Override to read the
        planner's own configuration keys; the returned object must not be mutated per truck."""
        return None

    def __init__(self, agent):
        self.model = agent.model
        self.agent = agent
        self.bet_planning_utils = BETPlanningUtils(agent)
        pass
    

    def update_planned_charging_stop(self, planning_done=False, reset=False) -> None:
        """Write the first planned stop from the charging stop list into the agent's planned_charging_stop."""
        if reset:
            # The queued stops are being thrown away, so hand back any slots already booked for
            # them before the list disappears (see cancel_pending_route_reservations). The planned
            # stop's own reservation is not touched here: callers that abandon it cancel it
            # themselves (_check_soc_delay_reachability), and those that redirect to a different
            # station rely on it still being cancellable afterwards.
            self.agent.bet_behavior.reservation_system.cancel_pending_route_reservations()
            self.agent.planned_charging_stop.reset()
            self.agent.charging_stops_route = []
            return
        
        if self.agent.charging_stops_route:
            next_stop = self.agent.charging_stops_route[0]
            self.agent.time_last_failed_planning = None
            # Defensive: a genuinely fresh plan is being written here, so any earlier
            # skip_plan_reset_on_detour_return (set by continue_no_cp_available/
            # continue_no_parking_available for a specific redirect) can no longer apply --
            # clear it so it can never leak forward into an unrelated, later stop's completion.
            self.agent.skip_plan_reset_on_detour_return = False

            pcs = self.agent.planned_charging_stop
            pcs.seg_idx = next_stop.stop.seg_idx
            pcs.station_id = next_stop.stop.station_id
            pcs.station_found = 1 if next_stop.stop.station_id >= 0 else -1
            pcs.planning_done = 1
            pcs.stop_type = next_stop.stop_type
            pcs.station_type = next_stop.stop.station_type
            pcs.break_type = next_stop.break_type
            pcs.stop_start_time = next_stop.stop_start_time
            pcs.stop_duration = next_stop.stop_duration
            pcs.cp_id = next_stop.charger_id
            pcs.soc_goal_charging = next_stop.soc_goal_charging
            # pcs.stop_start_time = -1.0
            # pcs.stop_duration = -1.0
            # pcs.cp_id = -1
            pcs.charger_type = next_stop.charger_type
            pcs.detour_time = next_stop.stop.detour_time
            pcs.detour_distance = next_stop.stop.detour_distance
            pcs.delta_soc = next_stop.stop.delta_soc_detour
            # The return leg is carried separately: drive_to_station drives the fields above,
            # drive_from_station these (see bet_agent.py). They are different roads.
            pcs.detour_time_back = next_stop.stop.detour_time_back
            pcs.detour_distance_back = next_stop.stop.detour_distance_back
            pcs.delta_soc_back = next_stop.stop.delta_soc_detour_back
            pcs.distance_to_route_exit = next_stop.stop.distance_to_route_exit
            if next_stop.stop.charging_price_est is not None and next_stop.charger_type != ChargerType.none:
                pcs.charging_price_at_planning = next_stop.stop.charging_price_est[next_stop.charger_type.value]
            else:
                pcs.charging_price_at_planning = -1.0

            self.agent.charging_stops_route = self.agent.charging_stops_route[1:]  # Remaining planned charging stops

        elif planning_done:
            # No feasible stop found this attempt (e.g. destination momentarily outside the reachability
            # window). Leave planning_done at -1 (set by reset()) so charging_stop_planning_step retries
            # later as the agent's route state advances, instead of permanently locking the agent out of
            # replanning with an invalid stop_type.
            self.agent.planned_charging_stop.reset()
            self.agent.time_last_failed_planning = self.agent.time_of_day
        else:
            self.agent.planned_charging_stop.reset()
            self.agent.charging_stops_route = []

        # # Reset the flag for checking replanning step, as a new plan has been made
        # self.check_replanning_step = False
        
        return
    

    def select_charger(self, station_id: int, station_type: StationType, break_type: BreakType, stop_type: StopType) -> ChargerType:
        if station_type not in [StationType.public_cpo, StationType.depot_cpo]:
            return ChargerType.none
        if stop_type == StopType.rest_only:
            return ChargerType.none
        if station_id is not None and is_virtual_station_id(station_id):
            # Virtual corridor row (utils.virtual_corridor): the model's shared stand-in station.
            station_agent = self.model.virtual_station
        elif station_id is not None and (self.model.parking_by_id is None or station_id not in self.model.parking_by_id):
            station_agent = self.model.cpo_by_id.get(station_id)
        else:
            station_agent = None
        if break_type == BreakType.full_rest:
            if station_agent and station_agent.n_cp[ChargerType.lpc.value] > 0:
                return ChargerType.lpc
            elif station_agent and station_agent.n_cp[ChargerType.ccs.value] > 0:
                return ChargerType.ccs
            elif self.agent.allow_hpc_overnight_chargers_bet and station_agent and station_agent.n_cp[ChargerType.mcs.value] > 0:
                return ChargerType.mcs
            elif station_agent is None:
                # In case of depot, just assume installed lpc chargers
                return ChargerType.lpc
            else:
                # No charging possible, as no chargers are available/installed at the station
                return ChargerType.none
        else:
            if station_agent and station_agent.n_cp[ChargerType.mcs.value] > 0:
                return ChargerType.mcs
            elif station_agent and station_agent.n_cp[ChargerType.ccs.value] > 0:
                return ChargerType.ccs
            elif (self.agent.allow_low_power_chargers and station_agent and station_agent.allow_lpc_onroute_charger_cpo
                  and station_agent.n_cp[ChargerType.lpc.value] > 0):
                return ChargerType.lpc
            elif station_agent is None:
                # In case of depot, just assume installed ccs chargers for onroute breaks
                return ChargerType.ccs
            else:
                # No charging possible, as no chargers are available/installed at the station
                return ChargerType.none


    def _stop_has_reachable_followup(self, stop: StopCandidate, soc_after_stop: float, break_type: BreakType, hos: HOSState) -> bool:
        """Check whether a charging stop or the destination/exit is actually feasible (SOC and HOS),
        not just reachable, after finishing a stop at `stop` and departing with `soc_after_stop`
        (whether that SOC came from resting without charging, or from a charge capped by the break
        duration). Only meant to be called for candidates whose post-stop SOC is thin enough that
        the earlier "is `stop` itself reachable" check isn't enough to guarantee the trip can
        continue afterward.

        `hos` is the caller's current HOS state as of *before* reaching `stop` -- this method
        projects it forward itself, so callers must not pre-apply reset_after_break or otherwise
        advance it for `stop`. break_type=BreakType.no_break means "drive straight past `stop`
        without detouring to it" (e.g. a skip-evaluation): only the mainline drive time
        (time_to_route_exit) is added, no detour, no reset. Any other break_type means an actual
        stop: the detour in counts toward the pre-break budget, then, once reset_after_break has
        applied whatever this break_type resets (dataclasses.py -- only full_rest resets
        time_driving_total; only no_break/onroute_split_first leave time_driving itself unreset),
        the detour back out to the mainline is added on top. That return leg is detour_time_back,
        measured separately from the leg in and generally different from it."""
        hos_projected = copy.copy(hos)
        if break_type == BreakType.no_break:
            hos_projected.time_driving += stop.time_to_route_exit
            hos_projected.time_driving_total += stop.time_to_route_exit
        else:
            hos_projected.time_driving += stop.time_to_station
            hos_projected.time_driving_total += stop.time_to_station
            hos_projected.reset_after_break(break_type)
            hos_projected.time_driving += stop.detour_time_back
            hos_projected.time_driving_total += stop.detour_time_back

        fraction = self._segment_fraction_for_station(stop.seg_idx, stop.station_id)
        hypothetical_route_state = [stop.seg_idx, 0.0, 0.0, 0.0, fraction]
        # exit_node/depot_* count as "destination reachable"; public_cpo/depot_cpo count as a real
        # charging opportunity. public_parking is excluded deliberately -- another non-charging rest
        # stop doesn't solve the problem this check exists for. The station we're already stopping at
        # is excluded explicitly (rather than relying on the fraction/`>=` boundary to do it) since
        # it can't be reused as if it were a fresh, later option.
        ok_types = {StationType.public_cpo.value, StationType.depot_cpo.value,
                    StationType.depot_parking.value, StationType.exit_node.value}

        # row[3] (time_along_route_to_cpo) is elapsed drive time measured from this hypothetical
        # post-stop position, so it can be added directly on top of the already-projected budget.
        projected_time_driving = hos_projected.time_driving
        projected_time_driving_total = hos_projected.time_driving_total
        driving_time_without_break_max = self.agent.pausing_regulation.driving_time_without_break_max
        driving_time_without_rest_max = self.agent.pausing_regulation.driving_time_without_rest_max
        soc_min = self.agent.soc_limits.soc_min
        exclude_station_id = stop.station_id

        # get_reachable_station reports every station within the time horizon regardless of whether
        # it's actually feasible to use (it never filters by SOC or HOS), so a row matching ok_types
        # is not actually a usable followup unless arriving there also clears the same soc_min floor
        # and HOS driving-time budgets feasibility_check enforces everywhere else (row[4]=soc_at_route_exit,
        # row[7]=delta_soc_detour, matching StopCandidate.finalize()'s soc_at_station = soc_at_route_exit + delta_soc_detour).
        # Passed in as stop_predicate rather than checked after the fact: get_reachable_station stops
        # scanning the rest of the route as soon as this returns True, instead of always simulating
        # to the time horizon/route end -- a plain "first station of this type" shortcut isn't safe
        # here (a nearer station could fail this check while a farther one still passes), but a
        # predicate that itself decides "found" is, since it's the same condition being checked either way.
        def is_usable_followup(row) -> bool:
            if int(row[8]) not in ok_types or int(row[0]) == exclude_station_id:
                return False
            if (row[4] + row[7]) < soc_min:
                return False
            drive_time_to_row = row[3]
            if projected_time_driving + drive_time_to_row > driving_time_without_break_max:
                return False
            if projected_time_driving_total + drive_time_to_row > driving_time_without_rest_max:
                return False
            return True

        reachable = self.agent.tour_simulation_function.get_reachable_station(
            planning_start_route_state=hypothetical_route_state,
            planning_start_soc=soc_after_stop,
            planning_time_horizon=self.agent.planning_time_horizon,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
            stop_predicate=is_usable_followup,
        )
        return bool(reachable) and is_usable_followup(reachable[-1])


    def _segment_fraction_for_station(self, seg_idx: int, station_id: int) -> float:
        """Look up the exact fraction-along-segment for a station already mapped to this segment, so the reachability lookahead can be seeded at the station's real position."""
        cpo_info_list = self.agent.route_cpo_info.get(seg_idx)
        if cpo_info_list:
            for cpo_info in cpo_info_list:
                if int(cpo_info[0]) == station_id:
                    return float(cpo_info[5])
        return 1.0  # station not found in its own segment's mapping (shouldn't happen) -- fall back to segment end


    def _state_after_stop(self, action, hos: HOSState, base_time: float):
        """(route_state, soc, hos, departure_time) once `action` has been carried out.

        For strategies that choose one stop at a time and then need to keep planning from where
        that stop leaves the truck. Route position and SOC alone are not enough: the break resets
        the HOS clocks and the dwell moves the truck forward in the day.

          route_state     the station's route-exit node, where the truck rejoins the mainline, in
                          the [seg_idx, _, _, _, fraction] form get_reachable_station expects
          soc             arrival SOC plus what was recharged, minus the detour leg back out
                          (delta_soc_detour_back; the leg in is already inside soc_at_station)
          hos             the same projection _stop_has_reachable_followup makes: in to the
                          station, the break applied, then the detour back out (its own leg)
          departure_time  when the truck is back on the mainline

        BETReservationController._advance_past_stop computes the same quantities but from a
        granted reservation window's start time and duration plus its reservation buffers, so it
        keeps its own version rather than calling this one.
        """
        stop = action.stop
        hos_after = copy.copy(hos)
        hos_after.time_driving += stop.time_to_station
        hos_after.time_driving_total += stop.time_to_station
        hos_after.reset_after_break(action.break_type)
        hos_after.time_driving += stop.detour_time_back
        hos_after.time_driving_total += stop.detour_time_back

        soc_after = stop.soc_at_station + action.soc_delta_recharged + stop.delta_soc_detour_back
        fraction = self._segment_fraction_for_station(stop.seg_idx, stop.station_id)
        route_state = [stop.seg_idx, 0.0, 0.0, 0.0, fraction]
        departure_time = base_time + stop.time_to_station + action.stop_duration + stop.detour_time_back
        return route_state, soc_after, hos_after, departure_time


    # Stop cost -- shared by every strategy that ranks candidate stops
    def _get_charging_price(self, action: StopAction, include_reservation_price: bool) -> float:
        """Effective charging price per kWh for this action, optionally amortizing in the CPO's
        reservation price. A station that publishes no price is costed at the truck's own
        charge_price_accept -- the most it would pay there."""
        if action.stop_type not in [StopType.charging_only, StopType.charging_and_resting]:
            return 0.0

        stop = action.stop
        charger_type = action.charger_type.value
        if stop.charging_price_est is None or stop.charging_price_est[charger_type] <= 0.0:
            return self.agent.charge_price_accept[charger_type]  # BET's own max acceptable price when the station publishes none

        reservation_price_per_kWh = 0.0
        if include_reservation_price and stop.reservation_price_est is not None:
            reservation_price_logic = stop.reservation_price_est[3][charger_type]
            battery_energy_netto = self.agent.vehicle_class.battery_energy_netto
            if reservation_price_logic == CPReservationPriceLogic.per_use:  # [EUR]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] / (action.soc_delta_recharged * battery_energy_netto) if action.soc_delta_recharged > 0.0 else 0.0
            elif reservation_price_logic == CPReservationPriceLogic.per_time:  # [EUR/min]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] * action.charge_duration / 60 / (action.soc_delta_recharged * battery_energy_netto) if action.soc_delta_recharged > 0.0 else 0.0
            elif reservation_price_logic == CPReservationPriceLogic.per_energy:  # [EUR/kWh]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type]
            elif reservation_price_logic == CPReservationPriceLogic.per_power:  # [EUR/kW]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] * 3600 / action.charge_duration if action.soc_delta_recharged > 0.0 else 0.0

        return stop.charging_price_est[charger_type] + reservation_price_per_kWh

    def _stop_waiting_cost(self, action: StopAction) -> float:
        """Driver time [EUR] expected to be spent waiting at this stop.

        A stop that charges at a CPO queues for a charger of its type. Every other stop queues for a parking spot -- at a parking lot, and equally for a rest-only stop at a CPO, which takes one of the CPO's own spots.
        """
        if action.stop.station_type in [StationType.public_cpo, StationType.depot_cpo] and action.charger_type != ChargerType.none:
            return self.agent.value_of_time_truck_eur_per_s * action.stop.charger_waiting_time_est[action.charger_type.value] if action.stop.charger_waiting_time_est is not None else 0.0
        return self.agent.value_of_time_truck_eur_per_s * action.stop.parking_waiting_time_est if action.stop.parking_waiting_time_est is not None else 0.0

    def single_stop_cost(self, action: StopAction) -> float:
        """Cost [EUR] of one stop: the energy bought at the effective price, plus the driver's time
        for the dwell, the detour round trip and the expected wait (_stop_waiting_cost)."""
        c_charging = self._get_charging_price(action, False) * action.soc_delta_recharged * self.agent.vehicle_class.battery_energy_netto
        c_time = self.agent.value_of_time_truck_eur_per_s * action.stop_duration
        c_detour = self.agent.value_of_time_truck_eur_per_s * action.stop.total_detour_time if action.stop is not None else 0.0
        c_waiting = self._stop_waiting_cost(action)
        return c_charging + c_time + c_detour + c_waiting

    @abstractmethod
    def calc_charging_stops(self, planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy,
                            *, reservation_pricing: ReservationPricing, planning_start_hos=None, planning_start_time=None,
                            excluded_station_ids=None):
        """Calculate required charging stops along the route. Implementing this also fulfills the charging_planning_system contract.

        reservation_pricing (required): how the wait at a charging stop is to be priced, i.e. what the caller will do with the plan -- `none` when nothing will be negotiated (no reservation system, the ad-hoc fallback, a feasibility recheck), `always` / `cost_aware` when the reservation controller will book the stops. Planners never look at the agent's reservation controller themselves, the caller states its intent, which keeps a solve a pure function of its inputs.

        excluded_station_ids: station ids the strategy must not plan a stop at (it may still drive past them). BETReservationController fills this after a station refused a reservation, to obtain the next-best plan rather than accepting an ad hoc arrival at the refusing station. Honouring it is optional: a strategy that ignores it simply proposes the same station again, which the controller detects and treats as "no alternative exists", falling back to the ad hoc arrival.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement calc_charging_stops")
