import copy
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
from utils.enums import StopType, StationType, BreakStatus, ChargerType, BreakType, CPReservationPriceLogic, ReservationPricing
from utils.dataclasses import HOSState, ChargingPlan, StopCandidate, StopAction, HeuristicCostWeights
from utils.virtual_corridor import is_virtual_station_id

class BETPlanningControllerHeuristic(BETPlanningBase):
    name = 'heuristic'
    supports_virtual_corridor = True

    @classmethod
    def parse_config(cls, config):
        """The cost weights w_*; an unset weight counts as 0.5."""
        def _w(key):
            return config[key] if config[key] is not None else 0.5
        return HeuristicCostWeights(
            w_soc_deficit=_w('w_soc_deficit'),
            w_soc_risk=_w('w_soc_risk'),
            w_soc_early=_w('w_soc_early'),
            w_queue_time=_w('w_queue_time'),
            w_detour_time=_w('w_detour_time'),
            w_hos_early=_w('w_hos_early'),
            w_stop_no_break=_w('w_stop_no_break'),
            w_rest_early=_w('w_rest_early'),
            w_rest_risk=_w('w_rest_risk'),
            w_charging_price=_w('w_charging_price'),
            w_no_split=_w('w_no_split'),
            w_no_destination=_w('w_no_destination'),
        )

    def calc_charging_stops(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, *,
                            reservation_pricing: ReservationPricing, planning_start_hos=None, planning_start_time=None, excluded_station_ids=None):
        """Ordered sequence of stops from the planning start to the destination, in route order.
        """

        route_state = planning_start_route_state if planning_start_route_state is not None else self.agent.route_state
        soc = planning_start_soc if planning_start_soc is not None else self.agent.soc
        horizon = planning_time_horizon if planning_time_horizon is not None else float('inf')
        battery = battery_energy if battery_energy is not None else self.agent.vehicle_class.battery_energy_netto
        hos = planning_start_hos if planning_start_hos is not None else self.agent.hos_state
        base_time = planning_start_time if planning_start_time is not None else self.agent.time_of_day

        plan: list[StopAction] = []
        for _ in range(self.agent.max_tour_stops):
            candidates = self._rank_next_stops(route_state, soc, horizon, battery, hos, base_time,
                                               reservation_pricing, excluded_station_ids)
            if not candidates:
                break
            best = candidates[0]
            plan.append(best)
            if best.stop.station_type in self.agent.terminal_station_types:
                break
            if is_virtual_station_id(best.stop.station_id):
                # Virtual corridor station beyond the border: the truck leaves the simulation at
                # the route end before it gets there, and there is no route left to re-scan from.
                # Stops are chosen one at a time, so nothing behind this one could change it.
                break
            position_before = (int(route_state[0]), float(route_state[4]))
            route_state, soc, hos, base_time = self._state_after_stop(best, hos, base_time)
            # A stop that does not move the truck on would make the next scan return the same
            # station for ever.
            if (int(route_state[0]), float(route_state[4])) <= position_before:
                break
        return plan if plan else None

    def plan_over_rows(self, stations, *, hos0, base_time, battery_energy_netto=None,
                       reservation_pricing: ReservationPricing, excluded_station_ids=None):
        """The same cheapest-next-stop loop as calc_charging_stops, over an explicit station list (the scan's row layout) instead of the live route. Used by the pre-entry virtual corridor (utils.virtual_corridor.plan_pre_entry_state), whose rows before the border have no route segment a scan could start from.

        calc_charging_stops advances past a chosen stop by re-scanning the route from it. Here the rows behind the stop are re-based onto the truck's state after it instead: distance and time are measured from the stop's route exit, and the SOC column is shifted so that it continues from the SOC the truck leaves with.

        Returns None unless the plan reaches a terminal row. Choosing one stop at a time can run out of legal next stops. The live loop hands such a partial plan to a truck that re-plans as it drives. Here nothing re-plans, and the caller would read a truck that drove on past its limits out of it, so it gets no plan instead.
        """
        rows = [row for row in stations if not excluded_station_ids or int(row[0]) not in excluded_station_ids]
        hos = copy.copy(hos0)
        plan: list[StopAction] = []
        mainline_distance = 0.0     # [m] route position of the last stop, in the rows' own frame
        mainline_time = 0.0         # [s] the same as driving time
        soc_offset = 0.0            # SOC the stops so far have added to the rows' no-charging SOC
        first = 0                   # index of the first row still ahead of the truck

        for _ in range(self.agent.max_tour_stops):
            ahead = [(row[0], row[1], float(row[2]) - mainline_distance, float(row[3]) - mainline_time,
                      float(row[4]) + soc_offset, *row[5:]) for row in rows[first:]]
            if not ahead:
                break
            ranked = self.solve_heuristic(passed_charging_stations=ahead, hos=hos, max_candidates_per_stop=3,
                                          reservation_pricing=reservation_pricing, base_time=base_time,
                                          followup_from_rows=True).ranked_stops
            if not ranked:
                break
            best = ranked[0]
            plan.append(best)
            if best.stop.station_type in self.agent.terminal_station_types:
                break

            chosen = first + next(i for i, row in enumerate(ahead) if int(row[0]) == best.stop.station_id)
            # HOS clocks, SOC and clock time after the stop are what _state_after_stop computes
            # for the live loop; only its route position is not usable here.
            _, soc_after, hos, base_time = self._state_after_stop(best, hos, base_time)
            mainline_distance = float(rows[chosen][2])
            mainline_time = float(rows[chosen][3])
            soc_offset = soc_after - float(rows[chosen][4])
            first = chosen + 1
        if not plan or plan[-1].stop.station_type not in self.agent.terminal_station_types:
            return None
        return plan

    def _rows_have_usable_followup(self, rows, stop: StopCandidate, soc_after_stop: float, break_type: BreakType, hos: HOSState) -> bool:
        """_stop_has_reachable_followup, answered from a station list instead of a fresh route
        scan: is a charging stop or the destination still feasible (SOC and HOS) after stopping at
        `stop` and leaving with `soc_after_stop`? `rows` is the list `stop` was built from, so
        both are measured from the same origin. Needed wherever the route cannot be scanned from
        the stop -- a virtual corridor station, or any stop of a plan_over_rows solve."""
        hos_projected = copy.copy(hos)
        hos_projected.time_driving += stop.time_to_station
        hos_projected.time_driving_total += stop.time_to_station
        hos_projected.reset_after_break(break_type)
        hos_projected.time_driving += stop.detour_time_back
        hos_projected.time_driving_total += stop.detour_time_back

        ok_types = {StationType.public_cpo.value, StationType.depot_cpo.value,
                    StationType.depot_parking.value, StationType.exit_node.value}
        pausing = self.agent.pausing_regulation
        # SOC back on the mainline after the stop, relative to the rows' no-charging SOC there.
        soc_shift = soc_after_stop + stop.delta_soc_detour_back - stop.soc_at_route_exit
        for row in rows:
            drive_time = float(row[3]) - stop.time_to_route_exit
            if drive_time <= 0.0 or int(row[0]) == stop.station_id or int(row[8]) not in ok_types:
                continue    # behind the stop, the stop itself, or a parking lot (no charging there)
            if drive_time > self.agent.planning_time_horizon:
                break
            if float(row[4]) + soc_shift + float(row[7]) < self.agent.soc_limits.soc_min:
                continue
            if hos_projected.time_driving + drive_time > pausing.driving_time_without_break_max:
                continue
            if hos_projected.time_driving_total + drive_time > pausing.driving_time_without_rest_max:
                continue
            return True
        return False

    def _split_can_be_completed(self, rows, action: StopAction, hos: HOSState) -> bool:
        """Whether a first split taken with `action` can still be completed afterwards.

        The 15 min half does not reset the consecutive driving clock, so the truck has to reach,
        inside what is left of that clock, a station where it can take the 30 min half -- or any
        other break that clears the clock (full break, full rest) -- or the end of its tour.
        Without this the planner takes a first split with nothing in range behind it and the
        truck runs into the driving-time limit.

        `rows` is the station list `action.stop` was built from, so the stations behind the stop
        are already in hand and no further route scan is needed. That list contains the virtual
        corridor stations and their terminal where the tour has them, so the check is the same
        inside the simulation area and on the corridor.
        """
        stop = action.stop
        _, soc_after, hos_after, departure_time = self._state_after_stop(action, hos, 0.0)
        clock_left = self.agent.pausing_regulation.driving_time_without_break_max - hos_after.time_driving
        soc_shift = soc_after - stop.soc_at_route_exit
        for row in rows:
            drive_time = float(row[3]) - stop.time_to_route_exit
            if drive_time <= 0.0 or int(row[0]) == stop.station_id:
                continue    # behind the stop, or the stop itself
            if drive_time > clock_left:
                break       # rows are in route order: nothing further on is in range either
            candidate = StopCandidate(
                station_id=int(row[0]), seg_idx=int(row[1]),
                distance_to_route_exit=float(row[2]) - stop.distance_to_route_exit,
                time_to_route_exit=drive_time, soc_at_route_exit=float(row[4]) + soc_shift,
                detour_time=float(row[5]), detour_distance=float(row[6]), delta_soc_detour=float(row[7]),
                station_type=StationType(int(row[8])), detour_time_back=float(row[9]),
                detour_distance_back=float(row[10]), delta_soc_detour_back=float(row[11])).finalize()
            for followup in self.set_stop_activity(candidate, hos_after, departure_time):
                # A charge without a break does not clear the clock; arriving at the destination
                # or exit (no_stop) ends the tour, which does.
                if followup.break_type == BreakType.no_break and followup.stop_type != StopType.no_stop:
                    continue
                if self.feasibility_check(candidate, followup, hos_after):
                    return True
        return False

    def _rank_next_stops(self, route_state, soc, planning_time_horizon, battery_energy, hos, base_time,
                         reservation_pricing: ReservationPricing = ReservationPricing.none, excluded_station_ids=None) -> list[StopAction]:
        """Candidates for the *next* stop only, cheapest first."""
        passed_charging_stations = self.agent.tour_simulation_function.get_reachable_station(
            planning_start_route_state=route_state,
            planning_start_soc=soc,
            planning_time_horizon=planning_time_horizon,
            battery_energy=battery_energy,
        )
        # passed_charging_stations format: 0 station_id, 1 seg_idx, 2 dist_to_cpo from current position, 3 time_to_cpo from current position, 4 soc_at_cpo, 5 detour_time
        if excluded_station_ids:
            # Stations the caller has ruled out (a CPO that just refused a reservation) are not
            # candidates; the truck may still drive past them.
            passed_charging_stations = [row for row in passed_charging_stations
                                        if int(row[0]) not in excluded_station_ids]
        if not passed_charging_stations:
            return []

        charging_stop_plan = self.solve_heuristic(passed_charging_stations=passed_charging_stations,
                                                  hos=hos, max_candidates_per_stop=3,
                                                  reservation_pricing=reservation_pricing,
                                                  base_time=base_time)
        return charging_stop_plan.ranked_stops or []

        # total_day_driving_time = self.agent.total_day_driving_time
        # time_driving = self.agent.time_driving
        # pausing_reg_0 = self.agent.pausing_regulation.driving_time_max_day
        # pausing_reg_1 = self.agent.pausing_regulation.driving_time_max_without_break
        # soc_min = self.agent.soc_min

    def _station_agent(self, station_id: int):
        """The live agent behind a station row, or None (depot and exit rows have none). A virtual
        corridor row (utils.virtual_corridor) resolves to the model's shared stand-in station.
        Otherwise CPOs first, then parking lots -- the order this planner has always looked them
        up in; parking_by_id is None in runs without parking agents."""
        if is_virtual_station_id(station_id):
            return self.model.virtual_station
        station_agent = self.model.cpo_by_id.get(station_id)
        if station_agent is None and self.model.parking_by_id is not None:
            station_agent = self.model.parking_by_id.get(station_id)
        return station_agent

    def solve_heuristic(self, passed_charging_stations: list, hos: HOSState, max_candidates_per_stop: int = 3, reservation_pricing: ReservationPricing = ReservationPricing.none, planning_time_horizon: float | None = None, base_time: float | None = None,
                        followup_from_rows: bool = False) -> ChargingPlan:
        """Return a ChargingPlan with ranked stop candidates, sorted by cost ascending.

        followup_from_rows: answer the thin-SOC rest-stop check (see below) from
        `passed_charging_stations` itself instead of a route scan from the stop. Set by
        plan_over_rows, whose rows are not tied to the live route."""
        horizon = planning_time_horizon if planning_time_horizon is not None else self.agent.planning_time_horizon
        stop_plan = ChargingPlan(planning_time_horizon=horizon)

        if not passed_charging_stations:
            # print(f"BET {self.agent.unique_id}: No charging stations reachable within the planning horizon.")
            return stop_plan

        # overnight_mode = hos.time_driving_total >= self.agent.pausing_regulation.driving_time_without_rest_max - self.agent.pausing_regulation.time_threshold_overnight_break
        # stop_plan.overnight_mode = overnight_mode

        stops: list[StopCandidate] = []
        for row in passed_charging_stations:
            stop = StopCandidate(
                station_id=int(row[0]),
                seg_idx=int(row[1]),
                distance_to_route_exit=float(row[2]),
                time_to_route_exit=float(row[3]),
                soc_at_route_exit=float(row[4]),
                detour_time=float(row[5]),
                detour_distance=float(row[6]),
                delta_soc_detour=float(row[7]),
                station_type=StationType(int(row[8])),
                detour_time_back=float(row[9]),
                detour_distance_back=float(row[10]),
                delta_soc_detour_back=float(row[11])
            ).finalize()

            if stop.time_to_station <= horizon:
                # print(stop.estimated_charger_wait)
                # if stop.time_to_station <= self.agent.planning_time_horizon:


                # station_agent_planned = self.model.cpo_by_id.get(stop.station_id)
                # if station_agent_planned is None:
                #     station_agent_planned = self.model.parking_by_id.get(stop.station_id)
                # if station_agent_planned is not None:
                #     if action.charger_type != ChargerType.none:
                #             action.stop = action.stop.estimated_charging_price(station_agent_planned, action.stop.station_type)
                #             action.stop = action.stop.estimated_waiting_time(station_agent_planned, action.stop.station_type, bet_agent=self.agent)
                #         else:
                #             action.stop = action.stop.estimated_waiting_time(station_agent_planned, action.stop.station_type, bet_agent=self.agent)


                #     if station_agent_planned is not None:
                #         stop = stop.estimated_charging_price(station_agent_planned, action.stop.station_type)
                #         stop = stop.estimated_waiting_time(station_agent_planned, action.stop.station_type)
                #     if station_agent_planned is None:
                #         station_agent_planned = self.model.parking_by_id.get(action.stop.station_id)
                #         if station_agent_planned is not None:
                #             action.stop = action.stop.estimated_waiting_time(station_agent_planned, action.stop.station_type, bet_agent=self.agent)

                stops.append(stop)

            # if station_agent_planned is not None:
            #     stop = stop.estimated_waiting_time(station_agent_planned)
            # else:
            #     station_agent_planned = self.model.parking_by_id(self.station_id)
            #     if station_agent_planned is not None:
            #         stop = stop.estimated_waiting_time(station_agent_planned)

        # Sort by time to station
        stops.sort(key=lambda x: x.time_to_station)

        # Action selection and scoring of each stop candidate
        candidates: list[tuple[float, StopAction]] = []

        for stop in stops:
            actions = self.set_stop_activity(stop, hos, base_time)
            
            # if overnight_mode:
            #     actions = [a for a in actions if a.break_type == BreakType.full_rest]
            station_agent_planned = self._station_agent(stop.station_id)

            for action in actions:
                if station_agent_planned is not None:
                    action.stop = action.stop.estimated_waiting_time(station_agent_planned, action.stop.station_type, bet_agent=self.agent)
                    if action.stop_type in [StopType.charging_and_resting, StopType.charging_only]:
                        action.stop = action.stop.estimated_charging_price(station_agent_planned, action.stop.station_type)
                        if reservation_pricing is not ReservationPricing.none:
                            action.stop = action.stop.estimated_reservation_price(station_agent_planned, action.stop.station_type)

                cost = self.compute_costs(action, hos, reservation_pricing=reservation_pricing)
                if cost < float('inf'):
                    candidates.append((cost, action))
        
        # Sort by cost ascending
        candidates.sort(key=lambda x: x[0])
        
        # Keep top N candidates per stop, preserving global cost order (candidates already sorted)
        stop_counts: dict[int, int] = {}
        best_rejected_rest_only: tuple[float, StopAction] | None = None
        # rest_only actions always have soc_delta_recharged == 0.0 (set_stop_activity never charges
        # for this stop_type), so soc_after_rest is identical across all of a station's break_type
        # variants -- cache the lookahead result per station_id instead of repeating the same
        # expensive get_reachable_station scan for each variant that reaches this branch.
        reachable_followup_cache: dict[int, bool] = {}
        split_completable_cache: dict[tuple, bool] = {}
        for cost, action in candidates:
            sid = action.stop.station_id
            count = stop_counts.get(sid, 0)
            if count >= max_candidates_per_stop:
                continue

            if (action.break_type == BreakType.onroute_split_first
                    and action.stop.station_type not in self.agent.terminal_station_types):
                # A first split at the destination or exit ends the tour and needs no second half.
                # Anywhere else, only take the first half of a split break if the second half (or another break
                # that clears the driving clock) is still in range afterwards. Checked here, like
                # the rest_only lookahead below, so only candidates that would be used pay for it.
                # A full break at the same station is always among the candidates too, so
                # rejecting the split never leaves the station without an option.
                split_key = (sid, action.stop_type)     # charging or not changes the SOC it leaves with
                split_completable = split_completable_cache.get(split_key)
                if split_completable is None:
                    split_completable = self._split_can_be_completed(passed_charging_stations, action, hos)
                    split_completable_cache[split_key] = split_completable
                if not split_completable:
                    continue

            if action.stop_type == StopType.rest_only:
                soc_after_rest = action.stop.soc_at_station + action.soc_delta_recharged
                if soc_after_rest < self.agent.soc_limits.soc_goal_charging_stop:
                    # Avoid the check for ice vehicles, which don't recharge at all and don't have a soc decrease during driving (soc is always 1.0)
                    # SOC is already thin and rest_only doesn't recharge at all (soc_delta_recharged
                    # is always 0.0 for it) -- only accept this candidate if it actually reaches
                    # ranked_stops (i.e. survived the per-station cap above and would otherwise be
                    # used), and only then pay for the lookahead: a charging stop or the
                    # destination/exit must still be reachable afterward, so the agent doesn't depart
                    # with no energy left to search with. Healthy-SOC rest stops never reach this
                    # branch, and low-SOC ones that lose out on cost/the per-station cap never trigger
                    # it either -- this only runs for candidates that would otherwise actually be used.
                    # Keyed by (station, break_type) rather than just station: full_rest resets
                    # time_driving_total as well as time_driving, while the other break types only
                    # reset time_driving, so the projected HOS budget for the followup check differs.
                    cache_key = (sid, action.break_type)
                    reachable_followup = reachable_followup_cache.get(cache_key)
                    if reachable_followup is None:
                        if followup_from_rows or is_virtual_station_id(sid):
                            # No route to scan from this stop (plan_over_rows, or a virtual
                            # corridor station past the route end): the station list answers it.
                            reachable_followup = self._rows_have_usable_followup(passed_charging_stations, action.stop, soc_after_rest, action.break_type, hos)
                        else:
                            reachable_followup = self._stop_has_reachable_followup(action.stop, soc_after_rest, action.break_type, hos)
                        reachable_followup_cache[cache_key] = reachable_followup
                    if not reachable_followup:
                        if best_rejected_rest_only is None:
                            best_rejected_rest_only = (cost, action)
                        continue  # would strand the agent -- skip, next-best candidate takes its place

            stop_plan.ranked_stops.append(action)
            stop_counts[sid] = count + 1

        # If nothing else survived, the rejected rest_only candidate was actually the only stop
        # possible -- take it anyway. Planning no stop at all silently drops a legally required
        # break for the rest of the trip, which is worse than a rest stop that might leave no
        # further charging opportunity down the road (that risk gets re-evaluated at the next
        # replanning step, whereas "no stop planned" is never revisited).
        if not stop_plan.ranked_stops and best_rejected_rest_only is not None:
            stop_plan.ranked_stops.append(best_rejected_rest_only[1])

        return stop_plan


    def set_stop_activity(self, stop: StopCandidate, hos: HOSState, base_time: float | None = None) -> list[StopAction]:
        actions: list[StopAction] = []
        soc_is = stop.soc_at_station
        # base_time is the moment stop.time_to_station is measured from -- the agent's now for
        # an ordinary plan, or the departure time of a preceding stop for a continuation.
        stop_start_time = (self.agent.time_of_day if base_time is None else base_time) + stop.time_to_station
        is_ice = self.agent.vehicle_class.powertrain_type == 'ice'
        if soc_is < self.agent.soc_limits.soc_stuck:
            soc_is = self.agent.soc_limits.soc_stuck
            # actions.append(StopAction(stop=stop, charger_type=ChargerType.none, charge_duration=0.0, break_duration=0.0, break_credit=0.0, soc_delta_recharged=0.0, hos_action="stuck"))
            # return actions
        
        ## Set possible actions per stop
        # Exit node
        if stop.station_type == StationType.exit_node:
            actions.append(StopAction(stop=stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=stop_start_time, stop_duration=0.0, 
                                      charge_duration=0.0, break_duration=0.0, break_credit=0.0, soc_delta_recharged=0.0, soc_goal_charging=0.0,
                                      stop_type=StopType.no_stop, break_type=BreakType.no_break))
            return actions
        
        for break_type in [BreakType.full_rest, BreakType.onroute_full_break, BreakType.onroute_split_first, BreakType.onroute_split_second]:
            if break_type==BreakType.onroute_split_first and hos.break_status != BreakStatus.no_break_done:
                continue
            if break_type==BreakType.onroute_split_second and hos.break_status != BreakStatus.first_split_done:
                continue

            if break_type == BreakType.full_rest:
                break_duration = self.agent.pausing_regulation.rest_time_full
            elif break_type == BreakType.onroute_full_break:
                break_duration = self.agent.pausing_regulation.pausing_time_full
            elif break_type == BreakType.onroute_split_first:
                break_duration = self.agent.pausing_regulation.pausing_time_split_first
            elif break_type == BreakType.onroute_split_second:
                break_duration = self.agent.pausing_regulation.pausing_time_split_second
            else:
                break_duration = self.agent.pausing_regulation.rest_time_full

            if not is_ice and stop.station_type in (StationType.public_cpo, StationType.depot_cpo):
                stop_type = StopType.charging_and_resting
                # Check if
                preferred_charger = self.select_charger(station_id=stop.station_id, station_type=stop.station_type, stop_type=stop_type, break_type=break_type)
                if preferred_charger != ChargerType.none:
                    charging_power_max = self.bet_planning_utils.calculate_break_power_max(preferred_charger, station_id=stop.station_id)
                    stop_duration, charging_duration, _, _, delta_soc = self.bet_planning_utils.calculate_break_duration_power(charging_power_max, preferred_charger, break_duration, soc_is)
                    soc_goal = self.agent.soc_limits.soc_goal_charging_stop_overnight if break_type == BreakType.full_rest else self.agent.soc_limits.soc_goal_charging_stop
                    actions.append(StopAction(stop=stop, charger_type=preferred_charger, charger_id=-1, stop_start_time=stop_start_time, stop_duration=stop_duration,
                                        charge_duration=charging_duration, break_duration=break_duration,
                                        break_credit=break_duration, soc_delta_recharged=delta_soc,
                                        soc_goal_charging=soc_goal, stop_type=stop_type, break_type=break_type))
            # Add only parking
            # Check if station has parking lots
            if stop.station_type == StationType.public_parking:
                station_agent = self.model.parking_by_id.get(stop.station_id)
            elif stop.station_type == StationType.public_cpo:
                station_agent = self._station_agent(stop.station_id)
            else:
                station_agent = None
            if ((station_agent is not None and station_agent.n_parking_spots > 0) or
                stop.station_type in [StationType.depot_parking, StationType.depot_cpo]):
                charging_duration = 0.0
                delta_soc = 0.0
                stop_type = StopType.rest_only
                preferred_charger = self.select_charger(station_id=stop.station_id, station_type=stop.station_type, stop_type=stop_type, break_type=break_type)
                charging_power_max = self.bet_planning_utils.calculate_break_power_max(preferred_charger, station_id=stop.station_id)
                actions.append(StopAction(stop=stop, charger_type=preferred_charger, charger_id=-1, stop_start_time=stop_start_time,
                                        stop_duration=break_duration, charge_duration=charging_duration, break_duration=break_duration,
                                        break_credit=break_duration, soc_delta_recharged=delta_soc, 
                                        soc_goal_charging=self.agent.soc_limits.soc_goal_charging_stop_overnight, 
                                        stop_type=stop_type, break_type=break_type))
        
        # Arrived at the depot with nothing owed: reaching the destination doesn't need a break
        # attached to it just because it's a candidate stop like any other -- if driving straight
        # there didn't breach the HOS block/day limits, no break is actually due yet (the driver
        # would rest after this delivery, not as part of it). feasibility_check applies the same
        # driving-time checks used for every other action here, so this is naturally rejected
        # whenever a break really is required by the time the agent arrives.
        if stop.station_type in (StationType.depot_cpo, StationType.depot_parking):
            actions.append(StopAction(stop=stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=stop_start_time, stop_duration=0.0,
                                      charge_duration=0.0, break_duration=0.0, break_credit=0.0, soc_delta_recharged=0.0, soc_goal_charging=0.0,
                                      stop_type=StopType.no_stop, break_type=BreakType.no_break))

        # Quick charge - no break time
        break_type = BreakType.no_break
        if not is_ice and stop.station_type in (StationType.public_cpo, StationType.depot_cpo): # and soc_is <= self.agent.soc_limits.soc_recharging_threshold:
            # Short charge
            stop_type = StopType.charging_only
            preferred_charger = self.select_charger(station_id=stop.station_id, station_type=stop.station_type, stop_type=stop_type, break_type=break_type)
            if preferred_charger != ChargerType.none:
                charging_power_max = self.bet_planning_utils.calculate_break_power_max(preferred_charger, station_id=stop.station_id)
                _, charging_duration, _, _, delta_soc = self.bet_planning_utils.calculate_break_duration_power(charging_power_max, preferred_charger, self.agent.pausing_regulation.pausing_time_split_first, soc_is)
                actions.append(StopAction(stop=stop, charger_type=preferred_charger, charger_id=-1, stop_start_time=stop_start_time, stop_duration=charging_duration, 
                                        charge_duration=charging_duration, break_duration=charging_duration, break_credit=0.0, soc_delta_recharged=delta_soc, 
                                        soc_goal_charging=self.agent.soc_limits.soc_goal_charging_stop, stop_type=stop_type, break_type=break_type))
        return actions


    def compute_costs(self, action: StopAction, hos: HOSState, reservation_pricing: ReservationPricing = ReservationPricing.none) -> float:
        # Implement heuristic to select the best charging stop among the reachable ones, e.g. based on detour time, SOC at CPO, etc.
        # For example, we can prioritize stops that allow us to stay above soc_min and minimize detour time, while also considering the pausing regulations.

        # Check HOS feasability of the stop
        feasible = self.feasibility_check(action.stop, action, hos)
        if not feasible:
            action.feasible = False
            return float('inf')  # Infeasible stop, assign high cost

        common_cost = self._compute_common_costs(action, hos)
        
        is_charging = action.stop_type in (StopType.charging_only, StopType.charging_and_resting) and action.charger_type != ChargerType.none

        if reservation_pricing is ReservationPricing.none:
            # This candidate won't go through reservation negotiation (no reservation system, or the
            # ad hoc fallback after negotiation failed entirely), so price in real queueing risk and
            # base price only.
            action.reservation_requested = False
            
            if is_charging:
                c_queue = self._charging_queue_cost(action)
            elif action.stop_type == StopType.rest_only:
                c_queue = self._parking_queue_cost(action)
            else:
                c_queue = 0.0
            c_charging_price = self._charging_price_cost(action, include_reservation_price=False)
            return common_cost + c_queue + c_charging_price

        cost_aware_reservation = reservation_pricing is ReservationPricing.cost_aware

        if cost_aware_reservation and is_charging:
            # Two competing costs: one as if there were no reservation (waiting cost in, reservation price
            # out), one as if the stop were reserved (waiting cost out, reservation price in). The cheaper
            # wins, and the decision is recorded on the action so the reservation controller
            # (BETReservationControllerCostAware) knows whether to actually negotiate a reservation for this stop.
            cost_no_reservation = common_cost + self._charging_queue_cost(action) + self._charging_price_cost(action, include_reservation_price=False)
            cost_with_reservation = common_cost + self._charging_price_cost(action, include_reservation_price=True)
            if cost_with_reservation <= cost_no_reservation:
                action.reservation_requested = True
                return cost_with_reservation
            action.reservation_requested = False
            return cost_no_reservation

        if cost_aware_reservation:
            action.reservation_requested = False

        c_queue = self._queue_cost(action)
        c_charging_price = self._charging_price_cost(action, include_reservation_price=True)

        return common_cost + c_queue + c_charging_price

    def _compute_common_costs(self, action: StopAction, hos: HOSState) -> float:
        """Cost terms shared by every heuristic variant: SOC, detour, HOS, overnight, split-break bonus and exit bonus.

        Excludes queueing/waiting cost and charging-price cost, which differ between the plain heuristic and
        cost-aware variants (e.g. BETPlanningControllerHeuristicAdvanced) and are computed separately via
        _queue_cost / _charging_price_cost so subclasses can recombine them differently.
        """
        stop = action.stop
        soc_after = stop.soc_at_station + action.soc_delta_recharged
        time_driving_at_station = hos.time_driving + stop.time_to_station
        time_driving_total_at_station = hos.time_driving_total + stop.time_to_station

        # Penalize stops with a large detour time/distance
        c_detour = self.agent.planner_config.w_detour_time * (stop.detour_time / self.agent.station_detour_time_max) ** 2

        # Penalize stops, that don't allow enough recharging
        c_soc_deficit = self.agent.planner_config.w_soc_deficit * (max(0.0, (1 - soc_after / self.agent.soc_limits.soc_goal_charging_stop))) ** 2

        # Penalize stops, than run into risk of running to low SOC at the station
        c_soc_risk = self.agent.planner_config.w_soc_risk * (max(0.0, (1.0 - stop.soc_at_station / self.agent.soc_limits.soc_recharging_threshold))) ** 2

        # Penalize too early charging stops at too high SOC
        if action.stop_type in [StopType.charging_only, StopType.charging_and_resting]:
            c_soc_early = self.agent.planner_config.w_soc_early * (max(0.0, (1 - self.agent.soc_limits.soc_recharging_threshold / stop.soc_at_station))) ** 2
        else:
            c_soc_early = 0.0

        # Penalize stops, that are too early during the 4.5h driving time limit
        if action.break_type != BreakType.full_rest:
            c_hos_early_stop = self.agent.planner_config.w_hos_early * (max(0.0, (1.0 - time_driving_at_station / self.agent.pausing_regulation.driving_time_without_break_max))) ** 2
        else:
            c_hos_early_stop = 0.0

        # Penalize stops without break depot, if no en-route break was done yet
        if action.break_type == BreakType.no_break and hos.break_status != BreakStatus.first_split_done:
            c_stop_no_break = self.agent.planner_config.w_stop_no_break
        else:
            c_stop_no_break = 0.0

        # Penalize overnight stops, that are too early during the full day driving time (9h) or driving time (4.5h)
        if action.break_type == BreakType.full_rest:
            c_hos_rest_early_stop = self.agent.planner_config.w_rest_early * (max(0.0, (1.0 - time_driving_total_at_station / self.agent.pausing_regulation.driving_time_without_rest_max))) ** 2
        else:
            c_hos_rest_early_stop = 0.0

        # Penalize en-route stops, when overnight stops get more necessary over total driving time
        if action.break_type != BreakType.full_rest:
            c_hos_rest_risk = self.agent.planner_config.w_rest_risk * (max(0.0, time_driving_total_at_station / self.agent.pausing_regulation.driving_time_without_rest_max)) ** 2
        else:
            c_hos_rest_risk = 0.0

        # Penalize stops that aren't a split break
        if action.break_type in (BreakType.onroute_split_first, BreakType.onroute_split_second):
            c_no_split = 0.0
        else:
            c_no_split = self.agent.planner_config.w_no_split

        # Penalize stops that don't reach the exit or destination
        if stop.station_type in (StationType.exit_node, StationType.depot_parking, StationType.depot_cpo):
            c_no_destination = 0.0
        else:
            c_no_destination = self.agent.planner_config.w_no_destination

        return c_detour + c_soc_deficit + c_soc_risk + c_soc_early + c_hos_early_stop + c_stop_no_break + c_hos_rest_early_stop + c_hos_rest_risk + c_no_split + c_no_destination








        # # Penalty for SOC after charging being below minimum threshold for recharging
        # # soc_deficit = max(0.0, self.agent.soc_limits.soc_recharging_threshold - soc_after)
        # soc_deficit = max(0.0, 1.0 - soc_after / self.agent.soc_limits.soc_threshold_after_charging)
        # c_soc = self.agent.planner_config.w_soc_deficit * soc_deficit ** 2
        
        # # Panelize stops with lower SOC at station than recharging threshold
        # c_soc += self.agent.planner_config.w_soc_risk * max(0.0, (1.0 - (stop.soc_at_station - self.agent.soc_limits.soc_min) / self.agent.soc_limits.soc_recharging_threshold)) ** 2

        # if action.stop_type not in [StopType.charging_only, StopType.charging_and_resting]:
        #     # Cost for not taking a charging break when SOC at station is low, to reflect the risk of infeasibility or tightness of future stops in terms of SOC constraints
        #     soc_risk_delta = 1.0 - stop.soc_at_station / (self.agent.soc_limits.soc_goal_charging_stop - self.agent.soc_limits.soc_min)
        #     c_soc += self.agent.planner_config.w_soc_risk * max(0.0, soc_risk_delta) ** 2
        # else:
        #     # Early recharging cost: penalize charging when SOC is above the recharging threshold
        #     soc_surplus = (stop.soc_at_station - self.agent.soc_limits.soc_recharging_threshold) / (self.agent.soc_limits.soc_goal_charging_stop) # - self.agent.soc_limits.soc_recharging_threshold)
        #     c_soc += self.agent.planner_config.w_soc_early * max(0.0, soc_surplus) ** 2


        # ## Detour cost
        # detour_time_factor = stop.detour_time / self.agent.station_detour_time_max
        # c_detour = self.agent.planner_config.w_detour_time * detour_time_factor

        # ## HOS risk cost
        # time_driving_at_station = hos.time_driving + stop.time_to_station
        # remaining_travel_time = self.agent.pausing_regulation.driving_time_without_break_max - time_driving_at_station
        # # Cost when approaching the maximum driving time without break limit, even if we take a break, to reflect the risk of infeasibility or tightness of the stop in terms of HOS constraints
        # c_hos = self.agent.planner_config.w_hos_risk * max(0.0, 1.0 - remaining_travel_time / self.agent.pausing_regulation.time_threshold_hos_risk) ** 2
        # # Early-stop penalty: discourages stopping when driving block is barely used
        # if action.break_type in [BreakType.onroute_full_break, BreakType.onroute_split_first, BreakType.onroute_split_second]:
        #     # Early-stop penalty: discourages stopping when driving block is barely used
        #     c_hos += self.agent.planner_config.w_early_stop * max(0.0, 1.0 - time_driving_at_station / self.agent.pausing_regulation.driving_time_without_break_max) ** 2
        # else:
        #     # Additional cost for not taking a break when close to the maximum driving time without taking a break limit (4.5h)
        #     c_hos += self.agent.planner_config.w_hos_risk * max(0.0, 1.0 - remaining_travel_time / self.agent.pausing_regulation.driving_time_without_break_max) ** 2
        
        # # Add cost for charging_only and no_break, when onroute_split_first is not yet done, to encourage taking the first split break as a break and not just for charging
        # if action.break_type == BreakType.no_break and hos.break_status in [BreakStatus.no_break_done, BreakStatus.full_break_done, BreakStatus.full_rest_done]:
        #     c_hos += self.agent.planner_config.w_split_break_bonus

        # ## Overnight costs and risk of exceeding total driving time limit
        # time_driven_total_at_station = hos.time_driving_total + stop.time_to_station
        # remaining_total_time = self.agent.pausing_regulation.driving_time_without_rest_max - time_driven_total_at_station
        # # HOS risk of exceeding total driving time limit before next overnight break if we take the overnight break now
        # c_overnight = self.agent.planner_config.w_hos_risk * max(0.0, 1.0 - remaining_total_time / self.agent.pausing_regulation.time_threshold_hos_risk) ** 2
        # if action.break_type == BreakType.full_rest:
        #     # Cost for too early overnight break
        #     c_overnight += self.agent.planner_config.w_overnight_early_stop * max(0.0, 1.0 - time_driven_total_at_station / self.agent.pausing_regulation.driving_time_without_rest_max) ** 2 
        # else:
        #     # Cost for taking an en-route break, when an overnight break is necessary in near future. This en-route break will end in a more or less directly following overnight break, which should be avoided
        #     c_overnight += self.agent.planner_config.w_overnight_hos_risk * max(0.0, 1.0 - remaining_total_time / self.agent.pausing_regulation.driving_time_without_break_max) ** 2

        # ## Bonus for split break if it helps to avoid an infeasible stop due to HOS constraints
        # if action.break_type in (BreakType.onroute_split_first, BreakType.onroute_split_second):
        #     # Split bonus is coupled with the expected charging power during the split break, to reflect that a split break with more charging can be more beneficial in terms of feasibility and efficiency than a split break with little charging
        #     # Normed and linearized to bonus*0, if 400kW charging power max and bonus*1, if 2000kW charging power max
        #     # Becomes positive (additional cost), if less than 400kW expected charging power
        #     # If only parking break without charging add half of the bonus
        #     if action.charger_type == ChargerType.none:
        #         c_split = -self.agent.planner_config.w_split_break_bonus / 2
        #     else:
        #         expected_charging_power = self.bet_planning_utils.calculate_break_power_max(action.charger_type)
        #         c_split = -self.agent.planner_config.w_split_break_bonus * (1/1600 * expected_charging_power - 1/4)
        #         # c_split = -self.agent.planner_config.w_split_break_bonus
        # else:
        #     c_split = 0.0

        # ## Bonus for reaching the simulation are exit or destination with SOC above threshold
        # if (stop.station_type in (StationType.exit_node, StationType.depot_parking, StationType.depot_cpo)
        #     and soc_after >= self.agent.soc_limits.soc_destination):
        #     c_exit_bonus = -self.agent.planner_config.w_exit_bonus
        # else:
        #     c_exit_bonus = 0.0


        # return c_soc + c_detour + c_hos + c_overnight + c_split + c_exit_bonus


    def _queue_cost(self, action: StopAction) -> float:
        """Cost for the expected waiting time in queue, for a stop that WILL be reserved
        (compute_costs prices the unreserved case itself).

        Neglected (0.0) whenever a reservation guarantees the slot: charging stops always get a CPO
        reservation here, and rest-only stops do when parking_lot_reservation is enabled. Only an
        unreservable parking spot still queues.
        """
        if not self.agent.bet_behavior.parking_lot_reservation and action.stop_type == StopType.rest_only:
            return self._parking_queue_cost(action)
        return 0.0

    def _charging_queue_cost(self, action: StopAction) -> float:
        """Queueing cost for a charger, based on the estimated waiting time, regardless of reservation_system state."""
        stop = action.stop
        est_waiting_time = stop.charger_waiting_time_est[action.charger_type.value] if stop.charger_waiting_time_est is not None else 0.0
        max_wait = self.agent.waiting_duration_max[action.charger_type.value]
        waiting_ratio_sq = (est_waiting_time / max_wait) ** 2 if max_wait > 0.0 else 0.0
        return self.agent.planner_config.w_queue_time * waiting_ratio_sq / (1 + waiting_ratio_sq)

    def _parking_queue_cost(self, action: StopAction) -> float:
        """Queueing cost for a parking spot, based on the estimated waiting time."""
        stop = action.stop
        est_waiting_time = stop.parking_waiting_time_est if stop.parking_waiting_time_est is not None else 0.0
        waiting_ratio_sq = (est_waiting_time / self.agent.waiting_duration_max_parking) ** 2 if self.agent.waiting_duration_max_parking > 0.0 else 0.0
        return self.agent.planner_config.w_queue_time * waiting_ratio_sq / (1 + waiting_ratio_sq)

    def _charging_price_cost(self, action: StopAction, include_reservation_price: bool) -> float:
        """Cost for the effective charging price per kWh, optionally amortizing in the CPO's reservation price."""
        if action.stop_type not in [StopType.charging_only, StopType.charging_and_resting]:
            return 0.0

        stop = action.stop
        charger_type = action.charger_type.value
        if stop.charging_price_est is None or stop.charging_price_est[charger_type] <= 0.0:
            return 0.0

        if include_reservation_price and stop.reservation_price_est is not None:
            reservation_price_logic = stop.reservation_price_est[3][charger_type]
            battery_energy_netto = self.agent.vehicle_class.battery_energy_netto
            if reservation_price_logic == CPReservationPriceLogic.per_use: # [€]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] / (action.soc_delta_recharged * battery_energy_netto) if action.soc_delta_recharged > 0.0 else 0.0
            elif reservation_price_logic == CPReservationPriceLogic.per_time: # [€/min]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] * action.charge_duration / 60 / (action.soc_delta_recharged * battery_energy_netto) if action.soc_delta_recharged > 0.0 else 0.0
            elif reservation_price_logic == CPReservationPriceLogic.per_energy: # [€/kWh]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type]
            elif reservation_price_logic == CPReservationPriceLogic.per_power: # [€/kW]
                reservation_price_per_kWh = stop.reservation_price_est[charger_type] * 3600 / action.charge_duration if action.soc_delta_recharged > 0.0 else 0.0
            else:
                reservation_price_per_kWh = 0.0
            charging_price_per_kWh = stop.charging_price_est[charger_type] + reservation_price_per_kWh
        else:
            charging_price_per_kWh = stop.charging_price_est[charger_type]

        if self.agent.charge_price_accept[charger_type] <= 0.0:
            return 0.0
        price_ratio_sq = (charging_price_per_kWh / self.agent.charge_price_accept[charger_type]) ** 2
        return self.agent.planner_config.w_charging_price * price_ratio_sq / (1 + price_ratio_sq)


    def feasibility_check(self, stop: StopCandidate, action: StopAction, hos: HOSState) -> bool:
        # Hard constraints that make a stop infeasible, e.g. due to HOS regulations, SOC limits, etc.
        driving_time_total_at_station = hos.time_driving_total + stop.time_to_station
        driving_time_at_station = hos.time_driving + stop.time_to_station

        # Check if overnight break rest is required
        if driving_time_total_at_station > self.agent.pausing_regulation.driving_time_without_rest_max:
            return False  # Infeasible, driving time at station exceeds total driving time limit
        # Check 4.5h driving block break requirement
        if driving_time_at_station > self.agent.pausing_regulation.driving_time_without_break_max:
            return False  # Infeasible, break required but not planned
        # # Check if overnight break rest is planned, but 4.5h driving block not finished yet
        # if action.break_type == BreakType.full_rest and driving_time_total_at_station < self.agent.pausing_regulation.driving_time_without_break_max:
        #     return False  # Infeasible, overnight break planned but 4.5h driving block not finished yet
        # Check if break split second is planned, but first split break not done yet
        if action.break_type == BreakType.onroute_split_second and hos.break_status != BreakStatus.first_split_done:
            return False  # Infeasible, second split break planned but first split break not done yet
        # Check if break split first is planned, but first split break already done
        if action.break_type == BreakType.onroute_split_first and hos.break_status == BreakStatus.first_split_done:
            return False  # Infeasible, first split break planned but already done
        # Check if SOC at station is below minimum planning threshold
        if action.stop.soc_at_station < self.agent.soc_limits.soc_min:
            return False  # Infeasible, SOC at station is below minimum planning threshold
        # Check if SOC at station is below destination SOC threshold, if the stop is a depot
        if stop.station_type in (StationType.depot_cpo, StationType.depot_parking) and action.stop.soc_at_station < self.agent.soc_limits.soc_destination:
            return False  # Infeasible, SOC at exit is below destination SOC threshold
        if stop.station_type == StationType.exit_node and action.stop.soc_at_station < self.agent.soc_limits.soc_exit:
            return False


        # # Check if overnight break rest is required
        # if driving_time_total_at_station > self.agent.pausing_regulation.driving_time_without_rest_max:
        #     return False  # Infeasible, driving time at station exceeds total driving time limit
        # # if (self.agent.pausing_regulation.driving_time_without_rest_max - driving_time_total_at_station) < self.agent.pausing_regulation.time_threshold_overnight_break:
        # #     if action.break_type != BreakType.full_rest:
        # #         return False  # Infeasible, overnight break required but not planned
        # #     if action.break_duration < self.agent.pausing_regulation.rest_time_full:
        # #         return False  # Infeasible, planned break duration too short for overnight break
        
        # # Check 4.5h driving block break requirement
        # # block_exceeded = driving_time_at_arrival > self.agent.pausing_regulation.driving_time_without_break_max
        # # if block_exceeded and action.break_credit < self.agent.pausing_regulation.pausing_time_split_second:
        # #     return False  # Infeasible, break required but planned break credit is too short
        # if driving_time_at_station > self.agent.pausing_regulation.driving_time_without_break_max:
        #     return False  # Infeasible, break required but not planned
        # if action.break_type == BreakType.onroute_split_second and hos.break_status != BreakStatus.first_split_done:
        #     return False  # Infeasible, second split break planned but first split break not done yet
        # if action.break_type == BreakType.onroute_split_first and hos.break_status == BreakStatus.first_split_done:
        #     return False  # Infeasible, first split break planned but already done
        
        # if action.stop.soc_at_station < self.agent.soc_limits.soc_min:
        #     return False  # Infeasible, SOC at station is below minimum planning threshold

        return True  # If none of the infeasibility conditions are met, the stop is considered feasible