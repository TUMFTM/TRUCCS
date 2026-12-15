import copy
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
from agents.bet_agent.behavior_model.behavior_model_choose_on_arrival import BehaviorModelChooseOnArrival
from utils.enums import StopType, StationType, BreakType, ChargerType, ReservationPricing
from utils.dataclasses import StopCandidate, StopAction, HOSState
from utils.virtual_corridor import is_virtual_station_id

_DESTINATION_STATION_TYPES = frozenset({
    StationType.depot_parking,
    StationType.depot_cpo,
    StationType.exit_node,
})

class BETPlanningControllerFarthestReachable(BETPlanningBase):
    """Farthest-reachable planning, expressed as a skip-or-stop walk over the reachable stations.

    Walk the stations in route order and skip station i for exactly as long as station i+1 is still reachable without stopping. The truck therefore commits to the last station from which the next one is out of reach -- which is what "farthest reachable" means -- but it is the *next* station's reachability that decides, not the current one's, so the plan never drives past the last thing it can still get to.
    """
    name = 'farthest_reachable'

    default_behavior_model_class = BehaviorModelChooseOnArrival
    supports_virtual_corridor = True

    # Break types offered at a stop. The splits are deliberately not offered: a split break leaves break_status half-consumed, which only pays off inside a search that can plan the second half and an unpaired first split resets neither HOS clock.
    _BREAK_TYPES = (BreakType.full_rest, BreakType.onroute_full_break)

    def calc_charging_stops(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None, *,
                            reservation_pricing: ReservationPricing, planning_start_hos=None, planning_start_time=None, excluded_station_ids=None):
        """Ordered sequence of stops from the planning start to the destination, in route order.

        The reachability scan runs once; every row is then read through the offsets carried across
        stops (`_build_stop`), so this is one scan per plan rather than one per stop.
        """
        route_state = planning_start_route_state if planning_start_route_state is not None else self.agent.route_state
        soc = planning_start_soc if planning_start_soc is not None else self.agent.soc
        horizon = planning_time_horizon if planning_time_horizon is not None else float('inf')
        battery = battery_energy if battery_energy is not None else self.agent.vehicle_class.battery_energy_netto
        hos_local = copy.copy(planning_start_hos if planning_start_hos is not None else self.agent.hos_state)
        base_time = planning_start_time if planning_start_time is not None else self.agent.time_of_day

        # 0 station_id, 1 seg_idx, 2 distance_to_route_exit, 3 time_to_route_exit, 4 soc_at_route_exit,
        # 5 detour_time, 6 detour_distance, 7 delta_soc_detour, 8 station_type,
        # 9 detour_time_back, 10 detour_distance_back, 11 delta_soc_detour_back
        stations = self.agent.tour_simulation_function.get_reachable_station(
            planning_start_route_state=route_state,
            planning_start_soc=soc,
            planning_time_horizon=horizon,
            battery_energy=battery,
        )
        if not stations:
            return []

        # A station the caller has ruled out (a CPO that just refused a reservation) is dropped from
        # the scan entirely, so the skip test looks past it to the next real candidate instead of
        # treating it as a station the truck could have stopped at.
        if excluded_station_ids:
            stations = [row for row in stations if int(row[0]) not in excluded_station_ids]
            if not stations:
                return []

        return self.plan_over_rows(stations, hos0=hos_local, base_time=base_time, reservation_pricing=reservation_pricing)

    def plan_over_rows(self, stations, *, hos0, base_time, battery_energy_netto=None,
                       reservation_pricing: ReservationPricing, excluded_station_ids=None):
        """The skip-or-stop walk over an explicit station list (the scan's row layout)."""
        if excluded_station_ids:
            stations = [row for row in stations if int(row[0]) not in excluded_station_ids]
        if not stations:
            return []
        hos_local = copy.copy(hos0)

        plan: list[StopAction] = []
        # Offsets carried across stops: how much SOC the stops so far have added, and how far along
        # the route (time and distance) the truck now is. `elapsed` is the wall-clock time those
        # stops cost -- their dwell plus the leg back out to the mainline -- which the station rows
        # know nothing about, since every row's time is pure mainline driving time.
        soc_offset = 0.0
        mainline_time = 0.0
        mainline_distance = 0.0
        elapsed = 0.0
        n = len(stations)

        for i in range(n):
            stop_i = self._build_stop(stations[i], mainline_time, mainline_distance, soc_offset)

            if i < n - 1:
                # Can the truck still reach the next station if it drives straight past this one?
                # While the answer is yes, stopping here is premature.
                next_stop = self._build_stop(stations[i + 1], mainline_time, mainline_distance, soc_offset)
                drive_through = StopAction(
                    stop=next_stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=-1.0,
                    stop_duration=0.0, charge_duration=0.0, break_duration=0.0, break_credit=0.0,
                    soc_delta_recharged=0.0, soc_goal_charging=0.0,
                    stop_type=StopType.no_stop, break_type=BreakType.no_break)
                skip_ok = self.feasibility_check(next_stop, drive_through, hos_local)
                # Reaching the next station is not enough when this one can charge: SOC has to enter
                # the skip decision, or the walk -- which picks where to stop purely from HOS --
                # drives a full battery past every charger and takes its break wherever the clock
                # happens to run out. Measured with no SOC in this decision, a truck entered at 0.98
                # SOC, was planned straight to a parking lot 330 km away past five CPOs, rested there
                # without charging at 0.098 and died 198 km short.
                #
                # Worked example (agent 6029, stranded at 0 SOC with 198 km still to go): at its
                # last charger it was 3.20 h into its consecutive clock and the next charger sat at
                # 4.46 h against a margined limit of 4.167 h -- not reachable, so the skip is
                # refused and it charges where it stands. Without this it drove on and was forced to
                # stop 75 km later at the last parking lot that fit inside its budget, on 0.098 SOC.
                if skip_ok and stop_i.station_type in (StationType.public_cpo, StationType.depot_cpo):
                    if not self._charger_reachable(stations, i + 1, hos_local, soc_offset, mainline_time, mainline_distance):
                        skip_ok = False
            else:
                # Last station within the horizon -- there is nothing left to skip to.
                skip_ok = False

            if skip_ok:
                continue

            next_row = stations[i + 1] if i < n - 1 else None
            best = self._best_action_at(stations, i, stop_i, hos_local, reservation_pricing, next_row, soc_offset)
            if best is None:
                continue

            best.stop_start_time = base_time + elapsed + stop_i.time_to_station
            plan.append(best)

            if stop_i.station_type in self.agent.terminal_station_types:
                break

            # Carry the stop forward. The HOS projection and the SOC/route offsets are the same
            # quantities _state_after_stop computes; they are kept as offsets here so the single
            # scan's rows stay usable instead of needing a fresh planning origin.
            hos_local.time_driving += stop_i.time_to_station
            hos_local.time_driving_total += stop_i.time_to_station
            hos_local.reset_after_break(best.break_type)
            # Back out to the mainline: its own leg, not the inbound one replayed.
            hos_local.time_driving += stop_i.detour_time_back
            hos_local.time_driving_total += stop_i.detour_time_back
            # delta_soc_detour_back, not delta_soc_detour: the leg in is already inside
            # soc_at_station, so what is owed here is the drive back out.
            soc_offset += best.soc_delta_recharged + stop_i.delta_soc_detour_back
            mainline_time = float(stations[i][3])
            mainline_distance = float(stations[i][2])
            elapsed += stop_i.time_to_station + best.stop_duration + stop_i.detour_time_back

            if len(plan) >= self.agent.max_tour_stops:
                break

        return plan

    def _best_action_at(self, stations, i, stop: StopCandidate, hos: HOSState, reservation_pricing: ReservationPricing,
                        next_row=None, soc_offset: float = 0.0) -> StopAction | None:
        """Cheapest feasible way to stop at `stop`, or None if the truck should drive on.

        Feasible means the action clears the HOS and SOC floors on arrival *and* leaves the truck
        able to reach the next station afterwards -- the same question the skip test asks about
        driving past, asked again about each way of stopping. That symmetry is what removes the
        need for a break-type threshold: an onroute_full_break resets time_driving but not
        time_driving_total, so once the daily budget is too thin to cover the next leg it simply
        stops being feasible here, and full_rest is what is left. Nothing has to be tuned, and the
        resulting invariant chains -- every action taken can reach the next station, and the truck
        stops as soon as it cannot -- which is exactly what a farthest-reachable plan should mean.

        When nothing is feasible the cheapest candidate that at least clears soc_min is returned
        anyway: the truck has already been told it cannot reach the next station, so a stop the
        check dislikes still beats driving on with no plan at all.
        """
        row = stations[i]
        actions = self.set_stop_activity(stop, hos)
        if not actions:
            return None

        candidates = [a for a in actions if a.stop_type in (StopType.charging_and_resting, StopType.rest_only)]
        feasible = []
        best_rejected = None
        for action in candidates:
            if self.feasibility_check(action.stop, action, hos):
                if (self._action_reaches_next(row, stop, action, hos, next_row, soc_offset)
                        and self._action_leaves_charger_reachable(stations, i, stop, action, hos, soc_offset)):
                    feasible.append(action)
                    continue
            if action.stop.soc_at_station < self.agent.soc_limits.soc_min:
                continue
            cost = self.single_stop_cost(action)
            if best_rejected is None or cost < best_rejected[0]:
                best_rejected = (cost, action)

        if not feasible:
            if best_rejected is not None:
                return best_rejected[1]
            # Depot/exit rows carry a no_stop arrival action; a plain station does not, and an
            # arrival there that nothing can be done with is not a stop.
            return next((a for a in actions if a.stop_type == StopType.no_stop), None)

        # Price the station only once a stop there is actually on the table -- these are lookups
        # against the live CPO/parking agent, not free.
        station_agent = self._station_agent(stop.station_id, stop.station_type)
        if station_agent is not None:
            stop.estimated_charging_price(station_agent, stop.station_type)
            # Queueing a reservation will remove must not be priced, or the plan is biased away from busy stations it would in fact have reserved.
            # ReservationPricing.none is the ad hoc fallback that will not negotiate at all.
            reserves_charging = reservation_pricing is not ReservationPricing.none
            reserves_parking = reserves_charging and self.agent.bet_behavior.parking_lot_reservation
            if not reserves_charging or (stop.station_type == StationType.public_parking and not reserves_parking):
                stop.estimated_waiting_time(station_agent, stop.station_type, bet_agent=self.agent)

        feasible.sort(key=self.single_stop_cost)
        return feasible[0]

    def _action_leaves_charger_reachable(self, stations, i, stop: StopCandidate, action: StopAction,
                                         hos: HOSState, soc_offset: float) -> bool:
        """Whether, after carrying out `action` at the station at `i`, a charging opportunity (or a
        terminal the tour can legally end at) is still reachable.

        The stop-side counterpart of the skip check in calc_charging_stops, and the reason both
        exist: a plan must not
        commit the truck to a stop that leaves it with nowhere to charge afterwards. An action that
        actually charges is exempt -- it is itself the charging opportunity, and re-asking the
        question of a truck that has just filled up only rejects stops for being the last charger
        before a long empty stretch, which is precisely where it should be stopping.

        Without this, a rest at a parking lot is judged solely on reaching the *next station*, which
        with dense stations is nearly always true, so the truck happily plans a rest that leaves it
        at 0.098 SOC with no charger in range.
        """
        if action.soc_delta_recharged > 0.0:
            return True

        hos_after = copy.copy(hos)
        hos_after.time_driving += stop.time_to_station
        hos_after.time_driving_total += stop.time_to_station
        hos_after.reset_after_break(action.break_type)
        hos_after.time_driving += stop.detour_time_back
        hos_after.time_driving_total += stop.detour_time_back

        soc_offset_after = soc_offset + action.soc_delta_recharged + stop.delta_soc_detour_back
        row = stations[i]
        return self._charger_reachable(stations, i + 1, hos_after, soc_offset_after,
                                       float(row[3]), float(row[2]))

    def _charger_reachable(self, stations, from_idx, hos: HOSState, soc_offset: float,
                           mainline_time: float, mainline_distance: float) -> bool:
        """Whether a charging station -- or a terminal the tour can legally end at -- is reachable
        from the state described by (`hos`, `soc_offset`, `mainline_*`), scanning `stations` from
        `from_idx`. Shared by the skip decision (in calc_charging_stops) and the stop decision
        (_action_leaves_charger_reachable), which ask the same question from different states.

        Two distinct SOC bounds, deliberately not the same number:

          soc_min             loop termination. The no-charging SOC falls monotonically along the
                              route, so once a row's route-exit SOC is under it nothing later is
                              reachable either and the scan can stop. Using the higher threshold
                              here instead would truncate the scan before it could see a terminal
                              the truck can legitimately coast to, and charge it unnecessarily.
          soc_recharging_     the floor a *charger* must be reachable above to count. Plain
          threshold           reachability (i.e. this floor at soc_min) does not work, and the
                              reason is that reachable is not the same as visited: nothing in this
                              strategy commits the truck to the charger this check validates, since
                              the walk picks where to stop from HOS alone. With a soc_min floor the
                              answer is "yes, another charger is reachable" at every CPO a full
                              battery passes, so every skip is granted until the consecutive limit
                              forces a stop ~310-330 km in, typically at a parking lot where only a
                              rest is on offer. Measured that way: 15-18 SOC strandings, all with a
                              parking lot as the last stop. At soc_recharging_threshold the check
                              fails while the truck still has ~0.38 SOC, so the charger it is
                              *currently passing* becomes the stop and it charges: 5 strandings, all
                              of them trucks that entered the area too low to be helped at all.

        Terminals bypass the charger floor -- feasibility_check already holds them to soc_exit /
        soc_destination, which are the correct and stricter bounds for actually ending a tour.

        Costs no extra reachability scan: the station list is already in hand.
        """
        soc_min = self.agent.soc_limits.soc_min
        soc_floor_charger = self.agent.soc_limits.soc_recharging_threshold
        for j in range(from_idx, len(stations)):
            if float(stations[j][4]) + soc_offset < soc_min:
                break
            station_type = StationType(int(stations[j][8]))
            if station_type not in (StationType.public_cpo, StationType.depot_cpo,
                                    StationType.exit_node, StationType.depot_parking):
                continue
            candidate = self._build_stop(stations[j], mainline_time, mainline_distance, soc_offset)
            drive_through = StopAction(
                stop=candidate, charger_type=ChargerType.none, charger_id=-1, stop_start_time=-1.0,
                stop_duration=0.0, charge_duration=0.0, break_duration=0.0, break_credit=0.0,
                soc_delta_recharged=0.0, soc_goal_charging=0.0,
                stop_type=StopType.no_stop, break_type=BreakType.no_break)
            if not self.feasibility_check(candidate, drive_through, hos):
                continue
            if station_type in (StationType.public_cpo, StationType.depot_cpo):
                if candidate.soc_at_station >= soc_floor_charger:
                    return True     # another charger in reach, with SOC to spare
            else:
                return True         # the tour genuinely ends here, at that terminal's own floor
        return False

    def _action_reaches_next(self, row, stop: StopCandidate, action: StopAction, hos: HOSState,
                             next_row, soc_offset: float) -> bool:
        """Whether the truck can still reach the following station once `action` has been carried
        out at `stop`.

        Costs one StopCandidate, not a second reachability scan: the next station's row is already
        in hand, and re-basing it onto the post-stop SOC/route offsets is all that separates "where
        it is from here" from "where it is from after the stop".

        With no next row (`stop` is the last station inside the horizon, normally the destination or
        exit) there is nothing to reach, so the arrival feasibility the caller already checked is
        the whole answer.
        """
        if next_row is None:
            return True

        hos_after = copy.copy(hos)
        hos_after.time_driving += stop.time_to_station
        hos_after.time_driving_total += stop.time_to_station
        hos_after.reset_after_break(action.break_type)
        hos_after.time_driving += stop.detour_time_back
        hos_after.time_driving_total += stop.detour_time_back

        # The break-duration cap (not soc_goal_charging) governs how much SOC a stop really
        # delivers -- calculate_break_duration_power already applied it to soc_delta_recharged --
        # so this is the realistic departure SOC. delta_soc_detour_back is the leg back out; the
        # leg in is already inside soc_at_station.
        soc_offset_after = soc_offset + action.soc_delta_recharged + stop.delta_soc_detour_back
        # After the stop the truck rejoins the mainline at this station's route-exit node, so the
        # next row is re-based onto that position -- the same offsets calc_charging_stops carries
        # forward when it actually commits to the stop.
        next_stop = self._build_stop(next_row, float(row[3]), float(row[2]), soc_offset_after)

        drive_through = StopAction(
            stop=next_stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=-1.0,
            stop_duration=0.0, charge_duration=0.0, break_duration=0.0, break_credit=0.0,
            soc_delta_recharged=0.0, soc_goal_charging=0.0,
            stop_type=StopType.no_stop, break_type=BreakType.no_break)
        return self.feasibility_check(next_stop, drive_through, hos_after)

    def _station_agent(self, station_id: int, station_type: StationType):
        """The live agent behind a station row, or None. parking_by_id is None in runs with no
        parking agents at all, so it is never dereferenced blindly. Virtual corridor rows
        (utils.virtual_corridor) resolve to the model's shared stand-in station."""
        if is_virtual_station_id(station_id):
            return self.model.virtual_station
        if station_type in (StationType.public_cpo, StationType.depot_cpo):
            return self.model.cpo_by_id.get(station_id)
        if self.model.parking_by_id is None:
            return None
        return self.model.parking_by_id.get(station_id)

    def _build_stop(self, row, mainline_time: float = 0.0, mainline_distance: float = 0.0, soc_offset: float = 0.0) -> StopCandidate:
        """A station row as a StopCandidate, re-based onto the truck's state after the stops planned
        so far. Only three columns are relative to the planning origin -- distance, time and the
        no-charging SOC -- so re-basing those three is enough for everything downstream to work off
        a single reachability scan."""
        return StopCandidate(
            station_id=int(row[0]),
            seg_idx=int(row[1]),
            distance_to_route_exit=float(row[2]) - mainline_distance,
            time_to_route_exit=float(row[3]) - mainline_time,
            soc_at_route_exit=float(row[4]) + soc_offset,
            detour_time=float(row[5]),
            detour_distance=float(row[6]),
            delta_soc_detour=float(row[7]),
            station_type=StationType(int(row[8])),
            detour_time_back=float(row[9]),
            detour_distance_back=float(row[10]),
            delta_soc_detour_back=float(row[11]),
        ).finalize()

    def feasibility_check(self, stop: StopCandidate, action: StopAction, hos: HOSState) -> bool:
        """Whether `action` at `stop` is still workable on arrival: the HOS clocks must be inside
        their limits when the truck gets there, and the arrival SOC above the floor that applies to
        that station type.

        The HOS budgets are checked with `time_threshold_hos_risk` held back, not against the raw
        limits, because the planner and the simulation disagree at the boundary in two ways: the
        test here is `>` while BETAgent.step trips the truck at `>=`, and get_reachable_station's
        drive time runs optimistic against what drive() consumes by a roughly constant 0.8-2.3 min
        per leg. Without the reserve a stop projected to arrive at exactly the limit is accepted and
        then missed. Measured, all 4 remaining daily-HOS strandings were trucks that had taken their
        last break at a healthy 6.9-7.6 h of daily driving and then ran out en route to their next
        planned stop, three of them still holding a live plan when the clock hit 9.00 h. This is the
        margin the previous strategy carried on its main path as `time_preferred`; the config
        parameter is the one already documented for it ("remaining time ... under which the BET is
        at risk of violating HOS regulations"), so nothing new has to be tuned.

        Nothing is stranded by the reserve: when it leaves no action feasible, _best_action_at falls
        through to the cheapest candidate clearing soc_min, and the set_stop_activity budget gate has
        already reduced that set to full_rest alone whenever the day is nearly spent.
        """
        hos_margin = max(0.0, self.agent.pausing_regulation.time_threshold_hos_risk)
        if hos.time_driving_total + stop.time_to_station > self.agent.pausing_regulation.driving_time_without_rest_max - hos_margin:
            return False
        if hos.time_driving + stop.time_to_station > self.agent.pausing_regulation.driving_time_without_break_max - hos_margin:
            return False
        if action.stop.soc_at_station < self.agent.soc_limits.soc_min:
            return False
        if stop.station_type == StationType.exit_node and action.stop.soc_at_station < self.agent.soc_limits.soc_exit:
            return False
        if stop.station_type in (StationType.depot_cpo, StationType.depot_parking) and action.stop.soc_at_station < self.agent.soc_limits.soc_destination:
            return False
        return True

    def set_stop_activity(self, stop: StopCandidate, hos: HOSState) -> list[StopAction]:
        """Every way this truck could stop at `stop`: charge-and-rest and/or rest-only, once per
        offered break type. The caller picks between them by cost, which is the point -- whether a
        stop is an overnight rest or a 45-minute break is a decision, not an arithmetic consequence
        of how much daily driving time happens to be left."""
        actions: list[StopAction] = []
        soc_is = stop.soc_at_station
        is_ice = self.agent.vehicle_class.powertrain_type == 'ice'

        if stop.station_type == StationType.exit_node:
            actions.append(StopAction(stop=stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=-1.0, stop_duration=0.0,
                                      charge_duration=0.0, break_duration=0.0, break_credit=0.0, soc_delta_recharged=0.0, soc_goal_charging=0.0,
                                      stop_type=StopType.no_stop, break_type=BreakType.no_break))
            return actions

        station_agent = self._station_agent(stop.station_id, stop.station_type)
        has_parking = ((station_agent is not None and station_agent.n_parking_spots > 0)
                       or stop.station_type in (StationType.depot_parking, StationType.depot_cpo))

        # Daily driving budget left on arrival. An onroute_full_break resets time_driving but never
        # time_driving_total, so once this is short the 45-minute break cannot fix the day and only
        # an overnight rest can -- offering it anyway just hands cost a 45-minute option to prefer
        # over an 11-hour one, which it always will.
        #
        # This is a budget test, not a reachability test, and it has to be: with stations this dense
        # the next one is usually minutes away, so "can I still reach station i+1 after this break"
        # stays true right up to the limit and never forces the rest. Measured, twice: gating on
        # _stop_has_reachable_followup left 23 daily-HOS strandings and gating on
        # _action_reaches_next left 28, every one of them on an onroute break taken as the last
        # break of the day (median daily driving 9.00 h and 8.71 h respectively).
        remaining_daily = (self.agent.pausing_regulation.driving_time_without_rest_max
                           - (hos.time_driving_total + stop.time_to_station))
        rest_required = remaining_daily <= self.agent.pausing_regulation.time_threshold_overnight_break

        for break_type in self._BREAK_TYPES:
            if rest_required and break_type != BreakType.full_rest:
                continue
            break_duration = (self.agent.pausing_regulation.rest_time_full if break_type == BreakType.full_rest
                              else self.agent.pausing_regulation.pausing_time_full)
            soc_goal = (self.agent.soc_limits.soc_goal_charging_stop_overnight if break_type == BreakType.full_rest
                        else self.agent.soc_limits.soc_goal_charging_stop)

            # ICE trucks never charge; they only ever take the rest-only variant, so they never
            # occupy a charge point.
            charging_offered = False
            if not is_ice and stop.station_type in (StationType.public_cpo, StationType.depot_cpo):
                preferred_charger = self.select_charger(station_id=stop.station_id, station_type=stop.station_type,
                                                        stop_type=StopType.charging_and_resting, break_type=break_type)
                if preferred_charger != ChargerType.none:
                    charging_power_max = self.bet_planning_utils.calculate_break_power_max(preferred_charger, station_id=stop.station_id)
                    stop_duration, charging_duration, _, _, delta_soc = self.bet_planning_utils.calculate_break_duration_power(
                        charging_power_max, preferred_charger, break_duration, soc_is)
                    actions.append(StopAction(stop=stop, charger_type=preferred_charger, charger_id=-1, stop_start_time=-1.0,
                                              stop_duration=stop_duration, charge_duration=charging_duration, break_duration=break_duration,
                                              break_credit=break_duration, soc_delta_recharged=delta_soc, soc_goal_charging=soc_goal,
                                              stop_type=StopType.charging_and_resting, break_type=break_type))
                    charging_offered = True

            # Resting at a station whose charger the truck could have used is NOT offered as an alternative to using it. base_policy does offer both and lets cost decide, but single_stop_cost has no SOC term, so a rest that buys no energy is unconditionally cheaper than the same break spent charging: the truck then only ever charges when the post-stop reachability guard rejects resting, i.e. once it is already down at the soc_min reserve.
            if has_parking and not charging_offered:
                # select_charger returns ChargerType.none for rest_only, and soc_delta_recharged is
                # 0.0: a rest stop plugs nothing in, and crediting it a top-up would let the rest of
                # a full_tour_planning plan run off a battery that was never charged.
                preferred_charger = self.select_charger(station_id=stop.station_id, station_type=stop.station_type,
                                                        stop_type=StopType.rest_only, break_type=break_type)
                actions.append(StopAction(stop=stop, charger_type=preferred_charger, charger_id=-1, stop_start_time=-1.0,
                                          stop_duration=break_duration, charge_duration=0.0, break_duration=break_duration,
                                          break_credit=break_duration, soc_delta_recharged=0.0, soc_goal_charging=soc_goal,
                                          stop_type=StopType.rest_only, break_type=break_type))

        if stop.station_type in (StationType.depot_cpo, StationType.depot_parking):
            # Simply arriving is also an option at a destination.
            actions.append(StopAction(stop=stop, charger_type=ChargerType.none, charger_id=-1, stop_start_time=-1.0, stop_duration=0.0,
                                      charge_duration=0.0, break_duration=0.0, break_credit=0.0, soc_delta_recharged=0.0, soc_goal_charging=0.0,
                                      stop_type=StopType.no_stop, break_type=BreakType.no_break))
        return actions
