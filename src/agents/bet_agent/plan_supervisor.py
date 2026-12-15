"""Plan supervision for a BET: when to plan, whether the current plan still holds, what to do
when a station turns out bad on arrival.

Sits between the behavior model (which executes the plan tick by tick) and the planning /
reservation modules (which produce it). Three responsibilities:

- charging_stop_planning_step: the per-tick planning trigger. Scheduled from main.py through
  mesa's shuffle_do on the agent hook BET.charging_stop_planning_step, which forwards here.
- replanning_step and the _check_* methods: pre-arrival monitoring of the committed stop (SOC /
  time reachability, published waiting time, price drift, viability of a held reservation), and
  the replan when one of them fails.
- continue_no_cp_available / continue_no_parking_available: rejection on arrival (wait or price
  over the accepted limit, lost reservation window) -- queue here or redirect.

`self.agent` is the truck; all truck state stays on it.
"""
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import ChargerType, StopType, BETActivity, BETActivityGoal, BreakType, StationType, ReservationPricing
from utils.dataclasses import StopCandidate


class PlanSupervisor:
    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model

    def charging_stop_planning_step(self, cached_charging_stops=None) -> None:
        """Trigger charging stop planning if no stop is already planned and the agent is driving or waiting to start.

        `cached_charging_stops`, if given, is reused instead of recomputing calc_charging_stops
        (see replanning_step, which already ran the identical reachability computation).
        """
        if not self.agent.planned_charging_stop.planning_done == -1:
            return

        # If the previous attempt found no feasible stop, retry at most once per charging_stop_replanning_frequency. This is independent of the normal replanning (time_last_replanning)
        time_last_failed_planning = getattr(self.agent, 'time_last_failed_planning', None)
        if time_last_failed_planning is not None and (self.agent.time_of_day - time_last_failed_planning) < self.agent.charging_stop_replanning_frequency:
            return

        if ((self.agent.bet_charging_planning_during_disposition and self.agent.activity == BETActivity.waiting_for_start and self.agent.start_time - self.agent.time_of_day < self.agent.planning_time_before_start_threshold) or
            (self.agent.activity == BETActivity.driving)):

            self.agent.time_last_replanning = self.agent.time_of_day

            self._plan_charging_stop(cached_charging_stops=cached_charging_stops)
        return

    def _plan_charging_stop(self, cached_charging_stops=None) -> None:
        """Produce the plan for the remaining tour and commit its first stop.

        The reservation controller owns the production step: NoReservationController simply runs
        the planning strategy, BETReservationController negotiates slots around it and may suspend
        while a batch-scheduling CPO is computing. `cached_charging_stops` is a stop list the
        caller already solved with identical inputs (replanning_step ran the same reachability
        computation); only a controller that does not re-solve can reuse it.
        """
        agent = self.agent
        reservation_system = agent.bet_behavior.reservation_system
        reservation_system.manage_reservation(
            planning_start_route_state=agent.route_state,
            planning_start_soc=agent.soc,
            planning_time_horizon=agent.planning_time_horizon,
            battery_energy=agent.vehicle_class.battery_energy_netto,
            cached_charging_stops=cached_charging_stops,
        )
        # A quote round is still open: batch-scheduling CPOs owe the truck their answers and the
        # reservation generator is suspended until they arrive or the yield timer runs out. The
        # truck drives on without a plan for that long. Neither the ad-hoc fallback below nor
        # update_planned_charging_stop may run now: the fallback would put an unreserved stop in
        # front of whatever the round books (the generator appends to this list when it
        # resumes), and the update would record a failed attempt, which blocks the planning step
        # for charging_stop_replanning_frequency -- an hour -- while the round is meant to be
        # polled every tick. Returning here leaves planning_done at -1, so the step runs again
        # next tick and manage_reservation collects the answers.
        if reservation_system.pending_generator is not None:
            return
        # Fallback: if the negotiation found no stop, plan an ad-hoc stop so the agent drives to a
        # reachable station and joins the normal queue there instead of driving until SOC is
        # depleted. Without reservations the solve above already was the ad-hoc plan.
        if reservation_system.enabled and not agent.charging_stops_route:
            fallback = agent.bet_behavior.charging_planning_system.calc_charging_stops(
                planning_start_route_state=agent.route_state,
                planning_start_soc=agent.soc,
                planning_time_horizon=agent.planning_time_horizon,
                battery_energy=agent.vehicle_class.battery_energy_netto,
                reservation_pricing=ReservationPricing.none
            )
            if fallback:
                agent.charging_stops_route = fallback

        self._record_plan_shape()
        agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=True, reset=False)
        return

    def _record_plan_shape(self) -> None:
        """Record on the agent how many stops the plan it just received holds and which stop
        follows the first one. Only stop[0] is executed under next_tour_stop, so this is the only
        record of what the discarded tail contained (logged per step as plan_n_stops / plan_next_*)."""
        # stop[0] is still at the head of the list at this point (update_planned_charging_stop has not consumed it yet), so index 1 is the follow-up.
        plan = self.agent.charging_stops_route or []
        self.agent.last_plan_n_stops = len(plan)
        if len(plan) > 1:
            nxt = plan[1]
            self.agent.last_plan_next_station = int(nxt.stop.station_id)
            self.agent.last_plan_next_break = int(getattr(nxt.break_type, 'value', nxt.break_type))
            self.agent.last_plan_next_dist = float(nxt.stop.distance_to_route_exit)
            self.agent.last_plan_next_time = float(nxt.stop.time_to_route_exit)
        else:
            self.agent.last_plan_next_station = -1
            self.agent.last_plan_next_break = -1
            self.agent.last_plan_next_dist = -1.0
            self.agent.last_plan_next_time = -1.0
        return

    def continue_no_cp_available(self, cpo_agent, cp_type, force_replan: bool = False) -> None:
        """Handle rejection at a charge point whose estimated wait exceeds waiting_duration_max,
        or whose price is rejected at arrival.

        If allow_charging_stop_replanning is enabled, the periodic pre-arrival checks
        (replanning_step -> check_waiting_time / check_charging_price) already monitor this station's
        estimated wait and price while en route and redirect away from it before arrival whenever a
        better alternative exists. Reaching this rejection then means those checks already found no
        better option as of their last run, so accept the wait/price and queue here directly instead
        of repeating the same comparison now.

        If replanning is disabled, no such pre-arrival vetting ever happens, so recompute the best
        reachable charging stop from the agent's current state and commit to it here: if the current
        station is still the cheapest reachable option despite the excessive wait, queue here; otherwise
        resume driving toward the better one found.

        force_replan takes that second path even when replanning is enabled. It exists for the one
        caller whose premise the short-circuit above does not hold for: a reservation whose window
        elapsed while the truck was still queueing. The pre-arrival checks vetted this station on
        waiting time and price, not on a booking that has since been lost, and the truck has just
        spent the whole window queueing, so its arrival time everywhere has moved. Dropping into the
        ad-hoc queue here on the strength of a comparison made before any of that happened is what
        left trucks waiting hours at the station they had just given up on -- every such give-up
        (8 of them, 12.6 h) stayed at the same station. The recomputation keeps this station as a
        candidate and may well pick it again; the point is that it is chosen rather than defaulted to.
        """
        if self.agent.allow_charging_stop_replanning and not force_replan:
            self.agent.model._login_cpo_queue(
                bet_agent=self.agent,
                cpo_agent=cpo_agent,
                charger_type=ChargerType(cp_type)
            )
            return

        charging_stops = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
            planning_start_route_state=self.agent.route_state,
            planning_start_soc=self.agent.soc,
            planning_time_horizon=self.agent.planning_time_horizon,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
            reservation_pricing=ReservationPricing.none
        )
        self.agent.charging_stops_route = charging_stops if charging_stops else []

        if not self.agent.charging_stops_route:
            # No feasible option at all, not even this station: queue here anyway rather than
            # driving on blindly with no target and no plan.
            self.agent.model._login_cpo_queue(
                bet_agent=self.agent,
                cpo_agent=cpo_agent,
                charger_type=ChargerType(cp_type)
            )
            return

        self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=True, reset=False)

        if self.agent.planned_charging_stop.station_id == cpo_agent.unique_id:
            # Recalculation confirms this station is still the cheapest reachable option: accept the
            # long wait and queue here directly, rather than calling request_cp()/request_cp_overnight()
            # again only to have it rejected on the same wait-time check.
            if self.agent.planned_charging_stop.stop_type == StopType.rest_only:
                self.agent.activity_goal = BETActivityGoal.parking
                self.agent.model._login_parking_lot_queue(parking_agent=cpo_agent, bet_agent=self.agent)
            else:
                self.agent.activity_goal = BETActivityGoal.overnight_break if self.agent.planned_charging_stop.break_type == BreakType.full_rest else BETActivityGoal.onroute_break
                self.agent.model._login_cpo_queue(
                    bet_agent=self.agent,
                    cpo_agent=cpo_agent,
                    charger_type=self.agent.planned_charging_stop.charger_type
                )
            return

        # A different, better station was found -- but calc_charging_stops' feasibility_check only
        # verifies SOC/HOS reachability, not charger availability, so this "better" candidate can
        # still turn out to be a plain rest_only/parking fallback with no charger at all (e.g. once
        # every genuinely reachable CPO has already failed the same way this one did). Only redirect
        # if it's an actual charging stop; otherwise stay and queue here instead.
        is_actual_charging_stop = (
            self.agent.planned_charging_stop.stop_type in (StopType.charging_only, StopType.charging_and_resting)
            and self.agent.planned_charging_stop.charger_type != ChargerType.none
        )
        if not is_actual_charging_stop:
            self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            self.agent.model._login_cpo_queue(
                bet_agent=self.agent,
                cpo_agent=cpo_agent,
                charger_type=ChargerType(cp_type)
            )
            return

        if self.agent.calculate_detour:
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.driving_from_station
            # planned_charging_stop already holds the new, genuinely chargeable target selected
            # above -- don't let drive_from_station's normal "finished a stop" reset discard it.
            self.agent.skip_plan_reset_on_detour_return = True
            self.agent.bet_behavior.behavior_model.drive_from_station()
        else:
            self.agent.activity = BETActivity.driving
            self.agent.activity_goal = BETActivityGoal.driving
        return

    def continue_no_parking_available(self, station_agent, force_replan: bool = False) -> None:
        """Handle rejection at a parking lot whose estimated wait exceeds waiting_duration_max_parking.

        See continue_no_cp_available: if allow_charging_stop_replanning is enabled, the periodic
        pre-arrival check already vetted this station against the alternatives while en route, so
        accept the wait and queue here directly. Otherwise, recompute the best reachable stop from
        the agent's current state and commit to it, queueing here if this station is still the
        cheapest reachable option despite the excessive wait.

        force_replan is the rest_only counterpart of continue_no_cp_available's, for a parking
        reservation whose window elapsed while the truck was still queueing -- see there for why
        the pre-arrival vetting no longer speaks to that situation.
        """
        if self.agent.allow_charging_stop_replanning and not force_replan:
            self.agent.model._login_parking_lot_queue(parking_agent=station_agent, bet_agent=self.agent)
            return

        charging_stops = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
            planning_start_route_state=self.agent.route_state,
            planning_start_soc=self.agent.soc,
            planning_time_horizon=self.agent.planning_time_horizon,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
            reservation_pricing=ReservationPricing.none
        )
        self.agent.charging_stops_route = charging_stops if charging_stops else []

        if not self.agent.charging_stops_route:
            # No feasible option at all, not even this station: queue here anyway rather than
            # driving on blindly with no target and no plan.
            self.agent.model._login_parking_lot_queue(parking_agent=station_agent, bet_agent=self.agent)
            return

        self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=True, reset=False)

        if self.agent.planned_charging_stop.station_id == station_agent.unique_id:
            # Recalculation confirms this station is still the cheapest reachable option: accept the
            # long wait and queue here directly, rather than calling request_parking_lot_spot() again
            # only to have it rejected on the same wait-time check.
            self.agent.activity_goal = BETActivityGoal.parking
            self.agent.model._login_parking_lot_queue(parking_agent=station_agent, bet_agent=self.agent)
            return

        # A different, better station was found -- but calc_charging_stops' feasibility_check only
        # verifies SOC/HOS reachability, not whether the candidate is actually a place to stop.
        # Unlike continue_no_cp_available, a charging stop is just as good a substitute as another
        # parking/rest_only stop here (either lets the agent take its required break); only reject a
        # candidate that isn't a real stop at all (no_stop, e.g. a pass-through destination/exit).
        is_actual_stop = self.agent.planned_charging_stop.stop_type != StopType.no_stop
        if not is_actual_stop:
            self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            self.agent.activity_goal = BETActivityGoal.parking
            self.agent.model._login_parking_lot_queue(parking_agent=station_agent, bet_agent=self.agent)
            return

        if self.agent.calculate_detour:
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.driving_from_station
            # planned_charging_stop already holds the new target selected above -- don't let
            # drive_from_station's normal "finished a stop" reset discard it.
            self.agent.skip_plan_reset_on_detour_return = True
            self.agent.bet_behavior.behavior_model.drive_from_station()
        else:
            self.agent.activity = BETActivity.driving
            self.agent.activity_goal = BETActivityGoal.driving
        return

    def replanning_step(self) -> None:
        '''Check reachability in terms of time and soc. Cancel the current reservation and replan the charging stop if the planned stop is no longer reachable/optimal.
        This reachability recheck is independent of real_world_delay (delay simulation only affects predicted velocity, not whether a stale plan should be reconsidered).'''
        # calc_charging_stops is an expensive full reachability+scoring pass, so skip it while SOC is
        # comfortably above the recharging threshold: the current plan can't yet have drifted into an
        # SOC problem, so there is nothing for a recompute to catch this cycle. Below the threshold (or
        # under real_world_delay, where predicted velocity/time reachability can drift independently of
        # SOC), run the full recheck.
        cached_charging_stops = None
        recheck_reachability_done = False
        if self.agent.soc <= self.agent.soc_limits.soc_recharging_threshold or self.agent.model.real_world_delay:
            cached_charging_stops = self._check_soc_delay_reachability()
            recheck_reachability_done = True
            # return

        '''Check waiting time and pricing at CPO/parking lot and adapt planned charging stop accordingly'''
        # Run, when no reservation_system or when reservation_system is active but the current plan has no confirmed reservation (cp_id == -1: cost_aware_reservation opted out, or negotiation fell back to an ad hoc plan)
        if not self.agent.bet_behavior.reservation_system.enabled or self.agent.planned_charging_stop.cp_id == -1:
            for feasible_check in [self._check_waiting_time, self._check_waiting_time_parking, self._check_charging_price]:
                charging_stops, station_agent_planned = feasible_check(cached_charging_stops, recheck_reachability_done)
                if charging_stops and charging_stops[0].stop.station_id != station_agent_planned.unique_id:
                    # Reset and go through the full replanning entry point
                    self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
                    self.charging_stop_planning_step(cached_charging_stops=charging_stops)
        
        self.agent.time_last_replanning = self.agent.time_of_day
        return

    def _reserved_stop_still_viable(self) -> bool:
        """Whether the stop the truck currently holds a confirmed reservation for is still usable.

        This asks a physics question -- can the truck still get there, with charge left, in time,
        and get away again -- deliberately NOT "would the planner still choose this station".

        Costs one get_reachable_station pass (~17 ms) instead of a full calc_charging_stops solve,
        plus a second pass only for the thin-SOC lookahead below.
        """
        pcs = self.agent.planned_charging_stop
        if pcs.station_id <= 0:
            # Destination/exit rows (-1/-2/-3) carry no reservation to protect.
            return True

        stations = self.agent.tour_simulation_function.get_reachable_station(
            planning_start_route_state=self.agent.route_state,
            planning_start_soc=self.agent.soc,
            planning_time_horizon=self.agent.planning_time_horizon,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
        )
        row = next((r for r in stations if int(r[0]) == pcs.station_id), None) if stations else None
        if row is None:
            return False  # genuinely out of range now -- the reservation cannot be honoured

        # Row layout: 3 time_to_route_exit, 4 soc_at_route_exit, 5 detour_time, 7 delta_soc_detour, 11 delta_soc_detour_back
        soc_at_station = row[4] + row[7]          # matches StopCandidate.finalize()
        time_to_station = row[3] + row[5]
        if soc_at_station < self.agent.soc_limits.soc_min:
            return False

        # HOS: the same driving-time budgets every feasibility check enforces. Breaching one before
        # arrival means the truck has to stop somewhere else first, so the slot is not reachable
        # as booked.
        if self.agent.hos_state.time_driving + time_to_station > self.agent.pausing_regulation.driving_time_without_break_max:
            return False
        if self.agent.hos_state.time_driving_total + time_to_station > self.agent.pausing_regulation.driving_time_without_rest_max:
            return False

        # Arriving after the reserved window has already ended makes the booking worthless. Merely
        # arriving late *within* the window is left alone: whether that still gets served is the
        # CPO's call (reservation_misuse_policy / cpo_time_delay_reserved_bet_removal), not a
        # reason for the truck to tear up its own reservation here.
        if pcs.stop_start_time >= 0.0 and pcs.stop_duration >= 0.0:
            if self.agent.time_of_day + time_to_station > pcs.stop_start_time + pcs.stop_duration:
                return False

        # Thin post-stop SOC: check the truck can still get somewhere afterwards. Gated on
        # soc_goal_charging_stop, the same threshold bet_planning_heuristic gates its own call on,
        # so healthy stops never pay for the extra scan. This clause matters most for
        # farthest_reachable, which has no _stop_has_reachable_followup guard of its own and so
        # books thin-SOC stops that can dead-end (observed arrival SOCs of 0.085 under it).
        soc_after_charge = pcs.soc_goal_charging if pcs.soc_goal_charging >= 0.0 else soc_at_station
        soc_after_stop = soc_after_charge + row[11]
        if soc_after_stop < self.agent.soc_limits.soc_goal_charging_stop:
            stop = StopCandidate(
                station_id=int(row[0]), seg_idx=int(row[1]),
                distance_to_route_exit=row[2], time_to_route_exit=row[3],
                soc_at_route_exit=row[4], detour_time=row[5], detour_distance=row[6],
                delta_soc_detour=row[7], station_type=StationType(int(row[8])),
                detour_time_back=row[9], detour_distance_back=row[10], delta_soc_detour_back=row[11],
            ).finalize()
            # hos is passed unprojected -- _stop_has_reachable_followup advances it itself.
            if not self.agent.bet_behavior.charging_planning_system._stop_has_reachable_followup(
                    stop, soc_after_stop, pcs.break_type, self.agent.hos_state):
                return False

        return True

    def _check_soc_delay_reachability(self):
        # Check if BET can reach the planned station in time with the current velocity prediction, if not, replan the charging stop
        # cp_id == -1 means the current plan has no confirmed reservation
        if self.agent.planned_charging_stop.cp_id != -1:
            # A confirmed reservation is abandoned only once the stop has become physically
            # unusable. Returns no plan: the caller only feeds the return
            # value to the waiting-time/price checks, which are skipped while a confirmed
            # reservation is held (see replanning_step), and the reservation pass below re-solves
            # from scratch anyway.
            if self._reserved_stop_still_viable():
                return None
            self.agent.bet_behavior.reservation_system.cancel_planned_reservation()
            self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            self.charging_stop_planning_step()
            return None

        # Unconditionally unreserved: the branch above already took every cp_id != -1 case, so the
        # plan being rechecked here has no confirmed reservation by construction.
        charging_stops = self._get_currently_feasable_charging_stops()

        # Check if the planned/reserved CPO ID is still reachable. If not, replan the charging stop
        if not (charging_stops and any(stop.stop.station_id == self.agent.planned_charging_stop.station_id for stop in charging_stops)):
            # If it was reserved, decline the reservation and replan the charging stop, if the reserved CPO is not reachable in time anymore
            if not self.agent.planned_charging_stop.station_found == -1:
                self.agent.bet_behavior.reservation_system.cancel_planned_reservation()
            # Reset the planned charging stop
            self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            # Do replanning (reservation or basic planning depending on the reservation flag).
            # Reuse the reachability result computed above instead of recomputing it: calc_charging_stops
            # is an expensive full simulation/scoring pass, and route_state/soc haven't changed since.
            self.charging_stop_planning_step(cached_charging_stops=charging_stops)

        return charging_stops

    def _check_waiting_time(self, cached_charging_stops=None, recheck_reachability_done=False):
        if self.agent.planned_charging_stop.station_id <= 0 or self.agent.planned_charging_stop.stop_type not in [StopType.charging_and_resting, StopType.charging_only]:
            return None, None

        if self.agent.model.cpo_by_id is not None:
            cpo_agent_planned = self.agent.model.cpo_by_id.get(self.agent.planned_charging_stop.station_id)
        else:
            cpo_agent_planned = None

        if cpo_agent_planned is None or not cpo_agent_planned.waiting_time_approx_flag:
            return None, None
        
        cp_type = self.agent.planned_charging_stop.charger_type.value
        waiting_time = cpo_agent_planned.waiting_time_approx[cp_type]
        if waiting_time <= self.agent.waiting_duration_max[cp_type]:
            return None, None
        
        # Estimated wait is too long: Recalculate the feasible charging stops if not already done in _check_soc_delay_reachability (recheck_reachability_done is True if already computed)
        if recheck_reachability_done:
            charging_stops = cached_charging_stops
        else:
            charging_stops = self._get_currently_feasable_charging_stops()
                    
        return charging_stops, cpo_agent_planned

    def _check_waiting_time_parking(self, cached_charging_stops=None, recheck_reachability_done=False):
        """Pre-arrival equivalent of check_waiting_time for rest_only (parking-only) stops.

        Mirrors check_waiting_time's CPO handling exactly: only acts if the station provides a live
        waiting-time approximation (waiting_time_approx_flag) and we're within its pre-arrival info
        window; otherwise it doesn't attempt an estimate here at all. (The at-arrival fallback
        self.agent-estimate for parking, analogous to request_cp's, lives in request_parking_lot_spot.)
        """
        if self.agent.planned_charging_stop.station_id <= 0 or self.agent.planned_charging_stop.stop_type != StopType.rest_only:
            return None, None
        
        if self.agent.model.parking_by_id is not None:
            parking_agent_planned = self.agent.model.parking_by_id.get(self.agent.planned_charging_stop.station_id)
            if parking_agent_planned is None and self.agent.model.cpo_by_id is not None:
                parking_agent_planned = self.agent.model.cpo_by_id.get(self.agent.planned_charging_stop.station_id)
        elif self.agent.model.cpo_by_id is not None:
            parking_agent_planned = self.agent.model.cpo_by_id.get(self.agent.planned_charging_stop.station_id)
        else:
            parking_agent_planned = None

        if parking_agent_planned is None or not parking_agent_planned.waiting_time_approx_flag:
            return None, None

        waiting_time = parking_agent_planned.waiting_time_approx_parking
        if waiting_time <= self.agent.waiting_duration_max_parking:
            return None, None

        # Estimated wait is too long: only replace the plan if a fresh recomputation actually finds
        # a genuinely different, feasible station reachable from here (see check_waiting_time).
        if recheck_reachability_done:
            charging_stops = cached_charging_stops
        else:
            charging_stops = self._get_currently_feasable_charging_stops()

        return charging_stops, parking_agent_planned

    def _check_charging_price(self, cached_charging_stops=None, recheck_reachability_done=False):
        """Pre-arrival price-drift check, analogous to check_waiting_time but for price.

        The planning heuristic only treats price as a soft ranking cost (c_charging_price), so a stop
        can be chosen even while already over charge_price_accept if nothing better was reachable at
        planning time -- recomputing again here would find the same answer and waste cycles. This only
        acts when the CPO's price for our planned charger type has moved since the stop was chosen
        (charging_price_at_planning) AND is now over charge_price_accept, i.e. a genuine price increase
        that the original decision never accounted for, not a price that was already being accepted as
        the best available option.
        """
        if self.agent.planned_charging_stop.station_id <= 0 or self.agent.planned_charging_stop.stop_type not in [StopType.charging_and_resting, StopType.charging_only]:
            return None, None
        
        if self.agent.model.cpo_by_id is not None:
            cpo_agent_planned = self.agent.model.cpo_by_id.get(self.agent.planned_charging_stop.station_id)
        else:
            cpo_agent_planned = None

        if cpo_agent_planned is None or not cpo_agent_planned.charging_price_info_flag:
            return None, None
        
        cp_type = self.agent.planned_charging_stop.charger_type.value
        price_at_planning = self.agent.planned_charging_stop.charging_price_at_planning
        current_price = cpo_agent_planned.charging_price[cp_type]
        if (price_at_planning >= 0.0 and current_price != price_at_planning and current_price > self.agent.charge_price_accept[cp_type]):
            if recheck_reachability_done:
                charging_stops = cached_charging_stops
            else:
                charging_stops = self._get_currently_feasable_charging_stops()
        else:
            charging_stops = None

        return charging_stops, cpo_agent_planned

    def _get_currently_feasable_charging_stops(self):
        """Fresh ad-hoc solve from the truck's current state (a feasibility recheck, never a plan to
        be negotiated, hence ReservationPricing.none)."""
        charging_stops = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
            planning_start_route_state=self.agent.route_state,
            planning_start_soc=self.agent.soc,
            planning_time_horizon=self.agent.planning_time_horizon,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
            reservation_pricing=ReservationPricing.none
        )
        return charging_stops if charging_stops else None
