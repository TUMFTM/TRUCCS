import copy
import numpy as np
import os
import sys
from dataclasses import replace
from typing import Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.reservation_model.bet_reservation_base import BETReservationBase
from utils.dataclasses import HOSState
from utils.virtual_corridor import is_virtual_station_id
from utils.enums import (BreakType, ChargeStopPlanning, ChargerType, CPReservationPriceLogic, StationType, StopType, BETActivity)


class BETReservationController(BETReservationBase):
    """Reservation controller with optional parking lot reservation support.

    In full_tour_planning mode, parking stops advance the planning horizon rather
    than terminating it, so the tour continues to be planned beyond the rest stop.

    If cost_aware_reservation is True, BETPlanningControllerHeuristic.compute_costs runs a dual cost
    calculation per charging stop candidate (with vs. without a reservation) and records the decision on
    StopAction.reservation_requested. This controller then skips the CPO reservation handshake for stops
    where the no-reservation branch won cheaper, booking them as an unreserved arrival instead. When False
    (the default), charging stops are always reserved, matching the original behavior.

    This class is bet_booking_logic 'reservation_simple'; BETReservationControllerCostAware at
    the end of this file is 'reservation_cost_aware'.
    """
    name = 'reservation_simple'

    _no_reservation_cpos_warned = set()
    _no_reservation_parking_warned = set()

    def __init__(self, agent, cost_aware_reservation=False):
        super().__init__(agent)
        self.cost_aware_reservation = cost_aware_reservation
        # Outstanding quote round, or None. Set by _quote_candidates right before it yields and read
        # by manage_reservation every tick:
        #   expected   station ids whose CPO answered "pending" (batch scheduling)
        #   sent_at    time of day the requests went out
        #   received   station id -> response message that has arrived since
        self.pending_wait = None
        self.excluded_station_ids = set()
        # How many *additional* plans to build and quote alongside the planned one, each a full
        # re-solve with the previous candidates' stations excluded.
        self.max_alternative_stops = int(agent.config.get('reservation_max_alternative_stops', 0))

    def manage_reservation(self, planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy,
                           cached_charging_stops=None):
        """Manage the reservation process for the next charging stop, including parking lot reservations if enabled.

        `cached_charging_stops` is part of the BETReservationBase contract and ignored here: a
        negotiation re-solves the tour around the offers it receives anyway."""
        # Resume path: one or more batch-scheduling CPOs owe this truck a quote. _quote_candidates
        # sent every candidate's request in the same tick and yielded once for all of them, so the
        # answers are collected here until every expected CPO has replied or the yield timer has
        # run out, and handed back to the generator in one go. Responses that belong to no open
        # round (a CPO answering after the round was closed) are declined, not dropped: an
        # optimized schedule may be holding the offered window for this truck.
        self._collect_reservation_responses()
        if self.pending_generator is not None:
            wait = self.pending_wait
            if wait is None:
                # A generator is suspended without a round to wait for. Nothing can ever resume
                # it, so release it and plan afresh rather than idling for ever.
                self.pending_generator.close()
                self.pending_generator = None
            else:
                all_answered = wait['expected'] <= set(wait['received'])
                timed_out = self.agent.time_of_day - wait['sent_at'] >= self.agent.reservation_yield_timer
                if not (all_answered or timed_out):
                    return  # still waiting, not yet timed out
                answers = {station_id: wait['received'].get(station_id) for station_id in wait['expected']}
                self.pending_wait = None
                if all(answer is None for answer in answers.values()):
                    # Not one CPO of the round answered in time. Nothing can be ranked, so plan
                    # again right away with every one of them excluded for this attempt, whatever
                    # they send later is declined by _collect_reservation_responses.
                    self.pending_generator.close()
                    self.pending_generator = None
                    self.excluded_station_ids = set(wait['expected'])
                    # fall through below to restart planning immediately
                else:
                    try:
                        self.pending_generator.send(answers)
                        # generator hit another yield (a later tour segment also needs a batch
                        # CPO response, and set a new pending_wait) -> stays pending
                    except StopIteration:
                        self.pending_generator = None
                    return

        # Reservations are planned before departure (during disposition) or while driving. How far
        # the tour start may still move is decided per stop by _start_flexibility, not stored here.
        planning_before_start = (self.agent.bet_charging_planning_during_disposition and self.agent.activity == BETActivity.waiting_for_start)
        if not (planning_before_start or self.agent.activity == BETActivity.driving):
            return

        gen = self._manage_reservation_impl(planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy)
        try:
            next(gen)  # run until the first yield (waiting for batch CPO response)
            self.pending_generator = gen
        except StopIteration:
            pass  # completed without needing to wait

    def _start_flexibility(self):
        """[earlier, later] in seconds (earlier <= 0 <= later): how far the tour START may still be
        moved to meet the window of the stop being booked right now.
        start_time_flexibility is the freedom to leave the depot a little earlier or later than
        scheduled.
        """
        agent = self.agent
        if agent.activity != BETActivity.waiting_for_start or agent.charging_stops_route:
            return [0.0, 0.0]
        scheduled = getattr(agent, 'start_time_scheduled', agent.start_time)
        earlier = min(0.0, scheduled + agent.start_time_flexibility[0] - agent.start_time)
        earlier = max(earlier, min(0.0, agent.time_of_day + agent.dt - agent.start_time))
        if agent.hos_state.time_driving_total > 0.0:
            earlier = 0.0
        later = max(0.0, scheduled + agent.start_time_flexibility[1] - agent.start_time)
        return [earlier, later]

    def _shift_tour_start(self, start_time_diff) -> None:
        """Move the tour start by the offset between a confirmed window and the ETA it was requested
        for, as far as _start_flexibility allows. A window that starts later than the flexibility
        covers is met by leaving as late as allowed and waiting the rest at the station, nothing is
        shifted for a truck that is already under way or for a later stop of the tour."""
        if not start_time_diff:
            return
        earlier, later = self._start_flexibility()
        shift = min(max(float(start_time_diff), earlier), later)
        if shift == 0.0:
            return
        agent = self.agent
        agent.start_time = ((agent.start_time + shift) // agent.dt) * agent.dt

    def _manage_reservation_impl(self, planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy):
        """Generator implementing the reservation procedure. Yields when waiting for a batch CPO response."""
        excluded_station_ids, self.excluded_station_ids = self.excluded_station_ids, set()
        # This routine only ever appends to charging_stops_route, and update_planned_charging_stop
        # consumes it from the front - so anything left over from a previous planning attempt
        # would be handed to the truck ahead of what is planned here.
        self.cancel_pending_route_reservations()
        self.agent.charging_stops_route = []
        # Under full_tour_planning the loop re-enters with the state the truck will be in after
        # the stop it just reserved, not just its position - see _advance_past_stop. None means
        # "the truck's current state", which is what the first pass plans from.
        planning_start_hos = None
        planning_start_time = None
        # Guards against a continuation that never advances - see the checks at the top of the
        # loop. max_tour_stops bounds the number of stops any planner will put on one tour, so it
        # is the natural cap on how many times this loop may legitimately re-enter.
        last_position = None
        for _ in range(self.agent.max_tour_stops):
            just_booked = (self.agent.charging_stops_route[-1].stop.station_id if self.agent.charging_stops_route else None)

            position = (int(planning_start_route_state[0]), float(planning_start_route_state[4]))
            if last_position is not None and position <= last_position:
                # The previous pass booked a stop that did not move the truck along the route.
                # Keep what has been booked and stop planning rather than re-solving for ever,
                # the agent's own stuck handling then sees a truck that cannot get further.
                return
            last_position = position

            passed_charging_stations = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
                planning_start_route_state=planning_start_route_state,
                planning_start_soc=planning_start_soc,
                planning_time_horizon=planning_time_horizon,
                battery_energy=battery_energy,
                reservation_pricing=self.pricing,
                planning_start_hos=planning_start_hos,
                planning_start_time=planning_start_time,
                excluded_station_ids={just_booked} if just_booked is not None else None,
            )
            if not passed_charging_stations:
                # Nothing further is reachable. Whatever earlier passes booked stays: those stops
                # are real, and some carry a reservation already confirmed at the CPO, so clearing
                # the list here would strand the truck while leaving the CPO's slot booked. On the
                # first pass the list is empty anyway (reset above), so this matches the previous
                # behaviour for that case.
                return

            for charging_station in passed_charging_stations:
                station_type = charging_station.stop.station_type
                station_id = charging_station.stop.station_id

                ## Public parking
                if station_type == StationType.public_parking:
                    if not self.agent.bet_behavior.parking_lot_reservation:
                        # No reservation: record the stop as-is
                        self.agent.charging_stops_route.append(self._make_stop_entry(charging_station, duration=charging_station.stop_duration))
                        if self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                            # Advance past the parking stop and keep planning the rest of the tour
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=None, duration=None, base_hos=planning_start_hos, base_time=planning_start_time)
                            break  # restart while loop
                        return

                    # Attempt parking reservation
                    confirmed, start_time, duration, spot_id = self._request_parking_reservation(
                        charging_station, base_time=planning_start_time)
                    if confirmed:
                        self.agent.charging_stops_route.append(self._make_stop_entry(charging_station, start_time=start_time, duration=duration, cp_id=spot_id))
                        if self.agent.charge_stop_planning_tour == ChargeStopPlanning.next_tour_stop:
                            return
                        elif self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                            # Parking does not recharge, SOC stays at arrival value
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=start_time, duration=duration, base_hos=planning_start_hos)
                            # planning_start_route_state = start_time + duration
                            # planning_start_soc = charging_station.stop.soc_at_station
                            break  # restart while loop
                        else:
                            return
                    else:
                        # Parking reservation refused. Same reasoning as the CPO paths (see
                        # _book_unreserved): the entries after this one are later stops on the
                        # tour, not alternative spots for this one, so skipping to them drops the
                        # rest the truck needs. Take the spot unreserved and queue for it instead.
                        advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                        if advance is None:
                            return
                        planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                        break

                ## Depot / Exit / other non-charging destination
                elif station_type != StationType.public_cpo:
                    # No reservation needed
                    self.agent.charging_stops_route.append(self._make_stop_entry(charging_station))
                    return

                ## Public CPO
                else:
                    # Rest-only stop at a CPO station, treat exactly like public_parking
                    if charging_station.stop_type == StopType.rest_only:
                        if not self.agent.bet_behavior.parking_lot_reservation:
                            self.agent.charging_stops_route.append(self._make_stop_entry(charging_station, duration=charging_station.stop_duration))
                            if self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                                planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=None, duration=None, base_hos=planning_start_hos, base_time=planning_start_time)
                                break
                            return

                        confirmed, start_time, duration, spot_id = self._request_parking_reservation(
                            charging_station, base_time=planning_start_time)
                        if confirmed:
                            self.agent.charging_stops_route.append(self._make_stop_entry(charging_station, start_time=start_time, duration=duration, cp_id=spot_id))
                            if self.agent.charge_stop_planning_tour == ChargeStopPlanning.next_tour_stop:
                                return
                            elif self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                                planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=start_time, duration=duration, base_hos=planning_start_hos)
                                # planning_start_route_state = start_time + duration
                                # planning_start_soc = charging_station.stop.soc_at_station
                                break
                            else:
                                return
                        else:
                            advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                            if advance is None:
                                return
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                            break

                    # Charging (or charging and resting) stop at the CPO station
                    else:
                        # A virtual corridor station (utils.virtual_corridor) has no agent to
                        # negotiate with and is never executed, so it is booked as an unreserved
                        # arrival below, without the missing-reservation-system warning.
                        is_virtual = is_virtual_station_id(station_id)
                        cpo_agent = None if is_virtual else self.model.cpo_by_id.get(station_id)
                        cpo_supports_reservation = cpo_agent is not None and cpo_agent.reservation_controller is not None

                        if not cpo_supports_reservation and not is_virtual and station_id not in self._no_reservation_cpos_warned:
                            self._no_reservation_cpos_warned.add(station_id)
                            # print(f"CPO {station_id} does not support charging point reservations, falling back to ad-hoc charging for BETs requesting a reservation there.")

                        if station_id in excluded_station_ids:
                            # CPO never answered the last quote round -> skip it for this replanning attempt and arrive unreserved
                            cpo_supports_reservation = False

                        # With a cost-aware heuristic, the heuristic already decided whether a reservation is worth its price for this stop. If not, skip the CPO handshake and book the stop as an unreserved arrival, accepting the estimated queueing time.
                        #
                        # Only cost-aware mode gets to opt out. reservation_requested defaults to
                        # False on StopAction and no strategy sets it under simple reservation
                        # (they have no reason to -- there is no decision to record), so testing it
                        # unconditionally made simple mode skip every handshake and never reserve
                        # anything, contradicting this class's own docstring. Simple mode always
                        # reserves, which is also what the planners cost it as.
                        if self.cost_aware_reservation and not charging_station.reservation_requested:
                            self.agent.charging_stops_route.append(
                                self._make_stop_entry(charging_station, duration=charging_station.stop_duration, charger_type=charging_station.charger_type.value)
                            )
                            if self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                                planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=None, duration=None, base_hos=planning_start_hos, base_time=planning_start_time)
                                break
                            return

                        # CPO has no reservation system at all -> treat it like a negotiation that came back with no response
                        if not cpo_supports_reservation:
                            advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                            if advance is None:
                                return
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                            break

                        # Quote the planned station and the first charging stop of up to max_alternative_stops further plans, each a full re-solve with the previous candidates' stations excluded - so they are genuinely different tours, not the same tour with one station swapped. Quotes are non-binding (the CPO only computes free windows, make_reservation is what books), so holding several and confirming one is legitimate.
                        quotes = yield from self._quote_candidates(
                            charging_station, cpo_agent, excluded_station_ids,
                            planning_start_route_state, planning_start_soc, planning_time_horizon,
                            battery_energy, planning_start_hos, planning_start_time)

                        if not quotes:
                            # Nothing quotable anywhere - arrive unreserved at the planned station
                            advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                            if advance is None:
                                return
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                            break

                        # Every offer is priced as the stop as actually offered, the cheapest one is booked.
                        best = self._best_offer(quotes)
                        if best is None:
                            for quote in quotes:
                                self.make_reservation(quote['cpo'], None)  # decline every held quote
                            advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                            if advance is None:
                                return
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                            break

                        selected_alternative = best['selected']
                        start_time_diff = best['start_time_diff']
                        charging_station = best['realized']   # the stop as actually offered, not as planned
                        cpo_agent = best['cpo']
                        station_id = charging_station.stop.station_id
                        for quote in quotes:
                            if quote['cpo'] is not cpo_agent:
                                self.make_reservation(quote['cpo'], None)
                        reservation_confirmed = self.make_reservation(cpo_agent, selected_alternative)

                        if reservation_confirmed:
                            # Meet the window by moving the departure instead of waiting at the
                            # station - only possible for the first stop of a tour that has not
                            # started (see _start_flexibility)
                            self._shift_tour_start(start_time_diff)

                        if reservation_confirmed:
                            self.agent.charging_stops_route.append(
                                self._make_stop_entry(
                                    charging_station,
                                    start_time=selected_alternative[2],
                                    duration=selected_alternative[3],
                                    cp_id=selected_alternative[0],
                                    charger_type=selected_alternative[1],
                                )
                            )
                            if self.agent.charge_stop_planning_tour == ChargeStopPlanning.next_tour_stop:
                                return
                            elif self.agent.charge_stop_planning_tour == ChargeStopPlanning.full_tour_planning:
                                # No "is the tour finished?" test here. The previous one read
                                # passed_charging_stations[-1] -- the LAST row of the whole plan,
                                # which every planner emits as the depot/exit terminal, so it was
                                # true whenever a reservation actually confirmed and ended tour
                                # planning right there. What it meant to ask is whether any
                                # actionable stop remains *after this one*, and the loop answers
                                # that by itself: re-planning from the post-stop state either finds
                                # another stop, or returns a plan whose only content is the
                                # terminal row, which the depot/exit branch above records before
                                # returning. Every other advance path in this method already
                                # relies on that, which is why parking stops chained correctly
                                # while confirmed charging reservations did not.
                                planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = self._advance_past_stop(charging_station, start_time=selected_alternative[2], duration=selected_alternative[3], base_hos=planning_start_hos)
                                # planning_start_route_state = selected_alternative[2] + selected_alternative[3]
                                # planning_start_soc = self.agent.soc_goal_charging
                                break  # restart while loop for the next segment
                            else:
                                return
                        else:
                            # The winning offer could not be booked after all (the CPO gave the slot away
                            # between quoting and confirming). Every alternative was already compared
                            # against it and lost, and re-quoting would only race again, so arrive
                            # unreserved at this stop -- which is what the ad hoc baseline priced.
                            advance = self._book_unreserved(charging_station, planning_start_hos, planning_start_time)
                            if advance is None:
                                return
                            planning_start_route_state, planning_start_soc, planning_start_hos, planning_start_time = advance
                            break
            else:
                # for-loop exhausted without finding an actionable stop
                return

        # max_tour_stops passes without reaching a terminal stop. No planner produces a tour this
        # long, so this is a continuation that kept finding new stops without getting anywhere --
        # keep what was booked, same as the no-progress guard above.
        return


    def _next_candidate_plan(self, excluded_station_ids, planning_start_route_state, planning_start_soc,
                             planning_time_horizon, battery_energy, planning_start_hos, planning_start_time):
        """(first charging stop, its CPO) of the best plan avoiding `excluded_station_ids`.

        Re-solving with a station excluded returns a genuinely different tour - possibly a different
        number of stops, different chargers and different SOC targets - not the same tour with one
        station substituted. So the candidates being quoted are the first stops of k alternative plans,
        and comparing their offers is a comparison between whole plans.

        The plan's own cost is not returned: the caller prices each offer as the stop as offered plus
        the tail re-solved from the post-offer state, which supersedes it. Note ~20% of these solves
        come back _STATUS_PARTIAL (measured on a 120-BET day), i.e. the candidate's plan does not
        reach the destination at all, that is acceptable only because the offer ranking re-solves the
        tail rather than trusting this plan's cost.

        None when there is no further candidate: no plan, one that does not start with a chargeable CPO
        stop, or one that re-proposes an excluded station (which means the strategy ignores exclusions,
        so no further alternatives exist for it).
        """
        plan = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
            planning_start_route_state=planning_start_route_state,
            planning_start_soc=planning_start_soc,
            planning_time_horizon=planning_time_horizon,
            battery_energy=battery_energy,
            reservation_pricing=self.pricing,
            planning_start_hos=planning_start_hos,
            planning_start_time=planning_start_time,
            excluded_station_ids=excluded_station_ids or None,
        )
        if not plan:
            return None
        stop = plan[0]
        if stop.stop_type not in (StopType.charging_only, StopType.charging_and_resting):
            return None
        if stop.stop.station_type != StationType.public_cpo:
            return None
        if stop.stop.station_id in excluded_station_ids:
            return None
        cpo_agent = self.model.cpo_by_id.get(stop.stop.station_id)
        if cpo_agent is None or cpo_agent.reservation_controller is None:
            return None
        return stop, cpo_agent

    def _quote_candidates(self, charging_station, cpo_agent, excluded_station_ids, planning_start_route_state,
                          planning_start_soc, planning_time_horizon, battery_energy, planning_start_hos,
                          planning_start_time):
        """Generator: quote the planned stop and up to max_alternative_stops alternative plans, all at once.

        Returns the list of quotes (see _quote_from_response for their shape), possibly empty.

        Two phases, both in the tick this is called in:
          1. build the candidates -- the planned stop, then one full re-solve per alternative with
             every earlier candidate's station (and the stations excluded for this pass) left out
          2. send one request to every candidate's CPO.
        A CPO that answers immediately contributes its quote right away. A CPO that schedules in
        batches answers "pending" (a response with confirmed=False) and pushes its real answer to
        the truck's inbox later. All such CPOs are waited for together: this yields ONCE with
        self.pending_wait describing the round, and manage_reservation sends back one dict
        {station_id: response or None} when every CPO has answered or the yield timer ran out.
        Asking one CPO after another, each with its own wait, would have cost one batch window per
        candidate, asked together they cost one.

        Asking is non-binding for today's CPOs (they only compute free windows). An optimized
        schedule may hold what it offers, so every quote the truck does not confirm is declined --
        here for stations it has driven past while waiting, in the caller for the losers of the
        ranking, and in _collect_reservation_responses for answers arriving after the round closed.
        """
        # Phase 1: candidates. Seeding the exclusion set with excluded_station_ids keeps a retry
        # after a silent CPO from re-proposing that CPO as an alternative.
        candidates = [(charging_station, cpo_agent)]
        candidate_excluded = set(excluded_station_ids) | {charging_station.stop.station_id}
        for _ in range(self.max_alternative_stops):
            candidate = self._next_candidate_plan(
                candidate_excluded, planning_start_route_state, planning_start_soc,
                planning_time_horizon, battery_energy, planning_start_hos, planning_start_time)
            if candidate is None:
                break
            candidates.append(candidate)
            candidate_excluded.add(candidate[0].stop.station_id)

        # Phase 2: requests, all in this tick.
        quotes = []
        pending = {}
        for candidate_stop, candidate_cpo in candidates:
            request_message, response = self.request_reservation(candidate_cpo, candidate_stop, base_time=planning_start_time)
            response = self._single_response(response)
            if response is not None and not response.confirmed:
                pending[candidate_stop.stop.station_id] = (candidate_stop, candidate_cpo, request_message)
                continue
            quote = self._quote_from_response(candidate_stop, candidate_cpo, request_message, response)
            if quote is not None:
                quotes.append(quote)

        if not pending:
            return quotes

        self.pending_wait = {'expected': set(pending), 'sent_at': self.agent.time_of_day, 'received': {}}
        answers = yield
        self.pending_wait = None
        for station_id, (candidate_stop, candidate_cpo, request_message) in pending.items():
            response = self._single_response(answers.get(station_id) if answers else None)
            quote = self._quote_from_response(candidate_stop, candidate_cpo, request_message, response)
            if quote is not None:
                quotes.append(quote)
        # The truck kept driving while the batch CPOs computed, a station whose exit is now behind
        # it cannot be booked any more, however good its window.
        return self._drop_passed_stations(quotes)

    @staticmethod
    def _single_response(response):
        """The one response message out of what a CPO returned, or None for 'nothing offered'."""
        if isinstance(response, list):
            return response[0] if response else None
        return response

    @staticmethod
    def _quote_from_response(stop_action, cpo_agent, request_message, response):
        """Quote dict for the ranking, or None when this CPO offers nothing usable.

        A pending (unconfirmed) response counts as nothing offered here: by the time this is called
        the round is over, so an unconfirmed message means the CPO never delivered.
        """
        if response is None or not response.confirmed:
            return None
        if not response.alternatives:
            return None
        return {'stop': stop_action, 'cpo': cpo_agent, 'request': request_message,
                'alternatives': response.alternatives}

    def _drop_passed_stations(self, quotes):
        """Quotes whose station the truck can still reach, the others are declined.

        route_state[0] is the segment the truck is on and StopCandidate.seg_idx the segment of the
        station's exit, both on the same route indexing (see bet_charging_reachability). Only a
        driving truck can have passed anything.
        """
        if self.agent.activity != BETActivity.driving:
            return quotes
        current_seg = int(self.agent.route_state[0])
        kept = []
        for quote in quotes:
            if int(quote['stop'].stop.seg_idx) < current_seg:
                self.make_reservation(quote['cpo'], None)
            else:
                kept.append(quote)
        return kept

    def _collect_reservation_responses(self):
        """Move inbox responses into the open quote round, decline those that belong to none.

        A response from a station the open round is waiting for is kept for the generator. Every
        other response - for a round already closed by the yield timer, or arriving with no
        generator pending at all - is answered with a decline, so a CPO that holds offered windows
        does not keep one for a truck that will never confirm it.
        """
        inbox = self.agent.reservation_inbox
        wait = self.pending_wait if self.pending_generator is not None else None
        for msg in list(inbox):
            if not isinstance(msg, self.model.reservationresponsemessage):
                continue
            inbox.remove(msg)
            if wait is not None and msg.sender in wait['expected'] and msg.sender not in wait['received']:
                wait['received'][msg.sender] = msg
            else:
                self._decline_late_response(msg)

    def _decline_late_response(self, msg):
        if not msg.confirmed:
            return  # nothing was offered, nothing to release
        cpo_agent = self.model.cpo_by_id.get(msg.sender)
        if cpo_agent is None or cpo_agent.reservation_controller is None:
            return
        self.make_reservation(cpo_agent, None)

    def _realize_offer(self, stop_action, alt, cpo_agent, price_already_considered):
        """The stop as this offer would actually be executed, or None if its price is unacceptable.

        The planner sized this stop for a target SOC, the CPO may grant less time or less power
        than that needs, so the SOC the window can really deliver is re-derived from the charging
        curve under the granted duration at the granted power.

        alt[7] is the power the CPO guarantees for this window, which is the site's headroom over
        it and not the charger's nameplate. Sizing against nameplate instead was what let a truck
        book a 63-minute window for a charge that needed 2.4 hours at the power the site could
        actually supply: the feasibility check passed against a charger that did not exist. It is
        still capped by the vehicle's own limit, since a guarantee larger than the truck can accept
        would overstate the window from the other end.
        """
        charger_value = int(alt[1])
        start_time = float(alt[2])
        duration_s = float(alt[3])
        if duration_s <= 0.0:
            return None

        charger_type = ChargerType(charger_value)
        soc_at_station = stop_action.stop.soc_at_station
        power_max = min(float(alt[7]),
                        self.bet_planning_utils.calculate_break_power_max(
                            charger_type, station_id=stop_action.stop.station_id))
        if power_max <= 0.0:
            return None
        max_charging_time = max(0.0, duration_s - self.agent.charger_plugging_time[0] - self.agent.charger_plugging_time[1])
        charge_duration, _, _, delta_soc = self.bet_planning_utils.charging_time_from_power_curve(
            soc_start=soc_at_station, soc_target=stop_action.soc_goal_charging, charging_power=power_max,
            charger_type=charger_type, timestep=self.agent.dt, max_time=max_charging_time)
        if delta_soc <= 0.0:
            return None

        energy_kwh = delta_soc * self.agent.vehicle_class.battery_energy_netto
        charging_price_per_kwh = float(alt[8]) if alt[8] is not None else 0.0
        reservation_price = self._reservation_price_absolute(cpo_agent, charger_value, energy_kwh, duration_s, alt[9])

        if not price_already_considered and alt[8] is not None:
            reservation_price_per_kwh = reservation_price / energy_kwh if energy_kwh > 0.0 else 0.0
            if charging_price_per_kwh + reservation_price_per_kwh > self.agent.charge_price_accept[charger_value]:
                return None

        realized_action = replace(
            stop_action,
            charger_type=charger_type,
            stop_start_time=start_time,
            stop_duration=duration_s,
            charge_duration=charge_duration,
            soc_delta_recharged=delta_soc,
            soc_goal_charging=soc_at_station + delta_soc,
        )
        return {'action': realized_action,
                'soc_after': soc_at_station + delta_soc,
                'energy_cost': charging_price_per_kwh * energy_kwh,
                'reservation_price': reservation_price}

    def _best_offer(self, quotes):
        """Cheapest (quote, offer) pair over every station quoted, or None if none is usable.

        An offer is priced as the stop exactly as offered: its energy cost, its reservation price
        and the driver's time for the dwell, the start delay and the round-trip detour. The route
        is fixed, so the detour is the only cost of reaching one station rather than another, and
        offers at different stations are directly comparable.
        """
        value_of_time = self.agent.value_of_time_truck_eur_per_s
        best = None

        for quote in quotes:
            stop_action = quote['stop']
            cpo_agent = quote['cpo']
            original_start = quote['request'].time_start
            soc_start = quote['request'].soc_start
            price_already_considered = cpo_agent.charging_price_info_flag

            for alt in quote['alternatives']:
                realized = self._realize_offer(stop_action, alt, cpo_agent, price_already_considered)
                if realized is None:
                    continue

                delay_s = max(0.0, float(alt[2]) - original_start)
                # The detour is constant across windows at one station, so it only matters when
                # several stations are quoted.
                total = (realized['energy_cost'] + realized['reservation_price'] + value_of_time * (float(alt[3]) + delay_s + stop_action.stop.total_detour_time))
                if not np.isfinite(total):
                    continue

                if best is None or total < best['total']:
                    best = {
                        'total': total,
                        'cpo': cpo_agent,
                        'realized': realized['action'],
                        'start_time_diff': float(alt[2]) - original_start,
                        'selected': (float(alt[0]), float(alt[1]), float(alt[2]), float(alt[3]),
                                     float(alt[5]), float(alt[6]), float(alt[7]), soc_start),
                    }

        return best

    def _reservation_price_absolute(self, cpo_agent, charger_type_int, energy_kwh, duration_s, raw_price) -> float:
        """Absolute [EUR] price of one reserved slot, from the CPO's raw reservation price.

        reservation_price[c] is published in whatever unit its CPReservationPriceLogic implies -- a
        flat fee, EUR/min, EUR/kWh or EUR/kW -- so it can be neither compared across alternatives nor
        added to an energy cost until it is resolved against the slot it applies to.
        """
        if raw_price is None or energy_kwh <= 0.0 or duration_s <= 0.0:
            return 0.0
        price = float(raw_price)
        if price <= 0.0:
            return 0.0

        reservation_price = getattr(cpo_agent, 'reservation_price', None)
        if reservation_price is None:
            return 0.0
        logic = reservation_price[3][charger_type_int]

        if logic == CPReservationPriceLogic.per_use:        # [EUR] flat per reservation
            return price
        if logic == CPReservationPriceLogic.per_time:       # [EUR/min]
            return price * duration_s / 60.0
        if logic == CPReservationPriceLogic.per_energy:     # [EUR/kWh]
            return price * energy_kwh
        if logic == CPReservationPriceLogic.per_power:      # [EUR/kW], on the average power drawn
            # TODO: Maybe reference to the maximum power used
            return price * energy_kwh * 3600.0 / duration_s
        return 0.0

    def _book_unreserved(self, charging_station, planning_start_hos, planning_start_time=None):
        """Record `charging_station` as an ad-hoc, unreserved arrival, and return the state to
        carry on tour planning from (None if planning should stop here).

        This is what every failed CPO negotiation falls back to. Those paths used to `continue` to the next entry of `passed_charging_stations` instead, which is only meaningful if that list holds *alternative* candidates for one stop -- and what it holds depends on the planner: bet_planning_heuristic, bet_planning_farthest_reachable ranked alternatives for the next stop (see their own returns: `ranked_stops`, and `reversed(stops)` farthest-first). For these, `continue` really did mean "try the next-best station", and this fallback instead settles for the best one unreserved rather than shopping on for a reservable alternative.
        """
        self.agent.charging_stops_route.append(
            self._make_stop_entry(charging_station, duration=charging_station.stop_duration,
                                  charger_type=charging_station.charger_type.value)
        )
        if self.agent.charge_stop_planning_tour != ChargeStopPlanning.full_tour_planning:
            return None
        return self._advance_past_stop(charging_station, start_time=None, duration=None,
                                       base_hos=planning_start_hos, base_time=planning_start_time)

    def _make_stop_entry(self, charging_station, start_time=-1.0, duration=-1.0, cp_id=-1, charger_type=None):
        """Return a StopAction derived from charging_station with reservation fields overwritten."""
        return replace(
            charging_station,
            stop_start_time=float(start_time),
            stop_duration=float(duration),
            charger_id=int(cp_id),
            charger_type=ChargerType(int(charger_type)) if charger_type is not None else ChargerType.none,
        )

    def _reservation_base_time(self, base_time=None) -> float:
        """Clock the ETA of a stop being booked is measured from.
        The preceding stop's departure time when there is one, so the window lands where the truck
        genuinely arrives. Otherwise the truck's own clock, which for a tour that has not started
        yet is its start_time rather than the current tick."""
        if base_time is not None:
            return float(base_time)
        if self.agent.activity == BETActivity.waiting_for_start:
            return float(self.agent.start_time)
        return float(self.agent.time_of_day)

    def _advance_past_stop(self, charging_station, start_time=None, duration=None, base_hos=None, base_time=None) -> Tuple[list, float, HOSState, float]:
        """State to resume tour planning from, once this stop is done:
        (route_state, soc, hos_state, departure_time).

        Under full_tour_planning the caller re-plans the rest of the tour from here, so this has
        to be the truck's whole state after the stop, not just where it is. It previously
        returned only the departure time, assigned into planning_start_route_state - which
        get_reachable_station indexes as route_state[0], so full_tour_planning reservations
        raised TypeError as soon as they reached this path.

          route_state      the station's route-exit node, i.e. where the truck rejoins the
                           mainline, in the [seg_idx, _, _, _, fraction_along_segment] form
                           get_reachable_station expects (same construction as
                           BETPlanningBase._stop_has_reachable_followup)
          soc              arrival SOC + what was recharged - the detour leg back out
          hos_state        clocks advanced to the station, reset by whatever break was taken
                           there, then advanced by the detour back out. Without this the
                           continuation still believes it owes a break it has just taken.
          departure_time   when the truck is back on the mainline, so the continuation's stop
                           times are measured from then rather than from the truck's now.
        """
        base_hos = base_hos if base_hos is not None else self.agent.hos_state
        stop = charging_station.stop
        if start_time is not None:
            eta = start_time
        else:
            # Same anchoring as request_reservation: an unreserved stop mid-tour is still
            # reached after the previous one, so measuring it from the truck's current clock
            # understates this stop's departure time and every booking the continuation makes
            # from it.
            eta = self._reservation_base_time(base_time) + charging_station.stop.time_to_station
        
        if duration is not None:
            pausing_goal = duration
        else:
            if charging_station.break_type == BreakType.full_rest:
                pausing_goal = self.agent.pausing_regulation.rest_time_full
            elif charging_station.break_type == BreakType.onroute_split_first:
                pausing_goal = self.agent.pausing_regulation.pausing_time_split_first
            elif charging_station.break_type == BreakType.onroute_split_second:
                pausing_goal = self.agent.pausing_regulation.pausing_time_split_second
            elif charging_station.break_type == BreakType.no_break:
                # No break is taken here, so there is no regulatory pausing time to advance the
                # clock by -- only the charge itself, which the planner already sized as the stop's
                # duration. Charging the continuation a full pausing_time_full instead put every
                # following stop of the tour up to 45 min too late.
                pausing_goal = max(0.0, charging_station.stop_duration)
            else:
                pausing_goal = self.agent.pausing_regulation.pausing_time_full
            # Additional time for reservation case:
            if self.enabled:
                pausing_goal += self.agent.reservation_start_buffer + self.agent.reservation_duration_buffer
            
        if charging_station.soc_delta_recharged > 0.0:
            soc_after = charging_station.soc_goal_charging + stop.delta_soc_detour_back
        else:
            soc_after = stop.soc_at_station + stop.delta_soc_detour_back

        # HOS after the stop: in to the station, break applied, back out. Same projection as
        # BETPlanningBase._stop_has_reachable_followup, so the two cannot drift.
        hos_after = copy.copy(base_hos)
        hos_after.time_driving += stop.time_to_station
        hos_after.time_driving_total += stop.time_to_station
        hos_after.reset_after_break(charging_station.break_type)
        hos_after.time_driving += stop.detour_time_back
        hos_after.time_driving_total += stop.detour_time_back

        fraction = self.agent.bet_behavior.charging_planning_system._segment_fraction_for_station(
            stop.seg_idx, stop.station_id)
        route_state_after = [stop.seg_idx, 0.0, 0.0, 0.0, fraction]

        return route_state_after, soc_after, hos_after, eta + pausing_goal + stop.detour_time_back


    ## Parking reservation

    def _request_parking_reservation(self, charging_station, base_time=None):
        """Book a parking spot for a rest-only stop.

        Returns (confirmed, start_time, duration, spot_id). The lot answers with windows of
        exactly the planned pause and the stop is booked as planned.

        base_time is the preceding stop's departure time, for the same reason as in
        request_reservation -- see there."""
        station_id = charging_station.stop.station_id
        failed = (False, -1.0, -1.0, -1)

        parking_controller, host_agent = self._resolve_parking_controller(station_id)
        if parking_controller is None:
            # Agent exists but has no reservation system -> treat as unreservable. A virtual
            # corridor station (utils.virtual_corridor) has no agent at all and is never executed,
            # so it takes the same path without the warning.
            if not is_virtual_station_id(station_id) and station_id not in self._no_reservation_parking_warned:
                self._no_reservation_parking_warned.add(station_id)
                if type(host_agent).__name__ == 'CPO':
                    print(f"CPO {station_id} does not support parking lot reservations, falling back to ad-hoc parking for BETs requesting a reservation there.")
                else:
                    print(f"Parking lot {station_id} does not support reservations, falling back to ad-hoc parking for BETs requesting a reservation there.")
            return failed

        eta = (self._reservation_base_time(base_time) + charging_station.stop.time_to_station
               + self.agent.reservation_start_buffer)
        pausing_goal = self._planned_pause(charging_station.break_type)

        # How far after the ETA a window may still start: the ad-hoc parking queueing tolerance.
        forward_bound = getattr(self.agent, 'waiting_duration_max_parking', 0.0)
        # No tour-start flexibility here: a parking window never shifts the departure
        # (_shift_tour_start runs for charging reservations only), so advertising it would only
        # book windows the truck then has to wait for.
        start_time_flexibility = [0.0, forward_bound]

        request = self.model.parkingreservationrequestmessage(
            sender=self.agent.unique_id,
            recipient=station_id,
            time_start=eta,
            duration_min=pausing_goal,
            start_time_flexibility=start_time_flexibility,
            max_candidates=getattr(self.agent, 'max_reservable_candidates', 6),
        )

        response = parking_controller.manage_reservation(request)
        if response is None:
            return failed

        if not response.alternatives:
            return failed
        # alternatives: [spot_id, start_time, duration, available_window], pick earliest finish
        alt = min(response.alternatives, key=lambda a: a[1] + a[2])
        spot_id, start_time, duration = int(alt[0]), float(alt[1]), float(alt[2])

        confirmation = self.model.parkingreservationconfirmationmessage(
            sender=self.agent.unique_id,
            recipient=station_id,
            confirmed=True,
            spot_id=spot_id,
            start_time=start_time,
            duration=duration,
        )
        if parking_controller.manage_reservation(confirmation):
            return True, start_time, duration, spot_id
        return failed

    def _planned_pause(self, break_type) -> float:
        """Regulation pause [s] a rest-only stop of this break type is planned to last."""
        if break_type == BreakType.full_rest:
            return self.agent.pausing_regulation.rest_time_full
        if break_type == BreakType.onroute_split_first:
            return self.agent.pausing_regulation.pausing_time_split_first
        if break_type == BreakType.onroute_split_second:
            return self.agent.pausing_regulation.pausing_time_split_second
        return self.agent.pausing_regulation.pausing_time_full

    def _resolve_parking_controller(self, station_id):
        """Return (parking_reservation_controller, host_agent) for the given station_id.

        Checks standalone PARKING agents first, then CPO agents that also manage parking.
        Returns (None, None) if no agent or no reservation controller is found.
        """
        parking_by_id = getattr(self.model, 'parking_by_id', None)
        if parking_by_id:
            agent = parking_by_id.get(station_id)
            if agent is not None:
                return getattr(agent, 'parking_reservation_controller', None), agent

        cpo_by_id = getattr(self.model, 'cpo_by_id', None)
        if cpo_by_id:
            agent = cpo_by_id.get(station_id)
            if agent is not None:
                return getattr(agent, 'parking_reservation_controller', None), agent

        return None, None

    def cancel_parking_reservation(self, station_id, spot_id, start_time, duration):
        """Cancel a previously confirmed parking reservation."""
        parking_controller, _ = self._resolve_parking_controller(station_id)
        if parking_controller is None:
            return False
        cancellation = self.model.parkingreservationcancellationmessage(
            sender=self.agent.unique_id,
            recipient=station_id,
            spot_id=spot_id,
            start_time=start_time,
            duration=duration,
        )
        parking_controller.manage_reservation(cancellation)
        self.agent.planned_charging_stop.cp_id = -1
        return True


    ## CPO charging reservation (unchanged from BETReservationControllerBasic)

    def request_reservation(self, cpo_agent, aimed_station, base_time=None):
        """Send a charging reservation request to the CPO and return (request_msg, response_msg).

        base_time is when the truck is actually on the road heading for this stop: the departure
        time _advance_past_stop returns for the preceding stop, or None for the first stop of the
        pass, where the truck's own clock is that moment.
        It has to be threaded in because stop.time_to_station is measured from
        planning_start_route_state - where the truck rejoins the mainline after the previous
        stop - so pairing it with the truck's current time books stop k as though everything
        before stop k-1's departure took no time at all.
        """
        station_id = aimed_station.stop.station_id
        type_of_stop = aimed_station.stop_type
        time_to_cpo = aimed_station.stop.time_to_station
        soc_at_cpo = aimed_station.stop.soc_at_station
        type_of_break = aimed_station.break_type

        eta = self._reservation_base_time(base_time) + time_to_cpo + self.agent.reservation_start_buffer  # [sec]

        charger_type_list_possible = []
        if type_of_break != BreakType.full_rest:
            if not self.agent.allow_low_power_chargers:
                charger_type_list_possible = [ChargerType.ccs, ChargerType.mcs]
            else:
                charger_type_list_possible = [ChargerType.ccs, ChargerType.mcs, ChargerType.lpc]
            if type_of_break == BreakType.onroute_split_first:
                pausing_goal = self.agent.pausing_regulation.pausing_time_split_first
            elif type_of_break == BreakType.onroute_split_second:
                pausing_goal = self.agent.pausing_regulation.pausing_time_split_second
            elif type_of_break == BreakType.no_break:
                pausing_goal = 0.0
            else:
                pausing_goal = self.agent.pausing_regulation.pausing_time_full
        else:
            if not self.agent.allow_hpc_overnight_chargers_bet:
                charger_type_list_possible = [ChargerType.ccs, ChargerType.lpc]
            else:
                charger_type_list_possible = [ChargerType.ccs, ChargerType.mcs, ChargerType.lpc]
            pausing_goal = self.agent.pausing_regulation.rest_time_full

        reservation_duration_min_list = []
        reservation_energy_list = []
        charging_avg_power_kw_list = []
        reservation_power_max_list = []
        start_time_flexibility_list = []

        planned_soc_goal = getattr(aimed_station, 'soc_goal_charging', None)

        for charger_type in charger_type_list_possible:
            reservation_power_max = self.bet_planning_utils.calculate_break_power_max(charger_type, station_id=station_id)

            reservation_duration_min, charging_duration_total, charging_avg_power_w, energy_cum_wh, delta_soc_charging_event = (
                self.bet_planning_utils.calculate_break_duration_power(reservation_power_max, charger_type, pausing_goal, soc_at_cpo,
                                                                       soc_target=planned_soc_goal, break_type=type_of_break)
            )

            # How far after the ETA a window may still start: the ad-hoc queueing tolerance.
            forward_bound = self.agent.waiting_duration_max[charger_type.value]
            # The tour-start flexibility widens the range only where the start can really move
            # (first stop, before departure), _start_flexibility is [0, 0] otherwise.
            flexibility_earlier, flexibility_later = self._start_flexibility()
            start_time_flexibility = [
                flexibility_earlier,
                # Indexed by charger type, not by position in charger_type_list_possible: that list is
                # [ccs, lpc] for an overnight rest without MCS, so position 1 used to read MCS's limit.
                flexibility_later + forward_bound,
            ]  # [sec]

            reservation_duration_min_list.append(reservation_duration_min)
            reservation_energy_list.append(energy_cum_wh / 1000.0)                # Wh -> kWh
            charging_avg_power_kw_list.append(charging_avg_power_w * 3.6)         # Wh/s -> kW
            reservation_power_max_list.append(reservation_power_max)
            start_time_flexibility_list.append(start_time_flexibility)

        reservation_request_message = self.model.reservationrequestmessage(
            sender=self.agent.unique_id,
            recipient=station_id,
            type_of_stop=type_of_stop.value,
            break_type=type_of_break.value,
            battery_energy=self.agent.vehicle_class.battery_energy_netto,
            time_start=eta,
            soc_start=soc_at_cpo,
            charger_type=[ct.value for ct in charger_type_list_possible],
            duration_min=reservation_duration_min_list,
            energy_reserved=reservation_energy_list,
            power_avg=charging_avg_power_kw_list,
            power_max=reservation_power_max_list,
            start_time_flexibility=start_time_flexibility_list,
            additional_info=[self.agent.max_reservable_candidates, self.agent.max_free_blocks_to_check_per_cp],
        )

        cpo_request_answer = cpo_agent.reservation_controller.manage_reservation(reservation_request_message)
        return reservation_request_message, cpo_request_answer

    def make_reservation(self, cpo_agent, selected_alternative):
        """Confirm or decline a CPO charging reservation."""
        if selected_alternative is None:
            decline_message = self.model.reservationrejectionmessage(
                sender=self.agent.unique_id,
                recipient=cpo_agent.unique_id,
                confirmed=False,
                reason=None,
            )
            _ = cpo_agent.reservation_controller.manage_reservation(decline_message)
            return False
        confirmation_message = self.model.reservationconfirmationmessage(
            sender=self.agent.unique_id,
            recipient=cpo_agent.unique_id,
            confirmed=True,
            cp_id=selected_alternative[0],
            charger_type=selected_alternative[1],
            start_time=selected_alternative[2],
            soc_start=selected_alternative[7],
            duration=selected_alternative[3],
            energy_reserved=selected_alternative[4],
            power_avg=selected_alternative[5],
            power_max=selected_alternative[6],
        )
        return cpo_agent.reservation_controller.manage_reservation(confirmation_message)

    def cancel_reservation(self, station_id, cp_id, charger_type, start_time, duration):
        """Cancel a previously confirmed CPO charging reservation."""
        cpo_agent = self.model.cpo_by_id.get(station_id)
        cancellation_message = self.model.reservationcancellationmessage(
            sender=self.agent.unique_id,
            recipient=station_id,
            cp_id=cp_id,
            charger_type=charger_type,
            start_time=start_time,
            duration=duration,
        )
        _ = cpo_agent.reservation_controller.manage_reservation(cancellation_message)
        self.agent.planned_charging_stop.cp_id = -1
        return True


class BETReservationControllerCostAware(BETReservationController):
    """bet_booking_logic 'reservation_cost_aware': reserves a charging stop only where that is
    cheaper than queueing for it (see BETReservationController)."""
    name = 'reservation_cost_aware'

    def __init__(self, agent):
        super().__init__(agent, cost_aware_reservation=True)
