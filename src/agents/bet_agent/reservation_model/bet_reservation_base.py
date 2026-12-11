"""BET-side reservation contract and the controller used when reservations are off.

`BETReservationBase` names everything the rest of the truck relies on from its reservation
controller: the behavior model, the plan supervisor, the planners, the CPO/parking queue
hand-over and the logger all go through these members and nothing else. A new controller
(a different booking protocol, say) implements the abstract methods; the cancel helpers are
shared because releasing a confirmed slot works the same whatever protocol booked it.

`NoReservationController` is the controller of a truck that never books anything. It lets every
call site talk to *a* controller instead of testing for `None` first; its `enabled` flag is what
code tests when the mere presence of reservations changes planning semantics (buffers added to
stop durations, reservation prices in the ranking, how an arrival with a booked plug is handled).
"""
import os
import sys
from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.planning_model.bet_planning_utils import BETPlanningUtils
from utils.enums import ReservationPricing, StopType
from utils.registry import Pluggable, Registry


class BETReservationBase(Pluggable, ABC):
    # Reservation controllers of the truck, selected with the config key bet_booking_logic. A
    # subclass with a `name` in a file of this folder is selectable under that name (see
    # utils/registry.py).
    registry = Registry('bet_booking_logic', 'agents/bet_agent/reservation_model')

    # False only for NoReservationController. Test this where reservations change what a plan
    # means; call the methods below unconditionally where you merely need the controller to act.
    enabled: bool = True

    def __init__(self, agent):
        self.model = agent.model
        self.agent = agent
        self.bet_planning_utils = BETPlanningUtils(agent)
        # Negotiation generator suspended while batch-scheduling CPOs owe an answer; None otherwise.
        # The plan supervisor must not commit or fall back while this is set.
        self.pending_generator = None
        # Whether this controller weighs reserving against queueing per stop (see
        # BETReservationController). Planners do not read it; they receive `pricing`.
        self.cost_aware_reservation = False

    @property
    def pricing(self) -> ReservationPricing:
        """How a planner must price the wait at charging stops for a plan this controller will act
        on. Passed to calc_charging_stops by every caller that plans on the controller's behalf;
        callers that plan an ad-hoc continuation pass ReservationPricing.none themselves."""
        if not self.enabled:
            return ReservationPricing.none
        return ReservationPricing.cost_aware if self.cost_aware_reservation else ReservationPricing.always

    # --- producing the plan ----------------------------------------------------------------------
    @abstractmethod
    def manage_reservation(self, planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy,
                           cached_charging_stops=None) -> None:
        """Produce `agent.charging_stops_route` for the remaining tour, booking slots as this
        controller sees fit. May leave `pending_generator` set when a batch CPO is still computing.
        `cached_charging_stops` is a stop list the caller already solved with identical inputs; a
        controller that re-solves anyway ignores it."""

    # --- offers made to a truck standing in a queue ------------------------------------------------
    @abstractmethod
    def queue_window_worth_pricing(self, available_s) -> bool:
        """Whether a free window of this length at the queued station is worth evaluating at all."""

    @abstractmethod
    def consider_queue_window(self, cpo_agent, cp_idx, charger_type_val, available_s, wait_for_full_s) -> bool:
        """Offered a charge point for `available_s` instead of waiting `wait_for_full_s` for the
        planned stop: take it (True, the stop is re-sized and booked) or keep queueing."""

    @abstractmethod
    def consider_parking_queue_window(self, lot, spot_idx, available_s, wait_for_full_s) -> bool:
        """Parking-spot counterpart of consider_queue_window."""

    # --- releasing a confirmed slot (station protocol) ------------------------------------------------
    @abstractmethod
    def cancel_reservation(self, station_id, cp_id, charger_type, start_time, duration):
        """Release a confirmed charge-point reservation at the CPO."""

    @abstractmethod
    def cancel_parking_reservation(self, station_id, spot_id, start_time, duration):
        """Release a confirmed parking-spot reservation at the lot."""

    # --- releasing slots the truck's plan holds (shared) ---------------------------------------------
    def cancel_stop_reservation(self, stop_type, station_id, cp_id, charger_type, stop_start_time, stop_duration) -> None:
        """Cancel one confirmed reservation, routing to the CPO charging or parking-lot reservation
        system depending on stop_type, mirroring the routing done on arrival
        (register_reserved_cp / register_reserved_parking_lot in the behavior model).

        Shared by cancel_planned_reservation (the stop the agent is currently heading for) and
        cancel_pending_route_reservations (the stops still queued behind it), so both release a
        slot the same way.
        """
        if cp_id == -1:
            # No reservation was actually confirmed for this stop (e.g. reservation_requested was False, or parking_lot_reservation is disabled), so there is nothing to cancel.
            return
        if stop_type in (StopType.charging_only, StopType.charging_and_resting):
            self.cancel_reservation(station_id, cp_id, charger_type, stop_start_time, stop_duration)
        elif stop_type == StopType.rest_only:
            self.cancel_parking_reservation(station_id, cp_id, stop_start_time, stop_duration)

    def cancel_planned_reservation(self) -> None:
        """Cancel whatever reservation backs the agent's current planned_charging_stop."""
        pcs = self.agent.planned_charging_stop
        self.cancel_stop_reservation(pcs.stop_type, pcs.station_id, pcs.cp_id, pcs.charger_type, pcs.stop_start_time, pcs.stop_duration)

    def cancel_pending_route_reservations(self) -> None:
        """Release the reservations of the stops still queued in the agent's charging_stops_route.

        Under full_tour_planning one reservation pass books the whole tour, so charging_stops_route
        can hold several stops whose slots are already confirmed at their CPO/parking lot. Every
        path that abandons such a plan (a replan that picks a different station, the agent going
        stuck or reaching its destination, a new reservation pass overwriting the list) simply
        cleared the list, which dropped those stops without telling anyone: the CPO kept the slot
        blocked for its full window, no truck ever arrived, and nothing on the CPO/parking side
        expires a no-show. That lost real charging capacity for other agents and inflated
        reservation utilization. Call this before discarding the list so the slots come back.

        Only entries a CPO actually confirmed (charger_id != -1) are cancelled -- unreserved ad-hoc
        entries and ranked no-reservation alternatives cost nothing to drop.
        """
        if not self.agent.charging_stops_route:
            return
        # cancel_reservation/cancel_parking_reservation reset planned_charging_stop.cp_id as part of
        # cancelling, since the planned stop is what they are normally called for. The queued stops
        # are not the planned stop, and the planned one may still hold a live reservation the agent
        # is driving to, so keep its cp_id out of this.
        planned_cp_id = self.agent.planned_charging_stop.cp_id
        for stop_action in self.agent.charging_stops_route:
            self.cancel_stop_reservation(stop_action.stop_type, stop_action.stop.station_id, stop_action.charger_id,
                                         stop_action.charger_type, stop_action.stop_start_time, stop_action.stop_duration)
        self.agent.planned_charging_stop.cp_id = planned_cp_id


class NoReservationController(BETReservationBase):
    """The reservation controller of a truck that does not reserve (bet_booking_logic 'no_reservation').

    Planning is just the planning strategy's solve; every offer is declined and there is never a
    slot to release (no stop of such a truck carries a cp_id other than -1, so the inherited cancel
    helpers return before reaching the station protocol).
    """
    name = 'no_reservation'
    enabled = False

    def manage_reservation(self, planning_start_route_state, planning_start_soc, planning_time_horizon, battery_energy,
                           cached_charging_stops=None) -> None:
        if cached_charging_stops is not None:
            self.agent.charging_stops_route = cached_charging_stops
            return
        self.agent.charging_stops_route = self.agent.bet_behavior.charging_planning_system.calc_charging_stops(
            planning_start_route_state=planning_start_route_state,
            planning_start_soc=planning_start_soc,
            planning_time_horizon=planning_time_horizon,
            battery_energy=battery_energy,
            reservation_pricing=ReservationPricing.none,
        )

    def queue_window_worth_pricing(self, available_s) -> bool:
        return False

    def consider_queue_window(self, cpo_agent, cp_idx, charger_type_val, available_s, wait_for_full_s) -> bool:
        return False

    def consider_parking_queue_window(self, lot, spot_idx, available_s, wait_for_full_s) -> bool:
        return False

    def cancel_reservation(self, station_id, cp_id, charger_type, start_time, duration):
        return None

    def cancel_parking_reservation(self, station_id, spot_id, start_time, duration):
        return None
