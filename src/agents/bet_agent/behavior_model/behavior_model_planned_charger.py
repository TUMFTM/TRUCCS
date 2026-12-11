import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agents.bet_agent.behavior_model.behavior_model_base import BehaviorModelBase
from utils.enums import BETActivityGoal, BETActivity

class BehaviorModelPlannedCharger(BehaviorModelBase):
    name = 'planned_charger'

    def _request_planned_cp(self, station_id) -> None:
        """Log into (or queue for) the charge point type the heuristic already selected during
        planning. The planning cost function (_queue_cost/_charging_price_cost in
        bet_planning_heuristic.py) already weighed this station's queueing risk and charging
        price for this specific charger type when ranking it as the best stop -- re-deriving that
        comparison here and silently substituting a different, price-acceptable charger type would
        just second-guess a decision already made, and leaves the charge actually delivered
        inconsistent with what soc_goal_charging/the break duration were planned around."""
        cpo_agent = self.model.cpo_by_id.get(station_id)
        if cpo_agent is None:
            print(f"BET agent {self.agent.unique_id}: Requested station ID {station_id} not found in model.")
            return

        preferred_cp_type = self.agent.planned_charging_stop.charger_type.value
        if cpo_agent.get_available_adhoc_cp(self.agent, preferred_cp_type) is not None:
            cpo_agent.login_adhoc_cp(bet_agent=self.agent, cp_type=preferred_cp_type)
            return

        # Not immediately available: join the queue for the planned type rather than comparing
        # against other charger types, since the wait itself was already priced into planning.
        self.agent.bet_behavior.plan_supervisor.continue_no_cp_available(cpo_agent, preferred_cp_type)

    def request_cp(self, station_id) -> None:
        """Request the on-route charge point type selected during planning."""
        self._request_planned_cp(station_id)

    def request_cp_overnight(self, station_id) -> None:
        """Request the overnight charge point type selected during planning."""
        self._request_planned_cp(station_id)

    def request_parking_lot_spot(self, parking_lot_id) -> None:
        """Occupy the parking lot the planner already selected during planning. A rest_only stop's
        queueing risk is priced in at planning time (_parking_queue_cost in
        bet_planning_heuristic.py), so -- exactly like _request_planned_cp above -- there is no
        separate waiting-time check left to redo here: join the queue directly if no spot is free
        right now, rather than rejecting a station the plan already accepted the wait for."""
        parking_agent = None
        if self.model.parking_by_id is not None:
            parking_agent = self.model.parking_by_id.get(parking_lot_id)
            if parking_agent is None and self.model.cpo_by_id is not None:
                parking_agent = self.model.cpo_by_id.get(parking_lot_id)
        elif self.model.cpo_by_id is not None:
            parking_agent = self.model.cpo_by_id.get(parking_lot_id)

        if parking_agent is None:
            print(f"BET agent {self.agent.unique_id}: Requested parking lot ID {parking_lot_id} not found in model.")
            return

        # A free spot must also be reservation-free for the planned stay (parking_lot_logic).
        spot_idx = self.model._free_parking_spot_for(parking_lot_id, self.agent)
        if spot_idx is not None:
            self.model._login_parking_lot(parking_agent=parking_agent, bet_id=self.agent.unique_id, spot_idx=spot_idx)
            self.agent.activity_goal = BETActivityGoal.parking
            return

        # Not immediately available: join the queue for this station rather than checking the
        # estimated wait, since that risk was already priced into planning.
        self.agent.bet_behavior.plan_supervisor.continue_no_parking_available(parking_agent)