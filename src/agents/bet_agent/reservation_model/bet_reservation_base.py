import numpy as np
import os
import sys
from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.planning_model.bet_planning_utils import BETPlanningUtils

class BETReservationBase(ABC):
    """Base class for BET reservation controllers. Subclasses must implement manage_reservation."""
    def __init__(self, agent):
        self.model = agent.model
        self.agent = agent
        self.bet_planning_utils = BETPlanningUtils(agent)
        self._pending_generator = None

    @abstractmethod
    def manage_reservation(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None):
        """Manage the reservation process for the next charging stop."""
        raise NotImplementedError(f"{type(self).__name__} must implement manage_reservation")

    # def reservation_planning(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None):
    #     if self.agent.bet_charging_planning_during_disposition and self.agent.activity == BETActivity.waiting_for_start:
    #         if self.agent.hos_state.time_driving_total > 0.0:   # If the BET already drove some distance today, it can't have negative flexibility
    #             self.agent.start_time_flexibility[0] = 0.0
    #     elif self.agent.activity == BETActivity.driving:
    #         self.agent.start_time_flexibility[0] = 0.0
    #     else:
    #         return

    #     self.agent.bet_behavior.reservation_system.manage_reservation(
    #         planning_start_route_state=planning_start_route_state if planning_start_route_state is not None else self.agent.route_state,
    #         planning_start_soc=planning_start_soc if planning_start_soc is not None else self.agent.soc,
    #         planning_time_horizon=planning_time_horizon if planning_time_horizon is not None else self.agent.planning_time_horizon,
    #         battery_energy=battery_energy if battery_energy is not None else self.agent.vehicle_class.battery_energy_netto
    #     )