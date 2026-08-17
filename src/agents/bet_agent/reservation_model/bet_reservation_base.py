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
        self.pending_generator = None

    @abstractmethod
    def manage_reservation(self, planning_start_route_state=None, planning_start_soc=None, planning_time_horizon=None, battery_energy=None):
        """Manage the reservation process for the next charging stop."""
        raise NotImplementedError(f"{type(self).__name__} must implement manage_reservation")