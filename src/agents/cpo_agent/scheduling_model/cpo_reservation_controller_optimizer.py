import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from agents.cpo_agent.scheduling_model.cpo_reservation_base import CPOReservationController


class ReservationControllerOptimized(CPOReservationController):
    name = 'reservation_optimized'
    schedules_in_batches = True

    def __init__(self, agent):
        super().__init__(agent)
        pass
