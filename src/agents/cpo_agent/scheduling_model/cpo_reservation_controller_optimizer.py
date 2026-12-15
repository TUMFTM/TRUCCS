import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from agents.cpo_agent.scheduling_model.cpo_reservation_base import CPOReservationController


class ReservationControllerOptimized(CPOReservationController):
    """Stub for a batch-scheduling CPO reservation controller.
    To implement it, fill in manage_reservation and process_batch_if_ready.
    """
    name = 'reservation_optimized'
    schedules_in_batches = True

    def __init__(self, agent, **schedule_kwargs):
        """Set up the reservation schedule and read the collection window.

        Args:
            agent: The CPO agent this controller belongs to.
            **schedule_kwargs: Schedule arguments passed on to CPOReservationController.
        """
        super().__init__(agent, **schedule_kwargs)
        self.time_collect_reservations = float(agent.config.get('time_collect_reservations', 5.0)) * 60.0  # [s]

    def manage_reservation(self, reservation_message):
        """Store an incoming request for the next batch and answer it as not yet confirmed."""
        raise NotImplementedError(
            "cpo_booking_logic 'reservation_optimized' is a stub: implement manage_reservation in "
            "ReservationControllerOptimized.")

    def process_batch_if_ready(self, current_time: float) -> None:
        """Schedule and answer the collected requests once the collection window has passed."""
        raise NotImplementedError(
            "cpo_booking_logic 'reservation_optimized' is a stub: implement process_batch_if_ready "
            "in ReservationControllerOptimized.")
