from collections import deque
import math
import sys
import os

from mesa.agent import Agent

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import _parse_value
from agents.parking_agent import parking_lot_logic
from agents.parking_agent.parking_config import ParkingConfig


class PARKING(Agent):
    """A standalone parking lot. Spot assignment, the waiting-time estimate and the reservation
    schedule are the same as for a CPO's own parking spots and live in parking_lot_logic."""

    def __init__(self, model, config, parking_config: ParkingConfig, position, n_parking_spots, time_of_day):
        super().__init__(model)

        # Fleet-wide settings: parsed and unit-converted once per run in ParkingConfig
        # (parking_config.py). The raw dict stays on the agent for parking_lot_logic and the
        # reservation controller, which read their own keys.
        cfg = parking_config
        self.cfg = cfg
        self.config = config
        self.dt = cfg.dt
        self.position = tuple(_parse_value(position))
        if cfg.override_n_parking_spots:
            n_parking_spots = cfg.n_parking_spots
        self.n_parking_spots = math.ceil(n_parking_spots * cfg.parking_expansion_factor)

        # None = free, bet_unique_id = occupied
        self.parking_spots = [None] * self.n_parking_spots
        self.parking_spots_available = self.n_parking_spots
        self.n_queueing_parking = 0
        self.n_parking = 0
        self.queue_spots_parking = deque()
        self.time_of_day = time_of_day
        self.start_time = cfg.start_time

        self.waiting_time_approx_flag = cfg.waiting_time_approximation
        self.pausing_time_full_approximation = cfg.pausing_time_full_approximation  # [s]
        self.cpo_informed_stops = cfg.informed_stops
        self.waiting_time_approx_parking = 0.0

        self.parking_booking_logic = cfg.booking_logic
        self.time_split_reservation_schedule = cfg.time_split_reservation_schedule  # [s]
        parking_lot_logic.init_reservation_controller(self, self.parking_booking_logic)

    def step(self) -> None:
        """Advance the PARKING agent by one simulation timestep."""
        parking_lot_logic.step(self)

        if self.waiting_time_approx_flag:
            self.update_waiting_queue_parking()

        self.time_of_day += self.dt

    def update_waiting_queue_parking(self) -> None:
        """Time-aware waiting-time estimate for the parking queue (parking_lot_logic)."""
        parking_lot_logic.update_waiting_queue_parking(self)

    def assign_spots(self) -> None:
        """Serve the parking queue, respecting the reservation schedule (parking_lot_logic)."""
        parking_lot_logic.assign_spots(self)

    def assign_reserved_spots(self, time_idx) -> None:
        """Assign BETs from the reserved queue to their reserved spots."""
        parking_lot_logic.assign_reserved_spots(self, time_idx)

    def reset_spot_reservation(self, time_idx) -> None:
        """No eviction, by design -- see CPO.reset_spot_reservation."""
        pass
