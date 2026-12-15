"""Parking spot reservations, on the same footing as charge point reservations.

One slot grid per spot (see SlotSchedule for the free-time machinery shared with the charge
point schedule). The protocol is the one of the charge points: the BET names a duration and
gets back windows of exactly that length (check_availability).

A parking reservation carries no power and no energy -- the only thing booked is the spot for an
interval.
"""
import numpy as np
import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from agents.cpo_agent.scheduling_model.slot_schedule import SlotSchedule, schedule_n_split
from utils.registry import Pluggable, Registry


class ParkingReservationController(Pluggable, SlotSchedule):
    # Parking reservation controllers, selected with the config keys parking_booking_logic
    # (PARKING agents) and parking_lot_booking_logic (CPO-hosted parking). This class is the
    # base of them and itself 'reservation_time'; a subclass with a `name` in a file of this
    # folder is selectable under that name (see utils/registry.py). 'no_reservation' is not a
    # controller: the lot then has none.
    registry = Registry('parking_booking_logic', 'agents/parking_agent/scheduling_model')
    name = 'reservation_time'

    @classmethod
    def for_lot(cls, lot):
        """Build this controller for a lot (PARKING agent or the parking side of a CPO). Same slot
        width as the charge point schedule: a CPO indexes both schedules with one time_idx."""
        split_duration = lot.time_split_reservation_schedule  # [s]
        return cls(
            agent=lot,
            n_spots=lot.n_parking_spots,
            n_split=schedule_n_split(lot.config, split_duration),
            split_duration=split_duration,
            start_time=lot.time_of_day,
            spot_ids=np.arange(lot.n_parking_spots, dtype=int),
        )

    def __init__(self, agent, n_spots, n_split, split_duration, start_time, spot_ids):
        self.agent = agent
        self.model = agent.model
        self.n_spots = int(n_spots)
        self.n_split = int(n_split)

        self.schedule_dtype = [
            ('split_step', 'i4'),
            ('time', 'f8'),
            ('spot_id', 'i2'),
            ('reserved', 'i1'),
            ('vehicle_id', 'i4'),
        ]

        self.reservation_schedule = np.zeros(
            (self.n_spots, int(math.ceil(n_split))),
            dtype=self.schedule_dtype
        )

        for spot in range(self.n_spots):
            self.reservation_schedule[spot, :]['spot_id'] = spot_ids[spot]
            self.reservation_schedule[spot, :]['split_step'] = np.arange(self.n_split)
            self.reservation_schedule[spot, :]['time'] = (
                start_time + np.arange(self.n_split).astype(float) * split_duration
            )

        self.reservation_schedule['vehicle_id'][:] = -1
        self._init_slot_schedule(self.n_spots, split_duration, start_time)

    # --- message protocol ---------------------------------------------------------------
    def manage_reservation(self, reservation_message):
        """Process an incoming parking reservation message and return the appropriate response."""
        if isinstance(reservation_message, self.model.parkingreservationrequestmessage):
            duration_discretized = math.ceil(reservation_message.duration_min / self.split_duration)
            alternatives = self.check_availability(
                time_start=reservation_message.time_start,
                duration_discretized=duration_discretized,
                start_time_flexibility=reservation_message.start_time_flexibility,
                max_candidates=reservation_message.max_candidates if reservation_message.max_candidates is not None else 6
            )
            if alternatives is None:
                return None
            return self.model.parkingreservationresponsemessage(
                sender=reservation_message.recipient,
                recipient=reservation_message.sender,
                confirmed=True,
                alternatives=alternatives
            )

        elif isinstance(reservation_message, self.model.parkingreservationconfirmationmessage) and reservation_message.confirmed:
            spot_id = int(reservation_message.spot_id)
            requested_start_index = self.slot_index_ceil(reservation_message.start_time)
            duration_discretized = self.n_slots_ceil(reservation_message.duration)
            vehicle_id = int(reservation_message.sender)
            return self.reserve(spot_id, requested_start_index, duration_discretized, vehicle_id)

        elif isinstance(reservation_message, self.model.parkingreservationcancellationmessage):
            spot_id = int(reservation_message.spot_id)
            requested_start_index = self.slot_index_ceil(reservation_message.start_time)
            duration_discretized = self.n_slots_ceil(reservation_message.duration)
            vehicle_id = int(reservation_message.sender)
            return self.cancel_reservation(spot_id, requested_start_index, duration_discretized, vehicle_id)

    def check_availability(self, time_start, duration_discretized, start_time_flexibility, max_candidates=6):
        """Find available parking spot time windows around the requested start time ."""
        alternative_windows = []

        for spot_id in range(self.n_spots):
            reserved = self.reservation_schedule[spot_id]['reserved'][:self.n_split]
            time_array = self.reservation_schedule[spot_id]['time'][:self.n_split]

            if len(reserved) < duration_discretized:
                continue

            after_blocks = self.find_free_blocks(
                reserved,
                duration_discretized,
                time_array=time_array,
                time_start=time_start,
                time_start_flex=start_time_flexibility[1],
                max_blocks=3
            )

            if start_time_flexibility[0] != 0.0:
                before_blocks = self.find_free_blocks(
                    reserved,
                    duration_discretized,
                    time_array=time_array,
                    time_start=time_start,
                    time_start_flex=start_time_flexibility[0],
                    max_blocks=3
                )
                candidate_indices = np.concatenate([after_blocks, before_blocks])
            else:
                candidate_indices = after_blocks

            for abs_idx in candidate_indices:
                max_blocks = self.get_max_block_length(reserved, abs_idx)
                available_time_window = max_blocks * self.split_duration
                alt_start_time = float(time_array[abs_idx])
                alternative_windows.append([
                    int(spot_id),
                    float(alt_start_time),
                    float(duration_discretized * self.split_duration),
                    float(available_time_window)
                ])

        if not alternative_windows:
            return None

        alternative_windows.sort(key=lambda alt: abs(alt[1] - time_start))
        return alternative_windows[:max_candidates]

    # --- bookings -------------------------------------------------------------------------
    def is_available(self, spot_id, start_time_idx, duration_discretized):
        """Check if a parking spot is free for the given time window."""
        if start_time_idx < 0 or start_time_idx + duration_discretized > self.n_split_actual:
            return False
        return not np.any(self.reserved_flags[spot_id, start_time_idx:start_time_idx + duration_discretized])

    def reserve(self, spot_id, start_time_idx, duration_discretized, vehicle_id):
        """Reserve a parking spot for a given time window, if it is free for all of it."""
        if duration_discretized <= 0 or not self.is_available(spot_id, start_time_idx, duration_discretized):
            return False
        schedule = self.reservation_schedule[spot_id, start_time_idx:start_time_idx + duration_discretized]
        schedule['vehicle_id'] = vehicle_id
        self._set_reserved(spot_id, start_time_idx, duration_discretized, 1)
        return True

    def cancel_reservation(self, spot_id, start_time_idx, duration_discretized, vehicle_id):
        """Cancel a parking spot reservation."""
        schedule = self.reservation_schedule[spot_id, start_time_idx:start_time_idx + duration_discretized]
        if np.any((schedule['vehicle_id'] == vehicle_id) & (schedule['reserved'] == 1)):
            schedule['vehicle_id'] = -1
            self._set_reserved(spot_id, start_time_idx, duration_discretized, 0)
            return True
        return False

    def holder_at(self, spot_id, time_abs) -> int:
        """Vehicle holding `spot_id` at `time_abs` by reservation, or -1."""
        idx = self.slot_index(time_abs)
        if idx >= self.n_split_actual or not self.reserved_flags[spot_id, idx]:
            return -1
        return int(self.reservation_schedule[spot_id, idx]['vehicle_id'])

