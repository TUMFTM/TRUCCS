"""Reservation-free time on a slot grid -- the part of a reservation schedule that does not care
what is being reserved.

Both reservation schedules of a station are grids of (row, time slot) with a `reserved` flag: the
charge point schedule (CPOReservationController, rows = charge points, plus power and energy
columns) and the parking schedule (ParkingReservationController, rows = parking spots, nothing
else). Every question about free time -- when is a row next free for this long -- is the same
question on both. One implementation, so the two cannot drift.

Subclasses call `_init_slot_schedule` after building `reservation_schedule` (which must carry a
'time' column of absolute slot start times), and route every write of the `reserved` field
through `_set_reserved`, which keeps the uint8 mirror and the per-row version in step.
"""
import math

import numpy as np


def schedule_n_split(config, split_duration) -> int:
    """Number of slots of a reservation schedule with slots of split_duration [s]. Three times
    the simulated time, to hold reservations that last beyond the end of the simulation."""
    return int(math.ceil(config['simulate_number_of_days'] * 24 * 3600 / split_duration * 3.0))


class SlotSchedule:
    def _init_slot_schedule(self, n_rows, split_duration, start_time):
        self.split_duration = float(split_duration)
        self.simulation_start_time = float(start_time)
        # --- next_reservation_free_time acceleration ------------------------------------
        # That method is the single hottest leaf in a reservation run: it is called once per
        # eligible CP, per charger type, per CPO, per timestep (~17.7M times in a 60-BET day),
        # and each call took a structured-array field view plus an np.any over it -- numpy
        # dispatch overhead that dwarfed the work itself.
        #
        # `reserved_flags` is a plain uint8 mirror of reservation_schedule['reserved'], so the
        # scans below index a contiguous array instead of building a strided field view.
        # `schedule_version` counts writes per row; _set_reserved is the only writer of the
        # 'reserved' field, so a bump there is sufficient invalidation for everything cached off it.
        self.n_split_actual = int(self.reservation_schedule.shape[1])
        self.reserved_flags = np.zeros((int(n_rows), self.n_split_actual), dtype=np.uint8)
        self.schedule_version = [0] * int(n_rows)
        self.horizon_end_time = float(self.simulation_start_time
                                      + (self.n_split_actual - 1) * self.split_duration) + self.split_duration
        # Per row: (version, from_idx, next_reserved_idx) -- see _next_reserved_from.
        self._next_reserved_cache = [(-1, 0, 0)] * int(n_rows)
        # (row, block_splits) -> (version, result_time), for the rare non-free-now answer.
        self._free_window_cache = {}

    # --- indexing helpers ---------------------------------------------------------------
    def slot_index(self, time_abs) -> int:
        """Slot containing `time_abs` (floor), clamped at 0."""
        return max(0, int(math.floor((float(time_abs) - self.simulation_start_time) / self.split_duration)))

    def slot_index_ceil(self, time_abs) -> int:
        """First slot starting at or after `time_abs` -- how a booking's start is discretized."""
        return int(math.ceil((float(time_abs) - self.simulation_start_time) / self.split_duration - 1e-9))

    def n_slots_ceil(self, duration_s) -> int:
        return int(math.ceil(float(duration_s) / self.split_duration - 1e-9))

    def slot_time(self, idx) -> float:
        """Absolute start time of slot `idx`, from the schedule's own time column."""
        return float(self.reservation_schedule[0, min(int(idx), self.n_split_actual - 1)]['time'])

    def _invalidate_schedule(self, row: int) -> None:
        """Record that a row's reserved flags changed, dropping everything cached off it."""
        self.schedule_version[row] += 1

    def _set_reserved(self, row, start_idx, n_slots, flag) -> None:
        """The one writer of the reserved flag: schedule column, uint8 mirror and version together."""
        sl = slice(int(start_idx), int(start_idx) + int(n_slots))
        self.reservation_schedule[row, sl]['reserved'] = int(flag)
        self.reserved_flags[row, sl] = int(flag)
        self._invalidate_schedule(row)

    # --- free-time queries -----------------------------------------------------------------
    def next_reservation_free_time(self, row: int, current_time: float, block_size: float) -> float:
        """Earliest absolute time from current_time onward at which `row` has a contiguous
        reservation-free window of at least `block_size` seconds. Used to estimate ad-hoc
        waiting time, since a physically idle row can still be about to be claimed by an
        upcoming reservation.

        Returns current_time if already free for at least block_size from now. Returns the
        time just past the last schedule slot if no sufficiently long window exists within
        the schedule horizon. Must only be asked about the PRESENT: both caches assume the
        clock moves forward.
        """
        start_idx = self.slot_index(current_time)
        block_size_splits = int(math.ceil(block_size / self.split_duration))

        if self.n_split_actual - start_idx < block_size_splits:
            return self.horizon_end_time

        version = self.schedule_version[row]

        # Fast path -- "free from now on for long enough", the overwhelmingly common answer.
        # Reduced to two integer comparisons via the cached position of the next reserved slot,
        # which for a row with no bookings at all is computed once for the whole run.
        if self._next_reserved_from(row, start_idx, version) - start_idx >= block_size_splits:
            return current_time

        # Slow path: scan for the first free window of block_size_splits. A cached answer stays
        # correct as the clock advances, without rescanning: the result T was the earliest free
        # window at or after some earlier start, so any window between the new start and T would
        # also have been at or after that earlier start and would have been returned instead.
        # It only has to be recomputed once the clock passes T, or once the row is rewritten.
        key = (row, block_size_splits)
        cached = self._free_window_cache.get(key)
        if cached is not None and cached[0] == version and cached[1] >= current_time:
            return cached[1]

        reserved = self.reserved_flags[row, start_idx:]
        free = (reserved == 0).astype(np.int32)
        cumsum = np.concatenate(([0], np.cumsum(free)))
        window_sums = cumsum[block_size_splits:] - cumsum[:-block_size_splits]
        hits = np.flatnonzero(window_sums == block_size_splits)
        if hits.size == 0:
            result = self.horizon_end_time
        else:
            result = float(self.reservation_schedule[row, start_idx + hits[0]]['time'])
        self._free_window_cache[key] = (version, result)
        return result

    def _next_reserved_from(self, row: int, start_idx: int, version: int) -> int:
        """Index of the first reserved slot at or after start_idx, or n_split_actual if none.

        Cached per row as (version, from_idx, next_idx). The cache answers a later query
        directly whenever from_idx <= start_idx <= next_idx: nothing in [from_idx, next_idx)
        is reserved, so nothing in the narrower [start_idx, next_idx) is either, and the first
        reserved slot is still next_idx. Since the clock only moves forward and most rows are
        never booked at all, the scan below typically runs once per row per run.
        """
        cached_version, cached_from, cached_next = self._next_reserved_cache[row]
        if cached_version == version and cached_from <= start_idx <= cached_next:
            return cached_next

        hits = np.flatnonzero(self.reserved_flags[row, start_idx:])
        next_idx = start_idx + int(hits[0]) if hits.size else self.n_split_actual
        self._next_reserved_cache[row] = (version, start_idx, next_idx)
        return next_idx

    # --- fixed-window helpers (the original protocol) --------------------------------------
    def find_free_blocks(self, reserved, block_size, time_array=None, time_start=None, time_start_flex=None, max_blocks=None):
        """Find contiguous free time blocks of the required size within the requested start-time window."""
        reserved = np.asarray(reserved)
        length = len(reserved)

        if length < block_size or max_blocks <= 0:
            return np.array([], dtype=int)

        cumsum = np.cumsum(reserved, dtype=int)
        window_sum = (cumsum[block_size - 1:] - np.concatenate(([0], cumsum[:-block_size])))
        free_mask = (window_sum == 0)

        start_time_earliest = min(time_start, time_start + time_start_flex)
        start_time_latest = max(time_start, time_start + time_start_flex)
        window_times = time_array[:length - block_size + 1]
        valid_time = (window_times >= start_time_earliest) & (window_times <= start_time_latest)

        candidate_indices = np.flatnonzero(free_mask & valid_time)
        results = []
        last_end = -1
        for idx in candidate_indices:
            if idx >= last_end:
                results.append(idx)
                last_end = idx + block_size
                if len(results) >= max_blocks:
                    break
        return np.array(results, dtype=int)

    def get_max_block_length(self, reserved, start_idx):
        """Return the number of consecutive free slots starting at start_idx."""
        tail = reserved[start_idx:]
        first_reserved = np.where(tail == 1)[0]
        if len(first_reserved) == 0:
            return len(tail)
        return first_reserved[0]
