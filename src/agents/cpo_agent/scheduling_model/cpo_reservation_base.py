import numpy as np
import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.enums import CPReservability
from agents.cpo_agent.scheduling_model.slot_schedule import SlotSchedule, schedule_n_split
from utils.registry import Pluggable, Registry


class CPOReservationController(Pluggable, SlotSchedule):
    # Charge point reservation controllers, selected with the config key cpo_booking_logic. A
    # subclass with a `name` in a file of this folder is selectable under that name (see
    # utils/registry.py). 'no_reservation' is not a controller: the CPO then has none.
    registry = Registry('cpo_booking_logic', 'agents/cpo_agent/scheduling_model')

    # Whether this controller's offers promise power rather than only a charge point for an
    # interval. False here and on the time-based controller, whose schedule 'power' column holds
    # the power the truck asked for rather than a figure the CPO undertook to supply -- honouring
    # that as an operational floor would be enforcing a promise nobody made. Only
    # ReservationControllerBasicPower sets it, and the CSMS checks it before reserving any power.
    guarantees_power = False
    # Whether this controller collects requests over time_collect_reservations and answers them
    # together (process_batch_if_ready) instead of answering each request at once. The BET then
    # waits up to reservation_yield_timer for the answer, which has to cover a collection window.
    schedules_in_batches = False

    @classmethod
    def for_cpo(cls, agent):
        """Build this controller for a CPO, sized from the agent's own charge points and config.
        CPO.__init__ creates every booking logic through this call, so a subclass needs no
        wiring of its own; it reads any extra setting it has from agent.config."""
        split_duration = agent.time_split_reservation_schedule  # [s]
        return cls(
            agent=agent,
            n_cp=agent.n_cp,
            n_split=schedule_n_split(agent.config, split_duration),
            split_duration=split_duration,
            start_time=agent.time_of_day,
            charger_ids=np.array([cp.cp_id for cp in agent.charge_points], dtype=int),
            charger_type=np.array([cp.charger_type.value for cp in agent.charge_points], dtype=int),
        )

    def __init__(self, agent, n_cp, n_split, split_duration, start_time, charger_ids, charger_type):
        self.agent = agent
        self.model = agent.model
        self.n_cp = n_cp
        self.n_split = int(n_split)
        self.split_duration = split_duration  # in seconds
        self.simulation_start_time = start_time  # absolute start time of the schedule in seconds

        self.schedule_dtype = [
            ('split_step', 'i4'),  # index of the time split
            ('time', 'f8'),        # minute
            ('cp_id', 'i2'),       # charge point id
            ('charger_type', 'i1'), # encoded charger type
            ('reserved', 'i1'),    # 1 if reserved, 0 if not
            ('vehicle_id', 'i4'),  # vehicle id, -1 if none
            ('power', 'f4'),       # guaranteed power (kW): the floor the CSMS must honour in operation
            ('power_avg', 'f4'),   # expected average draw (kW): what site capacity is booked against
            ('energy', 'f4'),      # reserved energy (kWh)
        ]

        self.n_cp = int(math.ceil(np.sum(n_cp)))

        # Build full schedule array
        self.reservation_schedule = np.zeros(
            (self.n_cp, int(math.ceil(self.n_split))),
            dtype=self.schedule_dtype
        )

        # Initialize cp_id, charger_type, and time fields
        for cp in range(self.n_cp):
            self.reservation_schedule[cp, :]['cp_id'] = charger_ids[cp]
            self.reservation_schedule[cp, :]['charger_type'] = charger_type[cp]
            self.reservation_schedule[cp, :]['split_step'] = np.arange(self.n_split)
            self.reservation_schedule[cp, :]['time'] = self.simulation_start_time + np.arange(self.n_split).astype(float) * split_duration

        # Initialize vehicle_id to -1 (none reserved)
        self.reservation_schedule['vehicle_id'][:] = -1

        self.waitlist = []

        # Free-time machinery shared with the parking schedule (reserved_flags mirror, version
        # caches, next_reservation_free_time): see SlotSchedule.
        self._init_slot_schedule(self.n_cp, split_duration, start_time)

        # Row mask of the charge points a reservation may ever be placed on, i.e. everything but
        # CPReservability.adhoc_only. Reservability is fixed for the whole run (charge_points is
        # built once, in CPO.__init__, and nothing mutates the field), so it is resolved here
        # rather than per request. is_available() enforces the same rule at booking time; the
        # mask exists so availability scans never offer a window they would then refuse, which
        # otherwise costs the truck its whole negotiation: it declines the alternatives it had
        # held, the confirmation comes back False, and it falls back to arriving unreserved.
        # Row index == cp_id by construction (CPO.__init__ numbers charge points 0..n-1 in list
        # order), which is the same identity is_available() already relies on; going through
        # charger_ids keeps that assumption in one place instead of adding a second one.
        self.reservable_cp = np.array(
            [self.agent.charge_points[int(charger_ids[cp])].reservability != CPReservability.adhoc_only
             for cp in range(self.n_cp)],
            dtype=bool,
        )

        # Site power already promised away, per time split, summed over every CP's reservations.
        # Booked at each reservation's expected *average* draw rather than its guaranteed peak:
        # charging tapers, so booking peaks would reserve headroom nobody draws and starve later
        # requesters of windows the site could really serve. The trade is that several trucks
        # peaking together can exceed the site limit, which is why the CSMS scales guarantees down
        # proportionally when that happens rather than assuming it cannot (see CSMSSimple).
        # Maintained incrementally by reserve()/cancel_reservation(), the only two writers of the
        # 'reserved' field, so it stays in step with the schedule itself.
        self.committed_power_avg = np.zeros(self.n_split_actual, dtype=np.float64)

    def is_available(self, cp_id, start_time_idx, duration_discretized):
        """Vectorized availability check"""
        # Check if the charge point is reservable
        if self.agent.charge_points[cp_id].reservability.value == 0:
            return False
        schedule = self.reservation_schedule[cp_id, start_time_idx:start_time_idx + duration_discretized]
        return not np.any(schedule['reserved'])

    def reserve(self, cp_id, start_time_idx, duration_discretized, vehicle_id, energy, power_avg, power_max):
        """Make a reservation if available"""
        if not self.is_available(cp_id, start_time_idx, duration_discretized):
            return False
        schedule = self.reservation_schedule[cp_id, start_time_idx:start_time_idx + duration_discretized]
        schedule['vehicle_id'] = vehicle_id
        schedule['power'] = power_max
        schedule['power_avg'] = power_avg
        schedule['energy'] = energy
        self.committed_power_avg[start_time_idx:start_time_idx + duration_discretized] += power_avg
        self._set_reserved(cp_id, start_time_idx, duration_discretized, 1)
        return True

    def cancel_reservation(self, cp_id, start_time_idx, duration_discretized, vehicle_id):
        """Cancel a reservation"""
        schedule = self.reservation_schedule[cp_id, start_time_idx:start_time_idx + duration_discretized]
        if np.any((schedule['vehicle_id'] == vehicle_id) & (schedule['reserved'] == 1)):
            # Release exactly what this range currently holds, before it is zeroed. The zeroing
            # below clears the whole range regardless of which splits matched, so subtracting the
            # stored per-split power_avg (0 where nothing was booked) keeps committed_power_avg in
            # step with the schedule whatever the range actually contained.
            self.committed_power_avg[start_time_idx:start_time_idx + duration_discretized] -= schedule['power_avg']
            schedule['vehicle_id'] = -1
            schedule['power'] = 0
            schedule['power_avg'] = 0
            schedule['energy'] = 0
            self._set_reserved(cp_id, start_time_idx, duration_discretized, 0)
            return True
        return False

    def available_power(self, cp_id, start_time_idx, duration_discretized, requested_power_max=None):
        """Power [kW] this CPO can guarantee on `cp_id` for the whole window, or 0.0 if none.

        A reservation is only worth what it can actually deliver, so the figure quoted has to be
        the site's own headroom over that window -- site power less what earlier reservations have
        already promised away -- and not the charger's nameplate rating. 114 of 420 stations in the
        current infrastructure are oversubscribed (installed nameplate above site power), so the
        two differ routinely; quoting nameplate there sizes a window against a charger that cannot
        exist and the truck leaves with far less SOC than its plan assumed.

        The minimum across the window's splits is what is returned, not the mean: other
        reservations start and end inside it, and a guarantee that only holds for part of a window
        is not a guarantee. Capped by the charge point's own nameplate and, when given, by
        `requested_power_max` (the vehicle's limit) -- promising more than either end can carry
        would overstate the window just as badly in the other direction.
        """
        if duration_discretized <= 0:
            return 0.0
        start = max(0, int(start_time_idx))
        end = min(self.n_split_actual, start + int(duration_discretized))
        if end <= start:
            return 0.0

        return self.window_power(self.headroom_profile(start, end),
                                 float(self.agent.charge_points[cp_id].power_max), requested_power_max)

    def headroom_profile(self, start_idx, end_idx):
        """Site power [kW] not yet promised to any reservation, per time split, over [start, end)."""
        start = max(0, int(start_idx))
        end = min(self.n_split_actual, int(end_idx))
        if end <= start:
            return np.zeros(0, dtype=np.float64)
        return self.agent.site_power_max - self.agent.current_eigenconsumtion - self.committed_power_avg[start:end]

    @staticmethod
    def window_power(headroom, cp_nameplate, requested_power_max=None) -> float:
        """Power [kW] that can be promised for a whole window, given the headroom over it.

        The minimum across the window, capped by the charge point's nameplate and the vehicle's own
        limit.
        """
        if headroom is None or len(headroom) == 0:
            return 0.0
        power = float(np.min(headroom))
        if power <= 0.0:
            return 0.0
        if cp_nameplate is not None and cp_nameplate > 0.0:
            power = min(power, float(cp_nameplate))
        if requested_power_max is not None and requested_power_max > 0.0:
            power = min(power, float(requested_power_max))
        return max(0.0, power)

    def guaranteed_power(self, cp_id, time_idx, vehicle_id):
        """The power promised to `vehicle_id` on `cp_id` at `time_idx`, or None if it holds no
        reservation there. The CSMS honours this as a floor while allocating site power."""
        if time_idx < 0 or time_idx >= self.n_split_actual:
            return None
        row = self.reservation_schedule[cp_id, time_idx]
        if row['reserved'] != 1 or int(row['vehicle_id']) != int(vehicle_id):
            return None
        power = float(row['power'])
        return power if power > 0.0 else None

    def process_batch_if_ready(self, current_time: float) -> None:
        """No-op for controllers that respond immediately. Overridden by batch-scheduling controllers."""
        pass
