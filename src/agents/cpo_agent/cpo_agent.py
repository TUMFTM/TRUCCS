import numpy as np
from collections import deque
import math
from mesa.agent import Agent
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import _parse_value, _sample_range_or_fixed
from utils.enums import ChargerType
from utils.enums import CPOReservationAssignmentPolicy, CPOReservationMisusePolicy, CPReservability, CPAvailability
from utils.enums import BETActivity, BETActivityGoal

from agents.cpo_agent.scheduling_model.cpo_reservation_base import CPOReservationController
from agents.cpo_agent.csms.csms import CSMS
from agents.cpo_agent.facility_model.facility_model import FacilityModel
from agents.cpo_agent.cpo_config import CPOConfig
from agents.parking_agent import parking_lot_logic

from utils.dataclasses import CPOBehavior, ChargingStation

# The pluggable modules of a CPO are looked up by name in the registry of their base class:
#   cpo_facility_model     -> FacilityModel              (agents/cpo_agent/facility_model)
#   cpo_booking_logic      -> CPOReservationController   (agents/cpo_agent/scheduling_model)
#   cpo_energy_management  -> CSMS                       (agents/cpo_agent/csms)
# To add a variant, put a subclass with a `name` into the folder (see utils/registry.py).


# class CPO(FixedAgent):
class CPO(Agent):
    def __init__(self, model, space, config, cpo_config: CPOConfig, position, site_power_max, charging_power_max, eigenverbrauchskurve, n_queue_spots, n_parking_spots, additional_services, time_of_day, current_available_power_site, waiting_time_approx, station_status, station_charge_points):
        super().__init__(model)

        # Fleet-wide settings: parsed and unit-converted once per run in CPOConfig (cpo_config.py).
        # The raw dict stays on the agent for the pluggable modules, which read their own keys.
        cfg = cpo_config
        self.cfg = cfg
        self.config = config
        self.dt = cfg.dt

        '''Properties'''
        self.position = tuple(_parse_value(position))
        self.site_power_max = cfg.cis_expansion_factor * site_power_max            # [kVA]
        self.charging_power_max = cfg.cis_expansion_factor * charging_power_max
        self.eigenverbrauchskurve = eigenverbrauchskurve

        self.cpo_behavior = CPOBehavior(
                cpo_energy_management=cfg.energy_management,
                cpo_booking_logic=cfg.booking_logic,
                reservation_assignment_policy=cfg.reservation_assignment_policy,
                reservation_misuse_policy=cfg.reservation_misuse_policy,
                parking_lot_booking_logic=cfg.parking_lot_booking_logic
            )
        self.additional_services = additional_services
        self.time_split_reservation_schedule = cfg.time_split_reservation_schedule  # [seconds]
        self.cpo_time_delay_reserved_bet_removal = cfg.time_delay_reserved_bet_removal  # [seconds]
        self.start_time = cfg.start_time

        '''State'''
        self.time_of_day = time_of_day
        self.n_queueing = 0
        self.n_queueing_parking = 0
        self.n_parking = 0
        self.n_arrival = 0
        self.current_eigenconsumtion = 0.0
        self.current_charging_power = 0.0
        self.current_available_power_site = cfg.cis_expansion_factor * current_available_power_site
        self.waiting_time_approx = np.array(_parse_value(waiting_time_approx))
        self.queue_spots_ccs = deque()          # queue spots for CCS
        self.queue_spots_mcs = deque()          # queue_spots for MCS
        self.queue_spots_lpc = deque()          # queue spots for LPC
        self.queue_spots_parking = deque()      # queue spots for parking
        self.total_energy_charged = 0.0
        # Sampled per CPO when the price is configured as a range
        self.charging_price = [_sample_range_or_fixed(price, self.random) for price in cfg.charging_price]
        self.reservation_price = [*cfg.reservation_price, list(cfg.reservation_price_logic)]

        self.cpo_allowed_max_time_before_reservation = cfg.allowed_max_time_before_reservation  # [s]
        self.cpo_allowed_min_time_before_reservation = cfg.allowed_min_time_before_reservation  # [s]
        # Shortest window this CPO books, per charger type. Also the free time an ad-hoc arrival
        # without a planned stop duration must find on a reservable charge point
        # (get_available_adhoc_cp / assign_queue).
        self.reservation_duration_min = np.array(cfg.reservation_duration_min, dtype=float)  # [s]


        # Site layout (number, type, power and reservability of the charge points, number of
        # parking spots), pluggable per cpo_facility_model
        facility = FacilityModel.registry.get(cfg.facility_model)(agent=self).build(
            station_status=station_status, station_charge_points=station_charge_points, n_parking_spots=n_parking_spots)

        self.charge_points: list[ChargingStation] = facility.charge_points
        self.n_cp = facility.n_cp_by_type()               # [CCS, MCS, LPC]
        self.n_cp_available = list(self.n_cp)
        # Built on first use by _eligible_cps_by_type; the partition it holds is static.
        self._eligible_cp_by_type = None
        # Built on first use by _cp_state_columns; charger type and reservability never change.
        self._cp_type_col = None
        self._cp_reservation_col = None

        # Add queue spots:
        self.n_queue_spots = n_queue_spots
        n_parking_spots = facility.n_parking_spots
        self.n_parking_spots = n_parking_spots
        self.parking_spots_available = n_parking_spots
        self.parking_spots = [None] * n_parking_spots


        # Charge point reservation controller, pluggable per cpo_booking_logic
        booking_logic = self.cpo_behavior.cpo_booking_logic
        if booking_logic == 'no_reservation':
            self.reservation_controller = None
        else:
            self.reservation_controller = CPOReservationController.registry.get(booking_logic).for_cpo(self)
            # Set of (bet_id, cp_id) tuples for BETs with a confirmed reservation waiting to charge
            self.cpo_reserved_queue = set()

        # Parking reservation controller, pluggable per parking_lot_booking_logic
        parking_lot_logic.init_reservation_controller(self, self.cpo_behavior.parking_lot_booking_logic)


        # Charger and power-sharing settings, read by the CSMS and the planners
        self.power_factor_ccs = cfg.power_factor_ccs
        self.power_factor_mcs = cfg.power_factor_mcs
        self.power_factor_lpc = cfg.power_factor_lpc
        self.ccs_power_max = cfg.ccs_power_max
        self.mcs_power_max = cfg.mcs_power_max
        self.lpc_power_max = cfg.lpc_power_max
        self.power_share_ccs = cfg.power_share_ccs
        self.power_share_mcs = cfg.power_share_mcs
        self.power_share_lpc = cfg.power_share_lpc

        # Real-time charging power disposition (CSMS), pluggable per cpo_energy_management
        self.csms = CSMS.registry.get(self.cpo_behavior.cpo_energy_management)(agent=self)

        self.waiting_time_approx_flag = cfg.waiting_time_approximation
        self.max_cp_blocking_time_approximation = np.array(cfg.max_cp_blocking_time_approximation)  # [s]
        self.pausing_time_full_approximation = cfg.pausing_time_full_approximation  # [s]
        self.cpo_informed_stops = cfg.informed_stops
        self.waiting_time_approx_parking = 0.0
        self.allow_hpc_overnight_chargers_cpo = cfg.allow_hpc_overnight_chargers
        self.allow_lpc_onroute_charger_cpo = cfg.allow_lpc_onroute_charger

        self.charging_price_info_flag = cfg.charging_price_info_flag

    def step(self) -> None:
        """Advance the CPO by one simulation timestep."""
        self.step_rule_based()

        if self.reservation_controller is not None:
            self.reservation_controller.process_batch_if_ready(self.time_of_day)

        self.time_of_day += self.dt

        return


    def step_rule_based(self):
        """Run rule-based charging assignment and power update for the current timestep."""
        if self.reservation_controller is None:
            # Update charge points and reset their power etc.
            self.reset_cp()

            # Assign new BET to free charge points. assign_bet dispatches per charger type and
            # does nothing at all when every queue is empty, so the columns it would need are
            # only extracted when there is something to assign -- see _cp_state_columns.
            if self.queue_spots_ccs or self.queue_spots_mcs or self.queue_spots_lpc:
                self.assign_bet(*self._cp_state_columns())
            # self.assign_bet_lpc()
        
        else:
            # Update charge points and reset their power etc.
            self.reset_cp()

            time_idx = int(math.floor((self.time_of_day - self.start_time) / self.time_split_reservation_schedule))
            # print(self.time_of_day - self.start_time, self.time_split_reservation_schedule, time_idx)
            # Update charge points and reset their power etc.
            timestep_after_reservation = (self.time_of_day - (self.reservation_controller.simulation_start_time + time_idx * self.reservation_controller.split_duration))
            if abs(timestep_after_reservation - self.dt) < self.dt * 0.1:
                self.reset_cp_reservation(time_idx=time_idx)

            # Both assignment passes below are no-ops when their queue is empty -- assign_bet
            # dispatches per charger type only for non-empty queues, and assign_reserved_bet can
            # only ever act on an entry of cpo_reserved_queue -- so the columns are extracted only
            # when there is actually something to assign. Both passes are still handed the same
            # status_col, as before.
            if (self.cpo_reserved_queue or self.queue_spots_ccs
                    or self.queue_spots_mcs or self.queue_spots_lpc):
                status_col, type_col, reservation_col = self._cp_state_columns()
                # Assign new BET to free charge points
                self.assign_reserved_bet(status_col, reservation_col, time_idx=time_idx)

                # Assign new not reserved BET and BET that missed their reservation to free charge points, if a time slot of x mins is available before the next reservation for that CP
                self.assign_bet(status_col, type_col, reservation_col)


        # Do parking lot update steps
        parking_lot_logic.step(self)

        # self.time_of_day += self.dt


        if self.waiting_time_approx_flag:
            if self.charge_points:
                self.update_waiting_queue_charger()
            self.update_waiting_queue_parking()

        # Update available charging power at CPO
        self.csms.allocate()

        # Update charging price information if enabled
        if self.charge_points:
            self.update_charging_price()

        # for cp in self.charge_points:
        #     if cp[5] == 1.0:  # occupied
        #         print("Current charging power of the charge points: ", self.charge_points[:, 4])

        return


    def assign_spots(self) -> None:
        """Serve the parking queue, respecting the reservation schedule (parking_lot_logic)."""
        parking_lot_logic.assign_spots(self)

    def assign_reserved_spots(self, time_idx) -> None:
        """Assign BETs from the reserved queue to their reserved spots."""
        parking_lot_logic.assign_reserved_spots(self, time_idx)

    def reset_spot_reservation(self, time_idx) -> None:
        """No eviction on the parking side, by design: a resting truck cannot be moved on without
        breaking its HOS rest. Conflicts are prevented instead -- an ad-hoc truck only gets a spot
        that is reservation-free for its whole planned stay -- so a reserved spot is only ever taken by a
        truck that overstays its own plan, which bet_agent.parking() ends at the planned goal."""
        pass


    def reset_cp(self) -> None:
        """Clear power values on all free charge points at the start of a timestep."""
        for cp in self.charge_points:
            if cp.availability == CPAvailability.free:
                cp.power_avg = 0.0
        return
    

    def reset_cp_reservation(self, time_idx) -> None:
        """Evict BETs occupying reserved charge points according to the configured misuse policy."""
        # TODO: Implement reservation misuse policies

        # For reservation system, depending on the reservation policy, free reserved CPs
        if self.cpo_behavior.reservation_misuse_policy == CPOReservationMisusePolicy.no_action:
            return
        elif self.cpo_behavior.reservation_misuse_policy == CPOReservationMisusePolicy.remove_immediately:
            # remove BETs from CPs that are reservable and are reserved by a new BET
            # therefore check if occupied and reserved and if the BET id matches the reservation id
            for cp, cp_obj in enumerate(self.charge_points):
                if self.reservation_controller.reservation_schedule[cp, time_idx]['reserved'] == 1:
                    if cp_obj.availability == CPAvailability.occupied and cp_obj.bet_unique_id != self.reservation_controller.reservation_schedule[cp, time_idx]['vehicle_id']:
                        bet_agent = self.model.bet_by_id.get(cp_obj.bet_unique_id)
                        if bet_agent is not None and bet_agent.turnoff_cp is True:
                            # Remove the bet from the cp
                            self.model._turn_off_charge_point(bet_agent=bet_agent, cpo_agent_id=self.unique_id, cp_connected=cp)
                            bet_agent.activity_goal = BETActivityGoal.driving
                            bet_agent.activity = BETActivity.prepare_driving
                            # self.model._logout_charge_point(bet_agent=bet_agent, cpo_agent_id=self.unique_id, cp_connected=cp)
                            # bet_agent.activity_goal = BETActivityGoal.driving
                            # bet_agent.activity = BETActivity.driving
            return
        elif self.cpo_behavior.reservation_misuse_policy == CPOReservationMisusePolicy.remove_on_time:
            # Remove BETs from CPs that are reservable and are reserved by a new BET the latest after exceeding their reservation time slot about xx minutes
            # therefore check if occupied and reserved and if the BET id matches the reservation id
            for cp, cp_obj in enumerate(self.charge_points):
                if self.reservation_controller.reservation_schedule[cp, time_idx]['reserved'] == 1:
                    if cp_obj.availability == CPAvailability.occupied and cp_obj.bet_unique_id != self.reservation_controller.reservation_schedule[cp, time_idx]['vehicle_id']:
                        bet_agent = self.model.bet_by_id.get(cp_obj.bet_unique_id)
                        if bet_agent is not None and bet_agent.turnoff_cp is True:
                            # Only remove if the reservation end time + allowed delay has passed
                            try:
                                res_time = float(self.reservation_controller.reservation_schedule[cp, time_idx]['time'])
                            except Exception:
                                # fallback: if time unavailable, do not remove
                                continue
                            time_since_reservation = self.time_of_day - res_time
                            if time_since_reservation >= self.cpo_time_delay_reserved_bet_removal:
                                # Remove the bet from the cp
                                self.model._turn_off_charge_point(bet_agent=bet_agent, cpo_agent_id=self.unique_id, cp_connected=cp)
                                bet_agent.activity_goal = BETActivityGoal.driving
                                bet_agent.activity = BETActivity.prepare_driving
                                # self.model._logout_charge_point(bet_agent=bet_agent, cpo_agent_id=self.unique_id, cp_connected=cp)
                                # bet_agent.activity_goal = BETActivityGoal.driving
                                # bet_agent.activity = BETActivity.driving
            return
    
    def _cp_state_columns(self):
        """(availability, charger_type, reservability) columns over this CPO's charge points.

        charger_type and reservability are fixed when the ChargingStations are built in __init__
        and never reassigned anywhere, so those two are built once per CPO rather than on every
        timestep; only availability actually changes and has to be re-read.
        """
        n = len(self.charge_points)
        if self._cp_type_col is None:
            self._cp_type_col = np.fromiter(
                (cp.charger_type.value for cp in self.charge_points), dtype=int, count=n)
            self._cp_reservation_col = np.fromiter(
                (cp.reservability.value for cp in self.charge_points), dtype=int, count=n)
        status_col = np.fromiter(
            (cp.availability.value for cp in self.charge_points), dtype=int, count=n)
        return status_col, self._cp_type_col, self._cp_reservation_col

    def assign_bet(self, status_col, type_col, reservation_col) -> None:
        """Dispatch queued BETs to free charge points for each charger type."""
        # Assign CCS (0.0) and MCS (1.0) and LPC (2.0) separately
        if len(self.queue_spots_ccs) > 0:
            # print("Assigning CCS queue")
            self.assign_queue(self.queue_spots_ccs, ChargerType.ccs.value, status_col, type_col, reservation_col)
        if len(self.queue_spots_mcs) > 0:
            self.assign_queue(self.queue_spots_mcs, ChargerType.mcs.value, status_col, type_col, reservation_col)
        if len(self.queue_spots_lpc) > 0:
            self.assign_queue(self.queue_spots_lpc, ChargerType.lpc.value, status_col, type_col, reservation_col)
        return
    
    # Function to assign agents to available spots in batch
    def assign_queue(self, queue, charger_type_val, status_col, type_col, reservation_col) -> None:
        """Assign queued BETs to free charge points of a given type, respecting reservation windows."""
        # First assign to CPs that only allow ad-hoc charging
        free_mask_adhoc = (status_col == 0) & (type_col == charger_type_val) & (reservation_col == 0)
        free_indices_adhoc = np.flatnonzero(free_mask_adhoc)
        n_to_assign = min(len(queue), len(free_indices_adhoc))
        if n_to_assign > 0:
            bet_agent_ids = [queue.popleft() for _ in range(n_to_assign)]
            free_cp_indices = free_indices_adhoc[:n_to_assign]
            for bet_agent_id, cp in zip(bet_agent_ids, free_cp_indices):
                bet_agent = self.model.bet_by_id.get(int(bet_agent_id))
                if bet_agent is None:
                    # stale id in queue: skip assignment
                    continue
                self.model._logout_cpo_queue(bet_agent=bet_agent, cpo_agent=self, charger_type=ChargerType(charger_type_val))
                self.model._login_charge_point(bet_agent=bet_agent, cpo_agent=self, cp_to_connect=cp, charger_type=ChargerType(charger_type_val))
            # If all CPs are ad-hoc only, leave early
            if np.all(reservation_col != 2):
                return

        # Now assign to CPs that allow both reservation and ad-hoc charging
        free_mask_res_and_adhoc = (status_col == 0) & (type_col == charger_type_val) & (reservation_col == 2)
        free_indices_res_and_adhoc = np.flatnonzero(free_mask_res_and_adhoc)
        if len(free_indices_res_and_adhoc) == 0 or len(queue) == 0:
            return

        # Available window (until the next reservation, or inf if none) for each candidate CP.
        next_res_times = self.get_next_reservation_times(free_indices_res_and_adhoc)
        available_durations = next_res_times - self.time_of_day

        # Best-fit match each queued BET (in FIFO order) against the tightest CP window that
        # still covers its own planned stop duration, instead of pairing strictly by queue
        # position. This lets a BET with a short planned break (e.g. 15 min) take a CP with a
        # shorter free window (e.g. 18 min) even if it isn't first in line, while a BET ahead of
        # it that needs a longer break (e.g. 30 min) that no free CP can currently cover is
        # skipped over rather than blocking the shorter one -- and a long-window CP isn't wasted
        # on a BET that didn't need it.
        cp_order = np.argsort(available_durations)
        sorted_cp_indices = free_indices_res_and_adhoc[cp_order]
        sorted_durations = available_durations[cp_order]
        cp_taken = [False] * len(sorted_cp_indices)
        n_cp_remaining = len(sorted_cp_indices)

        # A queued BET without a planned stop duration is fitted into the shortest window this
        # CPO would book at all.
        default_duration = self.reservation_duration_min[charger_type_val]
        to_remove = []
        for bet_agent_id in list(queue):
            if n_cp_remaining == 0:
                # Every candidate CP is already matched: nothing left to fit further queued BETs
                # into, so stop scanning instead of walking the rest of the queue for no benefit.
                break

            bet_agent = self.model.bet_by_id.get(int(bet_agent_id))
            if bet_agent is None:
                # stale id in queue: drop it
                to_remove.append(bet_agent_id)
                continue
            stop_duration = bet_agent.planned_charging_stop.stop_duration
            required_duration = stop_duration if stop_duration is not None and stop_duration > 0.0 else default_duration

            fit_idx = None
            for i, taken in enumerate(cp_taken):
                if not taken and sorted_durations[i] >= required_duration:
                    fit_idx = i
                    break
            if fit_idx is None:
                # No currently-free CP has a window long enough for this BET's whole planned stop:
                # the BET stays queued and a later, shorter-need BET may use a tighter window.
                continue

            cp_taken[fit_idx] = True
            n_cp_remaining -= 1
            to_remove.append(bet_agent_id)
            self.model._logout_cpo_queue(bet_agent=bet_agent, cpo_agent=self, charger_type=ChargerType(charger_type_val))
            self.model._login_charge_point(bet_agent=bet_agent, cpo_agent=self, cp_to_connect=int(sorted_cp_indices[fit_idx]), charger_type=ChargerType(charger_type_val))

        # Membership test first: _logout_cpo_queue now sweeps this station's deques itself, so an
        # assigned BET is already gone by the time we get here and a bare remove() would raise.
        # The entries still present are the stale ids dropped above (their BET has left the model).
        for bet_agent_id in to_remove:
            if bet_agent_id in queue:
                queue.remove(bet_agent_id)

        return


    def assign_reserved_bet(self, status_col, reservation_col, time_idx):
        """
        Assign BETs with reservations to free, reservable charge points.

        Takes no charger-type column: the charger type is read off the ChargingStation below,
        so the type_col this used to accept was never looked at.
        """
        # Every branch below can only act on an entry of cpo_reserved_queue -- stick_to_schedule
        # tests membership in it, longest_waiting iterates it -- so an empty queue makes the whole
        # scan over reservable charge points a guaranteed no-op. It is empty on the overwhelming
        # majority of timesteps: a BET only lands there when it arrives early for its reservation
        # or finds its reserved CP still occupied (bet_agent.register_reserved_cp).
        if not self.cpo_reserved_queue:
            return

        reservable_cp_indices = np.where(reservation_col != 0)[0]
        for cp in reservable_cp_indices:
            cp_id = self.charge_points[cp].cp_id
            cp_type = self.charge_points[cp].charger_type.value

            # Only assign if charge point is free
            if status_col[cp] != 0:
                # availability: free - 0, occupied - 1, booked - 2
                continue

            # Policy 1: Stick to reservation schedule
            if self.cpo_behavior.reservation_assignment_policy == CPOReservationAssignmentPolicy.stick_to_schedule:
                reservation = self.reservation_controller.reservation_schedule[cp_id, time_idx]
                # print(reservation, cp_id, time_idx)
                # if reservation['reserved'] == 1 and len(self.cpo_reserved_queue) > 0:
                #     print(reservation, cp_id, time_idx, "CPO reserved queue:", self.cpo_reserved_queue)
                vehicle_id = int(reservation['vehicle_id'])
                # if vehicle_id == 140:
                #     print(self.charge_points[cp_id], self.unique_id, vehicle_id, reservation, self.cpo_reserved_queue)
                if vehicle_id == -1:
                    continue
                if (vehicle_id, cp_id) in self.cpo_reserved_queue:
                # if (int(vehicle_id), int(cp_id)) in self.cpo_reserved_queue:
                    # print("Assigned reserved BET Agents: ", vehicle_id, " to CP ", cp_id, "at CPO ", self.unique_id, " according to reservation schedule.")
                    bet_agent = self.model.bet_by_id.get(int(vehicle_id))
                    if bet_agent is None:
                        # reserved vehicle id not present in model (stale): skip
                        continue
                    self.model._logout_reserved_queue(cpo_agent=self, bet_id=vehicle_id, cp_id=cp_id)
                    self.model._login_charge_point(
                        bet_agent=bet_agent,
                        cpo_agent=self,
                        cp_to_connect=cp_id,
                        charger_type=ChargerType(cp_type)
                    )
                continue

            # Policy 2: Assign longest-waiting reserved BET
            elif self.cpo_behavior.reservation_assignment_policy == CPOReservationAssignmentPolicy.longest_waiting:
                # Find the first BET in the reserved queue for this cp_id
                vehicle_id = None
                for bet in self.cpo_reserved_queue:
                    if bet[1] == cp_id:
                        vehicle_id = bet[0]
                        break
                if vehicle_id is not None:
                    bet_agent = self.model.bet_by_id.get(int(vehicle_id))
                    if bet_agent is None:
                        # stale id in reserved queue: skip
                        continue
                    self.model._logout_reserved_queue(cpo_agent=self, bet_id=vehicle_id, cp_id=cp_id)
                    self.model._login_charge_point(
                        bet_agent=bet_agent,
                        cpo_agent=self,
                        cp_to_connect=cp_id,
                        charger_type=ChargerType(cp_type)
                    )
                continue

        return

    
    def get_next_reservation_times(self, free_indices):
        """Return the soonest upcoming reservation start time for each given free charge-point index."""
        next_res_times = np.full(len(free_indices), np.inf)
        if self.reservation_controller is None:
            return next_res_times
        for idx, cp in enumerate(free_indices):
            cp_id = self.charge_points[cp].cp_id
            if self.charge_points[cp].reservability == CPReservability.adhoc_only:
                next_res_times[idx] = np.inf
                continue
            # reservation_controller.reservation_schedule shape: [n_cp, n_split] with fields 'reserved', 'time', 'vehicle_id'
            cp_schedule = self.reservation_controller.reservation_schedule[cp_id]
            reserved_mask = (cp_schedule['reserved'] == 1) & (cp_schedule['time'] > self.time_of_day)
            future_times = cp_schedule['time'][reserved_mask]
            if future_times.size > 0:
                next_res_times[idx] = np.min(future_times)
            else:
                next_res_times[idx] = np.inf
        return next_res_times

    def get_available_adhoc_cp(self, bet_agent, cp_type: int):
        """Return the index of a free charge point of the given type an ad-hoc arrival may use
        right now, or None if none qualify.

        A charge point that also accepts reservations is only offered if it has a contiguous
        reservation-free window of at least the requesting BET's planned stop duration starting
        now, so an ad-hoc arrival can't squat a slot that's about to be needed by a reserved BET.
        Uses bet_agent.planned_charging_stop.stop_duration as that block size when it's known
        (i.e. not the -1 default), falling back to reservation_duration_min -- the shortest window
        this CPO would book -- otherwise.
        """
        cp_mask = np.array([
            cp.charger_type.value == cp_type and
            cp.availability == CPAvailability.free and
            cp.reservability != CPReservability.reservation_only
            for cp in self.charge_points
        ])
        candidate_indices = np.flatnonzero(cp_mask)
        if candidate_indices.size == 0:
            return None

        if self.reservation_controller is None:
            return int(candidate_indices[0])

        stop_duration = bet_agent.planned_charging_stop.stop_duration
        block_size = stop_duration if stop_duration is not None and stop_duration > 0.0 else self.reservation_duration_min[cp_type]

        for cp in candidate_indices:
            cp_obj = self.charge_points[cp]
            if cp_obj.reservability == CPReservability.adhoc_only:
                # Never subject to a reservation at all: no need to check the schedule.
                return int(cp)
            free_time = self.reservation_controller.next_reservation_free_time(cp_obj.cp_id, self.time_of_day, block_size)
            if free_time <= self.time_of_day:
                return int(cp)
        return None

    def login_adhoc_cp(self, bet_agent, cp_type: int) -> bool:
        """Ask this CPO for a free ad-hoc-eligible charge point of the given type and log the BET
        in if one qualifies (see get_available_adhoc_cp). Returns whether the login happened."""
        cp_idx = self.get_available_adhoc_cp(bet_agent, cp_type)
        if cp_idx is None:
            return False
        # _login_charge_point can still refuse a free, eligible CP (BET already holds one, or its
        # activity_goal says it is not here to charge), so the connection is what gets reported,
        # not the availability of the slot.
        return bool(self.model._login_charge_point(
            bet_agent=bet_agent,
            cpo_agent=self,
            cp_to_connect=cp_idx,
            charger_type=ChargerType(cp_type)
        ))


    def update_charging_price(self):
        """Update the charging price information for all charge points."""
        # TODO: Not yet implemented.
        # if self.reservabilityx of charge points add kWh resolved reservation fee to the price
        # else just take the energy price per kWh
        self.charging_price = self.charging_price
        self.reservation_price = self.reservation_price
        return
    

    def update_waiting_queue_charger(self):
        """Recompute approximate waiting time estimates for all charger-type queues.

        Gated by cpo_informed_stops:
        - True: reads each currently-charging and currently-queued BET's own planned
          stop_duration, so both the remaining occupancy on a CP and the duration a queued BET
          will block a CP for once assigned reflect that BET's actual plan.
        - False: no visibility into individual BETs' plans, so every charging or queued BET is
          assumed to block its CP for the flat max_cp_blocking_time_approximation for that
          charger type.
        """

        if not self.charge_points:
            self.waiting_time_approx[:] = 0.0
            return

        eligible = self._eligible_cps_by_type()

        for charger_type_val in (0, 1, 2):
            self.waiting_time_approx[charger_type_val] = self._waiting_time_for_type(
                charger_type_val, eligible=eligible)

        return

    def _waiting_time_for_type(self, charger_type_val, eligible=None, stop_at_bet_id=None):
        """Estimated wait at this station for one charger type [s].

        stop_at_bet_id is None -- the wait a *new* arrival joining the back of the queue would see.
        This is what update_waiting_queue_charger publishes in waiting_time_approx, and what every
        planner reads for a station the truck has not reached yet.

        stop_at_bet_id is set -- the wait still ahead of that already-queued BET: the queue is
        walked only up to its own entry, so neither it nor anything behind it is counted. A truck
        re-deciding whether to stay in a queue it is already standing in needs this one; the
        published figure charges it for the entire tail behind it plus its own block, overstating
        its own remaining wait by a median 2.0x (p90 9.2x, measured on run 104) and always in the
        direction of leaving -- worst for the trucks nearest the front. Returns None if the BET is
        not in this queue, so callers can fall back to the published value.

        One implementation for both so the assignment rule -- longest-waiting BET to the CP that
        frees first -- cannot drift between the published estimate and the per-truck query.
        """
        missing = None if stop_at_bet_id is not None else float('inf')
        if not (0 <= charger_type_val < 3):
            return missing
        if self.n_cp[charger_type_val] == 0:
            # No charge points of this type installed at the station at all: never report a
            # finite/zero wait, or callers that don't separately guard on n_cp would treat a
            # charger type that structurally can't ever be served as instantly available.
            return missing

        cp_ids = (eligible if eligible is not None else self._eligible_cps_by_type())[charger_type_val]
        if not cp_ids:
            # No ad-hoc-eligible CP of this type at all (e.g. all reservation_only)
            return missing

        queue = (self.queue_spots_ccs, self.queue_spots_mcs, self.queue_spots_lpc)[charger_type_val]
        if stop_at_bet_id is not None:
            queue = list(queue)
            try:
                queue = queue[:queue.index(stop_at_bet_id)]
            except ValueError:
                return None

        if not queue:
            return min(self._cp_release_times(cp_ids, charger_type_val, first_free_only=True))

        # BETs already in the queue: assign longest waiting BETs to earliest getting free cp,
        # then calc waiting time for a new BET arriving now
        waiting_times = self._cp_release_times(cp_ids, charger_type_val, first_free_only=False)

        # Assign agents one by one, in queue order, without draining the real queue.
        # np.argmin and min(range(...)) both resolve ties to the lowest index, so the
        # assignment is the same one the array version made.
        for bet_id in queue:
            cp_idx = min(range(len(waiting_times)), key=waiting_times.__getitem__)
            waiting_times[cp_idx] += self._assumed_block_duration(bet_id, charger_type_val)

        return min(waiting_times)

    def waiting_time_remaining_for(self, bet_id, charger_type_val):
        """Wait still ahead of `bet_id` in this station's queue, or None if it is not queued here."""
        return self._waiting_time_for_type(charger_type_val, stop_at_bet_id=bet_id)

    def _eligible_cps_by_type(self):
        """CP indices an ad-hoc arrival could be assigned to, grouped by charger type.

        reservation_only CPs are excluded entirely, since an ad-hoc arrival can never be given
        one. charger_type and reservability are both fixed when the ChargingStations are built
        in __init__ and never reassigned, so this partition is computed once per CPO instead of
        re-filtering the whole charge-point list on every call -- update_waiting_queue_charger
        runs once per CPO per timestep and used to rebuild it three times each.
        """
        eligible = self._eligible_cp_by_type
        if eligible is None:
            eligible = [[], [], []]
            for cp_id, cp in enumerate(self.charge_points):
                if cp.reservability == CPReservability.reservation_only:
                    continue
                charger_type_val = cp.charger_type.value
                if 0 <= charger_type_val < 3:
                    eligible[charger_type_val].append(cp_id)
            self._eligible_cp_by_type = eligible
        return eligible

    def _assumed_block_duration(self, bet_id, charger_type_val):
        """How long a BET (charging now, or once assigned a CP) is assumed to block it for."""
        if self.cpo_informed_stops and bet_id is not None and bet_id != -1:
            bet_agent = self.model.bet_by_id.get(int(bet_id))
            if bet_agent is not None:
                return bet_agent.planned_charging_stop.stop_duration
        return self.max_cp_blocking_time_approximation[charger_type_val]

    def _cp_release_times(self, cp_ids, charger_type_val, first_free_only):
        """Earliest time (seconds from now) an ad-hoc arrival could start using each eligible CP.

        For adhoc_and_reservation CPs the occupancy-based release time is additionally floored by
        the next contiguous reservation-free window.

        With first_free_only, returns as soon as some CP is available right now: release times are
        non-negative, so a zero is already the minimum, and a station with an immediately usable CP
        is the common case. That short circuit is what keeps a lightly loaded CPO's per-timestep
        cost off the reservation schedule entirely. The caller wants only the minimum in that case,
        so the truncated list it gets back is enough.

        The body is written out rather than factored into a per-CP helper on purpose: this runs for
        every charger type of every CPO on every timestep, and at a handful of CPs per station a
        bound-method call per CP costs more than the whole computation.
        """
        block_size = self.max_cp_blocking_time_approximation[charger_type_val]
        charge_points = self.charge_points
        reservation_controller = self.reservation_controller
        time_of_day = self.time_of_day
        release_times = []
        for cp_id in cp_ids:
            cp = charge_points[cp_id]
            if cp.availability == CPAvailability.occupied:
                # Elapsed occupancy, not cp.time_charging. _turn_off_charge_point zeroes
                # time_charging when current stops flowing while the truck stays plugged in for the
                # rest of its break, which pinned release_time at the full assumed block duration
                # and stopped the published estimate ticking down at all: a truck 8.9 h into a 9 h
                # stop was still advertised as 9 h from releasing the charger. Measured in the 15%
                # run, 3055 of 3565 long occupancies sat at time_charging == 0, and only 12 of 36
                # clean station windows (queue empty, no free CP) counted down at all.
                elapsed = (time_of_day - cp.occupied_since) if cp.occupied_since >= 0.0 else cp.time_charging
                release_time = self._assumed_block_duration(cp.bet_unique_id, charger_type_val) - elapsed
                if release_time < 0.0:
                    release_time = 0.0
            else:
                release_time = 0.0
            if reservation_controller is not None and cp.reservability == CPReservability.adhoc_and_reservation:
                reservation_free_time = reservation_controller.next_reservation_free_time(
                    cp_id, time_of_day, block_size) - time_of_day
                if reservation_free_time > release_time:
                    release_time = reservation_free_time
            release_times.append(release_time)
            if first_free_only and release_time <= 0.0:
                break
        return release_times


    def update_waiting_queue_parking(self) -> None:
        """Time-aware waiting-time estimate for the parking queue (parking_lot_logic)."""
        parking_lot_logic.update_waiting_queue_parking(self)
