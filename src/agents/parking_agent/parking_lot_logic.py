"""Operating a parking lot: spot assignment, waiting-time estimate, ad-hoc occupancy.

A CPO's own parking spots and a standalone PARKING agent are the same thing -- a row of spots, a
queue, and optionally a reservation schedule (ParkingReservationController) -- so they are run
by the same functions, called with the lot as first argument. Both agents used to carry their
own copies of this logic, which had already drifted (the standalone lot ignored its reservation
schedule in its waiting-time estimate).

Parking side of the rule the charge points follow (CPO.assign_queue / get_available_adhoc_cp):
an ad-hoc truck is only put on a spot that is reservation-free for its whole planned stay (or,
without a plan, for the flat pausing_time_full approximation). Handing out any free spot let an
ad-hoc truck squat a spot whose holder arrived an hour later and found it taken.

The lot must carry: parking_spots, parking_spots_available, n_parking, n_parking_spots,
queue_spots_parking, n_queueing_parking, time_of_day, model, unique_id, cpo_informed_stops,
pausing_time_full_approximation, waiting_time_approx_parking. With a reservation schedule also
parking_reservation_controller and parking_reserved_queue.
"""
import heapq
import math

import numpy as np

from agents.parking_agent.scheduling_model.parking_reservation_controller import ParkingReservationController


def init_reservation_controller(lot, booking_logic) -> None:
    """Create the lot's parking reservation controller for its booking logic (the name of a
    ParkingReservationController, or 'no_reservation' for a lot without one). Needs
    lot.n_parking_spots, lot.time_of_day and lot.time_split_reservation_schedule [s]."""
    if booking_logic == 'no_reservation':
        return
    lot.parking_reservation_controller = ParkingReservationController.registry.get(booking_logic).for_lot(lot)
    # Set of (bet_id, spot_id) tuples for BETs with a confirmed reservation waiting to park
    lot.parking_reserved_queue = set()


def controller(lot):
    return getattr(lot, 'parking_reservation_controller', None)


def step(lot) -> None:
    """One timestep of a lot's parking side. Without a reservation controller the queue is served
    first come, first served; with one -- whichever booking logic created it -- reserved trucks
    are placed first and ad-hoc trucks fill the spots that stay free."""
    ctrl = controller(lot)
    if ctrl is None:
        lot.assign_spots()
        return
    time_idx = int(math.floor((lot.time_of_day - lot.start_time) / lot.time_split_reservation_schedule))
    # At the start of each new reservation time slot, clear spots held by wrong vehicles
    timestep_after_slot = lot.time_of_day - (ctrl.simulation_start_time + time_idx * ctrl.split_duration)
    if abs(timestep_after_slot - lot.dt) < lot.dt * 0.1:
        lot.reset_spot_reservation(time_idx)
    # Reserved BETs take priority; ad-hoc BETs fill remaining free spots
    lot.assign_reserved_spots(time_idx)
    lot.assign_spots()


def planned_block(lot, bet_agent) -> float:
    """How long a queued or arriving truck will hold a spot [s]: its planned stay when the lot is
    informed and a plan exists, else the flat approximation."""
    pcs = bet_agent.planned_charging_stop
    if lot.cpo_informed_stops and pcs.stop_duration is not None and pcs.stop_duration > 0.0:
        return float(pcs.stop_duration)
    return float(lot.pausing_time_full_approximation)


def occupant_remaining(lot, bet_agent) -> float:
    """Time [s] an occupant will still hold its spot, by its own plan (informed) or the approximation.

    A truck that reparked after charging serves its stop from plug-in (time_resting), not from
    the moment it took the spot (time_parking restarts at 0 on reparking), so its remaining
    time is measured the way bet_agent.parking() ends its stay.
    """
    duration = planned_block(lot, bet_agent)
    if getattr(bet_agent, 'reparked_after_charging', False):
        elapsed = bet_agent.hos_state.time_resting + bet_agent.charger_plugging_time[1]
    else:
        elapsed = bet_agent.hos_state.time_parking
    return max(duration - elapsed, 0.0)


def _gap_from_now(lot, ctrl, spot) -> float:
    """Reservation-free time [s] on a physically free spot from now, inf if nothing is booked ahead."""
    now = lot.time_of_day
    now_idx = ctrl.slot_index(now)
    if now_idx >= ctrl.n_split_actual:
        return 0.0
    if ctrl.reserved_flags[spot, now_idx]:
        return 0.0
    next_idx = ctrl._next_reserved_from(spot, now_idx, ctrl.schedule_version[spot])
    if next_idx >= ctrl.n_split_actual:
        return float('inf')
    return max(0.0, ctrl.slot_time(next_idx) - now)


def free_spot_for(lot, bet_agent, duration=None, preferred=None):
    """A physically free spot this truck may take now, or None.

    With a reservation schedule the spot must be reservation-free for `duration` (default: the
    truck's planned block) -- unless it is the truck's own booking (`preferred`, held by it now).
    """
    ctrl = controller(lot)
    if duration is None:
        duration = planned_block(lot, bet_agent)
    order = []
    if preferred is not None and preferred >= 0:
        order.append(int(preferred))
    order.extend(i for i, v in enumerate(lot.parking_spots) if v is None and i not in order)
    now = lot.time_of_day
    for spot in order:
        if lot.parking_spots[spot] is not None:
            continue
        if ctrl is None:
            return spot
        if spot == preferred and ctrl.holder_at(spot, now) == int(bet_agent.unique_id):
            return spot
        if ctrl.next_reservation_free_time(spot, now, duration) <= now:
            return spot
    return None


def assign_spots(lot) -> None:
    """Serve the parking queue from the free spots, respecting the reservation schedule.

    Without a schedule: first come, first served. With one: best-fit each queued truck (in FIFO
    order) into the tightest free spot whose reservation-free gap covers its whole planned stay,
    the parking counterpart of CPO.assign_queue; a truck that fits nowhere is skipped so a
    shorter-need truck behind it can still use a tighter gap.
    """
    queue = lot.queue_spots_parking
    if not queue or lot.parking_spots_available <= 0:
        return
    model = lot.model
    ctrl = controller(lot)

    if ctrl is None:
        while queue and lot.parking_spots_available > 0:
            bet_id = queue.popleft()
            bet_agent = model.bet_by_id.get(int(bet_id))
            if bet_agent is None:
                # Stale id: its BET has left the model. Already out of the deque; give back the
                # queue place it was still counted for, or n_queueing_parking never recovers.
                lot.n_queueing_parking -= 1
                continue
            free_spot = next((i for i, v in enumerate(lot.parking_spots) if v is None), None)
            if free_spot is None:
                queue.appendleft(bet_id)
                break
            model._logout_parking_lot_queue(parking_agent=lot, bet_agent=bet_agent)
            model._login_parking_lot(parking_agent=lot, bet_id=bet_id, spot_idx=free_spot)
        return

    free_spots = [i for i, v in enumerate(lot.parking_spots) if v is None]
    gaps = np.array([_gap_from_now(lot, ctrl, spot) for spot in free_spots], dtype=float)
    order = np.argsort(gaps)
    sorted_spots = [free_spots[i] for i in order]
    sorted_gaps = gaps[order]
    taken = [False] * len(sorted_spots)
    n_remaining = len(sorted_spots)

    stale = []
    for bet_id in list(queue):
        if n_remaining == 0:
            break
        bet_agent = model.bet_by_id.get(int(bet_id))
        if bet_agent is None:
            stale.append(bet_id)
            continue
        required = planned_block(lot, bet_agent)
        fit = next((i for i, t in enumerate(taken) if not t and sorted_gaps[i] >= required), None)
        if fit is None:
            continue
        taken[fit] = True
        n_remaining -= 1
        model._logout_parking_lot_queue(parking_agent=lot, bet_agent=bet_agent)
        model._login_parking_lot(parking_agent=lot, bet_id=int(bet_id), spot_idx=sorted_spots[fit])

    for bet_id in stale:
        while bet_id in queue:
            queue.remove(bet_id)
        lot.n_queueing_parking -= 1



def assign_reserved_spots(lot, time_idx) -> None:
    """Assign BETs from the reserved queue to their reserved spots."""
    ctrl = controller(lot)
    model = lot.model
    for spot_id in range(lot.n_parking_spots):
        if lot.parking_spots[spot_id] is not None:
            continue  # spot already occupied
        reservation = ctrl.reservation_schedule[spot_id, time_idx]
        if reservation['reserved'] != 1:
            continue
        vehicle_id = int(reservation['vehicle_id'])
        if vehicle_id == -1:
            continue
        if (vehicle_id, spot_id) in lot.parking_reserved_queue:
            bet_agent = model.bet_by_id.get(vehicle_id)
            if bet_agent is None:
                continue
            model._logout_parking_lot_reserved_queue(parking_agent=lot, bet_id=vehicle_id, spot_id=spot_id)
            model._login_parking_lot(parking_agent=lot, bet_id=vehicle_id, spot_idx=spot_id)


def update_waiting_queue_parking(lot) -> None:
    """Time-aware waiting-time estimate for the parking queue.

    Merge-simulates spot releases across the occupied spots so the estimate ticks down over the
    course of a break instead of resetting only when a spot is vacated. With cpo_informed_stops
    the lot reads each resting and queued truck's own planned stay, otherwise it assumes the flat
    pausing_time_full approximation for every one of them. A physically free spot can still be
    claimed by an upcoming reservation before an ad-hoc truck reaches it, so with a schedule the
    estimate is floored by the next reservation-free window per free spot.
    """
    if lot.n_parking_spots == 0:
        lot.waiting_time_approx_parking = float('inf')
        return
    ctrl = controller(lot)
    model = lot.model
    if lot.parking_spots_available > 0:
        if ctrl is None:
            lot.waiting_time_approx_parking = 0.0
        else:
            free_spot_ids = [i for i, v in enumerate(lot.parking_spots) if v is None]
            release_times = [
                ctrl.next_reservation_free_time(spot_id, lot.time_of_day, lot.pausing_time_full_approximation) - lot.time_of_day
                for spot_id in free_spot_ids
            ]
            lot.waiting_time_approx_parking = float(min(release_times)) if release_times else 0.0
        return

    remaining_times = []
    for bet_id in lot.parking_spots:
        if bet_id is None:
            continue
        bet_agent = model.bet_by_id.get(int(bet_id))
        if bet_agent is None:
            remaining_times.append(lot.pausing_time_full_approximation)
            continue
        remaining_times.append(occupant_remaining(lot, bet_agent))

    if not remaining_times:
        lot.waiting_time_approx_parking = 0.0
        return

    release_heap = list(remaining_times)
    heapq.heapify(release_heap)
    for bet_id in lot.queue_spots_parking:
        bet_agent = model.bet_by_id.get(int(bet_id)) if lot.cpo_informed_stops else None
        duration = planned_block(lot, bet_agent) if bet_agent is not None else lot.pausing_time_full_approximation
        free_time = heapq.heappop(release_heap)
        heapq.heappush(release_heap, free_time + duration)
    lot.waiting_time_approx_parking = float(release_heap[0])
