import numpy as np


# --- Previous implementation: HOS-break-vs-charging-limited branching model -------------------
# Kept for reference / rollback. Superseded by the active version below, which decouples
# pre-entry timing (pure HOS regulation, independent of battery/consumption/powertrain) from
# pre-entry SOC (pure distance/battery modulo cycle, independent of HOS) - see conversation with
# user for rationale: coupling the two meant every electric battery-capacity variant needed its
# own matched diesel reference run, and ICE trucks (zero consumption) needed special-casing to
# avoid dividing by zero.
#
# def calc_pre_route_stats(dist_before_entry, velocity, battery_energy, consumption_per_m, params):
#     """Compute pre-route SOC, driving time, and start-time-of-day offset for each BET
#     before it enters the simulation area. Vectorized over agents.
#
#     Returns (time_driving_before_entry, time_driving_total_before_entry, soc_at_entry,
#     time_global_spent_before_entry), each a list with one entry per agent.
#     """
#     soc_initial = params["soc_initial"]
#     pausing_time_full = params['pausing_time_full'] * 3600.0
#     soc_goal = params['soc_goal_charging_preprocess']
#     soc_min = params["soc_min_preprocess"]
#     delta_t = params['dt']
#
#     dist_all = np.asarray(dist_before_entry, dtype=float)
#     velocity = np.asarray(velocity, dtype=float)
#     battery_energy = np.asarray(battery_energy, dtype=float)
#     c = np.asarray(consumption_per_m, dtype=float)
#
#     t_day_s = params['driving_time_max_day'] * 3600.0
#     t_break_s = params['driving_time_max_without_break'] * 3600.0
#     t_overnight_s = params['overnight_time_break_min'] * 3600.0
#     t_threshold_overnight_s = params['time_threshold_overnight_break'] * 3600.0
#
#     d_day = velocity * t_day_s
#     d_break = velocity * t_break_s
#     d_charge_init = (soc_initial - soc_min) * battery_energy / c
#     d_charge_onroute = (soc_goal - soc_min) * battery_energy / c
#
#     # Strip full days from each distance; each full day ends with an overnight rest
#     n_full_days = np.floor(dist_all / d_day).astype(int)
#     time_global = n_full_days * (t_day_s + pausing_time_full + t_overnight_s)
#     dist = dist_all - n_full_days * d_day
#
#     n = len(dist)
#     td_before = np.zeros(n)
#     td_total = np.zeros(n)
#     tt_total = np.zeros(n)
#     soc_out = np.full(n, soc_initial)
#
#     nz = dist > 0.0
#
#     # Case A: break is limiting (d_break < d_charge_init)
#     A = nz & (d_break < d_charge_init)
#     A1 = A & (dist >= d_break)
#     A2 = A & (dist < d_break)
#
#     if A1.any():
#         after_break = dist[A1] - d_break[A1]
#         td_before[A1] = after_break / velocity[A1]
#         td_total[A1] = dist[A1] / velocity[A1]
#         tt_total[A1] = td_total[A1] + pausing_time_full
#         soc_out[A1] = soc_goal - after_break * c[A1] / battery_energy[A1]
#
#     if A2.any():
#         val = dist[A2] / velocity[A2]
#         td_before[A2] = val
#         td_total[A2] = val
#         tt_total[A2] = val
#         soc_out[A2] = soc_initial - dist[A2] * c[A2] / battery_energy[A2]
#
#     # Case B: charging is limiting (d_break >= d_charge_init)
#     B = nz & (d_break >= d_charge_init)
#     B1 = B & (dist < d_charge_init)
#     B2 = B & (dist >= d_charge_init)
#
#     if B1.any():
#         val = dist[B1] / velocity[B1]
#         td_before[B1] = val
#         td_total[B1] = val
#         tt_total[B1] = val
#         soc_out[B1] = soc_initial - dist[B1] * c[B1] / battery_energy[B1]
#
#     if B2.any():
#         d_lim = np.where(d_break[B2] >= d_charge_onroute[B2], d_charge_onroute[B2], d_break[B2])
#         sub = dist[B2] - d_charge_init[B2]
#         n_stops = (sub // d_lim).astype(int)
#         final_rem = sub - n_stops * d_lim
#         t_init = d_charge_init[B2] / velocity[B2]
#         td_before[B2] = final_rem / velocity[B2]
#         td_total[B2] = t_init + sub / velocity[B2]
#         tt_total[B2] = t_init + sub / velocity[B2] + (n_stops + 1) * pausing_time_full
#         soc_out[B2] = soc_goal - final_rem * c[B2] / battery_energy[B2]
#
#     td_before = np.round(td_before / delta_t) * delta_t
#     td_total = np.round(td_total / delta_t) * delta_t
#     tt_total = np.round(tt_total / delta_t) * delta_t
#     soc_out = np.clip(soc_out, 0.0, 1.0)
#
#     # When partial-day driving time is close to the daily maximum, an overnight
#     # rest is required before the vehicle can continue into the simulation area.
#     overnight_needed = nz & (td_total >= t_day_s - t_threshold_overnight_s)
#     tt_total = np.where(overnight_needed, tt_total + t_overnight_s, tt_total)
#
#     time_global = time_global + tt_total
#
#     return (
#         td_before.tolist(),
#         td_total.tolist(),
#         soc_out.tolist(),
#         time_global.tolist(),
#     )


def calc_pre_route_stats(dist_before_entry, velocity, battery_energy, consumption_per_m, params):
    """Compute pre-route SOC, driving time, and start-time-of-day offset for each BET
    before it enters the simulation area. Vectorized over agents.

    Timing and SOC are independent of each other here: timing is purely HOS-regulation-based
    (distance/velocity split by max driving-without-break and max driving-per-day limits, with
    an overnight rest where needed) and never touches battery/consumption, so it's identical
    across powertrains and battery capacities. Both limits are reduced by hos_margin_pre_route
    before being used as cycle lengths, so a truck entering near the top of its pre-route driving-
    /break-time cycle still has margin left before hitting the in-sim stuck thresholds
    (driving_time_without_break_max / driving_time_without_rest_max), mirroring soc_min_pre_route
    below. SOC is purely a distance/battery modulo-cycle
    calc (how far into the current charge cycle the truck is when it reaches the boundary),
    assuming every recharge tops up to soc_goal_charging (on-route stops) except the first
    charge cycle, which tops up to soc_first_leg instead (see below); soc_min_pre_route is the
    floor both cycle lengths are measured down to - kept above the in-sim planning floor
    (soc_min) so a truck entering near the bottom of its cycle still has margin left before
    the charging-stop planner's feasibility check (soc_at_station < soc_min) locks it out of
    every candidate stop.

    Only the truck's actual trip origin (n_full_days == 0, i.e. no full day has been stripped
    yet) is conditioned on destination_charging_enabled: it starts from soc_goal_charging_
    overnight if True (the truck's real-world destination/depot is assumed charging-capable), or
    from soc_initial otherwise (no charging assumed available there, so only the fixed
    soc_initial can be assumed). Every subsequent day (n_full_days >= 1) always starts from
    soc_goal_charging_overnight regardless of that setting, since its overnight rest happens
    somewhere along the route, not at the truck's origin/destination.

    consumption_per_m is 0 for ICE agents (their vehicle profile zeroes it out), which makes the
    charge-cycle length infinite via a division by zero - handled here as a vectorized calc (no
    per-row branching): dividing a positive number by zero correctly yields +inf in numpy, and
    np.mod(x, inf) correctly returns x unchanged (unlike a manual floor-based remainder, which
    hits 0 * inf = nan) - so ICE rows always land in the "first leg" branch below; their SOC is
    then explicitly snapped to 1.0 regardless of distance, since they have no real consumption
    to deplete it. Divide warnings are suppressed since +inf here is the intended, correct
    result, not an error.

    Returns (time_driving_before_entry, time_driving_total_before_entry, soc_at_entry,
    time_global_spent_before_entry), each a list with one entry per agent.
    """
    pausing_time_full = params['pausing_time_full'] * 3600.0
    soc_goal_charging_overnight = params['soc_goal_charging_overnight']
    soc_goal_charging = params['soc_goal_charging']
    soc_min_pre_route = params['soc_min_pre_route']
    soc_origin = soc_goal_charging_overnight if params.get('destination_charging_enabled', False) else params['soc_initial']
    delta_t = params['dt']

    dist_all = np.asarray(dist_before_entry, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    battery_energy = np.asarray(battery_energy, dtype=float)
    consumption = np.asarray(consumption_per_m, dtype=float)

    hos_margin_pre_route_s = params['hos_margin_pre_route'] * 3600.0
    hos_margin_pre_route_overnight_s = params['hos_margin_pre_route_overnight'] * 3600.0
    t_day_s_normal = params['driving_time_max_day'] * 3600.0
    t_day_s = t_day_s_normal - hos_margin_pre_route_overnight_s
    t_break_s = params['driving_time_max_without_break'] * 3600.0 - hos_margin_pre_route_s
    t_overnight_s = params['overnight_time_break_min'] * 3600.0
    t_threshold_overnight_s = params['time_threshold_overnight_break'] * 3600.0

    # Full days are stripped using the unmargined day length: the overnight margin only needs
    # to be reserved on the final (partial) day, right before entering the simulation area -
    # every earlier day is driven and rested normally.
    d_day = velocity * t_day_s_normal
    d_break = velocity * t_break_s

    # Strip full days from each distance; each full day ends with an overnight rest (and,
    # since that's also a recharge opportunity, resets the SOC cycle below to soc_goal_charging_
    # overnight) - only the final partial day's distance matters for both timing and SOC.
    n_full_days = np.floor(dist_all / d_day).astype(int)
    time_global_full_days = n_full_days * (t_day_s_normal + pausing_time_full + t_overnight_s)
    dist = dist_all - n_full_days * d_day

    n = len(dist)
    nz = dist > 0.0

    # --- Timing: pure HOS regulation, independent of battery/consumption/powertrain ---
    td_before = np.zeros(n)
    td_total = np.zeros(n)
    tt_total = np.zeros(n)

    past_break = nz & (dist >= d_break)
    within_break = nz & (dist < d_break)

    if past_break.any():
        # A pre-entry leg can span more than one break cycle (e.g. a long distance_before_entry
        # needing several 4.5h-minus-margin stretches) - strip as many full cycles as needed so
        # after_break is the true remainder since the truck's *last* break, not a stale leftover
        # from a stripped-but-uncounted earlier cycle.
        n_breaks_taken = np.floor(dist[past_break] / d_break[past_break])
        after_break = dist[past_break] - n_breaks_taken * d_break[past_break]
        td_before[past_break] = after_break / velocity[past_break]
        td_total[past_break] = dist[past_break] / velocity[past_break]
        tt_total[past_break] = td_total[past_break] + n_breaks_taken * pausing_time_full

    if within_break.any():
        val = dist[within_break] / velocity[within_break]
        td_before[within_break] = val
        td_total[within_break] = val
        tt_total[within_break] = val

    td_before = np.round(td_before / delta_t) * delta_t
    td_total = np.round(td_total / delta_t) * delta_t
    tt_total = np.round(tt_total / delta_t) * delta_t

    # When partial-day driving time is close to the daily maximum, an overnight
    # rest is required before the vehicle can continue into the simulation area.
    # That rest is taken at the boundary, so the truck enters on a fresh clock: both counters
    # restart, exactly as they do for every full day stripped above. Charging the 11 h to the
    # global clock while leaving the counters at their pre-rest value let trucks enter the area
    # already at (measured: 9.00 h) or just under the daily limit, where the stuck check fires
    # within a kilometre - 10 of 1000 agents entered in that state, 2 of them past the margin.
    overnight_needed = nz & (td_total >= t_day_s - t_threshold_overnight_s)
    tt_total = np.where(overnight_needed, tt_total + t_overnight_s, tt_total)
    td_before = np.where(overnight_needed, 0.0, td_before)
    td_total = np.where(overnight_needed, 0.0, td_total)

    time_global = time_global_full_days + tt_total

    ##SOC: pure distance/battery modulo cycle, independent of HOS
    # Only a true trip origin (no full day stripped yet) uses soc_origin; any day reached after a stripped full day always starts from soc_goal_charging_overnight
    soc_start_first_cycle = np.where(n_full_days == 0, soc_origin, soc_goal_charging_overnight)

    with np.errstate(divide='ignore', invalid='ignore'):
        d_charge_init = (soc_start_first_cycle - soc_min_pre_route) * battery_energy / consumption
        d_charge_onroute = (soc_goal_charging - soc_min_pre_route) * battery_energy / consumption

        first_leg = dist < d_charge_init
        d_rest = np.where(first_leg, dist, np.mod(dist - d_charge_init, d_charge_onroute))
        soc_start_of_leg = np.where(first_leg, soc_start_first_cycle, soc_goal_charging)
        soc_out = soc_start_of_leg - d_rest * consumption / battery_energy
        soc_out = np.where(consumption == 0, 1.0, soc_out)

    soc_out = np.clip(soc_out, 0.0, 1.0)

    return (
        td_before.tolist(),
        td_total.tolist(),
        soc_out.tolist(),
        time_global.tolist(),
    )
