import numpy as np


def calc_pre_route_stats(dist_before_entry, velocity, battery_energy, consumption_per_m, params):
    """Compute pre-route SOC, driving time, and start-time-of-day offset for each BET
    before it enters the simulation area. Vectorized over agents.

    Returns (time_driving_before_entry, time_driving_total_before_entry, soc_at_entry,
    time_global_spent_before_entry), each a list with one entry per agent.
    """
    soc_initial = params["soc_initial"]
    pausing_time_full = params['pausing_time_full'] * 3600.0
    soc_goal = params['soc_goal_charging_preprocess']
    soc_min = params["soc_min_preprocess"]
    delta_t = params['dt']

    dist_all = np.asarray(dist_before_entry, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    battery_energy = np.asarray(battery_energy, dtype=float)
    c = np.asarray(consumption_per_m, dtype=float)

    t_day_s = params['driving_time_max_day'] * 3600.0
    t_break_s = params['driving_time_max_without_break'] * 3600.0
    t_overnight_s = params['overnight_time_break_min'] * 3600.0
    t_threshold_overnight_s = params['time_threshold_overnight_break'] * 3600.0

    d_day = velocity * t_day_s
    d_break = velocity * t_break_s
    d_charge_init = (soc_initial - soc_min) * battery_energy / c
    d_charge_onroute = (soc_goal - soc_min) * battery_energy / c

    # Strip full days from each distance; each full day ends with an overnight rest
    n_full_days = np.floor(dist_all / d_day).astype(int)
    time_global = n_full_days * (t_day_s + pausing_time_full + t_overnight_s)
    dist = dist_all - n_full_days * d_day

    n = len(dist)
    td_before = np.zeros(n)
    td_total = np.zeros(n)
    tt_total = np.zeros(n)
    soc_out = np.full(n, soc_initial)

    nz = dist > 0.0

    # Case A: break is limiting (d_break < d_charge_init)
    A = nz & (d_break < d_charge_init)
    A1 = A & (dist >= d_break)
    A2 = A & (dist < d_break)

    if A1.any():
        after_break = dist[A1] - d_break[A1]
        td_before[A1] = after_break / velocity[A1]
        td_total[A1] = dist[A1] / velocity[A1]
        tt_total[A1] = td_total[A1] + pausing_time_full
        soc_out[A1] = soc_goal - after_break * c[A1] / battery_energy[A1]

    if A2.any():
        val = dist[A2] / velocity[A2]
        td_before[A2] = val
        td_total[A2] = val
        tt_total[A2] = val
        soc_out[A2] = soc_initial - dist[A2] * c[A2] / battery_energy[A2]

    # Case B: charging is limiting (d_break >= d_charge_init)
    B = nz & (d_break >= d_charge_init)
    B1 = B & (dist < d_charge_init)
    B2 = B & (dist >= d_charge_init)

    if B1.any():
        val = dist[B1] / velocity[B1]
        td_before[B1] = val
        td_total[B1] = val
        tt_total[B1] = val
        soc_out[B1] = soc_initial - dist[B1] * c[B1] / battery_energy[B1]

    if B2.any():
        d_lim = np.where(d_break[B2] >= d_charge_onroute[B2], d_charge_onroute[B2], d_break[B2])
        sub = dist[B2] - d_charge_init[B2]
        n_stops = (sub // d_lim).astype(int)
        final_rem = sub - n_stops * d_lim
        t_init = d_charge_init[B2] / velocity[B2]
        td_before[B2] = final_rem / velocity[B2]
        td_total[B2] = t_init + sub / velocity[B2]
        tt_total[B2] = t_init + sub / velocity[B2] + (n_stops + 1) * pausing_time_full
        soc_out[B2] = soc_goal - final_rem * c[B2] / battery_energy[B2]

    td_before = np.round(td_before / delta_t) * delta_t
    td_total = np.round(td_total / delta_t) * delta_t
    tt_total = np.round(tt_total / delta_t) * delta_t
    soc_out = np.clip(soc_out, 0.0, 1.0)

    # When partial-day driving time is close to the daily maximum, an overnight
    # rest is required before the vehicle can continue into the simulation area.
    overnight_needed = nz & (td_total >= t_day_s - t_threshold_overnight_s)
    tt_total = np.where(overnight_needed, tt_total + t_overnight_s, tt_total)

    time_global = time_global + tt_total

    return (
        td_before.tolist(),
        td_total.tolist(),
        soc_out.tolist(),
        time_global.tolist(),
    )
