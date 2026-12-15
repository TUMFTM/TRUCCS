import numpy as np

def calc_pre_route_stats(dist_before_entry, velocity, battery_energy, consumption_per_m, params):
    """Compute the state of each truck at the moment it enters the simulation area.

    The part of a tour that lies before the simulation area is not simulated. This function estimates what happened on it: how long the truck has been driving, how much time has passed since departure and how much charge is left. It is vectorized over agents.

    Timing and SOC are calculated independently of each other:
    * Timing follows the hours-of-service rules only. Full driving days are stripped first, each followed by a full break and an overnight rest. The remaining distance is split into stretches of at most ``driving_time_max_without_break``, each followed by a full break. If the remaining driving time comes within ``time_threshold_overnight_break`` of the daily limit, the truck takes an overnight rest at the boundary and enters with both driving clocks at zero. Both limits are shortened by their margin (``hos_margin_pre_route``, ``hos_margin_pre_route_overnight``) on the final day only, so that a truck does not enter right at a limit. All times are rounded to multiples of ``dt``.
    * SOC follows distance and battery size only. The truck drives each charge down to ``soc_min_pre_route`` and recharges to ``soc_goal_charging``. The first charge of the final day starts from ``soc_goal_charging_overnight`` if a full day was stripped before it. Otherwise the truck is still on its first day and starts from ``soc_goal_charging_overnight`` if ``destination_charging_enabled`` is set, else from ``soc_initial``.

    Agents with a consumption of zero (combustion trucks) always enter with an SOC of 1.0.

    Args:
        dist_before_entry: Distance driven before entering the simulation area, one value per agent, in metres.
        velocity: Average driving velocity before entry, one value per agent, in metres per second.
        battery_energy: Battery capacity, one value per agent, in the energy unit used by ``consumption_per_m``.
        consumption_per_m: Energy consumption per metre, one value per agent. Zero for combustion trucks.
        params: Model parameters. Reads ``dt`` (seconds), the SOC values ``soc_initial``, ``soc_goal_charging``, ``soc_goal_charging_overnight`` and ``soc_min_pre_route`` (fractions between 0 and 1), the durations ``pausing_time_full``, ``driving_time_max_day``, ``driving_time_max_without_break``, ``overnight_time_break_min``, ``time_threshold_overnight_break``, ``hos_margin_pre_route`` and ``hos_margin_pre_route_overnight`` (hours), and the optional flag ``destination_charging_enabled`` (default False).

    Returns:
        A tuple of four lists with one entry per agent:
        * Driving time since the last break at entry, in seconds.
        * Driving time of the current day at entry, in seconds.
        * SOC at entry, as a fraction between 0 and 1.
        * Total time elapsed between departure and entry, including breaks and rests, in seconds.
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

    # Full days are stripped using the unmargined day length: the overnight margin only needs to be reserved on the final (partial) day, right before entering the simulation area - every earlier day is driven and rested normally.
    d_day = velocity * t_day_s_normal
    d_break = velocity * t_break_s

    # Strip full days from each distance; each full day ends with an overnight rest (and, since that's also a recharge opportunity, resets the SOC cycle below to soc_goal_charging_ overnight) - only the final partial day's distance matters for both timing and SOC.
    n_full_days = np.floor(dist_all / d_day).astype(int)
    time_global_full_days = n_full_days * (t_day_s_normal + pausing_time_full + t_overnight_s)
    dist = dist_all - n_full_days * d_day

    n = len(dist)
    nz = dist > 0.0

    # Timing: pure HOS regulation, independent of battery/consumption/powertrain
    td_before = np.zeros(n)
    td_total = np.zeros(n)
    tt_total = np.zeros(n)

    past_break = nz & (dist >= d_break)
    within_break = nz & (dist < d_break)

    if past_break.any():
        # Strip as many full break cycles as needed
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

    # When partial-day driving time is close to the daily maximum, an overnight rest is required before the vehicle can continue into the simulation area
    # That rest is taken at the boundary and time driving reset to 0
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
