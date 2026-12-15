
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import ChargerType, BreakType
from utils.virtual_corridor import is_virtual_station_id

class BETPlanningUtils:
    def __init__(self, agent):
        self.model = agent.model
        self.agent = agent
        pass

    def calculate_break_energy_min(self, soc_at_cpo):
        """Return the minimum energy needed to charge from soc_at_cpo to the charging goal SOC."""
        soc_needed = self.agent.soc_goal_charging - soc_at_cpo
        if soc_needed < 0:
            soc_needed = 0
        energy_needed = soc_needed * self.agent.vehicle_class.battery_energy_netto
        return energy_needed
    
    def calculate_break_energy_max(self, soc_at_cpo):
        """Return the maximum energy that could be charged from soc_at_cpo to a full battery."""
        soc_needed = 1.0 - soc_at_cpo
        if soc_needed < 0:
            soc_needed = 0
        energy_needed = soc_needed * self.agent.vehicle_class.battery_energy_netto
        return energy_needed

    def calculate_break_power_max(self, charger_type, station_id=None):
        """Return the vehicle's maximum accepted charging power for the given charger type,
        capped by the station's installed nameplate power for that type if station_id is given
        (e.g. the vehicle's rated LPC power can exceed what a CPO's LPC chargers actually deliver)."""
        if charger_type == ChargerType.ccs:
            power_max = self.agent.vehicle_class.charging_power_max[ChargerType.ccs.value]
        elif charger_type == ChargerType.mcs:
            power_max = self.agent.vehicle_class.charging_power_max[ChargerType.mcs.value]
        elif charger_type == ChargerType.lpc:
            power_max = self.agent.vehicle_class.charging_power_max[ChargerType.lpc.value]
        else:
            return None

        if station_id is not None and (self.model.cpo_by_id is not None or is_virtual_station_id(station_id)):
            if is_virtual_station_id(station_id):
                # Virtual corridor row (utils.virtual_corridor): the model's shared stand-in station.
                station_agent = self.model.virtual_station
            else:
                station_agent = self.model.cpo_by_id.get(station_id)
            if station_agent is not None:
                if charger_type == ChargerType.ccs:
                    power_max = min(power_max, station_agent.ccs_power_max)
                elif charger_type == ChargerType.mcs:
                    power_max = min(power_max, station_agent.mcs_power_max)
                elif charger_type == ChargerType.lpc:
                    power_max = min(power_max, station_agent.lpc_power_max)

        return power_max

    def calculate_break_duration_power(self, charging_power_max, charger_type, pausing_goal, soc_at_cpo, soc_target=None, break_type=None):
        """Compute required reservation duration and average charging power from SOC deficit and break regulation.

        soc_target overrides the SOC this stop charges towards. Without it the target is the agent's global soc_goal_charging_stop(_overnight), which is what a break of this length is generally aimed at -- but a planner that decides a target per stop needs the reservation sized to *its* target, or the window it books is for a different amount of energy than the plan it came from assumed.

        `pausing_goal <= 0.0` means there is no break to observe at all - a pure charging stop (StopType.charging_only / BreakType.no_break). Such a stop lasts exactly as long as the charge takes, so the charging time is not capped and the returned break_time *is* the charging duration.

        `break_type` is the break this stop actually takes. It only decides whether the onroute reservation buffer applies; passing None keeps the legacy behaviour of reading it off
        self.agent.planned_charging_stop, which for a reservation request is the *previous* stop's break type rather than the one being requested.
        """

        no_break_stop = pausing_goal <= 0.0

        stop_soc_target = self.agent.soc_limits.soc_goal_charging_stop if pausing_goal < self.agent.pausing_regulation.rest_time_full else self.agent.soc_limits.soc_goal_charging_stop_overnight
        if soc_target is not None and soc_target > soc_at_cpo:
            stop_soc_target = soc_target

        if no_break_stop or self.agent.enable_extended_stops:
            # The break can be elongated to allow the full charging duration, so there is no time cap on reaching stop_soc_target
            max_charging_time = None
        else:
            # The break duration is fixed to pausing_goal, so charging can only happen for the portion of it
            # not spent plugging in/out. Capping the simulated charging time here keeps delta_soc_charging_event
            # consistent with what charging_onroute_finish_check actually delivers during the real stop, instead
            # of assuming the full target SOC is always reached regardless of break length.
            max_charging_time = max(0.0, pausing_goal - self.agent.charger_plugging_time[0] - self.agent.charger_plugging_time[1])
        
        charging_duration, charging_avg_power_w, energy_cum_wh, delta_soc_charging_event = self.charging_time_from_power_curve(soc_start=soc_at_cpo, soc_target=stop_soc_target, charging_power=charging_power_max, charger_type=charger_type, timestep=self.agent.dt, max_time=max_charging_time)
        charging_duration_total = charging_duration + self.agent.charger_plugging_time[0] + self.agent.charger_plugging_time[1]  # in seconds

        # # Check preferred break duration
        # if charging_duration_total < pausing_goal:
        #     charging_duration_total = pausing_goal

        # If charge stop is onroute, add buffer time to the reservation duration. A pure charging
        # stop is on-route too, so it takes the buffer as well -- but only when the caller states
        # the break type, since the legacy fallback reads a break type belonging to a different
        # stop and must keep behaving exactly as before.
        if break_type is not None:
            onroute_break_types = [BreakType.no_break, BreakType.onroute_full_break, BreakType.onroute_split_first, BreakType.onroute_split_second]
            buffer_break_type = break_type
        else:
            onroute_break_types = [BreakType.onroute_full_break, BreakType.onroute_split_first, BreakType.onroute_split_second]
            buffer_break_type = self.agent.planned_charging_stop.break_type
        if self.agent.bet_behavior.reservation_system.enabled and buffer_break_type in onroute_break_types:
            charging_duration_total += self.agent.reservation_duration_buffer

        if no_break_stop:
            # No break to observe: the stop is exactly as long as the charge takes.
            break_time = charging_duration_total
        elif self.agent.enable_extended_stops:
            # For elongated stops, we want to ensure that the stop duration is long enough to allow for the full charging duration if needed, as the BET can charge during the break
            break_time = max(charging_duration_total, pausing_goal)
        else:
            # For non-elongated stops, the stop time is the minimum of the charging duration and the pausing goal, as the BET can charge during the break but cannot extend the break duration if the charging duration exceeds the pausing goal
            break_time = pausing_goal
        return break_time, charging_duration_total, charging_avg_power_w, energy_cum_wh, delta_soc_charging_event


    def charging_time_from_power_curve(self, soc_start: float, soc_target: float, charging_power: float, charger_type, timestep: float, max_time: float = None) -> tuple[float, float, float, float]:
        """Simulate CC-CV charging from soc_start to soc_target and return time, average power, and energy charged.

        If `max_time` is given, the simulation stops there even if soc_target has not been reached yet, so
        delta_soc_charging_event reflects what a break of that length can actually deliver, instead of always
        assuming a full recharge to soc_target regardless of how much time is actually available for charging.

        The actual outer-timestep loop lives on the agent's battery_model (see each concrete
        BatteryModel*'s numba-fused charging_time_from_power_curve override in battery_model.py)
        so each battery model can provide its own fast path; this method just prepares the
        threshold/cap that are the same regardless of which one is configured.
        """
        # Near soc_target the CV tail current (and thus delta_soc per step) asymptotically approaches zero,
        # so waiting for the gap to close below 1e-6 can take an unbounded number of iterations. Use the same
        # near-target threshold that bet_agent.py already applies when stopping the real-time charging process,
        # to guarantee this loop terminates.
        soc_threshold = self.agent.battery_class.soc_threshold_charging_stop
        if not soc_threshold or soc_threshold <= 0:
            soc_threshold = 1e-6

        # Hard safety cap: even with the threshold above, a near-flat CV tail can still shrink delta_soc to a
        # tiny-but-nonzero value that would take an impractical number of steps to close the last sliver of the
        # gap. No real charging stop plan should ever need longer than a day, so bail out and treat the SOC
        # reached by then as the outcome rather than looping indefinitely.
        max_time_needed = 24 * 3600.0
        if max_time is not None:
            max_time_needed = min(max_time_needed, max_time)

        return self.agent.battery_model.charging_time_from_power_curve(
            soc_start, soc_target, charging_power, charger_type, timestep,
            self.agent.battery_model_substeps, soc_threshold, max_time_needed)