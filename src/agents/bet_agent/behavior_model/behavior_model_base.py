import sys
import os
from abc import ABC

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.bet_agent.planning_model.bet_planning_utils import BETPlanningUtils
from utils.enums import BETActivityGoal, BETActivity, ChargerType, StopType, ChargeStopPlanning
from utils.enums import BreakType, BETReservationPolicy
from utils.hos_breaks import break_pause_s
from utils.registry import Pluggable, Registry

class BehaviorModelBase(Pluggable, ABC):
    # Behavior models (how the truck asks for a charge point or parking spot on arrival),
    # selected with the config key bet_behavior_model; 'planner_default' takes the planner's
    # own default. A subclass with a `name` in a file of this folder is selectable under that
    # name (see utils/registry.py).
    registry = Registry('bet_behavior_model', 'agents/bet_agent/behavior_model')

    def __init__(self, agent):
        self.model = agent.model
        self.agent = agent
        self.bet_planning_utils = BETPlanningUtils(agent)
        pass

    # def step_behavior_model(self) -> None:
    #     """Execute one simulation step: drive, charge, queue, or rest based on current activity."""
    #     raise NotImplementedError("Subclasses must implement this method.")

    def step_behavior_model(self) -> None:
        """Execute one rule-based simulation step: drive, charge, queue, or rest based on current activity."""
        if self.agent.activity == BETActivity.waiting_for_start and self.agent.activity_goal == BETActivityGoal.driving:
            self._check_start_of_tour()

        elif self.agent.activity == BETActivity.driving:
            self._do_driving_step()
            return

        elif self.agent.activity == BETActivity.arrived_cpo or self.agent.activity == BETActivity.arrived_parking:
            # Safety net. These states are meant to be consumed in the tick that raises them (see
            # _handle_station_arrival), so reaching them here means some path ended a tick without
            # dispatching. Without this branch that is unrecoverable: the agent idles in place for
            # the rest of the run, invisible to every counter. Retrying the dispatch turns such a
            # slip into a one-tick delay instead.
            self._handle_station_arrival()
            return

        elif self.agent.activity == BETActivity.prepare_driving and self.agent.activity_goal == BETActivityGoal.driving:
            self._do_prepare_driving_step()
            return

        elif self.agent.activity == BETActivity.prepare_charging and self.agent.activity_goal == BETActivityGoal.onroute_break:
            self._do_prepare_charging_step(set_activity=BETActivity.charging, soc_goal_stop=self.agent.soc_limits.soc_goal_charging_stop)
            return

        elif self.agent.activity == BETActivity.prepare_charging_overnight and self.agent.activity_goal == BETActivityGoal.overnight_break:
            self._do_prepare_charging_step(set_activity=BETActivity.charging_overnight, soc_goal_stop=self.agent.soc_limits.soc_goal_charging_stop_overnight)
            return
            
        elif self.agent.activity == BETActivity.resting_after_charging or self.agent.activity == BETActivity.overnight_resting_after_charging:
            self._do_resting_after_charging_step()
            return
        
        elif self.agent.activity == BETActivity.parking_after_charging:
            self._do_parking_after_charging_step()
            return
        
        elif self.agent.activity == BETActivity.queueing or self.agent.activity == BETActivity.queueing_overnight:
            self._do_queueing_step()
            return
        
        elif self.agent.activity == BETActivity.parking:
            self.parking()
            return
        
        elif self.agent.activity == BETActivity.charging and self.agent.activity_goal == BETActivityGoal.onroute_break:
            if self.agent.planned_charging_stop.soc_goal_charging > 0.0:
                self.charging(self.agent.break_stats.station_id, self.agent.planned_charging_stop.soc_goal_charging)
            else:
                self.charging(self.agent.break_stats.station_id, self.agent.soc_limits.soc_goal_charging_stop)
            return
        
        elif self.agent.activity == BETActivity.charging_overnight and self.agent.activity_goal == BETActivityGoal.overnight_break:
            if self.agent.planned_charging_stop.soc_goal_charging > 0.0:
                self.charging(self.agent.break_stats.station_id, self.agent.planned_charging_stop.soc_goal_charging)
            else:
                self.charging(self.agent.break_stats.station_id, self.agent.soc_limits.soc_goal_charging_stop_overnight)
            return
        
        elif self.agent.activity == BETActivity.driving_to_station:
            self.drive_to_station()
            return
        
        elif self.agent.activity == BETActivity.driving_from_station:
            self.drive_from_station()
            return
        
        elif self.agent.activity == BETActivity.arrived_depot and self.agent.activity_goal == BETActivityGoal.parking:
            return
        
        elif self.agent.activity == BETActivity.arrived_destination and self.agent.activity_goal == BETActivityGoal.parking:
            return
        
        elif self.agent.activity == BETActivity.arrived_depot and self.agent.activity_goal == BETActivityGoal.idle:
            if self.agent.hos_state.time_idling == 0.0:
                # Reset the charge stop planning after arriving at the charge stop
                self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            self.agent.activity = BETActivity.idle
            self.idle()
            return
        
        elif self.agent.activity == BETActivity.idle:
            self.idle()
            return
        
        else:
            # Nothing above matched this (activity, activity_goal) pair. The agent can only idle,
            # and it will do so on every following tick too, since idling changes neither field --
            # survivable for a truck standing on the road, terminal for one still plugged in: that
            # charge point stays CPAvailability.occupied for the rest of the run and no path can
            # release it. Report it once per agent instead of losing the capacity in silence, which
            # is how 208 BETs each held a charger for tens of hours in the 15% run before
            # _login_charge_point started refusing connections for non-charging activity goals.
            if (self.agent.break_stats.charger_type_connected != ChargerType.none
                    and not getattr(self.agent, '_unhandled_state_reported', False)):
                self.agent._unhandled_state_reported = True
                print(f"BET {self.agent.unique_id}: unhandled activity={self.agent.activity.name} / "
                      f"activity_goal={self.agent.activity_goal.name} while connected to station "
                      f"{self.agent.break_stats.station_id} cp {self.agent.break_stats.cp_id_connected} "
                      f"-- the charge point cannot be released from this state.")
            self.idle()
            return


    def _check_start_of_tour(self) -> None:
        # Initial start of the agent's tour
        self.agent.activity = BETActivity.driving
        self.agent.driving_function.drive()
        # print(f"BET agent {self.unique_id} at time {self.time_of_day}: activity {self.activity}, soc {self.soc:.2f}, time driving {self.time_driving/3600:.2f}h, total day driving time {self.total_day_driving_time/3600:.2f}h.")

        # A stop can lie within the first tick of the tour (a CPO a few hundred metres from the
        # origin). Once the arrival has been dispatched the agent is in driving_to_station or
        # queueing, and the tick has to end there, as it does in _do_driving_step. Running
        # replanning_step on top used to reset the plan (the station's published wait had
        # just crossed waiting_duration_max) while charging_stop_planning_step refused to plan
        # again because the activity was no longer driving; the truck then finished its detour
        # leg with an empty plan and asked for station -1 on every tick until the end of the run
        # (5 trucks in ITEC run 179, one per affected tour, counted neither arrived nor stuck).
        if self._handle_station_arrival():
            return

        # Check if it is necessary to replan the charging stop
        if self.agent.allow_charging_stop_replanning and (self.agent.time_of_day - self.agent.time_last_replanning >= self.agent.charging_stop_replanning_frequency):
            self.agent.bet_behavior.plan_supervisor.replanning_step()
        return

    def _handle_station_arrival(self) -> bool:
        """Dispatch an arrived_cpo / arrived_parking state on to the next real activity.

        Both states are transient by design: drive() / drive_to_station() raise them the instant the
        agent reaches a planned stop, and they are expected to be consumed within the same tick.
        They are not activities the agent can sit in -- step_behavior_model's dispatch has no branch
        for either, so a tick that ends in one of them falls through to the trailing `else`, idles,
        and does so again on every following tick: the agent never drives again, is never removed,
        and is counted by neither n_arrived nor any stuck counter. Consuming them is therefore done
        here, from one place, so the inline calls after driving and the top-level safety-net branch
        in step_behavior_model cannot drift apart.

        Returns True if the agent was in one of the two arrival states.
        """
        if self.agent.activity == BETActivity.arrived_cpo:
            if self.agent.calculate_detour:
                self.agent.activity = BETActivity.driving_to_station
                self.drive_to_station()
            else:
                if self.agent.bet_behavior.reservation_system.enabled and self.agent.planned_charging_stop.cp_id != -1:
                    self.register_reserved_cp(self.agent.planned_charging_stop.station_id)
                elif self.agent.activity_goal == BETActivityGoal.onroute_break:
                    self.request_cp(self.agent.planned_charging_stop.station_id)
                elif self.agent.activity_goal == BETActivityGoal.overnight_break:
                    self.request_cp_overnight(self.agent.planned_charging_stop.station_id)
            return True

        if self.agent.activity == BETActivity.arrived_parking:
            if self.agent.calculate_detour:
                self.agent.activity = BETActivity.driving_to_station
                self.drive_to_station()
            else:
                self.request_parking_lot_spot(self.agent.planned_charging_stop.station_id)
            return True

        return False

    def _do_driving_step(self) -> None:
        self.agent.driving_function.drive()
        # print(f"BET agent {self.unique_id} at time {self.time_of_day}: activity {self.agent.activity}, soc {self.agent.soc:.2f}, time driving {self.agent.time_driving/3600:.2f}h, total day driving time {self.agent.total_day_driving_time/3600:.2f}h.")
        if self._handle_station_arrival():
            return

        # Check if it is necessary to replan the charging stop
        if self.agent.allow_charging_stop_replanning and (self.agent.time_of_day - self.agent.time_last_replanning >= self.agent.charging_stop_replanning_frequency):
            # Check if BET can reach the CPO in time with current velocity prediction
            self.agent.bet_behavior.plan_supervisor.replanning_step()
        # if not self.check_replanning_step and self.allow_charging_stop_replanning:
            # if self.planned_charging_stop.reservation_start - self.time_of_day <= self.charging_stop_reachability_time_threshold_check:
            #     # Check if BET can reach the CPO in time with current velocity prediction
            #     self.replanning_step()
            #     self.time_last_replanning = self.time_of_day
            #     self.check_replanning_step = True
        return

    def _do_prepare_driving_step(self) -> None:
        if self.agent.hos_state.time_idling < self.agent.charger_plugging_time[1]:
            if getattr(self.agent, "turnoff_cp", True):
                self.agent.hos_state.time_charging = 0.0
                self.model._turn_off_charge_point(bet_agent=self.agent, cpo_agent_id=self.agent.break_stats.station_id, cp_connected=self.agent.break_stats.cp_id_connected)
            self.idle()
            self.resting()
        else:
            if self.agent.break_stats.station_id != -1:
                # Avoid the case, where the BET already left the CP
                self.model._logout_charge_point(self.agent, cpo_agent_id=self.agent.break_stats.station_id, cp_connected=self.agent.break_stats.cp_id_connected)

            self.agent.hos_state.reset_after_break(self._credited_break_type())

            if self.agent.calculate_detour:
                self.agent.activity = BETActivity.driving_from_station
                self.drive_from_station()
            else:
                self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
                self.agent.activity = BETActivity.driving
                self.agent.driving_function.drive()
        return
    
    def _credited_break_type(self):
        """The break this stop is credited with, checked against the time actually rested.

        reset_after_break takes the planned break type on trust, and nothing else compares the rest
        a truck really took with the regulation pause that type stands for. That is harmless as
        long as every stop runs its planned length, but a stop can end early -- a reserved window
        that closes, an occupant moved on by remove_immediately -- and then the clocks were reset
        for a break the driver never had.

        The planned credit stands; the mismatch is only counted and reported at the end of the
        run.

        time_resting runs from plug-in (prepare_charging zeroes it) or from the start of parking.
        The unplugging time is added on top because that is how every leave check measures a stay
        (`time_resting + charger_plugging_time[1] >= stop_duration`), and it cannot be assumed to
        be inside time_resting already: time_idling is not reset on entering prepare_driving, so a
        truck that idled while resting after its charge skips the unplugging wait altogether and
        departs with time_resting exactly that much short of stop_duration. Judged without it,
        every such stop reads as cut short (measured: 56 % of all credited breaks, each by exactly
        the unplugging time). One timestep of tolerance absorbs the tick granularity.
        """
        agent = self.agent
        planned = agent.planned_charging_stop.break_type
        if not isinstance(planned, BreakType) or planned == BreakType.no_break:
            return planned
        regulation = agent.pausing_regulation
        rested = agent.hos_state.time_resting + agent.charger_plugging_time[1] + agent.dt
        self.model.n_break_credit_checks += 1
        if rested >= break_pause_s(planned, regulation):
            return planned
        self.model.n_break_credit_short += 1
        return planned

    def _do_prepare_charging_step(self, set_activity, soc_goal_stop) -> None:
        # Charging preperation represents time needed for plugging in the charger etc.
        if self.agent.hos_state.time_idling < self.agent.charger_plugging_time[0]:
            if getattr(self.agent, "login_cp", True):
                self.agent.hos_state.prepare_charging()
                self.agent.login_cp = False
            self.idle()
            self.resting()
        else:
            self.agent.hos_state.start_charging()
            self.agent.activity = set_activity #BETActivity.charging
            self.charging(self.agent.break_stats.station_id, soc_goal_stop)
        return

    def _do_resting_after_charging_step(self) -> None:
        if (self.agent.hos_state.time_resting + self.agent.charger_plugging_time[1]) < self.agent.planned_charging_stop.stop_duration:
            if getattr(self.agent, "turnoff_cp", True):
                self.model._turn_off_charge_point(bet_agent=self.agent, cpo_agent_id=self.agent.break_stats.station_id, cp_connected=self.agent.break_stats.cp_id_connected)
                self.agent.hos_state.time_charging = 0.0
            self.resting()
            self.idle()
        else:
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.prepare_driving
        return

    def _do_parking_after_charging_step(self) -> None:
        # Check if charger plugging out time is over
        if self.agent.hos_state.time_idling < self.agent.charger_plugging_time[1]:
            if getattr(self.agent, "turnoff_cp", True):
                self.agent.hos_state.time_charging = 0.0
                self.model._turn_off_charge_point(bet_agent=self.agent, cpo_agent_id=self.agent.break_stats.station_id, cp_connected=self.agent.break_stats.cp_id_connected)
            self.idle()
            self.resting()
        elif self.agent.hos_state.time_resting < self.agent.planned_charging_stop.stop_duration:
            # When charger was plugged out successfully, the BET moves to the parking activity, where it can continue the resting time until the pausing goal is reached, before it prepares for driving again
            if self.agent.break_stats.cp_id_connected != -1:
                # Avoid the case, where the BET already left the CP
                station_id_at_parking = self.agent.break_stats.station_id
                self.model._logout_charge_point(self.agent, cpo_agent_id=self.agent.break_stats.station_id, cp_connected=self.agent.break_stats.cp_id_connected)
                self.agent.break_stats.station_id = station_id_at_parking
                cpo_agent = self.model.cpo_by_id.get(self.agent.break_stats.station_id)
                if cpo_agent is not None:
                    # The spot must also be reservation-free for the rest still owed.
                    remaining_rest = max(0.0, self.agent.planned_charging_stop.stop_duration - self.agent.hos_state.time_resting)
                    free_spot = self.model._free_parking_spot_for(cpo_agent.unique_id, self.agent, duration=remaining_rest)
                    if free_spot is not None:
                        # _login_parking_lot hands the BET over to the generic parking activity
                        self.agent.reparked_after_charging = self.model._login_parking_lot(
                            parking_agent=cpo_agent, bet_id=self.agent.unique_id, spot_idx=free_spot)
            self.parking()
        else:
            cpo_agent = self.model.cpo_by_id.get(self.agent.break_stats.station_id)
            if cpo_agent is not None:
                self.model._logout_parking_lot(parking_agent=cpo_agent, bet_agent=self.agent)
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.prepare_driving
        return

    def _do_queueing_step(self) -> None:
        if getattr(self.agent, "login_queue", True):  # Check if first step after checkin in at queue and reset the time driving
            self.agent.hos_state.time_queueing = 0.0
            self.agent.login_queue = False
        self.queueing()
        return

    # ======================================================================================
    # State handlers: the per-tick body of each FSM state the dispatcher above selects.
    # Moved here from bet_agent.py; `self.agent` is the truck whose state they advance.
    # ======================================================================================

    def charging(self, station_id, soc_goal_stop) -> None:
        """Charge the battery for one timestep during an on-route or overnight stop and update SOC and power."""
        if station_id == -1:
            return

        cpo_agent = self.agent.model.cpo_by_id.get(station_id)
        cp_connected = self.agent.break_stats.cp_id_connected
        max_charging_power_cp = cpo_agent.charge_points[cp_connected].power_is
        self.agent.charging_power, c_rate, delta_soc = self.agent.battery_model.battery_charging(max_charging_power_cp, self.agent.soc, soc_goal_stop, self.agent.break_stats.charger_type_connected, self.agent.dt, self.agent.battery_model_substeps)
        self.agent.soc += delta_soc
        # The battery took (practically) nothing although the charge point offered power: the pack
        # sits at its voltage limit and can never reach soc_goal_stop (e.g. the C-rate model stalls
        # at ~97.5 % against a 98 % overnight goal). Without this the truck holds the plug forever.
        # A charge point throttled to 0 kW by the site's power distribution is NOT a stall -- the
        # truck must keep waiting on the plug.
        charge_stalled = max_charging_power_cp > 0.0 and delta_soc <= 1e-6

        self.agent.hos_state.time_charging += self.agent.dt
        self.agent.hos_state.time_resting += self.agent.dt
        cpo_agent.charge_points[cp_connected].power_avg = self.agent.charging_power / self.agent.vehicle_class.efficiency_charging / 1000
        cpo_agent.charge_points[cp_connected].time_charging += self.agent.dt
        # Check if CP was reserved for a specific time window. cp_id == -1 means this stop was booked as an unreserved/ad-hoc arrival,
        # so it must wait for soc_goal_stop like any unreserved stop instead of cutting off at the planned stop_duration.
        if self.agent.bet_behavior.reservation_system.enabled and self.agent.planned_charging_stop.cp_id != -1:
            self._charging_handle_reservation_finish(soc_goal_stop, charge_stalled)
        # Otherwise normal charging behavior without reservation
        else:
            self._charging_finish_check(soc_goal_stop, charge_stalled)
        return

    def _charging_handle_reservation_finish(self, soc_goal_stop, charge_stalled=False) -> None:
        # Check different BET charging reservation scenarios
        if self.agent.bet_behavior.reservation_policy == BETReservationPolicy.reservation_aligned:
            # If the charging duration exceeds the reserved time window, the BET leaves the CP
            if self.agent.hos_state.time_resting + self.agent.charger_plugging_time[1] >= self.agent.planned_charging_stop.stop_duration:
                self.agent.turnoff_cp = True
                self._charging_stop_transition()
                return
            else:
                self._charging_finish_check(soc_goal_stop, charge_stalled)
                return
        elif self.agent.bet_behavior.reservation_policy == BETReservationPolicy.misuse_reserved_time:
            # Ignores the reserved time window entirely, staying until the soc_goal_charging is reached
            self._charging_finish_check(soc_goal_stop, charge_stalled)
            return

    def _charging_finish_check(self, soc_goal_stop, charge_stalled=False) -> None:
        """Check if the charging goal is met and transition the agent to resting or driving.

        The goal being met deliberately does NOT write soc back to soc_goal_stop. That assignment
        used to trim the final substep's overshoot, but battery_charging already clamps its last
        step to land exactly on the goal (delta_soc = max(0.0, soc_goal - soc)), so it is redundant
        for a real charge -- and destructive for the case it does not distinguish: a truck that
        ARRIVES above the goal (soc 0.98 against the 0.90 soc_goal_charging cap) had the excess
        silently deleted, losing ~8% of its battery for the act of stopping at a charger, while the
        plan it was executing still assumed the SOC it arrived with.
        """
        if self.agent.soc >= soc_goal_stop:
            self.agent.turnoff_cp = True
        elif self.agent.battery_class.soc_threshold_charging_stop is not None and (soc_goal_stop - self.agent.soc) <= self.agent.battery_class.soc_threshold_charging_stop:
            # prevent endless loop due to decreasing delta_soc or c_rate close to zero
            self.agent.turnoff_cp = True
        elif charge_stalled:
            # battery accepts no more current (voltage limit) although the CP offers power
            self.agent.turnoff_cp = True
        self._charging_stop_transition()
        return

    def _charging_stop_transition(self) -> None:
        """Transition the agent to resting, parking, or driving once turnoff_cp has been decided."""
        if self.agent.turnoff_cp:
            # Check if rest time is fulfilled, otherwise continue to rest after charging
            if self.agent.hos_state.time_resting + self.agent.charger_plugging_time[1] < self.agent.planned_charging_stop.stop_duration:
                remaining_rest = self.agent.planned_charging_stop.stop_duration - self.agent.hos_state.time_resting - self.agent.charger_plugging_time[1]
                if (self.agent.allow_reparking_after_charging
                    and self.agent.reparking_allowed_for(self.agent.break_stats.charger_type_connected)
                    and remaining_rest > self.agent.remaining_rest_time_threshold_reparking
                    # A spot that is free now AND reservation-free for the remaining rest (parking_lot_logic).
                    and self.agent.model._free_parking_spot_for(self.agent.break_stats.station_id, self.agent, duration=remaining_rest) is not None):
                    # Reparking regulation allows BET to move away from the CP after charging and rest at the parking slots of this CPO.
                    self.agent.bet_behavior.reservation_system.cancel_planned_reservation()
                    self.agent.activity_goal = BETActivityGoal.parking
                    self.agent.activity = BETActivity.parking_after_charging
                else:
                    self.agent.activity_goal = BETActivityGoal.resting
                    self.agent.activity = BETActivity.resting_after_charging
                return
            else:
                # self.agent.traveled_time_since_last_break = 0.0
                self.agent.activity_goal = BETActivityGoal.driving
                self.agent.activity = BETActivity.prepare_driving
            return

        if not self.agent.enable_extended_stops and self.agent.hos_state.time_resting + self.agent.charger_plugging_time[1] >= self.agent.planned_charging_stop.stop_duration:
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.prepare_driving
            self.agent.turnoff_cp = True
        return

    def queueing(self) -> None:
        """Accumulate queueing time while the agent waits for a charge point to become available."""
        self.agent.hos_state.time_queueing += self.agent.dt

        # For the reservation case (only then cp_id != -1, non-reservation always set cp_id == -1 in the planning),
        # the BET will leave the reserved queue if the current time exceeds the reserved time window (stop_start_time + stop_duration),
        # when its window has fully elapsed (e.g. delayed behind another vehicle occupying the reserved slot) give up on the
        # reservation and reevaluate the plan.
        pcs = self.agent.planned_charging_stop
        if pcs.cp_id != -1 and self.agent.time_of_day > pcs.stop_start_time + pcs.stop_duration:
            self._handle_reserved_time_exceeded_while_queueing(pcs)
            return

        if self.agent.enable_replanning_during_queueing and not self.agent.queue_replan_done:
            limit = self._queue_replan_limit()
            if limit is not None and np.isfinite(limit) and self.agent.hos_state.time_queueing >= limit:
                self._replan_from_queue()
        return

    def _queue_replan_limit(self):
        """Queueing time after which the truck re-decides once, or None when no limit applies."""
        pcs = self.agent.planned_charging_stop
        if pcs.stop_type == StopType.rest_only:
            return self.agent.waiting_duration_max_parking
        charger_type = pcs.charger_type
        if charger_type is None or charger_type == ChargerType.none:
            return None
        try:
            return self.agent.waiting_duration_max[charger_type.value]
        except (IndexError, TypeError):
            return None

    def _replan_from_queue(self) -> None:
        """Re-solve from the queue and either stay or move on.

        continue_no_cp_available's recompute: keep this station in the running, queue on if it still wins, redirect only to a genuinely
        chargeable alternative
        """
        self.agent.queue_replan_done = True
        pcs = self.agent.planned_charging_stop
        station_id = pcs.station_id
        if station_id <= 0:
            return

        is_parking = pcs.stop_type == StopType.rest_only
        station_agent = None
        if is_parking and self.agent.model.parking_by_id is not None:
            station_agent = self.agent.model.parking_by_id.get(station_id)
        if station_agent is None and self.agent.model.cpo_by_id is not None:
            station_agent = self.agent.model.cpo_by_id.get(station_id)
        if station_agent is None:
            return

        held = (pcs.stop_type, station_id, pcs.cp_id, pcs.charger_type,
                pcs.stop_start_time, pcs.stop_duration)
        time_queueing_held = self.agent.hos_state.time_queueing

        if is_parking:
            self.agent.bet_behavior.plan_supervisor.continue_no_parking_available(station_agent, force_replan=True)
        else:
            self.agent.bet_behavior.plan_supervisor.continue_no_cp_available(station_agent, pcs.charger_type.value, force_replan=True)

        if self.agent.activity in (BETActivity.queueing, BETActivity.queueing_overnight,
                             BETActivity.queueing_for_parking):
            self.agent.hos_state.time_queueing = time_queueing_held
            self.agent.queue_replan_done = True
            return

        # Moving on: the slot and the queue place were being held for a stop that will not happen.
        stop_type, stn, cp_id, charger_type, stop_start_time, stop_duration = held
        if cp_id != -1:
            self.agent.bet_behavior.reservation_system.cancel_stop_reservation(
                stop_type, stn, cp_id, charger_type, stop_start_time, stop_duration)
            if is_parking:
                self.agent.model._logout_parking_lot_reserved_queue(
                    parking_agent=station_agent, bet_id=self.agent.unique_id, spot_id=cp_id)
            else:
                self.agent.model._logout_reserved_queue(
                    cpo_agent=station_agent, bet_id=self.agent.unique_id, cp_id=cp_id)
        elif is_parking:
            self.agent.model._logout_parking_lot_queue(parking_agent=station_agent, bet_agent=self.agent)
        else:
            self.agent.model._logout_cpo_queue(bet_agent=self.agent, cpo_agent=station_agent,
                                         charger_type=charger_type)
        return

    def _handle_reserved_time_exceeded_while_queueing(self, pcs) -> None:
        # Capture cp_id before cancelling: cancel_reservation()/cancel_parking_reservation() reset
        # planned_charging_stop.cp_id to -1 as part of cancellation, and pcs is the same mutable
        # object, so reading pcs.cp_id after the cancel call would see the reset value instead of
        # the id that actually needs to be removed from the reserved queue below.
        cp_id = pcs.cp_id
        if pcs.stop_type == StopType.rest_only:
            parking_agent = self.agent.model.parking_by_id.get(pcs.station_id) if self.agent.model.parking_by_id is not None else None
            if parking_agent is None and self.agent.model.cpo_by_id is not None:
                parking_agent = self.agent.model.cpo_by_id.get(pcs.station_id)
            if parking_agent is not None:
                self.agent.bet_behavior.reservation_system.cancel_planned_reservation()
                self.agent.model._logout_parking_lot_reserved_queue(parking_agent=parking_agent, bet_id=self.agent.unique_id, spot_id=cp_id)
                self.agent.bet_behavior.plan_supervisor.continue_no_parking_available(parking_agent, force_replan=True)
        else:
            cpo_agent = self.agent.model.cpo_by_id.get(pcs.station_id)
            if cpo_agent is not None:
                self.agent.bet_behavior.reservation_system.cancel_planned_reservation()
                self.agent.model._logout_reserved_queue(cpo_agent=cpo_agent, bet_id=self.agent.unique_id, cp_id=cp_id)
                # Re-decide rather than falling into this station's ad-hoc queue: the booking that
                # made it the right stop is gone, and the whole window has passed since the choice
                # was last checked. It stays a candidate and may be picked again.
                self.agent.bet_behavior.plan_supervisor.continue_no_cp_available(cpo_agent, pcs.charger_type.value, force_replan=True)
        return

    def parking(self) -> None:
        """Accumulate parking time and continue counting rest time while the agent rests at a parking spot."""
        self.agent.hos_state.time_parking += self.agent.dt
        self.resting()
        # Check if the pausing goal is reached while parking and transition to preparing for driving.
        # A BET that reparked after charging has already served part of the stop at the charge point:
        # time_parking restarts at 0 on reparking (start_parking), so judging it on time_parking would
        # make it serve the whole stop_duration again on top of its charging time. Its stay is measured
        # like every other charging stop instead (time_resting runs from plug-in).
        if self.agent.reparked_after_charging:
            goal_reached = self.agent.hos_state.time_resting + self.agent.charger_plugging_time[1] >= self.agent.planned_charging_stop.stop_duration
        else:
            goal_reached = self.agent.hos_state.time_parking >= self.agent.planned_charging_stop.stop_duration
        if goal_reached:
            parking_agent = self.agent.model.parking_by_id.get(self.agent.break_stats.station_id)
            if parking_agent is None:
                parking_agent = self.agent.model.cpo_by_id.get(self.agent.break_stats.station_id)
            self.agent.model._logout_parking_lot(parking_agent=parking_agent, bet_agent=self.agent)
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.prepare_driving
        return

    def idle(self) -> None:
        """Accumulate idling time while the agent waits at a stop with no active charging or driving."""
        self.agent.hos_state.time_idling += self.agent.dt
        return

    def resting(self) -> None:
        """Accumulate rest time toward the mandatory break duration."""
        self.agent.hos_state.time_resting += self.agent.dt
        return

    def drive_to_station(self) -> None:
        """Drive the leg from the route exit to the station."""
        dt = self.agent.dt_carryover if self.agent.dt_carryover is not None else self.agent.dt
        self.agent.dt_carryover = None
        if self.agent.hos_state.time_driving_station < self.agent.planned_charging_stop.detour_time:  # Check if BET is still driving to the station, if planned charging stop duration is not yet reached
            self.agent.velocity = self.agent.planned_charging_stop.detour_distance / self.agent.planned_charging_stop.detour_time
            dt_leg = min(dt, self.agent.planned_charging_stop.detour_time - self.agent.hos_state.time_driving_station)
            self.agent.hos_state.time_driving_station += dt_leg
            self.agent.hos_state.time_driving += dt_leg
            self.agent.hos_state.time_driving_total += dt_leg
            # Same model call the planner's estimate of this leg makes (_detour_delta_soc in
            # bet_charging_reachability.py).
            delta_soc = self.agent.power_demand_model.delta_soc_constant_speed(self.agent.velocity, self.agent.soc, dt_leg)
            self.agent.soc += delta_soc
        else:
            self.agent.hos_state.reset_station_driving_time()
            self.agent.velocity = 0.0
            self._register_reserved_spot_based_on_stop_type()
        return

    def _register_reserved_spot_based_on_stop_type(self) -> None:
        if self.agent.planned_charging_stop.planning_done == -1:
            # The plan was reset while the truck was on its detour leg (see
            # behavior_model_base._check_start_of_tour for the path that used to do this), so
            # there is no stop to register here: station_id is the -1 sentinel and every
            # request_* call below would fail and leave the activity untouched, repeating on
            # every tick. Resume driving from the station's route position and plan afresh.
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.driving
            self.agent.time_last_failed_planning = None
            self.agent.charging_stop_planning_step()
            return
        if self.agent.bet_behavior.reservation_system.enabled and self.agent.planned_charging_stop.stop_type in [StopType.charging_only, StopType.charging_and_resting]:
            if self.agent.planned_charging_stop.cp_id != -1:
                self.register_reserved_cp(self.agent.planned_charging_stop.station_id)
            elif self.agent.activity_goal == BETActivityGoal.overnight_break:
                self.request_cp_overnight(self.agent.planned_charging_stop.station_id)
            else:
                self.request_cp(self.agent.planned_charging_stop.station_id)
        elif self.agent.planned_charging_stop.stop_type == StopType.rest_only:
            if self.agent.bet_behavior.parking_lot_reservation and self.agent.planned_charging_stop.cp_id != -1:
                self.register_reserved_parking_lot(self.agent.planned_charging_stop.station_id)
            else:
                self.request_parking_lot_spot(self.agent.planned_charging_stop.station_id)
        else:
            if self.agent.activity_goal == BETActivityGoal.onroute_break:
                self.request_cp(self.agent.planned_charging_stop.station_id)
            elif self.agent.activity_goal == BETActivityGoal.overnight_break:
                self.request_cp_overnight(self.agent.planned_charging_stop.station_id)
            elif self.agent.activity_goal == BETActivityGoal.parking:
                self.request_parking_lot_spot(self.agent.planned_charging_stop.station_id)
        return

    def drive_from_station(self) -> None:
        """Return from a detour to the main route (or, when the current stop had no detour, just resume driving directly)."""
        if self.agent.hos_state.time_driving_station < self.agent.planned_charging_stop.detour_time_back:  # Check if BET is still driving back to the route
            self.agent.velocity = self.agent.planned_charging_stop.detour_distance_back / self.agent.planned_charging_stop.detour_time_back
            dt_leg = min(self.agent.dt, self.agent.planned_charging_stop.detour_time_back - self.agent.hos_state.time_driving_station)
            self.agent.hos_state.time_driving_station += dt_leg
            self.agent.hos_state.time_driving += dt_leg
            # traveled_distance stays put: this leg is off-route. See drive_to_station's docstring.
            self.agent.hos_state.time_driving_total += dt_leg
            # Same model call the planner's estimate of this leg makes (_detour_delta_soc in
            # bet_charging_reachability.py).
            delta_soc = self.agent.power_demand_model.delta_soc_constant_speed(self.agent.velocity, self.agent.soc, dt_leg)
            self.agent.soc += delta_soc
        else:
            self.agent.hos_state.reset_station_driving_time()
            self.agent.activity = BETActivity.driving
            if self.agent.skip_plan_reset_on_detour_return:
                self.agent.skip_plan_reset_on_detour_return = False
            elif self.agent.charge_stop_planning_tour != ChargeStopPlanning.full_tour_planning:
                self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=False, reset=True)
            else:
                # full_tour_planning: consume the stop just completed and load the next planned one
                # (or reset for a fresh replan once the list is empty).
                self.agent.bet_behavior.charging_planning_system.update_planned_charging_stop(planning_done=True, reset=False)
            self.agent.driving_function.drive()
            
        return

    def register_reserved_cp(self, station_id) -> None:
        """Connect to the pre-reserved charge point or join the reserved queue if the slot is occupied."""
        cpo_agent = self.agent.model.cpo_by_id.get(station_id)
        cp_type = int(self.agent.planned_charging_stop.charger_type.value)

        # Check if arrival time is the reserved time (+- tolerance)
        time_diff = self.agent.time_of_day - self.agent.planned_charging_stop.stop_start_time
        if time_diff >= 0.0 and time_diff <= self.agent.planned_charging_stop.stop_duration:
            if cpo_agent.charge_points[int(self.agent.planned_charging_stop.cp_id)].availability.value == 0:
                self.agent.model._login_charge_point(bet_agent=self.agent, cpo_agent=cpo_agent, cp_to_connect=int(self.agent.planned_charging_stop.cp_id), charger_type=ChargerType(cp_type))
                return
            else:
                self.agent.model._login_reserved_queue(bet_agent=self.agent, cpo_agent=cpo_agent, charger_type=ChargerType(cp_type), charger_idx=int(self.agent.planned_charging_stop.cp_id))
                return
            # Login reserved charge point if first check if its free
        elif time_diff > self.agent.planned_charging_stop.stop_duration:
            # print(f"BET agent {self.agent.unique_id} at time {self.agent.time_of_day}: Planned charging stop {self.agent.planned_charging_stop}.")
            # print(f"BET agent {self.agent.unique_id}: Missed reservation window for station ID {station_id}. Time diff: {time_diff:.2f} seconds. Joining normal queue.")
            # Reservation failed and go into normal ad-hoc queue for that charger type
            self.agent.model._login_cpo_queue(bet_agent=self.agent, cpo_agent=cpo_agent, charger_type=ChargerType(cp_type))
        else:
            # Go into reserved queue spot and wait until reserved time
            # print(f"BET agent {self.agent.unique_id} at time {self.agent.time_of_day}: Planned charging stop {self.agent.planned_charging_stop}. Break Type: {self.agent.activity_goal}.")
            self.agent.model._login_reserved_queue(bet_agent=self.agent, cpo_agent=cpo_agent, charger_type=ChargerType(cp_type), charger_idx=int(self.agent.planned_charging_stop.cp_id))

        return

    def register_reserved_parking_lot(self, parking_lot_id) -> None:
        """Occupy the pre-reserved parking spot, join the reserved queue if it is still in use, or fall back to the normal queue if the reservation window was missed.
        """
        # parking_agent = self.agent.model.parking_by_id.get(parking_lot_id)
        # if parking_agent is None:
        #     parking_agent = self.agent.model.cpo_by_id.get(parking_lot_id)
        #     if parking_agent is None:
        #         print(f"BET agent {self.agent.unique_id}: Requested parking lot ID {parking_lot_id} not found in model.")
        #         return
        
        if self.agent.model.parking_by_id is not None:
            parking_agent = self.agent.model.parking_by_id.get(parking_lot_id)
            if parking_agent is None and self.agent.model.cpo_by_id is not None:
                parking_agent = self.agent.model.cpo_by_id.get(parking_lot_id)
        elif self.agent.model.cpo_by_id is not None:
            parking_agent = self.agent.model.cpo_by_id.get(parking_lot_id)

        if parking_agent is None:
            print(f"BET agent {self.agent.unique_id}: Requested parking lot ID {parking_lot_id} not found in model.")
            return

        spot_id = int(self.agent.planned_charging_stop.cp_id)
        time_diff = self.agent.time_of_day - self.agent.planned_charging_stop.stop_start_time

        if time_diff >= 0.0 and time_diff <= self.agent.planned_charging_stop.stop_duration:
            # Within reservation window
            if parking_agent.parking_spots[spot_id] is None:
                self.agent.model._login_parking_lot(parking_agent=parking_agent, bet_id=self.agent.unique_id, spot_idx=spot_id)
            else:
                self.agent.model._login_parking_lot_reserved_queue(parking_agent=parking_agent, bet_agent=self.agent, spot_id=spot_id)
            self.agent.activity_goal = BETActivityGoal.parking
        elif time_diff > self.agent.planned_charging_stop.stop_duration:
            # Reservation window missed -> fall back to normal queue
            self.agent.model._login_parking_lot_queue(parking_agent=parking_agent, bet_agent=self.agent)
            self.agent.activity_goal = BETActivityGoal.parking
        else:
            # Arrived early -> wait in reserved queue until window opens
            self.agent.model._login_parking_lot_reserved_queue(parking_agent=parking_agent, bet_agent=self.agent, spot_id=spot_id)
            self.agent.activity_goal = BETActivityGoal.parking
        return
