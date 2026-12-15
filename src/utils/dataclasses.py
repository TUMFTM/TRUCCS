from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

if TYPE_CHECKING:
    from agents.bet_agent.behavior_model.behavior_model_base import BehaviorModelBase
    from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
    from agents.bet_agent.plan_supervisor import PlanSupervisor
    from agents.bet_agent.reservation_model.bet_reservation_base import BETReservationBase
from utils.enums import StopType, StationType, BreakStatus, ChargerType, BreakType
from utils.enums import BETReservationPolicy, ChargingContract
from utils.enums import CPOReservationMisusePolicy, CPOReservationAssignmentPolicy, CPReservability, CPAvailability

@dataclass(slots=True)
class CPOBehavior:
    cpo_energy_management: str      # name of the CSMS
    cpo_booking_logic: str          # 'no_reservation' or the name of the reservation controller
    reservation_assignment_policy: CPOReservationAssignmentPolicy
    reservation_misuse_policy: CPOReservationMisusePolicy
    parking_lot_booking_logic: str  # 'no_reservation' or the name of the parking reservation controller

@dataclass(slots=True)
class ChargingStation:
    cp_id: int = -1
    charger_type: ChargerType = ChargerType.none
    power_max: float = 0.0
    power_is: float = 0.0
    power_avg: float = 0.0
    availability: CPAvailability = CPAvailability.free
    bet_unique_id: int = -1                                                 # bet_unique_id (BET which is at that CP or has booked it, -1 if no bet)
    time_charging: float = 0.0                                              # time of current charge event in seconds
    occupied_since: float = -1.0                                            # time_of_day the current BET plugged in, -1.0 while free. Separate from time_charging because _turn_off_charge_point zeroes that one when current stops flowing while the truck stays plugged in for the rest of its break -- only this field measures how long the slot has really been blocked.
    reservability: CPReservability = CPReservability.adhoc_and_reservation


@dataclass(slots=True)
class BETBehavior:
    """The four pluggable modules of a BET plus the behavioural switches that select them.

    behavior_model executes the plan tick by tick (FSM), charging_planning_system produces it,
    reservation_system negotiates slots for it (a NoReservationController with `enabled == False`
    when the truck does not reserve), plan_supervisor decides when to (re)plan and what to do when
    a station turns out bad on arrival.
    """
    booking_logic: str              # name of the reservation controller (bet_booking_logic)
    charging_planning_system: BETPlanningBase
    reservation_system: BETReservationBase
    behavior_model: BehaviorModelBase
    charging_contract: ChargingContract
    reservation_policy: BETReservationPolicy
    parking_lot_reservation: bool = False
    plan_supervisor: Optional[PlanSupervisor] = None

@dataclass(slots=True)
class PausingRegulation:
    driving_time_without_rest_max: float    # [s] max total driving time per day
    driving_time_without_break_max: float   # [s] max continuous driving without break
    pausing_time_full: float                # [s] full onroute break duration
    pausing_time_split_first: float         # [s] first part of split break
    pausing_time_split_second: float        # [s] second part of split break
    rest_time_full: float                   # [s] minimum overnight rest duration
    time_threshold_hos_risk: float          # [s] time threshold to start considering HOS risk in planning
    time_threshold_overnight_break: float   # [s] time threshold to start considering overnight break in planning


@dataclass(slots=True)
class SOCLimits:
    soc_stuck: float = 0.0                              # minimum SOC to maintain at all times, should be above 0 to avoid battery damage and to ensure some buffer for unexpected situations
    soc_min: float = 0.05                               # minimum SOC to consider when planning stops, should be above soc_min to avoid planning stops that are too close to the minimum
    soc_recharging_threshold: float = 0.2               # SOC threshold to trigger recharging, should be above soc_min to avoid planning stops that are too close to the minimum
    soc_destination: float = 0.5                        # minimum SOC required to reach the destination without charging at the destination; if destination charging is enabled, this is set to soc_min, as the BET can recharge at the destination if needed
    soc_exit: float = 0.5                               # minimum SOC required to reach the exit without charging at the exit
    soc_goal_charging_stop: float = 0.9                 # target SOC to reach at charging stops, used for planning and cost calculation; should be above soc_recharging_threshold to avoid planning stops that are too close to the threshold
    soc_goal_charging_stop_overnight: float = 0.95      # target SOC to reach at overnight charging stops, can be higher than soc_goal_charging_stop as overnight stops allow for more charging time
    soc_threshold_after_charging: float = 0.5           # SOC threshold for punishing too short charging durations (if the SOC after charging is lower than that value, the BET receives a penalty for not charging enough); should be above soc_recharging_threshold to avoid punishing the BET for not charging when it is already close to the threshold

@dataclass(slots=True)
class BreakStats:
    charger_type_connected: ChargerType = ChargerType.none
    break_type: BreakType = BreakType.no_break
    break_duration: float = 0.0
    station_id: int = -1
    cp_id_connected: int = -1
    

@dataclass(slots=True)
class PlannedChargingStop:
    seg_idx: int = -1
    station_id: int = -1                        # -3 exit, -2 dest no charging, -1 dest with charging, else cpo id
    station_found: int = -1                     # -1 not found, 1 found
    planning_done: int = -1                     # 1 done, -1 not done
    stop_type: int = -1                         # StopType enum value
    station_type: int = -1                      # StationType enum value
    break_type: int = -1                        # BreakType enum value
    stop_start_time: float = -1.0
    stop_duration: float = -1.0
    cp_id: int = -1
    soc_goal_charging: float = -1.0
    # Always the ChargerType member, never its raw value: every consumer reads .value off it
    # (behavior_model_planned_charger/_choose_on_arrival's preferred_cp_type, the reserved-queue give-up in
    # bet_agent) or compares it against ChargerType.none, so a plain int here raises
    # AttributeError. The sentinel is ChargerType.none, whose value is the same -1 this used to
    # hold, so nothing that reads the number changes.
    charger_type: ChargerType = ChargerType.none
    detour_time: float = -1.0                   # route exit -> station leg [s]
    detour_distance: float = -1.0               # route exit -> station leg [m]
    delta_soc: float = -1.0                     # delta SOC to CPO (negative)
    detour_time_back: float = -1.0              # station -> route leg [s]; asymmetric to the leg in
    detour_distance_back: float = -1.0          # station -> route leg [m]
    delta_soc_back: float = -1.0                # delta SOC back out to the route (negative)
    distance_to_route_exit: float = -1.0        # distance along route of the stop, used for planning and for behavior during driving
    charging_price_at_planning: float = -1.0    # CPO's charging_price[charger_type] at the time this stop was chosen; -1.0 if unknown/not a charging stop

    def reset(self) -> None:
        self.seg_idx = -1
        self.station_id = -1
        self.station_found = -1
        self.planning_done = -1
        self.stop_type = -1
        self.station_type = -1
        self.break_type = -1
        self.stop_start_time = -1.0
        self.stop_duration = -1.0
        self.cp_id = -1
        self.soc_goal_charging = -1.0
        self.charger_type = ChargerType.none
        self.detour_time = -1.0
        self.detour_distance = -1.0
        self.delta_soc = -1.0
        self.detour_time_back = -1.0
        self.detour_distance_back = -1.0
        self.delta_soc_back = -1.0
        self.distance_to_route_exit = -1.0
        self.charging_price_at_planning = -1.0

@dataclass(slots=True)
class HOSState:
    """Current Hours-of-Service tracking state."""
    time_driving_total: float = 0.0             # [s] resets after overnight rest
    time_driving: float = 0.0                   # [s] resets after any full onroute or overnight break
    time_driving_station: float = 0.0
    time_to_goal: float = 0.0
    time_parking: float = 0.0
    time_charging: float = 0.0
    time_queueing: float = 0.0
    time_resting: float = 0.0
    time_idling: float = 0.0
    break_status: BreakStatus = BreakStatus.no_break_done

    # time_driving_since_break: float = 0.0   # [s] must be reset after ≥45 min onroute break
    # time_driving_total_rest: float = 0.0   # [s] resets after overnight rest
    # break_status: BreakStatus = BreakStatus.no_break_done

    # Time remaining until windows expire
    @property
    def time_to_mandatory_break(self) -> float:
        return max(0.0, PausingRegulation.driving_time_max_without_break - self.time_driving_since_break)

    @property
    def time_to_mandatory_rest(self) -> float:
        return max(0.0, PausingRegulation.driving_time_max_day - self.time_driving_total_rest)

    @property
    def needs_30min_split(self) -> bool:
        """True if 15-min leg done but 30-min leg still outstanding."""
        return self.break_status == BreakStatus.first_split_done
    
    def prepare_charging(self) -> None:
        self.time_resting = 0.0
        self.time_queueing = 0.0
        return
    
    def start_charging(self) -> None:
        self.time_idling = 0.0
        self.time_charging = 0.0
        return
    
    def start_parking(self) -> None:
        self.time_charging = 0.0
        self.time_idling = 0.0
        self.time_parking = 0.0
        return
    
    def reset_station_driving_time(self) -> None:
        self.time_driving_station = 0.0
        return
    
    def reset_after_break(self, break_type: BreakType) -> None:
        """Update HOS state after taking a break of given duration."""
        self.time_charging = 0.0
        self.time_parking = 0.0
        self.time_queueing = 0.0
        self.time_resting = 0.0
        self.time_idling = 0.0
        
        if break_type == BreakType.full_rest:
            # Full rest resets everything
            self.time_driving_total = 0.0
            self.time_driving = 0.0
            self.break_status = BreakStatus.no_break_done
        elif break_type == BreakType.onroute_full_break:
            # First split leg done
            self.time_driving = 0.0
            self.break_status = BreakStatus.full_break_done
        elif break_type == BreakType.onroute_split_first:
            # First split leg done
            self.break_status = BreakStatus.first_split_done
        elif break_type == BreakType.onroute_split_second:
            # Second split leg done, counts as full break for continuous driving timer but not for total rest timer
            self.time_driving = 0.0
            self.break_status = BreakStatus.second_split_done
        elif break_type == BreakType.no_break:
            # Only charging stop
            return
        else:
            # Not long enough to count as break, no reset
            return


@dataclass(slots=True)
class StopCandidate:
    """Parsed and customized stop candidate from passed_charging_stations."""
    station_id: int
    seg_idx: int
    distance_to_route_exit: float   # Distance to highway exit to CPO in meters
    time_to_route_exit: float       # Time to highway exit to CPO in seconds
    soc_at_route_exit: float        # SOC at highway exit to CPO
    detour_time: float              # route exit -> station leg [s]
    detour_distance: float          # route exit -> station leg [m]
    delta_soc_detour: float         # delta_soc for that leg (negative, as the detour consumes energy)
    station_type: StationType
    # The leg back out to the mainline. Genuinely asymmetric to the leg in - the exit and re-entry
    # ramps of a service area are different roads, and a station on the far carriageway of a
    # divided highway is reached and left by different loops (preprocessing measures each leg
    # separately; see build_station_map). Everything happening *after* the stop must use these,
    # everything before it the fields above. Defaulted so callers that genuinely have no return
    # leg (exit/depot nodes) can leave them out.
    detour_time_back: float = 0.0
    detour_distance_back: float = 0.0
    delta_soc_detour_back: float = 0.0

    # Derived - filled by finalize()
    time_to_station: float = 0.0   # time_to_route_exit + detour_time
    soc_at_station: float  = 0.0   # soc_at_route_exit + delta_soc_detour

    # Queue info - filled when approaching
    n_queue_charging: int = 0
    n_queue_parking:  int = 0

    # Service time approximation
    avg_service_time: float = 0.0
    charger_waiting_time_est: Optional[list[float]] = None #field(default_factory=lambda: [0.0, 0.0, 0.0])
    parking_waiting_time_est: Optional[float] = None
    charging_price_est: Optional[list[float]] = None
    reservation_price_est: Optional[list[float]] = None

    def finalize(self) -> "StopCandidate":
        self.time_to_station = self.time_to_route_exit + self.detour_time
        self.soc_at_station  = self.soc_at_route_exit + self.delta_soc_detour
        return self

    @property
    def charging_station(self) -> bool:
        return self.station_type == StationType.public_cpo

    @property
    def total_detour_time(self) -> float:
        return self.detour_time + self.detour_time_back   # round trip, legs measured separately

    @property
    def total_detour_distance(self) -> float:
        return self.detour_distance + self.detour_distance_back

    @property
    def total_delta_soc_detour(self) -> float:
        return self.delta_soc_detour + self.delta_soc_detour_back

    @staticmethod
    def _charger_waits_for(station_agent, bet_agent):
        """The station's published per-charger-type waits, except for a queue `bet_agent` is
        already standing in, where the wait still ahead of it replaces the back-of-queue figure
        (see CPO._waiting_time_for_type). Falls back to the published array whenever the BET is
        not queued here, so nothing is allocated on the common path -- and the CPO's own array is
        never mutated, since every other truck reads it.
        """
        waits = station_agent.waiting_time_approx
        remaining_for = getattr(station_agent, 'waiting_time_remaining_for', None)
        if bet_agent is None or remaining_for is None:
            return waits
        adjusted = None
        for charger_type_val in range(3):
            remaining = remaining_for(bet_agent.unique_id, charger_type_val)
            if remaining is None:
                continue
            if adjusted is None:
                adjusted = list(waits)
            adjusted[charger_type_val] = remaining
        return adjusted if adjusted is not None else waits

    def estimated_waiting_time(self, station_agent_planned, station_type, bet_agent=None) -> "StopCandidate":
        if station_type in [StationType.depot_cpo, StationType.public_cpo]:
            if station_agent_planned.waiting_time_approx_flag:
                self.charger_waiting_time_est = self._charger_waits_for(station_agent_planned, bet_agent)
                self.parking_waiting_time_est = station_agent_planned.waiting_time_approx_parking
            else:
                self.charger_waiting_time_est = None
                self.parking_waiting_time_est = None
        elif station_type in [StationType.depot_parking, StationType.public_parking]:
            if station_agent_planned.waiting_time_approx_flag:
                self.parking_waiting_time_est = station_agent_planned.waiting_time_approx_parking
            else:
                self.parking_waiting_time_est = None
        return self
    
    def estimated_charging_price(self, station_agent_planned, station_type) -> "StopCandidate":
        if station_type in [StationType.depot_cpo, StationType.public_cpo]:
            if station_agent_planned.charging_price_info_flag:
                self.charging_price_est = station_agent_planned.charging_price
            else:
                self.charging_price_est = None
        return self

    def estimated_reservation_price(self, station_agent_planned, station_type) -> "StopCandidate":
        if station_type in [StationType.depot_cpo, StationType.public_cpo]:
            if station_agent_planned.charging_price_info_flag:
                self.reservation_price_est = station_agent_planned.reservation_price
            else:
                self.reservation_price_est = None
        return self

    # @property
    # def estimated_parking_wait(self) -> StopCandidate:
    #     self.parking_waiting_time_est = self.n_queue_parking * self.avg_service_time
    #     return self


@dataclass(slots=True)
class StopAction:
    """What the truck will do at a given stop."""
    stop: StopCandidate
    charger_type: ChargerType
    charger_id: int
    stop_start_time: float          # [s] time of arrival at station, start of break, start of reservation
    stop_duration: float            # [s] total time spent at station, including break and charging time (depending on policy the longer of the two)
    charge_duration: float          # [s]  0 if no charging
    break_duration: float           # [s]  break time at station
    break_credit: float             # [s]  HOS break time credited
    soc_delta_recharged: float      # [0..1]  Change in SOC due to recharging
    soc_goal_charging: float        # [0..1]  SOC target to reach at this stop, used for planning and cost calculation and for the behavior model during driving
    stop_type: StopType
    break_type: BreakType
    feasible: bool = True
    reservation_requested: bool = True    # Set by cost-aware heuristics to record whether a CPO reservation should be negotiated for this action.
                                           # Defaults True (simple/always-reserve) rather than False: a planning strategy that never
                                           # participates in the cost-aware reserve-vs-wait decision (e.g. farthest_reachable) should fall
                                           # back to always attempting a reservation, not silently opting every stop out of one.

    # def update_new_stop(self, start_time, distance_to_route_exit, time_to_route_exit, soc_at_route_exit) -> None:
    #     """Whether this stop action should trigger an update of the planned stop in the BET agent."""
    #     self.stop_start_time = start_time
    #     self.stop.distance_to_route_exit = distance_to_route_exit
    #     self.stop.time_to_route_exit = time_to_route_exit
    #     self.stop.soc_at_route_exit = soc_at_route_exit
    #     stopcandidate = self.stop.finalize()
    #     return


@dataclass(slots=True)
class ChargingPlan:
    """Output of one Heuristic solve: ordered list of planned stops."""
    planning_time_horizon: float
    ranked_stops: list[StopAction] = field(default_factory=list)

    @property
    def primary(self) -> Optional[StopAction]:
        return self.ranked_stops[0] if self.ranked_stops else None

    @property
    def fallbacks(self) -> list[StopAction]:
        return self.ranked_stops[1:]
    

@dataclass(slots=True)
class HeuristicCostWeights:
    """Weights for heuristic cost function."""
    w_soc_deficit: float = 0.1
    w_soc_risk: float = 0.25
    w_soc_early: float = 0.2
    w_queue_time: float = 0.03
    w_detour_time: float = 0.02
    w_hos_early: float = 0.1
    w_stop_no_break: float = 0.04
    w_rest_early: float = 0.1
    w_rest_risk: float = 0.15
    w_charging_price: float = 0.05
    w_no_split: float = 0.04
    w_no_destination: float = 0.05