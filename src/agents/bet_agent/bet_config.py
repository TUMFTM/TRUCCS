"""Fleet-wide BET settings, parsed once from the run configuration.

Every BET in a run shares the same configuration dict; before this module each of the n_bet agents
re-read and re-converted the same ~45 keys in its constructor. `BETConfig.from_dict` does that
parsing exactly once (main.py builds a single instance and hands it to `BET.create_agents`), with
every unit conversion applied here so that the agent only ever sees SI values.

Rules for this file:

- Each field carries the same lookup semantics the agent constructor used before it moved here: a
  key that was read with `config[key]` (hard requirement, KeyError when missing) is still read that
  way; one read with `config.get(key, default)` keeps its default.
- Values are plain Python types, not numpy.
- The dataclass is frozen, and the `PausingRegulation` / `SOCLimits` / planner settings
  instances it carries are shared by every agent. Nothing mutates them per agent (verified when
  this module was introduced); keep it that way -- per-agent state belongs on the agent.
- Per-agent quantities (route, payload, start time, vehicle profile, ...) do not belong here: they
  come in as separate `create_agents` columns.
"""
from dataclasses import dataclass
from typing import Any, Optional

from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
from utils.dataclasses import PausingRegulation, SOCLimits
from utils.enums import ChargeStopPlanning


@dataclass(frozen=True, slots=True)
class BETConfig:
    ## Simulation / modelling switches
    dt: float                                      # [s] simulation time step
    enable_parkings: bool                          # consider parking lots without charging (resting/waiting)
    calculate_detour: bool                         # drive the detour legs to/from a station (else station sits on the route)
    station_detour_time_max: float                 # [s] max detour time for a station to be considered in planning
    destination_charging_enabled: bool
    enable_extended_stops: bool                    # allow extending a break to reach the stop's soc goal
    bet_vehicle_model: str                         # vehicle model name ('basic' | 'vehicle_model_simple' | ...), see models/vehicle/vehicle_model_set.py
    behavior_model: str                            # 'planner_default' or a behavior model name ('planned_charger' | 'choose_on_arrival' | ...), config key bet_behavior_model
    battery_model: Optional[str]                   # battery model class name ('battery_model_simple' | ...), or None
    vehicle_model_simulation_stepsize: float       # [s] sub-step of the acceleration vehicle model
    battery_model_substeps: int                    # integration sub-steps per dt for the battery model
    velocity_prediction_time_horizon: float        # [s] lookahead for upcoming segment velocities (acceleration model)

    ## Planning
    soc_planning: float                            # SOC threshold at which the next stop is planned on route
    value_of_time_truck_eur_per_s: float           # [EUR/s] labour cost
    planning_time_horizon: float                   # [s]
    planning_time_before_start_threshold: float    # [s] before start_time at which planning begins
    bet_charging_planning_during_disposition: bool # plan/reserve while still waiting for the start
    allow_low_power_chargers: bool                 # on-route stops may use overnight (LPC) chargers
    allow_hpc_overnight_chargers_bet: bool         # overnight stops may use HPC (CCS/MCS) chargers
    allow_charging_stop_replanning: bool
    charging_stop_replanning_frequency: float      # [s]
    enable_replanning_during_queueing: bool
    charge_stop_planning_tour: ChargeStopPlanning
    max_tour_stops: int                            # safety bound on advance-and-repeat planning loops
    planner_config: Any                            # the selected planner's own settings (BETPlanningBase.parse_config), None if it has none

    ## Reservation
    reservation_start_buffer: float                # [s] added to the ETA at the CPO
    reservation_duration_buffer: float             # [s] added to the estimated reservation duration
    max_reservable_candidates: int
    max_free_blocks_to_check_per_cp: int
    reservation_yield_timer: float                 # [s] max wait for a batch-scheduling CPO's answer
    start_time_flexibility: list                   # [s] [earlier, later] freedom around the scheduled start

    ## Stop execution
    allow_reparking_after_charging: bool
    reparking_allowed_charger_types: list          # [bool] per charger type [CCS, MCS, LPC]
    remaining_rest_time_threshold_reparking: float # [s]
    charge_price_accept: list                      # [EUR/kWh] per charger type
    waiting_duration_max: list                     # [s] per charger type
    waiting_duration_max_parking: float            # [s]

    ## Hours of service
    driving_time_max_day: float                    # [s]
    driving_time_max_without_break: float          # [s]
    pausing_time_full: float                       # [s]
    pausing_time_split_first: float                # [s]
    pausing_time_split_second: float               # [s]
    overnight_time_break_min: float                # [s]
    pausing_regulation: PausingRegulation          # shared, read-only
    soc_limits: SOCLimits                          # shared, read-only
    soh_initial: float

    @classmethod
    def from_dict(cls, config: dict) -> "BETConfig":
        inf = float('inf')

        pausing_regulation = PausingRegulation(
            driving_time_without_rest_max=float(config['driving_time_max_day'] * 3600),
            driving_time_without_break_max=float(config['driving_time_max_without_break'] * 3600),
            pausing_time_full=float(config['pausing_time_full'] * 3600),
            pausing_time_split_first=float(config['pausing_time_split_first'] * 3600),
            pausing_time_split_second=float(config['pausing_time_split_second'] * 3600),
            rest_time_full=float(config['overnight_time_break_min'] * 3600),
            time_threshold_hos_risk=float(config['time_threshold_hos_risk'] * 3600),
            time_threshold_overnight_break=float(config['time_threshold_overnight_break'] * 3600),
        )

        soc_limits = SOCLimits(
            soc_stuck=config['soc_stuck'],
            soc_min=config['soc_min'],
            soc_recharging_threshold=config['soc_recharging_threshold'],
            soc_destination=config['soc_destination'] if not config['destination_charging_enabled'] else config['soc_min'],
            soc_exit=config['soc_exit'],
            soc_goal_charging_stop=config['soc_goal_charging'],
            soc_goal_charging_stop_overnight=config['soc_goal_charging_overnight'],
            soc_threshold_after_charging=config['soc_threshold_after_charging'],
        )

        # Settings only the selected planner reads (e.g. the cost weights of the heuristic), parsed by the planner class itself
        planner_config = BETPlanningBase.registry.get(config['bet_planning_logic']).parse_config(config)

        return cls(
            dt=config["dt"],
            enable_parkings=config.get('enable_parkings', False),
            calculate_detour=config.get('calculate_detour', True),
            station_detour_time_max=config.get('cpo_max_detour_time', 300),
            destination_charging_enabled=config.get('destination_charging_enabled', False),
            enable_extended_stops=config.get('enable_extended_stops', False),
            bet_vehicle_model=config['bet_vehicle_model'],
            behavior_model=config.get('bet_behavior_model', 'planner_default'),
            battery_model=config.get('battery_model'),
            vehicle_model_simulation_stepsize=config.get('vehicle_model_simulation_stepsize', 1.0),
            battery_model_substeps=config.get('battery_model_substeps', 1),
            velocity_prediction_time_horizon=config.get('velocity_prediction_time_horizon', 10.0),

            soc_planning=config['soc_planning'],
            value_of_time_truck_eur_per_s=config.get('labor_cost_driver_per_hour', 0.0) / 3600.0,
            planning_time_horizon=config.get('planning_time_horizon', 10.0) * 3600,
            planning_time_before_start_threshold=config['planning_time_before_start_threshold'] * 3600,
            bet_charging_planning_during_disposition=config['bet_charging_planning_during_disposition'],
            allow_low_power_chargers=config['allow_low_power_chargers'],
            allow_hpc_overnight_chargers_bet=config['allow_hpc_overnight_chargers_bet'],
            allow_charging_stop_replanning=config.get('allow_charging_stop_replanning', True),
            charging_stop_replanning_frequency=config.get('charging_stop_replanning_frequency', 1.0) * 3600,
            enable_replanning_during_queueing=config.get('enable_replanning_during_queueing', True),
            charge_stop_planning_tour=ChargeStopPlanning[config.get('charge_stop_planning_tour', 'next_tour_stop')],
            max_tour_stops=int(config.get('max_tour_stops', 64)),
            planner_config=planner_config,

            reservation_start_buffer=config['reservation_start_buffer'] * 60,
            reservation_duration_buffer=config['reservation_duration_buffer'] * 60,
            max_reservable_candidates=config.get('max_reservable_candidates', 6),
            max_free_blocks_to_check_per_cp=config.get('max_free_blocks_to_check_per_cp', 3),
            reservation_yield_timer=config.get('reservation_yield_timer', 10.0) * 60,
            start_time_flexibility=[x * 3600 for x in config['start_time_flexibility']],

            allow_reparking_after_charging=config.get('allow_reparking_after_charging', True),
            reparking_allowed_charger_types=[bool(v) for v in config.get('reparking_allowed_charger_types', [True, True, True])],
            remaining_rest_time_threshold_reparking=config['remaining_rest_time_threshold_reparking'] * 3600,
            charge_price_accept=config['charge_price_accept'],
            waiting_duration_max=[v * 3600 for v in config.get('waiting_duration_max', [inf])],
            waiting_duration_max_parking=config.get('waiting_duration_max_parking', inf) * 3600,

            driving_time_max_day=config['driving_time_max_day'] * 60 * 60,
            driving_time_max_without_break=config['driving_time_max_without_break'] * 60 * 60,
            pausing_time_full=config['pausing_time_full'] * 60 * 60,
            pausing_time_split_first=config['pausing_time_split_first'] * 60 * 60,
            pausing_time_split_second=config['pausing_time_split_second'] * 60 * 60,
            overnight_time_break_min=config['overnight_time_break_min'] * 60 * 60,
            pausing_regulation=pausing_regulation,
            soc_limits=soc_limits,
            soh_initial=config['soh_initial'],
        )
