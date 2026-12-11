"""Fleet-wide CPO settings, parsed once from the run configuration.

Every CPO in a run shares the same configuration dict. `CPOConfig.from_dict` reads the keys the
CPO agent itself needs exactly once (main.py builds a single instance and hands it to
`CPO.create_agents`), with every unit conversion applied here so that the agent only sees seconds.

Rules for this file (the same as for agents/bet_agent/bet_config.py):

- Each field keeps the lookup semantics the agent constructor had: a key that was read with
  `config[key]` (KeyError when missing) is still read that way; one read with
  `config.get(key, default)` keeps its default.
- Values are plain Python types. The dataclass is frozen and shared by every CPO, so nothing in
  it is mutated per agent; the agent builds its own lists/arrays from the tuples here.
- Per-site quantities (position, grid connection power, parking spots, ...) do not belong here:
  they come in as separate `create_agents` columns. Neither do settings that are drawn per
  agent: the charging prices are kept as configured and sampled by each CPO.
- A pluggable module reads its own settings from `agent.config` (facility models, reservation
  controllers, parking_lot_logic), so adding one does not mean extending this file.
"""
from dataclasses import dataclass

import pandas as pd

from utils.enums import (CPOIntelligence, CPOReservationAssignmentPolicy, CPOReservationMisusePolicy,
                         CPReservationPriceLogic, ReservationOfferMode)


@dataclass(frozen=True, slots=True)
class CPOConfig:
    ## Simulation
    dt: float                                       # [s] simulation timestep
    start_time: float                               # [s] simulation start as a POSIX timestamp
    cis_expansion_factor: float                     # scales the site and charging power of every site

    ## Pluggable modules
    behavior_intelligence: CPOIntelligence
    energy_management: str                          # name of the CSMS (agents/cpo_agent/csms)
    booking_logic: str                              # 'no_reservation' or the name of the reservation controller (agents/cpo_agent/scheduling_model)
    parking_lot_booking_logic: str                  # 'no_reservation' or the name of the parking reservation controller (agents/parking_agent/scheduling_model)
    facility_model: str                             # name of the facility model (agents/cpo_agent/facility_model)

    ## Reservation
    reservation_assignment_policy: CPOReservationAssignmentPolicy
    reservation_misuse_policy: CPOReservationMisusePolicy
    reservation_offer_mode: ReservationOfferMode
    time_split_reservation_schedule: float          # [s] slot width of the reservation schedules
    time_delay_reserved_bet_removal: float          # [s]
    allowed_max_time_before_reservation: float      # [s]
    allowed_min_time_before_reservation: float      # [s]
    reservation_duration_min: tuple                 # [s] shortest window booked, per charger type (CCS, MCS, LPC)
    queue_window_offers_per_step: int               # free_schedule only

    ## Prices
    charging_price: tuple                           # (CCS, MCS, LPC) as configured: a value or a range each CPO samples from
    reservation_price: tuple                        # (CCS, MCS, LPC)
    reservation_price_logic: tuple                  # CPReservationPriceLogic per charger type
    charging_price_info_flag: bool

    ## Chargers and power sharing, per charger type
    power_factor_ccs: float
    power_factor_mcs: float
    power_factor_lpc: float
    ccs_power_max: float                            # [kW]
    mcs_power_max: float                            # [kW]
    lpc_power_max: float                            # [kW]
    power_share_ccs: float
    power_share_mcs: float
    power_share_lpc: float
    allow_hpc_overnight_chargers: bool
    allow_lpc_onroute_charger: bool

    ## Waiting-time estimate
    waiting_time_approximation: bool
    max_cp_blocking_time_approximation: tuple       # [s] per charger type (CCS, MCS, LPC)
    pausing_time_full_approximation: float          # [s]
    informed_stops: bool

    @classmethod
    def from_dict(cls, config) -> "CPOConfig":
        return cls(
            dt=config["dt"],
            start_time=pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(config['timezone_simulation']).timestamp(),
            cis_expansion_factor=config['CIS_expansion_factor'],

            behavior_intelligence=CPOIntelligence[config['cpo_behavior_intelligence']],
            energy_management=config['cpo_energy_management'],
            booking_logic=config['cpo_booking_logic'],
            parking_lot_booking_logic=config['parking_lot_booking_logic'],
            facility_model=config.get('cpo_facility_model', 'power_share'),

            reservation_assignment_policy=CPOReservationAssignmentPolicy[config['reservation_assignment_policy']],
            reservation_misuse_policy=CPOReservationMisusePolicy[config['reservation_misuse_policy']],
            reservation_offer_mode=ReservationOfferMode[config.get('reservation_offer_mode', ReservationOfferMode.fixed_windows.name)],
            time_split_reservation_schedule=config['time_split_reservation_schedule'] * 60,                 # [min] -> [s]
            time_delay_reserved_bet_removal=config['cpo_time_delay_reserved_bet_removal'] * 60,             # [min] -> [s]
            allowed_max_time_before_reservation=config['cpo_allowed_max_time_before_reservation'] * 60.0,   # [min] -> [s]
            allowed_min_time_before_reservation=config['cpo_allowed_min_time_before_reservation'] * 60.0,   # [min] -> [s]
            reservation_duration_min=tuple(float(v) * 60.0 for v in config.get('reservation_duration_min', [0.0, 0.0, 0.0])),  # [min] -> [s]
            queue_window_offers_per_step=int(config.get('queue_window_offers_per_step', 3)),

            charging_price=(config['charging_price_ccs'], config['charging_price_mcs'], config['charging_price_lpc']),
            reservation_price=(config['reservation_price_ccs'], config['reservation_price_mcs'], config['reservation_price_lpc']),
            reservation_price_logic=tuple(CPReservationPriceLogic[config['reservation_price_logic'][i]] for i in range(3)),
            charging_price_info_flag=config['charging_price_info_flag'],

            power_factor_ccs=config['power_factor_ccs'],
            power_factor_mcs=config['power_factor_mcs'],
            power_factor_lpc=config['power_factor_lpc'],
            ccs_power_max=config['ccs_power_max'],
            mcs_power_max=config['mcs_power_max'],
            lpc_power_max=config['lpc_power_max'],
            power_share_ccs=config['power_share_ccs'],
            power_share_mcs=config['power_share_mcs'],
            power_share_lpc=config['power_share_lpc'],
            allow_hpc_overnight_chargers=config['allow_hpc_overnight_chargers_cpo'],
            allow_lpc_onroute_charger=config['allow_lpc_onroute_charger_cpo'],

            waiting_time_approximation=config['waiting_time_approximation'],
            max_cp_blocking_time_approximation=tuple(v * 3600 for v in config['max_cp_blocking_time_approximation']),  # [h] -> [s]
            pausing_time_full_approximation=config['pausing_time_full'] * 3600,                                       # [h] -> [s]
            informed_stops=config['cpo_informed_stops'],
        )
