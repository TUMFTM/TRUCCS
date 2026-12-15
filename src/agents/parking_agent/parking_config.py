"""Fleet-wide settings of the standalone parking lots, parsed once from the run configuration.

Every PARKING agent in a run shares the same configuration dict. `ParkingConfig.from_dict` reads
the keys the agent itself needs exactly once (main.py builds a single instance and hands it to
`PARKING.create_agents`), with every unit conversion applied here so that the agent only sees
seconds. The rules are those of agents/cpo_agent/cpo_config.py: lookup semantics unchanged, plain
Python values, frozen and shared, per-lot quantities (position, parking spots) stay separate
`create_agents` columns.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class ParkingConfig:
    ## Simulation
    dt: float                                # [s] simulation timestep
    start_time: float                        # [s] simulation start as a POSIX timestamp

    ## Size of the lots
    override_n_parking_spots: bool           # use n_parking_spots for every lot instead of the parking_list value
    n_parking_spots: int                     # spots per lot when overriding
    parking_expansion_factor: float          # scales the number of spots of every lot

    ## Reservation
    booking_logic: str                       # 'no_reservation' or the name of the parking reservation controller
    time_split_reservation_schedule: float   # [s] slot width of the reservation schedule

    ## Waiting-time estimate
    waiting_time_approximation: bool
    pausing_time_full_approximation: float   # [s]
    informed_stops: bool

    @classmethod
    def from_dict(cls, config) -> "ParkingConfig":
        return cls(
            dt=config["dt"],
            start_time=pd.to_datetime(config['start_time_simulation'], format="%Y-%m-%d %H:%M:%S").tz_localize(config['timezone_simulation']).timestamp(),

            override_n_parking_spots=config['override_n_parking_spots'],
            n_parking_spots=config['n_parking_spots'],
            parking_expansion_factor=config['parking_expansion_factor'],

            booking_logic=config.get("parking_booking_logic", "no_reservation"),
            time_split_reservation_schedule=config['time_split_reservation_schedule'] * 60,   # [min] -> [s]

            waiting_time_approximation=config['waiting_time_approximation'],
            pausing_time_full_approximation=config['pausing_time_full'] * 3600,               # [h] -> [s]
            informed_stops=config['cpo_informed_stops'],
        )
