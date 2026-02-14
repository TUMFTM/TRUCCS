from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass(frozen=False)
class VehicleClass:    
    height: Optional[float] = None
    width: Optional[float] = None
    length: Optional[float] = None
    c_w: Optional[float] = None
    c_rr: Optional[float] = None
    rotational_mass_factor: Optional[float] = None
    mass_empty: Optional[float] = None
    mass_max: Optional[float] = None
    payload_max: Optional[float] = None
    consumption_zero_mass: Optional[float] = None
    consumption_slope_mass: Optional[float] = None
    consumption_urban_factor: Optional[float] = None
    battery_capacity_netto: Optional[float] = None
    charging_power_max: Optional[Tuple[float]] = None
    mcs_enabled: Optional[bool] = None
    efficiency_charging: Optional[float] = None
    efficiency_drivetrain: Optional[float] = None
    power_em_continuous: Optional[float] = None
    power_em_max: Optional[Tuple[float]] = None
    power_aux_consumers: Optional[float] = None
    velocity_max: Optional[float] = None
    battery_cell_type: Optional[str] = None
    vehicle_voltage: Optional[float] = None
    number_battery_packs: Optional[int] = None
    # battery_profile: Optional[str] = None
    # cccv_ccs: Optional[Tuple[float]] = None
    # cccv_mcs: Optional[Tuple[float]] = None
    # cccv_lpc: Optional[Tuple[float]] = None
    acceleration_distribution: Optional[Tuple[float]] = None