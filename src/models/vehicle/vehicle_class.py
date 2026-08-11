from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np
import pandas as pd
from numpy.typing import NDArray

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
    battery_energy_netto: Optional[float] = None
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
    powertrain_type: Optional[str] = None  # 'electric' or 'ice'
    # battery_profile: Optional[str] = None
    # cccv_ccs: Optional[Tuple[float]] = None
    # cccv_mcs: Optional[Tuple[float]] = None
    # cccv_lpc: Optional[Tuple[float]] = None
    acceleration_distribution: Optional[Tuple[float]] = None
    charging_curve: Optional[Tuple[Callable[[float], float], Callable[[float], float], Callable[[float], float]]] = None  # C-rate vs. SOC, indexed by ChargerType.value (ccs, mcs, lpc)

    def create_charging_curve(self, hull_soc: NDArray[np.float64], hull_c_rate: NDArray[np.float64]) -> Tuple[Callable[[float], float], Callable[[float], float], Callable[[float], float]]:
        """Build one C-rate-vs-SOC curve per charger type, capped by the shared cell-chemistry hull curve (fastest C-rate the cell chemistry can ever accept, vs. SOC)."""
        curves = []
        for power_kw in self.charging_power_max:
            target_c_rate = power_kw / self.battery_energy_netto  # kW / kWh = 1/h
            curves.append(lambda soc, tc=target_c_rate: np.minimum(tc, np.interp(soc, hull_soc, hull_c_rate)))
        return tuple(curves)

    def create_acceleration_distribution(self, acceleration_profile_data: pd.DataFrame) -> Tuple[Tuple[float, float, float, float], ...]:
        """Parse average acceleration/deceleration per speed bin [m/s] into (low, high, acc_pos, acc_neg) tuples."""
        def _parse_speed_bin(speed_bin):
            low, high = speed_bin.strip('[]()').split(',')
            return float(low), float(high)
        return tuple(
            (*_parse_speed_bin(row.speed_bin), row.avg_acc_pos, row.avg_acc_neg)
            for row in acceleration_profile_data.itertuples()
        )