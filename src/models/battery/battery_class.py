from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class BatteryCellClass:
    battery_mass: Optional[float] = None,  # in kg
    battery_capacity: Optional[float] = None,  # in Ah
    pack_capacity: Optional[float] = None,  # in Ah
    pack_voltage_min: Optional[float] = None,  # in V
    pack_voltage_nom: Optional[float] = None,  # in V
    pack_voltage_max: Optional[float] = None,  # in V
    resistance_internal: Optional[NDArray[np.float64]] = None,
    ocv_charge: Optional[NDArray[np.float64]] = None,
    # ocv_discharge: Optional[NDArray[np.float64]] = None,
    n_cell_total: Optional[int] = None,
    n_cell_serial: Optional[int] = None,
    n_cell_parallel: Optional[int] = None,
    n_battery_packs: Optional[int] = None,
    soc_min: Optional[float] = None,
    soc_max: Optional[float] = None,
    cell_capacity_nom: Optional[float] = None,
    cell_voltage_nom: Optional[float] = None,
    cell_voltage_min: Optional[float] = None,
    cell_voltage_max: Optional[float] = None,
    cell_mass: Optional[float] = None,
    soc_threshold_charging_stop: Optional[float] = None