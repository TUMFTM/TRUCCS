from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class BatteryCellClass:
    battery_mass: Optional[float] = None  # in kg
    battery_capacity: Optional[float] = None  # in Ah
    pack_capacity: Optional[float] = None  # in Ah
    pack_voltage_min: Optional[float] = None  # in V
    pack_voltage_nom: Optional[float] = None  # in V
    pack_voltage_max: Optional[float] = None  # in V
    resistance_internal: Optional[NDArray[np.float64]] = None
    ocv_charge: Optional[NDArray[np.float64]] = None
    ocv_discharge: Optional[NDArray[np.float64]] = None
    n_cell_total: Optional[int] = None
    n_cell_serial: Optional[int] = None
    n_cell_parallel: Optional[int] = None
    n_battery_packs: Optional[int] = None
    soc_min: Optional[float] = None
    soc_max: Optional[float] = None
    cell_capacity_nom: Optional[float] = None
    cell_voltage_nom: Optional[float] = None
    cell_voltage_min: Optional[float] = None
    cell_voltage_max: Optional[float] = None
    cell_mass: Optional[float] = None
    soc_threshold_charging_stop: Optional[float] = None

def size_usable_soc_window(ocv_soc: NDArray[np.float64], ocv_pack_voltage: NDArray[np.float64], capacity_pack: float,
                           energy_netto_pack: float, soc_max: float) -> tuple[float, float]:
    """Size the usable SOC window of one pack by energy and return (soc_min, pack_voltage_nom).

    ocv_soc / ocv_pack_voltage are the open-circuit voltage curve of the pack over the *cell* SOC
    (0..1, ascending; voltage already scaled by the cells in series), capacity_pack is the pack's
    full charge in Ah, energy_netto_pack the net energy in kWh the window has to hold.

    soc_min is found by integrating the curve downward from soc_max until energy_netto_pack is
    reached. pack_voltage_nom is the mean voltage over that window, so that
    capacity * (soc_max - soc_min) * pack_voltage_nom is exactly the net energy: the simple battery
    model (which values every Ah at pack_voltage_nom) and the OCV-based models (which value it at
    the curve) then hold the same energy. Sizing the window from Ah at the cell's datasheet nominal
    voltage instead handed the OCV-based models ~3.6 % more energy than the stated net value
    (497 kWh for the 480 kWh NMC_4680 pack), because that voltage lies below the curve's mean.
    """
    energy_cum = np.concatenate(([0.0], np.cumsum(0.5 * (ocv_pack_voltage[1:] + ocv_pack_voltage[:-1]) * np.diff(ocv_soc)))) * capacity_pack / 1000.0  # kWh stored below each curve point
    energy_at_soc_max = float(np.interp(soc_max, ocv_soc, energy_cum))
    if energy_at_soc_max < energy_netto_pack:
        raise ValueError(f"Battery pack too small: {energy_netto_pack:.1f} kWh net requested, but the cells hold only {energy_at_soc_max:.1f} kWh below soc_max={soc_max}.")
    soc_min = float(np.interp(energy_at_soc_max - energy_netto_pack, energy_cum, ocv_soc))
    pack_voltage_nom = energy_netto_pack * 1000.0 / (capacity_pack * (soc_max - soc_min))
    return soc_min, pack_voltage_nom
