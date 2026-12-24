from abc import ABC, abstractmethod

import numpy as np


class PowerDemandModelBase(ABC):
    """Interface between the vehicle and the battery: the vehicle model turns a driving state
    into a power demand [W], the battery model turns that power into a change of SOC
    (battery_model.battery_discharging). Neither side knows how the other one works, so any
    vehicle model can be combined with any battery model.

    Every bet_vehicle_model has one of these as agent.power_demand_model:
    PowerDemandConsumption (basic) or PowerDemandLongitudinal (longitudinal / longitudinal_acc).
    """

    def __init__(self, agent):
        self.agent = agent

    @abstractmethod
    def delta_soc_constant_speed(self, velocity, soc, dt):
        """Change of SOC from driving dt seconds at a constant velocity [m/s] on flat terrain.

        Used wherever a stretch is known only by its distance and duration, without a segment
        profile: the detour legs between route and station (planned and driven) and the virtual
        corridor outside the simulation area.
        """


class PowerDemandConsumption(PowerDemandModelBase):
    """Empirical consumption model (bet_vehicle_model 'basic'): two fixed consumption values
    [kWh/km] from agent.consumption_parametrization, urban below 50 km/h and highway above."""

    def power_from_consumption(self, velocity):
        """Power demand [W] at a velocity [m/s]."""
        if velocity > 50 / 3.6:
            consumption_kWh_km = self.agent.consumption_parametrization[1]  # highway, kWh/km
        else:
            consumption_kWh_km = self.agent.consumption_parametrization[0]  # urban, kWh/km
        return consumption_kWh_km * 3600 * velocity  # in W

    def power_from_consumption_array(self, velocity):
        """power_from_consumption for an array of velocities, element for element the same value."""
        consumption_kWh_km = np.where(velocity > 50.0 / 3.6,
                                      self.agent.consumption_parametrization[1],
                                      self.agent.consumption_parametrization[0])
        return consumption_kWh_km * 3600.0 * velocity

    def delta_soc_constant_speed(self, velocity, soc, dt):
        _, _, delta_soc = self.agent.battery_model.battery_discharging(
            power_req=self.power_from_consumption(velocity), soc_start=soc, dt=dt,
            substeps=self.agent.battery_model_substeps)
        return delta_soc
