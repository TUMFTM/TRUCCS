from abc import ABC, abstractmethod
import numpy as np
from utils.enums import ChargerType


class BatteryModelBase(ABC):
    def __init__(self, agent):
        self.agent = agent  # the agent whose state we will update

    @abstractmethod
    def battery_charging(self) -> None:
        """Update the agent's state according to this movement strategy"""
        pass


class BatteryModelSimple(BatteryModelBase):
    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Vehicle gives maximum C-rate depending on the current SOC. Charging station power limits are taking into account via OCV (CC-CV charging) curve.
        Charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0
        battery_capacity = self.agent.vehicle_class.battery_energy_netto / self.agent.vehicle_class.vehicle_voltage * 1000.0  # in Ah

        for _ in range(substeps):
            ## Current limitation from battery C-rate curve
            electric_current_max_c_rate = -self.agent.vehicle_class.charging_curve[charger_type.value](soc) * battery_capacity  # in A

            ## Current limitation from charging station power limit and OCV-curve (CC-CV charging)
            charging_power_max = -station_power_max * 1000 * self.agent.vehicle_class.efficiency_charging
            electric_current_max_charging_station = charging_power_max / self.agent.vehicle_class.vehicle_voltage  # in A

            ## Limit battery current (both bounds are negative; the tighter constraint is the less-negative one)
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)

            charging_power = - battery_current * self.agent.battery_class.pack_voltage_nom
            delta_soc = -battery_current * h / (battery_capacity * 3600)

            # Prevent overcharging
            if (soc + delta_soc) - soc_goal > 1e-6:
                delta_soc = soc_goal - soc

            soc += delta_soc
            total_energy += charging_power * h
            total_current += battery_current

            if soc >= soc_goal:
                break
        
        avg_power = total_energy / dt
        avg_c_rate = total_current / substeps / battery_capacity
        
        return abs(avg_power), abs(avg_c_rate), soc - soc_start



    def battery_discharging(self, power_req_total=None, soc_start=None, vehicle_velocity=None, dt=None, substeps=None):
        """Compute SOC reduction from the required power demand for one timestep using an OCV-resistance model."""

        h = dt / substeps   # in seconds
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0
        battery_capacity = self.agent.vehicle_class.battery_energy_netto / self.agent.vehicle_class.vehicle_voltage * 1000.0  # in Ah

        # Approaches 2 & 3: power pre-computed by vehicle_model_dt (includes elevation, approach 3 additionally includes acceleration and regenerative braking).
        if power_req_total is not None:
            power_req = power_req_total

        # Approach 1: empirical step function based on velocity threshold.
        else:
            if vehicle_velocity > 50 / 3.6:
                consumption_kWh_km = self.agent.consumption_parametrization[1]  # highway, kWh/km
            else:
                consumption_kWh_km = self.agent.consumption_parametrization[0]  # urban, kWh/km
            power_req = consumption_kWh_km * 3600 * vehicle_velocity  # in W

        for _ in range(substeps):
            battery_current = power_req / self.agent.vehicle_class.vehicle_voltage  # in A
            delta_soc = -battery_current * h / (battery_capacity * 3600)
            soc += delta_soc
            total_energy += power_req * h # Convert Ws
            total_current += battery_current
        
        avg_power = total_energy / dt if dt != 0.0 else 0.0  # Convert back to W
        avg_c_rate = total_current / substeps / battery_capacity
        # print(self.agent.unique_id, avg_power, avg_c_rate, soc - soc_start, total_energy)
        return abs(avg_c_rate), abs(avg_power), soc - soc_start
    


class BatteryModelCRate(BatteryModelBase):
    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Vehicle gives maximum C-rate depending on the current SOC. Charging station power limits are taking into account via OCV (CC-CV charging) curve.
        Charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0

        for _ in range(substeps):
            ## Current limitation from battery C-rate curve
            electric_current_max_c_rate = -self.agent.vehicle_class.charging_curve[charger_type.value](soc) * self.agent.battery_class.battery_capacity  # in A

            ## Current limitation from charging station power limit and OCV-curve (CC-CV charging)
            # Use linear interpolation to find the OCV and internal resistance at the current SOC
            ocv = np.interp(soc, self.agent.battery_class.ocv_charge[:, 0], self.agent.battery_class.ocv_charge[:, 1])
            # Get the resistance for charging at the current SOC
            resistance_internal = np.interp(soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 1])
            # Set charging power negative for charging calculation
            charging_power_max = -station_power_max * 1000 * self.agent.vehicle_class.efficiency_charging

            discriminant = ocv**2 - 4 * charging_power_max * resistance_internal
            electric_current_max_charging_station = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
            pack_voltage = ocv - electric_current_max_charging_station * resistance_internal

            # Limit by pack voltage
            if pack_voltage > self.agent.battery_class.pack_voltage_max:
                pack_voltage = self.agent.battery_class.pack_voltage_max
                electric_current_max_charging_station = (ocv - pack_voltage) / resistance_internal

            ## Limit battery current (both bounds are negative; the tighter constraint is the less-negative one)
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)

            pack_voltage = ocv - battery_current * resistance_internal
            charging_power = - pack_voltage * battery_current
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)

            # Prevent overcharging
            if (soc + delta_soc) - soc_goal > 1e-6:
                delta_soc = soc_goal - soc

            soc += delta_soc
            total_energy += charging_power * h
            total_current += battery_current

            if soc >= soc_goal:
                break
        
        avg_power = total_energy / dt
        avg_c_rate = total_current / substeps / self.agent.battery_class.battery_capacity
        
        return abs(avg_power), abs(avg_c_rate), soc - soc_start



    def battery_discharging(self, power_req_total=None, soc_start=None, vehicle_velocity=None, dt=None, substeps=None):
        """Compute SOC reduction from the required power demand for one timestep using an OCV-resistance model."""

        h = dt / substeps   # in seconds
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0

        # Approaches 2 & 3: power pre-computed by vehicle_model_dt (includes elevation;
        # approach 3 additionally includes acceleration and regenerative braking).
        if power_req_total is not None:
            power_req = power_req_total

        # Approach 1: empirical step function based on velocity threshold.
        else:
            if vehicle_velocity > 50 / 3.6:
                consumption_kWh_km = self.agent.consumption_parametrization[1]  # highway, kWh/km
            else:
                consumption_kWh_km = self.agent.consumption_parametrization[0]  # urban, kWh/km
            power_req = consumption_kWh_km * 3600 * vehicle_velocity  # in W

        for _ in range(substeps):
            ocv = np.interp(soc, self.agent.battery_class.ocv_discharge[:, 0], self.agent.battery_class.ocv_discharge[:, 1])  # in V
            resistance_internal = np.interp(soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 2]) # in Ohm
            discriminant = ocv ** 2 - 4 * power_req * resistance_internal   # in V^2
            if discriminant < 0:
                # Set power_req_total to the maximum possible power
                power_req = ocv ** 2 / (4 * resistance_internal)
                discriminant = 0.0
                # print(f"Warning: Requested power exceeds maximum possible power. Setting to max possible: {power_req:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
            # else:
            #     power_available = power_req_avg
            #     # print(f"BET ID {self.agent.unique_id}, Substep {_}: Requested power: {power_req_avg:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
            
            battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)
            # if battery_current != 0:
            #     print(f"timestep={_*h} s, I={battery_current:.6f} A, {delta_soc:.6f} delta SOC, {power_req:.2f} W, OCV: {ocv:.2f} V, R_int: {resistance_internal:.4f} Ohm")
            soc += delta_soc
            total_energy += power_req * h # Convert Ws
            total_current += battery_current
        
        avg_power = total_energy / dt if dt != 0.0 else 0.0  # Convert back to W
        avg_c_rate = total_current / substeps / self.agent.battery_class.battery_capacity
        # print(self.agent.unique_id, avg_power, avg_c_rate, soc - soc_start, total_energy)
        return abs(avg_c_rate), abs(avg_power), soc - soc_start
        


class BatteryModelOCV(BatteryModelBase):
    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Simulate CC-CV charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0
        if charger_type == ChargerType.lpc:
            charger_type = ChargerType.ccs  # Use CCS curve for LPC chargers, as they are not supported by the battery model directly

        for _ in range(substeps):
            # Use linear interpolation to find the OCV and internal resistance at the current SOC
            ocv = np.interp(soc, self.agent.battery_class.ocv_charge[:, 0], self.agent.battery_class.ocv_charge[:, 1])
            # Get the resistance for charging at the current SOC
            resistance_internal = np.interp(soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 1])
            # Set charging power negative for charging calculation
            # 
            charging_power_max = -min(self.agent.vehicle_class.charging_power_max[charger_type.value], station_power_max) * 1000 * self.agent.vehicle_class.efficiency_charging

            discriminant = ocv**2 - 4 * charging_power_max * resistance_internal
            battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
            pack_voltage = ocv - battery_current * resistance_internal

            # Limit by pack voltage
            if pack_voltage > self.agent.battery_class.pack_voltage_max:
                pack_voltage = self.agent.battery_class.pack_voltage_max
                battery_current = (ocv - pack_voltage) / resistance_internal
                charging_power = pack_voltage * battery_current
            else:
                charging_power = charging_power_max

            charging_power = -charging_power
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)

            # Prevent overcharging
            if (soc + delta_soc) - soc_goal > 1e-6:
                delta_soc = soc_goal - soc

            soc += delta_soc
            total_energy += charging_power * h
            total_current += battery_current

            if soc >= soc_goal:
                break
        
        avg_power = total_energy / dt
        avg_c_rate = total_current / substeps / self.agent.battery_class.battery_capacity
        
        return abs(avg_power), abs(avg_c_rate), soc - soc_start



    def battery_discharging(self, power_req_total=None, soc_start=None, vehicle_velocity=None, dt=None, substeps=None):
        """Compute SOC reduction from the required power demand for one timestep using an OCV-resistance model.

        Three approaches are available, selected at the movement-model level (ascending computational load):

        Approach 1 – Empirical (BETMovementBasicModel):
            Called with vehicle_velocity only. Two fixed consumption values (urban / highway)
            selected by a 50 km/h threshold.  P = consumption_kWh_km * 3600 * v
            Fastest; no vehicle physics parameters required beyond consumption_parametrization.

        Approach 2 – Physics with elevation, no acceleration (BETMovementSimpleModel):
            vehicle_model_dt is called with acceleration=0. It computes power_req_total from
            F_rr + F_aero + F_gravity (road grade included) and passes it here.
            Captures v³ aero drag and elevation changes; ignores inertial forces.

        Approach 3 – Full physics (BETMovementAccelerationModel):
            vehicle_model_dt is called with real acceleration. power_req_total includes
            F_rr + F_aero + F_gravity + F_inertia and accounts for regenerative braking.
            Most accurate; highest computational load.
        """

        h = dt / substeps   # in seconds
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0

        # Approaches 2 & 3: power pre-computed by vehicle_model_dt (includes elevation;
        # approach 3 additionally includes acceleration and regenerative braking).
        if power_req_total is not None:
            power_req = power_req_total

        # Approach 1: empirical step function based on velocity threshold.
        else:
            if vehicle_velocity > 50 / 3.6:
                consumption_kWh_km = self.agent.consumption_parametrization[1]  # highway, kWh/km
            else:
                consumption_kWh_km = self.agent.consumption_parametrization[0]  # urban, kWh/km
            power_req = consumption_kWh_km * 3600 * vehicle_velocity  # in W

        for _ in range(substeps):
            ocv = np.interp(soc, self.agent.battery_class.ocv_discharge[:, 0], self.agent.battery_class.ocv_discharge[:, 1])  # in V
            resistance_internal = np.interp(soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 2]) # in Ohm
            discriminant = ocv ** 2 - 4 * power_req * resistance_internal   # in V^2
            if discriminant < 0:
                # Set power_req_total to the maximum possible power
                power_req = ocv ** 2 / (4 * resistance_internal)
                discriminant = 0.0
                # print(f"Warning: Requested power exceeds maximum possible power. Setting to max possible: {power_req:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
            # else:
            #     power_available = power_req_avg
            #     # print(f"BET ID {self.agent.unique_id}, Substep {_}: Requested power: {power_req_avg:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
            
            battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)
            # if battery_current != 0:
            #     print(f"timestep={_*h} s, I={battery_current:.6f} A, {delta_soc:.6f} delta SOC, {power_req:.2f} W, OCV: {ocv:.2f} V, R_int: {resistance_internal:.4f} Ohm")
            soc += delta_soc
            total_energy += power_req * h # Convert Ws
            total_current += battery_current
        
        avg_power = total_energy / dt if dt != 0.0 else 0.0  # Convert back to W
        avg_c_rate = total_current / substeps / self.agent.battery_class.battery_capacity
        # print(self.agent.unique_id, avg_power, avg_c_rate, soc - soc_start, total_energy)
        return abs(avg_c_rate), abs(avg_power), soc - soc_start


# class BatteryModelAdvanced(BatteryModelBase):
#     def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
#         """Simulate advanced CC-CV charging for one timestep and return average power, C-rate, and SOC delta."""
#         h = dt / substeps
#         soc = soc_start
#         total_energy = 0.0
#         total_current = 0.0

#         for _ in range(substeps):
#             # Use linear interpolation to find the OCV and internal resistance at the current SOC
#             ocv = np.interp(soc, self.agent.battery_class.ocv_charge[:, 0], self.agent.battery_class.ocv_charge[:, 1])
#             # Get the resistance for charging at the current SOC
#             resistance_internal = np.interp(soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 1])
#             # Set charging power negative for calculation
#             charging_power_max = -min(self.agent.vehicle_class.charging_power_max[charger_type.value], station_power_max) * 1000

#             discriminant = ocv**2 - 4 * charging_power_max * resistance_internal
#             battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
#             pack_voltage = ocv - battery_current * resistance_internal

#             # Limit by pack voltage
#             if pack_voltage > self.agent.battery_class.pack_voltage_max:
#                 pack_voltage = self.agent.battery_class.pack_voltage_max
#                 battery_current = (ocv - pack_voltage) / resistance_internal
#                 charging_power = pack_voltage * battery_current
#             else:
#                 charging_power = charging_power_max

#             charging_power = abs(charging_power)  # Set charging power back to positive for output
#             delta_soc = abs(battery_current * h / (self.agent.battery_class.battery_capacity * 3600))

#             # Prevent overcharging
#             if (soc + delta_soc) - soc_goal > 1e-6:
#                 delta_soc = soc_goal - soc

#             soc += delta_soc
#             total_energy += charging_power * h
#             total_current += abs(battery_current)

#             if soc >= soc_goal:
#                 break
        
#         avg_power = total_energy / dt
#         avg_c_rate = total_current / substeps / self.agent.battery_class.battery_capacity
        
#         return avg_power, avg_c_rate, soc - soc_start
    

#         #     c_rate = abs(battery_current / self.agent.battery_class.battery_capacity)  # Use the real battery capacity for C-rate calculation
#         #     delta_soc = abs(battery_current * dt / (self.agent.battery_class.battery_capacity * 3600))

#         # # # Use the specific charging curve, depending on if CCS or MCS is used
#         # # if self.agent.break_stats[3] == ChargerType.ccs.value:
#         # #     c_rate_max = self.charging_curve_ccs(self.agent.soc)
#         # # elif self.agent.break_stats[3] == ChargerType.mcs.value:
#         # #     c_rate_max = self.charging_curve_mcs(self.agent.soc)
        
#         # # # TODO: R_int correct berechnen
#         # # # TODO: Berechnung hier stimmt noch nicht
#         # # R_int_charge = self.agent.battery_properties[4] * self.agent.battery_resistance_internal(self.agent.soc) / self.agent.battery_properties[3]
#         # # # R_int_charge = self.agent.battery_properties[4] / (self.agent.battery_properties[3] * (1 / self.agent.battery_resistance_internal(self.agent.soc)))
#         # # U_charge = self.agent.battery_charge_ocv(self.agent.soc)
#         # # # c_rate_max = vehicle.charging_curve(vehicle.soc)
#         # # I_charge = c_rate_max * self.agent.battery_properties[5]    # vehicle.battery_properties[5] = Q_battery = cell_capacity * n_cell_parallel       #vehicle.cell_properties[0] * vehicle.cell_properties[1]
#         # # power_charging_max = (U_charge ** 2 - (U_charge - 2 * R_int_charge * I_charge) ** 2) / (4 * R_int_charge)
        
        

        

#         # discriminant = ocv ** 2 - 4 * charging_power_max * resistance_internal
        
#         # # if discriminant < 0:
#         # #     # Set charging_power_max to the maximum possible power (which occurs at the vertex of the parabola defined by the OCV and internal resistance)
#         # #     charging_power_max = ocv ** 2 / (4 * resistance_internal)
#         # #     discriminant = 0.0
#         # #     print(f"Requested charging power exceeds maximum possible power. Setting to max possible: {charging_power_max:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
#         # battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)
#         # pack_voltage = ocv - battery_current * resistance_internal
        
#         # # print(discriminant, np.sqrt(discriminant), soc_start, ocv, resistance_internal, charging_power_max, battery_current, pack_voltage, self.agent.battery_class.pack_voltage_max)
#         # # print(f"Pack voltage before limit: {pack_voltage:.2f} V, battery current before limit: {battery_current:.2f} A, charging power before limit: {-charging_power_max:.2f} W")
        
#         # # print(discriminant, np.sqrt(discriminant), soc_start, ocv, resistance_internal, charging_power, battery_current, pack_voltage, self.agent.battery_class.pack_voltage_max)
        
        
#         # # print(f"BET-ID: {self.agent.unique_id}, timestep: {self.agent.model.timestep}, Charging: soc={self.agent.soc:.4f}, current capacity={self.agent.soc*self.agent.battery_class.battery_capacity:.2f} Ah, resistance_internal={resistance_internal:.4f} Ohm, pack_voltage={pack_voltage:.2f} V, pack_current={battery_current:.2f} A, charging_power={charging_power:.2f} W, c_rate={c_rate:.2f}, delta_soc={delta_soc:.4f}")
#         # # # Limit the power
#         # # charging_power = pack_voltage * battery_current
#         # # if charging_power > charging_power_max:
#         # #     charging_power = charging_power_max
#         # #     battery_current = charging_power / pack_voltage

        
            
#         # return charging_power, c_rate, delta_soc


#     def battery_discharging(self, power_req_total, dt):
#         """Compute SOC reduction from total power demand over one timestep using OCV and internal resistance."""
#         #TODO: Not working at the moment
#         # Use linear interpolation to find the OCV and internal resistance at the current SOC
#         # Make requested power negative for discharging calculation
#         # power_req_total = -power_req_total
        
#         ocv = np.interp(self.agent.soc, self.agent.battery_class.ocv_charge[:, 0], self.agent.battery_class.ocv_charge[:, 1])
#         # Get the resistance for charging at the current SOC
#         resistance_internal = np.interp(self.agent.soc, self.agent.battery_class.resistance_internal[:, 0], self.agent.battery_class.resistance_internal[:, 2])

#         discriminant = ocv ** 2 - 4 * power_req_total * resistance_internal
#         if discriminant < 0:
#             # Set power_req_total to the maximum possible power (which occurs at the vertex of the parabola defined by the OCV and internal resistance)
#             # print(f": Requested power: {power_req_total:.2f} W")
#             power_available = ocv ** 2 / (4 * resistance_internal)
#             discriminant = 0.0
#         else:
#             power_available = power_req_total
            
#             # print(f": Requested power: {power_req_total:.2f} W, OCV: {ocv:.2f} V, Internal Resistance: {resistance_internal:.4f} Ohm")
#         # charging_power_max = min(self.agent.vehicle_class.charging_power_max[self.agent.break_stats[3]], station_power_max)
#         battery_current = (ocv - np.sqrt(discriminant)) / (2 * resistance_internal)

#         c_rate = abs(battery_current / self.agent.battery_class.battery_capacity)  # Use the real battery capacity for C-rate calculation
#         delta_soc = c_rate * dt / 3600.0
        
#         return c_rate, delta_soc, power_available