from abc import ABC, abstractmethod
import numba
import numpy as np
from utils.enums import ChargerType


class BatteryModelBase(ABC):
    def __init__(self, agent):
        self.agent = agent  # the agent whose state we will update

    @abstractmethod
    def battery_charging(self) -> None:
        """Update the agent's state according to this movement strategy"""
        pass


# The two _discharge_loop_* functions below are numba-compiled, per-segment-looped counterparts of
# battery_discharging(power_req_total=None, ...) (approach 1, the empirical velocity-threshold step
# function) on the battery model classes further down. Each is a direct, structurally faithful
# translation of the matching scalar method's approach-1 branch - same operations, same order,
# including the inner substeps loop - just run once for a whole (velocity, dt) array from a single
# call instead of once per element from a Python loop, and JIT-compiled so that loop itself is not
# interpreted. They must be kept in sync with the scalar battery_discharging methods they mirror if
# that formula ever changes; planning code that needs the SOC trajectory over many segments at once
# (e.g. charging reachability planning) calls these instead of looping in Python.
#
# numba's nopython mode cannot efficiently call bound methods with self.agent.* attribute access,
# so these are free functions operating on primitive arrays/scalars - the owning battery model
# extracts its config values and curve tables before calling in.
#
# cache=True persists the compiled machine code to disk across process runs, so the one-time JIT
# compilation cost (paid on the first call per argument-type signature) is not repeated every time
# the simulation is started - it only recompiles if this file's source changes.

@numba.njit(cache=True)
def _discharge_loop_simple(soc0, velocity, dt, valid, consumption_urban, consumption_highway, voltage, battery_capacity, substeps):
    n = velocity.shape[0]
    cum_soc_start = np.empty(n, dtype=np.float64)
    soc = soc0
    for i in range(n):
        cum_soc_start[i] = soc
        if valid[i]:
            v = velocity[i]
            if v > 50.0 / 3.6:
                consumption_kWh_km = consumption_highway
            else:
                consumption_kWh_km = consumption_urban
            power_req = consumption_kWh_km * 3600.0 * v
            h = dt[i] / substeps
            for _ in range(substeps):
                battery_current = power_req / voltage
                delta_soc = -battery_current * h / (battery_capacity * 3600.0)
                soc += delta_soc
    return cum_soc_start, soc


@numba.njit(cache=True)
def _discharge_loop_ocv_resistance(soc0, velocity, dt, valid, consumption_urban, consumption_highway, battery_capacity, ocv_soc, ocv_v, res_soc, res_ohm, substeps):
    n = velocity.shape[0]
    cum_soc_start = np.empty(n, dtype=np.float64)
    soc = soc0
    for i in range(n):
        cum_soc_start[i] = soc
        if valid[i]:
            v = velocity[i]
            if v > 50.0 / 3.6:
                consumption_kWh_km = consumption_highway
            else:
                consumption_kWh_km = consumption_urban
            power_req = consumption_kWh_km * 3600.0 * v
            h = dt[i] / substeps
            for _ in range(substeps):
                ocv = np.interp(soc, ocv_soc, ocv_v)
                resistance_internal = np.interp(soc, res_soc, res_ohm)
                discriminant = ocv ** 2 - 4.0 * power_req * resistance_internal
                if discriminant < 0.0:
                    power_req = ocv ** 2 / (4.0 * resistance_internal)
                    discriminant = 0.0
                battery_current = (ocv - np.sqrt(discriminant)) / (2.0 * resistance_internal)
                delta_soc = -battery_current * h / (battery_capacity * 3600.0)
                soc += delta_soc
    return cum_soc_start, soc


class BatteryModelSimple(BatteryModelBase):
    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Vehicle gives maximum C-rate depending on the current SOC. Charging for one timestep and return average power, C-rate, and SOC delta."""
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


    def battery_discharging_loop(self, velocity, dt, valid, soc0, substeps):
        """Array-valued counterpart of battery_discharging(power_req_total=None, ...) - see
        _discharge_loop_simple. Returns (cum_soc_start, soc_final): SOC at the start of each
        element in velocity/dt, and the SOC after the last processed element."""
        battery_capacity = self.agent.vehicle_class.battery_energy_netto / self.agent.vehicle_class.vehicle_voltage * 1000.0  # in Ah
        return _discharge_loop_simple(
            soc0, velocity, dt, valid,
            self.agent.consumption_parametrization[0], self.agent.consumption_parametrization[1],
            self.agent.vehicle_class.vehicle_voltage, battery_capacity, substeps)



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


    def battery_discharging_loop(self, velocity, dt, valid, soc0, substeps):
        """Array-valued counterpart of battery_discharging(power_req_total=None, ...) - see
        _discharge_loop_ocv_resistance. Returns (cum_soc_start, soc_final): SOC at the start of
        each element in velocity/dt, and the SOC after the last processed element."""
        return _discharge_loop_ocv_resistance(
            soc0, velocity, dt, valid,
            self.agent.consumption_parametrization[0], self.agent.consumption_parametrization[1],
            self.agent.battery_class.battery_capacity,
            np.ascontiguousarray(self.agent.battery_class.ocv_discharge[:, 0]),
            np.ascontiguousarray(self.agent.battery_class.ocv_discharge[:, 1]),
            np.ascontiguousarray(self.agent.battery_class.resistance_internal[:, 0]),
            np.ascontiguousarray(self.agent.battery_class.resistance_internal[:, 2]),
            substeps)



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


    def battery_discharging_loop(self, velocity, dt, valid, soc0, substeps):
        """Array-valued counterpart of battery_discharging(power_req_total=None, ...) - see
        _discharge_loop_ocv_resistance. Returns (cum_soc_start, soc_final): SOC at the start of
        each element in velocity/dt, and the SOC after the last processed element."""
        return _discharge_loop_ocv_resistance(
            soc0, velocity, dt, valid,
            self.agent.consumption_parametrization[0], self.agent.consumption_parametrization[1],
            self.agent.battery_class.battery_capacity,
            np.ascontiguousarray(self.agent.battery_class.ocv_discharge[:, 0]),
            np.ascontiguousarray(self.agent.battery_class.ocv_discharge[:, 1]),
            np.ascontiguousarray(self.agent.battery_class.resistance_internal[:, 0]),
            np.ascontiguousarray(self.agent.battery_class.resistance_internal[:, 2]),
            substeps)