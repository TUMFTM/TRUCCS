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

    @abstractmethod
    def charging_time_from_power_curve(self, soc_start, soc_target, charging_power, charger_type, timestep, substeps, soc_threshold, max_time_needed):
        """Simulate CC-CV charging from soc_start to soc_target, stopping at soc_target (within
        soc_threshold) or max_time_needed, whichever comes first. BETPlanningUtils.
        charging_time_from_power_curve (bet_planning_utils.py) delegates the actual simulation here
        so it doesn't need to special-case which battery model is configured.
        Returns (time_needed, charging_power_avg, energy_cum, delta_soc_charging_event)."""
        pass


class BatteryModelSimple(BatteryModelBase):
    def charging_time_from_power_curve(self, soc_start, soc_target, charging_power, charger_type, timestep, substeps, soc_threshold, max_time_needed):
        vehicle_class = self.agent.vehicle_class
        battery_capacity = self.agent.battery_class.battery_capacity
        return _charging_loop_simple(
            soc_start, soc_target, charging_power,
            vehicle_class.charging_curve_target_c_rate[charger_type.value],
            vehicle_class.charging_curve_hull_soc, vehicle_class.charging_curve_hull_c_rate,
            battery_capacity, self.agent.battery_class.pack_voltage_nom, vehicle_class.efficiency_charging,
            timestep, substeps, soc_threshold, max_time_needed)

    
    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Vehicle gives maximum C-rate depending on the current SOC. Charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0
        battery_capacity = self.agent.battery_class.battery_capacity

        # A charger cannot take energy out of the battery, so a goal at or below the current SOC is
        # not a small overshoot for the clamp below to trim -- it is an unsatisfiable request (a
        # stale planned stop, or a truck that arrived with more charge than its plan predicted).
        # Left to the clamp it would be "satisfied" by discharging down to the goal in one substep.
        # Refuse it as a zero-length charge instead; returning early also keeps total_energy from
        # accumulating power for a charge that never delivered any SOC.
        if soc_goal <= soc_start:
            return 0.0, 0.0, 0.0

        for _ in range(substeps):
            ## Current limitation from battery C-rate curve
            electric_current_max_c_rate = -self.agent.vehicle_class.charging_curve[charger_type.value](soc) * battery_capacity  # in A

            ## Current limitation from charging station power limit and OCV-curve (CC-CV charging)
            charging_power_max = -station_power_max * 1000 * self.agent.vehicle_class.efficiency_charging
            electric_current_max_charging_station = charging_power_max / self.agent.battery_class.pack_voltage_nom  # in A

            ## Limit battery current (both bounds are negative; the tighter constraint is the less-negative one)
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)

            charging_power = - battery_current * self.agent.battery_class.pack_voltage_nom
            delta_soc = -battery_current * h / (battery_capacity * 3600)

            # Prevent overcharging: trim the overshoot, never turn it into a discharge. Power and
            # current are scaled by the same fraction, so the energy and C-rate sums only count the
            # part of the substep the battery actually took, and energy stays consistent with delta SOC.
            if (soc + delta_soc) - soc_goal > 1e-6:
                fraction = max(0.0, min(1.0, (soc_goal - soc) / delta_soc)) if delta_soc > 0.0 else 0.0
                delta_soc *= fraction
                charging_power *= fraction
                battery_current *= fraction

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
        battery_capacity = self.agent.battery_class.battery_capacity

        # Power pre-computed by vehicle_model_dt.
        if power_req_total is not None:
            power_req = power_req_total

        # Empirical step function based on velocity threshold
        else:
            if vehicle_velocity > 50 / 3.6:
                consumption_kWh_km = self.agent.consumption_parametrization[1]  # highway, kWh/km
            else:
                consumption_kWh_km = self.agent.consumption_parametrization[0]  # urban, kWh/km
            power_req = consumption_kWh_km * 3600 * vehicle_velocity  # in W

        for _ in range(substeps):
            battery_current = power_req / self.agent.battery_class.pack_voltage_nom  # in A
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
        battery_capacity = self.agent.battery_class.battery_capacity
        return _discharge_loop_simple(
            soc0, velocity, dt, valid,
            self.agent.consumption_parametrization[0], self.agent.consumption_parametrization[1],
            self.agent.battery_class.pack_voltage_nom, battery_capacity, substeps)



class BatteryModelCRate(BatteryModelBase):
    def charging_time_from_power_curve(self, soc_start, soc_target, charging_power, charger_type, timestep, substeps, soc_threshold, max_time_needed):
        vehicle_class = self.agent.vehicle_class
        battery_class = self.agent.battery_class
        return _charging_loop_crate(
            soc_start, soc_target, charging_power,
            vehicle_class.charging_curve_target_c_rate[charger_type.value],
            vehicle_class.charging_curve_hull_soc, vehicle_class.charging_curve_hull_c_rate,
            battery_class.battery_capacity, vehicle_class.efficiency_charging,
            np.ascontiguousarray(battery_class.ocv_charge[:, 0]), np.ascontiguousarray(battery_class.ocv_charge[:, 1]),
            np.ascontiguousarray(battery_class.resistance_internal[:, 0]), np.ascontiguousarray(battery_class.resistance_internal[:, 1]),
            battery_class.pack_voltage_max,
            timestep, substeps, soc_threshold, max_time_needed)


    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Vehicle gives maximum C-rate depending on the current SOC. Charging station power limits are taking into account via OCV (CC-CV charging) curve.
        Charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0

        # See BatteryModelSimple.battery_charging: a goal at or below the current SOC is
        # unsatisfiable, and the overcharge clamp below would meet it by discharging.
        if soc_goal <= soc_start:
            return 0.0, 0.0, 0.0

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
                electric_current_max_charging_station = min(0.0, (ocv - pack_voltage) / resistance_internal)  # never positive: a noisy OCV table just above pack_voltage_max must not turn charging into a discharge

            ## Limit battery current (both bounds are negative; the tighter constraint is the less-negative one)
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)

            pack_voltage = ocv - battery_current * resistance_internal
            charging_power = - pack_voltage * battery_current
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)

            # Prevent overcharging (see BatteryModelSimple.battery_charging)
            if (soc + delta_soc) - soc_goal > 1e-6:
                fraction = max(0.0, min(1.0, (soc_goal - soc) / delta_soc)) if delta_soc > 0.0 else 0.0
                delta_soc *= fraction
                charging_power *= fraction
                battery_current *= fraction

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

        if power_req_total is not None:
            power_req = power_req_total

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
    def charging_time_from_power_curve(self, soc_start, soc_target, charging_power, charger_type, timestep, substeps, soc_threshold, max_time_needed):
        vehicle_class = self.agent.vehicle_class
        battery_class = self.agent.battery_class
        resolved_charger_type = ChargerType.ccs if charger_type == ChargerType.lpc else charger_type
        return _charging_loop_ocv(
            soc_start, soc_target, charging_power,
            vehicle_class.charging_power_max[resolved_charger_type.value], vehicle_class.efficiency_charging,
            np.ascontiguousarray(battery_class.ocv_charge[:, 0]), np.ascontiguousarray(battery_class.ocv_charge[:, 1]),
            np.ascontiguousarray(battery_class.resistance_internal[:, 0]), np.ascontiguousarray(battery_class.resistance_internal[:, 1]),
            battery_class.pack_voltage_max, battery_class.battery_capacity,
            timestep, substeps, soc_threshold, max_time_needed)

    def battery_charging(self, station_power_max, soc_start, soc_goal, charger_type, dt, substeps):
        """Simulate CC-CV charging for one timestep and return average power, C-rate, and SOC delta."""
        h = dt / substeps
        soc = soc_start
        total_energy = 0.0
        total_current = 0.0
        if charger_type == ChargerType.lpc:
            charger_type = ChargerType.ccs  # Use CCS curve for LPC chargers, as they are not supported by the battery model directly

        # See BatteryModelSimple.battery_charging: a goal at or below the current SOC is
        # unsatisfiable, and the overcharge clamp below would meet it by discharging.
        if soc_goal <= soc_start:
            return 0.0, 0.0, 0.0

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
                battery_current = min(0.0, (ocv - pack_voltage) / resistance_internal)  # never positive: a noisy OCV table just above pack_voltage_max must not turn charging into a discharge
                charging_power = pack_voltage * battery_current
            else:
                charging_power = charging_power_max

            charging_power = -charging_power
            delta_soc = -battery_current * h / (self.agent.battery_class.battery_capacity * 3600)

            # Prevent overcharging (see BatteryModelSimple.battery_charging)
            if (soc + delta_soc) - soc_goal > 1e-6:
                fraction = max(0.0, min(1.0, (soc_goal - soc) / delta_soc)) if delta_soc > 0.0 else 0.0
                delta_soc *= fraction
                charging_power *= fraction
                battery_current *= fraction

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



## numba functions to enable fast computation for the often called battery calculations
 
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


# Numba-compiled outer-timestep loop (target-SOC/max-time termination) fused with
# BatteryModelSimple.battery_charging's inner substep loop: same two-level structure, same formulas,
# just run once in compiled code instead of once per Python call per outer timestep per inner
# substep. Must be kept in sync with battery_charging if its formula changes. hull_soc/hull_c_rate/
# target_c_rate come from VehicleClass.charging_curve_hull_soc/_hull_c_rate/_target_c_rate (see
# vehicle_class.py) -- the same data the charging_curve[charger_type] lambda closes over, exposed as
# plain arrays/scalars here because numba's nopython mode can't call back into that lambda or do
# self.agent.* attribute access (see the _discharge_loop_* comment above for the same reasoning).
@numba.njit(cache=True)
def _charging_loop_simple(soc_start, soc_target, station_power_max, target_c_rate, hull_soc, hull_c_rate,
                           battery_capacity, pack_voltage_nom, efficiency_charging,
                           timestep, substeps, soc_threshold, max_time_needed):
    if soc_target <= soc_start or max_time_needed <= 0:
        return 0.0, 0.0, 0.0, 0.0

    h = timestep / substeps
    time_needed = 0.0
    soc_running = soc_start
    energy_cum = 0.0

    while True:
        # --- inline BatteryModelSimple.battery_charging for this one outer timestep ---
        soc = soc_running
        total_energy = 0.0
        for _ in range(substeps):
            c_rate_max = min(target_c_rate, np.interp(soc, hull_soc, hull_c_rate))
            electric_current_max_c_rate = -c_rate_max * battery_capacity
            charging_power_max_w = -station_power_max * 1000.0 * efficiency_charging
            electric_current_max_charging_station = charging_power_max_w / pack_voltage_nom
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)
            charging_power = -battery_current * pack_voltage_nom
            delta_soc_sub = -battery_current * h / (battery_capacity * 3600.0)
            if (soc + delta_soc_sub) - soc_target > 1e-6:
                # trim the overshoot; scale power alike so energy stays consistent with delta SOC
                fraction = max(0.0, min(1.0, (soc_target - soc) / delta_soc_sub)) if delta_soc_sub > 0.0 else 0.0
                delta_soc_sub *= fraction
                charging_power *= fraction
            soc += delta_soc_sub
            total_energy += charging_power * h
            if soc >= soc_target:
                break
        avg_power = abs(total_energy / timestep)
        delta_soc = soc - soc_running
        # --- end inline battery_charging ---

        time_left = max_time_needed - time_needed
        target_reached = soc_target - (soc_running + delta_soc) <= soc_threshold
        if target_reached or delta_soc <= 0 or timestep >= time_left:
            if delta_soc > 0:
                fraction = 1.0
                if target_reached:
                    fraction = min(fraction, (soc_target - soc_running) / delta_soc)
                if timestep >= time_left:
                    fraction = min(fraction, max(0.0, time_left) / timestep)
            else:
                fraction = 0.0
            delta_soc_final = delta_soc * fraction
            time_needed += timestep * fraction
            energy_cum += avg_power * timestep * fraction / 3600.0
            charging_power_avg = energy_cum / time_needed if time_needed > 0 else 0.0
            delta_soc_charging_event = soc_running + delta_soc_final - soc_start
            return time_needed, charging_power_avg, energy_cum, delta_soc_charging_event
        time_needed += timestep
        soc_running += delta_soc
        energy_cum += avg_power * timestep / 3600.0

# Numba-compiled outer-timestep loop fused with BatteryModelCRate.battery_charging's inner substep
# loop -- same reasoning as _charging_loop_simple above. ocv_soc/ocv_v/res_soc/res_ohm are
# battery_class.ocv_charge/resistance_internal columns 0/1
# (the charging columns; column 2 of resistance_internal is the discharge one, used by
# _discharge_loop_ocv_resistance instead).
@numba.njit(cache=True)
def _charging_loop_crate(soc_start, soc_target, station_power_max, target_c_rate, hull_soc, hull_c_rate,
                          battery_capacity, efficiency_charging, ocv_soc, ocv_v, res_soc, res_ohm,
                          pack_voltage_max, timestep, substeps, soc_threshold, max_time_needed):
    if soc_target <= soc_start or max_time_needed <= 0:
        return 0.0, 0.0, 0.0, 0.0

    h = timestep / substeps
    time_needed = 0.0
    soc_running = soc_start
    energy_cum = 0.0

    while True:
        # --- inline BatteryModelCRate.battery_charging for this one outer timestep ---
        soc = soc_running
        total_energy = 0.0
        for _ in range(substeps):
            c_rate_max = min(target_c_rate, np.interp(soc, hull_soc, hull_c_rate))
            electric_current_max_c_rate = -c_rate_max * battery_capacity
            ocv = np.interp(soc, ocv_soc, ocv_v)
            resistance_internal = np.interp(soc, res_soc, res_ohm)
            charging_power_max = -station_power_max * 1000.0 * efficiency_charging
            discriminant = ocv ** 2 - 4.0 * charging_power_max * resistance_internal
            electric_current_max_charging_station = (ocv - np.sqrt(discriminant)) / (2.0 * resistance_internal)
            pack_voltage = ocv - electric_current_max_charging_station * resistance_internal
            if pack_voltage > pack_voltage_max:
                pack_voltage = pack_voltage_max
                electric_current_max_charging_station = min(0.0, (ocv - pack_voltage) / resistance_internal)  # never positive: a noisy OCV table just above pack_voltage_max must not turn charging into a discharge
            battery_current = max(electric_current_max_c_rate, electric_current_max_charging_station)
            pack_voltage = ocv - battery_current * resistance_internal
            charging_power = -pack_voltage * battery_current
            delta_soc_sub = -battery_current * h / (battery_capacity * 3600.0)
            if (soc + delta_soc_sub) - soc_target > 1e-6:
                # trim the overshoot; scale power alike so energy stays consistent with delta SOC
                fraction = max(0.0, min(1.0, (soc_target - soc) / delta_soc_sub)) if delta_soc_sub > 0.0 else 0.0
                delta_soc_sub *= fraction
                charging_power *= fraction
            soc += delta_soc_sub
            total_energy += charging_power * h
            if soc >= soc_target:
                break
        avg_power = abs(total_energy / timestep)
        delta_soc = soc - soc_running
        # --- end inline battery_charging ---

        time_left = max_time_needed - time_needed
        target_reached = soc_target - (soc_running + delta_soc) <= soc_threshold
        if target_reached or delta_soc <= 0 or timestep >= time_left:
            if delta_soc > 0:
                fraction = 1.0
                if target_reached:
                    fraction = min(fraction, (soc_target - soc_running) / delta_soc)
                if timestep >= time_left:
                    fraction = min(fraction, max(0.0, time_left) / timestep)
            else:
                fraction = 0.0
            delta_soc_final = delta_soc * fraction
            time_needed += timestep * fraction
            energy_cum += avg_power * timestep * fraction / 3600.0
            charging_power_avg = energy_cum / time_needed if time_needed > 0 else 0.0
            delta_soc_charging_event = soc_running + delta_soc_final - soc_start
            return time_needed, charging_power_avg, energy_cum, delta_soc_charging_event
        time_needed += timestep
        soc_running += delta_soc
        energy_cum += avg_power * timestep / 3600.0


# Numba-compiled outer-timestep loop fused with BatteryModelOCV.battery_charging's inner substep
# loop -- same reasoning as _charging_loop_simple above. vehicle_power_max is
# vehicle_class.charging_power_max[charger_type] with the
# lpc-uses-ccs-curve remap already resolved by the caller (BatteryModelOCV.charging_time_from_power_curve),
# since that remap only needs to happen once per call, not once per substep, and numba doesn't need
# to know about the ChargerType enum at all to do it.
@numba.njit(cache=True)
def _charging_loop_ocv(soc_start, soc_target, station_power_max, vehicle_power_max, efficiency_charging,
                        ocv_soc, ocv_v, res_soc, res_ohm, pack_voltage_max, battery_capacity,
                        timestep, substeps, soc_threshold, max_time_needed):
    if soc_target <= soc_start or max_time_needed <= 0:
        return 0.0, 0.0, 0.0, 0.0

    h = timestep / substeps
    time_needed = 0.0
    soc_running = soc_start
    energy_cum = 0.0
    charging_power_max = -min(vehicle_power_max, station_power_max) * 1000.0 * efficiency_charging

    while True:
        # --- inline BatteryModelOCV.battery_charging for this one outer timestep ---
        soc = soc_running
        total_energy = 0.0
        for _ in range(substeps):
            ocv = np.interp(soc, ocv_soc, ocv_v)
            resistance_internal = np.interp(soc, res_soc, res_ohm)
            discriminant = ocv ** 2 - 4.0 * charging_power_max * resistance_internal
            battery_current = (ocv - np.sqrt(discriminant)) / (2.0 * resistance_internal)
            pack_voltage = ocv - battery_current * resistance_internal
            if pack_voltage > pack_voltage_max:
                pack_voltage = pack_voltage_max
                battery_current = min(0.0, (ocv - pack_voltage) / resistance_internal)  # never positive: a noisy OCV table just above pack_voltage_max must not turn charging into a discharge
                charging_power = pack_voltage * battery_current
            else:
                charging_power = charging_power_max
            charging_power = -charging_power
            delta_soc_sub = -battery_current * h / (battery_capacity * 3600.0)
            if (soc + delta_soc_sub) - soc_target > 1e-6:
                # trim the overshoot; scale power alike so energy stays consistent with delta SOC
                fraction = max(0.0, min(1.0, (soc_target - soc) / delta_soc_sub)) if delta_soc_sub > 0.0 else 0.0
                delta_soc_sub *= fraction
                charging_power *= fraction
            soc += delta_soc_sub
            total_energy += charging_power * h
            if soc >= soc_target:
                break
        avg_power = abs(total_energy / timestep)
        delta_soc = soc - soc_running
        # --- end inline battery_charging ---

        time_left = max_time_needed - time_needed
        target_reached = soc_target - (soc_running + delta_soc) <= soc_threshold
        if target_reached or delta_soc <= 0 or timestep >= time_left:
            if delta_soc > 0:
                fraction = 1.0
                if target_reached:
                    fraction = min(fraction, (soc_target - soc_running) / delta_soc)
                if timestep >= time_left:
                    fraction = min(fraction, max(0.0, time_left) / timestep)
            else:
                fraction = 0.0
            delta_soc_final = delta_soc * fraction
            time_needed += timestep * fraction
            energy_cum += avg_power * timestep * fraction / 3600.0
            charging_power_avg = energy_cum / time_needed if time_needed > 0 else 0.0
            delta_soc_charging_event = soc_running + delta_soc_final - soc_start
            return time_needed, charging_power_avg, energy_cum, delta_soc_charging_event
        time_needed += timestep
        soc_running += delta_soc
        energy_cum += avg_power * timestep / 3600.0
