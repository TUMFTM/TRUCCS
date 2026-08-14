import math
import numpy as np
from scipy.integrate import solve_ivp
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class VehicleLongitudinalModel:
    def __init__(self, agent):
        self.agent = agent
        pass
    
    @staticmethod
    def get_avg_acc_for_speed(acc_profile, velocity, sign):
        """Return avg_acc_pos or avg_acc_neg depending on sign for given velocity.
        If velocity is beyond bins, return the closest bin value.
        """
        if acc_profile is None:
            return 0.0
        for low, high, acc_pos, acc_neg in acc_profile:
            if low <= velocity < high:
                return acc_pos if sign > 0 else acc_neg
        low, high, acc_pos, acc_neg = acc_profile[-1]
        return acc_pos if sign > 0 else acc_neg
    

    def calculate_forces(self, velocity, acceleration, elevation_grade):
        """
        Calculate the forces acting on the vehicle.

        Parameters:
            vehicle : object
                The vehicle object containing its properties.
            velocity : float
                Current velocity of the vehicle (m/s).
            acceleration : float
                Current acceleration of the vehicle (m/s²).
            elevation_grade : float
                Grade of the road (radians).

        Returns:
            total_force : float
                Total force acting on the vehicle (N).
        """
        
        # Aerodynamic drag force
        F_aero = 0.5 * self.agent.model.rho_air * self.agent.vehicle_class.c_w * (self.agent.vehicle_class.width * self.agent.vehicle_class.height) * velocity**2

        # Rolling resistance force
        F_roll = (self.agent.vehicle_class.mass_empty + self.agent.payload) * self.agent.model.g_force * self.agent.vehicle_class.c_rr * math.cos(math.atan(elevation_grade))

        # Gravitational force due to road grade
        F_gravity = (self.agent.vehicle_class.mass_empty + self.agent.payload) * self.agent.model.g_force * math.sin(math.atan(elevation_grade))

        # Inertial force due to acceleration
        F_inertia = self.agent.vehicle_class.rotational_mass_factor * (self.agent.vehicle_class.mass_empty + self.agent.payload) * acceleration

        # Total force
        # total_force = F_aero + F_roll + F_gravity + F_inertia

        return F_aero + F_roll + F_gravity + F_inertia
    

    def calculate_new_acceleration(self, velocity_is, power_available, elevation_grade, dt):
        """Calculate new velocity after time step dt given current velocity and acceleration."""
        if velocity_is < 0.5:
            F_propulsion = power_available / 0.5  # Avoid division by zero, assume small velocity
        else:
            F_propulsion = power_available / velocity_is
        
        # Aerodynamic drag force
        F_aero = 0.5 * self.agent.model.rho_air * self.agent.vehicle_class.c_w * (self.agent.vehicle_class.width * self.agent.vehicle_class.height) * velocity_is**2
        # Rolling resistance force
        F_roll = (self.agent.vehicle_class.mass_empty + self.agent.payload) * self.agent.model.g_force * self.agent.vehicle_class.c_rr * math.cos(math.atan(elevation_grade))
        # Gravitational force due to road grade
        F_gravity = (self.agent.vehicle_class.mass_empty + self.agent.payload) * self.agent.model.g_force * math.sin(math.atan(elevation_grade))
        # Inertial force due to acceleration
        F_net = F_propulsion / self.agent.vehicle_class.rotational_mass_factor - F_aero - F_roll - F_gravity
        # print(f"calculate_new_acceleration: velocity_is={velocity_is:.2f} m/s, power_available={power_available:.2f} W, F_propulsion={F_propulsion:.2f} N, F_aero={F_aero:.2f} N, F_roll={F_roll:.2f} N, F_gravity={F_gravity:.2f} N, F_net={F_net:.2f} N")
        acceleration = F_net / (self.agent.vehicle_class.mass_empty + self.agent.payload)

        return acceleration
    

    def vehicle_model_dt(self, velocity_is, soc, velocity_target=None, acceleration=0.0, elevation_grade=None, dt=1.0):
        """Calculate change in state of charge (delta_soc) over a timestep dt (s).

        soc must be the SOC actually applicable at this call -- self.agent.soc for real driving
        (bet_movement.py), but the caller's own tracked hypothetical SOC when this is evaluating a
        future point on the route (bet_charging_reachability.py's SimpleModel/AccelerationModel).
        Reading self.agent.soc unconditionally here would silently use the agent's current SOC even
        when simulating a point many segments ahead, which is wrong for the regen-braking factor
        below and for the discharge OCV/resistance curve lookup (in BatteryModelCRate/OCV) that
        soc_start feeds into.
        """
        # Disable faulty and extreme elevation grade by clamping to a physically reasonable range
        if elevation_grade is not None:
            elevation_grade = max(-0.25, min(0.25, elevation_grade))

        # if velocity_target is None:
        #     velocity = velocity_is
        #     acc = 0.0
        # else:
        #     velocity = velocity_is + (velocity_target - velocity_is) * 0.5  # Linear interpolation
        #     acc = (velocity_target - velocity_is) / dt  # m/s^2
        
        acc_limit = (velocity_target - velocity_is) / dt if velocity_target is not None and dt > 0 else acceleration

        if velocity_target is not None:
            if velocity_target > velocity_is:
                # Acceleration phase: take the smaller value
                acceleration = min(acc_limit, max(0.0, acceleration))
            else:
                # Braking phase: take the value that brakes less (closer to 0)
                acceleration = max(acc_limit, min(0.0, acceleration))
        
        velocity_avg = velocity_is if acceleration==0.0 else (velocity_is + acceleration * dt * 0.5)

        # velocity_avg = velocity_is if acceleration==0.0 else (velocity_is + acceleration * dt * 0.5)
        # if acceleration == 0.0:
        #     velocity_avg = velocity_is
        # elif velocity_target is not None and (velocity_is + acceleration * dt > velocity_target):
        #     # Limit acceleration to not overshoot target velocity
        #     acceleration = (velocity_target - velocity_is) / dt
        #     velocity_avg = (velocity_is + velocity_target) * 0.5
        # elif velocity_target is not None and (velocity_is + acceleration * dt < velocity_target):
        #     # Limit negative acceleration to not overshoot target velocity
        #     acceleration = (velocity_target - velocity_is) / dt
        #     velocity_avg = (velocity_is + velocity_target) * 0.5
        # else:
        #     velocity_avg = velocity_is + acceleration * dt * 0.5

        total_force = self.calculate_forces(
            velocity=velocity_avg,
            acceleration=acceleration if acceleration != 0.0 else 0.0,
            elevation_grade=elevation_grade if elevation_grade is not None else 0.0
            )


        # Account for regenerative breaking:
        if total_force < 0.0:
            # Vehicle is decelerating and can recover energy depending on its current state
            # If SOC is too high, regenerative braking factor is set to zero
            if soc < 0.9:
                regen_breaking_factor_soc = 1.0
            elif 0.9 <= soc < 0.95:
                regen_breaking_factor_soc = 19.0 - 20 * soc
            elif soc >= 0.95:
                regen_breaking_factor_soc = 0.0
            # If decceleration is too high, regenerative braking factor is set to zero
            if acceleration > -0.6:
                regen_breaking_factor_acc = 1.0
            elif -0.7 < acceleration <= -0.6:
                regen_breaking_factor_acc = 7.0 + 10 * acceleration
            elif acceleration <= -0.7:
                regen_breaking_factor_acc = 0.0
            # If vehicle velocity is very low, regenerative braking factor is set to zero
            if velocity_is < 3.0:
                regen_breaking_factor_vel = 0.0
            elif 3.0 <= velocity_is < 6.0:
                regen_breaking_factor_vel = -1.0 + velocity_is / 3.0
            elif velocity_is >= 6.0:
                regen_breaking_factor_vel = 1.0
            
            regen_braking_factor = regen_breaking_factor_soc * regen_breaking_factor_acc * regen_breaking_factor_vel
            power_traction = total_force * velocity_avg * self.agent.vehicle_class.efficiency_drivetrain * regen_braking_factor  # Power in Watts
        else:
            power_traction = total_force * velocity_avg / self.agent.vehicle_class.efficiency_drivetrain  # Power in Watts

        

        # print(f"Vehicle Model DT: v_avg={velocity_avg:.2f} m/s, total_force={total_force:.2f} N, power_traction={power_traction:.2f} W")
        power_total = power_traction + self.agent.vehicle_class.power_aux_consumers  # Total power in Watts

        # c_rate, power_available, delta_soc = self.agent.battery_model.battery_discharging(power_total, dt)
        c_rate, power_available, delta_soc = self.agent.battery_model.battery_discharging(power_req_total=power_total, soc_start=soc, vehicle_velocity=velocity_is, dt=dt, substeps=self.agent.battery_model_substeps)


        # Recalculate velocity change based on available power (accounting for limits)
        if power_total > power_available:
            power_traction = (power_available - self.agent.vehicle_class.power_aux_consumers) * self.agent.vehicle_class.efficiency_drivetrain  # Adjust traction power to available power
            acceleration = self.calculate_new_acceleration(velocity_is, power_traction, elevation_grade if elevation_grade is not None else 0.0, dt)
            # print(f"Power limited: requested {power_total:.2f} W, available {power_available:.2f} W, power traction: {power_traction:.2f} W, adjusting acceleration to {acceleration:.2f} m/s², initial velocity: {velocity_is:.2f} m/s, final velocity: {velocity_is + acceleration * dt:.2f} m/s")

        velocity_final = velocity_is + acceleration * dt if acceleration != 0.0 else velocity_is
        velocity_avg = velocity_is if acceleration == 0.0 else (velocity_is + velocity_final) * 0.5
        # energy_consumed = power_total * dt / 3600  # Energy in Wh
        # delta_soc = energy_consumed / self.battery_capacity  # Change in SOC

        # velocity_final = velocity_is + acceleration * dt if acceleration != 0.0 else velocity_is
        # print(f"Vehicle Model DT: v_is={velocity_is:.2f} m/s, v_final={velocity_final:.2f} m/s, v_avg={velocity_avg:.2f} m/s, acc={acceleration:.2f} m/s², dt={dt:.2f} s, delta_soc={delta_soc:.4f}, energy_consumed={energy_consumed:.2f} Wh, power_total={power_total:.2f} W, total_force={total_force:.2f} N")
        # Return order: (velocity_final, delta_soc, distance_traveled)
        return velocity_final, delta_soc, velocity_avg * dt



def vehicle_model_segment(vehicle, route_segments):
    """Compute energy consumed over each route segment using a longitudinal vehicle dynamics model."""
    # segment: [cum_time_in, cum_time_out, cum_dist_in, cum_dist_out, elevation_in, elevation_out, lon_in, lat_in, lon_out, lat_out, stations]

    for segment in route_segments:
        
        segment_distance = segment['cum_dist_out'] - segment['cum_dist_in']
        segment_time = segment['cum_time_out'] - segment['cum_time_in']
        segment_grade = math.atan((segment['elevation_out'] - segment['elevation_in']) / segment_distance) if segment_distance > 0 else 0.0
        segment_velocity = segment_distance / segment_time if segment_time > 0 else 0.0

        total_force = calculate_forces(vehicle, segment_velocity, 0.0, segment_grade)

        power_tractiont_battery = total_force * segment_velocity / vehicle.efficiency_drivetrain  # Power in Watts
        power_aux_consumers = vehicle.auxiliary_consumption  # Power in Watts
        power_total = power_tractiont_battery + power_aux_consumers  # Total power in Watts

        energy_consumed = power_total * segment_time / 3600  # Energy in Wh

    return energy_consumed