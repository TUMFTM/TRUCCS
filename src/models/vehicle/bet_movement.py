import numpy as np
import sys
import os
from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import ChargerType, StopType, BreakType, StationType
from utils.enums import BETActivity, BETActivityGoal


class BaseMovement(ABC):
    def __init__(self, agent):
        self.agent = agent  # the agent whose state we will update

    @abstractmethod
    def drive(self) -> None:
        """Update the agent's state according to this movement strategy"""
        pass
    

    def update_bet_state(self) -> None:
        """Update the agent's activity and goal state upon arrival at the planned stop."""
        if self.agent.planned_charging_stop.stop_type == StopType.charging_and_resting:
            if self.agent.planned_charging_stop.break_type != BreakType.full_rest:
                self.agent.activity_goal = BETActivityGoal.onroute_break
            else:
                self.agent.activity_goal = BETActivityGoal.overnight_break
            if self.agent.planned_charging_stop.station_type == StationType.public_cpo:
                self.agent.activity = BETActivity.arrived_cpo
            elif self.agent.planned_charging_stop.station_type == StationType.depot_cpo:
                self.agent.activity = BETActivity.arrived_destination

        elif self.agent.planned_charging_stop.stop_type == StopType.charging_only:
            self.agent.activity_goal = BETActivityGoal.onroute_break
            if self.agent.planned_charging_stop.station_type == StationType.public_cpo:
                self.agent.activity = BETActivity.arrived_cpo
            elif self.agent.planned_charging_stop.station_type == StationType.depot_cpo:
                self.agent.activity = BETActivity.arrived_destination

        elif self.agent.planned_charging_stop.stop_type == StopType.rest_only:
            self.agent.activity_goal = BETActivityGoal.parking
            if self.agent.planned_charging_stop.station_type in [StationType.public_parking, StationType.public_cpo]:
                self.agent.activity = BETActivity.arrived_parking
            elif self.agent.planned_charging_stop.station_type in [StationType.depot_parking, StationType.depot_cpo]:
                self.agent.activity = BETActivity.arrived_destination

        elif self.agent.planned_charging_stop.stop_type == StopType.no_stop:
            # if self.agent.planned_charging_stop.station_type == StationType.exit_node:
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.arrived_destination






        # if self.agent.planned_charging_stop.stop_type == StopType.charging_and_resting:
        #     if self.agent.planned_charging_stop.station_type == StationType.public_cpo:
        #         self.agent.activity = BETActivity.arrived_cpo
        #     elif self.agent.planned_charging_stop.station_type == StationType.depot_cpo:
        #         self.agent.activity = BETActivity.arrived_destination

        #     if self.agent.planned_charging_stop.break_type != BreakType.full_rest:
        #         self.agent.activity_goal = BETActivityGoal.onroute_break
        #     else:
        #         self.agent.activity_goal = BETActivityGoal.overnight_break

        #     if self.agent.planned_charging_stop.break_type == BreakType.onroute_full_break:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full
        #         self.agent.soc_goal_charging = self.agent.soc_limits.soc_goal_charging_stop
        #     elif self.agent.planned_charging_stop.break_type == BreakType.onroute_split_first:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_first
        #         self.agent.soc_goal_charging = self.agent.soc_limits.soc_goal_charging_stop
        #     elif self.agent.planned_charging_stop.break_type == BreakType.onroute_split_second:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_second
        #         self.agent.soc_goal_charging = self.agent.soc_limits.soc_goal_charging_stop
        #     elif self.agent.planned_charging_stop.break_type == BreakType.full_rest:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.rest_time_full
        #         self.agent.soc_goal_charging = self.agent.soc_limits.soc_goal_charging_stop_overnight

        # elif self.agent.planned_charging_stop.stop_type == StopType.charging_only:
        #     self.agent.activity_goal = BETActivityGoal.onroute_break
        #     self.agent.pausing_goal = 0.0
        #     if self.agent.planned_charging_stop.station_type == StationType.public_cpo:
        #         self.agent.activity = BETActivity.arrived_cpo
        #     elif self.agent.planned_charging_stop.station_type == StationType.depot_cpo:
        #         self.agent.activity = BETActivity.arrived_destination
        
        # elif self.agent.planned_charging_stop.stop_type == StopType.rest_only:
        #     self.agent.activity_goal = BETActivityGoal.parking
        #     if self.agent.planned_charging_stop.station_type in [StationType.public_parking, StationType.public_cpo]:
        #         self.agent.activity = BETActivity.arrived_parking
        #     elif self.agent.planned_charging_stop.station_type in [StationType.depot_parking, StationType.depot_cpo]:
        #         self.agent.activity = BETActivity.arrived_destination
        #     if self.agent.planned_charging_stop.break_type == BreakType.onroute_full_break:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full
        #     elif self.agent.planned_charging_stop.break_type == BreakType.onroute_split_first:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_first
        #     elif self.agent.planned_charging_stop.break_type == BreakType.onroute_split_second:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_second
        #     elif self.agent.planned_charging_stop.break_type == BreakType.full_rest:
        #         self.agent.pausing_goal = self.agent.pausing_regulation.rest_time_full
        
        # elif self.agent.planned_charging_stop.stop_type == StopType.no_stop:
        #     # if self.agent.planned_charging_stop.station_type == StationType.exit_node:
        #     self.agent.activity_goal = BETActivityGoal.driving
        #     self.agent.activity = BETActivity.arrived_destination
        
        # # if self.agent.planned_charging_stop.stop_type == StopType.onroute.value:
        # #     self.agent.activity_goal = BETActivityGoal.onroute_break
        # #     self.agent.activity = BETActivity.arrived_cpo
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full

        # # elif self.agent.planned_charging_stop.stop_type == StopType.onroute_no_charging.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_parking
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full

        # # elif self.agent.planned_charging_stop.stop_type == StopType.onroute_split_first.value:
        # #     self.agent.activity_goal = BETActivityGoal.onroute_break
        # #     self.agent.activity = BETActivity.arrived_cpo
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_first

        # # elif self.agent.planned_charging_stop.stop_type == StopType.onroute_split_second.value:
        # #     self.agent.activity_goal = BETActivityGoal.onroute_break
        # #     self.agent.activity = BETActivity.arrived_cpo
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_second

        # # elif self.agent.planned_charging_stop.stop_type == StopType.onroute_no_charging_split_first.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_parking
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_first

        # # elif self.agent.planned_charging_stop.stop_type == StopType.onroute_no_charging_split_second.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_parking
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_split_second
        

        # # elif self.agent.planned_charging_stop.stop_type == StopType.overnight.value:
        # #     self.agent.activity_goal = BETActivityGoal.overnight_break
        # #     self.agent.activity = BETActivity.arrived_cpo
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.overnight_time_break_min
        # # elif self.agent.planned_charging_stop.stop_type == StopType.overnight_no_charging.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_parking
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.overnight_time_break_min
        # # elif self.agent.planned_charging_stop.stop_type == StopType.destination_overnight.value:
        # #     self.agent.activity_goal = BETActivityGoal.overnight_break
        # #     self.agent.activity = BETActivity.arrived_destination
        # #     self.agent.preferred_charger_type = ChargerType(self.agent.planned_charging_stop.charger_type)
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.overnight_time_break_min
        # # elif self.agent.planned_charging_stop.stop_type == StopType.destination_onroute.value:
        # #     self.agent.activity_goal = BETActivityGoal.onroute_break
        # #     self.agent.activity = BETActivity.arrived_destination
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full
        # # elif self.agent.planned_charging_stop.stop_type == StopType.destination_overnight_no_charging.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_destination
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.overnight_time_break_min
        # # elif self.agent.planned_charging_stop.stop_type == StopType.destination_onroute_no_charging.value:
        # #     self.agent.activity_goal = BETActivityGoal.parking
        # #     self.agent.activity = BETActivity.arrived_destination
        # #     self.agent.pausing_goal = self.agent.pausing_regulation.pausing_time_full
        # # elif self.agent.planned_charging_stop.stop_type == StopType.nostop.value:
        # #     self.agent.activity_goal = BETActivityGoal.driving
        # #     self.agent.activity = BETActivity.arrived_destination
        # # else:
        # #     # No planned stop, just reaching the destination
        # #     self.agent.activity_goal = BETActivityGoal.driving
        # #     self.agent.activity = BETActivity.arrived_destination
        return



class BETMovementAccelerationModel(BaseMovement):
    def drive(self) -> None:
        """
        Planned driving behavior for BETs with a planned charging stop.
        Uses a vehicle model to determine velocity and SOC changes.
        """
        t_rem = self.agent.dt
        frontal_area = self.agent.vehicle_class.height * self.agent.vehicle_class.width     # Frontal area (m²)
        rho_air = self.agent.model.rho_air                # Air density (kg/m³)
        gravitational_acc = self.agent.model.g_force      # Gravitational acceleration (m/s^2)
        epsilon = 1e-3
        # print(f"BET ID:{self.unique_id}, Velocity: {self.velocity}, Traveled Distance: {self.traveled_distance}, Route State: {self.route_state}, Activity: {self.activity}")
        while t_rem > 0:
            seg_idx = int(self.agent.route_state[0])
            
            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]
            seg_vel = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            elevation_grade = np.arctan((seg[7] - seg[6]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0

            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                seg_vel *= self.agent.delay_factor

            # Check if planned charging station is on this segment 
            if self.agent.planned_charging_stop.station_id in [cpo_info[0] for cpo_info in seg[8]]:
                cpo_segment_proportion = next(
                    (cpo_info[5] for cpo_info in seg[8] if cpo_info[0] == self.agent.planned_charging_stop.station_id),
                    1.0
                )
                dist_station = seg[4] + (seg[5] - seg[4]) * cpo_segment_proportion
                
                # If station is still ahead in this segment
                if self.agent.traveled_distance < dist_station:
                    dist_target = dist_station
                    has_station = True
                else:
                    dist_target = seg[5]
                    has_station = False
            else:
                dist_target = seg[5]
                has_station = False
            
            # Protect against zero/near-zero remaining distance to avoid dt=0 loops and check for arrival at target
            # Handle end of route case (Destinations or Depots are treated as "Stops" at the end of the last segment)
            remaining = dist_target - self.agent.traveled_distance
            
            
            if seg_vel <= 0.0:
                # print(f"BET ID {self.agent.unique_id} has zero velocity on segment {seg_idx} with target distance {dist_target} m and traveled distance {self.agent.traveled_distance} m. Advancing to next segment.")
                seg_idx += 1
                if seg_idx >= len(self.agent.route_segments):
                    self.agent.traveled_distance = seg[5]
                    self.agent.velocity = 0.0
                    self.agent.route_state[0] = seg_idx - 1
                    self.agent.route_state[4] = 1.0
                    self.update_bet_state()
                    break
                else:
                    self.agent.traveled_distance = seg[5]
                    self.agent.route_state[0] = seg_idx
                    self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                    # continue with remaining t_rem
                    if t_rem <= 0.0:
                        break
                    continue

            dt_possible = remaining / self.agent.velocity if self.agent.velocity > 0 else t_rem

            # Check if in "Cruise-Control" (velocity_is == velocity_target)
            if abs(self.agent.velocity - seg_vel) <= 0.001 and dist_target > 0.0:
                dt = min(t_rem, dt_possible)
                acc = 0.0
            else:
                # Substepping for acceleration/deceleration phases
                dt = min(t_rem, self.agent.vehicle_model_simulation_stepsize, dt_possible)
                acc = self.agent.vehicle_model.get_avg_acc_for_speed(self.agent.acceleration_distribution, self.agent.velocity, np.sign(seg_vel - self.agent.velocity))

            self.agent.velocity, delta_soc, traveled_distance_step = self.agent.vehicle_model.vehicle_model_dt(
                velocity_is=self.agent.velocity,
                velocity_target=seg_vel,
                acceleration=acc,
                elevation_grade=elevation_grade,
                dt=dt
            )

            # print(f"BET ID {self.agent.unique_id}, After vehicle model: Velocity: {self.agent.velocity}, Traveled Distance: {self.agent.traveled_distance}, Delta SOC: {delta_soc}")
            self.agent.traveled_distance += traveled_distance_step
            self.agent.distance_to_destination -= traveled_distance_step
            self.agent.hos_state.time_driving += dt
            self.agent.hos_state.time_driving_total += dt
            self.agent.soc += delta_soc
            self.agent.route_state[4] = float((self.agent.traveled_distance - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
            t_rem -= dt


            if dist_target - self.agent.traveled_distance <= epsilon:
                # already at the target: treat as arrival
                if has_station:
                    self.agent.traveled_distance = dist_target
                    self.agent.route_state[4] = cpo_segment_proportion
                    self.agent.velocity = 0.0
                    self.update_bet_state()
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state()
                        break
                    else:
                        self.agent.route_state[0] = seg_idx
                        self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                        # continue with remaining t_rem
                        if t_rem <= 0:
                            break
                        continue
        return


class BETMovementSimpleModel(BaseMovement):
    def drive(self) -> None:
        """
        Planned driving behavior for BETs with a planned charging stop
        with vehicle longitudinal model neglecting acceleration.
        """
        t_rem = self.agent.dt
        frontal_area = self.agent.vehicle_class.height * self.agent.vehicle_class.width     # Frontal area (m²)
        rho_air = self.agent.model.rho_air                # Air density (kg/m³)
        gravitational_acc = self.agent.model.g_force      # Gravitational acceleration (m/s^2)
        epsilon = 1e-3
        # print(f"BET ID:{self.agent.unique_id}, Velocity: {self.agent.velocity}, Traveled Distance: {self.agent.traveled_distance}, Route State: {self.agent.route_state}, Activity: {self.agent.activity}")
        while t_rem > 0:
            seg_idx = int(self.agent.route_state[0])
            
            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]
            self.agent.velocity = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            elevation_grade = np.arctan((seg[7] - seg[6]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
            # print(f"Segment {seg_idx}: Elevation grade: {elevation_grade*100:.4f} %, Velocity: {self.agent.velocity:.2f} m/s")

            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                self.agent.velocity *= self.agent.delay_factor

            # Check if planned charging station is on this segment 
            if self.agent.planned_charging_stop.station_id in [cpo_info[0] for cpo_info in seg[8]]:
                cpo_segment_proportion = next(
                    (cpo_info[5] for cpo_info in seg[8] if cpo_info[0] == self.agent.planned_charging_stop.station_id),
                    1.0
                )
                dist_station = seg[4] + (seg[5] - seg[4]) * cpo_segment_proportion
                # print(f"BET ID {self.agent.unique_id} with traveled distance {self.agent.traveled_distance}: Planned CPO {self.agent.planned_charging_stop.station_id} at distance {dist_station} m on segment {seg_idx} and segment proportion {cpo_segment_proportion}.")
                # If station is still ahead in this segment, choose it as target
                if self.agent.traveled_distance <= dist_station:
                    dist_target = dist_station
                    has_station = True
                else:
                    dist_target = seg[5]
                    has_station = False
            else:
                dist_target = seg[5]
                has_station = False
            
            # Protect against zero/near-zero remaining distance to avoid dt=0 loops and check for arrival at target
            # Handle end of route case (Destinations or Depots are treated as "Stops" at the end of the last segment)
            remaining = dist_target - self.agent.traveled_distance
            if remaining <= epsilon:
                # already at the target: treat as arrival
                if has_station:
                    self.agent.traveled_distance = dist_target
                    self.agent.route_state[4] = cpo_segment_proportion
                    self.agent.velocity = 0.0
                    self.update_bet_state()
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state()
                        break
                    else:
                        self.agent.route_state[0] = seg_idx
                        self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                        # continue with remaining t_rem
                        if t_rem <= 0:
                            break
                        continue

            # compute dt for this step; if velocity==0 we cannot progress
            if self.agent.velocity <= 0.0:
                seg_idx += 1
                if seg_idx >= len(self.agent.route_segments):
                    self.agent.traveled_distance = seg[5]
                    self.agent.velocity = 0.0
                    self.agent.route_state[0] = seg_idx - 1
                    self.agent.route_state[4] = 1.0
                    self.update_bet_state()
                    break
                else:
                    self.agent.traveled_distance = seg[5]
                    self.agent.route_state[0] = seg_idx
                    self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                    # continue with remaining t_rem
                    if t_rem <= 0.0:
                        break
                    continue
            dt_possible = remaining / self.agent.velocity
            dt = min(t_rem, dt_possible)

            traveled_distance_step = self.agent.velocity * dt
            # if traveled_distance_step > dist_target - self.traveled_distance:
            #     traveled_distance_step = dist_target - self.traveled_distance

            self.agent.velocity, delta_soc, traveled_distance_step = self.agent.vehicle_model.vehicle_model_dt(
                velocity_is=self.agent.velocity,
                velocity_target=None,
                acceleration=0.0,
                elevation_grade=elevation_grade,
                dt=dt
            )

            # print(f"BET ID {self.agent.unique_id}, After vehicle model: Velocity: {self.agent.velocity}, Traveled Distance: {self.agent.traveled_distance}, Delta SOC: {delta_soc}")
            self.agent.traveled_distance += traveled_distance_step
            self.agent.distance_to_destination -= traveled_distance_step
            self.agent.hos_state.time_driving += dt
            self.agent.hos_state.time_driving_total += dt
            self.agent.soc += delta_soc
            self.agent.route_state[4] = float((self.agent.traveled_distance - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
            t_rem -= dt
            # print(f"BET ID {self.agent.unique_id}, Velocity: {self.agent.velocity:.2f} m/s, Consumption: {delta_soc*self.agent.vehicle_class.battery_energy_netto/traveled_distance_step*1000:.6f}")
            
        return


class BETMovementBasicModel(BaseMovement):
    def drive(self) -> None:
        """
        Planned driving behavior for BETs with a planned charging stop.
        """
        t_rem = self.agent.dt
        epsilon = 1e-3
        # print(f"BET ID:{self.agent.unique_id}, Velocity: {self.agent.velocity}, Traveled Distance: {self.agent.traveled_distance}, Route State: {self.agent.route_state}, Activity: {self.agent.activity}")
        while t_rem > 0:
            # print(f"BET ID: {self.agent.unique_id}, t remaining: {t_rem}, Time Driving: {self.agent.time_driving}, Mass: {(self.agent.payload + self.agent.mass):.2f} kg, Consumption: {self.agent.consumption_parametrization[1]} kWh/km")
            seg_idx = int(self.agent.route_state[0])
            
            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]
            self.agent.velocity = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            
            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                self.agent.velocity *= self.agent.delay_factor

            # Check if planned charging station is on this segment 
            if self.agent.planned_charging_stop.station_id in [cpo_info[0] for cpo_info in seg[8]]:
                cpo_segment_proportion = next(
                    (cpo_info[5] for cpo_info in seg[8] if cpo_info[0] == self.agent.planned_charging_stop.station_id),
                    1.0
                )
                dist_station = seg[4] + (seg[5] - seg[4]) * cpo_segment_proportion
                # print(f"BET ID {self.agent.unique_id} with traveled distance {self.agent.traveled_distance}: Planned CPO {self.agent.planned_charging_stop.station_id} at distance {dist_station} m on segment {seg_idx} and segment proportion {cpo_segment_proportion}.")
                # If station is still ahead in this segment, choose it as target
                if self.agent.traveled_distance <= dist_station:
                    dist_target = dist_station
                    has_station = True
                else:
                    dist_target = seg[5]
                    has_station = False
            else:
                dist_target = seg[5]
                has_station = False
            
            # Protect against zero/near-zero remaining distance to avoid dt=0 loops and check for arrival at target
            # Handle end of route case (Destinations or Depots are treated as "Stops" at the end of the last segment)
            remaining = dist_target - self.agent.traveled_distance
            # if self.agent.unique_id == 367: # or self.agent.unique_id == 402 or self.agent.unique_id == 465 or self.agent.unique_id == 461:
            #     print(f"BET ID: {self.agent.unique_id}, t remaining: {t_rem}, Time Driving: {self.agent.time_driving}, Time driving day: {self.agent.total_day_driving_time}, Remaining dist: {remaining}, Driven Dist: {self.agent.traveled_distance}, Velocity: {self.agent.velocity:.2f} m/s")
            if remaining <= epsilon:
                # already at the target: treat as arrival
                if has_station:
                    self.agent.traveled_distance = dist_target
                    self.agent.route_state[4] = cpo_segment_proportion
                    self.agent.velocity = 0.0
                    self.update_bet_state()
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state()
                        break
                    else:
                        self.agent.route_state[0] = seg_idx
                        self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                        # continue with remaining t_rem
                        if t_rem <= 0.0:
                            break
                        continue

            # compute dt for this step; if velocity==0 - cannot progress
            if self.agent.velocity <= 0.0:
                seg_idx += 1
                if seg_idx >= len(self.agent.route_segments):
                    self.agent.traveled_distance = seg[5]
                    self.agent.velocity = 0.0
                    self.agent.route_state[0] = seg_idx - 1
                    self.agent.route_state[4] = 1.0
                    self.update_bet_state()
                    break
                else:
                    self.agent.traveled_distance = seg[5]
                    self.agent.route_state[0] = seg_idx
                    self.agent.route_state[4] = float((self.agent.traveled_distance - self.agent.route_segments[seg_idx][4]) / (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4])) if (self.agent.route_segments[seg_idx][5] - self.agent.route_segments[seg_idx][4]) > 0 else 0.0
                    # continue with remaining t_rem
                    if t_rem <= 0.0:
                        break
                    continue

            dt_possible = remaining / self.agent.velocity
            dt = min(t_rem, dt_possible)

            traveled_distance_step = self.agent.velocity * dt

            c_rate, power_available, delta_soc = self.agent.battery_model.battery_discharging(power_req_total=None, soc_start=self.agent.soc, vehicle_velocity=self.agent.velocity, dt=dt, substeps=self.agent.battery_model_substeps)
            self.agent.soc += delta_soc

            self.agent.traveled_distance += traveled_distance_step
            self.agent.distance_to_destination -= traveled_distance_step
            self.agent.hos_state.time_driving += dt
            self.agent.hos_state.time_driving_total += dt
            self.agent.route_state[4] = float((self.agent.traveled_distance - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
            t_rem -= dt

        return