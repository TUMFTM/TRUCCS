import numpy as np
import sys
import os
from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.enums import StopType, BreakType, StationType
from utils.enums import BETActivity, BETActivityGoal


class BaseMovement(ABC):
    def __init__(self, agent):
        self.agent = agent

    @abstractmethod
    def drive(self) -> None:
        """Update the agent's state according to this movement strategy"""
        pass

    def update_bet_state(self, reached_destination: bool = False) -> None:
        """Update the agent's activity and goal state upon arrival at the planned stop.

        reached_destination separates the two arrivals the drive loops call this for: at the
        planned stop (False) and at the end of the route (True). Deriving the outcome from
        planned_charging_stop alone is only correct for the first. A truck that runs out of
        distance_to_destination while its plan still points at a public CPO gets marked
        arrived_cpo, drives the detour, returns, replans the same stop and repeats -- forever,
        because `remaining` is already 0 and no drive() call can advance it. The caller knows
        which arrival it is; without this argument that knowledge is thrown away.

        The correction is applied after the dispatch below rather than instead of it, so that the
        plan shapes that already resolve a route-end arrival (no_stop at the exit node, and any
        stop at a depot) keep the exact activity_goal they set today; only a plan that resolves
        to something else, or to nothing at all, is overridden.
        """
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

        if reached_destination and self.agent.activity != BETActivity.arrived_destination:
            # The truck is physically at the end of its route but the plan resolved to a stop
            # somewhere else (or, with an empty plan, to nothing). Letting that stand is what
            # produces the spin: arrived_cpo -> detour -> replan the same stop -> repeat, with
            # `remaining` already 0 so no drive() call can ever advance it. End the tour instead.
            # At most one line per agent: BETAgent.step removes the agent on the step after
            # arrived_destination, so this cannot repeat.
            stop = self.agent.planned_charging_stop
            print(f"Warning: BET {self.agent.unique_id} reached the end of its route with an unresolved "
                  f"plan (station {stop.station_id}, stop_type {stop.stop_type}, "
                  f"{stop.distance_to_route_exit / 1000:.1f} km further along the route); ending the tour. "
                  f"Check that route_segments and distance_to_destination describe the same route.")
            self.agent.activity_goal = BETActivityGoal.driving
            self.agent.activity = BETActivity.arrived_destination

        return

    def _handle_no_road_segment(self, seg_idx: int, t_rem: float):
        """Advance through a no-road-driving segment (e.g. ferry) using time-based progress.

        time_driving, time_driving_total and soc are intentionally not updated - the vehicle is a
        passenger on the ferry, not driving. distance_to_destination is reduced proportionally to
        the ferry's geographic distance (seg[5] - seg[4]) as time progresses, and traveled_distance
        is raised by exactly the same amount: it is not an odometer but the cumulative route-position
        axis every other reader compares against seg[4]/seg[5] (dist_station, dist_destination,
        route_state[4]), and the segment table's cumulative distances include the crossing. Leaving
        it behind desynchronised the two axes by the ferry's length for the rest of the route:
        route_state[4] went to -1033 on a short post-ferry segment, which the planner reads as
        proportion_traveled0 and turns into a whole ferry length of phantom distance and
        consumption on every later scan, and the route-end test (traveled + distance_to_destination
        <= seg[5]) fired that same length early, ending tours with a stop still planned ahead.
        route_state[4] tracks the elapsed fraction of the segment duration so progress
        is correctly resumed across steps.

        Returns (t_rem_remaining, should_break) where should_break=True means the
        caller should break out of the while-loop, False means continue to the next segment.
        """
        seg = self.agent.route_segments[seg_idx]
        ferry_duration = seg[3] - seg[2]
        ferry_geo_dist = seg[5] - seg[4]

        if ferry_duration <= 0.0:
            # Zero-duration segment: skip instantly without consuming any time
            self.agent.distance_to_destination -= ferry_geo_dist
            self.agent.traveled_distance += ferry_geo_dist
            seg_idx += 1
            if seg_idx >= len(self.agent.route_segments):
                self.agent.route_state[0] = seg_idx - 1
                self.agent.route_state[4] = 1.0
                self.update_bet_state(reached_destination=True)
                return 0.0, True
            self.agent.route_state[0] = seg_idx
            self.agent.route_state[4] = 0.0
            return t_rem, False

        ferry_elapsed = self.agent.route_state[4] * ferry_duration
        dt_ferry = min(t_rem, ferry_duration - ferry_elapsed)
        new_elapsed = ferry_elapsed + dt_ferry
        self.agent.route_state[4] = new_elapsed / ferry_duration
        t_rem -= dt_ferry

        if ferry_geo_dist > 0.0:
            # One expression for both counters, so traveled + remaining stays exact across the
            # crossing instead of drifting by the rounding of two separate products.
            dist_step = ferry_geo_dist * (dt_ferry / ferry_duration)
            self.agent.distance_to_destination -= dist_step
            self.agent.traveled_distance += dist_step

        if (ferry_duration - new_elapsed) <= 1e-3:
            # Ferry crossing complete - advance to the next segment
            seg_idx += 1
            if seg_idx >= len(self.agent.route_segments):
                self.agent.route_state[0] = seg_idx - 1
                self.agent.route_state[4] = 1.0
                self.update_bet_state(reached_destination=True)
                return 0.0, True
            self.agent.route_state[0] = seg_idx
            self.agent.route_state[4] = 0.0
            return t_rem, False

        return 0.0, True  # time exhausted while still on ferry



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

            if seg[8]:  # no_road_driving (ferry / sea crossing)
                t_rem, should_break = self._handle_no_road_segment(seg_idx, t_rem)
                if should_break:
                    break
                continue

            seg_vel = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            elevation_grade = np.arctan((seg[7] - seg[6]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0

            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                seg_vel *= self.agent.delay_factor

            # Check if planned charging station is on this segment by comparing indices for the target seg_idx
            has_station = False
            cpo_info_list = self.agent.route_cpo_info.get(seg_idx)
            if cpo_info_list and seg_idx == self.agent.planned_charging_stop.seg_idx:
                station_id = self.agent.planned_charging_stop.station_id
                for cpo_info in cpo_info_list:
                    if cpo_info[0] == station_id:
                        dist_station = seg[4] + (seg[5] - seg[4]) * cpo_info[5]
                        # If station is still ahead in this segment
                        if self.agent.traveled_distance < dist_station:
                            dist_target = dist_station
                            cpo_segment_proportion = cpo_info[5]
                            has_station = True
                        break
            # Ensure, destination nodes are registered as a target even if they are not embedded as a station in route_cpo_info
            reached_destination = False
            if not has_station:
                dist_destination = self.agent.traveled_distance + self.agent.distance_to_destination
                if dist_destination <= seg[5] + epsilon:
                    dist_target = dist_destination
                    reached_destination = True
                else:
                    dist_target = seg[5]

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
                    self.update_bet_state(reached_destination=True)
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
                acc = self.agent.vehicle_model.get_avg_acc_for_speed(self.agent.vehicle_class.acceleration_distribution, self.agent.velocity, np.sign(seg_vel - self.agent.velocity))

            self.agent.velocity, delta_soc, traveled_distance_step = self.agent.vehicle_model.vehicle_model_dt(
                velocity_is=self.agent.velocity,
                soc=self.agent.soc,
                velocity_target=seg_vel,
                acceleration=acc,
                elevation_grade=elevation_grade,
                dt=dt
            )

            self.agent.traveled_distance += traveled_distance_step
            self.agent.distance_to_destination -= traveled_distance_step
            self.agent.hos_state.time_driving += dt
            self.agent.hos_state.time_driving_total += dt
            self.agent.soc += delta_soc
            self.agent.route_state[4] = float((self.agent.traveled_distance - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
            t_rem -= dt


            if dist_target - self.agent.traveled_distance <= epsilon:
                # already at the target: treat as arrival
                if has_station or reached_destination:
                    self.agent.traveled_distance = dist_target
                    if has_station:
                        self.agent.route_state[4] = cpo_segment_proportion
                    else:
                        self.agent.route_state[4] = float((dist_target - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
                    self.agent.velocity = 0.0
                    self.agent.dt_carryover = t_rem
                    # The two are mutually exclusive (reached_destination is only set when no
                    # station was found on this segment), so this says which arrival it is.
                    self.update_bet_state(reached_destination=reached_destination)
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state(reached_destination=True)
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

        while t_rem > 0:
            seg_idx = int(self.agent.route_state[0])

            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]

            if seg[8]:  # no_road_driving (ferry / sea crossing)
                t_rem, should_break = self._handle_no_road_segment(seg_idx, t_rem)
                if should_break:
                    break
                continue

            self.agent.velocity = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0
            elevation_grade = np.arctan((seg[7] - seg[6]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0

            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                self.agent.velocity *= self.agent.delay_factor

            # Check if planned charging station is on this segment by comparing indices for the target seg_idx
            has_station = False
            cpo_info_list = self.agent.route_cpo_info.get(seg_idx)
            if cpo_info_list and seg_idx == self.agent.planned_charging_stop.seg_idx:
                station_id = self.agent.planned_charging_stop.station_id
                for cpo_info in cpo_info_list:
                    if cpo_info[0] == station_id:
                        dist_station = seg[4] + (seg[5] - seg[4]) * cpo_info[5]
                        # If station is still ahead in this segment, choose it as target
                        if self.agent.traveled_distance <= dist_station:
                            dist_target = dist_station
                            cpo_segment_proportion = cpo_info[5]
                            has_station = True
                        break
            # Ensure, destination nodes are registered as a target even if they are not embedded as a station in route_cpo_info
            reached_destination = False
            if not has_station:
                dist_destination = self.agent.traveled_distance + self.agent.distance_to_destination
                if dist_destination <= seg[5] + epsilon:
                    dist_target = dist_destination
                    reached_destination = True
                else:
                    dist_target = seg[5]

            # Protect against zero/near-zero remaining distance to avoid dt=0 loops and check for arrival at target
            # Handle end of route case (Destinations or Depots are treated as "Stops" at the end of the last segment)
            remaining = dist_target - self.agent.traveled_distance
            if remaining <= epsilon:
                # already at the target: treat as arrival
                if has_station or reached_destination:
                    self.agent.traveled_distance = dist_target
                    if has_station:
                        self.agent.route_state[4] = cpo_segment_proportion
                    else:
                        self.agent.route_state[4] = float((dist_target - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
                    self.agent.velocity = 0.0
                    self.agent.dt_carryover = t_rem
                    # The two are mutually exclusive (reached_destination is only set when no
                    # station was found on this segment), so this says which arrival it is.
                    self.update_bet_state(reached_destination=reached_destination)
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state(reached_destination=True)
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
                    self.update_bet_state(reached_destination=True)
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

            self.agent.velocity, delta_soc, traveled_distance_step = self.agent.vehicle_model.vehicle_model_dt(
                velocity_is=self.agent.velocity,
                soc=self.agent.soc,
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
        
        while t_rem > 0:
            seg_idx = int(self.agent.route_state[0])

            # No more segments -> reached destination
            if seg_idx >= len(self.agent.route_segments):
                break

            seg = self.agent.route_segments[seg_idx]

            if seg[8]:  # no_road_driving (ferry / sea crossing)
                t_rem, should_break = self._handle_no_road_segment(seg_idx, t_rem)
                if should_break:
                    break
                continue

            self.agent.velocity = (seg[5] - seg[4]) / (seg[3] - seg[2]) if (seg[3] - seg[2]) > 0 else 0.0

            if self.agent.model.real_world_delay and self.agent.delay_factor is not None:
                self.agent.velocity *= self.agent.delay_factor

            # Check if planned charging station is on this segment by comparing indices for the target seg_idx
            has_station = False
            cpo_info_list = self.agent.route_cpo_info.get(seg_idx)
            if cpo_info_list and seg_idx == self.agent.planned_charging_stop.seg_idx:
                station_id = self.agent.planned_charging_stop.station_id
                for cpo_info in cpo_info_list:
                    if cpo_info[0] == station_id:
                        dist_station = seg[4] + (seg[5] - seg[4]) * cpo_info[5]
                        # If station is still ahead in this segment, choose it as target
                        if self.agent.traveled_distance <= dist_station:
                            dist_target = dist_station
                            cpo_segment_proportion = cpo_info[5]
                            has_station = True
                        break
            # Ensure, destination nodes are registered as a target even if they are not embedded as a station in route_cpo_info
            reached_destination = False
            if not has_station:
                dist_destination = self.agent.traveled_distance + self.agent.distance_to_destination
                if dist_destination <= seg[5] + epsilon:
                    dist_target = dist_destination
                    reached_destination = True
                else:
                    dist_target = seg[5]

            # Protect against zero/near-zero remaining distance to avoid dt=0 loops and check for arrival at target
            # Handle end of route case (Destinations or Depots are treated as "Stops" at the end of the last segment)
            remaining = dist_target - self.agent.traveled_distance
            if remaining <= epsilon:
                # already at the target: treat as arrival
                if has_station or reached_destination:
                    self.agent.traveled_distance = dist_target
                    if has_station:
                        self.agent.route_state[4] = cpo_segment_proportion
                    else:
                        self.agent.route_state[4] = float((dist_target - seg[4]) / (seg[5] - seg[4])) if (seg[5] - seg[4]) > 0 else 0.0
                    self.agent.velocity = 0.0
                    self.agent.dt_carryover = t_rem
                    # The two are mutually exclusive (reached_destination is only set when no
                    # station was found on this segment), so this says which arrival it is.
                    self.update_bet_state(reached_destination=reached_destination)
                    break
                else:
                    # advance to next segment
                    seg_idx += 1
                    if seg_idx >= len(self.agent.route_segments):
                        self.agent.traveled_distance = seg[5]
                        self.agent.velocity = 0.0
                        self.agent.route_state[0] = seg_idx - 1
                        self.agent.route_state[4] = 1.0
                        self.update_bet_state(reached_destination=True)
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
                    self.update_bet_state(reached_destination=True)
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