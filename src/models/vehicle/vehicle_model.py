"""Vehicle models selectable with the config key bet_vehicle_model.

A vehicle model is a set of three classes that have to fit each other, so they are selected
together under one name:

    movement_class       drives the truck along its route, one tick at a time
                         (models/vehicle/bet_movement.py, BaseMovement).
    reachability_class   the tour simulation the planners use: walks the route ahead with the same
                         physics and returns the stations in reach
                         (agents/bet_agent/planning_model/bet_charging_reachability.py,
                         BaseChargingReachability).
    power_demand_class   turns a driving state into the power demand handed to the battery model
                         (models/vehicle/power_demand_model.py, PowerDemandModelBase).

A subclass of VehicleModel with a `name` in a file of this folder is selectable under that name
(see utils/registry.py); it can combine existing classes with new ones.
"""
from agents.bet_agent.planning_model.bet_charging_reachability import (
    BETChargingReachabilityAccelerationModel, BETChargingReachabilityBasicModel, BETChargingReachabilityLongitudinalModel)
from models.vehicle.bet_movement import BETMovementAccelerationModel, BETMovementBasicModel, BETMovementLongitudinalModel
from models.vehicle.power_demand_longitudinal import PowerDemandLongitudinal
from models.vehicle.power_demand_model import PowerDemandConsumption
from utils.registry import Pluggable, Registry


class VehicleModel(Pluggable):
    registry = Registry('bet_vehicle_model', 'models/vehicle')

    movement_class = None
    reachability_class = None
    power_demand_class = None
    # Whether the model reads the acceleration distribution of the vehicle profile (data_bet_acceleration_distribution), which main.py then loads.
    needs_acceleration_distribution = False


class VehicleModelBasic(VehicleModel):
    name = 'basic'
    movement_class = BETMovementBasicModel
    reachability_class = BETChargingReachabilityBasicModel
    power_demand_class = PowerDemandConsumption


class VehicleModelLongitudinal(VehicleModel):
    name = 'longitudinal'
    movement_class = BETMovementLongitudinalModel
    reachability_class = BETChargingReachabilityLongitudinalModel
    power_demand_class = PowerDemandLongitudinal


class VehicleModelLongitudinalAcc(VehicleModel):
    # Not validated and usable yet, but the classes are implemented and selectable.
    name = 'longitudinal_acc'
    movement_class = BETMovementAccelerationModel
    reachability_class = BETChargingReachabilityAccelerationModel
    power_demand_class = PowerDemandLongitudinal
    needs_acceleration_distribution = True
