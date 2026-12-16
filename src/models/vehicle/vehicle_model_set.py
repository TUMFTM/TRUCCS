"""Vehicle models selectable with the config key bet_vehicle_model.

A vehicle model is a set of three classes that have to fit each other, so they are selected
together under one name:

    movement_class       drives the truck along its route, one tick at a time
                         (models/vehicle/bet_movement.py, BaseMovement).
    reachability_class   the tour simulation the planners use: walks the route ahead with the same
                         physics and returns the stations in reach
                         (agents/bet_agent/planning_model/bet_charging_reachability.py,
                         BaseChargingReachability).
    vehicle_model_class  turns a driving state into the power demand handed to the battery model
                         (models/vehicle/vehicle_model_base.py, VehicleModelBase).

A subclass of VehicleModelSet with a `name` in a file of this folder is selectable under that name
(see utils/registry.py); it can combine existing classes with new ones.
"""
from agents.bet_agent.planning_model.bet_charging_reachability import (
    BETChargingReachabilityAccelerationModel, BETChargingReachabilityBasicModel, BETChargingReachabilitySimpleModel)
from models.vehicle.bet_movement import BETMovementAccelerationModel, BETMovementBasicModel, BETMovementSimpleModel
from models.vehicle.vehicle_longitudinal_model import VehicleLongitudinalModel
from models.vehicle.vehicle_model_base import VehicleConsumptionModel
from utils.registry import Pluggable, Registry


class VehicleModelSet(Pluggable):
    registry = Registry('bet_vehicle_model', 'models/vehicle')

    movement_class = None
    reachability_class = None
    vehicle_model_class = None
    # Whether the model reads the acceleration distribution of the vehicle profile (data_bet_acceleration_distribution), which main.py then loads.
    needs_acceleration_distribution = False


class VehicleModelSetBasic(VehicleModelSet):
    name = 'basic'
    movement_class = BETMovementBasicModel
    reachability_class = BETChargingReachabilityBasicModel
    vehicle_model_class = VehicleConsumptionModel


class VehicleModelSetSimple(VehicleModelSet):
    name = 'vehicle_model_simple'
    movement_class = BETMovementSimpleModel
    reachability_class = BETChargingReachabilitySimpleModel
    vehicle_model_class = VehicleLongitudinalModel


class VehicleModelSetAcceleration(VehicleModelSet):
    # Not validated and usable yet, but the classes are implemented and selectable.
    name = 'vehicle_model_acc'
    movement_class = BETMovementAccelerationModel
    reachability_class = BETChargingReachabilityAccelerationModel
    vehicle_model_class = VehicleLongitudinalModel
    needs_acceleration_distribution = True
