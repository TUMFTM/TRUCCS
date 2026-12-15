"""The pluggable modules of a run and the configuration keys that select them.

`validate_module_selection` checks every selection key against the registry of its base class
before the (slow) list loading, so a mistyped name fails at once and with the names that exist,
and then that the selected modules fit the configured reservation settings.
"""
from agents.bet_agent.behavior_model.behavior_model_base import BehaviorModelBase
from agents.bet_agent.planning_model.bet_planning_base import BETPlanningBase
from agents.bet_agent.reservation_model.bet_reservation_base import BETReservationBase
from agents.cpo_agent.csms.csms import CSMS
from agents.cpo_agent.facility_model.facility_model import FacilityModel
from agents.cpo_agent.scheduling_model.cpo_reservation_base import CPOReservationController
from agents.parking_agent.scheduling_model.parking_reservation_controller import ParkingReservationController
from models.battery.battery_model import BatteryModelBase
from models.vehicle.vehicle_model_set import VehicleModelSet

_REQUIRED = object()

# (config key, base class holding the registry, value used when the key is missing,
#  values that are valid without being a module)
MODULE_SELECTION = (
    ('bet_planning_logic', BETPlanningBase, _REQUIRED, ()),
    ('bet_behavior_model', BehaviorModelBase, 'planner_default', ('planner_default',)),
    ('bet_booking_logic', BETReservationBase, _REQUIRED, ()),
    ('bet_vehicle_model', VehicleModelSet, _REQUIRED, ()),
    ('battery_model', BatteryModelBase, None, (None,)),
    ('cpo_facility_model', FacilityModel, 'power_share', ()),
    ('cpo_booking_logic', CPOReservationController, _REQUIRED, ('no_reservation',)),
    ('cpo_energy_management', CSMS, _REQUIRED, ()),
    ('parking_booking_logic', ParkingReservationController, 'no_reservation', ('no_reservation',)),
    ('parking_lot_booking_logic', ParkingReservationController, _REQUIRED, ('no_reservation',)),
)


def validate_module_selection(config) -> None:
    """Raise a ValueError naming the key and the available modules for every selection key whose
    value is neither a registered module nor one of the key's other valid values."""
    for key, base, default, other_values in MODULE_SELECTION:
        if default is _REQUIRED and key not in config:
            raise ValueError(f"The configuration has no {key}. Available: {base.registry.names()}")
        value = config.get(key, default)
        if value in other_values:
            continue
        names = base.registry.names()
        if value not in names:
            available = [v for v in other_values if v is not None] + names
            raise ValueError(
                f"{key} is {value!r}, which is not a module in src/{base.registry.folder}. Available: {available}")
    validate_batch_scheduling_timer(config)


def validate_batch_scheduling_timer(config) -> None:
    """A CPO reservation controller that declares schedules_in_batches answers after its
    collection window (time_collect_reservations), so the reservation_yield_timer of a reserving
    truck has to cover at least one window -- a shorter timer makes every truck give up before any
    batch answer can arrive, so no reservation would ever be made and nothing would fail visibly."""
    if config.get('bet_booking_logic', 'no_reservation') == 'no_reservation':
        return
    cpo_logic = config.get('cpo_booking_logic', 'no_reservation')
    if cpo_logic == 'no_reservation' or not CPOReservationController.registry.get(cpo_logic).schedules_in_batches:
        return
    collect = config.get('time_collect_reservations', 5.0)
    if not _is_number(collect) or not collect > 0.0:
        raise ValueError(f"time_collect_reservations must be a positive number [min], got {collect!r}.")
    timer = config.get('reservation_yield_timer', 10.0)
    # A timer that is not a positive number is reported by utils.config_validation
    if _is_number(timer) and float(timer) < float(collect):
        raise ValueError(
            f"reservation_yield_timer ({timer} min) must be at least time_collect_reservations "
            f"({collect} min) under cpo_booking_logic {cpo_logic!r}, which schedules in batches, or "
            f"every batch answer arrives after the truck has stopped waiting for it.")
