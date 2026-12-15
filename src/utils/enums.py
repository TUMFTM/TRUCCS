from enum import Enum

### Unspecified Enums:
class ChargerType(Enum):
    none = -1
    ccs = 0
    mcs = 1
    lpc = 2

class ChargingDecision(Enum):
    no_charging = 0
    do_charging = 1

class BreakDecision(Enum):
    no_break = 0
    do_break = 1

class StationType(Enum):
    exit_node = -3
    depot_parking = -2
    depot_cpo = -1
    public_parking = 0
    public_cpo = 1

class StopType(Enum):
    rest_only = 0
    charging_only = 1
    charging_and_resting = 2
    no_stop = 3

class BreakType(Enum):
    no_break = 0
    onroute_full_break = 1
    onroute_split_first = 2
    onroute_split_second = 3
    full_rest = 4

class BreakTypeDuration(Enum):
    no_break = 0
    onroute_full_break = 45
    onroute_split_first = 15
    onroute_split_second = 30
    full_rest = 660

class BreakStatus(Enum):
    no_break_done = 0
    first_split_done = 1
    second_split_done = 2
    full_break_done = 3
    full_rest_done = 4

class ChargeStopPlanning(Enum):
    next_tour_stop = 0
    full_tour_planning = 1

### Reservation Enums:
class ReserveNowStatus(Enum):
    accepted = 0
    faulted = 1
    occupied = 2
    rejected = 3
    unavailable = 4

### CPO enums:
class CPOReservationStrategy(Enum):
    strict_flexibility = 1
    starttime_flexibility = 2
    chargertype_flexibility = 3
    duration_flexibility = 4
    starttime_and_chargertype_flexibility = 5
    full_flexibility = 6

class CPOReservationMisusePolicy(Enum):
    no_action = 0
    remove_on_time = 1
    remove_immediately = 2
    
class CPOReservationAssignmentPolicy(Enum):
    stick_to_schedule = 0
    longest_waiting = 1

class CPReservability(Enum):
    adhoc_only = 0
    reservation_only = 1
    adhoc_and_reservation = 2

class CPReservationPriceLogic(Enum):
    per_use = 0
    per_time = 1
    per_energy = 2
    per_power = 3

class CPAvailability(Enum):
    free = 0
    occupied = 1
    booked = 2


### BET enums:
class BETActivity(Enum):
    driving = 0
    charging = 1
    queueing = 2
    parking = 3
    arrived_cpo = 4
    arrived_parking = 5
    arrived_depot = 6
    arrived_destination = 7
    stuck = 8
    idle = 9
    prepare_charging = 10
    prepare_driving = 11
    waiting_for_start = 12
    resting_after_charging = 13
    prepare_charging_overnight = 14
    charging_overnight = 15
    overnight_resting_after_charging = 16
    queueing_overnight = 17
    parking_after_charging = 18
    overnight_parking_after_charging = 19
    driving_to_station = 20
    driving_from_station = 21
    queueing_for_parking = 22

class BETArrival(Enum):
    no_arrival = 0
    cpo_arrival = 1
    depot_arrival_with_charging = 2
    depot_arrival_without_charging = 3
    exit_simarea = 4
    parking_arrival = 5
    arrival_in_upcoming_timestep = 6

class BETActivityGoal(Enum):
    driving = 0
    charging = 1
    queueing = 2
    parking = 3
    idle = 4
    resting = 5
    onroute_break = 6
    overnight_break = 7

class BETDestination(Enum):
    depot = 0
    public_cp = 1
    depot_cp = 2

class BETReservationStrategy(Enum):
    no_flexibility = 0
    no_negative_flexibility = 1
    full_flexibility = 2

class BETReservationChargerTypeFlexibility(Enum):
    no_flexibility = 0
    flexible = 1

class BETReservationPolicy(Enum):
    reservation_aligned = 0
    misuse_reserved_time = 1

class ReservationPricing(Enum):
    # How a planner prices the wait at a charging stop -- i.e. what the caller intends to do with the plan. Passed explicitly to every calc_charging_stops call. The reservation controller's `pricing` property gives the value for plans it will act on.
    none = 0        # nothing will be negotiated: queueing is real and priced, no reservation price (no_reservation, ad-hoc fallback, feasibility rechecks)
    always = 1      # every charging stop is reserved: the wait drops out, the reservation price is paid (reservation_simple)
    cost_aware = 2  # per stop the cheaper of queueing and reserving (reservation_cost_aware)

class ChargingContract(Enum):
    contract_constant = 0
    contract_dynamic = 1
