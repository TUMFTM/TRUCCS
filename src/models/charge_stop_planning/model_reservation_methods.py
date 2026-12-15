from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class ReservationRequestMessage:    
    sender: Optional[int] = None
    recipient: Optional[int] = None
    type_of_stop: Optional[int] = None
    break_type: Optional[int] = None
    battery_energy: Optional[float] = None
    time_start: Optional[float] = None
    soc_start: Optional[float] = None
    charger_type: Optional[List[int]] = None
    duration_min: Optional[List[float]] = None
    # kWh / kW throughout, one entry per charger_type. The sender normalises to these units:
    # charging_time_from_power_curve reports Wh and Wh/s, and a CPO that books site capacity
    # against power_avg compares it directly with its own site_power_max, so a mixed-unit value
    # here mis-sizes every guarantee by 3.6x without failing anywhere visible.
    energy_reserved: Optional[List[float]] = None   # [kWh]
    # energy_max: Optional[List[float]] = None
    power_avg: Optional[List[float]] = None         # [kW] expected average draw
    power_max: Optional[List[float]] = None         # [kW] peak the vehicle/charger can sustain
    start_time_flexibility: Optional[List[float]] = None
    additional_info: Optional[List[float]] = None

@dataclass
class ReservationResponseMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    type_of_stop: Optional[int] = None
    alternatives: List[str] = field(default_factory=list)

@dataclass
class ReservationConfirmationMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    cp_id: Optional[int] = None
    charger_type: Optional[int] = None
    start_time: Optional[int] = None
    soc_start: Optional[float] = None
    duration: Optional[float] = None
    energy_reserved: Optional[float] = None
    power_avg: Optional[float] = None
    power_max: Optional[float] = None

@dataclass
class ReservationRejectionMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    reason: Optional[str] = None



@dataclass
class ReservationDirectMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    preferred_charger_type: Optional[List[int]] = None
    cp_idx: Optional[int] = None
    type_of_stop: Optional[int] = None
    eta: Optional[float] = None
    reservation_duration: Optional[float] = None
    reservation_power: Optional[float] = None
    reservation_energy: Optional[float] = None

@dataclass
class BETDeclineMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    cp_id: Optional[int] = None
    charger_type: Optional[int] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None
    power: Optional[float] = None
    energy: Optional[float] = None


@dataclass
class BETConfirmationMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    cp_id: Optional[int] = None
    charger_type: Optional[int] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None
    power: Optional[float] = None
    energy: Optional[float] = None

@dataclass
class ReservationCancellationMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    cp_id: Optional[int] = None
    charger_type: Optional[int] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None




@dataclass
class ParkingReservationRequestMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    time_start: Optional[float] = None
    duration_min: Optional[float] = None
    start_time_flexibility: Optional[List[float]] = None
    max_candidates: Optional[int] = None

@dataclass
class ParkingReservationResponseMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    alternatives: List = field(default_factory=list)

@dataclass
class ParkingReservationConfirmationMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    confirmed: bool = False
    spot_id: Optional[int] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None

@dataclass
class ParkingReservationCancellationMessage:
    sender: Optional[int] = None
    recipient: Optional[int] = None
    spot_id: Optional[int] = None
    start_time: Optional[float] = None
    duration: Optional[float] = None


class ReservationModelController:
    def __init__(self):
        '''Initialize the reservation model controller'''
        pass

    def reservation_request(self, bet, cpo, reservation_message):
        '''Send a reservation request to a CPO'''
        cpo_request_answer = cpo.reservation_system.manage_reservation_request(reservation_message)
        return cpo_request_answer

    def make_direct_reservation(self, vehicle, cpo, reservation_message):
        '''Make a direct reservation without checking for alternatives'''
        cpo_reservation_success = cpo.reservation_system.reserve(reservation_message.cp_idx, reservation_message.eta, reservation_message.reservation_duration, vehicle.unique_id, reservation_message.reservation_power, reservation_message.reservation_energy)
        return cpo_reservation_success
    
    def bet_confirm_reservation(self, vehicle, cpo, confirmation_message):
        '''Process the reservation confirmation message'''
        cpo_reservation_success = cpo.reservation_system.manage_reservation_request(confirmation_message)
        return cpo_reservation_success

    def bet_decline_reservation(self, vehicle, cpo, decline_message):
        '''Process the decline message and ask for new alternatives'''
        cpo_reservation_success = cpo.reservation_system.manage_reservation_request(decline_message)
        return cpo_reservation_success

    # def make_reservation(self, vehicle, cpo):
    #     '''Make a reservation for a vehicle at a specific CPO'''
    #     reservation = {
    #         'vehicle': vehicle,
    #         'cpo': cpo
    #     }
    #     self.reservations.append(reservation)
    #     return reservation

    # def cancel_reservation(self, reservation):
    #     '''Cancel a specific reservation'''
    #     self.reservations.remove(reservation)

    # def get_reservations(self):
    #     '''Get a list of all reservations'''
    #     return self.reservations