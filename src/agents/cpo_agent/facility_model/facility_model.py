import os
import sys
from dataclasses import dataclass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.dataclasses import ChargingStation
from utils.enums import ChargerType, CPAvailability, CPReservability
from utils.registry import Pluggable, Registry


@dataclass(slots=True)
class Facility:
    """What a facility model hands back to the CPO: the physical layout of one site.

    charge_points:   every charge point of the site, with charge_points[i].cp_id == i.
    n_parking_spots: parking spots without a charger.
    """
    charge_points: list[ChargingStation]
    n_parking_spots: int

    def __post_init__(self):
        for idx, cp in enumerate(self.charge_points):
            if cp.cp_id != idx:
                raise ValueError(f"charge_points[{idx}] has cp_id {cp.cp_id}; cp_id must equal the list index")
        self.n_parking_spots = int(self.n_parking_spots)
        if self.n_parking_spots < 0:
            raise ValueError(f"n_parking_spots must be >= 0, got {self.n_parking_spots}")

    def n_cp_by_type(self) -> list[int]:
        """Charge point counts as [CCS, MCS, LPC]."""
        return [sum(1 for cp in self.charge_points if cp.charger_type == charger_type)
                for charger_type in (ChargerType.ccs, ChargerType.mcs, ChargerType.lpc)]


class FacilityModel(Pluggable):
    """Base class for the model that decides what is built at a CPO site: how many charge points,
    of which type, power and reservability, and how many parking spots. Subclasses must implement
    build. Selected in CPO.__init__ by the config key cpo_facility_model: a subclass with a
    `name` in a file of this folder is selectable under that name (see utils/registry.py)."""
    registry = Registry('cpo_facility_model', 'agents/cpo_agent/facility_model')

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        self.config = agent.config

    def build(self, station_status, station_charge_points, n_parking_spots) -> Facility:
        """Return the site layout.

        station_status:        'status' of the site in the cpo_list ('operating' for existing sites).
        station_charge_points: [CCS, MCS, LPC] counts of the site in the cpo_list.
        n_parking_spots:       parking spots of the site in the cpo_list.

        The site's grid connection power is available as self.agent.site_power_max [kVA]
        (CIS_expansion_factor already applied).
        """
        raise NotImplementedError(f"{type(self).__name__} must implement build")

    @staticmethod
    def make_charge_points(specs) -> list[ChargingStation]:
        """Create free charge points with consecutive cp_ids from (ChargerType, power_max [kW],
        CPReservability) tuples, in the order given."""
        return [
            ChargingStation(
                cp_id=cp_id,
                charger_type=charger_type,
                power_max=power_max,
                power_is=power_max,
                power_avg=0.0,
                availability=CPAvailability.free,
                bet_unique_id=-1,
                time_charging=0.0,
                reservability=reservability,
            )
            for cp_id, (charger_type, power_max, reservability) in enumerate(specs)
        ]
