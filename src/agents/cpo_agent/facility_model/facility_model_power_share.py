import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.enums import ChargerType, CPReservability

from agents.cpo_agent.facility_model.facility_model import FacilityModel, Facility


class FacilityModelPowerShare(FacilityModel):
    """Sizes a site from its grid connection power and the configured power shares per charger type.

    'operating' sites keep the charger counts of the cpo_list; every other site gets its counts
    from site_power_max and share_*_cp / *_power_max / power_factor_* / share_charger_oversupply_*.
    The steps are separate methods so a variant can subclass and replace a single one.
    """
    name = 'power_share'

    def build(self, station_status, station_charge_points, n_parking_spots) -> Facility:
        n_ccs, n_mcs, n_lpc = (int(n) for n in self.size_chargers(station_status, station_charge_points))

        # For fleets that are entirely ICE (no vehicle profile in this run ever charges), optionally
        # repurpose the charge points at this station (whether already 'operating' or newly built)
        # into extra parking spots instead, since ICE trucks never charge. Mixed fleets keep their
        # charge points, since some agents still need them.
        n_cp_transformed_to_parking = 0
        if self.config['transform_cp_to_parking'] and self.fleet_all_ice():
            n_cp_transformed_to_parking = n_ccs + n_mcs + n_lpc
            n_ccs = n_mcs = n_lpc = 0

        charge_points = self.build_charge_points(n_ccs, n_mcs, n_lpc)
        n_parking_spots = self.size_parking(station_status, n_parking_spots, n_lpc) + n_cp_transformed_to_parking
        return Facility(charge_points=charge_points, n_parking_spots=n_parking_spots)

    def size_chargers(self, station_status, station_charge_points):
        """Number of (CCS, MCS, LPC) charge points of the site."""
        config = self.config
        site_power_max = self.agent.site_power_max
        # If station status is already "operating", take the existing chargers, else calculate the number of chargers based on the grid connection power and the configuration parameters for charger shares and oversupply
        if station_status == 'operating':
            return station_charge_points[0], station_charge_points[1], station_charge_points[2]
        if config.get('enable_fill_power_with_chargers', False):
            return self.size_chargers_fill_power(site_power_max, config)

        n_cp_mcs_power_site = (config['share_mcs_cp'] * site_power_max * config['power_factor_mcs']) / (config['mcs_power_max'])
        n_cp_mcs = math.ceil(n_cp_mcs_power_site * config['share_charger_oversupply_mcs'])

        n_cp_ccs_power_site = (config['share_ccs_cp'] * site_power_max * config['power_factor_ccs']) / (config['ccs_power_max'])
        n_cp_ccs = math.ceil(n_cp_ccs_power_site * config['share_charger_oversupply_ccs'])

        n_cp_lpc_power_site = (config['share_lpc_cp'] * site_power_max * config['power_factor_lpc']) / (config['lpc_power_max'])
        n_cp_lpc = math.ceil(n_cp_lpc_power_site * config['share_charger_oversupply_lpc'])
        return n_cp_ccs, n_cp_mcs, n_cp_lpc

    @staticmethod
    def size_chargers_fill_power(site_power_max, config):
        """Size CCS/MCS/LPC charger counts for a newly-planned site in two passes.

        Pass 1: each type independently gets floor(its own power-share budget / its nameplate power)
        whole chargers -- so every type with a real assigned share (e.g. LPC at 15%) is guaranteed to
        use its full share on its own, unaffected by what any other type does.

        Pass 2: whatever fraction of each type's own budget couldn't fit another whole charger (plus a
        0%-share type's entire, otherwise-unused budget, e.g. CCS at 0%) is pooled into one leftover
        amount, which is then spent on additional whole chargers starting with the largest-rated charger
        type and working down, until nothing more fits. This uses as much of the site's grid connection
        power as possible without ever installing a charger whose nameplate power exceeds what its share
        (or the site) can actually support -- unlike ceil, which rounds each type up independently and can
        do exactly that.
        """
        charger_types = [
            ('mcs', config['mcs_power_max'], config['share_mcs_cp'], config['power_factor_mcs'], config['share_charger_oversupply_mcs']),
            ('ccs', config['ccs_power_max'], config['share_ccs_cp'], config['power_factor_ccs'], config['share_charger_oversupply_ccs']),
            ('lpc', config['lpc_power_max'], config['share_lpc_cp'], config['power_factor_lpc'], config['share_charger_oversupply_lpc']),
        ]

        # Pass 1: each type's own guaranteed share, independent of the others.
        n_cp = {}
        leftover_power = 0.0
        for name, power_max, share, power_factor, oversupply in charger_types:
            budget = share * site_power_max * power_factor * oversupply
            n = math.floor(budget / power_max) if power_max > 0 else 0
            n_cp[name] = n
            leftover_power += budget - n * power_max

        # Pass 2: pooled leftover fills additional chargers, biggest charger type first.
        for name, power_max, share, power_factor, oversupply in sorted(charger_types, key=lambda t: t[1], reverse=True):
            if power_max <= 0:
                continue
            additional = math.floor(leftover_power / power_max)
            n_cp[name] += additional
            leftover_power -= additional * power_max

        return n_cp['ccs'], n_cp['mcs'], n_cp['lpc']

    def fleet_all_ice(self) -> bool:
        """True if every vehicle profile with a nonzero share in this run is ICE."""
        return all(
            self.model.vehicle_types[profile].powertrain_type == 'ice'
            for profile, share in self.model.vehicle_profile_shares.items()
            if share > 0
        )

    def build_charge_points(self, n_ccs, n_mcs, n_lpc):
        """Charge points grouped CCS, MCS, LPC; the first share_*_with_reservability of each type
        get cpo_reservation_type, the rest are ad-hoc only."""
        config = self.config
        reservation_type = CPReservability[config['cpo_reservation_type']]  # 'adhoc_only', 'reservation_only', 'adhoc_and_reservation'
        specs = []
        for charger_type, n, power_max, share_reservable in (
            (ChargerType.ccs, n_ccs, config['ccs_power_max'], config['share_hpc_with_reservability']),
            (ChargerType.mcs, n_mcs, config['mcs_power_max'], config['share_hpc_with_reservability']),
            (ChargerType.lpc, n_lpc, config['lpc_power_max'], config['share_lpc_with_reservability']),
        ):
            n_reservable = int(round(n * share_reservable))
            for i in range(n):
                specs.append((charger_type, power_max, reservation_type if i < n_reservable else CPReservability.adhoc_only))
        return self.make_charge_points(specs)

    def size_parking(self, station_status, n_parking_spots, n_lpc) -> int:
        """Parking spots without a charger, before any charge points transformed to parking are added."""
        config = self.config
        if config['override_n_parking_spots']:
            n_parking_spots = config['n_parking_spots_operating_cpo'] if station_status == 'operating' else config['n_parking_spots']
        n_parking_spots = math.ceil(n_parking_spots * config['parking_expansion_factor'])
        if config['lpc_chargers_at_parking_spots']:
            n_parking_spots = max(n_parking_spots - n_lpc, 0)  # if LPC chargers are at parking spots, they take up parking spots, so we need to subtract them from the total number of parking spots
        return n_parking_spots
