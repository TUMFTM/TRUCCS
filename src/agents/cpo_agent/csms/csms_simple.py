import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.enums import ChargerType, CPAvailability
from agents.cpo_agent.csms.csms import CSMS


class CSMSSimple(CSMS):
    """Weighted-share water-filling allocation of available site power across occupied charge
    points, honouring reservation guarantees first and capping per-CP and by total site power.

    Two passes, because a reservation is a promise about power and not only about a charge point:

    1. Every truck holding a reservation active right now gets its guaranteed power first. Without
       this the allocation is blind to reservations -- site power is split evenly across whoever
       happens to be plugged in -- so a truck that booked a window sized for 400 kW can find itself
       on 147 kW because two ad-hoc trucks arrived, and it leaves far short of the SOC its plan
       depends on. Ad-hoc charging is exactly what pass 2 hands the remainder to, which is what
       makes the guarantee mean anything.
    2. Whatever is left over is water-filled across *all* occupied charge points by charger-type
       weight, on top of the floors. The guarantee is a floor, not a cap: a reserved truck alone at
       a large site still charges at nameplate, so reserving is never slower than not reserving.

    With no reservations in play the floors are all zero and this reduces exactly to the plain
    weighted water-fill it replaces.
    """
    name = 'csms_simple'


    def allocate(self) -> None:
        agent = self.agent

        # Compute available site power
        agent.current_available_power_site = agent.site_power_max - agent.current_eigenconsumtion  # [kVA]

        occupied = [cp for cp in agent.charge_points if cp.availability == CPAvailability.occupied]

        # No trucks connected
        if not occupied:
            agent.current_charging_power = 0.0
            return

        available = max(0.0, float(agent.current_available_power_site))

        # Per-CP ceiling: the charge point's own rating, bounded by its type's cap.
        type_cap = {
            ChargerType.ccs: float(agent.ccs_power_max),
            ChargerType.mcs: float(agent.mcs_power_max),
            ChargerType.lpc: float(agent.lpc_power_max),
        }
        ceiling = {}
        for cp in occupied:
            cap = type_cap.get(cp.charger_type, float(cp.power_max))
            ceiling[cp.cp_id] = min(float(cp.power_max), cap) if cp.power_max > 0.0 else cap

        alloc = {cp.cp_id: 0.0 for cp in occupied}

        # --- Pass 1: reservation guarantees ------------------------------------------------
        floors = self._reserved_floors(occupied, ceiling)
        total_floor = sum(floors.values())
        if total_floor > available:
            # Guarantees are booked against each reservation's expected *average* draw (see
            # CPOReservationController.committed_power_avg), so a moment where several reserved
            # trucks all draw their peak can exceed the site limit. Nothing can conjure the power,
            # so share the shortfall proportionally rather than letting the first CP in the list
            # take everything.
            scale = (available / total_floor) if total_floor > 0.0 else 0.0
            floors = {cp_id: f * scale for cp_id, f in floors.items()}
            total_floor = available
        alloc.update(floors)
        residual = max(0.0, available - total_floor)

        # --- Pass 2: water-fill the remainder ----------------------------------------------
        base_weights = {
            ChargerType.ccs: agent.power_share_ccs,
            ChargerType.mcs: agent.power_share_mcs,
            ChargerType.lpc: agent.power_share_lpc,
        }
        while residual > 1e-6:
            # Only charge points with headroom left compete for what remains.
            valid = {}
            for cp in occupied:
                if alloc[cp.cp_id] < ceiling[cp.cp_id] - 1e-9:
                    valid.setdefault(cp.charger_type, []).append(cp)
            if not valid:
                break
            denom = sum(base_weights.get(t, 0.0) for t in valid)
            if denom <= 0.0:
                break

            given = 0.0
            for t, cps in valid.items():
                share = (base_weights.get(t, 0.0) / denom) * residual
                per_cp = share / len(cps)
                for cp in cps:
                    give = min(per_cp, ceiling[cp.cp_id] - alloc[cp.cp_id])
                    alloc[cp.cp_id] += give
                    given += give
            if given <= 1e-12:
                break
            residual -= given

        for cp in occupied:
            cp.power_is = alloc[cp.cp_id]

        # Update total charging power at the site
        charging_power_ccs = self.compute_power(agent.charge_points, charger_type=ChargerType.ccs)
        charging_power_mcs = self.compute_power(agent.charge_points, charger_type=ChargerType.mcs)
        charging_power_lpc = self.compute_power(agent.charge_points, charger_type=ChargerType.lpc)
        agent.current_charging_power = charging_power_ccs + charging_power_mcs + charging_power_lpc   # [kW]

        return

    def _reserved_floors(self, occupied, ceiling):
        """{cp_id: guaranteed power [kW]} for the trucks currently on a reservation of their own.

        Empty for an ad-hoc-only CPO (no reservation controller) and for one whose reservations
        promise only a charge point rather than power (`guarantees_power` False, as under
        ReservationControllerBasicTime, whose schedule power column is the echoed request and not
        an undertaking). Either way this reduces to the plain water-fill. The vehicle id is matched
        as well as the time slot: a truck plugged into a charge point someone else reserved is an
        ad-hoc user of it and has no claim on that guarantee.
        """
        agent = self.agent
        controller = getattr(agent, 'reservation_controller', None)
        floors = {}
        if controller is None or not getattr(controller, 'guarantees_power', False):
            return floors

        split_duration = float(getattr(controller, 'split_duration', 0.0) or 0.0)
        if split_duration <= 0.0:
            return floors
        # The schedule's own time base, not the agent's start_time: they coincide today but the
        # schedule is what the guarantee was written against.
        time_idx = int(math.floor((agent.time_of_day - controller.simulation_start_time) / split_duration))

        for cp in occupied:
            bet_id = cp.bet_unique_id
            if bet_id is None or bet_id < 0:
                continue
            guaranteed = controller.guaranteed_power(cp.cp_id, time_idx, bet_id)
            if guaranteed is None:
                continue
            floors[cp.cp_id] = min(guaranteed, ceiling[cp.cp_id])
        return floors

    @staticmethod
    def compute_power(charge_points: list, charger_type) -> float:
        """Sum the current charging power for all charge points of a given type."""
        return float(sum(cp.power_avg for cp in charge_points if cp.charger_type == charger_type))

    @staticmethod
    def set_power(charge_points: list, power_max_possible_per_cp, charger_type, ccs_power_max=None, mcs_power_max=None, lpc_power_max=None):
        """Set current max power on all occupied charge points of the given type."""
        if charger_type == ChargerType.ccs:
            cap = float(ccs_power_max)
        elif charger_type == ChargerType.mcs:
            cap = float(mcs_power_max)
        else:
            cap = float(lpc_power_max)
        power_value = min(cap, float(power_max_possible_per_cp))
        for cp in charge_points:
            if cp.charger_type == charger_type and cp.availability == CPAvailability.occupied:
                cp.power_is = power_value
        return
