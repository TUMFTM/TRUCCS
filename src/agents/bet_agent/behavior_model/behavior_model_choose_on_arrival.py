import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import math
from agents.bet_agent.behavior_model.behavior_model_base import BehaviorModelBase
from utils.enums import BETActivityGoal, BETActivity, ChargerType

class BehaviorModelChooseOnArrival(BehaviorModelBase):
    name = 'choose_on_arrival'

    def _estimate_waiting_time(self, cpo_agent, cp_type, waiting_times):
        """Estimate the waiting time for cp_type when it isn't immediately available, returning
        the (possibly replaced) waiting_times array.

        If the CPO exposes a precomputed approximation, that replaces the whole array (not just
        this cp_type's entry) -- copied, not aliased, since cpo_agent.waiting_time_approx is the
        CPO's shared state across all agents; writing agent- or context-specific values (e.g.
        price/policy rejections) into it directly would corrupt what other BETs and other call
        sites read. Otherwise, only this cp_type's entry is updated from its queue length."""
        if cpo_agent.waiting_time_approx_flag:
            return list(cpo_agent.waiting_time_approx)

        if cp_type == ChargerType.ccs.value:
            queue_length = len(cpo_agent.queue_spots_ccs) if cpo_agent.queue_spots_ccs else 0
        elif cp_type == ChargerType.mcs.value:
            queue_length = len(cpo_agent.queue_spots_mcs) if cpo_agent.queue_spots_mcs else 0
        elif cp_type == ChargerType.lpc.value:
            queue_length = len(cpo_agent.queue_spots_lpc) if cpo_agent.queue_spots_lpc else 0

        if cpo_agent.n_cp[cp_type] == 0:
            waiting_times[cp_type] = float('inf')
        else:
            waiting_times[cp_type] = (float(math.floor(queue_length / cpo_agent.n_cp[cp_type])) + 0.5) * cpo_agent.max_cp_blocking_time_approximation[cp_type]  # +0.5 to account for the BET currently charging (approx. +0.5)
        return waiting_times

    def _select_cp_or_queue(self, cpo_agent, preferred_cp_type, cp_types, skip_check=None) -> None:
        """Shared selection logic for request_cp/request_cp_overnight: estimate a waiting time
        for each cp_type in cp_types, then either log in to the cheapest acceptable/available
        charge point, join its queue, or fall back to continue_no_cp_available if none qualify.

        cp_types not included in the passed-in list are left at float('inf') so they are never
        picked, regardless of what other charge points the CPO physically offers.
        skip_check(cp_type), if given, forces a cp_type to be treated as non-viable (e.g. a CPO
        that doesn't offer a given charger type for on-route demand)."""
        waiting_times = [float('inf')] * 3  # indexed by ChargerType value: CCS, MCS, LPC
        for cp_type in cp_types:
            if skip_check is not None and skip_check(cp_type):
                waiting_times[cp_type] = float('inf')
                continue
            if self.agent.charge_price_accept[cp_type] >= cpo_agent.charging_price[cp_type]:
                if cpo_agent.get_available_adhoc_cp(self.agent, cp_type) is not None:
                    waiting_times[cp_type] = 0.0
                    # If the preferred charger type is directly available, take it
                    if cp_type == preferred_cp_type:
                        cpo_agent.login_adhoc_cp(bet_agent=self.agent, cp_type=cp_type)
                        return

                else:
                    waiting_times = self._estimate_waiting_time(cpo_agent, cp_type, waiting_times)
            else:
                # Price not acceptable: mark as non-viable so it never gets treated as the
                # cheapest/fastest option below (matters most for a cp_type that also doesn't
                # physically exist at this station, which would otherwise keep its 0.0 init value).
                waiting_times[cp_type] = float('inf')

        # Choose the charger with the shortest waiting time, if available
        available_cp_types = {cp.charger_type.value for cp in cpo_agent.charge_points}
        sorted_waiting_times = sorted(enumerate(waiting_times), key=lambda x: x[1])
        # Take the one with the lowest waiting time, if acceptable. If the cp is directly available, login_charge_point, else login_queue
        for cp_type, waiting_time in sorted_waiting_times:
            if cp_type not in available_cp_types:
                continue
            if waiting_time < self.agent.waiting_duration_max[cp_type] and self.agent.charge_price_accept[cp_type] >= cpo_agent.charging_price[cp_type]:
                # Check actual availability instead of comparing approximations
                if cpo_agent.login_adhoc_cp(bet_agent=self.agent, cp_type=cp_type):
                    return
                # otherwise join the queue for that type
                self.model._login_cpo_queue(
                    bet_agent=self.agent,
                    cpo_agent=cpo_agent,
                    charger_type=ChargerType(cp_type)
                )
                return

        # If no acceptable charger type is available and the BET charging stop planning list has some more possibilities, the BET continues driving, otherwise, stay in the queue
        # Only fall back to a charger type that actually exists at this station (available_cp_types),
        # never to a type with a merely low/stale waiting_time estimate (e.g. price-rejected and absent).
        physically_present = [(ct, wt) for ct, wt in sorted_waiting_times if ct in available_cp_types]
        cp_type, waiting_time = physically_present[0] if physically_present else sorted_waiting_times[0]
        self.agent.bet_behavior.plan_supervisor.continue_no_cp_available(cpo_agent, cp_type)
        return

    def request_cp(self, station_id) -> None:
        """Request an available on-route charge point or join the queue at the given station."""
        cpo_agent = self.model.cpo_by_id.get(station_id)
        preferred_cp_type = self.agent.planned_charging_stop.charger_type.value
        if cpo_agent is None:
            print(f"BET agent {self.agent.unique_id}: Requested station ID {station_id} not found in model.")
            return

        if not self.agent.allow_low_power_chargers:
            # --- Only CCS/MCS ---
            self._select_cp_or_queue(cpo_agent, preferred_cp_type, [ChargerType.mcs.value, ChargerType.ccs.value])
        else:
            # --- LPC logic allowed ---
            self._select_cp_or_queue(
                cpo_agent, preferred_cp_type,
                [ChargerType.mcs.value, ChargerType.ccs.value, ChargerType.lpc.value],
                # This CPO doesn't offer its LPC chargers for on-route demand: never a viable candidate here
                skip_check=lambda cp_type: cp_type == ChargerType.lpc.value and not cpo_agent.allow_lpc_onroute_charger_cpo,
            )

    def request_cp_overnight(self, station_id) -> None:
        """Request an overnight charge point (LPC or HPC if allowed) or join the overnight queue at the given station."""
        cpo_agent = self.model.cpo_by_id.get(station_id)
        preferred_cp_type = self.agent.planned_charging_stop.charger_type.value

        if self.agent.allow_hpc_overnight_chargers_bet == False or cpo_agent.allow_hpc_overnight_chargers_cpo == False:
            # If HPC overnight charging is not allowed by either party, only check for LPC chargers and their queues
            # Check if lpc/overnight charging price is acceptable
            if cpo_agent.n_cp[ChargerType.lpc.value] != 0 and self.agent.charge_price_accept[ChargerType.lpc.value] >= cpo_agent.charging_price[ChargerType.lpc.value]:
                # Check if LPC chargers are available
                # if cpo_agent.n_cp[ChargerType.lpc.value] != 0:
                if cpo_agent.login_adhoc_cp(bet_agent=self.agent, cp_type=ChargerType.lpc.value):
                    return
                else:
                    # Estimate waiting time for LPC queue
                    if cpo_agent.waiting_time_approx_flag:
                        # TODO: needs to be changed for overnight cases!!!
                        waiting_time = cpo_agent.waiting_time_approx[ChargerType.lpc.value]  # assuming index 2 is lpc
                    else:
                        # full_break_time = (float(math.floor(len(cpo_agent.queue_spots_lpc) / cpo_agent.n_cp[ChargerType.lpc.value])) + 1.5) * cpo_agent.max_cp_blocking_time_approximation[ChargerType.lpc.value]  # +1.5 to account for the BET itself (+1) and the one currently charging (approx. +0.5)
                        waiting_time = (float(math.floor(len(cpo_agent.queue_spots_lpc) / cpo_agent.n_cp[ChargerType.lpc.value])) + 0.5) * cpo_agent.max_cp_blocking_time_approximation[ChargerType.lpc.value]

                    # if (full_break_time < (self.agent.waiting_duration_max[ChargerType.lpc.value] + cpo_agent.max_cp_blocking_time_approximation[ChargerType.lpc.value]) and self.agent.charge_price_accept[ChargingEvent.overnight.value] >= cpo_agent.charging_price[ChargingEvent.overnight.value]):
                    if (waiting_time < self.agent.waiting_duration_max[ChargerType.lpc.value] and self.agent.charge_price_accept[ChargerType.lpc.value] >= cpo_agent.charging_price[ChargerType.lpc.value]):
                        self.model._login_cpo_queue(
                            bet_agent=self.agent,
                            cpo_agent=cpo_agent,
                            charger_type=ChargerType.lpc
                        )
                        return
                
            # If no LPC chargers are available/acceptable, check for CCS chargers
            elif self.agent.charge_price_accept[ChargerType.ccs.value] >= cpo_agent.charging_price[ChargerType.ccs.value]:
                if cpo_agent.login_adhoc_cp(bet_agent=self.agent, cp_type=ChargerType.ccs.value):
                    return

                else:
                    # Estimate waiting time for CCS queue
                    if cpo_agent.waiting_time_approx_flag:
                        # TODO: needs to be changed for overnight cases!!!
                        waiting_time = cpo_agent.waiting_time_approx[ChargerType.ccs.value]
                    else:
                        # waiting_time = (float(math.floor(len(cpo_agent.queue_spots_ccs) / cpo_agent.n_cp[ChargerType.ccs.value])) + 1.5) * cpo_agent.max_cp_blocking_time_approximation[ChargerType.ccs.value]  # +1.5 to account for the BET itself (+1) and the one currently charging (approx. +0.5)
                        waiting_time = (float(math.floor(len(cpo_agent.queue_spots_ccs) / cpo_agent.n_cp[ChargerType.ccs.value])) + 0.5) * cpo_agent.max_cp_blocking_time_approximation[ChargerType.ccs.value]  # +0.5 to account for the BET currently charging (approx. +0.5)

                    # if (waiting_time < (self.agent.waiting_duration_max[ChargerType.ccs.value] + cpo_agent.max_cp_blocking_time_approximation[ChargerType.ccs.value]) and self.agent.charge_price_accept[ChargingEvent.overnight.value] >= cpo_agent.charging_price[ChargingEvent.overnight.value]):
                    if (waiting_time < self.agent.waiting_duration_max[ChargerType.ccs.value] and self.agent.charge_price_accept[ChargerType.ccs.value] >= cpo_agent.charging_price[ChargerType.ccs.value]):
                        self.model._login_cpo_queue(
                            bet_agent=self.agent,
                            cpo_agent=cpo_agent,
                            charger_type=ChargerType.ccs
                        )
                        return

            # If no acceptable charger type is available and the BET charging stop planning list has some more possibilities, the BET continues driving, otherwise, stay in the queue
            if cpo_agent.n_cp[ChargerType.lpc.value] != 0:
                cp_type = ChargerType.lpc
            elif cpo_agent.n_cp[ChargerType.ccs.value] != 0:
                cp_type = ChargerType.ccs
            else:
                cp_type = ChargerType.mcs
            self.agent.bet_behavior.plan_supervisor.continue_no_cp_available(cpo_agent, cp_type)
            return

        # --- HPC chargers allowed ---
        # If hpc overnight charging allowed, check for those chargers and their queues
        elif self.agent.allow_hpc_overnight_chargers_bet == True and cpo_agent.allow_hpc_overnight_chargers_cpo == True:
            self._select_cp_or_queue(
                cpo_agent, preferred_cp_type,
                [ChargerType.lpc.value, ChargerType.ccs.value, ChargerType.mcs.value],
            )


    def request_parking_lot_spot(self, parking_lot_id) -> None:
        """Request a free spot at the given standalone parking lot or CPO, or join the queue if all
        spots are occupied and the estimated waiting time is acceptable.

        Unlike behavior_model_planned_charger, bet_planning_farthest_reachable.py never estimates parking
        queueing risk when picking a stop (see request_cp's docstring above for the equivalent
        reasoning on the charging side), so that comparison still has to happen here rather than
        just trusting the plan."""
        parking_agent = None
        if self.model.parking_by_id is not None:
            parking_agent = self.model.parking_by_id.get(parking_lot_id)
            if parking_agent is None and self.model.cpo_by_id is not None:
                parking_agent = self.model.cpo_by_id.get(parking_lot_id)
        elif self.model.cpo_by_id is not None:
            parking_agent = self.model.cpo_by_id.get(parking_lot_id)

        if parking_agent is None:
            print(f"BET agent {self.agent.unique_id}: Requested parking lot ID {parking_lot_id} not found in model.")
            return

        # A free spot must also be reservation-free for the planned stay (parking_lot_logic).
        spot_idx = self.model._free_parking_spot_for(parking_lot_id, self.agent)
        if spot_idx is not None:
            self.model._login_parking_lot(parking_agent=parking_agent, bet_id=self.agent.unique_id, spot_idx=spot_idx)
            self.agent.activity_goal = BETActivityGoal.parking
            return

        if parking_agent.waiting_time_approx_flag:
            waiting_time = parking_agent.waiting_time_approx_parking
        else:
            # Estimate waiting time based on queue length and number of spots, using pausing_time_full
            # as the per-round blocking time approximation
            queue_length = len(parking_agent.queue_spots_parking)
            n_spots = parking_agent.n_parking_spots
            if n_spots == 0:
                waiting_time = float('inf')
            else:
                waiting_time = (math.floor(queue_length / n_spots) + 0.5) * self.agent.pausing_regulation.pausing_time_full

        if waiting_time < self.agent.waiting_duration_max_parking:
            self.model._login_parking_lot_queue(parking_agent=parking_agent, bet_agent=self.agent)
            self.agent.activity_goal = BETActivityGoal.parking
            return

        # Waiting time not acceptable: check if a better option exists in the planned list -- if
        # so, drive there; if not, wait in the parking queue anyway, since there is no alternative.
        self.agent.bet_behavior.plan_supervisor.continue_no_parking_available(parking_agent)