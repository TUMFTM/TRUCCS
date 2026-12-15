from collections import defaultdict

import numpy as np
import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.enums import BreakType
from agents.cpo_agent.scheduling_model.cpo_reservation_base import CPOReservationController


class ReservationControllerBasicTime(CPOReservationController):
    name = 'reservation_basic_time'

    def manage_reservation(self, reservation_message):
        """Process an incoming reservation message and return the appropriate response."""
        if isinstance(reservation_message, self.model.reservationrequestmessage):
            # duration_min_discretized = int(math.ceil(reservationrequestmessage.duration / self.split_duration))
            duration_min_discretized = [math.ceil(d / self.split_duration) for d in reservation_message.duration_min]

            alternative_charging_windows = self.check_availability(
                break_type=reservation_message.break_type,
                # type_of_stop=reservation_message.type_of_stop,
                time_start=reservation_message.time_start,
                charger_type=reservation_message.charger_type,
                duration_min_discretized=duration_min_discretized,
                energy_reserved=reservation_message.energy_reserved,
                # energy_max=reservation_message.energy_max,
                power_avg=reservation_message.power_avg,
                power_max=reservation_message.power_max,
                start_time_flexibility=reservation_message.start_time_flexibility,
                max_candidates=reservation_message.additional_info[0] if reservation_message.additional_info is not None else 6,
                max_blocks_per_cp=reservation_message.additional_info[1] if reservation_message.additional_info is not None else 10
            )

            # print(f"CPO {self.agent.unique_id}: Received reservation request from BET {reservation_message.sender} for requested start time {reservation_message.time_start} with flexibility {reservation_message.start_time_flexibility} sec and required duration {duration_min_discretized} min. Found alternatives: {alternative_charging_windows}.")
            if alternative_charging_windows is None:
                return None
            
            return [self.model.reservationresponsemessage(
                    sender=reservation_message.recipient,
                    recipient=reservation_message.sender,
                    confirmed=True,
                    type_of_stop=reservation_message.type_of_stop,
                    alternatives=alternative_charging_windows
                )]
        
        elif isinstance(reservation_message, self.model.reservationconfirmationmessage) and reservation_message.confirmed:
            cp_id = int(reservation_message.cp_id)
            requested_start_index = int(math.ceil((reservation_message.start_time - self.reservation_schedule[0]['time'][0]) / self.split_duration))
            duration_discretized = int(math.ceil(reservation_message.duration / self.split_duration))
            vehicle_id = int(reservation_message.sender)
            energy = float(reservation_message.energy_reserved)
            power_avg = float(reservation_message.power_avg)
            power_max = float(reservation_message.power_max)
            # print(reservation_message.start_time)

            return self.reserve(cp_id, requested_start_index, duration_discretized, vehicle_id, energy, power_avg, power_max)


        elif isinstance(reservation_message, self.model.reservationrejectionmessage) and not reservation_message.confirmed:
            return False
        
        elif isinstance(reservation_message, self.model.reservationcancellationmessage):
            cp_id = int(reservation_message.cp_id)
            requested_start_index = int(math.ceil((reservation_message.start_time - self.reservation_schedule[0]['time'][0]) / self.split_duration))
            duration_discretized = int(math.ceil(reservation_message.duration / self.split_duration))
            vehicle_id = int(reservation_message.sender)

            return self.cancel_reservation(cp_id, requested_start_index, duration_discretized, vehicle_id)
            
    

    def offer_power(self, cp_id, start_time_idx, duration_discretized, duration_s,
                    energy_reserved, power_avg, power_max):
        """(power_max, power_avg, energy) this CPO offers for one candidate window, or None to
        withdraw the window entirely.

        Time-based reservations book a charge point for an interval and model no site-power
        constraint at all, so the truck is quoted exactly what it asked for. That is the whole
        difference between this controller and ReservationControllerBasicPower, which overrides
        this to quote the site's real headroom instead -- see its docstring for what that buys and
        what it costs.
        """
        return float(power_max), float(power_avg), float(energy_reserved)

    def check_availability(self, break_type, time_start, charger_type, duration_min_discretized,
                       energy_reserved, power_avg, power_max, start_time_flexibility,
                       max_candidates=6, max_blocks_per_cp=3):
        """
        Check availability for start time flexibility strategy.
        Returns closest available time slots before and after requested_start_time.
        """

        requested_start_index = int(
            np.ceil((time_start - self.reservation_schedule[0]['time'][0]) / self.split_duration)
        )
        alternative_charging_windows = []

        # Allowed chargers at CPO
        cpo_possible_chargers = np.array([1, 1, 1], dtype=int)  # CCS, MCS, LPC
        if not self.agent.allow_hpc_overnight_chargers_cpo and break_type == BreakType.full_rest.value:
            cpo_possible_chargers[1] = 0
        if not self.agent.allow_lpc_onroute_charger_cpo and break_type in [BreakType.onroute_full_break.value, BreakType.onroute_split_first.value, BreakType.onroute_split_second.value]:
            cpo_possible_chargers[2] = 0

        cp_charger_types = self.reservation_schedule['charger_type'][:, 0]
        charger_type = np.asarray(charger_type) if isinstance(charger_type, list) else np.asarray([charger_type])
        valid_mask = cpo_possible_chargers[charger_type] == 1
        # Every per-charger-type list from the request has to be filtered by the same mask, because
        # the loop below indexes them by position in the *filtered* charger-type list. Dropping a
        # middle entry -- a [ccs, mcs, lpc] request for a full rest at a CPO that disallows MCS
        # overnight, giving mask [True, False, True] -- otherwise shifts everything after it, so the
        # LPC window is sized and quoted with MCS's power, energy and flexibility. Harmless while
        # both allow_*_cpo flags are True (the mask is then all-true and these equal the originals),
        # which is why only duration was filtered here and the rest went unnoticed.
        valid_charger_types = charger_type[valid_mask]
        valid_duration_min_discretized = np.asarray(duration_min_discretized)[valid_mask]
        valid_energy_reserved = np.asarray(energy_reserved)[valid_mask]
        valid_power_avg = np.asarray(power_avg)[valid_mask]
        valid_power_max = np.asarray(power_max)[valid_mask]
        valid_start_time_flexibility = np.asarray(start_time_flexibility)[valid_mask]

        # Group CP indices by charger type, skipping the ones this CPO keeps for ad-hoc charging.
        # reserve() refuses those (via is_available), so quoting them offers a window that cannot
        # be booked: the truck picks it, declines every alternative it was holding, gets False back
        # from the confirmation and ends up arriving unreserved -- a worse outcome than never
        # having been offered the window. Invisible while share_hpc/lpc_with_reservability are 1.0,
        # since the mask is then all-true.
        cp_indices_by_type = {t: np.where((cp_charger_types == t) & self.reservable_cp)[0]
                              for t in valid_charger_types}
        # if start_time_flexibility[0] == 0.0:
        #     # No negative time flexibility
        #     direction = 'after'

        for idx, t in enumerate(valid_charger_types):
            cp_indices = cp_indices_by_type[t]
            required_block_size = valid_duration_min_discretized[idx]

            for cp in cp_indices:
                reserved = self.reservation_schedule[cp]['reserved'][:self.n_split]
                if len(reserved) < required_block_size:
                    continue

                time_array = self.reservation_schedule[cp]['time'][:self.n_split]

                # Get free blocks AFTER ETA
                after_blocks = self.find_free_blocks(
                    reserved,
                    required_block_size,
                    time_array=time_array,
                    time_start=time_start,
                    time_start_flex=valid_start_time_flexibility[idx][1],
                    max_blocks=max_blocks_per_cp
                )

                if valid_start_time_flexibility[idx][0] != 0.0:
                    # Only possible, if negative time flexibility is possible
                    # Get free blocks BEFORE ETA
                    before_blocks = self.find_free_blocks(
                        reserved,
                        required_block_size,
                        time_array=time_array,
                        time_start=time_start,
                        time_start_flex=valid_start_time_flexibility[idx][0],
                        max_blocks=max_blocks_per_cp
                    )

                    # Combine both
                    candidate_indices = np.concatenate([after_blocks, before_blocks])
                else:
                    candidate_indices = after_blocks

                # print(f"CPO {self.agent.unique_id}: Checking CP {cp} with charger type {t} for requested start time {time_start} with flexibility {start_time_flexibility[idx]} and required duration {duration_min_discretized[idx] * self.split_duration}s: found candidate indices {candidate_indices}.")
                # print(f"CPO {self.agent.unique_id}: Checking CP {cp} with charger type {t} for requested start time {time_start} with flexibility {start_time_flexibility[idx]} and required duration {duration_min_discretized[idx] * self.split_duration}s: found candidate indices {candidate_indices}.")

                for abs_idx in candidate_indices:
                    # claculate the available duration of this alternative based on the start time independently of the required duration
                    # available_duration = float(time_array[abs_idx]) + required_blocks * self.split_duration - alt_start_time
                    max_blocks = self.get_max_block_length(reserved, abs_idx)
                    available_time_window = max_blocks * self.split_duration
                    alt_start_time = float(time_array[abs_idx])
                    alt_duration = required_block_size * self.split_duration

                    cp_id = int(self.reservation_schedule[cp]['cp_id'][0])
                    offer = self.offer_power(
                        cp_id=cp_id, start_time_idx=int(abs_idx),
                        duration_discretized=int(required_block_size), duration_s=float(alt_duration),
                        energy_reserved=float(valid_energy_reserved[idx]),
                        power_avg=float(valid_power_avg[idx]), power_max=float(valid_power_max[idx]))
                    if offer is None:
                        continue
                    offered_power_max, offered_power_avg, offered_energy = offer

                    alternative_charging_windows.append([
                        cp_id,
                        int(self.reservation_schedule[cp]['charger_type'][0]),
                        float(alt_start_time),
                        float(alt_duration),
                        float(available_time_window),
                        float(offered_energy),
                        # float(energy_max[idx]),
                        float(offered_power_avg),
                        float(offered_power_max)
                    ])
                
                # print(f"CPO {self.agent.unique_id}: Found {candidate_indices} candidate time slots for CP {cp} with charger type {t} for requested start time {time_start}: charging windows: {alternative_charging_windows[-len(candidate_indices):]}.")

        # print(f"CPO {self.agent.unique_id}: Found {len(alternative_charging_windows)} alternative charging windows for number of chargers {self.n_cp} for reservation request with requested start time {time_start} and flexibility {start_time_flexibility}. Alternatives: {alternative_charging_windows}.")
        # # Deduplicate by start time and charger_type (keep only the best alternative per charger type and start time, which is the one with the longest available time window)
        # seen = set()
        # unique_alternatives = []
        # for alt in alternative_charging_windows:
        #     key = (alt[2], alt[1])  # (start_time, charger_type)
        #     if key not in seen:
        #         seen.add(key)
        #         unique_alternatives.append(alt)
        # unique_alternatives = alternative_charging_windows
        # print(f"CPO {self.agent.unique_id}: Found {unique_alternatives} reservation alternatives for request at time {time_start} with flexibility {start_time_flexibility} and required duration {duration_min_discretized}.")
                
        # Calculate price for each alternative (per-alternative vectors)
        price_per_kwh_list, reservation_price_list = self.calculate_alternative_price(alternative_charging_windows)
        # Append corresponding per-alternative prices while keeping a plain Python list
        unique_alternatives = [alt + [float(p), float(r)] for alt, p, r in zip(alternative_charging_windows, price_per_kwh_list, reservation_price_list)]
        # print(f"CPO {self.agent.unique_id}: Calculated prices for reservation alternatives: {unique_alternatives}.")
        # Sort by actual start time delta to requested start time and duration and limit to max_candidates
        # Sort by end time (start time + required duration) and provide for all charger_types up to max_candidates (e.g. 9 per charger type if max_candidates is 9 and there are 3 charger types)

        alternatives_by_type = defaultdict(list)
        for alt in unique_alternatives:
            alternatives_by_type[alt[1]].append(alt)

        # Sorted and limited alternatives
        final_alternatives = []

        for charger_type, alternatives in alternatives_by_type.items():
            # Give n = max_candidates per charger type, sorted by end time (start_time + duration), closeness to requested start time, and price per kWh
            sorted_alts = sorted(
                alternatives,
                key=lambda alt: (
                    alt[2] + alt[3],            # end time
                    abs(alt[2] - time_start),   # closeness to requested start
                    alt[8]                      # price per kWh
                )
            )
            # Take up to max_candidates per charger type
            final_alternatives.extend(sorted_alts[:max_candidates])

        # Sort by end time (start_time + duration) and closeness to requested start time
        final_alternatives.sort(
            key=lambda alt: (
                alt[2] + alt[3],            # end time
                abs(alt[2] - time_start),   # closeness to requested start
                alt[8]                      # price per kWh
            )
        )

        return final_alternatives if final_alternatives else None



        # if unique_alternatives:
        #     unique_alternatives.sort(key=lambda alt: alt[2] + alt[3])

        #     # unique_alternatives.sort(key=lambda alt: abs(alt[2] - time_start))
        #     # return a plain Python list of alternatives (avoid forcing a NumPy array)
        #     return unique_alternatives[:max_candidates]

        # return None


    
    def calculate_alternative_price(self, unique_alternatives):
        """Return per-alternative charging price and reservation price lists for each proposed slot."""
        # Return per-alternative price lists for price per kWh and reservation price.
        if not unique_alternatives:
            return [], []

        chargers = [int(alt[1]) for alt in unique_alternatives]
        price_per_kwh = [self.agent.charging_price[c] if c in [0, 1, 2] else 0.0 for c in chargers]
        reservation_price = [self.agent.reservation_price[c] if c in [0, 1, 2] else 0.0 for c in chargers]
        return price_per_kwh, reservation_price
