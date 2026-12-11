import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from agents.cpo_agent.scheduling_model.cpo_reservation_controller_time import ReservationControllerBasicTime


class ReservationControllerBasicPower(ReservationControllerBasicTime):
    """Reservations that promise power, not just a charge point for an interval.

    ReservationControllerBasicTime books the charge point and quotes back whatever power the truck
    asked for, which is its nameplate rating. On an oversubscribed site -- 114 of the 420 stations
    in the current infrastructure have more installed nameplate than site power -- that figure is
    unreachable: a 4x400 kW CCS station behind a 315.79 kW grid connection gives two simultaneous
    trucks about 147 kW each. A truck sizing its stop against 400 kW books a window far too short
    for the charge it needs, leaves at the SOC the window really delivered rather than the one it
    planned for, and can strand on a leg it believed it could reach.

    Here the quoted power is the site's own headroom over the window instead, so the window the
    truck books is one the CPO can actually serve. Two consequences worth being explicit about:

    - The promise is only as good as its enforcement, so the CSMS honours it as a floor during
      operation (see CSMSSimple), serving reserved trucks before ad-hoc ones and
      sharing only the surplus. `guarantees_power` is what tells it to; under the time-based
      controller the schedule's power column is the echoed request rather than a promise, and
      treating that as a floor would be wrong.
    - Capacity is booked against each reservation's expected *average* draw, not its guaranteed
      peak, because charging tapers and booking peaks would reserve headroom nobody draws. The
      trade is that simultaneous peaks can oversubscribe the site, which the CSMS resolves by
      scaling guarantees down proportionally.
    """

    name = 'reservation_basic_power'
    guarantees_power = True

    def offer_power(self, cp_id, start_time_idx, duration_discretized, duration_s,
                    energy_reserved, power_avg, power_max):
        """Quote the site's real headroom for this window, or None when there is none left.

        A window can be withdrawn here even though its charge point is free: the point is idle but
        the site's power is already promised to reservations overlapping it. Offering it anyway
        would be the same lie in a different place.
        """
        guaranteed_power = self.available_power(
            cp_id, start_time_idx, duration_discretized, requested_power_max=power_max)
        if guaranteed_power <= 0.0:
            return None
        # Average draw and energy follow the guarantee: neither can exceed what the window can
        # deliver, and committed_power_avg books capacity from the average.
        offered_power_avg = min(power_avg, guaranteed_power)
        offered_energy = min(energy_reserved, guaranteed_power * duration_s / 3600.0)
        return guaranteed_power, offered_power_avg, offered_energy
