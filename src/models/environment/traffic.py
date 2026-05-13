import ast
import csv
import math
# import yaml
# import json
import numpy as np
from scipy.stats import gaussian_kde


from utils import utils

def traffic_model(vehicle, params, road_network):
    """Apply ambient traffic adjustments to vehicle velocity and acceleration (stub)."""
    # TODO:
    # get traffic (and store it per edge in the space somehow?)
    # model adaptation of vehicle velocity, acceleration, ...
    pass

'''
def _select_distribution_for_time(model, time_of_day_rounded):
    """Return the delay-factor probability distribution matching the given rounded time of day."""
    # Fast path when the lookup dict is prepared by the model.
    lookup = getattr(model, "real_world_delay_lookup", None)
    if isinstance(lookup, dict) and lookup:
        if time_of_day_rounded in lookup:
            return lookup[time_of_day_rounded]
        closest_time = min(lookup.keys(), key=lambda t: abs(t - time_of_day_rounded))
        return lookup[closest_time]

    # Fallback path for direct array access.
    data = getattr(model, "real_world_delay_data", None)
    if data is None or len(data) == 0:
        return None

    times = np.array([int(row[0]) for row in data], dtype=np.int64)
    idx = int(np.argmin(np.abs(times - int(time_of_day_rounded))))
    return data[idx][1]


def _sample_delay_factor(distribution_entry):
    """Sample a scalar delay factor from the given probability distribution entry."""
    if distribution_entry is None:
        return 1.0

    # Format A: dict {delay_factor: probability}
    if isinstance(distribution_entry, dict):
        factors = np.array(list(distribution_entry.keys()), dtype=float)
        probabilities = np.array(list(distribution_entry.values()), dtype=float)

    # Format B: tuple/list of (factors, probabilities)
    elif (
        isinstance(distribution_entry, (list, tuple, np.ndarray))
        and len(distribution_entry) == 2
        and isinstance(distribution_entry[0], (list, tuple, np.ndarray))
        and isinstance(distribution_entry[1], (list, tuple, np.ndarray))
    ):
        factors = np.array(distribution_entry[0], dtype=float)
        probabilities = np.array(distribution_entry[1], dtype=float)

    # Format C: 2D list/array of [delay_factor, probability] rows
    elif isinstance(distribution_entry, (list, tuple, np.ndarray)):
        arr = np.array(distribution_entry, dtype=object)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            factors = arr[:, 0].astype(float)
            probabilities = arr[:, 1].astype(float)
        else:
            # Format D: only factors provided -> sample uniformly
            factors = arr.astype(float)
            probabilities = np.ones_like(factors, dtype=float)
    else:
        return 1.0

    total_probability = float(np.sum(probabilities))
    if total_probability <= 0.0:
        return 1.0
    probabilities = probabilities / total_probability
    return float(np.random.choice(factors, p=probabilities))
'''


class DelayModel:
    """Class to encapsulate delay modeling logic and data."""
    def __init__(self, model_config):
        self.real_world_delay_data_path = getattr(model_config, "real_world_delay_data_path", None)
        self.distance_intervals = None   # shape (n, 2): [[min, max], ...]
        self.delay_distributions = None  # list of gaussian_kde, one per interval
        if self.real_world_delay_data_path:
            self._load_delay_distributions()

    def _load_delay_distributions(self):
        """Read traffic_delay_factors.csv and build a KDE per distance interval."""
        intervals, distributions = [], []
        with open(self.real_world_delay_data_path, newline='') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                # row[2:] are the list elements split by commas inside the brackets
                factors = ast.literal_eval(','.join(row[2:]))
                intervals.append((float(row[0]), float(row[1])))
                distributions.append(gaussian_kde(np.array(factors, dtype=float)))
        self.distance_intervals = np.array(intervals, dtype=float)
        self.delay_distributions = distributions


    def get_delay_factor(self, vehicle):
        """Return a delay factor sampled from the real-world delay distribution."""
        # Delay factor is assigned once per tour leg and reused for all steps within it.
        if vehicle.delay_factor is not None:
            return vehicle.delay_factor

        if vehicle.distance_to_destination == -1:
            return None
        if self.distance_intervals is None:
            return None

        # Find which distance interval the tour length falls into.
        vehicle_route_length_km = (vehicle.distance_before_entry + vehicle.traveled_distance + vehicle.distance_to_destination + vehicle.distance_after_exit) / 1000
        mask = (
            (self.distance_intervals[:, 0] <= vehicle_route_length_km / 1000) &
            (self.distance_intervals[:, 1] >  vehicle_route_length_km / 1000)
        )
        indices = np.where(mask)[0]
        if len(indices) == 0:
            # If distance exceeds all intervals, use the highest interval's distribution.
            if vehicle_route_length_km / 1000 > self.distance_intervals[-1, 1]:
                indices = np.array([len(self.distance_intervals) - 1])
            else:
                return None

        # Sample one value from the KDE fitted to that interval's observed delay factors.
        kde = self.delay_distributions[indices[0]]
        return float(kde.resample(1)[0, 0])