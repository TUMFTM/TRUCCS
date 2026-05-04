import math
# import yaml
# import json
import numpy as np
# import pandas as pd


from utils import utils

def traffic_model(vehicle, params, road_network):
    """Apply ambient traffic adjustments to vehicle velocity and acceleration (stub)."""
    # TODO:
    # get traffic (and store it per edge in the space somehow?)
    # model adaptation of vehicle velocity, acceleration, ...
    pass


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


def real_world_delay_model(model, vehicle):
    """Return a real-world delay factor sampled from the time-of-day delay distribution."""
    # Get delay factor from a NumPy delay table where each row is:
    # [time, delay_factor_probability_distribution]
    time_of_day = vehicle.time_of_day
    model_step_size = model.time_step
    #getattr(model, "time_step", getattr(model, "stepsize", 1))
    time_of_day_rounded = int(utils.round_time_to_step(time_of_day, model_step_size))

    delay_distribution = _select_distribution_for_time(model, time_of_day_rounded)
    delay_factor = _sample_delay_factor(delay_distribution)

    return delay_factor