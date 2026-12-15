"""Strict checks on configuration values that would otherwise fail late, or silently.

Kept free of any model import so it can be exercised without building a simulation.
"""


def _validate_yield_timer(config) -> None:
    """reservation_yield_timer bounds how long a BET waits for the quotes of batch-scheduling CPOs.

    It has to be positive. That it covers a collection window when the selected CPO controller
    schedules in batches is checked with the modules, in
    utils.module_selection.validate_batch_scheduling_timer.
    """
    timer = config.get('reservation_yield_timer', 10.0)
    if isinstance(timer, bool) or not isinstance(timer, (int, float)) or not timer > 0.0:
        raise ValueError(f"reservation_yield_timer must be a positive number [min], got {timer!r}.")


def validate_reservation_config(config) -> None:
    """Validate the reservation block of the configuration.

    Only checked when a reservation system is actually in use, so a batch file that varies
    bet_booking_logic over one base config does not trip on its 'no_reservation' rows.
    """
    if config.get('bet_booking_logic', 'no_reservation') == 'no_reservation':
        return
    _validate_yield_timer(config)
