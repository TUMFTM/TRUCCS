"""Regulation pause a stay must last to earn a given HOS break.

Used by the behaviour model when it audits the break credited at departure.
"""
from utils.enums import BreakType


def break_pause_s(break_type, regulation) -> float:
    """Regulation pause [s] a stay must last to earn `break_type`."""
    if break_type == BreakType.full_rest:
        return regulation.rest_time_full
    if break_type == BreakType.onroute_full_break:
        return regulation.pausing_time_full
    if break_type == BreakType.onroute_split_second:
        return regulation.pausing_time_split_second
    if break_type == BreakType.onroute_split_first:
        return regulation.pausing_time_split_first
    return 0.0
