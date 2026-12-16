"""Plots of one simulation run: fleet activity, tour profiles of trucks, profiles of charging sites."""
import os
import sys
import re
import glob

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.enums import BETActivity
# plot_style selects the matplotlib backend, so it is imported before pyplot
from postprocessing.plot_style import (
    TIMES_FONT_FAMILIES,
    TUM_ORANGE,
)
from postprocessing.postprocessing_utils import (
    convert_json_columns,
    get_simulation_start_time,
    prepare_model_log_dataframe,
)
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator


# ── Fleet activity over time ──────────────────────────────────────────────────

def plot_bet_activity(params, params_analysis):
    """bet_activity_plot: trucks of the log-day cohort per activity over time (model_log), optionally
    overlaid with all trucks active on the log day (activity_plot_overlay_day_activity)."""
    print("Loading model log…")
    model_state = convert_json_columns(prepare_model_log_dataframe(
        params_analysis, columns_to_read_model=["Step", "bet_activity"]))
    overlay_state = None
    if params_analysis.get("activity_plot_overlay_day_activity", False):
        print("Loading day activity log for overlay…")
        overlay_state = prepare_model_log_dataframe(
            params_analysis, columns_to_read_model=["Step", "bet_activity_all"], log_key="day_activity_log")
        if overlay_state is None:
            raise FileNotFoundError(
                "activity_plot_overlay_day_activity is true, but no day_activity_log file was found "
                f"({params_analysis.get('day_activity_log')}) - was enable_day_activity_logging on?")
        overlay_state = convert_json_columns(overlay_state)
    bet_activity_plot(model_state, params, params_analysis, overlay_state=overlay_state)


def plot_day_activity(params, params_analysis):
    """day_activity_plot: all trucks active on the log day per activity over time (day_activity_log)."""
    print("Loading day activity log…")
    day_activity_state = convert_json_columns(prepare_model_log_dataframe(
        params_analysis, columns_to_read_model=["Step", "bet_activity_all"], log_key="day_activity_log"))
    bet_activity_plot(
        day_activity_state, params, params_analysis,
        activity_col="bet_activity_all", output_name="day_activity_plot",
        title="Number of BET agents per activity over time (log day, all agents)")


def bet_activity_plot(model_state, params, params_analysis, activity_col="bet_activity",
                       output_name="bet_activity_plot_reservation",
                       title="Number of BET agents per activity over time",
                       overlay_state=None, overlay_col="bet_activity_all"):
    """
    Plots the number of agents per activity over time.
    Each entry in model_state[activity_col] is a list with the count of agents in each BETActivity.
    If all colors are used, line styles are cycled.

    overlay_state (e.g. the day_activity_log) is drawn on top with the same activities/groups,
    the same colors (or an entry's overlay_color) and linestyle activity_plot_overlay_linestyle.
    The overlay gets one legend entry (activity_plot_overlay_label, black line in that linestyle),
    or with activity_plot_overlay_single_legend_entry: false one per activity
    (label + activity_plot_overlay_label_suffix).
    """
    dt = params['dt']
    start_time = get_simulation_start_time(params)

    def _to_time(state):
        return [start_time + pd.Timedelta(seconds=dt * step) for step in state["Step"]]

    # Figure size in mm (e.g. 90 mm = one column of an Elsevier double-column paper);
    # constrained layout keeps the outside legend, labels and day row inside that size.
    size_mm = params_analysis.get("activity_plot_figure_size_mm") or [355, 178]
    if not (isinstance(size_mm, (list, tuple)) and len(size_mm) == 2):
        raise ValueError(f"activity_plot_figure_size_mm must be [width, height] in mm, got {size_mm}")
    fig = plt.figure(figsize=(size_mm[0] / 25.4, size_mm[1] / 25.4), layout="constrained")
    # All counts are divided by this before plotting (e.g. 1000 -> y-axis in thousands).
    y_divisor = float(params_analysis.get("activity_plot_y_divisor", 1) or 1)
    # Line widths in pt; omitted / ~ = matplotlib default.
    width_keys = {"main", "overlay", "grid", "axes"}
    line_widths = params_analysis.get("activity_plot_line_widths") or {}
    if not isinstance(line_widths, dict):
        raise ValueError(f"activity_plot_line_widths must be a mapping, got {type(line_widths).__name__}")
    bad_keys = set(line_widths) - width_keys
    if bad_keys:
        raise ValueError(f"activity_plot_line_widths: unknown keys {sorted(bad_keys)}, "
                         f"allowed: {', '.join(sorted(width_keys))}")
    for label, color, style, series, _ in _activity_plot_lines(
            np.array(model_state[activity_col].tolist()), params_analysis):
        # zorder 3 keeps the main lines above the overlay (zorder 2) although drawn first.
        plt.plot(_to_time(model_state), series / y_divisor, label=label, color=color, linestyle=style, zorder=3,
                 linewidth=line_widths.get("main"))

    if overlay_state is not None:
        overlay_style = params_analysis.get("activity_plot_overlay_linestyle", "--")
        suffix = params_analysis.get("activity_plot_overlay_label_suffix", " (log day, all agents)") or ""
        single_entry = params_analysis.get("activity_plot_overlay_single_legend_entry", True)
        if not isinstance(single_entry, bool):
            raise ValueError(f"activity_plot_overlay_single_legend_entry must be true or false, got {single_entry!r}")
        for label, color, _, series, overlay_color in _activity_plot_lines(
                np.array(overlay_state[overlay_col].tolist()), params_analysis):
            # overlay_color from the yaml entry, otherwise the color of the main line
            light = overlay_color if overlay_color is not None else color
            plt.plot(_to_time(overlay_state), series / y_divisor, color=light,
                     label="_nolegend_" if single_entry else f"{label}{suffix}",
                     linestyle=overlay_style, zorder=2, linewidth=line_widths.get("overlay"))
        if single_entry:
            # one neutral legend entry for the whole overlay instead of one per activity
            plt.plot([], [], color="black", linestyle=overlay_style, linewidth=line_widths.get("overlay"),
                     label=params_analysis.get("activity_plot_overlay_label") or "All agents of the log day")

    # Font sizes in pt; omitted / ~ = matplotlib default.
    font_size_keys = {"title", "axis_label", "ticks", "legend", "legend_title", "day_row"}
    font_sizes = params_analysis.get("activity_plot_font_sizes") or {}
    if not isinstance(font_sizes, dict):
        raise ValueError(f"activity_plot_font_sizes must be a mapping, got {type(font_sizes).__name__}")
    bad_keys = set(font_sizes) - font_size_keys
    if bad_keys:
        raise ValueError(f"activity_plot_font_sizes: unknown keys {sorted(bad_keys)}, "
                         f"allowed: {', '.join(sorted(font_size_keys))}")

    # Title: empty / ~ = no title (e.g. for a paper figure with a caption). As suptitle it sits
    # above an outside-top legend instead of between legend and axes.
    plot_title = params_analysis.get("activity_plot_title", title)
    if plot_title:
        fig.suptitle(plot_title, fontsize=font_sizes.get("title"))
    plt.xlabel(params_analysis.get("activity_plot_x_label", "Time"), fontsize=font_sizes.get("axis_label"))
    plt.ylabel(params_analysis.get("activity_plot_y_label", "Number of BET agents"),
               fontsize=font_sizes.get("axis_label"))
    # y-axis in the plotted unit (agent counts / activity_plot_y_divisor)
    y_limits = params_analysis.get("activity_plot_y_limits")
    if y_limits is not None:
        if not (isinstance(y_limits, (list, tuple)) and len(y_limits) == 2
                and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in y_limits)
                and (None in y_limits or y_limits[0] < y_limits[1])):
            raise ValueError(f"activity_plot_y_limits must be [lower, upper] with lower < upper "
                             f"(either may be ~ = automatic), got {y_limits}")
        plt.ylim(bottom=y_limits[0], top=y_limits[1])
    y_tick_step = params_analysis.get("activity_plot_y_tick_step")
    if y_tick_step is not None:
        if isinstance(y_tick_step, bool) or not isinstance(y_tick_step, (int, float)) or y_tick_step <= 0:
            raise ValueError(f"activity_plot_y_tick_step must be a positive number (or ~ = automatic), got {y_tick_step!r}")
        plt.gca().yaxis.set_major_locator(MultipleLocator(float(y_tick_step)))
    if line_widths.get("grid") is not None:
        plt.grid(True, linewidth=line_widths["grid"])
    else:
        plt.grid(True)
    if line_widths.get("axes") is not None:
        ax_main = plt.gca()
        for spine in ax_main.spines.values():
            spine.set_linewidth(line_widths["axes"])
        ax_main.tick_params(axis="both", width=line_widths["axes"])
    # Legend outside the axes: 'top' (above the plot, activity_plot_legend_columns columns) or 'right'.
    legend_location = params_analysis.get("activity_plot_legend_location", "right")
    outside_loc = {"top": "outside upper center", "right": "outside right upper"}
    if legend_location not in outside_loc:
        raise ValueError(f"activity_plot_legend_location must be one of {list(outside_loc)}, got {legend_location!r}")
    legend_title = params_analysis.get("activity_plot_legend_title", "Activity") or None
    legend = fig.legend(loc=outside_loc[legend_location], title=legend_title, fontsize=font_sizes.get("legend"),
                        ncols=int(params_analysis.get("activity_plot_legend_columns", 1)),
                        frameon=bool(params_analysis.get("activity_plot_legend_frame", True)))
    if font_sizes.get("legend_title") is not None and legend_title:
        legend.get_title().set_fontsize(font_sizes["legend_title"])
    if font_sizes.get("ticks") is not None:
        plt.gca().tick_params(axis="both", labelsize=font_sizes["ticks"])
    # Matplotlib draws dates in rcParams['timezone'] (UTC) unless told otherwise, which would
    # shift the tz-aware simulation clock by the local UTC offset (2h for Europe/Berlin in June).
    tz = start_time.tz
    # Tick format: strftime codes plus {day} = simulation day (day of start_time_simulation = 1).
    tick_format = params_analysis.get("activity_plot_x_tick_format", "%Y-%m-%d %H:%M")
    start_date = start_time.date()

    def _format_tick(x, _pos):
        t = mdates.num2date(x, tz=tz)
        return t.strftime(tick_format.replace("{day}", str((t.date() - start_date).days + 1)))

    ax = plt.gca()
    ax.xaxis.set_major_formatter(FuncFormatter(_format_tick))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(tz=tz))

    # Optional second row: one "Day N" label per day, centered under the part of that day that
    # holds data. Tick labels stay horizontal then.
    day_row_format = params_analysis.get("activity_plot_x_day_row")
    if day_row_format:
        plt.xticks(rotation=0)
        x_min, x_max = ax.dataLim.intervalx
        t_min, t_max = mdates.num2date(x_min, tz=tz), mdates.num2date(x_max, tz=tz)
        day_start = pd.Timestamp(t_min).normalize()
        tick_labels = ax.xaxis.get_ticklabels()
        tick_size = tick_labels[0].get_fontsize() if tick_labels else plt.rcParams["font.size"]
        day_size = font_sizes.get("day_row") or tick_size
        # Below tick mark + pad + one tick-label line, so the row follows the tick font size.
        major = ax.xaxis.get_major_ticks()[0] if ax.xaxis.get_major_ticks() else None
        tick_extent = (major.get_tick_padding() + major.get_pad()) if major else 7.0
        row_offset = tick_extent + 1.2 * tick_size + 2
        while day_start <= pd.Timestamp(t_max):
            day_end = day_start + pd.Timedelta(days=1)
            seg_start = mdates.date2num(max(day_start, pd.Timestamp(t_min)))
            seg_end = mdates.date2num(min(day_end, pd.Timestamp(t_max)))
            day = (day_start.date() - start_date).days + 1
            if seg_end > seg_start:  # data ending exactly at midnight leaves an empty next day
                ax.annotate(day_row_format.replace("{day}", str(day)), xy=((seg_start + seg_end) / 2, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(0, -row_offset),
                            textcoords="offset points", ha="center", va="top", fontsize=day_size,
                            annotation_clip=False)
            day_start = day_end
        # Axis label pad is measured from the tick labels: leave room for the day row.
        ax.xaxis.labelpad = 1.2 * day_size + 6
    else:
        plt.xticks(rotation=45)
    # Export: one file per format; the figure keeps exactly activity_plot_figure_size_mm
    # (no bbox_inches='tight', which would change the width).
    export_formats = params_analysis.get("activity_plot_export_formats") or ["png"]
    output_name = params_analysis.get("activity_plot_output_name") or output_name
    for fmt in export_formats:
        out_path = os.path.join(params_analysis['output_folder'], f"{output_name}.{fmt}")
        fig.savefig(out_path, format=fmt, dpi=int(params_analysis.get("activity_plot_png_dpi", 1200)))
        print(f"Saved {out_path}")
    plt.show()
    return


def _activity_plot_lines(activity_counts_matrix, params_analysis):
    """Lines (label, color, linestyle, series) for the activity plot, from the
    activity_plot_activities / activity_plot_combine / activity_plot_activity_groups keys.
    activity_counts_matrix has shape (n_steps, n_activities)."""
    activity_names = [activity.name for activity in sorted(BETActivity, key=lambda x: x.value)]

    # Get color cycle and define line styles
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    line_styles = ['-', '--', '-.', ':']
    n_colors = len(color_cycle)
    n_styles = len(line_styles)

    def _color_and_label(spec, key, block, allowed_keys):
        """Split a yaml entry (plain color / None, or mapping) into (color, label, mapping)."""
        if not isinstance(spec, dict):
            return spec, None, {}
        bad_keys = set(spec) - allowed_keys
        if bad_keys:
            raise ValueError(
                f"{block}.{key}: unknown keys {sorted(bad_keys)}, allowed: {', '.join(sorted(allowed_keys))}"
            )
        return spec.get("color"), spec.get("label"), spec

    def _check_activity_names(names, where):
        unknown = [name for name in names if name not in activity_names]
        if unknown:
            raise ValueError(f"{where}: unknown activities {unknown}. Valid names: {activity_names}")

    # Each line to draw: (label, color, linestyle, series)
    lines = []
    if params_analysis.get("activity_plot_combine", False):
        # activity_plot_activity_groups: {group_name: {activities: [...], color: ..., label: ...}};
        # the group's line is the sum of its activities' counts.
        groups = params_analysis.get("activity_plot_activity_groups") or {}
        if not isinstance(groups, dict) or not groups:
            raise ValueError("activity_plot_combine is true, but activity_plot_activity_groups is empty or not a mapping")
        seen = {}
        for g_idx, (group_name, spec) in enumerate(groups.items()):
            if not isinstance(spec, dict):
                raise ValueError(f"activity_plot_activity_groups.{group_name} must be a mapping with an 'activities' list")
            color, label, spec = _color_and_label(spec, group_name, "activity_plot_activity_groups",
                                                  {"activities", "color", "label", "overlay_color"})
            members = spec.get("activities") or []
            if not isinstance(members, list) or not members:
                raise ValueError(f"activity_plot_activity_groups.{group_name}: 'activities' must be a non-empty list")
            _check_activity_names(members, f"activity_plot_activity_groups.{group_name}")
            for name in members:
                if name in seen:
                    raise ValueError(
                        f"activity_plot_activity_groups: '{name}' is in both '{seen[name]}' and '{group_name}'"
                    )
                seen[name] = group_name
            series = activity_counts_matrix[:, [activity_names.index(n) for n in members]].sum(axis=1)
            style = '-' if color is not None else line_styles[(g_idx // n_colors) % n_styles]
            lines.append((label if label is not None else group_name,
                          color if color is not None else color_cycle[g_idx % n_colors], style, series,
                          spec.get("overlay_color")))
    else:
        # Optional selection {activity_name: color or {color, label}} from postprocessing_parameters.yaml;
        # empty/omitted = all activities. Default color/style stays tied to the activity's index so
        # an activity looks the same whether or not others are filtered out.
        selection = params_analysis.get("activity_plot_activities") or {}
        if not isinstance(selection, dict):
            raise ValueError(
                f"activity_plot_activities must be a mapping activity_name -> color, got {type(selection).__name__}"
            )
        _check_activity_names(selection, "activity_plot_activities")
        for activity_name, spec in (selection.items() if selection else [(name, None) for name in activity_names]):
            color, label, spec = _color_and_label(spec, activity_name, "activity_plot_activities",
                                                  {"color", "label", "overlay_color"})
            idx = activity_names.index(activity_name)
            style = '-' if color is not None else line_styles[(idx // n_colors) % n_styles]
            lines.append((label if label is not None else activity_name,
                          color if color is not None else color_cycle[idx % n_colors], style,
                          activity_counts_matrix[:, idx], spec.get("overlay_color")))

    return lines


# ── Tour profiles of single trucks ────────────────────────────────────────────

_TOUR_DRIVING = {BETActivity.driving.value, BETActivity.driving_to_station.value, BETActivity.driving_from_station.value}


_TOUR_CHARGING = {BETActivity.charging.value, BETActivity.charging_overnight.value,
                  BETActivity.prepare_charging.value, BETActivity.prepare_charging_overnight.value}


# Pausing that earns HOS break credit: the truck rests or is parked for its break / overnight rest.
_TOUR_BREAK = {BETActivity.parking.value, BETActivity.resting_after_charging.value,
               BETActivity.overnight_resting_after_charging.value, BETActivity.parking_after_charging.value,
               BETActivity.overnight_parking_after_charging.value}


_TOUR_QUEUEING = {BETActivity.queueing.value, BETActivity.queueing_overnight.value, BETActivity.queueing_for_parking.value}


_TOUR_OUTSIDE = {BETActivity.waiting_for_start.value, BETActivity.arrived_destination.value, BETActivity.stuck.value}


def _load_tour_series(run_folder, agent_ids=None, columns=None):
    """Per-step series of the given trucks (None = all) from a run's bet_state_log chunk files.
    Chunk files are read one by one (a run holds tens of them) and filtered to the requested
    AgentIDs on the way, so even a 25 % run stays cheap."""
    files = glob.glob(os.path.join(run_folder, 'bet_state_log*.parquet'))
    if not files:
        raise FileNotFoundError(f"no bet_state_log*.parquet in {run_folder}")

    def _chunk_index(path):
        m = re.findall(r'_(\d+)\.parquet$', path)
        return int(m[0]) if m else 0

    columns = columns or ['activity', 'velocity', 'charging_power', 'time_driving',
                          'total_day_driving_time', 'soc', 'traveled_distance']
    parts = []
    for path in sorted(files, key=_chunk_index):
        chunk = pd.read_parquet(path, columns=['Step', 'AgentID'] + columns)
        if 'Step' not in chunk.columns:
            chunk = chunk.reset_index()
        parts.append(chunk if agent_ids is None else chunk[chunk['AgentID'].isin(agent_ids)])
    return pd.concat(parts, ignore_index=True).sort_values(['AgentID', 'Step'])


def _tour_phases(activity):
    """Phase per step: 'driving', 'charging' (incl. plugging in), 'queueing', 'break' (pausing that
    earns HOS break credit) or 'none' for the remaining stop activities (plugging out, arrival
    handling, idling), which get no band."""
    phase = np.full(len(activity), 'none', dtype=object)
    phase[np.isin(activity, list(_TOUR_DRIVING))] = 'driving'
    phase[np.isin(activity, list(_TOUR_CHARGING))] = 'charging'
    phase[np.isin(activity, list(_TOUR_QUEUEING))] = 'queueing'
    phase[np.isin(activity, list(_TOUR_BREAK))] = 'break'
    return phase


def _auto_select_tour_agents(run_folder, n):
    """n representative trucks of a run: arrived trucks whose tour contains charging, queueing
    and a credited break, taken at evenly spaced quantiles of the tour length (n=3 -> 25 / 50 /
    75 %), so short, medium and long tours are covered. Deterministic for a given run."""
    df = _load_tour_series(run_folder, columns=['activity', 'traveled_distance'])
    grouped = df.groupby('AgentID')
    seen = grouped['activity'].agg(lambda s: frozenset(s.unique()))
    length = grouped['traveled_distance'].max()
    wanted = [_TOUR_CHARGING, _TOUR_QUEUEING, _TOUR_BREAK]
    ok = seen.apply(lambda acts: BETActivity.arrived_destination.value in acts
                    and BETActivity.stuck.value not in acts and all(acts & group for group in wanted))
    candidates = length[ok].sort_values()
    if candidates.empty:
        raise ValueError(f"tour_profiles_agent_ids: auto found no arrived truck with charging, queueing "
                         f"and a break in {run_folder} - set the AgentIDs by hand")
    picks = [int(candidates.index[int(round(q * (len(candidates) - 1)))])
             for q in (np.arange(1, n + 1) / (n + 1))]
    print(f"plot_bet_tour_profiles: auto-selected trucks {picks} of {len(candidates)} candidates "
          f"(tour lengths {[round(candidates[p] / 1000) for p in picks]} km) - "
          f"put them into tour_profiles_agent_ids to keep them")
    return picks


# KPI -> (y-axis it is drawn on, source column, factor to the plotted unit, legend label, linestyle)
_TOUR_KPIS = {
    'soc':                ('soc', 'soc', 100.0, 'State of charge', '-'),
    'charging_power':     ('power', 'charging_power', 1e-3, 'Charging power', '-'),
    'velocity':           ('velocity', 'velocity', 3.6, 'Velocity', '-'),
    'time_driving':       ('clock', 'time_driving', 1 / 3600.0, 'Driving time since last break', '--'),
    'total_time_driving': ('clock', 'total_day_driving_time', 1 / 3600.0, 'Daily driving time', ':'),
    'elevation':          ('elevation', 'elevation', 1.0, 'Elevation', '-'),   # column added from the route
    'distance':           ('distance', 'traveled_distance', 1e-3, 'Distance traveled', '-'),
}


# y-axis -> (label, color, fixed upper limit or None = from the data)
_TOUR_AXES = {
    'soc':      ('State of charge in %', '#0065BD', 100.0),
    'power':    ('Charging power in kW', '#0065BD', None),
    'velocity': ('Velocity in km/h', TUM_ORANGE, 100.0),
    'clock':    ('Driving time in h', '#333333', 10.0),
    'elevation': ('Elevation in m', '#8F6B3D', None),
    'distance': ('Distance traveled in km', '#69085A', None),
}


# line colors on the merged axis (tour_profiles_shared_axis_kpis), where the axis color cannot tell them apart
_TOUR_SHARED_COLORS = {'soc': '#0065BD', 'charging_power': '#A2AD00', 'velocity': TUM_ORANGE,
                       'time_driving': '#333333', 'total_time_driving': '#333333', 'elevation': '#8F6B3D',
                       'distance': '#69085A'}


# short quantity names for the merged axis' label, one line each
_TOUR_SHARED_NAMES = {'soc': 'State of charge', 'power': 'Power', 'velocity': 'Velocity', 'clock': 'Driving time',
                      'elevation': 'Elevation', 'distance': 'Distance'}


# phase -> (band color over time, marker color over distance, legend label)
_TOUR_BANDS = {'driving': ('#D9D9D9', '#808080', 'Driving'), 'charging': ('#C4DCF2', '#0065BD', 'Charging'),
               'queueing': ('#F3C6C6', '#C4071B', 'Queueing'),
               'break': ('#FBE2CC', '#E37222', 'Break (with break credit)')}


def _load_tour_elevation_profiles(run_folder, agent_ids):
    """Elevation profile (distance in m, elevation in m) of each truck's route, from the
    route_segments the run stored in its bet_property_log."""
    import pyarrow.dataset as pads
    import json

    path = os.path.join(run_folder, 'bet_property_log.parquet')
    if not os.path.exists(path):
        raise FileNotFoundError(f"elevation needs {path}")
    dataset = pads.dataset(path)
    if 'route_segments' not in dataset.schema.names:
        raise ValueError(f"elevation: {path} has no route_segments column - drop 'elevation' from tour_profiles_kpis")
    table = dataset.to_table(columns=['AgentID', 'route_segments'],
                             filter=pads.field('AgentID').isin(agent_ids))
    profiles = {}
    for agent_id, segments in zip(table.column('AgentID').to_pylist(), table.column('route_segments').to_pylist()):
        if isinstance(segments, str):
            segments = json.loads(segments)
        # segment: [idx, id, t_start, t_end, dist_start, dist_end, elevation_start, elevation_end, ...]
        distance = [float(seg[4]) for seg in segments] + [float(segments[-1][5])]
        elevation = [float(seg[6]) for seg in segments] + [float(segments[-1][7])]
        profiles[int(agent_id)] = (np.array(distance), np.array(elevation))
    return profiles


def _profile_x_limits(x_limits, key, time_axis, x_lo, x_hi):
    """Apply an optional [start, end] to the automatic x range (x_lo, x_hi); either may be ~
    (= automatic). Over time: clock time 'HH:MM' or hours as a number on the first day's axis
    (25.5 = 01:30 the next day); a clock time earlier than the start means the following day.
    Otherwise (distance): km."""
    if x_limits is None:
        return x_lo, x_hi
    if not (isinstance(x_limits, (list, tuple)) and len(x_limits) == 2):
        raise ValueError(f"{key} must be [start, end], got {x_limits}")

    def _limit(value):
        if value is None:
            return None
        if isinstance(value, str):
            if not time_axis:
                raise ValueError(f"{key}: {value!r} is a clock time, but the x-axis is the distance")
            try:
                hh, mm = value.split(':')
                return int(hh) + int(mm) / 60.0
            except ValueError:
                raise ValueError(f"{key}: {value!r} is not a clock time 'HH:MM'") from None
        return float(value)

    given_lo, given_hi = _limit(x_limits[0]), _limit(x_limits[1])
    if given_lo is not None:
        if isinstance(x_limits[0], str) and given_lo + 24.0 <= x_lo + 0.25:
            given_lo += 24.0 * np.floor((x_lo + 0.25 - given_lo) / 24.0)   # same day as the first value
        x_lo = given_lo
    if given_hi is not None:
        while isinstance(x_limits[1], str) and given_hi <= x_lo:
            given_hi += 24.0                                              # the following day
        x_hi = given_hi
    if x_hi <= x_lo:
        raise ValueError(f"{key}: the end ({x_hi:g}) is not after the start ({x_lo:g})")
    return x_lo, x_hi


def _profile_time_ticks(ax, tick_step, x_lo, x_hi, full_time=False):
    """Hour-of-day ticks on an x-axis in hours. Ticks follow the visible range, so zooming in
    the matplotlib window refines them: the largest step (4 h ... 30 s) that still gives about
    6 or more ticks; the unzoomed view keeps tick_step. Labels are the hour of day, with
    minutes / seconds once the step needs them; full_time writes whole hours as HH:MM too.
    With a shared x-axis one call serves every panel."""
    steps_h = [4, 2, 1, 0.5, 0.25, 1 / 6, 1 / 12, 1 / 30, 1 / 60, 1 / 120]
    full_span = x_hi - x_lo

    def _retick(axis):
        lo, hi = axis.get_xlim()
        step = tick_step if hi - lo >= 0.999 * full_span else \
            next((s for s in steps_h if (hi - lo) / s >= 6), steps_h[-1])

        def _label(h, _pos):
            seconds = int(round(h * 3600))
            hh, mm, ss = (seconds // 3600) % 24, (seconds // 60) % 60, seconds % 60
            if not full_time and step >= 1 and float(step).is_integer():     # whole hours need no minutes
                return f"{hh:02d}"
            return f"{hh:02d}:{mm:02d}" if step >= 1 / 60 else f"{hh:02d}:{mm:02d}:{ss:02d}"

        axis.xaxis.set_major_locator(MultipleLocator(step))
        axis.xaxis.set_major_formatter(FuncFormatter(_label))

    _retick(ax)
    ax.callbacks.connect('xlim_changed', _retick)


def _profile_x_format(pa, prefix):
    """Checked x-axis formatting keys of a profile plot (<prefix>_x_tick_format, _x_tick_rotation,
    _x_grid, _x_minor_ticks, _x_minor_grid), with the defaults for the keys left out."""
    tick_format = pa.get(f'{prefix}_x_tick_format') or 'HH'
    if tick_format not in ('HH', 'HH:MM'):
        raise ValueError(f"{prefix}_x_tick_format must be 'HH' or 'HH:MM', got {tick_format!r}")
    rotation = pa.get(f'{prefix}_x_tick_rotation') or 0
    if isinstance(rotation, bool) or not isinstance(rotation, (int, float)) or not 0 <= rotation <= 90:
        raise ValueError(f"{prefix}_x_tick_rotation must be an angle from 0 to 90 degrees, got {rotation!r}")
    grids = {}
    for key in ('x_grid', 'x_minor_grid'):
        grids[key] = pa.get(f'{prefix}_{key}') or False
        if not isinstance(grids[key], bool):
            raise ValueError(f"{prefix}_{key} must be true or false, got {grids[key]!r}")
    minor_ticks = pa.get(f'{prefix}_x_minor_ticks') or 0
    if isinstance(minor_ticks, bool) or not isinstance(minor_ticks, int) or minor_ticks < 0:
        raise ValueError(f"{prefix}_x_minor_ticks must be a whole number >= 0 (0 / ~ = none), got {minor_ticks!r}")
    return {'full_time': tick_format == 'HH:MM', 'rotation': float(rotation), 'grid': grids['x_grid'],
            'minor_ticks': minor_ticks, 'minor_grid': grids['x_minor_grid']}


def _profile_x_apply(axes, x_format, widths):
    """Applies _profile_x_format to the panels (axes: top to bottom, x shared): a light vertical
    line at every labeled x tick, short unlabeled tick marks between two ticks (they follow the
    labeled ticks, also when the view is zoomed) with or without their own line, and the tick
    labels of the bottom panel turned by an angle, their end at the tick."""
    line = dict(linestyle='--', linewidth=widths['grid'], alpha=0.6, zorder=1)
    for ax in axes:
        if x_format['grid']:
            ax.grid(True, axis='x', which='major', **line)
        if x_format['minor_ticks']:
            ax.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(x_format['minor_ticks'] + 1))
            if widths.get('axes') is not None:
                ax.tick_params(axis='x', which='minor', width=widths['axes'])
            if x_format['minor_grid']:
                ax.grid(True, axis='x', which='minor', **line)
    if x_format['rotation']:
        axes[-1].tick_params(axis='x', labelrotation=x_format['rotation'])
        plt.setp(axes[-1].get_xticklabels(), ha='center' if x_format['rotation'] == 90 else 'right', rotation_mode='anchor')


def _profile_auto_time_step(span):
    """Tick step in hours for a time axis of the given span: about 6 or more ticks, long ranges keep even hours."""
    return 4 if span > 30 else 2 if span >= 12 else \
        next((step for step in (1, 0.5, 0.25, 1 / 6, 1 / 12, 1 / 30, 1 / 60, 1 / 120) if span / step >= 6), 1 / 120)


class _OneLineRenderer:
    """Renderer proxy that lets only the text line number `line` of a multi-line text through."""

    def __init__(self, renderer, line):
        self._renderer, self._line, self._count = renderer, line, 0

    def __getattr__(self, name):
        return getattr(self._renderer, name)

    def _pass(self, draw, *args, **kwargs):
        self._count += 1
        if self._count - 1 == self._line:
            draw(*args, **kwargs)

    def draw_text(self, *args, **kwargs):
        self._pass(self._renderer.draw_text, *args, **kwargs)

    def draw_tex(self, *args, **kwargs):
        self._pass(self._renderer.draw_tex, *args, **kwargs)


def _color_text_lines(text, colors):
    """Draws every line of the multi-line matplotlib text in its own color (colors: one per
    line). The text keeps its layout: it is drawn once per line, the other lines left out."""
    draw_text = text.draw

    def draw(renderer, *args, **kwargs):
        for line, color in enumerate(colors):
            text.set_color(color)
            draw_text(_OneLineRenderer(renderer, line), *args, **kwargs)

    text.draw = draw


def _profile_plot_window(window, key):
    """Checked <plot>_plot_window_mm: {left, width, height} of a panel's plot window in mm, each optional."""
    window = window or {}
    if not isinstance(window, dict) or set(window) - {'left', 'width', 'height'}:
        raise ValueError(f"{key} must be a mapping with left, width and / or height in mm, got {window}")
    for name, value in window.items():
        if value is not None and not (isinstance(value, (int, float)) and value > 0):
            raise ValueError(f"{key}.{name} must be a positive number of mm (or ~), got {value!r}")
    return {name: value for name, value in window.items() if value is not None}


def _profile_apply_plot_window(fig, window, plot_name, key):
    """Sets the plot window (the axes rectangle) of every panel to the left edge, width and
    height given in mm - parts left out keep what the automatic layout chose. The margins above,
    below and between the panels stay as they are, so a given height changes the figure height.
    Prints the resulting window, so it can be copied into another plot's config."""
    width_in, height_in = fig.get_size_inches()
    rows = {}
    for axis in fig.axes:                               # twin axes lie on their panel's rectangle
        rows.setdefault(round(axis.get_position().y0, 4), []).append(axis)
    rows = [rows[y0] for y0 in sorted(rows, reverse=True)]      # top panel first
    boxes = [row[0].get_position() for row in rows]
    top = (1.0 - boxes[0].y1) * height_in
    bottom = boxes[-1].y0 * height_in
    gaps = [(boxes[i].y0 - boxes[i + 1].y1) * height_in for i in range(len(boxes) - 1)] + [0.0]
    heights = [window['height'] / 25.4 if 'height' in window else box.height * height_in for box in boxes]
    left = window['left'] / 25.4 if 'left' in window else boxes[0].x0 * width_in
    width = window['width'] / 25.4 if 'width' in window else boxes[0].width * width_in
    if window:
        new_height = top + sum(heights) + sum(gaps) + bottom
        fig.set_size_inches(width_in, new_height)
        y = new_height - top
        for row, height, gap in zip(rows, heights, gaps):
            for axis in row:
                axis.set_position([left / width_in, (y - height) / new_height, width / width_in, height / new_height])
            y -= height + gap
    print(f"{plot_name}: plot window left {left * 25.4:.1f} mm, width {width * 25.4:.1f} mm, height "
          f"{heights[0] * 25.4:.1f} mm, figure {width_in * 25.4:.1f} x {fig.get_figheight() * 25.4:.1f} mm "
          f"({key}: {'set' if window else 'automatic'})")


def _profile_legend_and_save(fig, legend_handles, legend_cols, on_top, base, size_mm, plot_name, rows_key,
                             plot_window=None, window_key=None):
    """Figure legend above / below the panels, layout with the legend's height reserved, the
    plot window of plot_window ({left, width, height} in mm) and export as <base>.svg / .pdf
    (at exactly the figure size when size_mm is set, else cropped)."""
    legend_size = plt.rcParams['legend.fontsize']
    legend = fig.legend(handles=legend_handles, loc='upper center' if on_top else 'lower center',
                        ncol=legend_cols, frameon=False, bbox_to_anchor=(0.5, 1.0 if on_top else 0.0),
                        columnspacing=1.2, handlelength=1.8)
    fig.canvas.draw()
    legend_width = legend.get_window_extent().width / fig.dpi
    if legend_width > fig.get_figwidth():
        print(f"{plot_name}: the legend ({legend_width * 25.4:.0f} mm in {legend_cols} columns) is wider "
              f"than the figure ({fig.get_figwidth() * 25.4:.0f} mm) - use more {rows_key} or a smaller legend font")
    # Reserve the legend's height in inches, so a one-panel figure leaves as much room for it
    # as a three-panel one.
    legend_rows = int(np.ceil(len(legend_handles) / legend_cols))
    row_in = 0.19 * legend_size / 8.0
    reserved = (row_in * legend_rows + 0.08) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - reserved) if on_top else (0, reserved, 1, 1))
    if window_key:
        _profile_apply_plot_window(fig, plot_window or {}, plot_name, window_key)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    for ext in ('svg', 'pdf'):
        plt.savefig(f"{base}.{ext}", dpi=300, bbox_inches=None if size_mm else 'tight', format=ext)
        print(f"Saved plot to {base}.{ext}")
    plt.show()


def plot_bet_tour_profiles(params=None, params_analysis=None):
    """
    Tour profile of a few representative trucks of ONE run (output_folder), one panel per
    truck, with the KPIs selected in tour_profiles_kpis: state of charge, charging power,
    velocity and the two HOS driving clocks - driving time since the last break (resets at
    every credited break, 4.5 h limit) and the daily driving time (resets at the overnight
    rest, 9 h limit) - and the elevation of the route at the truck's position (from the
    route_segments in the run's bet_property_log). KPIs of one unit
    share a y-axis; the first selected KPI takes the left axis, the other units get right axes
    in the order they are listed.

    Over the time of day the phases in tour_profiles_phases are shaded - driving, charging,
    queueing, break (pausing that earns HOS break credit: parking / resting for a break or
    overnight rest); other standing time (plugging out, arrival handling, idling) stays blank.
    Time runs in hours of the day each tour started on, beyond 24 h the next day continues
    (the hour labels wrap at midnight). Over the distance of the route a stop has no width, so each stop is
    a vertical line with one marker per phase that occurred there (charging / queueing /
    break). All panels share the x-axis.

    Config keys (postprocessing_parameters.yaml):
      output_folder:                the run folder with bet_state_log*.parquet
      tour_profiles_agent_ids:      [23330, 29288, 31422]   the trucks, one panel each (top to
                                    bottom), or 'auto' = tour_profiles_n_auto representative trucks
      tour_profiles_n_auto:         1-3 (default 3), only with 'auto'
      tour_profiles_labels:         optional, one title per truck (default: 'Truck <id>'),
                                    or false = no titles
      tour_profiles_kpis:           list of soc, charging_power, velocity, time_driving,
                                    total_time_driving, elevation, distance (default: power,
                                    velocity and the two driving times)
      tour_profiles_shared_axis_kpis: KPIs drawn on ONE 0-1 y-axis, each scaled by a power of
                                    ten named in the axis label (default: none, one axis per unit)
      tour_profiles_shared_axis_scale: optional {unit: divisor} for the merged axis, in place of the
                                    automatic power of ten; units: soc, power, velocity, clock,
                                    elevation, distance
      tour_profiles_phases:         list of driving, charging, queueing, break (default: all)
      tour_profiles_x_axis:         'time' (default) or 'distance'
      tour_profiles_x_limits:       optional [start, end] of the x-axis, 'HH:MM' / hours or km
      tour_profiles_x_tick_step:    optional tick spacing of the unzoomed view, in hours or km
      tour_profiles_x_tick_format:  'HH' (default) or 'HH:MM' for the time axis
      tour_profiles_x_tick_rotation: optional angle of the x tick labels in degrees (default 0)
      tour_profiles_x_grid:         true = light vertical line at every x tick (default false)
      tour_profiles_x_minor_ticks:  optional number of unlabeled tick marks between two x ticks
      tour_profiles_x_minor_grid:   true = the light vertical line at those in-between ticks too
      tour_profiles_y_limits:       optional {axis: [lower, upper]}, either may be ~; axes: shared
                                    (the merged 0-1 axis), soc, power, velocity, clock, elevation, distance
      tour_profiles_y_tick_step:    optional {axis: tick spacing}, same axes
      tour_profiles_y_labels:       optional {axis: text} in place of the default axis description
      tour_profiles_y_minor_ticks:  optional {axis: number of unlabeled tick marks between two y ticks}
      tour_profiles_y_minor_grid:   true = light horizontal line at the in-between ticks of the left axis
      tour_profiles_figure_size_mm: optional [width, height]; height ~ = automatic. Set = exported
                                    at exactly this size, e.g. [190, ~] for both columns of a
                                    double-column page
      tour_profiles_plot_window_mm: optional {left, width, height} of a panel's plot window in mm
                                    (the axes rectangle); a height changes the figure height
      tour_profiles_font_sizes:     optional {axis_label, ticks, legend, title} in pt
      tour_profiles_line_widths:    optional {kpis, grid, axes} in pt
      tour_profiles_draw_order:     optional KPI list, bottom layer first (default: elevation at
                                    the bottom ... soc on top)
      tour_profiles_kpi_styles:     optional {kpi: {color, linestyle, label, axis_color}}; label = legend
                                    name, axis_color = color of the description of the KPI's y-axis
      tour_profiles_phase_colors:   optional {phase: color}
      tour_profiles_phase_labels:   optional {phase: legend text} (default: Driving, Charging,
                                    Queueing, Break (with break credit))
      tour_profiles_legend_location: 'bottom' (default) or 'top'
      tour_profiles_legend_rows:    optional number of legend rows (default: 3 columns, or as
                                    many columns as a fixed figure width holds)
      -> bet_tour_profiles.svg / .pdf in output_folder
    """
    pa = params_analysis or {}
    run_folder = pa['output_folder']
    agent_ids = pa.get('tour_profiles_agent_ids') or []
    if not agent_ids:
        print("plot_bet_tour_profiles: set tour_profiles_agent_ids (a list of AgentIDs or 'auto')")
        return
    x_axis = pa.get('tour_profiles_x_axis', 'time')
    if x_axis not in ('time', 'distance'):
        raise ValueError(f"tour_profiles_x_axis must be 'time' or 'distance', got {x_axis!r}")
    kpis = pa.get('tour_profiles_kpis') or ['charging_power', 'velocity', 'time_driving', 'total_time_driving']
    unknown = [k for k in kpis if k not in _TOUR_KPIS]
    if unknown:
        raise ValueError(f"tour_profiles_kpis: unknown KPIs {unknown}. Valid: {list(_TOUR_KPIS)}")
    # KPIs merged on one y-axis; only selected KPIs count, and KPIs of one unit alone (a single
    # KPI, or just the two driving times) are not a merge: they keep the axis of their unit
    shared_kpis = pa.get('tour_profiles_shared_axis_kpis') or []
    unknown = [k for k in shared_kpis if k not in _TOUR_KPIS]
    if unknown:
        raise ValueError(f"tour_profiles_shared_axis_kpis: unknown KPIs {unknown}. Valid: {list(_TOUR_KPIS)}")
    shared_kpis = [k for k in kpis if k in shared_kpis]
    if len({_TOUR_KPIS[k][0] for k in shared_kpis}) < 2:
        shared_kpis = []
    # Divisor per unit on the merged axis; units left out keep the automatic power of ten.
    shared_scale = pa.get('tour_profiles_shared_axis_scale') or {}
    if not isinstance(shared_scale, dict) or set(shared_scale) - set(_TOUR_AXES):
        raise ValueError(f"tour_profiles_shared_axis_scale must be a mapping with the keys {list(_TOUR_AXES)}, got {shared_scale}")
    for name, divisor in shared_scale.items():
        if divisor is not None and (isinstance(divisor, bool) or not isinstance(divisor, (int, float)) or divisor <= 0):
            raise ValueError(f"tour_profiles_shared_axis_scale.{name} must be a positive number (or ~ = automatic), got {divisor!r}")
    # Font sizes in pt; keys left out keep the defaults.
    fonts = {'axis_label': 10, 'ticks': 9, 'legend': 8, 'title': 10}
    given = pa.get('tour_profiles_font_sizes') or {}
    unknown = [k for k in given if k not in fonts]
    if unknown:
        raise ValueError(f"tour_profiles_font_sizes: unknown keys {unknown}. Valid: {list(fonts)}")
    fonts.update({k: v for k, v in given.items() if v is not None})
    # Line widths in pt; keys left out keep the defaults (axes ~ = matplotlib's frame width).
    widths = {'kpis': 1.0, 'grid': 0.5, 'axes': None}
    given = pa.get('tour_profiles_line_widths') or {}
    unknown = [k for k in given if k not in widths]
    if unknown:
        raise ValueError(f"tour_profiles_line_widths: unknown keys {unknown}. Valid: {list(widths)}")
    widths.update({k: v for k, v in given.items() if v is not None})
    # Layer of each KPI line, bottom to top. KPIs missing from tour_profiles_draw_order stay
    # below the listed ones, in the default order.
    default_order = ['elevation', 'distance', 'charging_power', 'total_time_driving', 'time_driving', 'velocity',
                     'soc']
    draw_order = pa.get('tour_profiles_draw_order') or default_order
    unknown = [k for k in draw_order if k not in _TOUR_KPIS]
    if unknown or len(set(draw_order)) != len(draw_order):
        raise ValueError(f"tour_profiles_draw_order: unknown or repeated KPIs in {draw_order}. Valid: {list(_TOUR_KPIS)}")
    layer = {k: i for i, k in enumerate([k for k in default_order if k not in draw_order] + list(draw_order))}
    # Optional line styles {kpi: {color, linestyle}} and phase colors {phase: color}.
    kpi_styles = pa.get('tour_profiles_kpi_styles') or {}
    unknown = [k for k in kpi_styles if k not in _TOUR_KPIS]
    if unknown:
        raise ValueError(f"tour_profiles_kpi_styles: unknown KPIs {unknown}. Valid: {list(_TOUR_KPIS)}")
    for k, style in kpi_styles.items():
        bad = set(style or {}) - {'color', 'linestyle', 'label', 'axis_color'}
        if not isinstance(style, dict) or bad:
            raise ValueError(f"tour_profiles_kpi_styles.{k} must be a mapping with color, linestyle, label and / or axis_color, "
                             f"got {style}")
    phase_colors = pa.get('tour_profiles_phase_colors') or {}
    unknown = [p for p in phase_colors if p not in _TOUR_BANDS]
    if unknown:
        raise ValueError(f"tour_profiles_phase_colors: unknown phases {unknown}. Valid: {list(_TOUR_BANDS)}")
    # shaded band over time; over distance the stop marker, which keeps its stronger default
    # color unless the phase color is set
    phase_labels = pa.get('tour_profiles_phase_labels') or {}
    unknown = [p for p in phase_labels if p not in _TOUR_BANDS] if isinstance(phase_labels, dict) else None
    if unknown is None or unknown:
        raise ValueError(f"tour_profiles_phase_labels must be a mapping phase -> legend text, got {phase_labels}. "
                         f"Valid phases: {list(_TOUR_BANDS)}")
    phase_label = {p: str(phase_labels.get(p) or _TOUR_BANDS[p][2]) for p in _TOUR_BANDS}
    band_color = {p: phase_colors.get(p) or _TOUR_BANDS[p][0] for p in _TOUR_BANDS}
    marker_color = {p: phase_colors.get(p) or _TOUR_BANDS[p][1] for p in _TOUR_BANDS}
    phases_shown = pa.get('tour_profiles_phases')
    if phases_shown is None:
        phases_shown = list(_TOUR_BANDS)
    unknown = [p for p in phases_shown if p not in _TOUR_BANDS]
    if unknown:
        raise ValueError(f"tour_profiles_phases: unknown phases {unknown}. Valid: {list(_TOUR_BANDS)}")
    if agent_ids == 'auto':
        n_auto = int(pa.get('tour_profiles_n_auto', 3))
        if not 1 <= n_auto <= 3:
            raise ValueError(f"tour_profiles_n_auto must be 1, 2 or 3, got {n_auto}")
        agent_ids = _auto_select_tour_agents(run_folder, n_auto)
    agent_ids = [int(a) for a in agent_ids]
    labels = pa.get('tour_profiles_labels')
    if labels is False:
        labels = [''] * len(agent_ids)                  # no panel titles
    elif not labels:
        labels = [f"Truck {a}" for a in agent_ids]
    if len(labels) < len(agent_ids):
        raise ValueError(f"tour_profiles_labels has {len(labels)} entries for {len(agent_ids)} trucks")
    dt = float((params or {}).get('dt', 30))
    df = _load_tour_series(run_folder, agent_ids)
    elevation_profiles = _load_tour_elevation_profiles(run_folder, agent_ids) if 'elevation' in kpis else {}

    # One series per truck, on the x-axis shared by all panels.
    tours = []
    for agent_id, label in zip(agent_ids, labels):
        g = df[df['AgentID'] == agent_id].copy()
        # Mean velocity over each tick (distance covered / tick length), from the rows before
        # the tour filter so the first driving tick has its predecessor. The logged velocity is
        # only the speed of the segment the truck is in at the end of the tick - a tick crosses
        # several segments, so it shows short faster / slower segments as one-tick spikes.
        g['velocity_mean'] = g['traveled_distance'].diff() / (g['Step'].diff() * dt)
        if 'elevation' in kpis:
            if agent_id not in elevation_profiles:
                raise ValueError(f"elevation: no route found for truck {agent_id} in {run_folder}")
            g['elevation'] = np.interp(g['traveled_distance'].to_numpy(dtype=float), *elevation_profiles[agent_id])
        g = g[~g['activity'].isin(_TOUR_OUTSIDE)]          # the tour itself: from departure to arrival
        if g.empty:
            print(f"plot_bet_tour_profiles: agent {agent_id} not in {run_folder}")
            continue
        activity = g['activity'].to_numpy()
        if x_axis == 'time':
            hours = g['Step'].to_numpy(dtype=float) * dt / 3600.0
            x = hours - np.floor(hours[0] / 24.0) * 24.0   # 0 = midnight before departure
        else:
            x = g['traveled_distance'].to_numpy(dtype=float) / 1000.0   # m -> km
        series = {k: g[_TOUR_KPIS[k][1]].to_numpy(dtype=float) * _TOUR_KPIS[k][2] for k in kpis}
        if 'velocity' in series:
            # On the detour legs to / from a station the route distance does not advance, so
            # the logged (detour) velocity stays; likewise where no predecessor row exists.
            mean = g['velocity_mean'].to_numpy(dtype=float) * _TOUR_KPIS['velocity'][2]
            on_detour = np.isin(activity, [BETActivity.driving_to_station.value, BETActivity.driving_from_station.value])
            series['velocity'] = np.where(on_detour | ~np.isfinite(mean), series['velocity'], mean)
        if 'charging_power' in series:
            # the logged power is only meaningful while the truck charges
            series['charging_power'] = np.where(np.isin(activity, list(_TOUR_CHARGING)), series['charging_power'], 0.0)
        tours.append((label, x, series, _tour_phases(activity)))
    if not tours:
        return

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": TIMES_FONT_FAMILIES,
        "axes.labelsize": fonts['axis_label'], "xtick.labelsize": fonts['ticks'],
        "ytick.labelsize": fonts['ticks'], "legend.fontsize": fonts['legend'],
    })
    # y-axes in the order their first KPI is listed. KPIs in tour_profiles_shared_axis_kpis are
    # merged on one 0-1 axis, each scaled by the power of ten that fits it (named in the
    # axis label, e.g. State of charge in 10^2 %, driving time in 10^1 h, power in 10^3 kW); the others
    # keep the axis of their unit.
    axis_of = {k: 'shared' if k in shared_kpis else _TOUR_KPIS[k][0] for k in kpis}
    axis_order = list(dict.fromkeys(axis_of[k] for k in kpis))
    axis_color = {name: 'black' if name == 'shared' else _TOUR_AXES[name][1] for name in axis_order}
    if 'soc' in axis_order and 'power' in axis_order:
        axis_color['power'] = '#A2AD00'             # soc and power would both be blue
    # a line takes its axis' color, on the shared axis its own
    kpi_color = {k: _TOUR_SHARED_COLORS[k] if axis_of[k] == 'shared' else axis_color[axis_of[k]] for k in kpis}
    kpi_linestyle = {k: _TOUR_KPIS[k][4] for k in kpis}
    # tour_profiles_kpi_styles: {kpi: {color, linestyle}} overrides both. The description of a
    # y-axis takes the axis_color of the first KPI on it that sets one, else (own axis) the
    # color of its first KPI; on the merged axis every quantity's line of the description
    # takes the axis_color of its KPI (else black). Tick labels, tick marks and axis lines
    # keep the frame's color.
    for k, style in kpi_styles.items():
        if k not in kpis:
            continue
        if style.get('color') is not None:
            kpi_color[k] = style['color']
        if style.get('linestyle') is not None:
            kpi_linestyle[k] = style['linestyle']
    for name in axis_order:
        if name != 'shared':
            axis_color[name] = kpi_color[next(k for k in kpis if axis_of[k] == name)]
    for name in axis_order:
        if name == 'shared':                # merged axis: one color per line, see shared_line_colors
            continue
        chosen = [kpi_styles[k]['axis_color'] for k in kpis
                  if axis_of[k] == name and (kpi_styles.get(k) or {}).get('axis_color') is not None]
        if chosen:
            axis_color[name] = chosen[0]
    axis_label = {name: _TOUR_AXES[name][0] for name in axis_order if name != 'shared'}
    shared_line_colors = []                 # color of each line of the merged axis' description
    if 'shared' in axis_order:
        parts = []
        for unit_axis in dict.fromkeys(_TOUR_KPIS[k][0] for k in shared_kpis):
            members = [k for k in shared_kpis if _TOUR_KPIS[k][0] == unit_axis]
            # nominal maximum of the unit (fixed axis limit, else the data), brought to <= 1
            top = _TOUR_AXES[unit_axis][2] or max(tour[2][k].max() for tour in tours for k in members)
            exponent = int(np.ceil(np.log10(max(top, 1e-9))))
            # tour_profiles_shared_axis_scale: the divisor of this unit, in place of the power of ten
            divisor = float(shared_scale.get(unit_axis) or 10.0 ** exponent)
            for tour in tours:
                for k in members:
                    tour[2][k] = tour[2][k] / divisor
            unit = _TOUR_AXES[unit_axis][0].split(' in ')[1]
            exponent = np.log10(divisor)
            if divisor == 1.0:
                factor = ''
            elif abs(exponent - round(exponent)) < 1e-9:
                factor = f"$10^{{{int(round(exponent))}}}$ "
            else:
                factor = f"{divisor:g} "
            parts.append(f"{_TOUR_SHARED_NAMES[unit_axis]} in {factor}{unit}")
            # the line of a quantity takes the axis_color of its first KPI that sets one
            shared_line_colors.append(next((kpi_styles[k]['axis_color'] for k in kpis if k in members
                                            and (kpi_styles.get(k) or {}).get('axis_color') is not None), 'black'))
        # one quantity per line: the label has to fit the height of a single panel
        axis_label['shared'] = '\n'.join(parts)
    # tour_profiles_y_labels: {axis: text} replaces the description of a y-axis. On the merged
    # axis the lines keep their colors only if the text has one line per merged quantity.
    y_labels = pa.get('tour_profiles_y_labels') or {}
    if not isinstance(y_labels, dict) or set(y_labels) - ({'shared'} | set(_TOUR_AXES)):
        raise ValueError(f"tour_profiles_y_labels must be a mapping with the keys {['shared'] + list(_TOUR_AXES)}, got {y_labels}")
    for name, text in y_labels.items():
        if text is None or name not in axis_label:
            continue
        axis_label[name] = str(text)
        if name == 'shared' and len(str(text).split('\n')) != len(shared_line_colors):
            shared_line_colors = []
    axis_top = {name: 1.0 if name == 'shared' else _TOUR_AXES[name][2] for name in axis_order}
    if 'power' in axis_order:
        axis_top['power'] = max(max(tour[2]['charging_power'].max(), 100.0) for tour in tours) * 1.08
    axis_bottom = {name: 0.0 for name in axis_order}
    if 'elevation' in axis_order:
        # the routes' own range, rounded outward to 100 m - from 0 m it would be a flat line
        axis_bottom['elevation'] = np.floor(min(tour[2]['elevation'].min() for tour in tours) / 100.0) * 100.0
        axis_top['elevation'] = np.ceil(max(tour[2]['elevation'].max() for tour in tours) / 100.0) * 100.0
    if 'distance' in axis_order:
        axis_top['distance'] = np.ceil(max(tour[2]['distance'].max() for tour in tours) / 100.0) * 100.0
    # tour_profiles_y_limits / _y_tick_step: per y-axis, in the unit the axis shows
    valid_axes = ['shared'] + list(_TOUR_AXES)
    y_limits = pa.get('tour_profiles_y_limits') or {}
    y_tick_step = pa.get('tour_profiles_y_tick_step') or {}
    for key, given in (('tour_profiles_y_limits', y_limits), ('tour_profiles_y_tick_step', y_tick_step)):
        if not isinstance(given, dict) or set(given) - set(valid_axes):
            raise ValueError(f"{key} must be a mapping with the keys {valid_axes}, got {given}")
    for name, limits in y_limits.items():
        if limits is None:
            continue
        if not (isinstance(limits, (list, tuple)) and len(limits) == 2
                and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in limits)
                and (None in limits or limits[0] < limits[1])):
            raise ValueError(f"tour_profiles_y_limits.{name} must be [lower, upper] with lower < upper "
                             f"(either may be ~ = automatic), got {limits}")
        if name in axis_order:
            axis_bottom[name] = axis_bottom[name] if limits[0] is None else limits[0]
            axis_top[name] = axis_top[name] if limits[1] is None else limits[1]
    for name, step in y_tick_step.items():
        if step is not None and not (isinstance(step, (int, float)) and not isinstance(step, bool) and step > 0):
            raise ValueError(f"tour_profiles_y_tick_step.{name} must be a positive number (or ~ = automatic), got {step!r}")
    y_minor_ticks = pa.get('tour_profiles_y_minor_ticks') or {}
    if not isinstance(y_minor_ticks, dict) or set(y_minor_ticks) - set(valid_axes):
        raise ValueError(f"tour_profiles_y_minor_ticks must be a mapping with the keys {valid_axes}, got {y_minor_ticks}")
    for name, count in y_minor_ticks.items():
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError(f"tour_profiles_y_minor_ticks.{name} must be a whole number >= 0 (0 / ~ = none), got {count!r}")
    y_minor_grid = pa.get('tour_profiles_y_minor_grid') or False
    if not isinstance(y_minor_grid, bool):
        raise ValueError(f"tour_profiles_y_minor_grid must be true or false, got {y_minor_grid!r}")
    stop_phases = [p for p in ('charging', 'queueing', 'break') if p in phases_shown]
    if x_axis == 'time':
        x_lo = min(tour[1][0] for tour in tours) - 0.25
        x_hi = max(tour[1][-1] for tour in tours) + 0.25
    else:
        x_hi = max(tour[1][-1] for tour in tours)
        x_lo, x_hi = -0.02 * x_hi, 1.02 * x_hi
    # tour_profiles_x_limits: [start, end], either may be ~ (= automatic). Over time: clock
    # time 'HH:MM' or hours as a number on the departure day's axis (25.5 = 01:30 the next
    # day); a clock time earlier than the start means the following day. Over distance: km.
    x_lo, x_hi = _profile_x_limits(pa.get('tour_profiles_x_limits'), 'tour_profiles_x_limits', x_axis == 'time', x_lo, x_hi)
    x_format = _profile_x_format(pa, 'tour_profiles')
    # tour_profiles_x_tick_step: tick spacing of the unzoomed view, in hours or km (~ = automatic)
    step_given = pa.get('tour_profiles_x_tick_step')
    if step_given is not None and not (isinstance(step_given, (int, float)) and step_given > 0):
        raise ValueError(f"tour_profiles_x_tick_step must be a positive number (hours or km), got {step_given!r}")
    if x_axis == 'time':
        # about 6 or more ticks over the shown range; long tours keep even hours
        span = x_hi - x_lo
        tick_step = float(step_given) if step_given else _profile_auto_time_step(span)

    # Figure size [width, height] in mm; height ~ = 61 mm per truck + legend. With a size set
    # the files are exported at exactly that size (e.g. 190 mm = both columns of a
    # double-column Elsevier page), without it they are cropped to their content as before.
    size_mm = pa.get('tour_profiles_figure_size_mm')
    if size_mm is not None and not (isinstance(size_mm, (list, tuple)) and len(size_mm) == 2 and size_mm[0]):
        raise ValueError(f"tour_profiles_figure_size_mm must be [width, height] in mm (height may be ~), got {size_mm}")
    auto_height = 2.4 * len(tours) + 0.6
    figsize = (size_mm[0] / 25.4, size_mm[1] / 25.4 if size_mm[1] else auto_height) if size_mm else (7.8, auto_height)
    fig, axes = plt.subplots(len(tours), 1, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (label, x, series, phase) in zip(axes, tours):
        # Contiguous runs of one phase: (phase, first index, last index)
        runs, start = [], 0
        for i in range(1, len(phase) + 1):
            if i == len(phase) or phase[i] != phase[start]:
                runs.append((phase[start], start, i - 1))
                start = i
        # First axis on the left, the others on the right, each further out than the last.
        panel_axes = {}
        for pos, name in enumerate(axis_order):
            axis = ax if pos == 0 else ax.twinx()
            panel_axes[name] = axis
            if pos > 1:
                axis.spines['right'].set_position(('axes', 1.0 + 0.12 * (pos - 1)))
            for k in kpis:
                if axis_of[k] == name:
                    axis.plot(x, series[k], color=kpi_color[k], linewidth=widths['kpis'],
                              linestyle=kpi_linestyle[k], zorder=3 + layer[k])
            axis.set_ylim(axis_bottom[name], axis_top[name])
            if y_tick_step.get(name) is not None:
                axis.yaxis.set_major_locator(MultipleLocator(float(y_tick_step[name])))
            # tour_profiles_y_minor_ticks: short unlabeled tick marks between two y ticks
            if y_minor_ticks.get(name):
                axis.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(y_minor_ticks[name] + 1))
                axis.tick_params(axis='y', which='minor', width=widths['axes'])
            # the merged axis' label has one line per quantity, so it is set a little smaller
            axis.set_ylabel(axis_label[name], color=axis_color[name],
                            fontsize=(0.85 if name == 'shared' else 1.0) * fonts['axis_label'])
            if name == 'shared' and len(set(shared_line_colors)) > 1:
                _color_text_lines(axis.yaxis.label, shared_line_colors)
            elif name == 'shared' and shared_line_colors:
                axis.yaxis.label.set_color(shared_line_colors[0])
            if widths['axes'] is not None:
                for spine in axis.spines.values():
                    spine.set_linewidth(widths['axes'])
                axis.tick_params(axis='both', width=widths['axes'])
        # Layering across the y-axes: matplotlib draws whole axes one after the other, so an
        # axis is stacked by the highest layer among its KPIs. Only the lowest axis keeps its
        # (white) background, and it carries the phase bands, so they stay behind every line.
        stacked = sorted(axis_order, key=lambda name: max(layer[k] for k in kpis if axis_of[k] == name))
        for level, name in enumerate(stacked):
            panel_axes[name].set_zorder(level)
            panel_axes[name].patch.set_visible(level == 0)
        base, top = panel_axes[stacked[0]], panel_axes[stacked[-1]]
        if x_axis == 'time':
            for name, first, last in runs:
                if name in phases_shown:
                    base.axvspan(x[first], x[last] + dt / 3600.0, facecolor=band_color[name],
                                 edgecolor='none', zorder=0)
        else:
            # A stop has no width over distance: one line per stop location, and one marker
            # row per stop phase near the top of the panel (y in axes coordinates).
            stops = {}
            for name, first, _ in runs:
                if name in stop_phases:
                    stops.setdefault(round(float(x[first]), 1), set()).add(name)
            for x_stop, names in stops.items():
                base.axvline(x_stop, color='#B0B0B0', linewidth=0.7, zorder=1)
                for row, name in enumerate(stop_phases):
                    if name in names:
                        top.plot(x_stop, 0.95 - 0.08 * row, marker='s', markersize=4.5, color=marker_color[name],
                                 transform=top.get_xaxis_transform(), clip_on=False, zorder=20)
        ax.set_title(label, fontsize=fonts['title'], loc='left')
        ax.grid(True, axis='y', linestyle='--', linewidth=widths['grid'], alpha=0.6, zorder=1)
        if y_minor_grid:    # tour_profiles_y_minor_grid: the light line at the in-between y ticks too
            ax.grid(True, axis='y', which='minor', linestyle='--', linewidth=widths['grid'], alpha=0.6, zorder=1)
    axes[-1].set_xlim(x_lo, x_hi)
    if x_axis == 'time':
        _profile_time_ticks(axes[-1], tick_step, x_lo, x_hi, full_time=x_format['full_time'])
        axes[-1].set_xlabel('Time of day' if x_format['full_time'] else 'Hour of day')
        phase_handles = [Patch(facecolor=band_color[p], label=phase_label[p]) for p in phases_shown]
    else:
        if step_given:
            # matplotlib's own ticks take over again as soon as the view is zoomed
            full_span = x_hi - x_lo

            def _retick_distance(axis):
                lo, hi = axis.get_xlim()
                axis.xaxis.set_major_locator(MultipleLocator(float(step_given)) if hi - lo >= 0.999 * full_span
                                             else matplotlib.ticker.AutoLocator())

            _retick_distance(axes[-1])
            axes[-1].callbacks.connect('xlim_changed', _retick_distance)
        axes[-1].set_xlabel('Distance driven on the route in km (vertical line = stop)' if stop_phases
                            else 'Distance driven on the route in km')
        phase_handles = [Line2D([0], [0], marker='s', markersize=4.5, linestyle='none', color=marker_color[p],
                                label=f"{phase_label[p]} at the stop") for p in stop_phases]

    _profile_x_apply(axes, x_format, widths)

    kpi_handles = {k: Line2D([0], [0], color=kpi_color[k], linewidth=widths['kpis'], linestyle=kpi_linestyle[k],
                             label=(kpi_styles.get(k) or {}).get('label') or _TOUR_KPIS[k][3]) for k in kpis}
    legend_handles = phase_handles + list(kpi_handles.values())
    # Legend columns: 3 by default, with a fixed size as many as the width holds for the
    # longest label (the columns are as wide as that one).
    legend_size = plt.rcParams['legend.fontsize']
    legend_cols = 3
    rows_wanted = pa.get('tour_profiles_legend_rows')
    if rows_wanted:
        # a fixed number of rows: as many columns as that takes
        legend_cols = int(np.ceil(len(legend_handles) / int(rows_wanted)))
    elif size_mm:
        longest = max(len(handle.get_label()) for handle in legend_handles)
        column_in = (0.5 * longest + 4.5) * legend_size / 72.0      # text + handle and padding
        legend_cols = int(np.clip(figsize[0] // column_in, 1, len(legend_handles)))
    # The two driving times belong together: matplotlib fills the legend column by column
    # (the first n % columns hold one entry more), so they go to the top of the last column
    # that holds at least two entries, the other entries keeping their order around them.
    clocks = [kpi_handles[k] for k in ('time_driving', 'total_time_driving') if k in kpi_handles]
    if len(clocks) == 2 and len(legend_handles) > legend_cols:
        per_column, longer = divmod(len(legend_handles), legend_cols)
        sizes = [per_column + (1 if column < longer else 0) for column in range(legend_cols)]
        starts = np.cumsum([0] + sizes[:-1])
        start = int(max(st for st, size in zip(starts, sizes) if size >= 2))
        others = [handle for handle in legend_handles if handle not in clocks]
        legend_handles = others[:start] + clocks + others[start:]
    # Legend below (default) or above the panels, centered on the figure.
    legend_location = pa.get('tour_profiles_legend_location', 'bottom')
    if legend_location not in ('bottom', 'top'):
        raise ValueError(f"tour_profiles_legend_location must be 'bottom' or 'top', got {legend_location!r}")
    on_top = legend_location == 'top'
    _profile_legend_and_save(fig, legend_handles, legend_cols, on_top, os.path.join(pa['output_folder'], 'bet_tour_profiles'),
                             size_mm, 'plot_bet_tour_profiles', 'tour_profiles_legend_rows',
                             _profile_plot_window(pa.get('tour_profiles_plot_window_mm'), 'tour_profiles_plot_window_mm'),
                             'tour_profiles_plot_window_mm')


# ── Site profiles of single CPOs ──────────────────────────────────────────────

_CPO_CHARGER_TYPES = ('ccs', 'mcs', 'lpc')      # order of n_cp / n_cp_available (ChargerType values 0, 1, 2)


# KPI -> (y-axis it is drawn on, legend label, color, linestyle; None = stacked area)
_CPO_KPIS = {
    'utilization_time':  ('utilization', 'Time utilization', '#0065BD', '-'),
    'utilization_power': ('utilization', 'Power utilization', TUM_ORANGE, '-'),
    'chargers_mcs':      ('chargers', 'MCS in use', '#A2AD00', '-'),
    'chargers_ccs':      ('chargers', 'CCS in use', '#69085A', '-'),
    'chargers_lpc':      ('chargers', 'LPC in use', '#8F6B3D', '-'),
    'site_power':        ('power', 'Site charging power', '#333333', '-'),
    'power_mcs':         ('power', 'MCS power', '#D3DB8A', None),
    'power_ccs':         ('power', 'CCS power', '#C9A6C3', None),
    'power_lpc':         ('power', 'LPC power', '#D6C4AB', None),
    'parking_spots':     ('chargers', 'Parking spots in use', '#7F7F7F', '-'),
}


_CPO_AXES = {'utilization': 'Utilization in %', 'chargers': 'Chargers in use', 'power': 'Site power in kW'}


def _cpo_installed(site, kpi):
    """Installed number behind a count KPI: the site's parking spots or its charge points of that type."""
    return float(site['n_parking'] if kpi == 'parking_spots' else site[f"n_{kpi.split('_')[1]}"])


def _load_cpo_series(run_folder, agent_ids=None, parking=False):
    """Per-step series of the given CPOs (None = all) from a run's cpo_state_log chunk files:
    free charge points per type (free_ccs / free_mcs / free_lpc), the site's charging power and,
    with parking=True, the free parking spots of the site (parking_spots_available)."""
    files = glob.glob(os.path.join(run_folder, 'cpo_state_log*.parquet'))
    if not files:
        raise FileNotFoundError(f"no cpo_state_log*.parquet in {run_folder}")
    parts = []
    columns = ['Step', 'AgentID', 'n_cp_available', 'current_charging_power'] + (['parking_spots_available'] if parking else [])
    for path in files:
        try:
            chunk = pd.read_parquet(path, columns=columns)
        except Exception as exc:
            if not parking:
                raise
            raise ValueError(f"KPI parking_spots: {path} has no parking_spots_available column - the run was "
                             f"logged without the CPOs' parking lots") from exc
        if 'Step' not in chunk.columns:
            chunk = chunk.reset_index()
        parts.append(chunk if agent_ids is None else chunk[chunk['AgentID'].isin(agent_ids)])
    df = pd.concat(parts, ignore_index=True).sort_values(['AgentID', 'Step'], ignore_index=True)
    # n_cp_available is logged as the string '[ccs, mcs, lpc]'
    free = df.pop('n_cp_available').str.strip('[]').str.split(',', expand=True).astype(int)
    for pos, charger_type in enumerate(_CPO_CHARGER_TYPES):
        df[f'free_{charger_type}'] = free[pos].to_numpy()
    return df


def _load_cpo_sites(run_folder, power_factor=1.0):
    """Installed charge points per type (n_ccs / n_mcs / n_lpc), the site's grid power limit
    (site_power in kW, scaled by power_factor_site) and its parking spots (n_parking, NaN if the
    run did not log them) of every CPO, from the run's cpo_property_log."""
    import json

    path = os.path.join(run_folder, 'cpo_property_log.parquet')
    if not os.path.exists(path):
        raise FileNotFoundError(f"the CPO profile needs {path}")
    props = pd.read_parquet(path).reset_index().drop_duplicates('AgentID')
    counts = [json.loads(n_cp) if isinstance(n_cp, str) else list(n_cp) for n_cp in props['n_cp']]
    sites = pd.DataFrame(counts, columns=[f'n_{t}' for t in _CPO_CHARGER_TYPES], index=props['AgentID'].to_numpy())
    sites['site_power'] = props['site_power_max'].to_numpy(dtype=float) * power_factor
    sites['n_parking'] = props['n_parking_spots'].to_numpy(dtype=float) if 'n_parking_spots' in props.columns else np.nan
    return sites


def _load_cpo_installed_power(run_folder, agent_ids):
    """Sum of the charge points' rated power in kW per CPO, from the charge_points of the
    run's first logged step."""
    import pyarrow.dataset as pads
    import json

    def _chunk_index(path):
        m = re.findall(r'_(\d+)\.parquet$', path)
        return int(m[0]) if m else 0

    first = min(glob.glob(os.path.join(run_folder, 'cpo_state_log*.parquet')), key=_chunk_index)
    table = pads.dataset(first).to_table(columns=['Step', 'AgentID', 'charge_points'],
                                         filter=pads.field('AgentID').isin(agent_ids))
    rows = sorted(zip(table.column('Step').to_pylist(), table.column('AgentID').to_pylist(),
                      table.column('charge_points').to_pylist()))
    installed = {}
    for _, agent_id, charge_points in rows:
        if agent_id not in installed:
            # charge point: [id, type, power_max, ...]
            installed[agent_id] = sum(float(cp[2]) for cp in json.loads(charge_points))
    return installed


def _load_cpo_type_power(run_folder, agent_ids):
    """Charging power per charger type (power_ccs / power_mcs / power_lpc in kW) of the given
    CPOs at every logged step: the sum of the power the trucks draw at the site's charge points
    of that type (charge_points[4], the value the site's current_charging_power is summed from).
    The site sums it up one step after the trucks set it, so the series are moved one step
    later - the three types then add up exactly to the site's charging power."""
    import pyarrow.dataset as pads
    import json

    rows = []
    for path in glob.glob(os.path.join(run_folder, 'cpo_state_log*.parquet')):
        table = pads.dataset(path).to_table(columns=['Step', 'AgentID', 'charge_points'],
                                            filter=pads.field('AgentID').isin(agent_ids))
        for step, agent_id, charge_points in zip(table.column('Step').to_pylist(), table.column('AgentID').to_pylist(),
                                                 table.column('charge_points').to_pylist()):
            power = [0.0, 0.0, 0.0]
            for cp in json.loads(charge_points):        # charge point: [id, type, power_max, power_is, power, ...]
                if 0 <= cp[1] <= 2:
                    power[cp[1]] += float(cp[4])
            rows.append((step, agent_id, *power))
    cols = [f'power_{t}' for t in _CPO_CHARGER_TYPES]
    df = pd.DataFrame(rows, columns=['Step', 'AgentID'] + cols).sort_values(['AgentID', 'Step'], ignore_index=True)
    df[cols] = df.groupby('AgentID')[cols].shift(1).fillna(0.0)
    return df


def _auto_select_cpos(df, sites, n):
    """n representative CPOs of a run: sites with every charger type installed, taken at evenly
    spaced quantiles of their mean time utilization (n=1 -> the median site, n=3 -> 25 / 50 /
    75 %). Deterministic for a given run."""
    n_cols = [f'n_{t}' for t in _CPO_CHARGER_TYPES]
    free = df.groupby('AgentID')[[f'free_{t}' for t in _CPO_CHARGER_TYPES]].mean().sum(axis=1)
    installed = sites.loc[free.index, n_cols].sum(axis=1)
    utilization = (1.0 - free / installed.where(installed > 0))[(sites.loc[free.index, n_cols] > 0).all(axis=1)]
    candidates = utilization.dropna().sort_values()
    if candidates.empty:
        raise ValueError("cpo_profiles_agent_ids: auto found no CPO with every charger type - set the AgentIDs by hand")
    picks = [int(candidates.index[int(round(q * (len(candidates) - 1)))]) for q in (np.arange(1, n + 1) / (n + 1))]
    print(f"plot_cpo_profiles: auto-selected CPOs {picks} of {len(candidates)} candidates (mean time utilization "
          f"{[round(100 * candidates[p]) for p in picks]} %) - put them into cpo_profiles_agent_ids to keep them")
    return picks


def plot_cpo_profiles(params=None, params_analysis=None):
    """
    Site profile of a few representative CPOs of ONE run (output_folder) over the time of day,
    one panel per CPO, with the KPIs selected in cpo_profiles_kpis:
      utilization_time   charge points in use / installed charge points, in %
      utilization_power  site charging power / site power limit, in % (limit = the smaller of
                         the grid connection x power_factor_site and the chargers' rated power -
                         as in the cpo_utilization calculation)
      chargers_mcs / chargers_ccs / chargers_lpc   charge points of that type in use (occupied
                         or booked), absolute
      site_power         charging power of the whole site in kW
      power_mcs / power_ccs / power_lpc   charging power of that charger type in kW, drawn as
                         stacked areas (first listed at the bottom); together they add up to
                         site_power
      parking_spots      parking spots of the site in use (the site's parking spots - its free
                         ones), absolute
    The two utilizations share the left axis; the charger counts and the parking spots share one
    right axis, the site power gets its own. With cpo_profiles_capacity_lines each count KPI
    gets a dashed horizontal line at its installed number (charge points of that type, parking
    spots of the site) in the KPI's color, and the power axis one at the site power limit (the
    limit of utilization_power) in the color of site_power. Time runs in hours of the first logged day, beyond 24 h the next day continues
    (the hour labels wrap at midnight). All panels share the x-axis.

    Config keys (postprocessing_parameters.yaml):
      output_folder:               the run folder with cpo_state_log*.parquet and cpo_property_log.parquet
      cpo_profiles_agent_ids:      [234]   the CPOs, one panel each (top to bottom), or 'auto' =
                                   cpo_profiles_n_auto representative CPOs
      cpo_profiles_n_auto:         1-3 (default 1), only with 'auto'
      cpo_profiles_labels:         optional, one title per CPO (default: 'CPO <id>'), or false = no titles
      cpo_profiles_kpis:           list of the KPIs above (default: all); lines are layered in
                                   this order, the first listed on top
      cpo_profiles_x_limits:       optional [start, end] of the x-axis, 'HH:MM' or hours
      cpo_profiles_x_tick_step:    optional tick spacing of the unzoomed view in hours
      cpo_profiles_x_tick_format, _x_tick_rotation, _x_grid, _x_minor_ticks, _x_minor_grid:
                                   x-axis formatting, as the tour_profiles_ keys of the same name
      cpo_profiles_figure_size_mm: optional [width, height]; height ~ = automatic. Set = exported
                                   at exactly this size
      cpo_profiles_plot_window_mm: optional {left, width, height} of a panel's plot window in mm
                                   (the axes rectangle); the same values in tour_profiles_plot_window_mm
                                   give both figures the same window. A height changes the figure height
      cpo_profiles_font_sizes:     optional {axis_label, ticks, legend, title} in pt
      cpo_profiles_line_widths:    optional {kpis, grid, axes} in pt
      cpo_profiles_capacity_lines: true (default) / false - horizontal lines at the installed numbers / power
      cpo_profiles_kpi_styles:     optional {kpi: {color, linestyle, label, axis_color}}; label = legend
                                   name, axis_color = color of the description of the KPI's y-axis
                                   (stacked areas: color and label only)
      cpo_profiles_y_limits:       optional {utilization, chargers, power}: [lower, upper] of that
                                   y-axis, either may be ~ (default: 0 to the automatic top)
      cpo_profiles_y_tick_step:    optional {utilization, chargers, power}: tick spacing of that y-axis
      cpo_profiles_power_exponent: 0 (default, kW) ... 6: the power axis shows 10^exponent kW (3 = MW);
                                   power limits and tick spacing are then given in that unit
      cpo_profiles_axis_labels:    optional {utilization, chargers, power}: y-axis descriptions
                                   (chargers = the axis of the charger counts and parking spots)
      cpo_profiles_legend_order:   optional list of KPIs and 'installed' (the capacity lines' entry):
                                   order of the legend entries; default = order of cpo_profiles_kpis
      cpo_profiles_legend_location: 'bottom' (default) or 'top'
      cpo_profiles_legend_rows:    optional number of legend rows (default: 3 columns)
      -> cpo_profiles.svg / .pdf in output_folder
    """
    pa = params_analysis or {}
    run_folder = pa['output_folder']
    agent_ids = pa.get('cpo_profiles_agent_ids') or []
    if not agent_ids:
        print("plot_cpo_profiles: set cpo_profiles_agent_ids (a list of AgentIDs or 'auto')")
        return
    kpis = pa.get('cpo_profiles_kpis') or list(_CPO_KPIS)
    unknown = [k for k in kpis if k not in _CPO_KPIS]
    if unknown:
        raise ValueError(f"cpo_profiles_kpis: unknown KPIs {unknown}. Valid: {list(_CPO_KPIS)}")
    fonts = {'axis_label': 10, 'ticks': 9, 'legend': 8, 'title': 10}
    given = pa.get('cpo_profiles_font_sizes') or {}
    unknown = [k for k in given if k not in fonts]
    if unknown:
        raise ValueError(f"cpo_profiles_font_sizes: unknown keys {unknown}. Valid: {list(fonts)}")
    fonts.update({k: v for k, v in given.items() if v is not None})
    widths = {'kpis': 1.0, 'grid': 0.5, 'axes': None}
    given = pa.get('cpo_profiles_line_widths') or {}
    unknown = [k for k in given if k not in widths]
    if unknown:
        raise ValueError(f"cpo_profiles_line_widths: unknown keys {unknown}. Valid: {list(widths)}")
    widths.update({k: v for k, v in given.items() if v is not None})
    kpi_styles = pa.get('cpo_profiles_kpi_styles') or {}
    unknown = [k for k in kpi_styles if k not in _CPO_KPIS]
    if unknown:
        raise ValueError(f"cpo_profiles_kpi_styles: unknown KPIs {unknown}. Valid: {list(_CPO_KPIS)}")
    for k, style in kpi_styles.items():
        if isinstance(style, dict) and style.get('linestyle') is not None and _CPO_KPIS[k][3] is None:
            raise ValueError(f"cpo_profiles_kpi_styles.{k}: a stacked area has no linestyle - set color and / or label")
        if not isinstance(style, dict) or set(style) - {'color', 'linestyle', 'label', 'axis_color'}:
            raise ValueError(f"cpo_profiles_kpi_styles.{k} must be a mapping with color, linestyle, label and / or axis_color, "
                             f"got {style}")
    kpi_color = {k: (kpi_styles.get(k) or {}).get('color') or _CPO_KPIS[k][2] for k in kpis}
    kpi_linestyle = {k: (kpi_styles.get(k) or {}).get('linestyle') or _CPO_KPIS[k][3] for k in kpis}
    kpi_label = {k: (kpi_styles.get(k) or {}).get('label') or _CPO_KPIS[k][1] for k in kpis}
    legend_location = pa.get('cpo_profiles_legend_location', 'bottom')
    if legend_location not in ('bottom', 'top'):
        raise ValueError(f"cpo_profiles_legend_location must be 'bottom' or 'top', got {legend_location!r}")
    axis_labels_given = pa.get('cpo_profiles_axis_labels') or {}
    unknown = [k for k in axis_labels_given if k not in _CPO_AXES] if isinstance(axis_labels_given, dict) else None
    if unknown is None or unknown:
        raise ValueError(f"cpo_profiles_axis_labels must be a mapping with the keys {list(_CPO_AXES)}, "
                         f"got {axis_labels_given}")
    legend_order = pa.get('cpo_profiles_legend_order') or []
    unknown = ([k for k in legend_order if k not in _CPO_KPIS and k != 'installed']
               if isinstance(legend_order, (list, tuple)) else None)
    if unknown is None or unknown:
        raise ValueError(f"cpo_profiles_legend_order must be a list of KPIs and / or 'installed', got {legend_order} "
                         f"(unknown: {unknown}). Valid: {list(_CPO_KPIS) + ['installed']}")
    legend_order = list(legend_order)
    plot_window = _profile_plot_window(pa.get('cpo_profiles_plot_window_mm'), 'cpo_profiles_plot_window_mm')
    y_tick_step = pa.get('cpo_profiles_y_tick_step') or {}
    if not isinstance(y_tick_step, dict) or set(y_tick_step) - set(_CPO_AXES):
        raise ValueError(f"cpo_profiles_y_tick_step must be a mapping with the keys {list(_CPO_AXES)}, got {y_tick_step}")
    for name, step in y_tick_step.items():
        if step is not None and not (isinstance(step, (int, float)) and not isinstance(step, bool) and step > 0):
            raise ValueError(f"cpo_profiles_y_tick_step.{name} must be a positive number (or ~ = automatic), got {step!r}")
    power_exponent = pa.get('cpo_profiles_power_exponent', 0)
    if isinstance(power_exponent, bool) or not isinstance(power_exponent, int) or not 0 <= power_exponent <= 6:
        raise ValueError(f"cpo_profiles_power_exponent must be a whole number from 0 (kW) to 6, e.g. 3 = 10^3 kW "
                         f"(MW), got {power_exponent!r}")
    power_scale = 10.0 ** power_exponent
    y_limits = pa.get('cpo_profiles_y_limits') or {}
    if not isinstance(y_limits, dict) or set(y_limits) - set(_CPO_AXES):
        raise ValueError(f"cpo_profiles_y_limits must be a mapping with the keys {list(_CPO_AXES)}, got {y_limits}")
    for name, limits in y_limits.items():
        if limits is None:
            continue
        if not (isinstance(limits, (list, tuple)) and len(limits) == 2
                and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in limits)
                and (None in limits or limits[0] < limits[1])):
            raise ValueError(f"cpo_profiles_y_limits.{name} must be [lower, upper] with lower < upper "
                             f"(either may be ~ = automatic), got {limits}")
    capacity_lines = pa.get('cpo_profiles_capacity_lines', True)
    if not isinstance(capacity_lines, bool):
        raise ValueError(f"cpo_profiles_capacity_lines must be true or false, got {capacity_lines!r}")
    step_given = pa.get('cpo_profiles_x_tick_step')
    if step_given is not None and not (isinstance(step_given, (int, float)) and step_given > 0):
        raise ValueError(f"cpo_profiles_x_tick_step must be a positive number of hours, got {step_given!r}")
    size_mm = pa.get('cpo_profiles_figure_size_mm')
    if size_mm is not None and not (isinstance(size_mm, (list, tuple)) and len(size_mm) == 2 and size_mm[0]):
        raise ValueError(f"cpo_profiles_figure_size_mm must be [width, height] in mm (height may be ~), got {size_mm}")

    sites = _load_cpo_sites(run_folder, float(pa.get('power_factor_site', 1.0)))
    if agent_ids == 'auto':
        n_auto = int(pa.get('cpo_profiles_n_auto', 1))
        if not 1 <= n_auto <= 3:
            raise ValueError(f"cpo_profiles_n_auto must be 1, 2 or 3, got {n_auto}")
        df = _load_cpo_series(run_folder, parking='parking_spots' in kpis)
        agent_ids = _auto_select_cpos(df, sites, n_auto)
        df = df[df['AgentID'].isin(agent_ids)]
    else:
        agent_ids = [int(a) for a in agent_ids]
        df = _load_cpo_series(run_folder, agent_ids, parking='parking_spots' in kpis)
    labels = pa.get('cpo_profiles_labels')
    if labels is False:
        labels = [''] * len(agent_ids)                  # no panel titles
    elif not labels:
        labels = [f"CPO {a}" for a in agent_ids]
    if len(labels) < len(agent_ids):
        raise ValueError(f"cpo_profiles_labels has {len(labels)} entries for {len(agent_ids)} CPOs")
    dt = float((params or {}).get('dt', 30))
    power_shown = any(_CPO_KPIS[k][0] == 'power' for k in kpis)
    installed_power = (_load_cpo_installed_power(run_folder, agent_ids)
                       if 'utilization_power' in kpis or (capacity_lines and power_shown) else {})
    area_kpis = [k for k in kpis if _CPO_KPIS[k][3] is None]
    if area_kpis:
        df = df.merge(_load_cpo_type_power(run_folder, agent_ids), on=['AgentID', 'Step'], how='left')

    # One series per CPO, on the x-axis shared by all panels.
    panels = []
    for agent_id, label in zip(agent_ids, labels):
        g = df[df['AgentID'] == agent_id]
        if g.empty or agent_id not in sites.index:
            print(f"plot_cpo_profiles: CPO {agent_id} not in {run_folder}")
            continue
        site = sites.loc[agent_id].copy()
        hours = g['Step'].to_numpy(dtype=float) * dt / 3600.0
        x = hours - np.floor(hours[0] / 24.0) * 24.0       # 0 = midnight before the first logged step
        in_use = {t: np.clip(site[f'n_{t}'] - g[f'free_{t}'].to_numpy(dtype=float), 0, None) for t in _CPO_CHARGER_TYPES}
        n_installed = sum(site[f'n_{t}'] for t in _CPO_CHARGER_TYPES)
        power = g['current_charging_power'].to_numpy(dtype=float)
        power_limit = min(site['site_power'], installed_power.get(agent_id, np.inf))
        site['power_limit'] = power_limit
        series = {
            'utilization_time': 100.0 * sum(in_use.values()) / n_installed if n_installed else np.zeros(len(g)),
            'utilization_power': 100.0 * power / power_limit if power_limit > 0 else np.zeros(len(g)),
            'site_power': power,
            **{f'chargers_{t}': in_use[t] for t in _CPO_CHARGER_TYPES},
            **{k: g[k].to_numpy(dtype=float) for k in area_kpis},
        }
        if 'parking_spots' in kpis:
            if not np.isfinite(site['n_parking']):
                raise ValueError(f"KPI parking_spots: cpo_property_log has no n_parking_spots for CPO {agent_id}")
            series['parking_spots'] = np.clip(site['n_parking'] - g['parking_spots_available'].to_numpy(dtype=float), 0, None)
        print(f"plot_cpo_profiles: CPO {agent_id} - " + ', '.join(f"{int(site[f'n_{t}'])} {t.upper()}" for t in ('mcs', 'ccs', 'lpc'))
              + f", site power limit {power_limit:.0f} kW; mean time utilization {series['utilization_time'].mean():.1f} %, "
              f"mean power utilization {series['utilization_power'].mean():.1f} %, peak site power {power.max():.0f} kW"
              + (f"; {int(site['n_parking'])} parking spots, mean {series['parking_spots'].mean():.1f} / peak "
                 f"{series['parking_spots'].max():.0f} in use" if 'parking_spots' in kpis else ''))
        panels.append((label, x, series, site))
    if not panels:
        return

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": TIMES_FONT_FAMILIES,
        "axes.labelsize": fonts['axis_label'], "xtick.labelsize": fonts['ticks'],
        "ytick.labelsize": fonts['ticks'], "legend.fontsize": fonts['legend'],
    })
    # y-axes in the order their first KPI is listed; an axis with a single KPI takes its color.
    axis_order = list(dict.fromkeys(_CPO_KPIS[k][0] for k in kpis))
    axis_kpis = {name: [k for k in kpis if _CPO_KPIS[k][0] == name] for name in axis_order}
    # Description of a y-axis: the axis_color of the first KPI on it that sets one, else the
    # color of its only KPI / black; tick labels, tick marks and axis lines keep the frame's color.
    axis_color = {name: kpi_color[members[0]] if len(members) == 1 else 'black' for name, members in axis_kpis.items()}
    for name, members in axis_kpis.items():
        chosen = [kpi_styles[k]['axis_color'] for k in members if (kpi_styles.get(k) or {}).get('axis_color') is not None]
        if chosen:
            axis_color[name] = chosen[0]
    axis_label = dict(_CPO_AXES)
    if power_exponent:
        axis_label['power'] = f"Site power in 10$^{{{power_exponent}}}$ kW"
    if 'parking_spots' in kpis:
        axis_label['chargers'] = ('Chargers and parking spots in use' if len(axis_kpis['chargers']) > 1
                                  else 'Parking spots in use')
    axis_label.update({name: str(text) for name, text in axis_labels_given.items() if text is not None})
    axis_top = {'utilization': 100.0}
    if 'chargers' in axis_order:
        # the largest installed number among the shown counts, so a full site / lot reaches the
        # top; with capacity lines a little headroom keeps the highest line off the frame
        axis_top['chargers'] = max(max(_cpo_installed(panel[3], k) for k in axis_kpis['chargers']) for panel in panels)
        axis_top['chargers'] = max(axis_top['chargers'], 1.0) * (1.06 if capacity_lines else 1.0)
    if 'power' in axis_order:
        peak = max(max(panel[2]['site_power'].max(), sum(panel[2][k] for k in area_kpis).max() if area_kpis else 0.0)
                   for panel in panels)
        if capacity_lines:
            # headroom above the limit, so its line does not fall onto the highest count line of
            # the chargers axis (both would otherwise sit just below the frame)
            peak = max(peak, max(panel[3]['power_limit'] for panel in panels) * 1.15)
        magnitude = 10.0 ** np.floor(np.log10(max(peak, 1.0)))
        # rounded up to half a decade, with the limit line to a tenth (the limit is far above
        # the peak at most sites, so a coarse step would flatten the power curve further)
        rounding = magnitude / (10.0 if capacity_lines else 2.0)
        axis_top['power'] = max(np.ceil(peak / rounding) * rounding, 100.0) / power_scale
    x_lo = min(panel[1][0] for panel in panels)
    x_hi = max(panel[1][-1] for panel in panels) + dt / 3600.0
    x_lo, x_hi = _profile_x_limits(pa.get('cpo_profiles_x_limits'), 'cpo_profiles_x_limits', True, x_lo, x_hi)
    tick_step = float(step_given) if step_given else _profile_auto_time_step(x_hi - x_lo)

    auto_height = 2.4 * len(panels) + 0.6
    figsize = (size_mm[0] / 25.4, size_mm[1] / 25.4 if size_mm[1] else auto_height) if size_mm else (7.8, auto_height)
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (label, x, series, site) in zip(axes, panels):
        # First axis on the left, the others on the right, each further out than the last.
        for pos, name in enumerate(axis_order):
            axis = ax if pos == 0 else ax.twinx()
            if pos > 1:
                axis.spines['right'].set_position(('axes', 1.0 + 0.12 * (pos - 1)))
            areas = [k for k in axis_kpis[name] if k in area_kpis]
            scale = power_scale if name == 'power' else 1.0     # power in 10^power_exponent kW
            if areas:
                # Stacked areas, first listed at the bottom. Their axis goes below the others
                # and carries the background, so the areas stay behind every line.
                axis.stackplot(x, [series[k] / scale for k in areas], colors=[kpi_color[k] for k in areas],
                               step='post', linewidth=0, zorder=2)
                if axis is not ax:
                    axis.set_zorder(ax.get_zorder() - 1)
                    axis.patch.set_visible(True)
                    ax.patch.set_visible(False)
            for k in axis_kpis[name]:
                if k in area_kpis:
                    continue
                # counts change in whole steps and hold until the next logged step
                axis.plot(x, series[k] / scale, color=kpi_color[k], linewidth=widths['kpis'], linestyle=kpi_linestyle[k],
                          drawstyle='steps-post', zorder=3 + len(kpis) - kpis.index(k))
            y_lo, y_hi = (list(y_limits.get(name) or []) + [None, None])[:2]
            axis.set_ylim(0.0 if y_lo is None else y_lo, axis_top[name] if y_hi is None else y_hi)
            if y_tick_step.get(name) is not None:
                axis.yaxis.set_major_locator(MultipleLocator(float(y_tick_step[name])))
            elif name == 'chargers':
                axis.yaxis.set_major_locator(MaxNLocator(integer=True))
            if name == 'chargers':
                if capacity_lines:
                    for k in axis_kpis[name]:
                        axis.axhline(_cpo_installed(site, k), color=kpi_color[k], linewidth=widths['kpis'],
                                     linestyle=(0, (4, 2)), zorder=3)
            if name == 'power' and capacity_lines:
                axis.axhline(site['power_limit'] / scale, color=kpi_color.get('site_power', 'black'), linewidth=widths['kpis'],
                             linestyle=(0, (4, 2)), zorder=3)
            axis.set_ylabel(axis_label[name], color=axis_color[name], fontsize=fonts['axis_label'])
            if widths['axes'] is not None:
                for spine in axis.spines.values():
                    spine.set_linewidth(widths['axes'])
                axis.tick_params(axis='both', width=widths['axes'])
        ax.set_title(label, fontsize=fonts['title'], loc='left')
        ax.grid(True, axis='y', linestyle='--', linewidth=widths['grid'], alpha=0.6, zorder=1)
    axes[-1].set_xlim(x_lo, x_hi)
    x_format = _profile_x_format(pa, 'cpo_profiles')
    _profile_time_ticks(axes[-1], tick_step, x_lo, x_hi, full_time=x_format['full_time'])
    axes[-1].set_xlabel('Time of day' if x_format['full_time'] else 'Hour of day')
    _profile_x_apply(axes, x_format, widths)

    legend_entries = {k: Patch(facecolor=kpi_color[k], label=kpi_label[k]) if k in area_kpis else
                         Line2D([0], [0], color=kpi_color[k], linewidth=widths['kpis'], linestyle=kpi_linestyle[k],
                                label=kpi_label[k]) for k in kpis}
    if capacity_lines and ('chargers' in axis_order or 'power' in axis_order):
        legend_entries['installed'] = Line2D([0], [0], color='black', linewidth=widths['kpis'], linestyle=(0, (4, 2)),
                                             label='Installed')
    # entries named in cpo_profiles_legend_order first, the others after them in their usual order
    legend_handles = [legend_entries[k] for k in dict.fromkeys(legend_order + list(legend_entries)) if k in legend_entries]
    rows_wanted = pa.get('cpo_profiles_legend_rows')
    legend_cols = int(np.ceil(len(legend_handles) / int(rows_wanted))) if rows_wanted else min(3, len(legend_handles))
    _profile_legend_and_save(fig, legend_handles, legend_cols, legend_location == 'top',
                             os.path.join(pa['output_folder'], 'cpo_profiles'), size_mm,
                             'plot_cpo_profiles', 'cpo_profiles_legend_rows', plot_window, 'cpo_profiles_plot_window_mm')
