"""Plots comparing the runs of a batch: one bar or box per scenario (groups_to_include)."""
import os
import sys
import ast
import difflib
import textwrap

import numpy as np
import yaml
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# plot_style selects the matplotlib backend, so it is imported before pyplot
from postprocessing.plot_style import (
    TUM_ORANGE,
    annotation_fontsize,
    font_rcparams,
    legend_spacing,
    place_lever_legend,
    save_svg_and_pdf,
    show_as_saved,
    with_figure_size_mm,
    ylabel_text,
)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, FuncFormatter, MultipleLocator


# ── Scenario groups and electrification shares ────────────────────────────────

def _with_constant_share(df, pa):
    """df with share_electrified filled from share_electrified_constant (YAML) when the batch
    did not vary the electrification share, so the column is missing or empty - every run then
    belongs to that one share. Unchanged when the column has values or the key is not set."""
    constant = (pa or {}).get('share_electrified_constant')
    if 'share_electrified' in df.columns and not df['share_electrified'].isna().all():
        return df
    if constant is None:
        print("NOTE: no electrification share in the batch results (the batch does not vary n_bet / "
              "bet_share_electrified) - set share_electrified_constant, e.g. 0.15")
        return df
    if isinstance(constant, bool) or not isinstance(constant, (int, float)) or not 0 < constant <= 1:
        raise ValueError(f"share_electrified_constant must be a fraction in (0, 1], e.g. 0.15, got {constant!r}")
    df = df.copy()
    df['share_electrified'] = float(constant)
    return df


def _share_labels(pa, shares):
    """Block labels under the x-axis of the per-share plots, from share_block_label (YAML):
    a format string with {share} = the electrification share in % (e.g. '{share:g} % electrified',
    the built-in default), or a mapping share fraction -> name (e.g. {0.1: 'pessimistic
    electrification'}; a share without an entry gets the default text)."""
    spec = (pa or {}).get('share_block_label')
    default = '{share:g} % electrified'
    if isinstance(spec, dict):
        names = {float(k): str(v) for k, v in spec.items()}
        return [next((name for key, name in names.items() if np.isclose(key, share)),
                     default.format(share=share * 100)) for share in shares]
    return [str(spec or default).format(share=share * 100) for share in shares]


def _build_group_label(row, group_cols, legend_labels=None):
    """Create a short human-readable label from the non-trivial group-key columns.

    legend_labels: optional dict mapping column names to {value: display_name} dicts,
    as configured under 'legend_labels' in postprocessing_parameters.yaml. When a
    mapping is found for a column, only the display name is used (column name omitted).
    """
    parts = []
    for col in group_cols:
        val = row[col]
        if pd.isna(val) if not isinstance(val, (list, dict)) else False:
            continue
        col_labels = (legend_labels or {}).get(col, {})
        # Try exact match, then string match for yaml keys that may be strings
        display = col_labels.get(val) or col_labels.get(str(val))
        if display is not None:
            parts.append(str(display))
        else:
            parts.append(f"{col}={val}")
    return ", ".join(parts) if parts else "default"


def _add_vehicle_scalar_columns(df):
    """Lift the scalar parameters nested inside the `vehicles` batch parameter (e.g.
    battery_energy_netto) into columns of their own, so they can act as group dimensions.

    `vehicles` is a per-vehicle-type dict of overrides, which _build_group_label never puts into
    a label (it is a non-parameter column in every batch plot), so a batch that varies only the
    battery capacity has no varying column at all unless it is lifted out here. Vector overrides
    (charging_power_max & co.) are skipped - only scalars become group dimensions. Columns the
    csv already carries win (relative_trip_time_loss.csv writes battery_energy_netto itself).
    Read back from a csv the dict is a string, so it is literal_eval'd first; new columns are
    added in sorted order to keep the resulting group labels stable across runs.
    """
    if 'vehicles' not in df.columns:
        return df

    def _scalars(v):
        try:
            d = ast.literal_eval(v) if isinstance(v, str) else v
        except (ValueError, SyntaxError):
            return {}
        if not isinstance(d, dict):
            return {}
        return {k: val for vtype_params in d.values() if isinstance(vtype_params, dict)
                for k, val in vtype_params.items() if not isinstance(val, (list, dict))}

    vehicle_scalars = df['vehicles'].apply(_scalars)
    scalar_cols = sorted(set().union(*vehicle_scalars.apply(lambda d: d.keys())) if len(df) else set())
    df = df.copy()
    for col in scalar_cols:
        if col not in df.columns:
            df[col] = vehicle_scalars.apply(lambda d: d.get(col))
    return df


def _align_group_keys(group_keys, key_to_label, key_to_style, groups_in_data, df):
    """Rewrite configured groups_to_include keys to the data's spelling where they differ only
    by parameters that are constant in this batch.

    Group labels only list parameters that vary across the batch (see _build_group_label), so
    a key written for a batch where e.g. mcs_power_max varied ('mcs_power_max=1000.0,
    bet_planning_logic=...') never matches a batch where every run has mcs_power_max=1000.0
    and the label starts at 'bet_planning_logic=...'. Such a key is matched after dropping
    the 'col=value' tokens of columns that are constant in df at exactly that value, so one
    groups_to_include block serves both batches. Returns the aligned
    (group_keys, key_to_label, key_to_style); keys that match verbatim are left untouched.
    """
    if not group_keys or df is None:
        return group_keys, key_to_label, key_to_style
    constant_tokens = []
    for col in df.columns:
        if col == '_group_label':
            continue
        # nunique(dropna=False): a column that's NaN for some rows and a single value for the
        # rest (e.g. bet_booking_logic, set only on reservation runs) is NOT constant - it's
        # exactly the thing that distinguishes those runs' group key, and stripping it here
        # would corrupt every groups_to_include key that legitimately mentions it.
        if df[col].notna().all() and df[col].astype(str).nunique() == 1:
            constant_tokens.append(f"{col}={df[col].iloc[0]}")

    aligned_keys, aligned_label, aligned_style = [], dict(key_to_label), dict(key_to_style)
    for key in group_keys:
        new_key = key
        if key not in groups_in_data:
            stripped = key
            for token in constant_tokens:
                stripped = stripped.replace(f"{token}, ", "").replace(f", {token}", "")
            if stripped != key and stripped in groups_in_data:
                new_key = stripped
                print(f"groups_to_include entry {key!r} matched as {new_key!r} "
                      f"(constant parameters dropped from the label)")
                if key in aligned_label:
                    aligned_label[new_key] = aligned_label.pop(key)
                if key in aligned_style:
                    aligned_style[new_key] = aligned_style.pop(key)
        aligned_keys.append(new_key)
    return aligned_keys, aligned_label, aligned_style


def _parse_groups_to_include(pa):
    """Parse groups_to_include from params_analysis.

    Supports three YAML formats:
      list:   groups_to_include: ['key1', 'key2']
                -> labels auto-generated, default colors
      string: groups_to_include: {key1: 'Label A', key2: 'Label B'}
                -> custom labels, default colors
      dict:   groups_to_include:
                key1:
                  label: 'Label A'
                  color: '#64A0C8'
                  linestyle: '-'
                  marker: 'o'
                -> custom labels and per-group color / linestyle / marker

    Returns (group_keys, key_to_label, key_to_style) where key_to_style maps
    a group key to a (color, linestyle, marker, hatch, values_inside) tuple for entries that
    specify at least one of those (values_inside: the bar charts write the lever's value
    labels inside its bars instead of above them, e.g. for the tallest lever).
    """
    raw = (pa or {}).get('groups_to_include') or []
    if isinstance(raw, dict):
        key_to_label = {}
        key_to_style = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                key_to_label[k] = v.get('label', '')
                color = v.get('color')
                linestyle = v.get('linestyle')
                marker = v.get('marker')
                hatch = v.get('hatch')          # bar / box charts: e.g. '////', '\\\\', '..'; drawn in white
                values_inside = bool(v.get('values_inside', False))   # bar charts: value label inside the bar
                if color or linestyle or marker or hatch or values_inside:
                    key_to_style[k] = (color, linestyle, marker, hatch, values_inside)
            else:
                key_to_label[k] = v
        return list(raw.keys()), key_to_label, key_to_style
    return list(raw), {}, {}


def _drop_ice_baseline_rows(df, params):
    """Drop diesel/ICE baseline runs from a batch df, identified via vehicle_profile_shares.

    A run is an ICE baseline when every profile with a nonzero share has powertrain_type
    'ice' in its vehicle YAML (params['truck_profiles_path']) - same rule as
    postprocessing_calculations._is_diesel_run. ICE runs never charge, so they only add
    flat-zero utilization lines, and because they differ in vehicle_profile_shares /
    transform_cp_to_parking they'd push those columns into the group keys, which then no
    longer match groups_to_include.
    """
    if 'vehicle_profile_shares' not in df.columns:
        return df
    import ast
    profiles_path = (params or {}).get('truck_profiles_path') or 'config/vehicle/'
    powertrain_cache = {}

    def _powertrain(profile):
        if profile not in powertrain_cache:
            path = os.path.join(profiles_path, f"{profile}.yaml")
            powertrain_cache[profile] = None
            if os.path.exists(path):
                with open(path) as f:
                    powertrain_cache[profile] = (yaml.safe_load(f) or {}).get('powertrain_type')
        return powertrain_cache[profile]

    def _is_ice(shares):
        try:
            shares = ast.literal_eval(shares) if isinstance(shares, str) else shares
        except (ValueError, SyntaxError):
            return False
        if not isinstance(shares, dict):
            return False
        active = [p for p, share in shares.items() if share and float(share) > 0]
        return bool(active) and all(_powertrain(p) == 'ice' for p in active)

    return df[~df['vehicle_profile_shares'].apply(_is_ice)]


def _select_lever_groups(df, pa, x_col, metric_cols, plot_name):
    """Shared prologue of the per-lever batch plots: rows with a share, one group label per
    parameter set (metric_cols never form part of it), groups_to_include order / labels /
    styles applied, relative_trip_time_loss_exclude_groups removed. Returns
    (df, groups, key_to_label, key_to_style) or None when nothing is left."""
    if x_col not in df.columns or df[x_col].isna().all():
        print(f"{plot_name}: no {x_col} in the batch csv")
        return None
    # Diesel baseline rows are no lever; they would also
    # push vehicle_profile_shares & co. into the group keys.
    if 'is_diesel' in df.columns:
        df = df[~df['is_diesel'].fillna(False).astype(bool)]
    # battery_energy_netto & co. live inside the `vehicles` dict - lift them so levers that
    # differ only there (battery size) form groups of their own
    df = _add_vehicle_scalar_columns(df)
    exclude_cols = set(metric_cols) | {x_col}
    group_cols = [c for c in df.columns if c not in exclude_cols and df[c].nunique(dropna=False) > 1]
    legend_labels = pa.get('legend_labels') or {}
    df = df.dropna(subset=[x_col]).copy()
    df['_group_label'] = (df.apply(lambda r: _build_group_label(r, group_cols, legend_labels), axis=1)
                          if group_cols else 'all runs')
    groups = list(df['_group_label'].unique())
    print("Available groups:")
    for g in groups:
        print(f"  {g!r}")
    group_keys, key_to_label, key_to_style = _parse_groups_to_include(pa)
    group_keys, key_to_label, key_to_style = _align_group_keys(group_keys, key_to_label, key_to_style, groups, df)
    if group_keys:
        for g in group_keys:
            if g not in groups:
                print(f"WARNING: groups_to_include entry not found in data: {g!r}")
        groups = [g for g in group_keys if g in groups]
    exclude_group_keys = pa.get('relative_trip_time_loss_exclude_groups') or []
    groups = [g for g in groups if g not in exclude_group_keys]
    df = df[df['_group_label'].isin(groups)]
    if df.empty or not groups:
        print(f"{plot_name}: no runs left after the groups_to_include selection")
        return None
    return df, groups, key_to_label, key_to_style


def _select_shares(df, x_col, requested):
    """Shares to plot: every share in df, or the closest available one to each requested value."""
    available = sorted(df[x_col].unique())
    if requested is None:
        return available
    if not isinstance(requested, (list, tuple)):
        requested = [requested]
    return sorted({min(available, key=lambda a: abs(a - float(r))) for r in requested})


# ── Grouped bar and box charts (one block per share, one bar / box per scenario) ───

def _group_color_and_hatch(key_to_style, groups, gi, palette):
    """Colour and hatch of lever gi for the bar / box charts: the YAML colour or the palette
    default; the YAML hatch if one is given, otherwise an automatic hatch for a lever that
    repeats the colour of an earlier lever (so that bars stay distinguishable)."""
    def _color(k, g):
        return (key_to_style.get(g) or (None,))[0] or palette[k % len(palette)]
    color = _color(gi, groups[gi])
    style = key_to_style.get(groups[gi]) or ()
    hatch = style[3] if len(style) > 3 and style[3] else None
    if hatch is None:
        n_same = sum(_color(k, g) == color for k, g in enumerate(groups[:gi]))
        hatch = [None, '////', 'xxxx', '....'][min(3, n_same)]
    return color, hatch


def _draw_grouped_share_bars(groups, shares, values, key_to_label, key_to_style, y_label,
                             annotate, value_fmt, ylim, full_path, reference_values=None,
                             reference_label=None, ax=None, show_xticklabels=True, show_legend=True,
                             share_labels=None, pa=None, ystep=None, figsize=None, legend_cfg_prefix=None):
    """One block per share, the levers side by side inside it; the share under each block, the
    levers in a legend inside the axes - or, with bar_lever_labels: 'axis' (YAML), every lever's
    label under its own bar and no lever legend. values[gi, si] in display units. reference_values (same
    shape) draws an orange marker across every bar at that value, e.g. the diesel counterpart,
    with reference_label as an extra legend entry.

    ax: draw onto this existing Axes instead of creating a new figure (e.g. one row of a
    combined multi-panel figure) - the caller then owns saving/showing the figure. show_xticklabels
    / show_legend let such a caller suppress the per-block share labels (e.g. a panel stacked
    directly above another that shares the same share axis) and/or this axes' own legend (e.g.
    when the caller draws one shared legend for several panels instead). Returns legend_handles
    either way, so a caller with show_legend=False can still build its own legend from them.
    """
    plt.rcParams.update(font_rcparams(pa, axes=10, ticks=(10, 10), legend=9))
    tum_blues = ['#0065BD', '#003359', '#64A0C8', '#005293']
    n_groups, n_shares = len(groups), len(shares)
    width = 0.8 / n_groups
    block_x = np.arange(n_shares)
    group_labels = [key_to_label.get(g) or g for g in groups]
    # bar_lever_labels (YAML): 'legend' = levers in a legend, the share under each block;
    # 'axis' = every lever's label under its own bar, no lever legend.
    lever_labels = (pa or {}).get('bar_lever_labels') or 'legend'
    if lever_labels not in ('legend', 'axis'):
        raise ValueError(f"bar_lever_labels must be 'legend' or 'axis', got {lever_labels!r}")
    levers_on_axis = lever_labels == 'axis'
    label_rotation = (pa or {}).get('bar_lever_label_rotation', 45)
    if isinstance(label_rotation, bool) or not isinstance(label_rotation, (int, float)) or not 0 <= label_rotation <= 90:
        raise ValueError(f"bar_lever_label_rotation must be an angle from 0 to 90, got {label_rotation!r}")
    if levers_on_axis:
        show_legend = show_legend and reference_values is not None     # only the reference marker is left
    owns_fig = ax is None
    if owns_fig:
        default_size = (max(5.5, 0.4 * n_groups * n_shares + 1.5), 5.0 if levers_on_axis else 3.9)
        # figsize: [width, height] in inches, either entry None/~ for the default
        size = tuple(v if v else d for v, d in zip(figsize or (None, None), default_size))
        fig, ax = plt.subplots(figsize=size)
    else:
        fig = ax.figure
    # y-range first: the value labels need to know where the top of the axes is.
    y_lo, y_hi = tuple(ylim) if ylim is not None else (None, None)
    if y_hi is None:
        # No fixed upper limit: headroom above the tallest bar - enough for the legend when it
        # sits inside these axes, just enough for the value labels otherwise.
        plotted = [values] + ([reference_values] if reference_values is not None else [])
        finite = np.concatenate([p[np.isfinite(p)] for p in plotted])
        if finite.size:
            top, bottom = float(finite.max()), min(0.0, float(finite.min()))
            y_hi = top + (0.45 if show_legend else 0.15) * (top - bottom) if top > bottom else 1.0
            if y_lo is None:
                y_lo = bottom * 1.1 if bottom < 0 else 0.0
    if y_lo is None or y_hi is None:
        y_lo, y_hi = ax.get_ylim()
    span = y_hi - y_lo
    if ystep:
        # fixed tick step in display units (e.g. 5 = every 5 %-pts); the grid follows the ticks
        ax.yaxis.set_major_locator(MultipleLocator(float(ystep)))
    # Value labels are written vertically (they then fit the width of a narrow bar); a label that
    # has no room above its bar goes inside the bar instead. Label length in data units from the
    # font size and the axes height in points (before tight_layout, which only shifts things a little).
    label_fontsize = annotation_fontsize(pa)
    axes_height_pt = max(ax.get_position().height * fig.get_figheight() * 72.0, 1.0)

    def _label_extent(text):
        return (0.62 * label_fontsize * len(text) + 5.0) / axes_height_pt * span

    legend_handles = []
    above_labels = []
    for si, share in enumerate(shares):
        for gi, group in enumerate(groups):
            color, hatch = _group_color_and_hatch(key_to_style, groups, gi, tum_blues)
            xpos = block_x[si] + (gi - (n_groups - 1) / 2) * width
            ax.bar(xpos, values[gi, si], width=width, color=color, edgecolor='white',
                   linewidth=0.4, hatch=hatch, zorder=3)
            if si == 0:
                legend_handles.append(Patch(facecolor=color, hatch=hatch, edgecolor='white',
                                            linewidth=0.4, label=group_labels[gi]))
            if annotate and np.isfinite(values[gi, si]):
                v = values[gi, si]
                text = value_fmt.format(v)
                style = key_to_style.get(group) or ()
                wants_inside = len(style) > 4 and style[4]        # groups_to_include: values_inside
                fits_inside = v - max(y_lo, 0.0) >= _label_extent(text)
                if v < 0:                                         # under a negative bar
                    offset, va, color_txt = -2, 'top', '#333333'
                elif fits_inside and (wants_inside or v + _label_extent(text) > y_hi):
                    offset, va, color_txt = -2, 'top', 'white'    # inside the bar: asked for, or no room above
                else:
                    offset, va, color_txt = 2, 'bottom', '#333333'
                bbox, dx = None, 0.0
                if color_txt == 'white' and hatch:
                    # Inside a hatched bar the white hatch lines run through the white digits, so
                    # the label gets a tight box in the bar's own colour (the text's own bbox: it
                    # follows the label through any later font-size change, e.g. a caller's).
                    # That bbox includes the font's descender space, which after the 90-degree
                    # rotation sits entirely to the right of the digits (digits have no descender),
                    # so the label is nudged right by half the descent (~0.22 em) to put the
                    # digits, not the box, on the bar's centre line.
                    bbox = dict(boxstyle='square,pad=0.15', facecolor=color, edgecolor='none')
                    dx = 0.11 * label_fontsize
                ann = ax.annotate(text, (xpos, v), xytext=(dx, offset), textcoords='offset points',
                                  ha='center', va=va, rotation=90, fontsize=label_fontsize, color=color_txt,
                                  zorder=5, bbox=bbox)
                if va == 'bottom' and fits_inside:
                    above_labels.append((ann, hatch, color))   # may be moved inside if the legend covers it
            if reference_values is not None and np.isfinite(reference_values[gi, si]):
                ax.hlines(reference_values[gi, si], xpos - width / 2, xpos + width / 2,
                          color=TUM_ORANGE, linewidth=1.8, zorder=4)
        if si > 0:
            ax.axvline(block_x[si] - 0.5, color='#B0B0B0', linewidth=0.6, zorder=1)
    if reference_values is not None and np.isfinite(reference_values).any():
        legend_handles.append(Line2D([0], [0], color=TUM_ORANGE, linewidth=1.8,
                                     label=reference_label or 'reference'))

    if levers_on_axis:
        # one tick per bar, labelled with its lever; a rotated label ends at its bar
        bar_x = [block_x[si] + (gi - (n_groups - 1) / 2) * width for si in range(n_shares) for gi in range(n_groups)]
        ax.set_xticks(bar_x)
        slanted = 0 < label_rotation < 90
        ax.set_xticklabels(group_labels * n_shares if show_xticklabels else [], rotation=label_rotation,
                           ha='right' if slanted else 'center', rotation_mode='anchor' if slanted else 'default')
        if n_shares > 1 and show_xticklabels:
            # several shares: the share names move to the top of their block
            for x, text in zip(block_x, share_labels or _share_labels(None, shares)):
                ax.text(x, 0.98, text, transform=ax.get_xaxis_transform(), ha='center', va='top',
                        fontsize=plt.rcParams['xtick.labelsize'], zorder=5)
        legend_handles_shown = legend_handles[n_groups:]
    else:
        ax.set_xticks(block_x)
        ax.set_xticklabels((share_labels or _share_labels(None, shares)) if show_xticklabels else [])
        legend_handles_shown = legend_handles
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, n_shares - 0.5)
    ax.set_ylabel(y_label)
    ax.set_ylim(y_lo, y_hi)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.7, alpha=0.7, zorder=0)
    if owns_fig:
        fig.tight_layout()   # before the legend: its width check needs the axes' final size
    # bar_plot_window_mm (YAML): fixed plot window (axes rectangle) on a canvas of exactly the
    # plot's figure size, so several bar charts line up when stacked. Applied before the value
    # labels are checked against the top of the axes.
    window = (pa or {}).get('bar_plot_window_mm') or {}
    if not isinstance(window, dict) or set(window) - {'left', 'width', 'top', 'height'}:
        raise ValueError(f"bar_plot_window_mm must be a mapping with left, width, top and / or height in mm, got {window}")
    window = {k: v for k, v in window.items() if v is not None}
    for name, value in window.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"bar_plot_window_mm.{name} must be a number of mm (or ~), got {value!r}")
    exact_canvas = bool(window) and owns_fig
    if exact_canvas:
        canvas = ((pa or {}).get('figure_width_in'), (pa or {}).get('figure_height_in'))
        if not all(canvas):
            raise ValueError("bar_plot_window_mm needs a fixed figure size: set the plot's <plot>_figure_size_mm "
                             "[width, height] (or figure_width_in and figure_height_in)")
        fig.set_size_inches(*canvas)
        fig.tight_layout()                               # defaults for the parts not given
        pos = ax.get_position()
        left = window['left'] / 25.4 if 'left' in window else pos.x0 * canvas[0]
        width = window['width'] / 25.4 if 'width' in window else pos.width * canvas[0]
        top = window['top'] / 25.4 if 'top' in window else (1.0 - pos.y1) * canvas[1]
        height = window['height'] / 25.4 if 'height' in window else pos.height * canvas[1]
        ax.set_position([left / canvas[0], (canvas[1] - top - height) / canvas[1], width / canvas[0], height / canvas[1]])
        print(f"bar chart: plot window left {left * 25.4:.1f} mm, width {width * 25.4:.1f} mm, top {top * 25.4:.1f} mm, "
              f"height {height * 25.4:.1f} mm on a {canvas[0] * 25.4:.1f} x {canvas[1] * 25.4:.1f} mm figure")
    leg = (place_lever_legend(ax, fig, legend_handles_shown, pa, legend_cfg_prefix, ylim)
           if show_legend and legend_handles_shown else None)

    if above_labels:
        # A value label above a tall bar that would run into the legend box or past the top of
        # the axes goes inside the bar instead (white, like a label that has no headroom; backed
        # by a solid box on a hatched bar). Checked after the layout, when the legend's position
        # and the final height of the axes are known (long axis labels shrink the axes, so the
        # estimate made before the layout can be too optimistic).
        renderer = fig.canvas.get_renderer()
        legend_box = leg.get_window_extent(renderer) if leg is not None else None
        axes_top = ax.get_window_extent(renderer).y1
        for ann, hatch, color in above_labels:
            label_box = ann.get_window_extent(renderer)
            if label_box.y1 > axes_top or (legend_box is not None and label_box.overlaps(legend_box)):
                ann.xyann = (0.11 * label_fontsize if hatch else 0.0, -2)
                ann.set_va('top')
                ann.set_color('white')
                if hatch:
                    ann.set_bbox(dict(boxstyle='square,pad=0.15', facecolor=color, edgecolor='none'))
    if owns_fig:
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        if exact_canvas:
            # saved at exactly the canvas size (no cropping), so the plot window keeps its place
            fig.canvas.draw()
            box = fig.get_tightbbox(fig.canvas.get_renderer())
            over = {'left': -box.x0, 'bottom': -box.y0, 'right': box.x1 - canvas[0], 'top': box.y1 - canvas[1]}
            cut = [f"{side} by {mm * 25.4:.1f} mm" for side, mm in over.items() if mm * 25.4 > 0.3]
            if cut:
                print(f"WARNING: bar_plot_window_mm: labels reach past the figure edge ({', '.join(cut)}) and are "
                      f"cut off - enlarge the figure size or move / shrink the plot window")
            base = full_path[:-4] if full_path.endswith('.svg') else full_path
            for ext in ('svg', 'pdf'):
                plt.savefig(f'{base}.{ext}', dpi=300, bbox_inches=None, format=ext)
                print(f"Saved plot to {base}.{ext}")
        else:
            save_svg_and_pdf(full_path, pa)
            if (pa or {}).get('figure_width_in') or (pa or {}).get('figure_height_in'):
                show_as_saved(fig)     # the window then shows exactly what was saved
        plt.show()
    return legend_handles


def _draw_grouped_share_boxes(groups, shares, data, key_to_label, key_to_style, y_label, ylim, full_path,
                              showfliers=False, markers=None, marker_label=None,
                              ax=None, show_xticklabels=True, show_legend=True, share_labels=None, pa=None,
                              yscale='linear', symlog_linthresh=10.0, figsize=None, legend_cfg_prefix=None):
    """Boxplot counterpart of _draw_grouped_share_bars: one block per share, one box per lever
    inside it (data[gi][si] = 1-D array of the values behind the run, or None), levers in a
    legend inside the axes. markers[gi, si] (optional) draws an orange diamond per box, e.g. the
    run-level value the bar chart shows, with marker_label as legend entry.

    ax / show_xticklabels / show_legend: same meaning as in _draw_grouped_share_bars - draw onto
    an existing Axes (e.g. one row of a combined figure) instead of a new one, optionally
    suppressing the per-block share labels and/or this axes' own legend. Returns legend_handles
    either way.
    """
    plt.rcParams.update(font_rcparams(pa, axes=10, ticks=(10, 10), legend=9))
    tum_blues = ['#0065BD', '#003359', '#64A0C8', '#005293']
    n_groups, n_shares = len(groups), len(shares)
    width = 0.8 / n_groups
    block_x = np.arange(n_shares)
    group_labels = [key_to_label.get(g) or g for g in groups]
    owns_fig = ax is None
    if owns_fig:
        default_size = (max(5.5, 0.4 * n_groups * n_shares + 1.5), 3.9)
        # figsize: [width, height] in inches, either entry None/~ for the default
        size = tuple(v if v else d for v, d in zip(figsize or (None, None), default_size))
        fig, ax = plt.subplots(figsize=size)
    else:
        fig = ax.figure
    legend_handles = []
    for si, share in enumerate(shares):
        for gi, group in enumerate(groups):
            color, hatch = _group_color_and_hatch(key_to_style, groups, gi, tum_blues)
            if si == 0:
                legend_handles.append(Patch(facecolor=color, hatch=hatch, edgecolor='white',
                                            linewidth=0.4, label=group_labels[gi]))
            values = data[gi][si]
            xpos = block_x[si] + (gi - (n_groups - 1) / 2) * width
            if values is not None and len(values):
                # median = TUM orange line, mean = TUM orange dot with white edge (both readable on
                # every blue, same colour as the run-level marker of the bar charts)
                bp = ax.boxplot([values], positions=[xpos], widths=width * 0.85, showfliers=showfliers,
                                patch_artist=True, zorder=3, showmeans=True,
                                medianprops=dict(color=TUM_ORANGE, linewidth=1.3),
                                meanprops=dict(marker='o', markerfacecolor=TUM_ORANGE, markeredgecolor='white',
                                               markeredgewidth=0.6, markersize=4.5),
                                whiskerprops=dict(color=color, linewidth=1.0),
                                capprops=dict(color=color, linewidth=1.0),
                                flierprops=dict(marker='.', markersize=2.5, markerfacecolor=color,
                                                markeredgecolor='none', alpha=0.35))
                for box in bp['boxes']:
                    box.set(facecolor=color, edgecolor='white', linewidth=0.6, hatch=hatch)
            if markers is not None and np.isfinite(markers[gi, si]):
                ax.plot(xpos, markers[gi, si], marker='D', color=TUM_ORANGE, markersize=4.5,
                        markeredgecolor='white', markeredgewidth=0.5, linestyle='none', zorder=5)
        if si > 0:
            ax.axvline(block_x[si] - 0.5, color='#B0B0B0', linewidth=0.6, zorder=1)
    legend_handles.append(Line2D([0], [0], color=TUM_ORANGE, linewidth=1.3, label='median'))
    legend_handles.append(Line2D([0], [0], marker='o', markerfacecolor=TUM_ORANGE, markeredgecolor='white',
                                 markeredgewidth=0.6, markersize=4.5, linestyle='none', label='mean'))
    if markers is not None and np.isfinite(markers).any():
        legend_handles.append(Line2D([0], [0], marker='D', color=TUM_ORANGE, markersize=4.5,
                                     linestyle='none', label=marker_label or 'run-level value'))

    ax.set_xticks(block_x)
    ax.set_xticklabels((share_labels or _share_labels(None, shares)) if show_xticklabels else [])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, n_shares - 0.5)
    ax.set_ylabel(y_label)
    if yscale == 'log':
        values = np.concatenate([v for row in data for v in row if v is not None and len(v)])
        if (values <= 0).any():
            print(f"WARNING: log y-axis with {int((values <= 0).sum())} of {len(values)} values <= 0 - those "
                  f"cannot be drawn (boxes / whiskers below zero are cut off); consider 'symlog'")
        ax.set_yscale('log')
    elif yscale == 'symlog':
        # linear within +-linthresh (display units), logarithmic beyond - keeps the negative losses
        ax.set_yscale('symlog', linthresh=float(symlog_linthresh), linscale=1.0)
    elif yscale != 'linear':
        raise ValueError(f"yscale must be 'linear', 'log' or 'symlog', got {yscale!r}")
    if yscale != 'linear':
        # plain numbers (10, 100, -10) instead of 10^1 / 10^2 on the major ticks
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    y_lo, y_hi = tuple(ylim) if ylim is not None else (None, None)
    if y_hi is None:
        # headroom for the legend above the tallest whisker / flier
        lo, hi = ax.get_ylim()
        if yscale == 'log':
            y_hi = hi * (hi / lo) ** 0.4
        elif yscale == 'symlog':
            y_hi = hi * 2.5 if hi > symlog_linthresh else hi + 0.4 * (hi - lo)
        else:
            y_hi = hi + 0.4 * (hi - lo)
        if y_lo is None:
            y_lo = lo
    ax.set_ylim(y_lo, y_hi)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.7, alpha=0.7, zorder=0)
    if owns_fig:
        fig.tight_layout()   # before the legend: its width check needs the axes' final size
    if show_legend:
        place_lever_legend(ax, fig, legend_handles, pa, legend_cfg_prefix, ylim)

    if owns_fig:
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        save_svg_and_pdf(full_path, pa)
        plt.show()
    return legend_handles


def _plot_lever_metric_bar(df, params, params_analysis, cfg_prefix, default_metric, metric_labels,
                           metric_cols, csv_name, out_prefix, plot_name):
    """Shared body of the block-per-share / bar-per-lever charts of one run-level metric
    (plot_cpo_utilization_bar, plot_bet_stop_stats_bar). Config keys are
    <cfg_prefix>_metric / _shares / _annotate_values / _ylim /
    _figure_size_mm ([width, height] of the saved figure in mm, replaces figure_width_in / _height_in); metric_labels maps
    a metric column to (y label, display scale, value format); metric_cols are the columns that
    never form part of the parameter-set group key."""
    pa = with_figure_size_mm(params_analysis, f'{cfg_prefix}_figure_size_mm')
    metric = pa.get(f'{cfg_prefix}_metric', default_metric)
    if metric not in metric_labels:
        close = difflib.get_close_matches(str(metric), metric_labels, n=3, cutoff=0.6)
        hint = f" Did you mean {' / '.join(repr(c) for c in close)}?" if close else ""
        print(f"ERROR: {plot_name}: unknown {cfg_prefix}_metric {metric!r} - plot skipped.{hint}\n"
              f"  Valid metrics: {', '.join(metric_labels)}")
        return
    if metric not in df.columns:
        print(f"{plot_name}: {csv_name} has no {metric} column")
        return
    y_label, scale, fmt = metric_labels[metric]
    y_label = ylabel_text(pa, f'{cfg_prefix}_ylabel', y_label)

    # share_electrified from n_bet, ICE rows dropped, vehicle scalars lifted - as in
    # plot_batch_cpo_utilization, so the group keys match those of the loss plots.
    total_fleet = pa.get('n_bet_total_reference')
    n_bet_col = 'n_bet' if 'n_bet' in df.columns else None
    share_col = 'bet_share_electrified' if 'bet_share_electrified' in df.columns else None

    def _to_share(row):
        if share_col and pd.notna(row.get(share_col)):
            return float(row[share_col])
        if n_bet_col and pd.notna(row.get(n_bet_col)):
            ref = total_fleet or df[n_bet_col].dropna().max()
            return float(row[n_bet_col]) / float(ref) if ref else np.nan
        return np.nan

    df = df.copy()
    df['share_electrified'] = df.apply(_to_share, axis=1)
    df = _with_constant_share(df, pa)      # batch without a varied share: share_electrified_constant
    if 'CIS_expansion_factor' in df.columns:
        # runs without charging infrastructure (factor 0) are left out; a run that does not set
        # the factor uses the default infrastructure and stays
        df = df[~(df['CIS_expansion_factor'] == 0)]
    df = _drop_ice_baseline_rows(df, params)
    df = _add_vehicle_scalar_columns(df)   # battery_energy_netto & co. become group dimensions
    df = df.dropna(subset=['share_electrified', metric])
    if df.empty:
        print(f"{plot_name}: no electric runs with share_electrified in {csv_name}")
        return

    exclude_cols = metric_cols
    group_cols = [c for c in df.columns if c not in exclude_cols and df[c].nunique(dropna=False) > 1]
    if 'battery_energy_netto' in group_cols and 'number_battery_packs' in group_cols:
        # the pack count only restates the battery size; left out, the group keys are the same
        # as those of the relative trip time loss plots (one groups_to_include block for all)
        group_cols.remove('number_battery_packs')
    legend_labels = pa.get('legend_labels') or {}
    df['_group_label'] = (df.apply(lambda r: _build_group_label(r, group_cols, legend_labels), axis=1)
                          if group_cols else 'all runs')
    groups = list(df['_group_label'].unique())
    print("Available groups:")
    for g in groups:
        print(f"  {g!r}")
    group_keys, key_to_label, key_to_style = _parse_groups_to_include(pa)
    group_keys, key_to_label, key_to_style = _align_group_keys(group_keys, key_to_label, key_to_style, groups, df)
    if group_keys:
        for g in group_keys:
            if g not in groups:
                print(f"WARNING: groups_to_include entry not found in data: {g!r}")
        groups = [g for g in group_keys if g in groups]
    exclude_group_keys = pa.get('relative_trip_time_loss_exclude_groups') or []
    groups = [g for g in groups if g not in exclude_group_keys]
    if not groups:
        print(f"{plot_name}: no groups left after the groups_to_include selection")
        return

    available = sorted(df['share_electrified'].unique())
    requested = pa.get(f'{cfg_prefix}_shares')
    if requested is None:
        shares = available
    else:
        if not isinstance(requested, (list, tuple)):
            requested = [requested]
        requested = [r for r in requested if r is not None]       # [~] = every share, like ~
        shares = sorted({min(available, key=lambda a: abs(a - float(r))) for r in requested}) if requested else available

    values = np.full((len(groups), len(shares)), np.nan)
    for gi, group in enumerate(groups):
        for si, share in enumerate(shares):
            runs = df[(df['_group_label'] == group) & (df['share_electrified'] == share)]
            if runs.empty:
                print(f"WARNING: group {group!r} has no run at share {share:g}")
                continue
            if len(runs) > 1:
                print(f"WARNING: group {group!r} has {len(runs)} runs at share {share:g} - using run "
                      f"{int(runs['simulation_run_name'].iloc[0])}")
            values[gi, si] = float(runs[metric].iloc[0]) * scale

    _draw_grouped_share_bars(
        groups, shares, values, key_to_label, key_to_style, y_label,
        annotate=bool(pa.get(f'{cfg_prefix}_annotate_values', True)),
        value_fmt=fmt, ylim=pa.get(f'{cfg_prefix}_ylim'), ystep=pa.get(f'{cfg_prefix}_ystep'),
        full_path=os.path.join(pa['output_folder'], f"{out_prefix}_{metric}_bar.svg"),
        share_labels=_share_labels(pa, shares), pa=pa,
        figsize=pa.get(f'{cfg_prefix}_figsize'), legend_cfg_prefix=cfg_prefix,
    )


# ── Relative trip time loss ───────────────────────────────────────────────────

# relative_trip_time_loss_metric (YAML) -> column prefix in relative_trip_time_loss.csv /
# bet_trip_times_all.csv and the y-label suffix of the loss plots. 'censored' = agents still
# operating at the simulation end enter with the lower bound of their loss, stuck agents with
# the stuck penalty (see run_batch_relative_trip_time_loss).
_LOSS_METRIC_PREFIX = {
    'plain': 'relative_trip_time_loss',
    'penalized': 'relative_trip_time_loss_penalized',
    'censored': 'relative_trip_time_loss_censored',
}


_LOSS_METRIC_SUFFIX = {'plain': '', 'penalized': ' (penalized)', 'censored': ' (censored)'}


_RELATIVE_LOSS_METRIC_COLS = {
    'simulation_run_name', 'mean_trip_time', 'median_trip_time', 'std_trip_time', 'cv_trip_time',
    'n_agents', 'is_diesel', 'diesel_ref_mean', 'diesel_ref_median',
    *(f'{metric}_{stat}{suffix}'
      for metric in ('relative_trip_time_loss', 'absolute_trip_time_loss', 'relative_trip_time_loss_penalized',
                     'relative_trip_time_loss_censored')
      for stat in ('mean', 'median', 'std', 'cv')
      for suffix in ('', '_incl_outliers')),
    'share_electrified', 'n_bet', 'bet_share_electrified',
    'consumption_parametrization', 'vehicles',
}


def plot_relative_trip_time_loss_bar(df, params=None, params_analysis=None,
                                     ax=None, show_xticklabels=True, show_legend=True):
    """
    Grouped bar chart of the run-level relative trip time loss: one block per selected
    electrification share, the groups_to_include levers side by side inside it. The lever
    label sits under every bar, the share underneath each block.

    Values are the relative_trip_time_loss[_penalized|_censored]_mean/median/std/cv columns of
    relative_trip_time_loss.csv (relative_trip_time_loss_metric picks plain / penalized /
    censored, trip_time_loss_bar_statistic picks the statistic over the run's trucks: std in
    percentage points, cv = std / mean dimensionless). Groups, labels, order and exclusions
    are the same as for plot_relative_trip_time_loss_boxplot; bars take the lever's groups_to_include
    colour (a repeated colour gets a hatch).

    ax / show_xticklabels / show_legend: passed straight through to _draw_grouped_share_bars -
    draw onto an existing Axes (e.g. one row of a combined figure) instead of a new one, and
    optionally suppress this axes' own share labels / legend. Returns the legend handles (or
    None when there was nothing to plot), so a caller with show_legend=False can still build a
    legend of its own from them.

    Config keys (all optional):
      trip_time_loss_bar_shares:          [0.1, 0.15, 0.3]  fractions (closest run each);
                                                            omitted -> every share in the data
      trip_time_loss_bar_statistic:       'mean' (default) | 'median' | 'std' | 'cv'
      trip_time_loss_bar_annotate_values: true -> value written on top of every bar
      trip_time_loss_bar_ylim:            [0, null]
      trip_time_loss_bar_ystep:           fixed y-tick step in % (e.g. 25); omitted -> automatic
      trip_time_loss_bar_figure_size_mm:  [width, height] of the saved figure in mm, either ~ =
                                          the global figure_width_in / _height_in (or the built-in size)
      -> relative_trip_time_loss[_penalized|_censored]_bar_<mean|median|std|cv>.svg
    """
    pa = with_figure_size_mm(params_analysis, 'trip_time_loss_bar_figure_size_mm')
    plt.rcParams.update(font_rcparams(pa, axes=10, ticks=(9, 10), legend=10))
    metric_mode = pa.get('relative_trip_time_loss_metric', 'plain')
    if metric_mode not in _LOSS_METRIC_PREFIX:
        print(f"WARNING: unknown relative_trip_time_loss_metric {metric_mode!r}, falling back to 'plain'")
        metric_mode = 'plain'
    # statistic -> (y label with {suffix} for the metric mode, display scale, value format).
    # std of the per-truck losses is in percentage points, cv = std / mean is dimensionless.
    stat_labels = {
        'mean': ("Averaged relative trip time loss{suffix} in %", 100, "{:.1f}"),
        'median': ("Median relative trip time loss{suffix} in %", 100, "{:.1f}"),
        'std': ("Std. of relative trip time loss{suffix} in pp", 100, "{:.1f}"),
        'cv': ("CV of relative trip time loss{suffix}", 1, "{:.2f}"),
    }
    statistic = pa.get('trip_time_loss_bar_statistic', 'mean')
    if statistic not in stat_labels:
        print(f"WARNING: unknown trip_time_loss_bar_statistic {statistic!r}, falling back to 'mean'")
        statistic = 'mean'
    y_label, scale, value_fmt = stat_labels[statistic]
    prefix = _LOSS_METRIC_PREFIX[metric_mode]
    value_col = f'{prefix}_{statistic}'
    if value_col not in df.columns:
        print(f"plot_relative_trip_time_loss_bar: relative_trip_time_loss.csv has no {value_col} column")
        return None
    annotate = bool(pa.get('trip_time_loss_bar_annotate_values', True))
    ylim = pa.get('trip_time_loss_bar_ylim')

    df = _with_constant_share(df, params_analysis)
    x_col = 'share_electrified'
    if x_col not in df.columns or df[x_col].isna().all():
        print("plot_relative_trip_time_loss_bar: no share_electrified in relative_trip_time_loss.csv")
        return None
    exclude_cols = _RELATIVE_LOSS_METRIC_COLS | {x_col}
    group_cols = [c for c in df.columns if c not in exclude_cols and df[c].nunique(dropna=False) > 1]
    legend_labels = pa.get('legend_labels') or {}
    df = df.dropna(subset=[x_col, value_col]).copy()
    df['_group_label'] = (df.apply(lambda r: _build_group_label(r, group_cols, legend_labels), axis=1)
                          if group_cols else 'all runs')

    groups = list(df['_group_label'].unique())
    print("Available groups:")
    for g in groups:
        print(f"  {g!r}")
    group_keys, key_to_label, key_to_style = _parse_groups_to_include(pa)
    group_keys, key_to_label, key_to_style = _align_group_keys(group_keys, key_to_label, key_to_style, groups, df)
    if group_keys:
        for g in group_keys:
            if g not in groups:
                print(f"WARNING: groups_to_include entry not found in data: {g!r}")
        groups = [g for g in group_keys if g in groups]
    exclude_group_keys = pa.get('relative_trip_time_loss_exclude_groups') or []
    groups = [g for g in groups if g not in exclude_group_keys]
    if not groups:
        print("plot_relative_trip_time_loss_bar: no groups left after the groups_to_include selection")
        return None

    available = sorted(df[x_col].unique())
    requested = pa.get('trip_time_loss_bar_shares')
    if requested is None:
        shares = available
    else:
        if not isinstance(requested, (list, tuple)):
            requested = [requested]
        requested = [r for r in requested if r is not None]       # [~] = every share, like ~
        shares = sorted({min(available, key=lambda a: abs(a - float(r))) for r in requested}) if requested else available

    # values[g][s] = loss statistic of group g at share s (NaN when that run is missing)
    values = np.full((len(groups), len(shares)), np.nan)
    for gi, group in enumerate(groups):
        for si, share in enumerate(shares):
            runs = df[(df['_group_label'] == group) & (df[x_col] == share)]
            if runs.empty:
                print(f"WARNING: group {group!r} has no run at share {share:g}")
                continue
            if len(runs) > 1:
                print(f"WARNING: group {group!r} has {len(runs)} runs at share {share:g} - using run "
                      f"{int(runs['simulation_run_name'].iloc[0])}")
            values[gi, si] = float(runs[value_col].iloc[0]) * scale

    return _draw_grouped_share_bars(
        groups, shares, values, key_to_label, key_to_style,
        y_label=ylabel_text(pa, 'trip_time_loss_bar_ylabel', y_label.format(suffix=_LOSS_METRIC_SUFFIX[metric_mode]),
                        statistic={'mean': 'Averaged', 'median': 'Median', 'std': 'Std. of', 'cv': 'CV of'}[statistic]),
        annotate=annotate, value_fmt=value_fmt, ylim=ylim, ystep=pa.get('trip_time_loss_bar_ystep'),
        full_path=os.path.join(pa['output_folder'], f"{prefix}_bar_{statistic}.svg"),
        ax=ax, show_xticklabels=show_xticklabels, show_legend=show_legend,
        share_labels=_share_labels(pa, shares), pa=pa,
    )


def _per_truck_loss_loader(pa, value_col):
    """Loader run_name -> per-truck values of `value_col` (a relative loss column of
    <run>/bet_trip_times_all.csv) in %, ICE trucks left out; None when the file is missing, empty or has no
    such column. Run folders sit next to the postprocessing folder the batch csv was read
    from, or inside output_folder when that points at the batch folder itself."""
    output_folder = pa['output_folder']
    run_roots = [output_folder, os.path.dirname(os.path.normpath(output_folder))]

    def _load(run_name):
        for root in run_roots:
            path = os.path.join(root, str(int(run_name)), 'bet_trip_times_all.csv')
            if os.path.exists(path):
                break
        else:
            print(f"WARNING: no bet_trip_times_all.csv found for run {int(run_name)}")
            return None
        try:
            df_run = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            # A 0-byte file (interrupted / failed relative_trip_time_loss run for that run
            # folder) - degrade to "no data for this box" like a missing file instead of
            # taking down the whole figure.
            print(f"WARNING: {path} is empty - re-run the relative_trip_time_loss calculation for run {int(run_name)}")
            return None
        if value_col not in df_run.columns:
            print(f"WARNING: {path} has no {value_col} column - run the relative_trip_time_loss calculation first")
            return None
        if 'powertrain_type' in df_run.columns:
            df_run = df_run[df_run['powertrain_type'] != 'ice']
        return df_run[value_col].dropna().to_numpy(dtype=float) * 100

    return _load


def plot_relative_trip_time_loss_boxplot(df, params=None, params_analysis=None,
                                         ax=None, show_xticklabels=True, show_legend=True):
    """
    Boxplot of the per-truck relative trip time loss: one block per electrification share, one
    box per groups_to_include lever inside it - the distribution behind the bars of
    plot_relative_trip_time_loss_bar. Per-truck values come from <run>/bet_trip_times_all.csv
    (relative_trip_time_loss calculation), ICE trucks left out, every value included (no
    outlier threshold - the quartiles and whiskers are robust to them; fliers can be hidden).
    relative_trip_time_loss_metric picks the plain, penalized or censored column.

    ax / show_xticklabels / show_legend: passed straight through to _draw_grouped_share_boxes -
    draw onto an existing Axes (e.g. one row of a combined figure) instead of a new one, and
    optionally suppress this axes' own share labels / legend. Returns the legend handles (or
    None when there was nothing to plot).

    Config keys (all optional):
      trip_time_loss_box_shares:      [0.1, 0.15, 0.3]; omitted -> every share in the data
      trip_time_loss_box_showfliers:  false  (true draws the individual outliers)
      trip_time_loss_box_yscale:      'linear' (default) | 'log' | 'symlog' (linear within
                                      +-trip_time_loss_box_symlog_linthresh %, default 10, log beyond -
                                      the choice when negative losses are present)
      trip_time_loss_box_ylim:        [0, null]
      -> <relative_trip_time_loss[_penalized|_censored]>_boxplot.svg
    """
    pa = params_analysis or {}
    metric_mode = pa.get('relative_trip_time_loss_metric', 'plain')
    if metric_mode not in _LOSS_METRIC_PREFIX:
        print(f"WARNING: unknown relative_trip_time_loss_metric {metric_mode!r}, falling back to 'plain'")
        metric_mode = 'plain'
    value_col = _LOSS_METRIC_PREFIX[metric_mode]
    x_col = 'share_electrified'
    df = _with_constant_share(df, pa)      # batch without a varied share: share_electrified_constant
    selection = _select_lever_groups(df, pa, x_col, _RELATIVE_LOSS_METRIC_COLS, 'plot_relative_trip_time_loss_boxplot')
    if selection is None:
        return None
    df, groups, key_to_label, key_to_style = selection
    shares = _select_shares(df, x_col, pa.get('trip_time_loss_box_shares'))
    load = _per_truck_loss_loader(pa, value_col)

    data = [[None] * len(shares) for _ in groups]
    for gi, group in enumerate(groups):
        for si, share in enumerate(shares):
            runs = df[(df['_group_label'] == group) & (df[x_col] == share)]['simulation_run_name']
            if runs.empty:
                print(f"WARNING: group {group!r} has no run at share {share:g}")
                continue
            if len(runs) > 1:
                print(f"WARNING: group {group!r} has {len(runs)} runs at share {share:g} - using run {int(runs.iloc[0])}")
            data[gi][si] = load(runs.iloc[0])
    if not any(v is not None and len(v) for row in data for v in row):
        print("plot_relative_trip_time_loss_boxplot: no per-truck data found")
        return None
    return _draw_grouped_share_boxes(
        groups, shares, data, key_to_label, key_to_style,
        y_label=ylabel_text(pa, 'trip_time_loss_box_ylabel', f"Relative trip time loss{_LOSS_METRIC_SUFFIX[metric_mode]} in %"),
        ylim=pa.get('trip_time_loss_box_ylim'),
        full_path=os.path.join(pa['output_folder'], f"{value_col}_boxplot.svg"),
        showfliers=bool(pa.get('trip_time_loss_box_showfliers', False)),
        yscale=pa.get('trip_time_loss_box_yscale') or 'linear',
        symlog_linthresh=pa.get('trip_time_loss_box_symlog_linthresh', 10.0),
        ax=ax, show_xticklabels=show_xticklabels, show_legend=show_legend,
        share_labels=_share_labels(pa, shares), pa=pa,
    )


# ── CPO utilization ───────────────────────────────────────────────────────────

_CPO_UTILIZATION_BATCH_METRIC_COLS = {
    'simulation_run_name', 'utilization_time', 'utilization_power', 'utilization_energy',
    'share_electrified', 'n_bet', 'bet_share_electrified', 'consumption_parametrization',
    'vehicles',
}


_CPO_UTILIZATION_BAR_LABELS = {
    'utilization_time': ("CPO time utilization in %", 100, "{:.1f}"),
    'utilization_power': ("CPO power utilization in %", 100, "{:.1f}"),
}


def plot_cpo_utilization_bar(df, params=None, params_analysis=None):
    """
    CPO utilization per lever: grouped bar chart of the fleet-wide time or power utilization
    from cpo_utilization.csv (written by the cpo_utilization calculation). Same layout as
    plot_relative_trip_time_loss_bar: one block per selected electrification share, the
    groups_to_include levers side by side (or named on the x-axis, bar_lever_labels: 'axis').

    Config keys (all optional):
      cpo_utilization_bar_metric:  'utilization_time' (default) | 'utilization_power'
      cpo_utilization_bar_shares:  [0.1, 0.15]; omitted / ~ -> every share in the data
      cpo_utilization_bar_annotate_values: true
      cpo_utilization_bar_ylim:    [0, null]
      cpo_utilization_bar_ystep:   fixed y-tick step in %; omitted -> automatic
      cpo_utilization_bar_ylabel:  custom y-axis label
      cpo_utilization_bar_figure_size_mm: [width, height] of the saved figure in mm, either ~ =
                                   the global figure_width_in / _height_in
      -> cpo_utilization_<metric>_bar.svg (+ .pdf)
    """
    _plot_lever_metric_bar(df, params, params_analysis, cfg_prefix='cpo_utilization_bar',
                           default_metric='utilization_time', metric_labels=_CPO_UTILIZATION_BAR_LABELS,
                           metric_cols=_CPO_UTILIZATION_BATCH_METRIC_COLS, csv_name='cpo_utilization.csv',
                           out_prefix='cpo', plot_name='plot_cpo_utilization_bar')


# ── Stop statistics ───────────────────────────────────────────────────────────

_STOP_STATS_BAR_LABELS = {
    'energy_recharged_mean': ("Energy recharged\nper truck in kWh", 1, "{:.0f}"),
    'energy_recharged_total': ("Total energy recharged\nin MWh", 1, "{:.0f}"),
    'stop_time_mean': ("Time at stops\nper truck in h", 1, "{:.1f}"),
    'stop_time_total': ("Total time at stops\nin 10$^{3}$ h", 1e-3, "{:.1f}"),
    'queue_time_mean': ("Queueing time\nper truck in h", 1, "{:.2f}"),
    'queue_time_total': ("Total queueing time\nin 10$^{3}$ h", 1e-3, "{:.1f}"),
}


_STOP_STATS_METRIC_COLS = {
    'simulation_run_name', 'n_agents', 'energy_recharged_mean', 'energy_recharged_total',
    'stop_time_mean', 'stop_time_total', 'queue_time_mean', 'queue_time_total',
    'share_electrified', 'n_bet', 'bet_share_electrified', 'consumption_parametrization', 'vehicles',
}


def plot_bet_stop_stats_bar(df, params=None, params_analysis=None):
    """
    Energy recharged / time spent at stops per lever: grouped bar chart of one metric from
    bet_stop_stats.csv (written by the bet_stop_stats calculation) over the trucks of the
    logged day (log_day_index of the simulation). Same layout as
    plot_relative_trip_time_loss_bar: one block per selected electrification share, the
    groups_to_include levers side by side (or named on the x-axis, bar_lever_labels: 'axis').

    Config keys (all optional):
      bet_stop_stats_bar_metric:  'energy_recharged_mean' (default, kWh per truck) |
                                  'energy_recharged_total' (MWh, all trucks) |
                                  'stop_time_mean' (h per truck, queueing included) |
                                  'stop_time_total' (10^3 h, all trucks) |
                                  'queue_time_mean' | 'queue_time_total' (the queueing part)
      bet_stop_stats_bar_shares / _annotate_values / _ylim / _ystep / _ylabel /
      _figure_size_mm:            as for plot_cpo_utilization_bar
      -> bet_stop_stats_<metric>_bar.svg (+ .pdf)
    """
    _plot_lever_metric_bar(df, params, params_analysis, cfg_prefix='bet_stop_stats_bar',
                           default_metric='energy_recharged_mean', metric_labels=_STOP_STATS_BAR_LABELS,
                           metric_cols=_STOP_STATS_METRIC_COLS, csv_name='bet_stop_stats.csv',
                           out_prefix='bet_stop_stats', plot_name='plot_bet_stop_stats_bar')


# ── Final activities ──────────────────────────────────────────────────────────

def _final_activities_lever_table(final_df, params, pa, shares, plot_name):
    """Shared prologue of the final-activity plots: share_electrified per run (n_bet or
    bet_share_electrified over n_bet_total_reference), diesel baselines dropped, share_arrived /
    share_stuck / share_in_operation from the n_* count columns, one group label per parameter
    set, groups_to_include / relative_trip_time_loss_exclude_groups applied.
    shares=None keeps only the run(s) at electrification_rate_to_plot (closest available);
    'all' or a list of fractions keeps every share and resolves the requested ones.
    Returns (df, chosen_share, share_list, ordered_group_keys, group_keys, key_to_label,
    key_to_style), or None when nothing is left; ordered_group_keys follow the
    groups_to_include order when set, first appearance in df otherwise."""
    n_bet_total_reference = pa.get('n_bet_total_reference', 133840)
    target_share = pa.get('electrification_rate_to_plot', None)
    df = final_df.copy()
    # battery_energy_netto & co. live inside the `vehicles` dict in bet_final_activities.csv
    # (unlike relative_trip_time_loss.csv, which writes them out as columns), so lift them out
    # before the group labels are built - otherwise every battery variant collapses into the
    # same label here and no groups_to_include key mentioning battery_energy_netto matches.
    df = _add_vehicle_scalar_columns(df)
    # Batches vary either n_bet or bet_share_electrified; the other column is then absent.
    for col in ('n_bet', 'bet_share_electrified'):
        if col not in df.columns:
            df[col] = np.nan

    # Batch without a varied share: every run belongs to share_electrified_constant (the ICE
    # baseline rows are dropped further down).
    constant_share = pa.get('share_electrified_constant')
    if constant_share is not None and df['n_bet'].isna().all() and df['bet_share_electrified'].isna().all():
        df['bet_share_electrified'] = float(constant_share)

    # Rows using bet_share_electrified instead of n_bet: derive n_bet from the share
    mask_no_nbet = df['n_bet'].isna() & df['bet_share_electrified'].notna()
    df.loc[mask_no_nbet, 'n_bet'] = df.loc[mask_no_nbet, 'bet_share_electrified'] * n_bet_total_reference

    # Drop rows that still have no electrified BETs (true diesel / no-charge baselines)
    df = df.dropna(subset=['n_bet'])
    # Drop diesel-consumption runs (BETs need no charging). Legacy batch files only - current-gen
    # batch files assign powertrain via vehicle_profile_shares instead and never populate this
    # column, so it's simply absent from final_df for those (the dropna above already excludes
    # their true-diesel rows, which never set n_bet/bet_share_electrified).
    if 'consumption_parametrization' in df.columns:
        df = df[~df['consumption_parametrization'].astype(str).str.contains(r'\[0\.0,\s*0\.0\]', regex=True, na=False)]

    df['share_electrified'] = df['n_bet'] / n_bet_total_reference

    available_shares = sorted(df['share_electrified'].unique())
    chosen_share, share_list = None, None
    if shares is None:
        # Select single electrification level
        if target_share is None:
            chosen_share = available_shares[-1]
            print(f"electrification_rate_to_plot not set -- using highest available: {chosen_share:.3f}")
        else:
            chosen_share = min(available_shares, key=lambda s: abs(s - float(target_share)))
            if not np.isclose(chosen_share, float(target_share)):
                print(f"Requested electrification rate {target_share} not found; "
                      f"using closest available: {chosen_share:.3f}")
        df = df[np.isclose(df['share_electrified'], chosen_share)]
    else:
        # shares mode: keep every share for now, resolve the requested subset once
        # available_shares/df cover every lever (see _select_shares below).
        share_list = (available_shares if shares == 'all'
                     else _select_shares(df, 'share_electrified', shares))

    # Total trucks in simulation = sum of all activity-count columns
    activity_count_cols = [c for c in df.columns if c.startswith('n_') and c != 'n_bet']
    df['n_total'] = df[activity_count_cols].sum(axis=1)

    df['share_arrived'] = df['n_arrived_destination'] / df['n_total']
    df['share_stuck'] = df['n_stuck'] / df['n_total']
    df['share_in_operation'] = 1.0 - df['share_arrived'] - df['share_stuck']

    # groups_to_include filter (same mechanism as plot_relative_trip_time_loss_bar). ICE baseline
    # runs are dropped first: current-gen batches set bet_share_electrified on them too, and
    # left in they would both appear as groups and make transform_cp_to_parking /
    # vehicle_profile_shares vary, so no configured group key could match. 'vehicles' is
    # excluded like in the other batch plots, so the labels here match the same YAML keys.
    df = _drop_ice_baseline_rows(df, params)
    non_param_cols = (
        {'simulation_run_name', 'n_bet', 'bet_share_electrified', 'share_electrified',
         'consumption_parametrization', 'vehicles', 'n_total', 'share_arrived', 'share_stuck',
         'share_in_operation'}
        | set(activity_count_cols)
    )
    group_cols = [c for c in df.columns
                  if c not in non_param_cols and df[c].nunique(dropna=False) > 1]
    legend_labels = pa.get('legend_labels') or {}
    df['_group_label'] = df.apply(lambda r: _build_group_label(r, group_cols, legend_labels), axis=1)

    available_groups = list(df['_group_label'].unique())
    print("Available groups:")
    for g in available_groups:
        print(f"  {g!r}")

    group_keys, key_to_label, key_to_style = _parse_groups_to_include(pa)
    group_keys, key_to_label, key_to_style = _align_group_keys(group_keys, key_to_label, key_to_style,
                                                               available_groups, df)
    if group_keys:
        for g in group_keys:
            if g not in available_groups:
                print(f"WARNING: groups_to_include entry not found in data: {g!r}")
        df = df[df['_group_label'].isin(group_keys)]
    # Same second filter as every other batch plot, so this row shows exactly the levers the
    # box/bar rows above it show (an excluded lever left in here would shift every lever's
    # position relative to those rows).
    exclude_group_keys = pa.get('relative_trip_time_loss_exclude_groups') or []
    if exclude_group_keys:
        df = df[~df['_group_label'].isin(exclude_group_keys)]
    if df.empty:
        print(f"{plot_name}: no runs left after the groups_to_include selection")
        return None

    # Order levers by group_keys (the groups_to_include order - the same order
    # plot_relative_trip_time_loss_bar/_boxplot use for their own colour assignment) when set, so
    # index gi is the same lever in all of these plots (needed in shares mode, where lever identity
    # is shown by that shared colour instead of by an x-tick label - see the docstring).
    # First-appearance-in-df order otherwise.
    if group_keys:
        seen_keys: set = set()
        ordered_group_keys = [g for g in group_keys if g in set(df['_group_label']) and not (g in seen_keys or seen_keys.add(g))]
    else:
        seen_keys = set()
        ordered_group_keys = []
        for g in df['_group_label']:
            if g not in seen_keys:
                seen_keys.add(g)
                ordered_group_keys.append(g)
    return df, chosen_share, share_list, ordered_group_keys, group_keys, key_to_label, key_to_style


def plot_bet_final_activities_stacked(final_df, params=None, params_analysis=None,
                                      shares=None, ax=None, show_legend=True, show_xticklabels=True,
                                      xtick_fontsize=10, xtick_wrap_width=18,
                                      legend_loc='lower left', legend_bbox_to_anchor=None, legend_ncol=1):
    """Stacked bar chart: share of arrived / in-operation / stuck BET per scenario.

    shares=None (default): one bar per scenario variant at a single electrification rate, read
    from params_analysis['electrification_rate_to_plot'] (fraction, e.g. 0.15) - the closest
    available rate is used if the exact one is absent. x-axis = lever names.

    shares='all' or a list of fractions: one block per share instead (closest available run each,
    same convention as plot_relative_trip_time_loss_bar/_boxplot - 'all' -> every share in the
    data), one stacked bar per lever inside each block. x-axis = share (only "X % electrified"
    now, no room left for a per-bar lever label too), so lever identity is shown instead by each
    bar's EDGE colour - the same colour plot_relative_trip_time_loss_bar/_boxplot assign that
    lever (same groups_to_include order and key_to_style, same TUM-blue cycling) - so a shared
    legend already covers it (e.g. a combined figure's one legend for its box+bar rows)
    without this row needing a second lever legend of its own; this row's own legend still covers
    the 3 stacked categories (arrived / in operation / stuck), which the box/bar legend has no
    equivalent of.

    Diesel runs (consumption_parametrization=[0,0]) and rows without n_bet are excluded either way.

    ax: draw onto this existing Axes instead of creating a new figure (e.g. one row of a combined
    figure) - the caller then owns saving/showing it. show_legend suppresses this axes' own
    (category) legend for such a caller; show_xticklabels (shares mode only) suppresses the
    "X % electrified" block labels, e.g. when a row below repeats them. xtick_fontsize /
    xtick_wrap_width control the per-lever tick labels below the bars in the shares=None mode - a
    caller squeezing this into a narrower embedded row can shrink both so the wrapped labels still
    fit their column instead of bleeding into their neighbours. legend_loc / legend_bbox_to_anchor /
    legend_ncol override the legend's default lower-left, single-column placement (e.g. legend_ncol=3
    for one horizontal row instead of 3 stacked ones, to cover less height inside a corner).
    Returns the legend handles either way (the category legend in both modes -
    lever colour is conveyed by the bars themselves in shares mode, not by a returned handle list,
    since it is meant to be read off the box/bar rows' own legend instead of a new one).
    """
    # Same rcParams / font sizes as _draw_grouped_share_bars (and _draw_grouped_share_boxes), so
    # this plot matches the other batch plots standalone and needs no extra fixing up when it is
    # embedded as a row next to them.
    pa = params_analysis or {}
    plt.rcParams.update(font_rcparams(pa, axes=10, ticks=(10, 10), legend=9, **{"hatch.linewidth": 0.5}))

    output_folder = pa.get('output_folder', '.')

    _cat_labels = pa.get('category_labels') or {}
    lbl_arrived      = _cat_labels.get('arrived',      'Arrived')
    lbl_in_operation = _cat_labels.get('in_operation', 'In operation')
    lbl_stuck        = _cat_labels.get('stuck',        'Stuck')

    table = _final_activities_lever_table(final_df, params, pa, shares, 'plot_bet_final_activities_stacked')
    if table is None:
        return []
    df, chosen_share, share_list, ordered_group_keys, group_keys, key_to_label, key_to_style = table

    def _make_label(row):
        # Used only when no YAML label is set for this group
        mcs = float(row.get('share_mcs_cp', 0) or 0)
        ccs = float(row.get('share_ccs_cp', 0) or 0)
        lpc = float(row.get('share_lpc_cp', 0) or 0)
        booking = str(row.get('cpo_booking_logic', ''))
        planning = str(row.get('bet_planning_logic', ''))
        wait = row.get('pre_arrival_waiting_time_info', float('nan'))

        booking_lbl = 'Res.' if booking == 'reservation_basic_time' else 'Basic'
        planning_lbl = 'FR' if 'farthest' in planning else 'Heur.'

        extra = []
        if round(mcs, 2) == 0.85 and round(ccs, 2) == 0.15:
            extra.append('MCS+CCS')
        elif round(mcs, 2) == 0.85 and round(lpc, 2) == 0.15:
            extra.append('MCS+LPC')
        if pd.notna(wait):
            extra.append(f'WT={int(wait)}')

        parts = [booking_lbl, planning_lbl] + extra
        return '\n'.join(parts)

    df['scenario_label'] = df.apply(
        lambda row: key_to_label.get(row['_group_label']) or _make_label(row), axis=1
    )

    label_by_key = dict(zip(df['_group_label'], df['scenario_label']))
    ordered_scenarios = [label_by_key[g] for g in ordered_group_keys]

    n_scenarios = len(ordered_scenarios)

    # Three TUM blues far enough apart to tell at a glance: the standard blue for arrived,
    # the darkest for in operation, the light one for stuck.
    color_arrived      = '#0065BD'  # TUM blue
    color_in_operation = '#003359'  # TUM dark blue
    color_stuck        = '#98C6EA'  # TUM light blue
    category_specs = [
        # sparse hatches: the colours carry the distinction, the hatch is only a print/greyscale aid
        # (diagonal stripes both ways plus a cross - not dots, which read poorly at this size)
        ('share_arrived', color_arrived, '/', lbl_arrived),
        ('share_in_operation', color_in_operation, '\\', lbl_in_operation),
        ('share_stuck', color_stuck, 'x', lbl_stuck),
    ]
    legend_handles = [Patch(facecolor=color, alpha=0.9, hatch=hatch, edgecolor='white', linewidth=0.6, label=label)
                      for _, color, hatch, label in category_specs]

    if shares is None:
        # Width follows the number of bars; lever names are wrapped and kept horizontal so the
        # axes are not squeezed by a tall label block, and the legend sits outside the bars.
        owns_fig = ax is None
        if owns_fig:
            # Same 3.9 in height as the other batch plots' standalone figures
            fig, ax = plt.subplots(figsize=(min(14.0, 1.9 * n_scenarios + 2.6), 3.9))
        else:
            fig = ax.figure

        x_pos = np.arange(n_scenarios)
        bar_width = 0.65

        values_by_cat = {col: [] for col, *_ in category_specs}
        for lbl in ordered_scenarios:
            row_data = df[df['scenario_label'] == lbl]
            for col in values_by_cat:
                values_by_cat[col].append(float(row_data[col].iloc[0]) if not row_data.empty else np.nan)
        s_arrived, s_in_op, s_stuck = (np.array(values_by_cat[c]) for c, *_ in category_specs)

        segments = [
            (s_arrived, np.zeros(n_scenarios), color_arrived, category_specs[0][2]),
            (s_in_op, s_arrived, color_in_operation, category_specs[1][2]),
            (s_stuck, s_arrived + s_in_op, color_stuck, category_specs[2][2]),
        ]
        for values, bottom, color, hatch in segments:
            ax.bar(x_pos, values, bar_width, bottom=bottom, color=color, alpha=0.9,
                   hatch=hatch, edgecolor='white', linewidth=0.4, zorder=3)
            text_color = '#003359' if color == color_stuck else 'white'
            for x, v, b in zip(x_pos, values, bottom):
                if np.isfinite(v) and v >= 0.045:
                    # fontsize 7 = the other batch plots' value annotations; white / dark blue
                    # instead of their '#333333' because these sit inside a filled segment
                    ax.text(x, b + v / 2, f'{v * 100:.1f} %', ha='center', va='center',
                            fontsize=annotation_fontsize(pa),
                            color=text_color, fontweight='bold', zorder=4)

        ax.set_xticks(x_pos)
        ax.set_xticklabels([textwrap.fill(s, xtick_wrap_width) for s in ordered_scenarios] if show_xticklabels else [],
                           fontsize=xtick_fontsize)
        ax.set_xlim(-0.6, n_scenarios - 0.4)
        ax.set_title(f'Electrification rate: {chosen_share * 100:.1f} %', fontsize=10)
        base_path_suffix = ''
    else:
        # shares mode: one block per share (same convention as _draw_grouped_share_bars/boxes),
        # one stacked bar per lever inside it. Lever identity is conveyed the same way as in the
        # box/bar rows above it: by position (same left-to-right groups_to_include order in every
        # block, in every row) - not by decorating the bar itself. An earlier version coloured each
        # bar's edge by its lever and overlaid a second hatch on top of the arrived/operating/stuck
        # one; combined with 3 different fill colours per bar that produced a different hatch
        # density on every segment, which read as shimmering rather than as a clear per-lever cue,
        # so plain thin white edges and a single (category) hatch per segment are used instead.
        # Block/bar geometry and figure size identical to _draw_grouped_share_bars, so a bar of
        # this row sits at exactly the same x as the same lever's bar/box in the rows above it.
        n_groups, n_shares = n_scenarios, len(share_list)
        width = 0.8 / max(n_groups, 1)
        block_x = np.arange(n_shares)

        owns_fig = ax is None
        if owns_fig:
            fig, ax = plt.subplots(figsize=(max(5.5, 0.4 * n_groups * n_shares + 1.5), 3.9))
        else:
            fig = ax.figure

        for si, share in enumerate(share_list):
            for gi, lbl in enumerate(ordered_scenarios):
                row = df[(df['scenario_label'] == lbl) & np.isclose(df['share_electrified'], share)]
                xpos = block_x[si] + (gi - (n_groups - 1) / 2) * width
                if row.empty:
                    continue
                r = row.iloc[0]
                bottom = 0.0
                for col, color, hatch, _ in category_specs:
                    v = float(r[col])
                    ax.bar(xpos, v, width, bottom=bottom, color=color, alpha=0.9,
                           hatch=hatch, edgecolor='white', linewidth=0.4, zorder=3)
                    if np.isfinite(v) and v >= 0.09:
                        text_color = '#003359' if color == color_stuck else 'white'
                        ax.text(xpos, bottom + v / 2, f'{v * 100:.0f}%', ha='center', va='center',
                               fontsize=annotation_fontsize(pa), color=text_color, fontweight='bold', zorder=4)
                    bottom += v
            if si > 0:
                ax.axvline(block_x[si] - 0.5, color='#B0B0B0', linewidth=0.6, zorder=1)

        ax.set_xticks(block_x)
        ax.set_xticklabels(_share_labels(pa, share_list) if show_xticklabels else [])
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.5, n_shares - 0.5)
        base_path_suffix = '_by_share'

    ax.set_ylim(0, 1)
    # A formatter (not fixed tick labels) keeps the percent labels right when zooming.
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel('Share of simulated BET')
    ax.grid(axis='y', linestyle='--', linewidth=0.7, alpha=0.7, zorder=0)
    if show_legend:
        # No explicit fontsize: the rcParams legend.fontsize above is the one the other batch
        # plots' legends use too.
        ax.legend(handles=legend_handles, loc=legend_loc, bbox_to_anchor=legend_bbox_to_anchor,
                  ncol=legend_ncol, frameon=True, framealpha=0.95, edgecolor='#B0B0B0',
                  **legend_spacing(pa))

    if owns_fig:
        fig.tight_layout()
        base_path = os.path.join(output_folder, f'bet_final_activities_stacked{base_path_suffix}')
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        save_svg_and_pdf(f'{base_path}.svg', pa, dpi=600)
        plt.show()
    return legend_handles
