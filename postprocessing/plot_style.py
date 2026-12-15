"""Shared look of all plots: matplotlib backend, fonts, legends, figure size and saving."""
import os

import matplotlib
try:
    import tkinter  # noqa: F40 - only used to test Tk availability
    matplotlib.use('TkAgg')
except ImportError:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as _font_manager


# Times-like serif for every text of every plot (axis labels, ticks, legends, annotations).
# Times New Roman itself is rarely installed on Linux; its metric clones are, but matplotlib's
# font cache only lists what was installed when the cache was built and never scans the
# TeX font tree, so without this registration every "serif" request silently falls back to
# DejaVu Serif. The per-plot rcParams updates below keep naming the same family list.
TIMES_FONT_FAMILIES = ["Times New Roman", "Nimbus Roman", "Tinos", "TeX Gyre Termes", "Liberation Serif",
                       "DejaVu Serif"]


def _register_times_fonts():
    known = {f.name for f in _font_manager.fontManager.ttflist}
    if "Times New Roman" in known:
        return
    for path in _font_manager.findSystemFonts():
        name = os.path.basename(path).lower()
        if any(key in name for key in ('nimbusroman', 'tinos', 'texgyretermes-', 'liberationserif', 'times')):
            try:
                _font_manager.fontManager.addfont(path)
            except Exception:   # unreadable / unsupported font file - the next candidate serves
                pass


_register_times_fonts()
plt.rcParams.update({"font.family": "serif", "font.serif": TIMES_FONT_FAMILIES, "mathtext.fontset": "stix"})


# ── Fonts and legends ────────────────────────────────────────────────────────

def font_rcparams(pa, axes=10, ticks=(10, 10), legend=9, **extra):
    """rcParams of a batch plot: Times-like serif, axis-label / tick / legend font sizes with the
    plot's defaults unless the YAML sets axis_label_fontsize / tick_label_fontsize /
    legend_fontsize (each ~ = default)."""
    pa = pa or {}
    ticks = pa.get('tick_label_fontsize') or ticks
    if not isinstance(ticks, (tuple, list)):
        ticks = (ticks, ticks)
    return {
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": TIMES_FONT_FAMILIES,
        "axes.labelsize": pa.get('axis_label_fontsize') or axes,
        "xtick.labelsize": ticks[0],
        "ytick.labelsize": ticks[1],
        "legend.fontsize": pa.get('legend_fontsize') or legend,
        **extra,
    }


def annotation_fontsize(pa, default=7):
    """Font size of the numbers written into a plot (values on bars, point labels):
    annotation_fontsize (YAML) or the plot's default."""
    return (pa or {}).get('annotation_fontsize') or default


def legend_spacing(pa, compact=False):
    """Vertical tightness of the legends of the batch plots: labelspacing (rows, in font-size
    units, matplotlib default 0.5) and borderpad (frame padding, default 0.4) from the YAML
    keys legend_labelspacing / legend_borderpad, compact by default. compact=True tightens
    every spacing further (rows, frame padding, handle length, handle-to-text and column gaps)
    for a legend that has to cover as little of the plot as possible."""
    pa = pa or {}
    spacing = {'labelspacing': float(pa.get('legend_labelspacing', 0.25)),
               'borderpad': float(pa.get('legend_borderpad', 0.3)),
               'handletextpad': 0.5, 'columnspacing': 1.2}
    if compact:
        spacing.update(labelspacing=min(spacing['labelspacing'], 0.15), borderpad=min(spacing['borderpad'], 0.2),
                       handletextpad=0.3, columnspacing=0.8, handlelength=1.4, borderaxespad=0.3)
    return spacing


def place_lever_legend(ax, fig, handles, pa, cfg_prefix, ylim):
    """Lever legend of the grouped bar / box charts, tuned per plot through the YAML keys
    <cfg_prefix>_legend_fontsize / _legend_ncol / _legend_loc / _legend_compact (each omitted ->
    the global legend settings). _legend_loc is a matplotlib loc inside the axes, or 'above':
    outside, centred over the axes, so it never covers a bar (the saved file grows by its
    height). _legend_ncol is an upper bound: a legend wider than the axes (the figure, for
    'above') drops columns until it fits, down to one. Call after the layout is final, so the
    width check sees the axes' real size. Returns the legend."""
    pa = pa or {}
    cfg = {k: pa.get(f'{cfg_prefix}_legend_{k}') for k in ('fontsize', 'ncol', 'loc', 'compact', 'gap_pt')} if cfg_prefix else {}
    spacing = legend_spacing(pa, compact=bool(cfg.get('compact')))
    ncol_max = int(cfg['ncol']) if cfg.get('ncol') else (2 if len(handles) > 3 else 1)
    above = cfg.get('loc') == 'above'
    if above:
        # _legend_gap_pt: extra space between the axes' top edge and the legend, in points.
        ax_height_pt = ax.get_position().height * fig.get_figheight() * 72
        gap = float(cfg.get('gap_pt') or 0) / ax_height_pt
        placement = dict(loc='lower center', bbox_to_anchor=(0.5, 1.0 + gap))
    else:
        # With a fixed upper limit there may be no headroom, so let matplotlib pick the emptiest spot.
        placement = dict(loc=cfg.get('loc') or ('best' if ylim is not None and ylim[1] is not None else 'upper left'))
    renderer = fig.canvas.get_renderer()
    limit = 0.98 * (fig.bbox.width if above else ax.get_window_extent(renderer).width)
    for ncol in range(ncol_max, 0, -1):
        leg = ax.legend(handles=handles, ncol=ncol, frameon=True, framealpha=0.95, edgecolor='#B0B0B0',
                        **({'fontsize': cfg['fontsize']} if cfg.get('fontsize') else {}), **spacing, **placement)
        if ncol == 1 or leg.get_window_extent(renderer).width <= limit:
            return leg
        leg.remove()
    return leg


def ylabel_text(pa, key, default, **fields):
    """Y-axis label of a plot: the YAML value of `key` if set (with {placeholders} filled from
    fields, e.g. {statistic} = 'Averaged' / 'Median'), else the built-in default."""
    custom = (pa or {}).get(key)
    return str(custom).format(**fields) if custom else default


# ── Figure size and saving ───────────────────────────────────────────────────

_FIT_PAD_IN = 0.02   # margin around the content of a size-fitted figure (inches, each side)


def fit_saved_size(fig, width_in=None, height_in=None, pad_in=_FIT_PAD_IN, n_iter=4):
    """Resize the canvas so that the SAVED figure (bbox_inches='tight', pad_inches=pad_in)
    measures width_in x height_in inches - the figure then drops into a paper column at 100 %,
    with the font sizes exactly as configured, instead of being scaled by LaTeX. Either
    dimension may be None (left as the plot made it). The tight bbox is content-dependent, so
    the canvas is corrected iteratively: canvas += target - measured."""
    if not width_in and not height_in:
        return
    target_w = float(width_in) - 2 * pad_in if width_in else None
    target_h = float(height_in) - 2 * pad_in if height_in else None
    for _ in range(n_iter):
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        w, h = fig.get_size_inches()
        dw = target_w - bbox.width if target_w else 0.0
        dh = target_h - bbox.height if target_h else 0.0
        if abs(dw) < 0.005 and abs(dh) < 0.005:
            break
        fig.set_size_inches(max(w + dw, 1.0), max(h + dh, 1.0))
        if fig.get_layout_engine() is not None:
            fig.get_layout_engine().execute(fig)
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    for name, target, got in (('width', target_w, bbox.width), ('height', target_h, bbox.height)):
        if target and abs(got - target) > 0.05:
            print(f"WARNING: saved figure {name} is {got + 2 * pad_in:.2f} in, not the requested "
                  f"{target + 2 * pad_in:.2f} in - content of fixed size (legend, labels) does not fit; "
                  f"reduce the font sizes or the legend")


def with_figure_size_mm(params_analysis, key):
    """Copy of params_analysis in which a plot's own <key>: [width, height] in mm (either may be
    ~) replaces the global saved size figure_width_in / figure_height_in for that plot."""
    pa = dict(params_analysis or {})
    size_mm = pa.get(key) or [None, None]
    if not (isinstance(size_mm, (list, tuple)) and len(size_mm) == 2
            and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0) for v in size_mm)):
        raise ValueError(f"{key} must be [width, height] in mm (either may be ~), got {size_mm}")
    for name, value in zip(('figure_width_in', 'figure_height_in'), size_mm):
        if value is not None:
            pa[name] = value / 25.4
    return pa


def show_as_saved(fig, pad_in=_FIT_PAD_IN):
    """Make the live figure (the plt.show() window) look like the saved file: the canvas takes
    the size of the tight bounding box and the axes move into it. A size-fitted figure is saved
    cropped to its content (bbox_inches='tight'), so labels may lie outside the canvas and the
    window would cut them off. Call AFTER saving - it changes the live figure."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    new_width, new_height = box.width + 2 * pad_in, box.height + 2 * pad_in
    for axis in fig.axes:
        pos = axis.get_position()
        axis.set_position([(pos.x0 * width - box.x0 + pad_in) / new_width,
                           (pos.y0 * height - box.y0 + pad_in) / new_height,
                           pos.width * width / new_width, pos.height * height / new_height])
    fig.set_size_inches(new_width, new_height, forward=True)


def save_svg_and_pdf(full_path, pa=None, dpi=300):
    """Save the current figure under full_path (an .svg path) and as the same file with a .pdf
    extension, tight bounding box, so every batch plot is available in both formats. With
    figure_width_in / figure_height_in (YAML) the saved files get exactly that size (see
    fit_saved_size), e.g. 7.16 in = the two-column text width of an IEEE page."""
    base = full_path[:-4] if full_path.endswith('.svg') else full_path
    pa = pa or {}
    fit = pa.get('figure_width_in') or pa.get('figure_height_in')
    if fit:
        fit_saved_size(plt.gcf(), pa.get('figure_width_in'), pa.get('figure_height_in'))
    for ext in ('svg', 'pdf'):
        plt.savefig(f'{base}.{ext}', dpi=dpi, bbox_inches='tight', format=ext,
                    **({'pad_inches': _FIT_PAD_IN} if fit else {}))
        print(f"Saved plot to {base}.{ext}")


# ── Colours ─────────────────────────────────────────────────────────────────

TUM_ORANGE = '#E37222'
