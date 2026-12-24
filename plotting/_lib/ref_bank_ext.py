import sys; from pathlib import Path as _PathlibPath; _LIB_HERE = str(_PathlibPath(__file__).resolve().parent); (_LIB_HERE not in sys.path) and sys.path.insert(0, _LIB_HERE); import fs_tokens as fs; fs.apply()
"""
Extended DataFrame-driven single-panel reference chart library (02..45) for SCP2000 Figure Studio.
Every function accepts a fixed-column pandas DataFrame `df` as first argument and returns `ax`.
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Wedge, Polygon
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from scipy.stats import gaussian_kde

INK = fs.INK
CAT_PAL = ["#2670A8", "#D97A36", "#459A6E", "#8B5A9E", "#D4526E", "#C9A23F", "#4B9AA6", "#7A828A"]


def _ax(ax=None, figsize=(3.5, 2.9), rect=(0.16, 0.16, 0.78, 0.74)):
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        ax = fig.add_axes(list(rect))
    return ax.figure, ax


# 02_box_summary: group[, subgroup], value[, color]


# 03_violin_box (single-panel multi-group violin + brackets + bottom medians): group, value[, color]


# 04_ridgeline: row, group, value[, facet, p_text, color]


# 05_histogram: value[, group, color]


# 06_strip_jitter: group, value[, size, facet, color]


# 07_dumbbell: item, val1, val2


# 08_forest: item, hr, lo, hi[, pval]


# 09_lollipop: item, value[, val_left, size, gene_notes, b1, b2]


# 11_stacked_bar: sample, category, prop[, top_track1, top_track2]


# 12_slope: id, stage, value[, group]


# 13_waterfall: item, value[, label, mode='bar'|'scurve', horizontal, descending]


# 14_donut: category, value[, color]


# 15_density_scatter: x, y[, facet]


# 17_volcano: feature, logfc, neg_log10_p[, label, size_by_p]


# 18_line_ci: group, x, mean[, lo, hi, facet, grid_cols]


# 19_heatmap_tile: row, col, value[, sig, lower_tri, apex_down]


# 20_heatmap_annotated: row, col, value + meta_df (col, track, color)


# 21_bubble_matrix (4-block Scanpy faceted dotplot): facet, row, col, frac, expr


# 22_km: group, time, surv[, n_risk, show_risk]


# 23_roc: method, fpr, tpr[, auc, color]


# 25_venn: region, count


# 26_enrich_dot (2D pathway impact scatter bubble): term, impact, neg_log10_fdr, signed_p[, label]


# 27_gsea: rank, running_es, hit


# 28_timecourse: group, x, mean, sd[, star]
def plot_timecourse_panel(df: pd.DataFrame, ax=None, figsize=(3.4, 2.8), xlabel="Days",
                          ylabel="Normalized proportion", title=None, panel_letter=None,
                          ylim=None, xticks=None, ref_lines=None, legend_loc="best", legend_ncol=1,
                          end_label=None, x_categorical=False, direct_labels=False, xtick_rot=0):
    """Master for timecourse / line curves (ref: Nat Methods d6a8648f5cea Fig 4b).

    Fixed columns: group, x, mean; optional sd (error bars), lo/hi (shaded band), color, marker,
    ls ("-" or "--"), filled (0 = open marker), star (text after the last point).
    ref_lines: [{"y": 0.59, "label": "MS ceiling", "color": "#5EC4C8"}] dashed horizontal guides.
    end_label: group whose last value is printed at the line end.
    x_categorical: evenly spaced x positions (unevenly spaced doses/rates), tick labels = the x values.
    direct_labels: group names written at the right end of each line (no legend), spaced to avoid overlap. Returns ax.
    """
    fig, ax = _ax(ax, figsize=figsize)
    df = df.copy()
    _xs_raw = list(dict.fromkeys(df["x"]))
    xs_sorted = _xs_raw if (x_categorical and any(isinstance(v, str) for v in _xs_raw)) else sorted(_xs_raw)
    if x_categorical:
        pos = {v: i for i, v in enumerate(xs_sorted)}
        df["x_raw"] = df["x"]
        df["x"] = df["x"].map(pos)
    if direct_labels:   # give the right side to the labels
        n_ch = max(len(str(g)) for g in df["group"].unique())
        p0 = ax.get_position()
        wfig = fig.get_figwidth() * 25.4
        lab_w = (n_ch * 0.19 * 6.5 + 2.0) / wfig
        ax.set_position([p0.x0, p0.y0, max(p0.width - lab_w, p0.width * 0.45), p0.height])
    markers = ["o", "s", "^", "D", "v"]
    pal = ["#334155", "#A855F7", "#64748B", "#2563EB", "#F5A05A"]
    def col1(sub, c, default):
        return sub[c].iloc[0] if (c in sub.columns and pd.notna(sub[c].iloc[0])) else default
    for gi, (g, sub) in enumerate(df.groupby("group", sort=False)):
        sub = sub.sort_values("x")
        col = col1(sub, "color", pal[gi % len(pal)])
        mk = col1(sub, "marker", markers[gi % len(markers)])
        ls = col1(sub, "ls", "-")
        filled = int(col1(sub, "filled", 1)) == 1
        if "lo" in sub.columns and sub["lo"].notna().any():
            ax.fill_between(sub["x"], sub["lo"], sub["hi"], color=col, alpha=0.15, lw=0, zorder=1)
        yerr = sub["sd"] if ("sd" in sub.columns and sub["sd"].notna().any()) else None
        ax.errorbar(sub["x"], sub["mean"], yerr=yerr, marker=mk, markersize=3.6, color=col, ls=ls,
                    lw=1.0, elinewidth=0.65, capsize=1.8, label=str(g), zorder=3,
                    markerfacecolor=col if filled else "white", markeredgecolor=col, markeredgewidth=0.8)
        if "star" in sub.columns and pd.notna(sub["star"].iloc[-1]) and str(sub["star"].iloc[-1]):
            ax.text(float(sub["x"].iloc[-1]) + 0.03 * (df["x"].max() - df["x"].min()), float(sub["mean"].iloc[-1]),
                    str(sub["star"].iloc[-1]), va="center", ha="left", fontsize=5.8, fontweight="bold", color=col)
        if end_label is not None and str(g) == str(end_label):
            ax.text(float(sub["x"].iloc[-1]), float(sub["mean"].iloc[-1]) + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    f"{float(sub['mean'].iloc[-1]):.2f}", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=col)
    for rl in ref_lines or []:
        c = rl.get("color", "#9E9E9E")
        ax.axhline(rl["y"], color=c, lw=0.8, ls="--", zorder=0)
        if rl.get("label"):
            ax.text(ax.get_xlim()[0], rl["y"], " " + rl["label"], ha="left", va="bottom", fontsize=6.5, color=c)
    if x_categorical:
        ax.set_xticks(range(len(xs_sorted)))
        ax.set_xticklabels([str(v) if isinstance(v, str) else f"{v:g}" for v in xs_sorted])
        ax.set_xlim(-0.35, len(xs_sorted) - 0.65)
    else:
        ax.set_xticks(xticks if xticks is not None else xs_sorted)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if direct_labels:
        ends = []
        for g, sub in df.groupby("group", sort=False):
            sub = sub.sort_values("x")
            c = sub["color"].iloc[0] if ("color" in sub.columns and pd.notna(sub["color"].iloc[0])) else INK
            ends.append([float(sub["mean"].iloc[-1]), str(g), c])
        ends.sort(key=lambda e: e[0])
        y0, y1 = ax.get_ylim()
        hmm = ax.get_position().height * fig.get_figheight() * 25.4
        gap = 2.9 / hmm * (y1 - y0)
        ys = [e[0] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        over = ys[-1] - (y1 - gap / 2) if ys else 0
        if over > 0:
            ys = [y - over for y in ys]
        xr = ax.get_xlim()[1]
        dx = xr - ax.get_xlim()[0]
        for (yv, g, c), yl in zip(ends, ys):
            need_leader = abs(yl - yv) > gap * 0.3
            tx = xr + (0.048 if need_leader else 0.02) * dx
            if need_leader:
                ax.plot([xr + 0.006 * dx, xr + 0.040 * dx], [yv, yl], color=c, lw=0.45, clip_on=False)
            ax.text(tx, yl, g, fontsize=6.5, color=c, ha="left", va="center", clip_on=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=7.0, color=INK)
    ax.set_ylabel(ylabel, fontsize=7.0, color=INK)
    ax.tick_params(labelsize=6.5, length=2, width=0.5)
    if xtick_rot:
        ax.tick_params(axis="x", rotation=xtick_rot)
    if title:
        ax.set_title(title, fontsize=6.6, color=INK)
    if direct_labels:
        pass
    elif legend_loc == "below":   # legend under the axes; the axes shrink to make room
        n = df["group"].nunique()
        lines = -(-n // legend_ncol)
        pos = ax.get_position()
        hfig = ax.figure.get_figheight() * 25.4
        cut = (lines * 3.3 + 2.8) / hfig
        ax.set_position([pos.x0, pos.y0 + cut, pos.width, pos.height - cut])
        ax_h_mm = (pos.height - cut) * hfig
        ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(-0.38, -7.4 / ax_h_mm),
                  ncol=legend_ncol, handlelength=0.88, handletextpad=0.18, columnspacing=0.36, borderaxespad=0, labelspacing=0.25)
    else:
        ax.legend(frameon=False, fontsize=6.5, loc=legend_loc, ncol=legend_ncol, handlelength=1.6, columnspacing=0.8)
    if panel_letter:
        fs.panel_tag(ax, panel_letter)
    return ax


# 30_alluvial: source, target, value


# 31_network: source, target, weight[, node_scores]


# 32_cluster_profile: cluster, feature, size_val, color_val[, bar_val, mode='dot'|'heatmap']


# 33_atlas_ring: ring1, ring2, weight[, score_val, full_disc, cmap]


# 34_circular_bar: label, group, val1[, val2, inner_tree]


# 35_circular_heatmap: sector, track, value


# 36_kinase_panels: item, value[, facet]


# 37_top_journal_panels: funky scorecard, pseudotime 2-wave heatmap, spatial ROI zoom


# 41_ternary_simplex: a, b, c, color_val[, label] — full 3-way grid, ticks, threshold triangles, colorbar, corner notes, non-overlapping callouts


# 42_tornado_track: track, locus_id, rel_kb, signal[, group_breaks]


# 43_genome_arc_track: track, pos_kb, signal + arcs + gene exons


# 44_fishplot_clone: [patient,] time_idx, clone, frac — supports 10-patient 2x5 small-multiples grid matching 8996baad1dca Fig 2a!


# 45_quadrant_scatter: feature, x, y[, label, banner_mode, zero_axes]


# ==============================================================================
# VirTues (Nature 2026, f64c37e7e0c2) Extensions & New Chart Types (46..49)
# Strict typography guarantee: minimum font size >= 6.5 pt, zero overlap, zero clip.
# ==============================================================================
from scipy.spatial import Voronoi


def _clip_poly_box(poly: np.ndarray, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping against axis-aligned rectangle."""
    def clip_edge(pts, inside_fn, intersect_fn):
        if len(pts) == 0:
            return pts
        out = []
        s = pts[-1]
        for e in pts:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        return np.array(out, dtype=float) if len(out) else np.empty((0, 2))

    p = np.asarray(poly, dtype=float)
    p = clip_edge(p, lambda q: q[0] >= xmin, lambda s, e: [xmin, s[1] + (e[1] - s[1]) * (xmin - s[0]) / (e[0] - s[0] + 1e-12)])
    p = clip_edge(p, lambda q: q[0] <= xmax, lambda s, e: [xmax, s[1] + (e[1] - s[1]) * (xmax - s[0]) / (e[0] - s[0] + 1e-12)])
    p = clip_edge(p, lambda q: q[1] >= ymin, lambda s, e: [s[0] + (e[0] - s[0]) * (ymin - s[1]) / (e[1] - s[1] + 1e-12), ymin])
    p = clip_edge(p, lambda q: q[1] <= ymax, lambda s, e: [s[0] + (e[0] - s[0]) * (ymax - s[1]) / (e[1] - s[1] + 1e-12), ymax])
    return p


# ------------------------------------------------------------------------------
# 46_contour_trajectory: Pre -> On -> Post 2D KDE contour + centroid shift arrows
# Fixed columns: x, y, group, timepoint[, space]
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 47_radial_neighbourhood_fan: Voronoi cell slice + green arrow + radial fan
# Fixed columns: cell_type, value_signature, value_background[, color]
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 48_symbol_strip_benchmark: Multi-dataset / multi-marker symbol strip benchmark
# Fixed columns: column, group, method, mask_mode, value[, color]
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 49_mask_predict_triplet: Masking schematic + Masked / Predicted / Original heatmaps
# Fixed columns: sample_group, role, row, col, value[, is_masked]
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# Extended 22_km: Kaplan-Meier curve with `show_end_counts=True` ("N/events")
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# Extended 10_bar_grouped / 24_bar_dots: SCP2000 barplot with `y_break=(0.08, 0.45)`
# ------------------------------------------------------------------------------
def _draw_break_slashes_ext(ax_bot, ax_top):
    dx, dy = 0.030, 0.050
    kw = dict(color="#334155", lw=0.80, clip_on=False, zorder=10)
    ax_bot.plot([-dx, +dx], [1.0 - dy, 1.0 + dy], transform=ax_bot.transAxes, **kw)
    ax_top.plot([-dx, +dx], [-dy * 0.42, +dy * 0.42], transform=ax_top.transAxes, **kw)


# ------------------------------------------------------------------------------
# Clean >=6.5 pt upgrades for existing chart types used in VirTues (02, 08, 11, 14, 15, 29, 34)
# ------------------------------------------------------------------------------


