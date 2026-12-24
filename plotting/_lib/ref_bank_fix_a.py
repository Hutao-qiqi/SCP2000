import sys; from pathlib import Path as _PathlibPath; _LIB_HERE = str(_PathlibPath(__file__).resolve().parent); (_LIB_HERE not in sys.path) and sys.path.insert(0, _LIB_HERE); import fs_tokens as fs; fs.apply()
"""
High-fidelity single-panel reference chart functions for types 01-22 (Part A chart refinementes).
Every public function accepts a fixed-column pandas DataFrame `df` as its first argument
and returns `ax` (creating a standalone Figure automatically when `ax is None`).
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, Wedge
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb, to_hex
from matplotlib.ticker import FormatStrFormatter, FixedLocator
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from scipy.stats import gaussian_kde
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist

INK = fs.INK


def _get_fig_bbox(ax=None, figsize=(3.8, 3.2), default_box=(0.14, 0.15, 0.80, 0.76)):
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        return fig, default_box
    fig = ax.figure
    bb = ax.get_position()
    ax.remove()
    return fig, (bb.x0, bb.y0, bb.width, bb.height)


# ==============================================================================
# 04_ridgeline: Multi-group overlapping ridgeline density facets (a90a4b4f9b4e_fig7n)
# Fixed columns: facet, row, group, value, p_text
# ==============================================================================


# ==============================================================================
# 05_histogram: Paired top/bottom rectangular binned histograms + KDE (d6a8_ed10d/e)
# Fixed columns: facet, group, value, p_text
# ==============================================================================


# ==============================================================================
# 06_strip_jitter: Strip-jitter + vertical mean±SEM + multi-tier P brackets (d6a8_fig2a)
# Fixed columns: group, value (optional: color)
# ==============================================================================
def plot_strip_brackets_sem(
    df: pd.DataFrame,
    ax=None,
    figsize=(2.8, 3.2),
    ylabel="Genomic coverage (%)",
    title="EnhBiv",
    brackets=None,
    palette=None,
    panel_letter="a",
):
    fig, (x0, y0, W, H) = _get_fig_bbox(ax, figsize=figsize, default_box=(0.20, 0.14, 0.74, 0.75))
    ax_m = fig.add_axes([x0, y0, W, H])
    groups = list(dict.fromkeys(df["group"]))
    if palette is None:
        palette = ["#334155", "#DC2626", "#EAB308", "#15803D"]
    rng_local = np.random.default_rng(106)

    ymax_data = float(df["value"].max())
    ymin_data = min(0.0, float(df["value"].min()))
    span = max(ymax_data - ymin_data, 0.5)

    for gi, grp in enumerate(groups):
        vals = df.loc[df["group"] == grp, "value"].dropna().to_numpy(dtype=float)
        jit = rng_local.uniform(-0.21, 0.21, size=len(vals))
        col = palette[gi % len(palette)]
        ax_m.scatter(gi + jit, vals, s=10.5, c=col, alpha=0.85, edgecolors="#334155", linewidths=0.25, zorder=2)

        mu = float(np.mean(vals))
        sem = float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1)))
        ax_m.errorbar(gi, mu, yerr=sem, fmt="o", markersize=3.8, color="#334155",
                      ecolor="#334155", elinewidth=0.95, capsize=2.4, capthick=0.85, zorder=5)

    if brackets:
        y_cur = ymax_data + 0.10 * span
        step = 0.145 * span
        leg_h = 0.032 * span
        for i1, i2, p_lbl in brackets:
            ax_m.plot([i1, i1, i2, i2], [y_cur - leg_h, y_cur, y_cur, y_cur - leg_h],
                      color="#334155", lw=0.65, zorder=4)
            ax_m.text(0.5 * (i1 + i2), y_cur + 0.015 * span, str(p_lbl),
                      ha="center", va="bottom", fontsize=5.3, color=INK, zorder=5)
            y_cur += step
        ax_m.set_ylim(ymin_data, y_cur + 0.08 * span)
    else:
        ax_m.set_ylim(ymin_data, ymax_data + 0.18 * span)

    ax_m.set_xlim(-0.55, len(groups) - 0.45)
    ax_m.set_xticks(np.arange(len(groups)))
    ax_m.set_xticklabels(groups, fontsize=5.8, color=INK)
    ax_m.set_ylabel(ylabel, fontsize=6.5, color=INK)
    if title:
        ax_m.set_title(title, fontsize=6.8, fontweight="normal", pad=4.0, color=INK)
    ax_m.spines["top"].set_visible(False)
    ax_m.spines["right"].set_visible(False)
    if panel_letter:
        fig.text(0.02, 0.93, panel_letter.lower(), fontsize=9.5, fontweight="bold", color=INK)
    return ax_m


# ==============================================================================
# 08_forest (A): 14-row Cox forest + left HR + right 4 cols + bottom risk bar (08f7_fig3a/c)
# Fixed columns: item, hr, lo, hi, pval, padj
# ==============================================================================


# ==============================================================================
# 08_forest (B): Two-arm clinical trial subgroup forest plot (3797fa8dc55d_fig5c)
# Fixed columns: item, n_arm1, n_arm2, hr, lo, hi
# ==============================================================================


# ==============================================================================
# 08_forest (C): Vertical effect-size forest + genotype inset + CPM bar (b567_fig3c)
# Fixed columns: item, est, lo, hi, color, expr
# ==============================================================================


# ==============================================================================
# 09_lollipop (A): CIMA Factor 7 horizontal lollipop + Batch strips + pink highlight
# Fixed columns: item, value, b1, b2, genes_red, genes_blk, highlight
# ==============================================================================


# ==============================================================================
# 09_lollipop (B): Ranked 50-celltype vertical stem+dot lollipop (1ffb_fig5b3)
# Fixed columns: item, value, color
# ==============================================================================


# ==============================================================================
# 11_stacked_bar (A): 18-state ChromHMM stacked bar + 3x6 legend grid (d6a8_fig2h)
# Fixed columns: sample, state, prop, color
# ==============================================================================


# ==============================================================================
# 11_stacked_bar (B): Horizontal 100% bar + white % numbers + rounded pill tags (fab_fig1g)
# Fixed columns: row, row_bg, category, pct, color
# ==============================================================================


# ==============================================================================
# 13_waterfall (A): 65 descending colored narrow mini-boxplots + dashed line (1ffb_fig6c)
# Fixed columns: item, med, q25, q75, lo, hi, color
# ==============================================================================


# ==============================================================================
# 13_waterfall (B): 22 bidirectional bars with opposite-side x=0 labels (3797_fig1e)
# Fixed columns: item, value, group
# ==============================================================================


# ==============================================================================
# 13_waterfall (C): 0-870 smooth L-drop curve + top Combined score cbar (3797_fig8a)
# Fixed columns: rank, variability, comb_score, label
# ==============================================================================


# ==============================================================================
# 14_donut: Genuine center-hollow donut ring panel (single or paired, 1ffb_fig5b1/b2)
# Fixed columns: donut_id, category, pct, color, center_text
# ==============================================================================


# ==============================================================================
# 16_scatter_regression: Dual OLS lines + Annotation level shape legend (b567_fig1e)
# Fixed columns: x, y, group, shape_group, label, color
# ==============================================================================


# ==============================================================================
# 17_volcano (A): 4000+ dense volcano + 16 non-overlapping rounded gene boxes (a90a_fig7i/r)
# Fixed columns: feature, logfc, neg_log10_p, label (optional: box_x, box_y)
# ==============================================================================


# ==============================================================================
# 17_volcano (B): Dot-size volcano + 4-tier -log10 Padj size legend (d6a8_fig3b)
# Fixed columns: feature, logfc, neg_log10_p, label
# ==============================================================================


# ==============================================================================
# 18_line_ci (A): 2x2 ATAC Tn5 footprint facets + ACGT motif logo insets (3797_fig8b)
# Fixed columns: facet, group, x, mean, lo, hi
# ==============================================================================
def _draw_motif_logo(logo_ax, motif_str):
    base_cols = {"A": "#16A34A", "C": "#2563EB", "G": "#D97706", "T": "#DC2626"}
    L = len(motif_str)
    logo_ax.set_xlim(0, L)
    logo_ax.set_ylim(0, 2.0)
    logo_ax.spines["top"].set_visible(False)
    logo_ax.spines["right"].set_visible(False)
    logo_ax.set_xticks([])
    logo_ax.set_yticks([0, 2])
    logo_ax.tick_params(axis="y", labelsize=3.8, length=1.2, pad=0.8)

    rng_m = np.random.default_rng(seed=sum(ord(c) for c in motif_str))
    for i, ch in enumerate(motif_str):
        sec = [b for b in "ACGT" if b != ch][int(rng_m.integers(0, 3))]
        h_dom = float(rng_m.uniform(1.15, 1.78))
        h_sec = float(rng_m.uniform(0.12, 0.28))
        y_cur = 0.0
        for base_b, h_b in [(sec, h_sec), (ch, h_dom)]:
            tp = TextPath((0, 0), base_b, size=1.0, prop=dict(family="DejaVu Sans", weight="bold"))
            bb = tp.get_extents()
            sx = 0.84 / max(bb.width, 1e-3)
            sy = h_b / max(bb.height, 1e-3)
            tr = Affine2D().translate(-bb.x0, -bb.y0).scale(sx, sy).translate(i + 0.08, y_cur)
            patch = mpatches.PathPatch(tr.transform_path(tp), facecolor=base_cols.get(base_b, "#334155"),
                                       edgecolor="none")
            logo_ax.add_patch(patch)
            y_cur += h_b + 0.03


# ==============================================================================
# 18_line_ci (B): Stacked Group 3/4 TSS +-5kb profiles with bimodal EnhBiv dip (d6a8_fig2e)
# Fixed columns: facet, group, x, mean, lo, hi
# ==============================================================================


# ==============================================================================
# 19_heatmap_tile (A): Top+left clustered corr heatmap with cell numbers + stars (08f7_fig4e)
# Fixed columns: row, col, value, sig
# ==============================================================================


# ==============================================================================
# 19_heatmap_tile (B): 36x36 inverted apex-down triangle + 4-module tree + 2 cbars (8996_fig2d)
# Fixed columns: i, j, corr, pval, module
# ==============================================================================


# ==============================================================================
# 19_heatmap_tile (C): 4-col GO heatmap + 2-row colored top strip + bottom cbar (a90a_fig6h)
# Fixed columns: row, col, value
# ==============================================================================


# ==============================================================================
# 20_heatmap_annotated (A): 90-sample x 4-module heatmap + 8 top tracks + legends (3797_fig4a)
# Fixed columns: module, row, col, value
# ==============================================================================


# ==============================================================================
# 20_heatmap_annotated (B): Left colored tree + 48x36 Blues heatmap + right 3 tracks + bars (a90a_fig1j)
# Fixed columns: row_idx, gene, value
# ==============================================================================


# ==============================================================================
# 20_heatmap_annotated (C): 30x13 vertical regulon heatmap + right (n) counts (dbd0_fig4a)
# Fixed columns: row, col, value, sig, n_targets
# ==============================================================================


# ==============================================================================
# 21_bubble_matrix (A): 4-facet Scanpy dotplot + 2-row Target pathway strips (a90a_fig6g)
# Fixed columns: facet, row, col, frac, expr
# ==============================================================================


# ==============================================================================
# 21_bubble_matrix (B): Collision-free PsychAD bubble matrix + size & trait legends
# Fixed columns: row, col, size_val, color_val (optional: mark, row_group, col_color, right_strip)
# ==============================================================================


# ==============================================================================
# 21_bubble_matrix (C): 5 staggered class-header sub-matrices + size legend (b567_fig4f)
# Fixed columns: block, row, col, prob, col_color
# ==============================================================================


# ==============================================================================
# 22_km: Step KM survival curves + 0.50 median drop-lines + aligned risk table
# Fixed columns: group, time, surv (optional: censor)
# ==============================================================================
