import sys; from pathlib import Path as _PathlibPath; _LIB_HERE = str(_PathlibPath(__file__).resolve().parent); (_LIB_HERE not in sys.path) and sys.path.insert(0, _LIB_HERE); import fs_tokens as fs; fs.apply()
"""
Reusable DataFrame-driven single-panel reference chart functions for SCP2000 Figure Studio.
Every function accepts a fixed-column pandas DataFrame `df` as first argument and returns `ax`
(creating a standalone Figure automatically when `ax is None`).
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex

INK = fs.INK

# Standard non-method category palette (generic cell-class fallback colors)
BRAIN_PALETTE = {
    "EN": "#1E88C8",
    "IN": "#1B9E77",
    "Oligo": "#CFE6A8",
    "Astro": "#C9AD7E",
    "OPC": "#FAD643",
    "Immune": "#D62828",
    "Micro": "#EE5A45",
    "Microglia": "#E04E4E",
    "Endo": "#E8A86B",
    "Mural": "#C97B9C",
    "VLMC": "#8E5B88",
    "SMC": "#5B4A78",
    "PC": "#B68CB8",
    "PVM": "#B83B5E",
}


def _ensure_ax(ax=None, figsize=(3.4, 2.8)):
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        ax = fig.add_axes([0.16, 0.16, 0.78, 0.74])
    return ax.figure, ax


def _ramp_scp2000(n):
    """SCP2000 Fig 2b color ramp: light grey -> mint -> sand -> teal -> fs.RED."""
    stops = ["#DADADA", "#BFDDD0", "#DCC98E", "#4A9AA5"]
    if n <= 1:
        return [fs.RED]
    cmap = LinearSegmentedColormap.from_list("scp2000_ramp", stops)
    cols = [to_hex(cmap(i / max(1, n - 2))) for i in range(n - 1)]
    cols.append(fs.RED)
    return cols


# ------------------------------------------------------------------------------
# 1. SCP2000 Fig 2b unified bar chart (10_bar_grouped / 24_bar_dots)
#    Fixed columns: facet, method, value (optional: q25, q75, star)
# ------------------------------------------------------------------------------
def _draw_break_slashes_ext(ax_bot, ax_top):
    dx, dy = 0.030, 0.050
    kw = dict(color="#334155", lw=0.80, clip_on=False, zorder=10)
    ax_bot.plot([-dx, +dx], [1.0 - dy, 1.0 + dy], transform=ax_bot.transAxes, **kw)
    ax_top.plot([-dx, +dx], [-dy * 0.42, +dy * 0.42], transform=ax_top.transAxes, **kw)


# ------------------------------------------------------------------------------
# 2. UpSet intersection plot with left set bars & optional dendrogram (38_upset)
#    Fixed columns: pattern ('&'-joined sets), size (optional: color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 3. Multi-track regional locus Manhattan + gene model (39_locus_manhattan)
#    Fixed columns: track, pos_mb, neg_log10_p (optional: pip, label, track_color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 4. Circos genome-wide cis/trans chord link diagram (40_circos_chord)
#    Fixed columns: source_chr, source_pos, target_chr, target_pos, label (optional: color, source_label)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 5. Annotated significance bubble matrix (21_bubble_matrix)
#    Fixed columns: row, col, size_val, color_val (optional: mark, row_group, col_color, right_strip)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 6. Multi-group log/linear scatter with OLS regression & R^2 (16_scatter_regression)
#    Fixed columns: x, y, group, label (optional: shape_group, color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 7. Embedding with optional trajectory skeleton / header table / continuous cmap (29_embedding)
#    Fixed columns: x, y, group_or_val (optional: color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 8. Multi-facet peak/density profile around x=0 (18_line_ci)
#    Fixed columns: facet, x, y (optional: color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 9. Alpha-graded multi-tier stacked barplot (11_stacked_bar)
#    Fixed columns: category, tier, value (optional: base_color)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 10. Vertical effect-size CI forest + genotype boxplot inset + CPM strip (08_forest)
#     Fixed columns: item, est, lo, hi, expr (optional: color, shape)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 11. Multi-class GO enrichment dotplot (26_enrich_dot)
#     Fixed columns: term, group, fold_enrich, neg_log10_fdr
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# 12. Faceted genotype violin + inner boxplot + P-value + optional DAG (03_violin_box)
#     Fixed columns: facet, genotype, value (optional: p_text)
# ------------------------------------------------------------------------------
def plot_faceted_genotype_violin(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.8, 3.4),
    xlabel="Genotype",
    ylabel="Gene expression",
    violin_color="#C9AD7E",
    dag_spec: dict = None,
    panel_letter=None,
):
    fig = ax.figure if ax is not None else plt.figure(figsize=figsize, dpi=300)
    if ax is not None:
        bbox = ax.get_position(); ax.remove()
        x0, y0, W, H = bbox.x0, bbox.y0, bbox.width, bbox.height
    else:
        x0, y0, W, H = 0.14, (0.34 if dag_spec else 0.16), 0.82, (0.56 if dag_spec else 0.74)

    facets = list(dict.fromkeys(df["facet"]))
    nf = len(facets)
    gap = W * 0.04
    fw = (W - gap * max(0, nf - 1)) / nf
    hdr_h = H * 0.12
    body_h = H - hdr_h
    ymin, ymax = float(df["value"].min()) - 0.6, float(df["value"].max()) + 1.4
    first_ax = None

    for i, fac in enumerate(facets):
        fx = x0 + i * (fw + gap)
        sub_ax = fig.add_axes([fx, y0, fw, body_h])
        hdr_ax = fig.add_axes([fx, y0 + body_h, fw, hdr_h])
        hdr_ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#EAE0D0", edgecolor="none"))
        hdr_ax.axis("off")
        hdr_ax.text(0.5, 0.5, str(fac), ha="center", va="center", fontsize=6.2, fontstyle="italic", color=INK)

        sub = df[df["facet"] == fac]
        genos = list(dict.fromkeys(sub["genotype"]))
        data_g = [sub.loc[sub["genotype"] == g, "value"].to_numpy(dtype=float) for g in genos]
        pos = np.arange(len(genos))

        parts = sub_ax.violinplot(data_g, positions=pos, widths=0.72, showmeans=False, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(violin_color); pc.set_edgecolor("none"); pc.set_alpha(0.88)

        sub_ax.boxplot(data_g, positions=pos, widths=0.14, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor="#D9D9D9", edgecolor="#334155", lw=0.6),
                       medianprops=dict(color="#334155", lw=0.9),
                       whiskerprops=dict(color="#334155", lw=0.6), capprops=dict(lw=0))

        if "p_text" in sub.columns and sub["p_text"].notna().any():
            ptxt = str(sub["p_text"].dropna().iloc[0])
            sub_ax.text(0.05, 0.94, ptxt, transform=sub_ax.transAxes, ha="left", va="top", fontsize=5.6, color=INK)

        sub_ax.set_xticks(pos); sub_ax.set_xticklabels(genos, fontsize=5.6)
        sub_ax.set_ylim(ymin, ymax)
        sub_ax.spines["top"].set_visible(False); sub_ax.spines["right"].set_visible(False)
        if i == 0:
            sub_ax.set_ylabel(ylabel, fontsize=6.5, color=INK)
            first_ax = sub_ax
        else:
            sub_ax.set_yticks([])
            sub_ax.spines["left"].set_visible(False)

    fig.text(x0 + 0.5 * W, y0 - 0.09, xlabel, ha="center", va="top", fontsize=6.4, color=INK)

    if dag_spec:
        dax = fig.add_axes([x0 + 0.06 * W, 0.03, 0.88 * W, 0.20])
        dax.set_xlim(0, 1); dax.set_ylim(0, 1); dax.axis("off")
        dax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#EAE0D0", edgecolor="none"))
        dax.text(0.14, 0.76, str(dag_spec.get("snp", "")), ha="center", va="center", fontsize=5.8, color=INK)
        dax.text(0.45, 0.76, str(dag_spec.get("cis", "")), ha="center", va="center", fontsize=5.8, fontstyle="italic", color=INK)
        dax.text(0.84, 0.76, str(dag_spec.get("trans", "")), ha="center", va="center", fontsize=5.8, fontstyle="italic", color=INK)
        dax.text(0.65, 0.16, str(dag_spec.get("trait", "")), ha="center", va="center", fontsize=5.8, color=INK)
        dax.annotate("", xy=(0.37, 0.76), xytext=(0.24, 0.76), arrowprops=dict(arrowstyle="->", lw=0.65, color=INK))
        dax.annotate("", xy=(0.75, 0.76), xytext=(0.53, 0.76), arrowprops=dict(arrowstyle="->", lw=0.65, color=INK))
        dax.annotate("", xy=(0.62, 0.26), xytext=(0.48, 0.66), arrowprops=dict(arrowstyle="->", lw=0.65, color=INK))
        dax.annotate("", xy=(0.68, 0.26), xytext=(0.82, 0.66), arrowprops=dict(arrowstyle="->", lw=0.65, color=INK))
        if dag_spec.get("pp1") is not None:
            dax.text(0.32, 0.34, f"Coloc. posterior = {dag_spec['pp1']}", ha="center", fontsize=5.2, color="#DC2626")
        if dag_spec.get("pp2") is not None:
            dax.text(0.84, 0.34, str(dag_spec["pp2"]), ha="center", fontsize=5.2, color="#DC2626")

    if panel_letter:
        fig.text(0.02, 0.94, panel_letter.lower(), fontsize=9.5, fontweight="bold", color=INK)
    return first_ax

# Re-export all plot_* functions from ref_bank_fix_a and ref_bank_ext
# (ref_bank_ext loaded last so upgraded functions are never overwritten)
import ref_bank_fix_a as _ref_bank_fix_a
import ref_bank_ext as _ref_bank_ext

for _mod in (_ref_bank_fix_a, _ref_bank_ext):
    for _fn_name in dir(_mod):
        if _fn_name.startswith("plot_") and callable(getattr(_mod, _fn_name)):
            globals()[_fn_name] = getattr(_mod, _fn_name)
