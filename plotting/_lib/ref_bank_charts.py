"""
DataFrame-driven single-panel plotting library for SCP2000 figures. Implements faceted
genotype violin plots with inner boxplots, P-value annotations, and optional directed
acyclic graph diagrams for colocalization, and re-exports strip-jitter and timecourse
helpers from sibling modules. Standardizes panel rendering across genetic,
transcriptomic, and signaling analyses to ensure consistent visual encoding and
reproducible figure generation.
"""
import sys
from pathlib import Path as _PathlibPath

_LIB_HERE = str(_PathlibPath(__file__).resolve().parent)
if _LIB_HERE not in sys.path:
    sys.path.insert(0, _LIB_HERE)

import fs_tokens as fs  # noqa: E402
fs.apply()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

INK = fs.INK


# Faceted genotype violin + inner boxplot + P-value + optional DAG
# Fixed columns: facet, genotype, value (optional: p_text)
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
