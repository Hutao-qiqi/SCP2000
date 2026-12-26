"""
Single-panel strip-jitter plotting helper for SCP2000 figures. Takes a fixed-column
pandas DataFrame of grouped observations and draws jittered individual data points,
sample means with standard-error bars, and multi-tier significance brackets on
matplotlib axes. Enables transparent, publication-ready display of replicate-level
biological distributions and statistical contrasts without hiding underlying sample
variability.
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

INK = fs.INK


def _get_fig_bbox(ax=None, figsize=(3.8, 3.2), default_box=(0.14, 0.15, 0.80, 0.76)):
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        return fig, default_box
    fig = ax.figure
    bb = ax.get_position()
    ax.remove()
    return fig, (bb.x0, bb.y0, bb.width, bb.height)


# Strip-jitter + vertical mean +/- SEM + multi-tier P brackets
# Fixed columns: group, value (optional: color)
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
        if len(vals) == 0:
            continue
        jit = rng_local.uniform(-0.21, 0.21, size=len(vals))
        col = palette[gi % len(palette)]
        ax_m.scatter(gi + jit, vals, s=10.5, c=col, alpha=0.85, edgecolors="#334155", linewidths=0.25, zorder=2)

        mu = float(np.mean(vals))
        if len(vals) >= 2:
            sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            ax_m.errorbar(gi, mu, yerr=sem, fmt="o", markersize=3.8, color="#334155",
                          ecolor="#334155", elinewidth=0.95, capsize=2.4, capthick=0.85, zorder=5)
        else:
            sem = 0.0
            ax_m.plot(gi, mu, marker="o", markersize=3.8, color="#334155", zorder=5)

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

