"""
Extended single-panel timecourse plotting helper for SCP2000 figures. Accepts
fixed-column pandas DataFrames to render multi-series line curves with optional error
bars, shaded confidence bands, categorical x positions, reference guides, endpoint
annotations, and overlap-free direct labels. Supports reproducible visualization of
longitudinal signaling kinetics, dose-response trajectories, and perturbation dynamics
across experimental and clinical cohorts.
"""
import sys
from pathlib import Path as _PathlibPath

_LIB_HERE = str(_PathlibPath(__file__).resolve().parent)
if _LIB_HERE not in sys.path:
    sys.path.insert(0, _LIB_HERE)

import fs_tokens as fs  # noqa: E402
fs.apply()

import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

INK = fs.INK


def _ensure_axes(ax=None, figsize=(3.5, 2.9), rect=(0.16, 0.16, 0.78, 0.74)):
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        ax = fig.add_axes(list(rect))
    return ax.figure, ax


# Timecourse / line curves: group, x, mean, sd[, star]
def plot_timecourse_panel(df: pd.DataFrame, ax=None, figsize=(3.4, 2.8), xlabel="Days",
                          ylabel="Normalized proportion", title=None, panel_letter=None,
                          ylim=None, xticks=None, ref_lines=None, legend_loc="best", legend_ncol=1,
                          end_label=None, x_categorical=False, direct_labels=False, xtick_rot=0):
    """Plot timecourse or multi-series line curves with optional error bars and bands.

    Fixed columns: group, x, mean; optional sd (error bars), lo/hi (shaded band), color, marker,
    ls ("-" or "--"), filled (0 = open marker), star (text after the last point).
    ref_lines: [{"y": 0.59, "label": "MS ceiling", "color": "#5EC4C8"}] dashed horizontal guides.
    end_label: group whose last value is printed at the line end.
    x_categorical: evenly spaced x positions (unevenly spaced doses/rates), tick labels = the x values.
    direct_labels: group names written at the right end of each line (no legend), spaced to avoid overlap. Returns ax.
    """
    fig, ax = _ensure_axes(ax, figsize=figsize)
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
