"""Reusable millimeter-accurate Matplotlib renderers for composed figure panels.

Implements plot_ridgeline, plot_lollipop, plot_heatmap_tile, plot_forest,
plot_km, plot_scatter_regression, plot_heatmap_annotated, plot_bubble_matrix,
plot_waterfall, plot_stacked_bar, and plot_embedding strictly within allocated
layout boxes. Ensures readable typography, harmonized colormaps, and reproducible
multi-panel geometry for displaying statistical estimates, survival curves, and
benchmark distributions across publication plates.
"""
from __future__ import annotations

import math
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from PIL import Image, ImageDraw
from scipy import stats as sp_stats

import cima

INK = "#334155"
STROKE_SLATE = "#475569"
G3 = "#A0A8B4"
ZEBRA = "#F5F7FA"
COL_SCP = "#E8625C"
COL_MRNA = "#F5A05A"
COL_MS = "#A587D6"
NS_GRAY = "#9E9E9E"
DARK_GRAY = "#6E7684"
NEG_BLUE = "#4A90C8"

DIV_CMAP = cima.div_cmap()
CORR_CMAP = LinearSegmentedColormap.from_list(
    "corr_r_cmap",
    [(0.00, "#4A90C8"), (0.20, "#FFFFFF"), (0.45, "#FAD4CE"), (0.75, "#F07E74"), (1.00, "#D6453E")],
)


def _minus(s: str) -> str:
    return str(s).replace("-", "−")


def _box_mm(ax, figsize=(4.4, 3.4)):
    """Recover the full LAYOUT.tsv content box (below title) in mm (origin top-left)."""
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        W = fig.get_figwidth() * 25.4
        H = fig.get_figheight() * 25.4
        return fig, W, H, (1.5, 2.0, W - 3.0, H - 3.5)
    fig = ax.figure
    p = ax.get_position()
    ax.remove()
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    x_ax = p.x0 * W
    w_ax = p.width * W
    top_ax = (1.0 - p.y0 - p.height) * H
    h_ax = p.height * H
    # compose.py insets non-SELF_INSET types by: x += 12.5, w -= 13.5, y += 3.5, h -= 11.5
    if abs(W - 174.0) < 1.0 and abs(H - 225.0) < 1.0:
        bx = max(0.5, x_ax - 12.5)
        bw = w_ax + 13.5
        btop = max(0.5, top_ax - 3.5)
        bh = h_ax + 11.5
    else:
        bx, btop, bw, bh = x_ax, top_ax, w_ax, h_ax
    return fig, W, H, (bx, btop, bw, bh)


def _add_ax_mm(fig, W, H, x_mm, top_mm, w_mm, h_mm):
    ax = fig.add_axes([x_mm / W, (H - top_mm - h_mm) / H, max(w_mm, 1.0) / W, max(h_mm, 1.0) / H])
    ax.patch.set_alpha(0.0)
    return ax


def _tidy(ax, despine=True):
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        if ax.spines[sp].get_visible():
            ax.spines[sp].set_linewidth(0.5)
            ax.spines[sp].set_color(INK)
    ax.tick_params(labelsize=6.7, length=1.8, width=0.48, pad=1.3, colors=INK)


def _p_badge(ax, x, y, text, ha="right", va="top", plain=False):
    if not text:
        return
    if plain:
        ax.text(
            x, y, _minus(text), transform=ax.transAxes, ha=ha, va=va,
            fontsize=6.6, fontweight="normal", color=INK,
            zorder=9,
        )
        return
    ax.text(
        x, y, _minus(text), transform=ax.transAxes, ha=ha, va=va,
        fontsize=6.7, fontweight="bold", color=COL_SCP,
        bbox=dict(boxstyle="round,pad=0.15", fc="#FFF5F5", ec="#F6C8C4", lw=0.45),
        zorder=9,
    )


# ==============================================================================
# Ridgeline density distributions
# ==============================================================================
def plot_ridgeline(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.8, 3.2),
    xlabel="Value",
    xlim=None,
    xticks=None,
    ref_x=None,
    palette=None,
    show_legend=True,
    p_badge=None,
    p_loc=("right", "top"),
    italic_rows=False,
    show_points=False,
    plain_p=False,
    **_ignored,
):
    """Plot ridgeline density distributions across rows and groups.

    Fixed columns: row, group, value; optional color, p_text.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    rows = list(dict.fromkeys(df["row"]))
    groups = list(dict.fromkeys(df["group"]))
    nr = len(rows)

    max_ch = max((len(str(r)) for r in rows), default=6)
    left_mm = min(bw * 0.52, max(14.5, max_ch * 1.24 + 2.8))
    top_pad = 5.6 if ((show_legend and len(groups) > 1) or p_badge) else 1.2
    bot_mm = 7.4
    right_mm = 1.2

    ax_m = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, bw - left_mm - right_mm, bh - top_pad - bot_mm)
    _tidy(ax_m)

    default_cols = [COL_SCP, COL_MRNA, "#7A828E", NEG_BLUE]
    g_cols = {}
    for gi, g in enumerate(groups):
        sub_g = df[df["group"] == g]
        if palette and str(g) in palette:
            g_cols[g] = palette[str(g)]
        elif "color" in sub_g.columns and sub_g["color"].notna().any():
            g_cols[g] = str(sub_g["color"].dropna().iloc[0])
        else:
            g_cols[g] = default_cols[gi % len(default_cols)]

    all_v = df["value"].dropna().to_numpy(float)
    if xlim is None:
        lo_v, hi_v = np.percentile(all_v, [1.0, 99.0])
        span = max(hi_v - lo_v, 0.2)
        xlim = (float(lo_v - 0.12 * span), float(hi_v + 0.14 * span))
    xs = np.linspace(xlim[0], xlim[1], 160)

    if ref_x is not None:
        ax_m.axvline(float(ref_x), color=INK, lw=0.58, ls="--", zorder=1.5)

    rng = np.random.default_rng(42)
    ys_pos = np.arange(nr, dtype=float)[::-1]
    for idx_r, (yi, rw) in enumerate(zip(ys_pos, rows)):
        if idx_r % 2 == 1:
            ax_m.axhspan(yi - 0.46, yi + 0.46, color=ZEBRA, zorder=0)
        rsub = df[df["row"] == rw]
        ax_m.plot([xlim[0], xlim[1]], [yi - 0.10, yi - 0.10], color="#CBD5E1", lw=0.42, zorder=1.2)

        for gi, g in enumerate(groups):
            gsub = rsub[rsub["group"] == g]
            vals = gsub["value"].dropna().to_numpy(float)
            if len(vals) < 5:
                continue
            col = str(gsub["color"].dropna().iloc[0]) if ("color" in gsub.columns and gsub["color"].notna().any()) else g_cols[g]
            vc = np.clip(vals, xlim[0], xlim[1])
            if np.std(vc) > 1e-6:
                kde = sp_stats.gaussian_kde(vc, bw_method=0.32)(xs)
                kde = kde / max(float(kde.max()), 1e-9) * 0.56
                base_y = yi - 0.08
                ax_m.fill_between(xs, base_y, base_y + kde, facecolor=col, alpha=0.44, zorder=2.2 + gi * 0.3)
                ax_m.plot(xs, base_y + kde, color=cima.darker(col, 0.24), lw=0.72, zorder=2.4 + gi * 0.3)

            if show_points and len(vc) > 0:
                sel = rng.choice(len(vc), size=min(90, len(vc)), replace=False)
                ax_m.scatter(vc[sel], yi - 0.18 - rng.uniform(0.01, 0.14, len(sel)),
                             s=2.0, color=cima.darker(col, 0.18), alpha=0.42, edgecolors="none", zorder=2.0, rasterized=True)

            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            off = -0.08 + (gi - 0.5 * (len(groups) - 1)) * 0.12 if len(groups) > 1 else -0.05
            ax_m.plot([max(q1, xlim[0]), min(q3, xlim[1])], [yi + off, yi + off],
                      color=cima.darker(col, 0.30), lw=1.35, solid_capstyle="round", zorder=4.0)
            is_base = (len(groups) > 1 and gi == 0 and col in (NS_GRAY, "#94A3B8", "#7A828E", DARK_GRAY))
            ax_m.scatter([np.clip(med, xlim[0], xlim[1])], [yi + off], s=14,
                         facecolor="white" if is_base else col,
                         edgecolor=cima.darker(col, 0.28) if is_base else "white",
                         linewidths=0.70 if is_base else 0.45, zorder=4.5)

    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(-0.48, nr + 0.05)
    ax_m.set_yticks(ys_pos)
    ax_m.set_yticklabels([str(r) for r in rows], fontsize=6.7,
                         fontstyle="italic" if italic_rows else "normal", color=INK)
    ax_m.tick_params(axis="y", length=0, pad=1.4)
    if xticks is not None:
        ax_m.set_xticks(xticks)
        ax_m.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.7)
    ax_m.set_xlabel(xlabel, fontsize=7.0, labelpad=1.3, color=INK)

    if show_legend and len(groups) > 1:
        handles = [Patch(facecolor=g_cols[g], alpha=0.65, edgecolor=cima.darker(g_cols[g], 0.24),
                         lw=0.45, label=str(g)) for g in groups]
        ax_m.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.05),
                    ncol=len(groups), frameon=False, fontsize=6.6,
                    handlelength=0.85, handletextpad=0.25, columnspacing=0.65)

    if p_badge:
        px = 0.99 if p_loc[0] == "right" else 0.01
        py = 1.02 if p_loc[1] == "above" else (0.97 if p_loc[1] == "top" else 0.04)
        va = "bottom" if p_loc[1] in ("above", "bottom") else "top"
        _p_badge(ax_m, px, py, p_badge, ha=p_loc[0], va=va, plain=plain_p)
    return ax_m


# ==============================================================================
# Ranked / paired horizontal lollipop
# ==============================================================================
def plot_lollipop(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.8, 3.4),
    xlabel="Correlation r",
    xlim=None,
    xticks=None,
    ref_x=0.0,
    show_yticks=True,
    italic_rows=False,
    value_label="SCP2000",
    base_label="mRNA",
    show_legend=True,
    show_value_legend=True,
    badge_legend=None,
    p_badge=None,
    plain_p=False,
    p_y=0.03,
    show_stems=True,
    **_ignored,
):
    """Plot ranked or paired horizontal lollipop charts.

    Fixed columns: item, value; optional base_value, color, base_color, badge_color, size.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    items = df["item"].astype(str).tolist()
    n = len(items)
    has_base = "base_value" in df.columns and df["base_value"].notna().any()
    has_badge = "badge_color" in df.columns and df["badge_color"].notna().any()

    if show_yticks:
        def _est_lol_mm(s: str) -> float:
            n_up = sum(1 for c in s if c.isupper() or c.isdigit())
            return n_up * 1.38 + max(0, len(s) - n_up) * 1.08
        max_w_mm = max((_est_lol_mm(str(s)) for s in items), default=8.0)
        badge_extra = 2.6 if has_badge else 0.0
        left_mm = min(bw * 0.62, max(12.0, max_w_mm + 2.5 + badge_extra))
    else:
        left_mm = 1.8

    need_top = (show_legend and ((has_base and show_value_legend) or badge_legend)) or bool(p_badge)
    top_pad = 5.6 if need_top else 1.2
    bot_mm = 7.4
    right_mm = 1.2
    plot_w = max(8.0, bw - left_mm - right_mm)
    plot_h = max(8.0, bh - top_pad - bot_mm)

    ys = np.arange(n, dtype=float)[::-1]
    y_lo, y_hi = -0.56, n - 0.40

    if show_yticks and has_badge:
        ax_lb = _add_ax_mm(fig, W, H, bx, btop + top_pad, left_mm - 0.4, plot_h)
        PX = 22.0
        W_px, H_px = max(10, int((left_mm - 0.4) * PX)), max(10, int(plot_h * PX))
        im_b = Image.new("RGBA", (W_px, H_px), (255, 255, 255, 0))
        dr_b = ImageDraw.Draw(im_b)
        for yi, (_, rw) in zip(ys, df.iterrows()):
            bc = str(rw.get("badge_color", COL_SCP))
            rgb = tuple(int(round(v * 255)) for v in to_rgb(bc)) + (255,)
            py0 = int((1.0 - (yi + 0.34 - y_lo) / (y_hi - y_lo)) * H_px)
            py1 = int((1.0 - (yi - 0.34 - y_lo) / (y_hi - y_lo)) * H_px)
            dr_b.rounded_rectangle([2, py0, int(1.85 * PX), py1], radius=5, fill=rgb)
            ax_lb.text(2.35, yi, str(rw["item"]), fontsize=6.65, color=INK,
                       fontstyle="italic" if italic_rows else "normal",
                       ha="left", va="center", clip_on=False)
        ax_lb.imshow(np.asarray(im_b), extent=[0, left_mm - 0.4, y_lo, y_hi], aspect="auto")
        ax_lb.set_xlim(0, left_mm - 0.4); ax_lb.set_ylim(y_lo, y_hi); ax_lb.axis("off")

    ax_m = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, plot_w, plot_h)
    _tidy(ax_m)

    for idx_i, yi in enumerate(ys):
        if idx_i % 2 == 1:
            ax_m.axhspan(yi - 0.46, yi + 0.46, color=ZEBRA, zorder=0)
    if ref_x is not None:
        ax_m.axvline(float(ref_x), color=G3, lw=0.55, ls="--", zorder=1)

    vals = df["value"].to_numpy(float)
    all_x = np.concatenate([vals, df["base_value"].dropna().to_numpy(float)]) if has_base else vals
    if ref_x is not None:
        all_x = np.append(all_x, float(ref_x))
    if xlim is None:
        x_lo, x_hi = float(all_x.min()), float(all_x.max())
        sp = max(x_hi - x_lo, 0.1)
        xlim = (x_lo - 0.10 * sp, x_hi + 0.12 * sp)

    for yi, (_, rw) in zip(ys, df.iterrows()):
        v = float(rw["value"])
        col = str(rw["color"]) if ("color" in df.columns and pd.notna(rw.get("color"))) else COL_SCP
        sz = float(rw["size"]) if ("size" in df.columns and pd.notna(rw.get("size"))) else 20.0
        if has_base and pd.notna(rw.get("base_value")):
            vb = float(rw["base_value"])
            bcol = str(rw["base_color"]) if ("base_color" in df.columns and pd.notna(rw.get("base_color"))) else COL_MRNA
            if show_stems:
                ax_m.fill_between([vb, v], [yi - 0.13, yi - 0.13], [yi + 0.13, yi + 0.13],
                                  color=col, alpha=0.13, lw=0, zorder=1.5)
                ax_m.plot([vb, v], [yi, yi], color=col, lw=1.15, zorder=2.4)
            else:
                ax_m.axhline(yi, color="#E2E8F0", lw=0.40, zorder=0.8)
            ax_m.scatter([vb], [yi], s=14, facecolor=bcol, edgecolor=cima.darker(bcol, 0.22),
                         linewidths=0.40, zorder=3.4)
            ax_m.scatter([v], [yi], s=sz, facecolor=col, edgecolor=cima.darker(col, 0.24),
                         linewidths=0.45, zorder=4.0)
        else:
            x0_stem = float(ref_x) if ref_x is not None else xlim[0]
            if show_stems:
                ax_m.plot([x0_stem, v], [yi, yi], color=col, lw=1.25, zorder=2.5)
            else:
                ax_m.axhline(yi, color="#E2E8F0", lw=0.40, zorder=0.8)
            ax_m.scatter([v], [yi], s=sz, facecolor=col, edgecolor=cima.darker(col, 0.24),
                         linewidths=0.50, zorder=4.0)
            if "val_text" in df.columns and pd.notna(rw.get("val_text")) and str(rw.get("val_text")).strip():
                x_pad_v = 0.026 * (float(xlim[1]) - float(xlim[0]))
                ax_m.text(v + x_pad_v, yi, str(rw["val_text"]).strip(), fontsize=6.75, color=INK,
                          ha="left", va="center", zorder=4.5)

    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(y_lo, y_hi)
    if show_yticks and not has_badge:
        ax_m.set_yticks(ys)
        ax_m.set_yticklabels(items, fontsize=6.7,
                             fontstyle="italic" if italic_rows else "normal", color=INK)
        ax_m.tick_params(axis="y", length=0, pad=1.3)
    else:
        ax_m.set_yticks([])
        if not show_yticks:
            ax_m.spines["left"].set_visible(False)

    if xticks is not None:
        ax_m.set_xticks(xticks)
        ax_m.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.7)
    ax_m.set_xlabel(xlabel, fontsize=7.0, labelpad=1.2, color=INK)

    if show_legend and ((has_base and show_value_legend) or badge_legend):
        handles = []
        if has_base and show_value_legend:
            _vc = df["color"].dropna().astype(str).unique().tolist() if "color" in df.columns else []
            _bc = df["base_color"].dropna().astype(str).unique().tolist() if "base_color" in df.columns else []
            _leg_vcol = _vc[0] if len(_vc) == 1 else COL_SCP
            _leg_bcol = _bc[0] if len(_bc) == 1 else COL_MRNA
            handles.append(Line2D([], [], ls="", marker="o", ms=3.7, mfc=_leg_vcol,
                                  mec=cima.darker(_leg_vcol, 0.22), mew=0.4, label=value_label))
            handles.append(Line2D([], [], ls="", marker="o", ms=3.4, mfc=_leg_bcol,
                                  mec=cima.darker(_leg_bcol, 0.20), mew=0.38, label=base_label))
        for bl_name, bl_col in (badge_legend or []):
            handles.append(Line2D([], [], ls="", marker="s", ms=3.5, mfc=bl_col, mec="none", label=bl_name))
        yleg_f = 1.0 + min(0.05, 1.2 / max(plot_h, 1.0))
        if has_badge:
            ax_m.legend(handles=handles, loc="lower left", bbox_to_anchor=(-left_mm / max(plot_w, 1.0), yleg_f),
                        ncol=len(handles), frameon=False, fontsize=6.6,
                        handletextpad=0.18, columnspacing=0.50)
        else:
            ax_m.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, yleg_f),
                        ncol=len(handles), frameon=False, fontsize=6.6,
                        handletextpad=0.18, columnspacing=0.45)

    if p_badge:
        if show_legend:
            _p_badge(ax_m, 0.98, float(p_y), p_badge, ha="right", va="bottom", plain=plain_p)
        else:
            _p_badge(ax_m, 1.0, 1.0 + min(0.02, 0.45 / max(plot_h, 1.0)), p_badge, ha="right", va="bottom", plain=plain_p)
    return ax_m


# ==============================================================================
# Annotated tile heatmap
# ==============================================================================
def plot_heatmap_tile(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.4, 3.6),
    cmap="div",
    vmin=None,
    vmax=None,
    show_yticks=True,
    subtitle=None,
    row_bar_label=None,
    row_bar_xlim=None,
    row_bar_xticks=None,
    row_bar_ref=None,
    divider_after_row=None,
    show_values=False,
    val_fmt="{:.2f}",
    xtick_rot=90,
    show_top_colorbar=False,
    color_label="Score",
    cbar_fmt="{:.2f}",
    **_ignored,
):
    """Plot annotated matrix heatmaps with optional top strips and marginal bars.

    Fixed columns: row, col, value; optional facet, sig, col_color, col_bar, row_badge_color, row_bar.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    facets = list(dict.fromkeys(df["facet"])) if "facet" in df.columns else [None]
    rows = list(dict.fromkeys(df["row"]))
    nr = len(rows)
    nf = len(facets)

    has_badges = "row_badge_color" in df.columns and df["row_badge_color"].notna().any()
    has_col_color = "col_color" in df.columns and df["col_color"].notna().any()
    has_col_bar = "col_bar" in df.columns and df["col_bar"].notna().any()
    has_row_bar = "row_bar" in df.columns and df["row_bar"].notna().any()

    if has_badges:
        left_mm = 9.2
    elif show_yticks:
        max_ch = max((len(str(r)) for r in rows), default=6)
        left_mm = min(bw * 0.42, max(13.0, max_ch * 1.16 + 1.8))
    else:
        left_mm = 1.0

    right_bar_mm = 10.2 if has_row_bar else 0.8
    right_gap = 1.8 if has_row_bar else 0.0
    top_strip_mm = (1.45 if has_col_color else 0.0) + (3.2 if has_col_bar else 0.0)
    top_title_mm = 3.4 if (subtitle or nf > 1) else 0.8
    top_cb_mm = (6.8 if (subtitle or nf > 1) else 6.2) if show_top_colorbar else 0.0
    top_total = top_strip_mm + top_title_mm + top_cb_mm
    bot_mm = 5.0 if abs(float(xtick_rot)) < 15 else (7.6 if abs(float(xtick_rot)) < 60 else 9.2)

    hm_h = max(10.0, bh - top_total - bot_mm)
    hm_top = btop + top_total
    avail_w = max(12.0, bw - left_mm - right_bar_mm - right_gap)
    f_gap = 2.0 if nf > 1 else 0.0
    f_ncs = [max(1, len(list(dict.fromkeys((df[df["facet"] == fac] if fac is not None else df)["col"])))) for fac in facets]
    tot_ncs = max(sum(f_ncs), 1)
    net_fw = max(6.0, avail_w - f_gap * (nf - 1))
    f_ws = [net_fw * (nc_i / tot_ncs) for nc_i in f_ncs]

    cm_obj = CORR_CMAP if cmap == "corr" else (DIV_CMAP if cmap == "div" else plt.get_cmap(cmap))
    vals_all = df["value"].dropna().to_numpy(float)
    if vmin is None or vmax is None:
        m_abs = max(float(np.max(np.abs(vals_all))), 0.2)
        vmin = -m_abs if vmin is None else vmin
        vmax = m_abs if vmax is None else vmax

    if show_top_colorbar:
        cb_span = avail_w + (right_gap + right_bar_mm - 1.0 if has_row_bar else 0.0)
        cb_w = min(20.0, max(12.0, cb_span * 0.52))
        cb_x = bx + left_mm + 0.5 * (cb_span - cb_w)
        ax_cbt = _add_ax_mm(fig, W, H, cb_x - 4.0, btop - 0.15, cb_w + 8.0, 2.2)
        ax_cbt.axis("off")
        ax_cbt.text(0.5, 0.5, str(color_label), ha="center", va="center", fontsize=6.6, color=INK)
        ax_cb = _add_ax_mm(fig, W, H, cb_x, btop + 2.15, cb_w, 1.45)
        sm = plt.cm.ScalarMappable(cmap=cm_obj, norm=Normalize(vmin=vmin, vmax=vmax))
        mid_v = 0.5 * (vmin + vmax)
        _cb_ticks = [vmin, vmax] if cb_w < 17.5 else [vmin, mid_v, vmax]
        cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal", ticks=_cb_ticks)
        cb.set_ticklabels([_minus(cbar_fmt.format(tv)) for tv in _cb_ticks])
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(labelsize=6.5, length=1.0, pad=0.45, colors=INK)

    if has_badges:
        ax_bg = _add_ax_mm(fig, W, H, bx, hm_top, left_mm - 0.8, hm_h)
        PX = 24.0
        wb_px, hb_px = max(12, int((left_mm - 0.8) * PX)), max(12, int(hm_h * PX))
        im_b = Image.new("RGBA", (wb_px, hb_px), (255, 255, 255, 0))
        dr_b = ImageDraw.Draw(im_b)
        rh = hm_h / nr
        for i, rw_name in enumerate(rows):
            bc = str(df.loc[df["row"] == rw_name, "row_badge_color"].dropna().iloc[0])
            rgb = tuple(int(round(v * 255)) for v in to_rgb(bc)) + (255,)
            y0p = int((i + 0.11) * rh * PX)
            y1p = int((i + 0.89) * rh * PX)
            dr_b.rounded_rectangle([2, y0p, wb_px - 2, y1p], radius=int(0.6 * PX), fill=rgb)
        ax_bg.imshow(np.asarray(im_b), extent=[0, left_mm - 0.8, nr, 0], aspect="auto")
        ax_bg.set_xlim(0, left_mm - 0.8); ax_bg.set_ylim(nr, 0); ax_bg.axis("off")
        for i, rw_name in enumerate(rows):
            ax_bg.text(0.5 * (left_mm - 0.8), i + 0.5, str(rw_name), ha="center", va="center",
                       fontsize=6.7, fontweight="bold", color="#FFFFFF")

    first_ax = None
    fx_cur = bx + left_mm
    for fi, fac in enumerate(facets):
        fsub = df[df["facet"] == fac] if fac is not None else df
        cols = list(dict.fromkeys(fsub["col"]))
        nc = len(cols)
        fw = f_ws[fi]
        fx = fx_cur
        fx_cur += fw + f_gap

        mat = fsub.pivot(index="row", columns="col", values="value").reindex(index=rows, columns=cols).to_numpy(float)
        ax_hm = _add_ax_mm(fig, W, H, fx, hm_top, fw, hm_h)
        if first_ax is None:
            first_ax = ax_hm
        cm_draw = cm_obj.copy()
        cm_draw.set_bad("#F1F5F9")
        mat_masked = np.ma.masked_invalid(np.clip(mat, vmin, vmax))
        ax_hm.imshow(mat_masked, aspect="auto", cmap=cm_draw, vmin=vmin, vmax=vmax, interpolation="nearest")
        for r_l in np.arange(0.5, nr - 0.5, 1.0):
            ax_hm.axhline(r_l, color="white", lw=0.45, zorder=2)
        for c_l in np.arange(0.5, nc - 0.5, 1.0):
            ax_hm.axvline(c_l, color="white", lw=0.42, zorder=2)
        if divider_after_row is not None:
            ax_hm.axhline(float(divider_after_row), color=STROKE_SLATE, lw=0.65, zorder=4)

        if show_values:
            ct_piv = None
            if "cell_text" in fsub.columns and fsub["cell_text"].notna().any():
                ct_piv = fsub.pivot(index="row", columns="col", values="cell_text").reindex(index=rows, columns=cols)
            sig_piv_v = None
            if "sig" in fsub.columns and (fsub["sig"].fillna(0).to_numpy(float) > 0).any():
                sig_piv_v = fsub.pivot(index="row", columns="col", values="sig").reindex(index=rows, columns=cols).fillna(0).to_numpy(float)
            _hdr_row0 = (sig_piv_v is None) and (divider_after_row is not None) and (abs(float(divider_after_row) - 0.5) < 1e-6)
            span_v = max(float(vmax - vmin), 1e-6)
            for r_i in range(nr):
                for c_i in range(nc):
                    v_ij = mat[r_i, c_i]
                    if not np.isfinite(v_ij):
                        ax_hm.text(c_i, r_i, "—", ha="center", va="center", fontsize=6.5, color=G3, zorder=5)
                        continue
                    if ct_piv is not None and pd.notna(ct_piv.iloc[r_i, c_i]) and str(ct_piv.iloc[r_i, c_i]).strip():
                        _raw_ct = ct_piv.iloc[r_i, c_i]
                        if isinstance(_raw_ct, (float, np.floating)):
                            txt_ij = _minus(val_fmt.format(float(_raw_ct)))
                        else:
                            txt_ij = _minus(str(_raw_ct).strip())
                    else:
                        txt_ij = _minus(val_fmt.format(v_ij))
                    rgba = cm_draw((float(np.clip(v_ij, vmin, vmax)) - vmin) / span_v)
                    lum_bg = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    tc = "white" if lum_bg < 0.54 else INK
                    is_bold_cell = bool(sig_piv_v[r_i, c_i] > 0) if sig_piv_v is not None else (_hdr_row0 and r_i == 0)
                    ax_hm.text(c_i, r_i, txt_ij, ha="center", va="center",
                               fontsize=6.5, fontweight="bold" if is_bold_cell else "normal", color=tc, zorder=5)
        else:
            for r_i in range(nr):
                for c_i in range(nc):
                    if not np.isfinite(mat[r_i, c_i]):
                        ax_hm.text(c_i, r_i, "—", ha="center", va="center", fontsize=6.5, color=G3, zorder=5)
            if "sig" in fsub.columns and fsub["sig"].notna().any():
                sig_m = fsub.pivot(index="row", columns="col", values="sig").reindex(index=rows, columns=cols)
                yr_s, xc_s = np.where(sig_m.fillna(0).to_numpy(float) > 0)
                if len(yr_s) > 0:
                    ax_hm.scatter(xc_s, yr_s, s=7.5, facecolor="white", edgecolor=STROKE_SLATE, linewidths=0.55, zorder=5)

        ax_hm.set_xlim(-0.5, nc - 0.5)
        ax_hm.set_ylim(nr - 0.5, -0.5)
        if fi == 0 and show_yticks and not has_badges:
            ax_hm.set_yticks(np.arange(nr))
            ax_hm.set_yticklabels([str(r) for r in rows], fontsize=6.65, color=INK)
        else:
            ax_hm.set_yticks([])
        ax_hm.set_xticks(np.arange(nc))
        _xha = "right" if (15 <= abs(float(xtick_rot)) <= 75) else "center"
        ax_hm.set_xticklabels([str(c) for c in cols], rotation=float(xtick_rot), ha=_xha, fontsize=6.6, color=INK)
        ax_hm.tick_params(length=0, pad=1.1)
        for sp in ax_hm.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.45); sp.set_color(G3)

        cur_top = hm_top
        if has_col_color:
            cur_top -= 1.65
            ax_cs = _add_ax_mm(fig, W, H, fx, cur_top, fw, 1.35)
            c_list = [str(fsub.loc[fsub["col"] == c, "col_color"].dropna().iloc[0]) for c in cols]
            rgb_row = np.array([[to_rgb(c) for c in c_list]])
            ax_cs.imshow(rgb_row, aspect="auto", interpolation="nearest")
            for c_l in np.arange(0.5, nc - 0.5, 1.0):
                ax_cs.axvline(c_l, color="white", lw=0.32)
            ax_cs.set_xlim(-0.5, nc - 0.5); ax_cs.set_ylim(0.5, -0.5); ax_cs.axis("off")

        if has_col_bar:
            cur_top -= 3.3
            ax_cb = _add_ax_mm(fig, W, H, fx, cur_top, fw, 3.0)
            b_vals = [float(fsub.loc[fsub["col"] == c, "col_bar"].dropna().iloc[0]) for c in cols]
            b_cols = [str(fsub.loc[fsub["col"] == c, "col_color"].dropna().iloc[0]) if has_col_color else COL_SCP for c in cols]
            ax_cb.bar(np.arange(nc), b_vals, width=0.78, color=b_cols, edgecolor="white", lw=0.28)
            ax_cb.set_xlim(-0.5, nc - 0.5); ax_cb.set_xticks([]); ax_cb.set_yticks([])
            for sp in ("top", "right", "left"):
                ax_cb.spines[sp].set_visible(False)
            ax_cb.spines["bottom"].set_linewidth(0.40); ax_cb.spines["bottom"].set_color(G3)

        hdr_txt = str(fac) if fac is not None else subtitle
        if hdr_txt:
            fig.text((fx + 0.5 * fw) / W, (H - cur_top + 0.35) / H, hdr_txt,
                     ha="center", va="bottom", fontsize=6.7, color=INK)

    if has_row_bar:
        rx = bx + left_mm + avail_w + right_gap
        ax_rb = _add_ax_mm(fig, W, H, rx, hm_top, right_bar_mm - 1.0, hm_h)
        _tidy(ax_rb)
        r_vals = np.array([float(df.loc[df["row"] == r, "row_bar"].dropna().iloc[0]) for r in rows])
        if "row_bar_color" in df.columns and df["row_bar_color"].notna().any():
            r_cols = [str(df.loc[df["row"] == r, "row_bar_color"].dropna().iloc[0]) for r in rows]
        else:
            r_cols = [COL_SCP] * nr
        y_idx = np.arange(nr, dtype=float)
        for yi_b, rv_b, rc_b in zip(y_idx, r_vals, r_cols):
            ax_rb.barh([yi_b], [rv_b], height=0.64, color=rc_b,
                       edgecolor=cima.darker(rc_b, 0.22), lw=0.38, zorder=3)
        ref_rb = float(row_bar_ref) if row_bar_ref is not None else float(np.median(r_vals))
        ax_rb.axvline(ref_rb, color=STROKE_SLATE, ls="--", lw=0.58, zorder=4)
        ax_rb.set_ylim(nr - 0.5, -0.5)
        r_lim = row_bar_xlim or (0.0, max(float(r_vals.max()) * 1.18, 0.5))
        ax_rb.set_xlim(*r_lim)
        ax_rb.set_yticks([])
        if row_bar_xticks is not None:
            ax_rb.set_xticks(row_bar_xticks)
            ax_rb.set_xticklabels([f"{x:g}" for x in row_bar_xticks], fontsize=6.6)
        if row_bar_label:
            ax_rb.set_xlabel(row_bar_label, fontsize=6.8, labelpad=1.1, color=INK)

    return first_ax


# ==============================================================================
# Multivariable Cox hazard-ratio forest plot
# ==============================================================================
def plot_forest(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.6, 3.3),
    xlabel="Stratified hazard ratio",
    xlim=None,
    xticks=None,
    show_table=True,
    divider_after=None,
    ref_x=1.0,
    val_hdr="HR",
    val_fmt="{:.2f}",
    show_yticks=True,
    subtitle=None,
    p_badge=None,
    dense_table=False,
    nev_hdr="n/ev.",
    item_hdr="Trial / model",
    ci_hdr="HR (95% CI)",
    sep_after=None,
    show_legend=False,
    pos_label="Hazard (P < 0.05)",
    neg_label="Benefit (P < 0.05)",
    pool_label="Primary / pooled",
    shade_right=False,
    pool_band=True,
    neutral_text=False,
    table_mm_override=None,
    pair_offset=0.15,
    top_pad_mm=None,
    bot_mm_override=None,
    **_ignored,
):
    """Plot multivariable Cox hazard-ratio forest plots.

    Fixed columns: item, hr, lo, hi; optional endpoint, p_val, p_text, color, nev, gcol, pool.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)

    if dense_table:
        n_r = len(df)
        leg_h = 3.2 if show_legend else 0.0
        if show_legend:
            ax_lg = _add_ax_mm(fig, W, H, bx, btop, bw, leg_h)
            ax_lg.axis("off")
            ax_lg.legend(
                handles=[
                    Line2D([0], [0], ls="", marker="s", ms=3.8, mfc=COL_SCP, mec=cima.darker(COL_SCP, 0.24), label=pos_label),
                    Line2D([0], [0], ls="", marker="s", ms=3.8, mfc=NEG_BLUE, mec=cima.darker(NEG_BLUE, 0.24), label=neg_label),
                    Line2D([0], [0], ls="", marker="s", ms=3.6, mfc="white", mec=NS_GRAY, mew=0.75, label="P ≥ 0.05"),
                    Line2D([0], [0], ls="", marker="D", ms=4.0, mfc=COL_SCP, mec=cima.darker(COL_SCP, 0.28), label=pool_label),
                ],
                loc="center left", ncol=4, frameon=False, fontsize=6.6, handletextpad=0.18, columnspacing=0.55,
            )
        avail_h_d = max(12.0, bh - leg_h - 0.5)
        u_mm_d = avail_h_d / max(n_r + 2.8, 6.0)
        dy_xlbl = max(0.56, 2.75 / max(u_mm_d, 0.9))
        y_xlbl_d = -0.58 - dy_xlbl
        y_min_d = y_xlbl_d - max(0.48, 2.35 / max(u_mm_d, 0.9))
        ax_d = _add_ax_mm(fig, W, H, bx, btop + leg_h + 0.3, bw, avail_h_d)
        ax_d.set_xlim(0.0, 1.0)
        ax_d.set_ylim(y_min_d, n_r + 0.68)
        ax_d.axis("off")

        if xlim is None:
            xlim = (0.18, 2.50)
        if xticks is None:
            xticks = [0.2, 0.5, 1.0, 2.5]

        fx0, fx1 = 0.464, 0.596
        nx_pos = 0.402
        cix_pos = 0.612
        ln_lo, ln_hi = math.log(max(float(xlim[0]), 1e-3)), math.log(max(float(xlim[1]), 1e-2))

        def map_x(val: float) -> float:
            lv = math.log(max(min(float(val), float(xlim[1])), float(xlim[0])))
            return fx0 + (lv - ln_lo) / max(ln_hi - ln_lo, 1e-6) * (fx1 - fx0)

        y_hdr = n_r + 0.08
        ax_d.text(0.016, y_hdr, item_hdr, ha="left", va="center", fontsize=6.75, color=DARK_GRAY)
        ax_d.text(nx_pos, y_hdr, nev_hdr, ha="center", va="center", fontsize=6.75, color=DARK_GRAY)
        ax_d.text(0.5 * (fx0 + fx1), y_hdr, "Forest", ha="center", va="center", fontsize=6.75, color=DARK_GRAY)
        ax_d.text(cix_pos, y_hdr, ci_hdr, ha="left", va="center", fontsize=6.75, color=DARK_GRAY)
        ax_d.text(0.996, y_hdr, "P", ha="right", va="center", fontsize=6.75, fontstyle="italic", color=DARK_GRAY)
        ax_d.plot([0.0, 1.0], [n_r - 0.36, n_r - 0.36], color=INK, lw=0.50)

        rx1 = map_x(float(ref_x)) if ref_x is not None else None
        if rx1 is not None:
            if shade_right:
                ax_d.add_patch(Rectangle((rx1, -0.38), fx1 - rx1, (n_r - 0.36) - (-0.38),
                                         facecolor="#FDF4F3", edgecolor="none", zorder=0.05))
                ax_d.add_patch(Rectangle((fx0, -0.38), rx1 - fx0, (n_r - 0.36) - (-0.38),
                                         facecolor="#F4F8FC", edgecolor="none", zorder=0.05))
            else:
                ax_d.add_patch(Rectangle((fx0, -0.38), rx1 - fx0, (n_r - 0.36) - (-0.38),
                                         facecolor="#F4F8FC", edgecolor="none", zorder=0.05))
            ax_d.plot([rx1, rx1], [-0.38, n_r - 0.36], color=G3, lw=0.62, ls="--", zorder=1.2)
        ax_d.plot([fx0, fx1], [-0.38, -0.38], color=INK, lw=0.50)
        for tk in xticks:
            tx = map_x(float(tk))
            ax_d.plot([tx, tx], [-0.38, -0.52], color=INK, lw=0.46)
            ax_d.text(tx, -0.60, f"{tk:g}", ha="center", va="top", fontsize=6.7, color=INK)
        ax_d.text(0.5 * (fx0 + fx1), y_xlbl_d, xlabel, ha="center", va="top", fontsize=6.9, color=INK)

        _seps_d = list(sep_after or []) + ([divider_after] if divider_after is not None else [])
        for s_idx in _seps_d:
            y_s = (n_r - 1 - float(s_idx) + 0.12) - 0.50
            ax_d.plot([0.0, 1.0], [y_s, y_s], color=G3, lw=0.44, ls=":", zorder=0.6)
        if subtitle:
            ax_d.set_title(str(subtitle), fontsize=6.8, pad=1.8, color=INK)
        if p_badge:
            _p_badge(ax_d, 0.99, 0.02, p_badge, ha="right", va="bottom")

        ses = []
        for _, rw in df.iterrows():
            se = (math.log(max(float(rw["hi"]), 1e-4)) - math.log(max(float(rw["lo"]), 1e-4))) / 3.92
            ses.append(max(se, 0.04))
        w_prec = 1.0 / np.asarray(ses, dtype=float)
        w_norm = (w_prec - w_prec.min()) / max(w_prec.max() - w_prec.min(), 1e-6)

        for idx, (_, rw) in enumerate(df.iterrows()):
            y = n_r - 1 - idx + 0.12
            hr_v, lo_v, hi_v = float(rw["hr"]), float(rw["lo"]), float(rw["hi"])
            pv_d = float(rw["p_val"]) if ("p_val" in df.columns and pd.notna(rw.get("p_val"))) else float("nan")
            _ref_d = float(ref_x) if ref_x is not None else 1.0
            _sig_d = (pv_d == pv_d and pv_d < 0.05) or ((pv_d != pv_d) and (lo_v > _ref_d or hi_v < _ref_d))
            col = str(rw["color"]) if ("color" in df.columns and pd.notna(rw.get("color"))) else ((COL_SCP if hr_v > _ref_d else "#3B7EA1") if _sig_d else NS_GRAY)
            is_pool = bool(int(rw["pool"])) if ("pool" in df.columns and pd.notna(rw.get("pool"))) else False
            gcol = str(rw["gcol"]) if ("gcol" in df.columns and pd.notna(rw.get("gcol"))) else COL_SCP

            if is_pool and pool_band:
                ax_d.add_patch(Rectangle((0.013, y - 0.44), 0.987, 0.88, facecolor="#FCECEB", edgecolor="none", zorder=0.1))
            elif idx % 2 == 1:
                ax_d.add_patch(Rectangle((0.013, y - 0.44), 0.987, 0.88, facecolor=ZEBRA, edgecolor="none", zorder=0.08))
            ax_d.add_patch(Rectangle((0.000, y - 0.42), 0.010, 0.84, facecolor=gcol, edgecolor="none", zorder=2))

            fw = "bold" if is_pool else "normal"
            tcol = DARK_GRAY if neutral_text else (COL_SCP if col == COL_SCP else (NEG_BLUE if col == NEG_BLUE else INK))
            if show_yticks:
                ax_d.text(0.016, y, str(rw["item"]), ha="left", va="center", fontsize=6.75, fontweight=fw, color=INK)
            if "nev" in df.columns and pd.notna(rw.get("nev")):
                ax_d.text(nx_pos, y, str(rw["nev"]), ha="center", va="center", fontsize=6.7, color=INK)

            x_lo, x_hr, x_hi = map_x(lo_v), map_x(hr_v), map_x(hi_v)
            is_sig = (col != NS_GRAY)
            if is_pool:
                poly = Polygon([(x_lo, y), (x_hr, y + 0.27), (x_hi, y), (x_hr, y - 0.27)],
                               closed=True, facecolor=col, edgecolor=cima.darker(col, 0.28), lw=0.58, zorder=4.5)
                ax_d.add_patch(poly)
            else:
                ax_d.plot([x_lo, x_hi], [y, y], color=col, lw=1.05 if is_sig else 0.82, zorder=3)
                sq_s = float(12.0 + 16.0 * w_norm[idx])
                ax_d.scatter([x_hr], [y], marker="s", s=sq_s,
                             facecolor=col if is_sig else "white",
                             edgecolor=cima.darker(col, 0.25) if is_sig else col,
                             linewidths=0.58, zorder=4)

            _hv_s = val_fmt.format(hr_v)
            ci_s = _minus(f"{_hv_s} ({val_fmt.format(lo_v)}–{val_fmt.format(hi_v)})")
            tfw = "normal" if neutral_text else (fw if is_pool else "normal")
            ax_d.text(cix_pos, y, ci_s, ha="left", va="center", fontsize=6.7, fontweight=tfw, color=tcol)
            ptxt = str(rw["p_text"]) if ("p_text" in df.columns and pd.notna(rw.get("p_text"))) else ""
            if ptxt:
                ax_d.text(0.996, y, _minus(ptxt), ha="right", va="center", fontsize=6.7, fontweight=tfw, color=tcol)
        return ax_d

    items = list(dict.fromkeys(df["item"]))
    endpoints = list(dict.fromkeys(df["endpoint"])) if "endpoint" in df.columns else ["OS"]
    n = len(items)

    if show_yticks:
        max_ch = max((len(str(s)) for s in items), default=10)
        left_mm = min(bw * 0.41, max(15.0, max_ch * 1.03 + 1.2))
    else:
        left_mm = 2.0
    table_mm = float(table_mm_override) if (show_table and table_mm_override is not None) else (19.5 if (show_table and bw >= 75.0) else (16.8 if (show_table and bw >= 42.0) else 0.0))
    top_pad = float(top_pad_mm) if top_pad_mm is not None else (6.4 if len(endpoints) > 1 else (4.8 if (show_table or subtitle or p_badge) else 2.2))
    bot_mm = float(bot_mm_override) if bot_mm_override is not None else 7.4
    plot_w = max(10.0, bw - left_mm - table_mm - 1.2)
    plot_h = max(10.0, bh - top_pad - bot_mm)

    ax_f = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, plot_w, plot_h)
    _tidy(ax_f)
    ax_t = _add_ax_mm(fig, W, H, bx + left_mm + plot_w + 1.25, btop + top_pad, table_mm - 1.25, plot_h) if table_mm > 0 else None
    if ax_t is not None:
        ax_t.axis("off")

    ys = np.arange(n, dtype=float)[::-1]
    for idx_i, yi in enumerate(ys):
        if idx_i % 2 == 1:
            ax_f.axhspan(yi - 0.46, yi + 0.46, color=ZEBRA, zorder=0)
            if ax_t is not None:
                from matplotlib.patches import Rectangle as _ZRect
                ax_t.add_patch(_ZRect((-0.08, yi - 0.46), 1.10, 0.92, facecolor=ZEBRA, edgecolor="none", zorder=0, clip_on=False))

    if ref_x is not None:
        ax_f.axvline(float(ref_x), color=G3, lw=0.60, ls="--", zorder=1)
    if divider_after is not None:
        ax_f.axhline(float(divider_after), color=G3, lw=0.52, ls=":", zorder=1)

    if xlim is None:
        lo_min = float(df["lo"].min())
        hi_max = float(df["hi"].max())
        xlim = (max(0.4, lo_min - 0.08) if (ref_x == 1.0 and lo_min >= 0.0) else (lo_min - 0.1 * max(hi_max - lo_min, 0.2)),
                hi_max + 0.10 * max(hi_max - lo_min, 1.0))

    for yi, it in zip(ys, items):
        sub = df[df["item"] == it]
        for ei, ep in enumerate(endpoints):
            esub = sub[sub["endpoint"] == ep] if "endpoint" in sub.columns else sub
            if esub.empty:
                continue
            rw = esub.iloc[0]
            hr, lo, hi = float(rw["hr"]), float(rw["lo"]), float(rw["hi"])
            pv = float(rw["p_val"]) if ("p_val" in rw and pd.notna(rw["p_val"])) else float("nan")
            _ref_nd = float(ref_x) if ref_x is not None else 1.0
            _sig_nd = (pv == pv and pv < 0.05) or ((pv != pv) and (lo > _ref_nd or hi < _ref_nd))
            if "color" in rw and pd.notna(rw["color"]):
                c_ep = str(rw["color"])
            else:
                c_ep = (COL_SCP if hr > _ref_nd else "#3B7EA1") if _sig_nd else NS_GRAY
            off = (float(pair_offset) if ei == 0 else -float(pair_offset)) if len(endpoints) > 1 else 0.0
            is_primary = (ei == 0)
            _has_nev_col = ("nev" in df.columns and df["nev"].notna().any())
            ax_f.plot([lo, hi], [yi + off, yi + off], color=c_ep, lw=1.20, solid_capstyle="round", zorder=3)
            ax_f.scatter([hr], [yi + off], s=(13.5 if (_has_nev_col or not show_table) else 19) if is_primary else 14,
                         marker="o" if is_primary else "D",
                         facecolor=c_ep if is_primary else "white",
                         edgecolor=cima.darker(c_ep, 0.24) if is_primary else c_ep,
                         linewidths=0.50 if is_primary else 0.85, zorder=4)
            if is_primary and ax_t is not None:
                if _has_nev_col:
                    nv_s = str(rw["nev"]) if ("nev" in rw and pd.notna(rw["nev"])) else ""
                    if nv_s:
                        ax_t.text(0.02, yi, _minus(nv_s), ha="left", va="center", fontsize=6.5, color=DARK_GRAY)
                    ax_t.text(0.36, yi, _minus(val_fmt.format(hr)), ha="center", va="center", fontsize=6.55, color=INK)
                else:
                    ax_t.text(0.02, yi, _minus(val_fmt.format(hr)), ha="left", va="center", fontsize=6.55, color=INK)
                ptxt = str(rw["p_text"]) if ("p_text" in rw and pd.notna(rw["p_text"])) else ""
                if ptxt:
                    ax_t.text(0.98, yi, _minus(ptxt), ha="right", va="center", fontsize=6.5, color=DARK_GRAY)

    ax_f.set_xlim(*xlim)
    ax_f.set_ylim(-0.55, n - 0.42)
    if show_yticks:
        ax_f.set_yticks(ys)
        ax_f.set_yticklabels([str(s) for s in items], fontsize=6.7, color=INK)
        ax_f.tick_params(axis="y", length=0, pad=1.3)
    else:
        ax_f.set_yticks([])
    if xticks is not None:
        ax_f.set_xticks(xticks)
        ax_f.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.7)
    ax_f.set_xlabel(xlabel, fontsize=7.0, labelpad=1.2, color=INK)

    if subtitle:
        ax_f.set_title(str(subtitle), fontsize=6.8, pad=2.2, color=INK)
    if p_badge:
        _p_badge(ax_f, 1.0, 1.03, p_badge, ha="right", va="bottom")

    if ax_t is not None:
        ax_t.set_xlim(0, 1); ax_t.set_ylim(-0.55, n - 0.42)
        if "nev" in df.columns and df["nev"].notna().any():
            ax_t.text(0.02, n - 0.30, nev_hdr, ha="left", va="bottom", fontsize=6.55, fontweight="bold", fontstyle=("italic" if nev_hdr == "n" else "normal"), color=INK)
            ax_t.text(0.36, n - 0.30, val_hdr, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
        else:
            ax_t.text(0.04, n - 0.30, val_hdr, ha="left", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
        ax_t.text(0.98, n - 0.30, "P", ha="right", va="bottom", fontsize=6.6, fontweight="bold", fontstyle="italic", color=INK)

    if len(endpoints) > 1:
        lg_y = btop + (0.2 if top_pad_mm is not None else 0.8)
        ax_lg_f = _add_ax_mm(fig, W, H, bx + 0.8, lg_y, max(12.0, bw - table_mm - 1.2), 2.8)
        ax_lg_f.axis("off")
        handles = [
            Line2D([], [], ls="", marker="o", ms=3.7, mfc=COL_SCP, mec=cima.darker(COL_SCP, 0.22), mew=0.45, label=str(endpoints[0])),
            Line2D([], [], ls="", marker="D", ms=3.4, mfc="white", mec=INK, mew=0.80, label=str(endpoints[1])),
        ]
        ax_lg_f.legend(handles=handles, loc="center left",
                       ncol=2, frameon=False, fontsize=6.6, handletextpad=0.20, columnspacing=0.60)
    return ax_f


# ==============================================================================
# Kaplan-Meier survival curves
# ==============================================================================
def plot_km(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.6, 3.5),
    xlabel="Overall survival (months)",
    ylabel="Survival probability",
    xticks=(0, 40, 80, 120),
    ylim=(0.26, 1.08),
    yticks=(0.4, 0.7, 1.0),
    p_badge=None,
    show_risk=True,
    subtitle=None,
    show_ylabel=True,
    show_legend=True,
    facet_layout="horizontal",
    plain_p=False,
    **_ignored,
):
    """Plot Kaplan-Meier survival curves with aligned number-at-risk table.

    Fixed columns: group, time, surv; optional lo, hi, censor, color, n_risk, facet, facet_color, facet_stat, shade_gain, ls.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    if "facet" not in df.columns or not df["facet"].notna().any():
        if {"trial", "stratum"}.issubset(df.columns):
            df = df.copy()
            df["facet"] = df["trial"].astype(str) + " - " + df["stratum"].astype(str)
        elif {"ifng", "cf6"}.issubset(df.columns):
            df = df.copy()
            df["facet"] = df["ifng"].astype(str) + " / " + df["cf6"].astype(str)
    if "facet" in df.columns and df["facet"].notna().any():
        facets = list(dict.fromkeys(df["facet"]))
        groups = list(dict.fromkeys(df["group"]))
        nf = len(facets)
        fl_mode = str(facet_layout).lower()
        is_vert = (fl_mode == "vertical") and (nf >= 2)
        is_grid = (fl_mode == "grid") and (nf == 4)
        left_mm = 9.0 if show_ylabel else 5.0
        right_mm = 1.2
        leg_mm = 3.4 if show_legend else 0.4
        hdr_mm = 2.50 if is_grid else 3.0
        bot_mm = 6.8 if is_grid else 6.8
        xmax = float(max(xticks))
        g_styles = {}
        first_ax = None
        f_pal = ["#DCEAF7", "#E8ECEF", "#D8F3DC", "#FDE2C4"]
        avail_w_km = max(14.0, bw - left_mm - right_mm)
        if is_grid:
            gap_f = 2.6
            gap_v = 1.2
            fw_raw = (avail_w_km - gap_f) / 2.0
            fh_raw = max(8.0, (bh - leg_mm - bot_mm - 2 * (hdr_mm + 0.30) - gap_v) / 2.0)
            side_km = min(fw_raw, fh_raw)
            fw = fh = side_km
            used_w_km = 2 * fw + gap_f
            used_h_km = 2 * (hdr_mm + 0.30 + fh) + gap_v
            x0_km = bx + left_mm + 0.5 * max(0.0, avail_w_km - used_w_km)
            y0_km = btop + leg_mm + 0.5 * max(0.0, (bh - leg_mm - bot_mm) - used_h_km)
        elif is_vert:
            gap_v = 2.2
            tot_plots_h = max(14.0, bh - leg_mm - bot_mm - nf * (hdr_mm + 0.35) - max(0, nf - 1) * gap_v)
            side_km = min(avail_w_km, tot_plots_h / nf)
            fw = fh = side_km
            x0_km = bx + left_mm + 0.5 * max(0.0, avail_w_km - fw)
            used_h_km = nf * (hdr_mm + 0.35 + fh) + max(0, nf - 1) * gap_v
            y0_km = btop + leg_mm + 0.5 * max(0.0, (bh - leg_mm - bot_mm) - used_h_km)
        else:
            gap_f = 2.4 if nf > 1 else 0.0
            fw_raw = (avail_w_km - gap_f * max(0, nf - 1)) / max(nf, 1)
            fh_raw = max(10.0, bh - (leg_mm + hdr_mm + 0.4) - bot_mm)
            side_km = min(fw_raw, fh_raw)
            fw = fh = side_km
            used_w_km = nf * fw + max(0, nf - 1) * gap_f
            x0_km = bx + left_mm + 0.5 * max(0.0, avail_w_km - used_w_km)
            y0_km = btop + leg_mm + 0.5 * max(0.0, (bh - leg_mm - bot_mm) - (hdr_mm + 0.4 + fh))

        for fi, fac in enumerate(facets):
            if is_grid:
                r_i, c_i = fi // 2, fi % 2
                fx = x0_km + c_i * (fw + gap_f)
                h_top = y0_km + r_i * (hdr_mm + 0.30 + fh + gap_v)
                p_top = h_top + hdr_mm + 0.30
            elif is_vert:
                fx = x0_km
                h_top = y0_km + fi * (hdr_mm + 0.35 + fh + gap_v)
                p_top = h_top + hdr_mm + 0.35
            else:
                fx = x0_km + fi * (fw + gap_f)
                h_top = y0_km
                p_top = y0_km + hdr_mm + 0.4

            fsub = df[df["facet"] == fac]
            fc_h = str(fsub["facet_color"].dropna().iloc[0]) if ("facet_color" in fsub.columns and fsub["facet_color"].notna().any()) else f_pal[fi % len(f_pal)]
            ax_h = _add_ax_mm(fig, W, H, fx, h_top, fw, hdr_mm)
            ax_h.add_patch(Rectangle((0, 0), 1, 1, facecolor=fc_h, edgecolor=G3, lw=0.40))
            ax_h.text(0.5, 0.5, str(fac), ha="center", va="center", fontsize=6.65, fontweight="bold", color=INK)
            ax_h.set_xlim(0, 1); ax_h.set_ylim(0, 1); ax_h.axis("off")

            ax_f = _add_ax_mm(fig, W, H, fx, p_top, fw, fh)
            ax_f._fs_square_kind = "km"
            if first_ax is None:
                first_ax = ax_f
            _tidy(ax_f)
            curves = []
            for gi, g in enumerate(groups):
                sub = fsub[fsub["group"] == g].sort_values("time")
                if sub.empty:
                    continue
                col = str(sub["color"].dropna().iloc[0]) if ("color" in sub.columns and sub["color"].notna().any()) else ([COL_SCP, NEG_BLUE][gi % 2])
                ls = str(sub["ls"].dropna().iloc[0]) if ("ls" in sub.columns and sub["ls"].notna().any()) else ("-" if gi == 0 else "--")
                g_styles[g] = (col, ls)
                sub_line = sub[sub["is_cens"] == 0] if ("is_cens" in sub.columns and (sub["is_cens"] == 0).any()) else sub
                ts = sub_line["time"].to_numpy(float)
                sv = sub_line["surv"].to_numpy(float)
                curves.append((ts, sv, col))
                lo_col = "lo" if ("lo" in sub_line.columns and sub_line["lo"].notna().any()) else ("surv_ci_lo" if ("surv_ci_lo" in sub_line.columns and sub_line["surv_ci_lo"].notna().any()) else None)
                hi_col = "hi" if ("hi" in sub_line.columns and sub_line["hi"].notna().any()) else ("surv_ci_hi" if ("surv_ci_hi" in sub_line.columns and sub_line["surv_ci_hi"].notna().any()) else None)
                if lo_col and hi_col:
                    ci_ok = sub_line[lo_col].notna() & sub_line[hi_col].notna()
                    if ci_ok.any():
                        ax_f.fill_between(sub_line.loc[ci_ok, "time"].to_numpy(float),
                                          sub_line.loc[ci_ok, lo_col].to_numpy(float),
                                          sub_line.loc[ci_ok, hi_col].to_numpy(float),
                                          step="post", color=col, alpha=0.13, lw=0, zorder=1.6)
                ax_f.step(ts, sv, where="post", color=col, lw=1.30 if gi == 0 else 1.05, ls=ls, zorder=3.5 + gi * 0.2)
                cens_col = "censor" if ("censor" in sub.columns and sub["censor"].notna().any()) else ("is_cens" if ("is_cens" in sub.columns and sub["is_cens"].notna().any()) else None)
                if cens_col:
                    cm_m = sub[cens_col].astype(bool).to_numpy()
                    if np.any(cm_m):
                        ax_f.scatter(sub["time"].to_numpy(float)[cm_m], sub["surv"].to_numpy(float)[cm_m], marker="|", s=10, color=col, linewidths=0.58, zorder=4.0)
            if len(curves) >= 2 and ("shade_gain" in fsub.columns and fsub["shade_gain"].notna().any() and bool(int(fsub["shade_gain"].dropna().iloc[0]))):
                t_max_c = min(float(curves[0][0].max()), float(curves[1][0].max()), xmax)
                gt = np.unique(np.concatenate([[0.0, t_max_c], curves[0][0][(curves[0][0] >= 0.0) & (curves[0][0] <= t_max_c)], curves[1][0][(curves[1][0] >= 0.0) & (curves[1][0] <= t_max_c)]]))
                i_exp = np.clip(np.searchsorted(curves[0][0], gt, side="right") - 1, 0, len(curves[0][1]) - 1)
                i_ctl = np.clip(np.searchsorted(curves[1][0], gt, side="right") - 1, 0, len(curves[1][1]) - 1)
                y_exp = curves[0][1][i_exp]
                y_ctl = curves[1][1][i_ctl]
                ax_f.fill_between(gt, y_ctl, np.maximum(y_exp, y_ctl), step="post", color=cima.soft(curves[0][2], 0.62), alpha=0.38, lw=0, zorder=1.4)
            ax_f.set_xlim(0.0, xmax)
            ax_f.set_ylim(*ylim)
            ax_f.set_xticks(list(xticks))
            show_xt = ((fi // 2) == 1) if is_grid else ((not is_vert) or (fi == nf - 1))
            if show_xt:
                ax_f.set_xticklabels([f"{x:g}" for x in xticks], fontsize=6.6)
            else:
                ax_f.set_xticklabels([])
            ax_f.set_yticks(list(yticks))
            show_yt = ((fi % 2) == 0) if is_grid else (is_vert or fi == 0)
            if show_yt:
                ax_f.set_yticklabels([f"{y:g}" for y in yticks], fontsize=6.65)
                if (not is_grid) and show_ylabel and ylabel and ((not is_vert and fi == 0) or (is_vert and fi == nf // 2)):
                    ax_f.set_ylabel(ylabel, fontsize=6.9, labelpad=1.0, color=INK)
            else:
                ax_f.set_yticklabels([])
            if "facet_stat" in fsub.columns and fsub["facet_stat"].notna().any():
                st_s = str(fsub["facet_stat"].dropna().iloc[0])
                if st_s:
                    _p_badge(ax_f, 0.97, 0.96, st_s, ha="right", va="top", plain=(plain_p or fw < 18.5))
        if first_ax is not None:
            if is_grid:
                cx_xl = x0_km + 0.5 * used_w_km
                y_bot_plot = y0_km + used_h_km
                if show_ylabel and ylabel:
                    cy_yl = y0_km + 0.5 * used_h_km
                    fig.text(max(bx + 1.6, x0_km - 6.8) / W, 1.0 - cy_yl / H, ylabel,
                             ha="center", va="center", rotation=90, fontsize=6.9, color=INK)
            elif is_vert:
                cx_xl = x0_km + 0.5 * fw
                y_bot_plot = y0_km + nf * (hdr_mm + 0.35 + fh) + max(0, nf - 1) * gap_v
            else:
                cx_xl = x0_km + 0.5 * (nf * fw + max(0, nf - 1) * gap_f)
                y_bot_plot = y0_km + hdr_mm + 0.4 + fh
            fig.text(cx_xl / W, 1.0 - min(btop + bh - 0.2, y_bot_plot + (6.2 if is_grid else 5.8)) / H,
                     xlabel, ha="center", va="bottom", fontsize=6.9, color=INK)
        if show_legend and g_styles:
            ax_lg = _add_ax_mm(fig, W, H, bx + left_mm, btop, max(14.0, bw - left_mm - right_mm), leg_mm - 0.2)
            ax_lg.axis("off")
            handles = [Line2D([], [], color=c, lw=1.35 if i == 0 else 1.05, ls=ls, label=str(g))
                       for i, (g, (c, ls)) in enumerate(g_styles.items())]
            ax_lg.legend(handles=handles, loc="center left", ncol=len(handles), frameon=False,
                         fontsize=6.65, handlelength=1.1, handletextpad=0.25, columnspacing=0.65)
        return first_ax
    groups = list(dict.fromkeys(df["group"]))
    has_risk = show_risk and ("n_risk" in df.columns and pd.to_numeric(df["n_risk"], errors="coerce").notna().any()) and (bh >= 34.0)

    left_mm = 10.6 if show_ylabel else 6.8
    right_mm = 1.6
    top_pad = 4.0
    risk_h = 8.4 if has_risk else 0.0
    bot_mm = 7.0 + risk_h
    plot_w = max(12.0, bw - left_mm - right_mm)
    plot_h = max(10.0, bh - top_pad - bot_mm)
    side_s = min(plot_w, plot_h)
    ax_kx = bx + left_mm + 0.5 * (plot_w - side_s)
    ax_ky = btop + top_pad + 0.5 * (plot_h - side_s)

    ax_k = _add_ax_mm(fig, W, H, ax_kx, ax_ky, side_s, side_s)
    ax_k._fs_square_kind = "km"
    _tidy(ax_k)

    default_pal = {"Low": "#6E7684", "High": COL_SCP}
    g_cols = {}
    for gi, g in enumerate(groups):
        sub = df[df["group"] == g]
        if "color" in sub.columns and sub["color"].notna().any():
            g_cols[g] = str(sub["color"].dropna().iloc[0])
        else:
            g_cols[g] = default_pal.get(str(g), [ DARK_GRAY, COL_SCP ][gi % 2])
        sub = sub.sort_values("time")
        sub_line = sub[sub["is_cens"] == 0] if ("is_cens" in sub.columns and (sub["is_cens"] == 0).any()) else sub
        ts = sub_line["time"].to_numpy(float)
        sv = sub_line["surv"].to_numpy(float)
        lo_col = "lo" if ("lo" in sub_line.columns and sub_line["lo"].notna().any()) else ("surv_ci_lo" if ("surv_ci_lo" in sub_line.columns and sub_line["surv_ci_lo"].notna().any()) else None)
        hi_col = "hi" if ("hi" in sub_line.columns and sub_line["hi"].notna().any()) else ("surv_ci_hi" if ("surv_ci_hi" in sub_line.columns and sub_line["surv_ci_hi"].notna().any()) else None)
        if lo_col and hi_col:
            ci_ok = sub_line[lo_col].notna() & sub_line[hi_col].notna()
            if ci_ok.any():
                ax_k.fill_between(sub_line.loc[ci_ok, "time"].to_numpy(float),
                                  sub_line.loc[ci_ok, lo_col].to_numpy(float),
                                  sub_line.loc[ci_ok, hi_col].to_numpy(float),
                                  step="post", color=g_cols[g], alpha=0.15, lw=0, zorder=2.0)
        ax_k.step(ts, sv, where="post", color=g_cols[g], lw=1.40, zorder=3.5 + gi * 0.2)
        cens_col = "censor" if ("censor" in sub.columns and sub["censor"].notna().any()) else ("is_cens" if ("is_cens" in sub.columns and sub["is_cens"].notna().any()) else None)
        if cens_col:
            cm = sub[cens_col].astype(bool).to_numpy()
            if np.any(cm):
                ax_k.scatter(sub["time"].to_numpy(float)[cm], sub["surv"].to_numpy(float)[cm], marker="|", s=18, color=g_cols[g], linewidths=0.75, zorder=4.0)

    xmax = float(max(xticks))
    ax_k.set_xlim(0.0, xmax)
    ax_k.set_ylim(*ylim)
    ax_k.set_xticks(list(xticks))
    ax_k.set_yticks(list(yticks))
    ax_k.set_xlabel(xlabel, fontsize=7.0, labelpad=1.1, color=INK)
    if show_ylabel and ylabel:
        ax_k.set_ylabel(ylabel, fontsize=7.0, labelpad=1.2, color=INK)
    if subtitle:
        ax_k.set_title(str(subtitle), fontsize=6.8, pad=2.0, color=INK)

    if show_legend:
        handles = [Line2D([], [], color=g_cols[g], lw=1.6, label=str(g)) for g in groups]
        ax_k.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.06),
                    ncol=len(groups), frameon=False, fontsize=6.7, handlelength=1.1,
                    handletextpad=0.25, columnspacing=0.70)

    if p_badge:
        _p_badge(ax_k, 0.98, 0.96, p_badge, ha="right", va="top", plain=plain_p)

    if has_risk:
        ax_r = _add_ax_mm(fig, W, H, ax_kx, ax_ky + side_s + 6.8, side_s, risk_h - 0.6)
        ax_r.set_xlim(0.0, xmax)
        ax_r.set_ylim(0.0, len(groups) + 0.2)
        ax_r.axis("off")
        lbl_x_off = -(3.8 / max(side_s, 10.0)) * xmax
        right_free_mm = max(0.0, (bx + bw) - (ax_kx + side_s))
        for gi, g in enumerate(groups):
            yr = len(groups) - 0.45 - gi * 1.05
            ax_r.text(lbl_x_off, yr, str(g), ha="right", va="center",
                      fontsize=6.55, fontweight="bold", color=g_cols[g], clip_on=False)
            sub = df[df["group"] == g].sort_values("time")
            for xt in xticks:
                idx = sub["time"].searchsorted(xt, side="right") - 1
                idx = max(0, min(int(idx), len(sub) - 1))
                _raw_nr = pd.to_numeric(pd.Series([sub["n_risk"].iloc[idx]]), errors="coerce").iloc[0] if len(sub) else np.nan
                _nr_txt = f"{int(round(float(_raw_nr))):,}" if pd.notna(_raw_nr) else "—"
                ha_t = "right" if (xt == xticks[-1] and right_free_mm < 2.2) else "center"
                ax_r.text(float(xt), yr, _nr_txt, ha=ha_t, va="center", fontsize=6.5, color=INK, clip_on=False)
    return ax_k


# ==============================================================================
# Linear scatter with OLS regression band
# ==============================================================================
def plot_scatter_regression(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.6, 3.2),
    xlabel="Discovery value",
    ylabel="Replication value",
    xlim=None,
    ylim=None,
    xticks=None,
    yticks=None,
    ref_x=None,
    ref_y=None,
    subtitle=None,
    r_text=None,
    p_badge=None,
    show_ylabel=True,
    show_legend=True,
    fit_color=None,
    plain_p=False,
    **_ignored,
):
    """Plot linear scatter with OLS regression band and labeled callouts.

    Fixed columns: x, y; optional group, color, label, tx, ty, ha.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    groups = list(dict.fromkeys(df["group"])) if "group" in df.columns else ["All"]

    left_mm = 11.2 if show_ylabel else 7.2
    right_mm = 1.4
    need_top = bool(subtitle) or (show_legend and len(groups) > 1)
    top_pad = 4.0 if need_top else 1.5
    bot_mm = 7.4
    plot_w = max(10.0, bw - left_mm - right_mm)
    plot_h = max(10.0, bh - top_pad - bot_mm)

    ax_m = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, plot_w, plot_h)
    _tidy(ax_m)

    if ref_x is not None:
        ax_m.axvline(float(ref_x), color=G3, lw=0.48, ls="--", zorder=1)
    if ref_y is not None:
        ax_m.axhline(float(ref_y), color=G3, lw=0.48, ls="--", zorder=1)

    xv = df["x"].to_numpy(float)
    yv = df["y"].to_numpy(float)
    if len(xv) >= 4:
        sl, ic = np.polyfit(xv, yv, 1)
        xg = np.linspace(float(xv.min()), float(xv.max()), 60)
        yg = sl * xg + ic
        resid = yv - (sl * xv + ic)
        s_err = math.sqrt(float(np.sum(resid ** 2)) / max(len(xv) - 2, 1))
        x_mu = float(np.mean(xv))
        s_xx = max(float(np.sum((xv - x_mu) ** 2)), 1e-9)
        t_v = float(sp_stats.t.ppf(0.975, df=max(len(xv) - 2, 1)))
        ci = t_v * s_err * np.sqrt(1.0 / len(xv) + ((xg - x_mu) ** 2) / s_xx)
        lc = fit_color or (COL_SCP if len(groups) == 1 else STROKE_SLATE)
        ax_m.fill_between(xg, yg - ci, yg + ci, color=lc, alpha=0.14, lw=0, zorder=1.8)
        ax_m.plot(xg, yg, color=cima.darker(lc, 0.22) if lc == COL_SCP else lc,
                  lw=1.15, ls="--" if len(groups) > 1 else "-", zorder=3.6)

    default_gcols = [COL_SCP, DARK_GRAY, COL_MRNA, NEG_BLUE]
    g_cols = {}
    for gi, g in enumerate(groups):
        gsub = df[df["group"] == g] if "group" in df.columns else df
        col = str(gsub["color"].dropna().iloc[0]) if ("color" in gsub.columns and gsub["color"].notna().any()) else default_gcols[gi % len(default_gcols)]
        g_cols[g] = col
        pt_s = 17.0 if len(df) <= 80 else 9.5
        ax_m.scatter(gsub["x"].to_numpy(float), gsub["y"].to_numpy(float),
                     s=pt_s, facecolor=col, alpha=0.82 if len(df) <= 80 else 0.66,
                     edgecolors=cima.darker(col, 0.22) if len(df) <= 80 else "white",
                     linewidths=0.38 if len(df) <= 80 else 0.20, zorder=2.8, rasterized=(len(df) > 80))

    if "label" in df.columns and df["label"].notna().any():
        lsub = df[df["label"].notna() & (df["label"].astype(str).str.strip() != "")]
        for _, rw in lsub.iterrows():
            xk, yk = float(rw["x"]), float(rw["y"])
            tx = float(rw["tx"]) if ("tx" in rw and pd.notna(rw["tx"])) else xk
            ty = float(rw["ty"]) if ("ty" in rw and pd.notna(rw["ty"])) else yk
            ha = str(rw["ha"]) if ("ha" in rw and pd.notna(rw["ha"])) else "left"
            ax_m.scatter([xk], [yk], s=23.0, facecolors="none", edgecolors=STROKE_SLATE, linewidths=0.72, zorder=5)
            ax_m.annotate(
                str(rw["label"]), xy=(xk, yk), xytext=(tx, ty),
                fontsize=6.7, fontstyle="italic", color=INK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.52, color="#475569", shrinkA=1.2, shrinkB=2.2),
                zorder=6,
            )

    if xlim is None:
        xp = 0.14 * max(float(xv.max() - xv.min()), 0.2)
        xlim = (float(xv.min() - xp), float(xv.max() + xp))
    if ylim is None:
        yp = 0.16 * max(float(yv.max() - yv.min()), 0.2)
        ylim = (float(yv.min() - yp), float(yv.max() + yp))
    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(*ylim)
    if xticks is not None:
        ax_m.set_xticks(xticks)
        ax_m.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.7)
    if yticks is not None:
        ax_m.set_yticks(yticks)
        ax_m.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.7)
    ax_m.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)
    if show_ylabel and ylabel:
        ax_m.set_ylabel(ylabel, fontsize=6.9, labelpad=1.2, color=INK)

    if subtitle:
        ax_m.set_title(subtitle, fontsize=6.85, fontweight="normal", pad=2.0, color=INK)
    elif show_legend and len(groups) > 1:
        handles = [Line2D([], [], ls="", marker="o", ms=3.5, mfc=g_cols[g],
                          mec=cima.darker(g_cols[g], 0.22), mew=0.38, label=str(g)) for g in groups]
        ax_m.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.15, 1.01),
                    ncol=len(groups), frameon=False, fontsize=6.6,
                    handletextpad=0.16, columnspacing=0.45)

    if r_text:
        ax_m.text(0.04, 0.95, _minus(r_text), transform=ax_m.transAxes,
                  fontsize=6.6 if plain_p else 6.8,
                  fontweight="normal" if plain_p else "bold",
                  color=INK if plain_p else cima.darker(COL_SCP, 0.22),
                  ha="left", va="top")
    if p_badge:
        _p_badge(ax_m, 0.97, 0.05, p_badge, ha="right", va="bottom", plain=plain_p)
    return ax_m



# ==============================================================================
# Multi-module annotated heatmap
# ==============================================================================
def plot_heatmap_annotated(
    df: pd.DataFrame,
    ax=None,
    figsize=(5.6, 3.6),
    cmap="div",
    vmin=None,
    vmax=None,
    split_by=None,
    track_1_label=None,
    track_2_label=None,
    col_bar_label=None,
    col_bar_cmap=None,
    col_bar_vmin=None,
    col_bar_vmax=None,
    row_bar_label=None,
    row_bar_xlim=None,
    row_bar_xticks=None,
    row_bar_ref=None,
    cbar_label="Z",
    xlabel=None,
    show_yticks=True,
    italic_rows=False,
    divider_after_row=None,
    **_ignored,
):
    """Plot multi-module annotated heatmaps with top clinical/class tracks and marginal bars.

    Fixed columns: row, col, value; optional col_module, row_module, track_1_color, track_1_name, track_2_color, col_bar, row_bar, row_bar_color, row_color, col_tick.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    rows = list(dict.fromkeys(df["row"]))
    nr = len(rows)

    col_mods = list(dict.fromkeys(df["col_module"])) if "col_module" in df.columns and df["col_module"].notna().any() else [None]
    nf = len(col_mods)

    has_t1 = "track_1_color" in df.columns and df["track_1_color"].notna().any()
    has_t2 = "track_2_color" in df.columns and df["track_2_color"].notna().any()
    has_cbar_strip = "col_bar" in df.columns and df["col_bar"].notna().any()
    has_rbar = "row_bar" in df.columns and df["row_bar"].notna().any()
    has_rcol = "row_color" in df.columns and df["row_color"].notna().any()
    has_t1_leg = "track_1_name" in df.columns and df["track_1_name"].notna().any()

    if show_yticks:
        max_ch = max((len(str(r)) for r in rows), default=6)
        left_mm = min(bw * 0.30, max(12.5, max_ch * 1.08 + 2.2 + (1.8 if has_rcol else 0.0)))
    else:
        left_mm = 2.0 + (1.8 if has_rcol else 0.0)

    right_bar_mm = 16.5 if has_rbar else 1.2
    right_gap = 1.8 if has_rbar else 0.0

    leg_h = 3.6 if has_t1_leg else 0.6
    mod_hdr_h = 3.2 if (nf > 1) else 0.4
    tracks_h = (1.55 if has_t1 else 0.0) + (1.55 if has_t2 else 0.0) + (1.85 if has_cbar_strip else 0.0)
    top_total = leg_h + mod_hdr_h + tracks_h + 0.6

    has_col_ticks = "col_tick" in df.columns and df["col_tick"].notna().any()
    bot_mm = (8.8 if has_col_ticks else 5.8) + (2.4 if xlabel else 0.0)

    hm_top = btop + top_total
    hm_h = max(10.0, bh - top_total - bot_mm)
    avail_w = max(16.0, bw - left_mm - right_bar_mm - right_gap)

    cm_obj = CORR_CMAP if cmap == "corr" else (DIV_CMAP if cmap == "div" else plt.get_cmap(cmap))
    vals_all = df["value"].dropna().to_numpy(float)
    if vmin is None or vmax is None:
        m_abs = max(float(np.percentile(np.abs(vals_all), 98)) if len(vals_all) else 1.0, 0.3)
        vmin = -m_abs if vmin is None else float(vmin)
        vmax = m_abs if vmax is None else float(vmax)

    # Proportional width allocation across column modules
    mod_cols = []
    for cm in col_mods:
        fsub = df[df["col_module"] == cm] if cm is not None else df
        mod_cols.append((cm, list(dict.fromkeys(fsub["col"]))))
    tot_cols = max(1, sum(len(cs) for _, cs in mod_cols))
    f_gap = 1.6 if nf > 1 else 0.0
    net_w = max(10.0, avail_w - f_gap * (nf - 1))

    if has_rcol:
        ax_rc = _add_ax_mm(fig, W, H, bx + left_mm - 1.75, hm_top, 1.35, hm_h)
        rc_rgb = np.array([[to_rgb(str(_s.iloc[0]) if len(_s := df.loc[df["row"] == r, "row_color"].dropna()) else NS_GRAY)] for r in rows])
        ax_rc.imshow(rc_rgb, aspect="auto", interpolation="nearest")
        ax_rc.set_xlim(-0.5, 0.5); ax_rc.set_ylim(nr - 0.5, -0.5); ax_rc.axis("off")

    # Row module boundaries
    row_seps = []
    if "row_module" in df.columns and df["row_module"].notna().any():
        rmods = [str(_s.iloc[0]) if len(_s := df.loc[df["row"] == r, "row_module"].dropna()) else "" for r in rows]
        for ri in range(1, nr):
            if rmods[ri] != rmods[ri - 1]:
                row_seps.append(ri - 0.5)

    cur_x = bx + left_mm
    first_ax = None
    last_im = None
    cb_cm = plt.get_cmap(col_bar_cmap) if col_bar_cmap else plt.get_cmap("YlOrRd")
    if has_cbar_strip:
        cb_all = df["col_bar"].dropna().to_numpy(float)
        cb_lo = float(col_bar_vmin) if col_bar_vmin is not None else float(np.min(cb_all))
        cb_hi = float(col_bar_vmax) if col_bar_vmax is not None else max(float(np.max(cb_all)), cb_lo + 0.1)

    for fi, (cm_name, cols) in enumerate(mod_cols):
        nc = len(cols)
        fw = net_w * (nc / tot_cols)
        fsub = df[df["col_module"] == cm_name] if cm_name is not None else df

        piv = fsub.pivot_table(index="row", columns="col", values="value", aggfunc="first").reindex(index=rows, columns=cols)
        mat = piv.to_numpy(float)
        ax_hm = _add_ax_mm(fig, W, H, cur_x, hm_top, fw, hm_h)
        if first_ax is None:
            first_ax = ax_hm
        cm_copy = cm_obj.copy()
        cm_copy.set_bad("#F1F5F9")
        last_im = ax_hm.imshow(np.clip(mat, vmin, vmax), aspect="auto", cmap=cm_copy,
                               vmin=vmin, vmax=vmax, interpolation="nearest", rasterized=(nc > 35))

        if nr <= 24:
            for r_l in np.arange(0.5, nr - 0.5, 1.0):
                is_sep = any(abs(r_l - rs) < 0.05 for rs in row_seps)
                ax_hm.axhline(r_l, color="white", lw=1.05 if is_sep else 0.34, zorder=3 if is_sep else 2)
        else:
            for rs in row_seps:
                ax_hm.axhline(rs, color="white", lw=0.95, zorder=3)
        if divider_after_row is not None:
            ax_hm.axhline(float(divider_after_row), color=INK, lw=0.72, zorder=4)

        if nc <= 20:
            for c_l in np.arange(0.5, nc - 0.5, 1.0):
                ax_hm.axvline(c_l, color="white", lw=0.30, zorder=2)

        ax_hm.set_xlim(-0.5, nc - 0.5)
        ax_hm.set_ylim(nr - 0.5, -0.5)
        if fi == 0 and show_yticks:
            ax_hm.set_yticks(np.arange(nr))
            ax_hm.set_yticklabels([str(r) for r in rows], fontsize=6.65,
                                  fontstyle="italic" if italic_rows else "normal", color=INK)
            ax_hm.tick_params(axis="y", length=0, pad=(3.2 if has_rcol else 1.3))
        else:
            ax_hm.set_yticks([])

        if has_col_ticks:
            ct_pos, ct_lbl = [], []
            for ci, cname in enumerate(cols):
                c_rows = fsub[fsub["col"] == cname]
                if "col_tick" in c_rows.columns and c_rows["col_tick"].notna().any():
                    lbl = str(c_rows["col_tick"].dropna().iloc[0]).strip()
                    if lbl:
                        ct_pos.append(ci)
                        ct_lbl.append(lbl)
            ax_hm.set_xticks(ct_pos)
            rot_ang = 90 if (len(ct_lbl) > 4 and fw / max(len(ct_lbl), 1) < 11.0) else 0
            ax_hm.set_xticklabels(ct_lbl, rotation=rot_ang, ha="center", fontsize=6.6, color=INK)
            ax_hm.tick_params(axis="x", length=1.5 if len(ct_pos) else 0, width=0.45, pad=1.0)
        else:
            ax_hm.set_xticks([0, nc - 1] if nc > 1 else [0])
            ax_hm.set_xticklabels(["1", str(nc)] if nc > 1 else ["1"], fontsize=6.6, color=INK)
            ax_hm.tick_params(axis="x", length=1.3, width=0.45, pad=1.0)

        for sp in ax_hm.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.45); sp.set_color(G3)

        # Top annotation strips
        t_cur = hm_top - 0.35
        if has_cbar_strip:
            t_cur -= 1.65
            ax_cb = _add_ax_mm(fig, W, H, cur_x, t_cur, fw, 1.45)
            cb_v = np.array([[float(fsub.loc[fsub["col"] == c, "col_bar"].dropna().iloc[0]) if fsub.loc[fsub["col"] == c, "col_bar"].notna().any() else cb_lo for c in cols]])
            ax_cb.imshow(cb_v, aspect="auto", cmap=cb_cm, vmin=cb_lo, vmax=cb_hi, interpolation="nearest")
            ax_cb.set_xlim(-0.5, nc - 0.5); ax_cb.set_ylim(0.5, -0.5); ax_cb.axis("off")
            if fi == 0 and col_bar_label:
                fig.text((bx + left_mm - 2.0) / W, (H - t_cur - 0.72) / H, col_bar_label,
                         ha="right", va="center", fontsize=6.55, color=DARK_GRAY)

        if has_t2:
            t_cur -= 1.45
            ax_t2 = _add_ax_mm(fig, W, H, cur_x, t_cur, fw, 1.25)
            c2 = [str(fsub.loc[fsub["col"] == c, "track_2_color"].dropna().iloc[0]) if fsub.loc[fsub["col"] == c, "track_2_color"].notna().any() else "#E2E8F0" for c in cols]
            ax_t2.imshow(np.array([[to_rgb(c) for c in c2]]), aspect="auto", interpolation="nearest")
            ax_t2.set_xlim(-0.5, nc - 0.5); ax_t2.set_ylim(0.5, -0.5); ax_t2.axis("off")
            if fi == 0 and track_2_label:
                fig.text((bx + left_mm - 2.0) / W, (H - t_cur - 0.62) / H, track_2_label,
                         ha="right", va="center", fontsize=6.55, color=DARK_GRAY)

        if has_t1:
            t_cur -= 1.45
            ax_t1 = _add_ax_mm(fig, W, H, cur_x, t_cur, fw, 1.25)
            c1 = [str(fsub.loc[fsub["col"] == c, "track_1_color"].dropna().iloc[0]) if fsub.loc[fsub["col"] == c, "track_1_color"].notna().any() else "#CBD5E1" for c in cols]
            ax_t1.imshow(np.array([[to_rgb(c) for c in c1]]), aspect="auto", interpolation="nearest")
            ax_t1.set_xlim(-0.5, nc - 0.5); ax_t1.set_ylim(0.5, -0.5); ax_t1.axis("off")
            if fi == 0 and track_1_label:
                fig.text((bx + left_mm - 2.0) / W, (H - t_cur - 0.62) / H, track_1_label,
                         ha="right", va="center", fontsize=6.55, color=DARK_GRAY)

        if cm_name is not None:
            fig.text((cur_x + 0.5 * fw) / W, (H - t_cur + 0.45) / H, str(cm_name),
                     ha="center", va="bottom", fontsize=6.7, color=INK)

        cur_x += fw + f_gap

    if xlabel:
        fig.text((bx + left_mm + 0.5 * avail_w) / W, (H - (btop + bh) + 0.5) / H, str(xlabel),
                 ha="center", va="bottom", fontsize=6.9, color=INK)

    # Top track swatch legend + compact horizontal colorbar
    cbar_w = 14.5
    if has_t1_leg:
        t_pairs = []
        seen_t = set()
        _t1_src = df[["track_1_name", "track_1_color"]].dropna() if "track_1_color" in df.columns else df[["track_1_name"]].dropna().assign(track_1_color="#CBD5E1")
        for _, rw in _t1_src.drop_duplicates().iterrows():
            nm = str(rw["track_1_name"])
            if nm not in seen_t:
                seen_t.add(nm)
                t_pairs.append((nm, str(rw["track_1_color"])))
        ax_lg = _add_ax_mm(fig, W, H, bx + left_mm - 1.0, btop + 0.2, max(12.0, bw - left_mm - cbar_w - 4.0), 3.2)
        ax_lg.axis("off")
        handles = [Patch(facecolor=c, edgecolor="none", label=n) for n, c in t_pairs[:7]]
        ax_lg.legend(handles=handles, loc="center left", ncol=min(len(handles), 7), frameon=False,
                     fontsize=6.55, handlelength=0.82, handletextpad=0.22, columnspacing=0.55)

    if last_im is not None:
        ax_cbar = _add_ax_mm(fig, W, H, bx + bw - cbar_w - 1.2, btop + 1.1, cbar_w, 1.45)
        cb = fig.colorbar(last_im, cax=ax_cbar, orientation="horizontal", ticks=[vmin, 0.0 if vmin < 0 < vmax else 0.5 * (vmin + vmax), vmax])
        cb.set_ticklabels([_minus(f"{vmin:g}"), _minus(f"{(0.0 if vmin < 0 < vmax else 0.5*(vmin+vmax)):g}"), _minus(f"{vmax:g}")])
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(labelsize=6.5, length=1.0, pad=0.6)
        if cbar_label:
            fig.text((bx + bw - cbar_w - 2.0) / W, (H - (btop + 1.82)) / H, str(cbar_label),
                     ha="right", va="center", fontsize=6.55, color=INK)

    if has_rbar:
        rx = bx + left_mm + avail_w + right_gap
        ax_rb = _add_ax_mm(fig, W, H, rx, hm_top, right_bar_mm - 1.2, hm_h)
        _tidy(ax_rb)
        r_vals = []
        r_cols = []
        for r in rows:
            rsub = df[df["row"] == r]
            rv = float(rsub["row_bar"].dropna().iloc[0]) if rsub["row_bar"].notna().any() else 0.0
            rc = str(rsub["row_bar_color"].dropna().iloc[0]) if ("row_bar_color" in rsub.columns and rsub["row_bar_color"].notna().any()) else COL_SCP
            r_vals.append(rv)
            r_cols.append(rc)
        y_idx = np.arange(nr, dtype=float)
        for yi, rv, rc in zip(y_idx, r_vals, r_cols):
            ax_rb.barh(yi, rv, height=0.64, color=rc, edgecolor=cima.darker(rc, 0.22), lw=0.38, zorder=3)
        if row_bar_ref is not None:
            ax_rb.axvline(float(row_bar_ref), color=G3, ls="--", lw=0.58, zorder=2)
        if divider_after_row is not None:
            ax_rb.axhline(float(divider_after_row), color=INK, lw=0.72, zorder=4)
        ax_rb.set_ylim(nr - 0.5, -0.5)
        r_lim = row_bar_xlim or (0.0, max(max(r_vals) * 1.18, 0.5))
        ax_rb.set_xlim(*r_lim)
        ax_rb.set_yticks([])
        if row_bar_xticks is not None:
            ax_rb.set_xticks(row_bar_xticks)
            ax_rb.set_xticklabels([_minus(f"{x:g}") for x in row_bar_xticks], fontsize=6.55)
        if row_bar_label:
            ax_rb.set_xlabel(row_bar_label, fontsize=6.75, labelpad=1.1, color=INK)

    return first_ax


# ==============================================================================
# Multi-faceted bubble matrix
# ==============================================================================
def plot_bubble_matrix(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.4, 3.6),
    cmap="div",
    vmin=None,
    vmax=None,
    size_min=14.0,
    size_max=105.0,
    cbar_label="Effect",
    size_label="|Effect|",
    show_yticks=True,
    italic_rows=False,
    xtick_rot=35,
    **_ignored,
):
    """Plot multi-faceted pathway or organ dot-matrix charts with top strip and dual legend.

    Fixed columns: row, col, value, size_val; optional facet, sig, col_color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    facets = list(dict.fromkeys(df["facet"])) if ("facet" in df.columns and df["facet"].notna().any()) else [None]
    rows = list(dict.fromkeys(df["row"]))
    nr, nf = len(rows), len(facets)
    has_col_col = "col_color" in df.columns and df["col_color"].notna().any()

    if show_yticks:
        max_ch = max((len(str(r)) for r in rows), default=6)
        left_mm = min(bw * 0.38, max(12.5, max_ch * 1.12 + 1.8))
    else:
        left_mm = 1.6

    leg_mm = 11.8 if bw >= 48.0 else 0.8
    top_pad = (3.4 if facets[0] is not None else 0.8) + (1.6 if has_col_col else 0.0)
    bot_mm = 9.8 if xtick_rot >= 30 else 7.2
    grid_h = max(10.0, bh - top_pad - bot_mm)
    avail_w = max(12.0, bw - left_mm - leg_mm - 1.0)
    f_gap = 1.8 if nf > 1 else 0.0
    fw = (avail_w - f_gap * (nf - 1)) / nf

    cm_obj = CORR_CMAP if cmap == "corr" else (DIV_CMAP if cmap == "div" else plt.get_cmap(cmap))
    v_all = df["value"].dropna().to_numpy(float)
    if vmin is None or vmax is None:
        ma = max(float(np.max(np.abs(v_all))) if len(v_all) else 0.5, 0.2)
        vmin = -ma if vmin is None else float(vmin)
        vmax = ma if vmax is None else float(vmax)

    s_all = df["size_val"].dropna().to_numpy(float)
    s_lo = float(np.min(s_all)) if len(s_all) else 0.0
    s_hi = max(float(np.max(s_all)) if len(s_all) else 1.0, s_lo + 1e-6)

    first_ax = None
    last_sc = None
    for fi, fac in enumerate(facets):
        fsub = df[df["facet"] == fac] if fac is not None else df
        cols = list(dict.fromkeys(fsub["col"]))
        nc = len(cols)
        fx = bx + left_mm + fi * (fw + f_gap)

        ax_b = _add_ax_mm(fig, W, H, fx, btop + top_pad, fw, grid_h)
        if first_ax is None:
            first_ax = ax_b
        ax_b.grid(True, color="#EEF2F6", lw=0.42, zorder=0)

        r_map = {r: nr - 1 - i for i, r in enumerate(rows)}
        c_map = {c: j for j, c in enumerate(cols)}
        xs = np.array([c_map[c] for c in fsub["col"]], dtype=float)
        ys = np.array([r_map[r] for r in fsub["row"]], dtype=float)
        vs = fsub["value"].to_numpy(float)
        sv = fsub["size_val"].to_numpy(float)
        norm_s = np.clip((sv - s_lo) / (s_hi - s_lo), 0.0, 1.0)
        pts = size_min + (size_max - size_min) * norm_s
        sigs = fsub["sig"].fillna(0).to_numpy(float) > 0 if "sig" in fsub.columns else np.zeros(len(fsub), dtype=bool)
        ecols = [INK if sg else "white" for sg in sigs]
        lws = [0.68 if sg else 0.28 for sg in sigs]

        last_sc = ax_b.scatter(xs, ys, s=pts, c=np.clip(vs, vmin, vmax), cmap=cm_obj,
                               vmin=vmin, vmax=vmax, edgecolors=ecols, linewidths=lws, zorder=3)
        ax_b.set_xlim(-0.62, nc - 0.38)
        ax_b.set_ylim(-0.60, nr - 0.40)
        if fi == 0 and show_yticks:
            ax_b.set_yticks(np.arange(nr))
            ax_b.set_yticklabels([str(r) for r in rows[::-1]], fontsize=6.65,
                                 fontstyle="italic" if italic_rows else "normal", color=INK)
        else:
            ax_b.set_yticks([])
        ax_b.set_xticks(np.arange(nc))
        ha_x = "right" if (xtick_rot > 0 and xtick_rot < 85) else "center"
        ax_b.set_xticklabels([str(c) for c in cols], rotation=xtick_rot, ha=ha_x, fontsize=6.6, color=INK)
        ax_b.tick_params(length=0, pad=1.2)
        for sp in ax_b.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.45); sp.set_color(G3)

        cur_t = btop + top_pad
        if has_col_col:
            cur_t -= 1.55
            ax_cs = _add_ax_mm(fig, W, H, fx, cur_t, fw, 1.30)
            c_strip = [str(fsub.loc[fsub["col"] == c, "col_color"].dropna().iloc[0]) if fsub.loc[fsub["col"] == c, "col_color"].notna().any() else COL_SCP for c in cols]
            ax_cs.imshow(np.array([[to_rgb(c) for c in c_strip]]), aspect="auto", interpolation="nearest")
            ax_cs.set_xlim(-0.5, nc - 0.5); ax_cs.set_ylim(0.5, -0.5); ax_cs.axis("off")
        if fac is not None:
            fig.text((fx + 0.5 * fw) / W, (H - cur_t + 0.35) / H, str(fac),
                     ha="center", va="bottom", fontsize=6.7, color=INK)

    if leg_mm > 5.0 and last_sc is not None:
        lx = bx + left_mm + avail_w + 1.4
        ax_cb = _add_ax_mm(fig, W, H, lx + 0.4, btop + top_pad + 1.5, 1.7, min(14.0, grid_h * 0.45))
        cb = fig.colorbar(last_sc, cax=ax_cb, orientation="vertical", ticks=[vmin, vmax])
        cb.set_ticklabels([_minus(f"{vmin:.1f}"), _minus(f"{vmax:.1f}")])
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(labelsize=6.5, length=1.0, pad=0.8)
        fig.text(lx / W, (H - (btop + top_pad + 0.8)) / H, str(cbar_label),
                 ha="left", va="bottom", fontsize=6.55, color=INK)

        ax_sz = _add_ax_mm(fig, W, H, lx, btop + top_pad + grid_h * 0.56, leg_mm - 0.6, grid_h * 0.42)
        ax_sz.set_xlim(0, 1); ax_sz.set_ylim(0, 3.2); ax_sz.axis("off")
        ax_sz.text(0.0, 2.85, str(size_label), ha="left", va="center", fontsize=6.55, color=INK)
        for si, frac in enumerate((0.25, 1.0)):
            yv = 1.85 - si * 1.15
            sv_show = s_lo + frac * (s_hi - s_lo)
            ax_sz.scatter([0.20], [yv], s=size_min + frac * (size_max - size_min),
                          facecolor="#CBD5E1", edgecolor=INK, linewidths=0.45)
            ax_sz.text(0.46, yv, f"{sv_show:.1f}" if sv_show < 10 else f"{int(round(sv_show))}",
                       ha="left", va="center", fontsize=6.5, color=INK)

    return first_ax


# ==============================================================================
# Ranked waterfall bars / IQR mini-boxes
# ==============================================================================
def plot_waterfall(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.6, 3.0),
    ylabel="Correlation r",
    xlabel=None,
    ylim=None,
    yticks=None,
    base_y=0.0,
    ref_lines=None,
    sort_desc=True,
    sort_values=True,
    show_xticks="auto",
    xtick_rot=55,
    p_badge=None,
    r_text=None,
    subtitle=None,
    **_ignored,
):
    """Plot ranked waterfall bar or IQR mini-box sequences.

    Fixed columns: item, value; optional q25, q75, lo, hi, group, color, callout.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    d = df.sort_values("value", ascending=not bool(sort_desc), kind="mergesort").reset_index(drop=True) if sort_values else df.reset_index(drop=True)
    n = len(d)
    has_box = ("q25" in d.columns and "q75" in d.columns and d["q25"].notna().any())
    groups = list(dict.fromkeys(d["group"])) if ("group" in d.columns and d["group"].notna().any()) else []

    want_xt = (n <= 16) if show_xticks == "auto" else bool(show_xticks)
    left_mm = 11.2
    right_mm = 1.4
    top_pad = 4.2 if (subtitle or len(groups) > 1) else 1.6
    bot_mm = ((13.2 if abs(float(xtick_rot)) >= 75 else 10.5) if want_xt else 6.8)
    plot_w = max(10.0, bw - left_mm - right_mm)
    plot_h = max(10.0, bh - top_pad - bot_mm)

    ax_m = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, plot_w, plot_h)
    _tidy(ax_m)

    if base_y is not None:
        ax_m.axhline(float(base_y), color=G3, lw=0.52, ls="--", zorder=1)
    for rl in (ref_lines or []):
        if isinstance(rl, dict) and "y" in rl:
            ry = float(rl["y"])
            rc = str(rl.get("color", COL_SCP))
            ax_m.axhline(ry, color=rc, lw=0.65, ls="--", zorder=2)
            if rl.get("label"):
                ax_m.text(n - 0.6, ry, _minus(str(rl["label"])), ha="right", va="bottom",
                          fontsize=6.6, color=cima.darker(rc, 0.22), zorder=6)

    default_pal = [COL_SCP, COL_MRNA, COL_MS, NEG_BLUE, "#58B59B", DARK_GRAY]
    g_cols = {}
    for gi, g in enumerate(groups):
        sub_g = d[d["group"] == g]
        g_cols[g] = str(sub_g["color"].dropna().iloc[0]) if ("color" in sub_g.columns and sub_g["color"].notna().any()) else default_pal[gi % len(default_pal)]

    xs = np.arange(n, dtype=float)
    vals = d["value"].to_numpy(float)
    bw_bar = 0.72 if n > 28 else 0.64

    for i, (_, rw) in enumerate(d.iterrows()):
        v = float(rw["value"])
        col = str(rw["color"]) if ("color" in d.columns and pd.notna(rw.get("color"))) else (g_cols.get(rw.get("group"), default_pal[i % len(default_pal)]) if groups else COL_SCP)
        if has_box and pd.notna(rw.get("q25")) and pd.notna(rw.get("q75")):
            q1, q3 = float(rw["q25"]), float(rw["q75"])
            lo = float(rw["lo"]) if ("lo" in d.columns and pd.notna(rw.get("lo"))) else q1
            hi = float(rw["hi"]) if ("hi" in d.columns and pd.notna(rw.get("hi"))) else q3
            ax_m.plot([i, i], [lo, q1], color=DARK_GRAY, lw=0.45, zorder=2)
            ax_m.plot([i, i], [q3, hi], color=DARK_GRAY, lw=0.45, zorder=2)
            ax_m.add_patch(Rectangle((i - 0.32, q1), 0.64, max(q3 - q1, 0.004),
                                     facecolor=col, alpha=0.82, edgecolor=cima.darker(col, 0.25), lw=0.42, zorder=3))
            ax_m.plot([i - 0.32, i + 0.32], [v, v], color=INK, lw=0.75, zorder=4)
        else:
            b0 = float(base_y) if base_y is not None else 0.0
            ax_m.bar(i, v - b0, bottom=b0, width=bw_bar, facecolor=col, alpha=0.86,
                     edgecolor="none" if n > 35 else cima.darker(col, 0.22), lw=0.32, zorder=3)

    all_y = list(vals)
    if has_box:
        all_y += d["q25"].dropna().tolist() + d["q75"].dropna().tolist() + (d["lo"].dropna().tolist() if "lo" in d.columns else []) + (d["hi"].dropna().tolist() if "hi" in d.columns else [])
    if base_y is not None:
        all_y.append(float(base_y))
    for rl in (ref_lines or []):
        if isinstance(rl, dict) and "y" in rl:
            all_y.append(float(rl["y"]))
    if ylim is None:
        ylo, yhi = min(all_y), max(all_y)
        sp = max(yhi - ylo, 0.1)
        ylim = (ylo - 0.10 * sp, yhi + 0.22 * sp)

    ax_m.set_xlim(-0.75, n - 0.25)
    ax_m.set_ylim(*ylim)
    if yticks is not None:
        ax_m.set_yticks(yticks)
        ax_m.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.7)
    ax_m.set_ylabel(ylabel, fontsize=6.9, labelpad=1.2, color=INK)

    if want_xt:
        ax_m.set_xticks(xs)
        _wf_ha = "center" if abs(float(xtick_rot)) >= 75 else ("right" if abs(float(xtick_rot)) >= 15 else "center")
        ax_m.set_xticklabels(d["item"].astype(str).tolist(), rotation=float(xtick_rot), ha=_wf_ha, fontsize=6.55, color=INK)
    else:
        t_idx = [0, n // 2, n - 1] if n >= 5 else list(range(n))
        ax_m.set_xticks(t_idx)
        ax_m.set_xticklabels([str(i + 1) for i in t_idx], fontsize=6.65, color=INK)
    if xlabel:
        ax_m.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)

    if subtitle:
        ax_m.set_title(str(subtitle), fontsize=6.8, fontweight="normal", pad=2.0, color=INK)
    elif len(groups) > 1:
        handles = [Patch(facecolor=g_cols[g], edgecolor="none", label=str(g)) for g in groups]
        ax_m.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02),
                    ncol=len(groups), frameon=False, fontsize=6.6, handlelength=0.85,
                    handletextpad=0.22, columnspacing=0.55)

    if r_text:
        ax_m.text(0.98, 0.95, _minus(r_text), transform=ax_m.transAxes,
                  ha="right", va="top", fontsize=6.75, fontweight="bold", color=cima.darker(COL_SCP, 0.22))
    if p_badge:
        _p_badge(ax_m, 0.98, 0.76 if r_text else 0.95, p_badge, ha="right", va="top")
    return ax_m


# ==============================================================================
# Multi-component stacked bar chart
# ==============================================================================
def plot_stacked_bar(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.6, 3.4),
    ylabel="Cumulative active load",
    xlabel=None,
    ylim=None,
    yticks=None,
    xlim=None,
    xticks=None,
    horizontal=False,
    show_totals=True,
    total_fmt="{:.2f}",
    xtick_rot=0,
    show_legend=True,
    p_badge=None,
    **_ignored,
):
    """Plot multi-component stacked contribution or composition bar charts.

    Fixed columns: sample, state, value; optional facet, color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    facets = list(dict.fromkeys(df["facet"])) if ("facet" in df.columns and df["facet"].notna().any()) else [None]
    states = list(dict.fromkeys(df["state"]))
    nf = len(facets)

    default_pal = [COL_SCP, COL_MRNA, COL_MS, NEG_BLUE, "#58B59B", "#D9A441", NS_GRAY]
    st_cols = {}
    for si, st in enumerate(states):
        sub_s = df[df["state"] == st]
        st_cols[st] = str(sub_s["color"].dropna().iloc[0]) if ("color" in sub_s.columns and sub_s["color"].notna().any()) else default_pal[si % len(default_pal)]

    if horizontal:
        max_ch = max((len(str(s)) for s in df["sample"].unique()), default=7)
        left_mm = min(bw * 0.36, max(12.8, max_ch * 1.18 + 2.2))
        right_mm = 1.4
        leg_top = 5.8 if show_legend else 0.8
        bot_mm = 6.6
        v_gap = 2.6 if nf > 1 else 0.0
        hdr_mm = 3.8 if facets[0] is not None else 0.0
        avail_h = max(12.0, bh - leg_top - bot_mm - v_gap * (nf - 1))
        fh_each = avail_h / nf
        fw = max(10.0, bw - left_mm - right_mm)
        first_ax = None
        for fi, fac in enumerate(facets):
            fsub = df[df["facet"] == fac] if fac is not None else df
            samples = list(dict.fromkeys(fsub["sample"]))
            ns = len(samples)
            fy_top = btop + leg_top + fi * (fh_each + v_gap)
            if fac is not None:
                ax_h = _add_ax_mm(fig, W, H, bx + left_mm, fy_top, fw, hdr_mm - 0.4)
                ax_h.add_patch(Rectangle((0, 0), 1, 1, transform=ax_h.transAxes, facecolor="#EEF3F8", edgecolor="none"))
                ax_h.axis("off")
                ax_h.text(0.5, 0.5, str(fac), ha="center", va="center", fontsize=6.55, fontweight="bold", color=INK)
            ph_sub = max(6.5, fh_each - hdr_mm)
            ax_s = _add_ax_mm(fig, W, H, bx + left_mm, fy_top + hdr_mm, fw, ph_sub)
            _tidy(ax_s)
            if first_ax is None:
                first_ax = ax_s
            ys = np.arange(ns, dtype=float)[::-1]
            lefts = np.zeros(ns, dtype=float)
            for st in states:
                vs = np.array([
                    float(fsub.loc[(fsub["sample"] == sm) & (fsub["state"] == st), "value"].sum())
                    for sm in samples
                ], dtype=float)
                if np.any(vs > 0):
                    ax_s.barh(ys, vs, left=lefts, height=0.66, facecolor=st_cols[st],
                              edgecolor=cima.darker(st_cols[st], 0.24), linewidth=0.42, zorder=3)
                    lefts += vs
            f_max = max(float(lefts.max()) if len(lefts) else 1.0, 0.2)
            xl = (xlim[fi] if (isinstance(xlim, (list, tuple)) and xlim and isinstance(xlim[0], (list, tuple))) else xlim) or (0.0, f_max * (1.28 if show_totals else 1.12))
            ax_s.set_xlim(*xl)
            ax_s.set_ylim(-0.56, ns - 0.44)
            if show_totals:
                sp = xl[1] - xl[0]
                tfmt = total_fmt[fi] if isinstance(total_fmt, (list, tuple)) else total_fmt
                for yi_v, tot in zip(ys, lefts):
                    ax_s.text(tot + 0.022 * sp, yi_v, _minus(tfmt.format(tot)),
                              ha="left", va="center", fontsize=6.55, fontweight="bold", color=INK, zorder=5)
            ax_s.set_yticks(ys)
            ax_s.set_yticklabels([str(s) for s in samples], fontsize=6.65, color=INK)
            ax_s.tick_params(axis="y", length=0, pad=1.6)
            if xticks is not None:
                xt = xticks[fi] if (isinstance(xticks, (list, tuple)) and xticks and isinstance(xticks[0], (list, tuple))) else xticks
                ax_s.set_xticks(xt)
                ax_s.set_xticklabels([_minus(f"{x:g}") for x in xt], fontsize=6.55)
            else:
                ax_s.tick_params(axis="x", labelsize=6.55)
            if fi == nf - 1:
                ax_s.set_xlabel(xlabel or ylabel, fontsize=6.9, labelpad=1.1, color=INK)
        if show_legend and first_ax is not None:
            ax_lg = _add_ax_mm(fig, W, H, bx + 0.5, btop, bw - 1.0, 3.8)
            ax_lg.axis("off")
            handles = [Patch(facecolor=st_cols[s], edgecolor=cima.darker(st_cols[s], 0.24), lw=0.4, label=str(s)) for s in states]
            ax_lg.legend(handles=handles, loc="center", ncol=min(len(handles), 5), frameon=False,
                         fontsize=6.55, handlelength=0.80, handletextpad=0.20, columnspacing=0.48)
        if p_badge and first_ax is not None:
            _p_badge(first_ax, 0.98, 0.96, p_badge, ha="right", va="top")
        return first_ax

    left_mm = 10.6
    right_mm = 1.2
    leg_top = 4.4 if show_legend else 0.8
    hdr_mm = 4.4 if facets[0] is not None else 0.0
    bot_mm = 8.4 if xtick_rot > 0 else 6.4
    plot_h = max(9.0, bh - leg_top - hdr_mm - bot_mm)
    avail_w = max(10.0, bw - left_mm - right_mm)
    f_gap = 2.2 if nf > 1 else 0.0
    fw = (avail_w - f_gap * (nf - 1)) / nf

    first_ax = None
    for fi, fac in enumerate(facets):
        fsub = df[df["facet"] == fac] if fac is not None else df
        samples = list(dict.fromkeys(fsub["sample"]))
        ns = len(samples)
        fx = bx + left_mm + fi * (fw + f_gap)

        if fac is not None:
            ax_h = _add_ax_mm(fig, W, H, fx, btop + leg_top, fw, hdr_mm - 0.5)
            ax_h.add_patch(Rectangle((0, 0), 1, 1, transform=ax_h.transAxes, facecolor="#F2F4F7", edgecolor="none"))
            ax_h.axis("off")
            ax_h.text(0.5, 0.5, str(fac), ha="center", va="center", fontsize=6.6, color=INK)

        ax_s = _add_ax_mm(fig, W, H, fx, btop + leg_top + hdr_mm, fw, plot_h)
        _tidy(ax_s)
        if first_ax is None:
            first_ax = ax_s

        xs = np.arange(ns, dtype=float)
        bottoms = np.zeros(ns, dtype=float)
        for st in states:
            vs = np.array([
                float(fsub.loc[(fsub["sample"] == sm) & (fsub["state"] == st), "value"].sum())
                for sm in samples
            ], dtype=float)
            if np.any(vs > 0):
                ax_s.bar(xs, vs, bottom=bottoms, width=0.58, facecolor=st_cols[st],
                         edgecolor=cima.darker(st_cols[st], 0.28), linewidth=0.45, zorder=3)
                bottoms += vs

        f_max = max(float(bottoms.max()) if len(bottoms) else 1.0, 0.5)
        yl = (ylim[fi] if (isinstance(ylim, (list, tuple)) and ylim and isinstance(ylim[0], (list, tuple))) else ylim) or (0.0, f_max * (1.24 if show_totals else 1.12))
        ax_s.set_ylim(*yl)
        ax_s.set_xlim(-0.58, ns - 0.42)

        if show_totals:
            sp = yl[1] - yl[0]
            tfmt = total_fmt[fi] if isinstance(total_fmt, (list, tuple)) else total_fmt
            for xi, tot in zip(xs, bottoms):
                ax_s.text(xi, tot + 0.025 * sp, _minus(tfmt.format(tot)),
                          ha="center", va="bottom", fontsize=6.55, color=INK, zorder=5)

        ax_s.set_xticks(xs)
        ax_s.set_xticklabels([str(s) for s in samples], rotation=xtick_rot,
                             ha="right" if xtick_rot > 15 else "center", fontsize=6.65, color=INK)
        if fi == 0:
            ax_s.set_ylabel(ylabel, fontsize=6.9, labelpad=1.1, color=INK)
        if yticks is not None:
            yt = yticks[fi] if (isinstance(yticks, (list, tuple)) and yticks and isinstance(yticks[0], (list, tuple))) else yticks
            ax_s.set_yticks(yt)
            ax_s.set_yticklabels([_minus(f"{y:g}") for y in yt], fontsize=6.6)
        elif fi > 0 and ylim is not None and not isinstance(ylim[0], (list, tuple)):
            ax_s.set_yticks([])
            ax_s.spines["left"].set_visible(False)

    if show_legend and first_ax is not None:
        ax_lg = _add_ax_mm(fig, W, H, bx + 1.0, btop, bw - 2.0, leg_top - 0.3)
        ax_lg.axis("off")
        handles = [Patch(facecolor=st_cols[s], edgecolor=cima.darker(st_cols[s], 0.25), lw=0.4, label=str(s)) for s in states]
        ax_lg.legend(handles=handles, loc="center", ncol=min(len(handles), 5), frameon=False,
                     fontsize=6.55, handlelength=0.82, handletextpad=0.22, columnspacing=0.55)

    if p_badge and first_ax is not None:
        _p_badge(first_ax, 0.98, 0.96, p_badge, ha="right", va="top")
    return first_ax


# ==============================================================================
# Single-cell / pseudobulk UMAP embedding
# ==============================================================================
def plot_embedding(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.8, 3.4),
    subtitle=None,
    point_size=1.9,
    point_alpha=0.84,
    show_contours=True,
    show_corner_axes=True,
    legend_below=False,
    tight_bounds=False,
    **_ignored,
):
    """Plot single-cell or pseudobulk UMAP embedding manifolds.

    Fixed columns: x, y, subclass, color; optional lx, ly, show_label, tx, ty, ha.
    """
    import matplotlib.patheffects as pe

    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    top_pad = 3.6 if subtitle else 0.8
    bot_leg = (7.4 if tight_bounds else 8.4) if legend_below else 0.8
    avail_w = max(12.0, bw - (0.4 if tight_bounds else 1.2))
    avail_h = max(12.0, bh - top_pad - bot_leg)
    side = min(avail_w, avail_h)
    ax_x = bx + 0.5 * (bw - side)
    ax_y = btop + top_pad + 0.5 * (avail_h - side)
    ax_u = _add_ax_mm(fig, W, H, ax_x, ax_y, side, side)
    ax_u._fs_square_kind = "umap"
    ax_u.axis("off")

    xv = df["x"].to_numpy(float)
    yv = df["y"].to_numpy(float)
    x0, x1 = float(np.percentile(xv, 0.4)), float(np.percentile(xv, 99.6))
    y0, y1 = float(np.percentile(yv, 0.4)), float(np.percentile(yv, 99.6))
    px = (0.03 if tight_bounds else 0.14) * max(x1 - x0, 1.0)
    py = (0.04 if tight_bounds else 0.16) * max(y1 - y0, 1.0)
    xl0, xl1 = x0 - px, x1 + px
    yl0, yl1 = y0 - py, y1 + py

    if show_contours and len(xv) >= 80:
        gx, gy = np.mgrid[xl0:xl1:52j, yl0:yl1:52j]
        pos_g = np.vstack([gx.ravel(), gy.ravel()])
        try:
            sub_idx = np.linspace(0, len(xv) - 1, min(len(xv), 3500), dtype=int)
            z_bg = sp_stats.gaussian_kde(np.vstack([xv[sub_idx], yv[sub_idx]]), bw_method=0.28)(pos_g).reshape(gx.shape)
            zmax = float(z_bg.max())
            if zmax > 0.0:
                lvs = np.linspace(zmax * 0.12, zmax * 0.72, 3)
                ax_u.contour(gx, gy, z_bg, levels=lvs, colors=["#E2E8F0"], linewidths=0.45, zorder=1)
        except (np.linalg.LinAlgError, ValueError) as exc:
            print(f"[plot_embedding] KDE contour skipped: {exc}", file=sys.stderr)

    cols = df["color"].astype(str).to_numpy() if "color" in df.columns else COL_SCP
    ax_u.scatter(xv, yv, s=float(point_size), c=cols, linewidths=0, alpha=float(point_alpha), rasterized=True, zorder=2.5)

    subclasses = list(dict.fromkeys(df["subclass"]))
    if legend_below:
        ax_lg = _add_ax_mm(fig, W, H, bx, btop + bh - (5.0 if tight_bounds else 5.4), bw, 5.0 if tight_bounds else 5.4)
        ax_lg.axis("off")
        handles = []
        for sc_name in subclasses:
            sub = df[df["subclass"] == sc_name]
            sc_col = str(sub["color"].iloc[0]) if ("color" in sub.columns and pd.notna(sub["color"].iloc[0])) else INK
            handles.append(Line2D([], [], ls="", marker="o", ms=3.4, mfc=sc_col, mec="none", label=str(sc_name)))
        ax_lg.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=6.5,
                     handletextpad=0.12, columnspacing=0.45, borderaxespad=0.0)
    for sc_name in ([] if legend_below else subclasses):
        sub = df[df["subclass"] == sc_name]
        if "show_label" in sub.columns and not bool(int(sub["show_label"].iloc[0])):
            continue
        cx = float(sub["lx"].iloc[0]) if ("lx" in sub.columns and pd.notna(sub["lx"].iloc[0])) else float(sub["x"].median())
        cy = float(sub["ly"].iloc[0]) if ("ly" in sub.columns and pd.notna(sub["ly"].iloc[0])) else float(sub["y"].median())
        tx = float(sub["tx"].iloc[0]) if ("tx" in sub.columns and pd.notna(sub["tx"].iloc[0])) else cx
        ty = float(sub["ty"].iloc[0]) if ("ty" in sub.columns and pd.notna(sub["ty"].iloc[0])) else cy
        ha = str(sub["ha"].iloc[0]) if ("ha" in sub.columns and pd.notna(sub["ha"].iloc[0])) else "center"
        sc_col = str(sub["color"].iloc[0]) if ("color" in sub.columns and pd.notna(sub["color"].iloc[0])) else INK
        if abs(tx - cx) + abs(ty - cy) > 0.04 * max(xl1 - xl0, yl1 - yl0):
            ax_u.annotate(
                str(sc_name), xy=(cx, cy), xytext=(tx, ty),
                ha=ha, va="center", fontsize=6.7, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.14", fc=(1, 1, 1, 0.88), ec=cima.darker(sc_col, 0.15), lw=0.45),
                arrowprops=dict(arrowstyle="-", lw=0.48, color=cima.darker(sc_col, 0.20), shrinkA=0.8, shrinkB=1.5),
                zorder=6,
            )
        else:
            txt = ax_u.text(
                cx, cy, str(sc_name), ha=ha, va="center", fontsize=6.7, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.10", fc=(1, 1, 1, 0.84), ec="none"),
                zorder=6,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.3, foreground="white")])

    ax_u.set_xlim(xl0, xl1)
    ax_u.set_ylim(yl0, yl1)

    if show_corner_axes:
        ax0 = xl0 + 0.03 * (xl1 - xl0)
        ay0 = yl0 + 0.05 * (yl1 - yl0)
        dx_a = 0.18 * (xl1 - xl0)
        dy_a = 0.20 * (yl1 - yl0)
        ax_u.plot([ax0, ax0 + dx_a], [ay0, ay0], color=INK, lw=0.60, clip_on=False, zorder=7)
        ax_u.plot([ax0, ax0], [ay0, ay0 + dy_a], color=INK, lw=0.60, clip_on=False, zorder=7)
        ax_u.text(ax0 + 0.5 * dx_a, ay0 - 0.03 * (yl1 - yl0), "UMAP 1", ha="center", va="top", fontsize=6.6, color=INK, clip_on=False)
        ax_u.text(ax0 - 0.03 * (xl1 - xl0), ay0 + 0.5 * dy_a, "UMAP 2", ha="right", va="center", rotation=90, fontsize=6.6, color=INK, clip_on=False)

    if subtitle:
        fig.text((bx + 0.5 * bw) / W, (H - btop - 0.3) / H, str(subtitle), ha="center", va="top", fontsize=6.75, color=DARK_GRAY)
    return ax_u
