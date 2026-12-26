"""Statistical chart primitives, palette helpers, and layout annotations for figures.

Loads soft categorical, sequential, and diverging palettes from style_tokens.json
and provides helpers for RGB tinting, P-value formatting, corner statistic badges,
aligned small-multiple grids, violin and box overlays, scatter trends, reference
lines, callouts, and shared legends. Standardizes visual encoding and statistical
reporting across multi-panel scientific plots.
"""
from __future__ import annotations

import json
import math
import os
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Polygon
import numpy as np

import fs_tokens as fs

with open(os.path.join(os.path.dirname(__file__), "style_tokens.json"), encoding="utf-8") as _fh:
    _T = json.load(_fh)
_C = _T["cima_soft"]
CATEGORY = list(_C["category"])
PAIR = dict(_C["pair"])
SCP = _C["scp"]
POINT_ALPHA, FILL_ALPHA = float(_C["point_alpha"]), float(_C["fill_alpha"])
POINT_SIZE, MAX_POINTS = float(_C["point_size"]), int(_C["max_points"])
GUIDE = _C["guide"]
GUIDE_DASH = (0, tuple(GUIDE["dash"]))


def soft(color, f: float = 0.45) -> tuple[float, float, float]:
    """Blend `color` toward white by fraction `f` in RGB space."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def darker(color, f: float = 0.25) -> tuple[float, float, float]:
    """Darken `color` toward black by fraction `f` in RGB space."""
    r, g, b = to_rgb(color)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def soft_cmap(name: str = "cima_seq") -> LinearSegmentedColormap:
    """Return the soft sequential colormap configured in style_tokens.json."""
    return LinearSegmentedColormap.from_list(name, _C["seq_soft"])


def div_cmap(name: str = "cima_div") -> LinearSegmentedColormap:
    """Return the soft diverging colormap configured in style_tokens.json."""
    return LinearSegmentedColormap.from_list(name, _C["div_soft"])


def category(n: int | None = None) -> list[str]:
    """Return categorical colors, cycling cleanly if `n` exceeds the base palette length."""
    return CATEGORY if n is None else [CATEGORY[i % len(CATEGORY)] for i in range(n)]


def fmt_p(p: float) -> str:
    """Format a P value using Unicode superscripts and an explicit float64 underflow floor (< 10⁻³⁰⁰)."""
    if p is None or not np.isfinite(p) or p < 0.0:
        return "P = NA"
    if p < 1e-300:
        return "P < 10⁻³⁰⁰"
    if p >= 1e-3:
        s = f"{p:.3f}".rstrip("0").rstrip(".") if p < 0.1 else f"{p:.2f}"
        return f"P = {s}"
    e = int(math.floor(math.log10(p)))
    m = p / 10 ** e
    sup = str(e).replace("-", "⁻").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"P = {m:.1f} × 10{sup}"


def stat_corner(ax, text: str | None = None, *, r=None, rho=None, auc=None, hr=None, p=None, n=None,
                loc: str = "upper left", color=None, fontsize=None):
    """Annotate summary statistics (r, rho, AUROC, HR, P, n) in one corner of `ax`."""
    if text is None:
        parts = []
        if r is not None:
            parts.append(f"r = {r:.2f}".replace("-", "−"))
        if rho is not None:
            parts.append(f"ρ = {rho:.2f}".replace("-", "−"))
        if auc is not None:
            parts.append(f"AUROC = {auc:.2f}")
        if hr is not None:
            parts.append(f"HR = {hr:.2f}")
        if p is not None:
            parts.append(fmt_p(p))
        if n is not None:
            parts.append(f"n = {n:,}")
        text = "\n".join(parts) if len(parts) > 2 else ", ".join(parts)
    xy = {
        "upper left": (0.04, 0.97, "left", "top"),
        "upper right": (0.96, 0.97, "right", "top"),
        "lower left": (0.04, 0.03, "left", "bottom"),
        "lower right": (0.96, 0.03, "right", "bottom"),
    }[loc]
    return ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3],
                   fontsize=fontsize or fs.SZ["note"], color=color or fs.INK, linespacing=1.15)


def small_multiples(fig, slot, n: int, ncols: int | None = None, *, sharey: bool = True, sharex: bool = False,
                    wspace: float = 0.18, hspace: float = 0.35):
    """Subdivide a GridSpec slot into `n` aligned small-multiple axes with optional shared y/x scales."""
    ncols = ncols or n
    nrows = int(math.ceil(n / ncols))
    sub = GridSpecFromSubplotSpec(nrows, ncols, subplot_spec=slot, wspace=wspace, hspace=hspace)
    axes, first = [], None
    for i in range(n):
        kw = {}
        if first is not None:
            if sharey:
                kw["sharey"] = first
            if sharex:
                kw["sharex"] = first
        ax = fig.add_subplot(sub[i // ncols, i % ncols], **kw)
        first = first or ax
        if sharey and i % ncols:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    return axes


def panel_title(ax, text: str, *, sub: str | None = None) -> None:
    """Set a compact panel title with an optional secondary subtitle line."""
    ax.set_title(text, fontsize=fs.SZ["label"], fontweight="normal", pad=3, color=fs.INK)
    if sub:
        ax.text(0.5, 1.0, sub, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=fs.SZ["note"], color=fs.G3)


def shared_labels(axes: Sequence, *, xlabel: str | None = None, ylabel: str | None = None) -> None:
    """Apply a single shared y-axis label on the leftmost axis and a centered x-axis label across `axes`."""
    for ax in axes:
        ax.set_ylabel("")
        ax.set_xlabel("")
    if ylabel:
        axes[0].set_ylabel(ylabel)
    if xlabel:
        fig = axes[0].figure
        fig.canvas.draw()
        boxes = [a.get_position() for a in axes]
        x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
        y0 = min(b.y0 for b in boxes)
        lab = axes[0].xaxis.label
        fig.text((x0 + x1) / 2, y0 - 0.035, xlabel, ha="center", va="top",
                 fontsize=lab.get_fontsize(), color=fs.INK)


def _subsample(v, cap, rng):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if cap and len(v) > cap:
        v = rng.choice(v, size=cap, replace=False)
    return v


def violin_points(ax, groups: Mapping[str, Iterable[float]], colors: Mapping[str, str] | None = None, *,
                  order: Sequence[str] | None = None, width: float = 0.78, max_points: int | None = None,
                  points: bool = True, half: bool = False, seed: int = 0, bw: float | str = "scott",
                  clip: tuple[float, float] | None = None, labels: bool = True):
    """Draw KDE violin distributions overlaid with IQR bars, median markers, and seeded jittered points."""
    from scipy.stats import gaussian_kde
    rng = np.random.default_rng(seed=seed)
    order = list(order or groups.keys())
    colors = colors or dict(zip(order, category(len(order))))
    cap = MAX_POINTS if max_points is None else max_points
    for i, g in enumerate(order):
        v_all = np.asarray(list(groups[g]), dtype=float)
        v_all = v_all[np.isfinite(v_all)]
        if len(v_all) == 0:
            continue
        c = colors[g]
        if len(v_all) >= 5 and np.std(v_all) > 1e-12:
            kde = gaussian_kde(v_all, bw_method=bw)
            lo, hi = (clip if clip else (v_all.min(), v_all.max()))
            ys = np.linspace(lo, hi, 200)
            d = kde(ys)
            d = d / d.max() * (width / 2)
            if half:
                ax.fill_betweenx(ys, i, i + d, color=soft(c, 1 - FILL_ALPHA), lw=0, zorder=1)
            else:
                ax.fill_betweenx(ys, i - d, i + d, color=soft(c, 1 - FILL_ALPHA), lw=0, zorder=1)
        if points:
            v = _subsample(v_all, cap, rng)
            spread = width * (0.16 if half else 0.22)
            xc = (i - width * 0.18) if half else i
            ax.scatter(xc + rng.uniform(-spread, spread, len(v)), v, s=POINT_SIZE, color=c,
                       alpha=POINT_ALPHA, lw=0, zorder=2, rasterized=len(v) > 300)
        q1, med, q3 = np.percentile(v_all, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color=darker(c, 0.35), lw=2.2, solid_capstyle="round", zorder=3)
        ax.scatter([i], [med], s=14, color="white", edgecolor=darker(c, 0.35), lw=0.7, zorder=4)
    ax.set_xlim(-0.6, len(order) - 0.4)
    if labels:
        ax.set_xticks(range(len(order)), order)
    return order


def box_points(ax, groups: Mapping[str, Iterable[float]], colors: Mapping[str, str] | None = None, *,
               order: Sequence[str] | None = None, width: float = 0.55, max_points: int | None = None,
               seed: int = 0, labels: bool = True, positions: Sequence[float] | None = None,
               paired: Sequence[tuple[str, str]] | None = None, pair_color=None, point_size: float | None = None):
    """Draw boxplots with seeded jittered observations and optional paired trajectory lines across groups."""
    rng = np.random.default_rng(seed=seed)
    order = list(order or groups.keys())
    colors = colors or dict(zip(order, category(len(order))))
    pos = list(positions) if positions is not None else list(range(len(order)))
    cap = MAX_POINTS if max_points is None else max_points
    partner = {}
    for a, b in (paired or []):
        partner[b] = a
        partner[a] = b
    jit, xs_all = {}, {}
    ps = POINT_SIZE if point_size is None else point_size
    for i, g in enumerate(order):
        v_all = np.asarray(list(groups[g]), dtype=float)
        c = colors[g]
        if g in partner:
            v = v_all
            p_g = partner[g]
            if p_g in jit:
                if len(jit[p_g]) != len(v):
                    raise ValueError(f"Paired box_points groups {p_g!r} and {g!r} must have equal length ({len(jit[p_g])} vs {len(v)})")
                j = jit[p_g]
            else:
                j = rng.uniform(-width * 0.30, width * 0.30, len(v))
            jit[g] = j
        else:
            v = _subsample(v_all, cap, rng)
            j = rng.uniform(-width * 0.42, width * 0.42, len(v))
        xs_all[g] = pos[i] + j
        ok = np.isfinite(v)
        ax.scatter(xs_all[g][ok], v[ok], s=ps, color=c, alpha=POINT_ALPHA, lw=0, zorder=3,
                   rasterized=len(v) > 300)
        vf = v_all[np.isfinite(v_all)]
        bp = ax.boxplot([vf], positions=[pos[i]], widths=width, showfliers=False, patch_artist=True,
                        medianprops=dict(color=darker(c, 0.3), lw=1.1),
                        boxprops=dict(facecolor=soft(c, 0.30), edgecolor=darker(c, 0.2), lw=0.9),
                        whiskerprops=dict(color=darker(c, 0.2), lw=0.8),
                        capprops=dict(color=darker(c, 0.2), lw=0.8), manage_ticks=False)
        for b in bp["boxes"]:
            b.set_zorder(1)
        for k in ("medians", "whiskers", "caps"):
            for ln in bp[k]:
                ln.set_zorder(4)
    for a, b in (paired or []):
        va = np.asarray(list(groups[a]), float)
        vb = np.asarray(list(groups[b]), float)
        for k in range(len(va)):
            ax.plot([xs_all[a][k], xs_all[b][k]], [va[k], vb[k]], color=pair_color or "#AEB5BF",
                    lw=0.4, alpha=0.7, zorder=2)
    ax._cima_xs = xs_all
    ax.set_xlim(min(pos) - 0.6, max(pos) + 0.6)
    if labels:
        ax.set_xticks(pos, order)
    return order


def scatter_trend(ax, x, y, *, color=None, color_by=None, cmap=None, fit: bool = True, band: bool = True,
                  label_stat: str | None = "r", loc: str = "upper left", max_points: int | None = None, seed: int = 0):
    """Plot a scatter cloud with an OLS trend line, 95% confidence band, and Pearson/Spearman annotation."""
    from scipy import stats
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rng = np.random.default_rng(seed=seed)
    idx = np.arange(len(x))
    cap = MAX_POINTS if max_points is None else max_points
    if cap and len(idx) > cap:
        idx = rng.choice(idx, cap, replace=False)
    base = color or CATEGORY[4]
    if color_by is not None:
        cb = np.asarray(color_by, float)[ok][idx]
        cm = cmap or LinearSegmentedColormap.from_list("cima_ramp", [soft(base, 0.7), darker(base, 0.35)])
        ax.scatter(x[idx], y[idx], c=cb, cmap=cm, s=POINT_SIZE * 2, alpha=0.8, lw=0, zorder=2)
    else:
        ax.scatter(x[idx], y[idx], s=POINT_SIZE * 2, color=base, alpha=POINT_ALPHA + 0.15, lw=0, zorder=2)
    out = {}
    if fit and len(x) >= 5:
        res = stats.linregress(x, y)
        xs = np.linspace(x.min(), x.max(), 100)
        yh = res.intercept + res.slope * xs
        ln = darker(base, 0.45)
        if band:
            n = len(x)
            resid = y - (res.intercept + res.slope * x)
            s = np.sqrt(np.sum(resid ** 2) / (n - 2))
            se = s * np.sqrt(1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
            t = stats.t.ppf(0.975, n - 2)
            ax.fill_between(xs, yh - t * se, yh + t * se, color=soft(base, 0.6), alpha=0.6, lw=0, zorder=1)
        ax.plot(xs, yh, color=ln, lw=fs.LW["data"], zorder=3)
        if label_stat == "r":
            rr, pp = stats.pearsonr(x, y)
            stat_corner(ax, r=rr, p=pp, loc=loc)
            out = {"r": rr, "p": pp}
        elif label_stat == "rho":
            rr, pp = stats.spearmanr(x, y)
            stat_corner(ax, rho=rr, p=pp, loc=loc)
            out = {"rho": rr, "p": pp}
    return out


def shared_hline(axes: Sequence, y: float, *, label: str | None = None, color=None, continuous: bool = True) -> None:
    """Draw a dashed horizontal reference guide across one or more aligned axes."""
    color = color or GUIDE["colour"]
    lw = GUIDE["lw"]
    if not continuous:
        for ax in axes:
            ax.axhline(y, color=color, lw=lw, ls=GUIDE_DASH, zorder=0.5)
    else:
        fig = axes[0].figure
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        p0 = inv.transform(axes[0].transData.transform((axes[0].get_xlim()[0], y)))
        p1 = inv.transform(axes[-1].transData.transform((axes[-1].get_xlim()[1], y)))
        fig.add_artist(plt.Line2D([p0[0], p1[0]], [p0[1], p1[1]], transform=fig.transFigure,
                                  color=color, lw=lw, ls=GUIDE_DASH, zorder=0.5))
    if label:
        import matplotlib.patheffects as pe
        axes[-1].text(axes[-1].get_xlim()[1], y, label, ha="right", va="bottom", zorder=8,
                      fontsize=fs.SZ["note"], color=color, clip_on=False,
                      path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


def callout(ax, x0, y0, w, h, *, color=None, coords: str = "data", pad: float = 0.0, label: str | None = None,
            label_loc: str = "top"):
    """Draw a dashed rounded callout rectangle in `data` or `axes` coordinates for cross-panel linking."""
    color = color or CATEGORY[4]
    tr = ax.transData if coords == "data" else ax.transAxes
    box = FancyBboxPatch((x0 - pad, y0 - pad), w + 2 * pad, h + 2 * pad,
                         boxstyle="round,pad=0,rounding_size=%.3f" % (0.12 * min(w, h)),
                         transform=tr, fill=False, ec=color, lw=_C["callout_lw"], ls=GUIDE_DASH,
                         zorder=6, clip_on=False)
    ax.add_patch(box)
    if label:
        lx, ly = (x0 + w / 2, y0 + h + pad) if label_loc == "top" else (x0 + w + pad, y0 + h / 2)
        ax.text(lx, ly, label, transform=tr, ha="center" if label_loc == "top" else "left",
                va="bottom" if label_loc == "top" else "center", fontsize=fs.SZ["note"], color=color)
    box._cima = (ax, x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad, coords)
    return box


def _anchor(box, side):
    ax, x0, y0, w, h, coords = box._cima
    pts = {
        "right": (x0 + w, y0 + h / 2),
        "left": (x0, y0 + h / 2),
        "top": (x0 + w / 2, y0 + h),
        "bottom": (x0 + w / 2, y0),
    }
    return ax, pts[side], (ax.transData if coords == "data" else ax.transAxes)


def link(src, dst, *, src_side: str = "right", dst_side: str = "left", color=None, arrow: bool = True,
         dst_xy: tuple[float, float] | None = None):
    """Connect a `callout` box to another `callout` or target Axes using a dashed figure-level ConnectionPatch."""
    ax_a, xy_a, tr_a = _anchor(src, src_side)
    if hasattr(dst, "_cima"):
        _, xy_b, tr_b = _anchor(dst, dst_side)
    else:
        tr_b = dst.transAxes
        xy_b = dst_xy or {"left": (0.0, 0.5), "right": (1.0, 0.5), "top": (0.5, 1.0), "bottom": (0.5, 0.0)}[dst_side]
    color = color or src.get_edgecolor()
    con = ConnectionPatch(xyA=xy_a, coordsA=tr_a, xyB=xy_b, coordsB=tr_b, color=color,
                          lw=_C["callout_lw"], ls=GUIDE_DASH, zorder=7,
                          arrowstyle="-|>" if arrow else "-", mutation_scale=6, shrinkA=0, shrinkB=1)
    ax_a.figure.add_artist(con)
    return con


def cone(ax_src, ax_dst, src_span: tuple[float, float], dst_span: tuple[float, float] = (0.0, 1.0), *,
         color=None, alpha: float = 0.35, orientation: str = "h"):
    """Draw a translucent zoom trapezoid connecting a span on `ax_src` to `ax_dst`."""
    fig = ax_src.figure
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    color = color or PAIR["case"]
    if orientation == "h":
        xs = ax_src.get_xlim()[1]
        a0 = inv.transform(ax_src.transData.transform((xs, src_span[0])))
        a1 = inv.transform(ax_src.transData.transform((xs, src_span[1])))
        b0 = inv.transform(ax_dst.transAxes.transform((0, dst_span[0])))
        b1 = inv.transform(ax_dst.transAxes.transform((0, dst_span[1])))
    else:
        ys = ax_src.get_ylim()[0]
        a0 = inv.transform(ax_src.transData.transform((src_span[0], ys)))
        a1 = inv.transform(ax_src.transData.transform((src_span[1], ys)))
        b0 = inv.transform(ax_dst.transAxes.transform((dst_span[0], 1)))
        b1 = inv.transform(ax_dst.transAxes.transform((dst_span[1], 1)))
    poly = Polygon([a0, a1, b1, b0], closed=True, transform=fig.transFigure, fc=soft(color, 0.35),
                   ec="none", alpha=alpha, zorder=0.3)
    fig.patches.append(poly)
    return poly


def tidy(ax, *, grid: bool = False, ypad: float = 0.12) -> None:
    """Despine top/right borders, style left/bottom axes, and add 12% upper y-headroom once per shared-y group."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#334155")
    ax.tick_params(colors=fs.INK)
    if grid:
        ax.grid(axis="y", color="#EDEDED", lw=0.4, zorder=0)
    shared = ax.get_shared_y_axes().get_siblings(ax)
    if any(getattr(a, "_cima_padded", False) for a in shared):
        return
    lo, hi = ax.get_ylim()
    r = hi - lo
    ax.set_ylim(lo - r * ypad * 0.3, hi + r * ypad)
    ax._cima_padded = True


def legend_row(anchor_ax, colors: Mapping[str, str], *, marker: str = "o", y: float = 1.16, ncol: int | None = None):
    """Place a frameless horizontal point-marker legend row above `anchor_ax`."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=marker, ms=4, mfc=c, mec="none", label=k) for k, c in colors.items()]
    return anchor_ax.legend(handles=h, ncol=ncol or len(h), frameon=False, loc="lower left",
                            bbox_to_anchor=(0, y), handletextpad=0.2, columnspacing=1.1, borderaxespad=0)
