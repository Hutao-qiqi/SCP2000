"""THE bar-chart master (one and only). Style = SCP2000 manuscript Fig 2b/2c.

Every bar chart in every figure calls facet_bars(); figure scripts do not restyle bars.

    facets = [dict(title="All sites\\n(n = 32,712)",
                   vals={method_id: (value, q25, q75)},      # q25/q75 = nan -> no error bar
                   bracket=dict(m1=None, m2="SCP2000_v2", label="****"))]  # m1=None: all baselines vs own
    methods = [(label, method_id, colour, hatch_or_None), ...]  # fixed order, own method last
    facet_bars(fig, x_mm, y_top_mm, w_mm, plot_h_mm, page_w, page_h, facets, methods, own="SCP2000_v2",
               ylim=(-0.12, 1.08), ylabel="Per-site median Pearson r")
    legend_row(fig, x_mm, y_mm, w_mm, page_w, page_h, methods)

Look: light-grey header bar per facet "name (n = ...)"; bars with dark thin edge; black IQR error bars;
value above each bar; own-method value as dashed line across the facet; bracket + stars; square-swatch legend.
"""
from __future__ import annotations
import numpy as np
from matplotlib.patches import Rectangle

# SCP2000 Fig 2b legend colours (sampled from Fig2.png), light -> dark -> warm, own method last
SCP2000_RAMP = ["#D8D8D8", "#BCDBCE", "#9AC9C9", "#77B8C4", "#4C9499", "#3E91A4",
               "#D7C790", "#E4B16A", "#E3A15E", "#E29A57"]
SCP2000_OWN = "#E48959"
SCP2000_MS = "#2F6F7E"
HEADER = "#F2F2F2"
EDGE = "#3A3A3A"
INK = "#334155"


def stars(p):
    if p is None or not np.isfinite(p):
        return None
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


def _fmt(v, digits=2):
    s = f"{v:.{digits}f}"
    if float(s) == 0:
        s = f"{0:.{digits}f}"
    return s.replace("-", "−")


def facet_bars(fig, x_mm, y_top_mm, w_mm, plot_h_mm, page_w, page_h, facets, methods, own,
               ylim, ylabel=None, gap_mm=1.6, header_h_mm=6.4, digits=2, value_pt=6.5, yticks=None,
               tick_labels=False, show_values=True, own_line=True, ref_y=0.0, strip_bg=True):
    def ax_mm(x0, y0, w, h):
        return fig.add_axes([x0 / page_w, (page_h - y0 - h) / page_h, w / page_w, h / page_h])

    order = [m[1] for m in methods]
    col = {m[1]: m[2] for m in methods}
    hatch = {m[1]: (m[3] if len(m) > 3 else None) for m in methods}
    nb = [len(f["vals"]) for f in facets]
    slot = (w_mm - gap_mm * (len(facets) - 1)) / (sum(nb) + 0.9 * len(facets))
    lo_y, hi_y = ylim
    span = hi_y - lo_y
    import textwrap
    CH = 0.19 * 6.5                     # mm per character at 6.5 pt
    titles = []
    for f in facets:
        fw_ = slot * (len([k for k in order if k in f["vals"]]) + 0.9)
        width = max(3, int((fw_ - 0.8) / CH))
        lines = []
        for part in str(f["title"]).split("\n"):
            lines += textwrap.wrap(part, width=width, break_long_words=False) or [""]
        titles.append("\n".join(lines))
    n_lines = max(t.count("\n") + 1 for t in titles)
    hdr_h = max(header_h_mm, n_lines * 2.75 + 1.0)
    plot_h_mm = plot_h_mm - (hdr_h - header_h_mm)
    header_h_mm = hdr_h
    x = x_mm
    axes = []
    for fi, f in enumerate(facets):
        f = dict(f, title=titles[fi])
        keys = [k for k in order if k in f["vals"]]
        fw = slot * (len(keys) + 0.9)
        hdr = ax_mm(x, y_top_mm, fw, header_h_mm)
        if strip_bg:
            hdr.add_patch(Rectangle((0, 0), 1, 1, transform=hdr.transAxes, facecolor=HEADER, edgecolor="none"))
        hdr.axis("off")
        hdr.text(0.5, 0.5, f["title"], ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.05)
        ax = ax_mm(x, y_top_mm + header_h_mm + 0.6, fw, plot_h_mm)
        tops = {}
        slot_mm = fw / (len(keys) + 0.9)
        txt_mm = 0.6 * value_pt * 0.3528 * (digits + 2)          # rendered width of "0.44"
        rot = 90 if (tick_labels or slot_mm < txt_mm + 0.4) else 0
        own_only = (show_values == "own")
        show_here = bool(show_values) and (own_only or slot_mm >= value_pt * 0.3528 + 0.3)   # no room even vertically -> no numbers
        pad = (txt_mm + 1.0) / plot_h_mm * span if rot else (value_pt * 0.3528 + 0.8) / plot_h_mm * span
        for i, k in enumerate(keys):
            v, q1, q3 = f["vals"][k]
            _by = lo_y if lo_y > 0 else 0.0
            ax.bar(i, v - _by, bottom=_by, width=0.72, color=col[k], edgecolor=EDGE, linewidth=0.5, zorder=2, hatch=hatch[k])
            top = max(v, 0)
            if np.isfinite(q1) and np.isfinite(q3):
                ax.errorbar(i, v, yerr=[[max(v - q1, 0)], [max(q3 - v, 0)]], fmt="none", ecolor=INK,
                            elinewidth=0.5, capsize=1.3, capthick=0.5, zorder=3)
                top = max(q3, v, 0)
            draw_val = show_here and ((not own_only) or (k == own))
            if draw_val:
                if own_only:
                    ax.text(i, top + 0.022 * span, _fmt(v, digits), ha="center", va="bottom",
                            fontsize=max(5.4, value_pt - 0.8), fontweight="bold", color="#C2592B", zorder=5)
                elif rot:
                    ax.text(i, top + 0.015 * span, _fmt(v, digits), rotation=90, rotation_mode="anchor",
                            ha="left", va="center", fontsize=value_pt, color=INK, zorder=4)
                else:
                    ax.text(i, top + 0.012 * span, _fmt(v, digits), ha="center", va="bottom", fontsize=value_pt,
                            color=INK, zorder=4)
            tops[k] = top + (pad if draw_val else 0.03 * span)
        if own in keys and own_line:
            ax.plot([-0.55, len(keys) - 0.45], [f["vals"][own][0]] * 2, color=col[own], lw=0.8,
                    ls=(0, (3.5, 2)), zorder=1)
        br = f.get("bracket")
        if br and br.get("label"):
            j2 = keys.index(br["m2"])
            if br.get("m1") is None:   # all baselines vs own method
                base = [i for i, k in enumerate(keys) if k != br["m2"] and (hatch[k] is None)]
                y1 = max(tops[keys[i]] for i in base) + 0.02 * span
                xa, xb = base[0], base[-1]
                ax.plot([xa, xa, xb, xb], [y1 - 0.025 * span, y1, y1, y1 - 0.025 * span], color=INK, lw=0.5)
                xm = 0.5 * (xa + xb)
            else:                      # one baseline vs own method
                xm = keys.index(br["m1"])
                y1 = tops[br["m1"]]
            y2 = max(y1, tops[br["m2"]], max(tops[keys[i]] for i in range(min(int(xm), j2), max(int(xm), j2) + 1))) + 0.07 * span
            cap = hi_y - 0.09 * span                       # keep bracket and stars inside the plot area
            if y2 > cap:
                y2 = cap
                y1 = min(y1, y2 - 0.05 * span)
            ax.plot([xm, xm, j2, j2], [y1, y2, y2, min(tops[br["m2"]], y2)], color=INK, lw=0.5)
            ax.text(0.5 * (xm + j2), y2 + 0.004 * span, br["label"], ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.axhline(ref_y, color="#94A3B8", lw=0.6, ls="--", zorder=0)
        ax.set_xlim(-0.75, len(keys) - 0.25)
        ax.set_ylim(lo_y, hi_y)
        if tick_labels:
            lab = {m[1]: m[0] for m in methods}
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([lab[k] for k in keys], rotation=90, fontsize=6.6)
            ax.tick_params(axis="x", length=1.5, width=0.5, pad=1)
        else:
            ax.set_xticks([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if fi == 0:
            if ylabel:
                ax.set_ylabel(ylabel, fontsize=7.0)
            if yticks is not None:
                ax.set_yticks(yticks)
            ax.tick_params(axis="y", labelsize=6.5, length=2, width=0.5)
        else:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
        axes.append(ax)
        x += fw + gap_mm
    return axes


def _legend_lines(methods, w_mm, pt=6.5, sw_mm=2.4, gap_mm=3.0):
    ch = pt * 0.185
    items = [(m, sw_mm + 1.2 + len(str(m[0])) * ch + gap_mm) for m in methods]
    lines, cur, cw = [], [], 0.0
    for m, wd in items:
        if cur and cw + wd > w_mm:
            lines.append((cur, cw)); cur, cw = [], 0.0
        cur.append((m, wd)); cw += wd
    lines.append((cur, cw))
    return lines


def legend_height(methods, w_mm, line_mm=3.9):
    return len(_legend_lines(methods, w_mm)) * line_mm + 1.0


def legend_row(fig, x_mm, y_mm, w_mm, page_w, page_h, methods, pt=6.5, sw_mm=2.4, line_mm=3.9):
    """Square-swatch legend, flowing left to right, wrapped to the panel width, each line centred."""
    for li, (row, rw) in enumerate(_legend_lines(methods, w_mm, pt, sw_mm)):
        xx = x_mm + max(0.0, (w_mm - rw) / 2)
        yy = y_mm + li * line_mm
        for m, wd in row:
            ax = fig.add_axes([xx / page_w, (page_h - yy - sw_mm) / page_h, sw_mm / page_w, sw_mm / page_h])
            ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=m[2], edgecolor=EDGE, lw=0.5, hatch=m[3] if len(m) > 3 else None))
            ax.axis("off")
            fig.text((xx + sw_mm + 1.2) / page_w, (page_h - yy - sw_mm / 2) / page_h, m[0], fontsize=pt,
                     ha="left", va="center", color=INK)
            xx += wd


def plot(df, ax=None, figsize=(6.8, 4.6), ylabel="Per-site median Pearson r", xlabel=None,
         ylim=None, yticks=None, xlim=None, xticks=None, horizontal=False,
         own=None, legend=True, digits=2, tick_labels=False, show_values=True, gap_row_mm=8.0,
         reserve_legend_mm=0.0, legend_span_mm=0.0, ref_y=0.0, strip_bg=True, own_line=True, **_ignored):
    """Master for chart types bar_grouped / bar_dots (SCP2000 Fig 2b).

    Fixed columns: facet, method, value; optional q25, q75 (IQR bars), facet_row (0, 1, ... -> stacked rows of
    facets), color, hatch, label (legend text, default = method), bracket_vs ("all" or a baseline method; put it
    on the own-method row), star (text above the bracket, e.g. "****"). Method order = first appearance;
    own method = `own` or the last method. Returns the list of facet axes.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=300)
        bb = (0.0, 0.0, 1.0, 1.0)
    else:
        fig = ax.figure
        p = ax.get_position()
        bb = (p.x0, p.y0, p.width, p.height)
        ax.remove()
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    x_mm, w_mm = bb[0] * W, bb[2] * W
    top_mm, h_mm = (1 - bb[1] - bb[3]) * H, bb[3] * H

    d = df.copy()
    _key_cols = [c for c in ("facet_row", "facet", "method") if c in d.columns]
    if _key_cols and d.duplicated(subset=_key_cols).any():
        _disambig = next((c for c in ("group", "item") if c in d.columns and d[c].notna().any()), None)
        if _disambig is not None:
            _fac_cols = [c for c in ("facet_row", "facet") if c in d.columns]
            if d["method"].nunique(dropna=True) == 1 and not d.duplicated(subset=_fac_cols + [_disambig]).any():
                # e.g., Fig6 H: single facet + single method key, distinct items in `group`/`item`
                d["method"] = d[_disambig].astype(str)
            elif not d.duplicated(subset=([c for c in ("facet_row",) if c in d.columns] + [_disambig, "method"])).any():
                # e.g., Fig6 J: single facet, distinct groups with repeated method keys
                d["facet"] = d[_disambig].astype(str)
            else:
                d["method"] = d["method"].astype(str) + " (" + d[_disambig].astype(str) + ")"
        if d.duplicated(subset=_key_cols).any():
            _seq = d.groupby(_key_cols, sort=False).cumcount()
            d["method"] = [f"{m} #{k + 1}" if k > 0 else str(m) for m, k in zip(d["method"], _seq)]
    meths = list(dict.fromkeys(d["method"]))
    own = own or meths[-1]
    if own in meths:
        meths = [m for m in meths if m != own] + [own]
    base = [m for m in meths if m != own]
    ramp = {m: SCP2000_RAMP[min(len(SCP2000_RAMP) - 1, round(i * (len(SCP2000_RAMP) - 1) / max(1, len(base) - 1)))]
            for i, m in enumerate(base)}
    ramp[own] = SCP2000_OWN
    def first(m, col, default=None):
        if col in d and d.loc[d.method == m, col].notna().any():
            return d.loc[d.method == m, col].dropna().iloc[0]
        return default
    methods = [(first(m, "label", m), m, first(m, "color", ramp[m]), first(m, "hatch", None)) for m in meths]
    if horizontal:
        facets_list = list(dict.fromkeys(d["facet"]))
        nf = max(len(facets_list), 1)
        nm = max(len(methods), 1)
        max_ch = max((len(str(f)) for f in facets_list), default=8)
        has_badge = ("badge_color" in d.columns and d["badge_color"].notna().any())
        badge_w = 1.6 if has_badge else 0.0
        left_mm = min(w_mm * 0.38, max(14.5, max_ch * 1.15 + 2.4 + badge_w))
        right_mm = 1.6
        title_pad = 4.2
        leg_top = 4.8 if legend else 0.6
        bot_mm = 6.6
        pw = max(12.0, w_mm - left_mm - right_mm)
        ph = max(12.0, h_mm - title_pad - leg_top - bot_mm)

        ax_h = fig.add_axes([(x_mm + left_mm) / W, (H - (top_mm + title_pad + leg_top) - ph) / H, pw / W, ph / H])
        if has_badge:
            ax_bg = fig.add_axes([(x_mm + left_mm - badge_w - 0.35) / W, (H - (top_mm + title_pad + leg_top) - ph) / H, badge_w / W, ph / H])
            ax_bg.set_xlim(0, 1)
            ax_bg.set_ylim(-0.52, nf - 0.48)
            ax_bg.axis("off")
        else:
            ax_bg = None

        all_v = pd.to_numeric(d["value"], errors="coerce").dropna().to_numpy(float)
        xl_raw = xlim or ylim
        if xl_raw is not None and not isinstance(xl_raw[0], (list, tuple)):
            lo_x, hi_x = float(xl_raw[0]), float(xl_raw[1])
        else:
            lo_x = min(0.0, float(np.min(all_v))) if len(all_v) else 0.0
            hi_x = (float(np.max(all_v)) * (1.14 if show_values else 1.06)) if len(all_v) else 1.0
        span_x = max(hi_x - lo_x, 1e-6)
        base_x = lo_x if lo_x > 0.0 else 0.0

        # Tight CIMA horizontal bar packing: touching within each organ group (group_span=0.78), crisp 0.22 inter-group gap
        grp_span = 0.78
        bar_h = grp_span / nm
        ys_center = np.arange(nf, dtype=float)[::-1]

        for fi_idx, (yc, fac_nm) in enumerate(zip(ys_center, facets_list)):
            if fi_idx % 2 == 1:
                ax_h.axhspan(yc - 0.48, yc + 0.48, color="#F6F8FB", zorder=0)
            fsub = d[d["facet"] == fac_nm]
            if ax_bg is not None:
                b_ser = fsub["badge_color"].dropna() if "badge_color" in fsub.columns else pd.Series(dtype=str)
                b_col = str(b_ser.iloc[0]) if len(b_ser) else "#94A3B8"
                ax_bg.add_patch(Rectangle((0.08, yc - 0.38), 0.84, 0.76, facecolor=b_col, edgecolor="none"))
            for mi_idx, (m_lbl, m_id, m_col, m_hat) in enumerate(methods):
                msub = fsub[fsub["method"] == m_id]
                if msub.empty:
                    continue
                v = float(msub["value"].iloc[0])
                row_col = str(msub["color"].dropna().iloc[0]) if ("color" in msub.columns and msub["color"].notna().any()) else m_col
                # Top-to-bottom within group: own method first (top of group) or fixed method order reversed so last=top
                y_pos = yc + 0.5 * grp_span - (nm - 1 - mi_idx + 0.5) * bar_h
                ax_h.barh(y_pos, v - base_x, left=base_x, height=bar_h * 0.94,
                          color=row_col, alpha=0.90, edgecolor=EDGE, linewidth=0.38, hatch=m_hat, zorder=2.5)
                if "q25" in msub.columns and "q75" in msub.columns and pd.notna(msub["q25"].iloc[0]) and pd.notna(msub["q75"].iloc[0]):
                    q1, q3 = float(msub["q25"].iloc[0]), float(msub["q75"].iloc[0])
                    ax_h.errorbar(v, y_pos, xerr=[[max(v - q1, 0.0)], [max(q3 - v, 0.0)]],
                                  fmt="none", ecolor=INK, elinewidth=0.45, capsize=1.1, zorder=3.5)
                if show_values is True or (show_values == "own" and m_id == own):
                    ax_h.text(max(v, base_x) + 0.014 * span_x, y_pos, _fmt(v, digits),
                              ha="left", va="center", fontsize=6.5,
                              fontweight="bold" if m_id == own else "normal", color=INK, zorder=4.5)

        if ref_y is not None:
            ax_h.axvline(float(ref_y), color="#64748B", lw=0.60, ls="--", zorder=1.5)
        ax_h.set_xlim(lo_x, hi_x)
        ax_h.set_ylim(-0.52, nf - 0.48)
        ax_h.set_yticks(ys_center)
        ax_h.set_yticklabels([str(f) for f in facets_list], fontsize=6.6, color=INK)
        ax_h.tick_params(axis="y", length=0, pad=(badge_w * 2.835 + 2.2) if has_badge else 1.6)
        xt_use = xticks if xticks is not None else yticks
        if xt_use is not None and not isinstance(xt_use[0], (list, tuple)):
            ax_h.set_xticks(xt_use)
            ax_h.set_xticklabels([f"{x:g}".replace("-", "−") for x in xt_use], fontsize=6.6, color=INK)
        else:
            ax_h.tick_params(axis="x", labelsize=6.6)
        ax_h.set_xlabel(xlabel or ylabel, fontsize=6.9, labelpad=1.1, color=INK)
        for sp in ("top", "right"):
            ax_h.spines[sp].set_visible(False)
        ax_h.spines["left"].set_linewidth(0.55)
        ax_h.spines["bottom"].set_linewidth(0.55)

        if legend:
            # Put legend in reverse order so top bar of each group appears first from left to right
            legend_row(fig, x_mm + 1.0, top_mm + title_pad + 0.2, w_mm - 2.0, W, H, list(reversed(methods)), pt=6.55, sw_mm=2.1, line_mm=3.5)
        return [ax_h]

    if "facet_row" not in d:
        d["facet_row"] = 0
    rows = sorted(d.facet_row.unique())
    leg_w = float(legend_span_mm) if float(legend_span_mm) > 0 else (w_mm - 12.0)
    leg_h = (legend_height(methods, leg_w) + 1.0) if legend else 0.0
    if float(reserve_legend_mm) > 0:
        leg_h = max(leg_h, float(reserve_legend_mm))
    gap_row = gap_row_mm + (12.0 if tick_labels is True else 0.0)
    bottom_pad = 12.0 if tick_labels else 0.0
    row_h = (h_mm - leg_h - bottom_pad - gap_row * (len(rows) - 1)) / len(rows)
    hdr = 6.4 if strip_bg else 3.8
    axes = []
    for ri, r in enumerate(rows):
        sub = d[d.facet_row == r]
        facets = []
        for fac in dict.fromkeys(sub.facet):
            g = sub[sub.facet == fac]
            vals = {}
            for _, rr in g.iterrows():
                q1 = rr["q25"] if "q25" in g and pd.notna(rr.get("q25")) else float("nan")
                q3 = rr["q75"] if "q75" in g and pd.notna(rr.get("q75")) else float("nan")
                mk = rr.method
                if mk in vals:
                    _suffix = 2
                    while f"{mk} #{_suffix}" in vals:
                        _suffix += 1
                    mk = f"{mk} #{_suffix}"
                vals[mk] = (float(rr.value), float(q1), float(q3))
            br = None
            if "bracket_vs" in g:
                o = g[g.method == own]
                br_row = None
                if len(o) and pd.notna(o.iloc[0].get("bracket_vs")) and str(o.iloc[0].get("bracket_vs")).strip():
                    br_row = o.iloc[0]
                else:
                    br_cands = g[g["bracket_vs"].notna() & (g["bracket_vs"].astype(str).str.strip() != "")]
                    if len(br_cands):
                        br_row = br_cands.iloc[0]
                if br_row is not None:
                    vs = str(br_row["bracket_vs"]).strip()
                    br = dict(m1=None if vs == "all" else vs, m2=br_row["method"], label=br_row.get("star"))
            facets.append(dict(title=fac, vals=vals, bracket=br))
        lo = min(0.0, min(min(v[0], v[1] if v[1] == v[1] else 0) for f in facets for v in f["vals"].values()))
        hi = max(max(v[0], v[2] if v[2] == v[2] else 0) for f in facets for v in f["vals"].values())
        yl = ylim[ri] if isinstance(ylim, (list, tuple)) and ylim and isinstance(ylim[0], (list, tuple)) else ylim
        yl = yl or (lo - 0.08 * (hi - lo), hi + 0.42 * (hi - lo))
        yt = yticks[ri] if isinstance(yticks, (list, tuple)) and yticks and isinstance(yticks[0], (list, tuple)) else yticks
        axes += facet_bars(fig, x_mm + 12.0, top_mm + ri * (row_h + gap_row), w_mm - 12.0, row_h - hdr - 0.6, W, H,
                           facets, methods, own, ylim=yl, ylabel=ylabel, header_h_mm=hdr, digits=digits, yticks=yt,
                           tick_labels=(tick_labels is True) or (tick_labels == "last" and ri == len(rows) - 1), show_values=show_values, own_line=own in set(sub.method), strip_bg=strip_bg)
    if legend:
        legend_row(fig, x_mm + 12.0, top_mm + h_mm - leg_h + 1.0, leg_w, W, H, methods)
    return axes
