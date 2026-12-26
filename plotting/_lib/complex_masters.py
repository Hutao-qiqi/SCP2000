"""Complex multi-subaxis chart renderers for composed publication figure panels.

Implements plot_contour_trajectory, plot_heatmap_annotated, plot_box_summary,
plot_bubble_matrix, plot_alluvial, plot_quadrant_scatter, plot_line_ci, plot_roc,
and plot_volcano within millimeter-bounded layout boxes using shared styling
primitives. Supports reproducible rendering of high-dimensional density contours,
differential profiles, confidence bands, and classification curves with consistent
typography and color encoding.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, Patch, PathPatch, Rectangle
from scipy.stats import gaussian_kde

import cima
from chart_masters import (
    COL_MRNA, COL_MS, COL_SCP, CORR_CMAP, DARK_GRAY, DIV_CMAP, G3, INK, NEG_BLUE, NS_GRAY, STROKE_SLATE, ZEBRA,
    _add_ax_mm, _box_mm, _minus, _p_badge, _tidy,
)


# ==============================================================================
# 2D KDE contour and trajectory overlay
# ==============================================================================
def plot_contour_trajectory(
    df: pd.DataFrame,
    ax=None,
    figsize=(5.2, 3.2),
    levels=4,
    show_legend=True,
    p_badge=None,
    layout="horizontal",
    xlabel="UMAP1",
    ylabel="UMAP2",
    **_ignored,
):
    """Plot model-space vs raw-space 2D KDE contours and trajectory separation.

    Fixed columns: x, y, group; optional space, tier, color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    spaces = list(dict.fromkeys(df["space"])) if "space" in df.columns else ["SCP2000 space"]
    has_tier = "tier" in df.columns and df["tier"].notna().any()
    fg_df = df[df["tier"].astype(str) != "bg"] if has_tier else df
    groups = list(dict.fromkeys(fg_df["group"]))
    nsp = len(spaces)

    is_vert_ct = (str(layout).lower() == "vertical") and (nsp >= 2)
    top_pad = 6.4 if show_legend else 3.4
    bot_mm = 2.6
    avail_h_ct = max(10.0, bh - top_pad - bot_mm)
    if is_vert_ct:
        gap_mm = 3.8
        fw_raw = max(12.0, bw - 1.4)
        fh_raw = max(10.0, (avail_h_ct - gap_mm * (nsp - 1)) / nsp)
        side_ct = min(fw_raw, fh_raw)
        fw = fh = side_ct
        x0_ct = bx + 0.5 * (bw - fw)
        used_h_ct = nsp * fh + max(0, nsp - 1) * gap_mm
        y0_ct = btop + top_pad + 0.5 * max(0.0, avail_h_ct - used_h_ct)
    else:
        lpad_ct = 2.4 if str(ylabel) != "UMAP2" else 0.0
        gap_mm = 2.6 if nsp > 1 else 0.0
        fw_raw = (bw - 1.2 - lpad_ct - gap_mm * max(0, nsp - 1)) / max(nsp, 1)
        fh_raw = avail_h_ct
        side_ct = min(fw_raw, fh_raw)
        fw = fh = side_ct
        used_w_ct = nsp * fw + max(0, nsp - 1) * gap_mm
        x0_ct = bx + lpad_ct + 0.5 * max(0.0, bw - lpad_ct - used_w_ct)
        y0_ct = btop + top_pad + 0.5 * max(0.0, avail_h_ct - fh)

    red_ramp = ["#F6B8B3", "#EB7A73", "#D6453E", "#B23630"]
    blue_ramp = ["#BDD4EA", "#7FAED8", "#4A86BE", "#2F669E"]
    traj_cols_def = [NEG_BLUE, COL_MRNA, COL_SCP, COL_MS]
    is_traj = (len(groups) >= 3) or any(int((fg_df["group"] == g).sum()) < 15 * nsp for g in groups)

    first_ax = None
    g_color_map = {}
    for si, sp_name in enumerate(spaces):
        sx = x0_ct if is_vert_ct else (x0_ct + si * (fw + gap_mm))
        sy = (y0_ct + si * (fh + gap_mm)) if is_vert_ct else y0_ct
        ax_s = _add_ax_mm(fig, W, H, sx, sy, fw, fh)
        ax_s._fs_square_kind = "umap"
        if first_ax is None:
            first_ax = ax_s
        ax_s.axis("off")

        sub_sp = df[df["space"] == sp_name] if "space" in df.columns else df
        xa = sub_sp["x"].to_numpy(float)
        ya = sub_sp["y"].to_numpy(float)
        if len(xa) < 8:
            continue
        x0, x1 = float(np.percentile(xa, 1)), float(np.percentile(xa, 99))
        y0, y1 = float(np.percentile(ya, 1)), float(np.percentile(ya, 99))
        px, py = 0.22 * max(x1 - x0, 0.5), 0.24 * max(y1 - y0, 0.5)
        gx, gy = np.mgrid[(x0 - px):(x1 + px):56j, (y0 - py):(y1 + py):56j]
        pos_grid = np.vstack([gx.ravel(), gy.ravel()])

        try:
            z_all = gaussian_kde(np.vstack([xa, ya]), bw_method=0.42)(pos_grid).reshape(gx.shape)
            lv_bg = np.linspace(float(z_all.max()) * 0.12, float(z_all.max()) * 0.80, 4)
            ax_s.contour(gx, gy, z_all, levels=lv_bg, colors=["#DCE2EA"], linewidths=0.48, zorder=1)
        except Exception:
            pass

        if has_tier and is_traj:
            bg_sub = sub_sp[sub_sp["tier"].astype(str) == "bg"]
            if len(bg_sub) > 0:
                ax_s.scatter(bg_sub["x"].to_numpy(float), bg_sub["y"].to_numpy(float),
                             s=9.0, facecolor="#CBD5E1", edgecolor="none", alpha=0.55, zorder=1.6)

        fg_sp = sub_sp[sub_sp["tier"].astype(str) != "bg"] if has_tier else sub_sp
        centroids = []
        for gi, gname in enumerate(groups):
            gsub = fg_sp[fg_sp["group"] == gname]
            xg, yg = gsub["x"].to_numpy(float), gsub["y"].to_numpy(float)
            if len(xg) == 0:
                continue
            explicit_c = str(gsub["color"].dropna().iloc[0]) if ("color" in gsub.columns and gsub["color"].notna().any()) else None
            if is_traj:
                c_pt = explicit_c or traj_cols_def[gi % len(traj_cols_def)]
                g_color_map[gname] = c_pt
                ax_s.scatter(xg, yg, s=16.0, facecolor=c_pt, edgecolor="white", linewidths=0.32, alpha=0.90, zorder=3.4 + gi * 0.2)
                cx_m, cy_m = float(np.median(xg)), float(np.median(yg))
                ax_s.scatter([cx_m], [cy_m], s=28.0, facecolor=c_pt, edgecolor=STROKE_SLATE, linewidths=0.72, zorder=5.2)
                centroids.append((cx_m, cy_m, c_pt))
            else:
                if len(xg) < 6:
                    continue
                is_non = ("non" in str(gname).lower()) or ("ctrl" in str(gname).lower()) or (gi == 1)
                if explicit_c:
                    ramp = [cima.soft(explicit_c, 0.68), cima.soft(explicit_c, 0.34), explicit_c, cima.darker(explicit_c, 0.28)]
                else:
                    ramp = blue_ramp if is_non else red_ramp
                zo_g = 2.3 if is_non else 3.2
                g_color_map[gname] = explicit_c or ramp[-2]
                ax_s.scatter(xg, yg, s=5.0, facecolor=ramp[2], edgecolor="none", alpha=0.50, zorder=zo_g - 0.1, rasterized=(len(xg) > 80))
                try:
                    zg = gaussian_kde(np.vstack([xg, yg]), bw_method=0.40)(pos_grid).reshape(gx.shape)
                    zmax = float(zg.max())
                    if zmax > 0:
                        lvs_f = np.linspace(zmax * 0.16, zmax * 1.01, min(levels, 4) + 1)
                        ax_s.contourf(gx, gy, zg, levels=lvs_f, colors=ramp[:len(lvs_f)-1], alpha=0.28, zorder=zo_g)
                        lvs = np.linspace(zmax * 0.18, zmax * 0.88, min(levels, 4))
                        ax_s.contour(gx, gy, zg, levels=lvs, colors=ramp[:len(lvs)], linewidths=0.88, zorder=zo_g + 0.1)
                except Exception:
                    ax_s.scatter(xg, yg, s=6, color=ramp[-2], alpha=0.5)
                centroids.append((float(np.median(xg)), float(np.median(yg)), ramp[-1], is_non))

        if is_traj and len(centroids) >= 2:
            for k_i in range(len(centroids) - 1):
                c0, c1 = centroids[k_i], centroids[k_i + 1]
                if math.hypot(c1[0] - c0[0], c1[1] - c0[1]) > 1e-3:
                    ax_s.add_patch(FancyArrowPatch(
                        (c0[0], c0[1]), (c1[0], c1[1]),
                        arrowstyle="-|>", mutation_scale=6.8, lw=0.95, color=INK, shrinkA=2.2, shrinkB=2.2, zorder=6.0,
                    ))
        elif len(centroids) >= 2:
            non_cs = [c for c in centroids if len(c) >= 4 and c[3]]
            rsp_cs = [c for c in centroids if len(c) >= 4 and not c[3]]
            c_non = non_cs[0] if non_cs else centroids[0]
            c_resp = rsp_cs[0] if rsp_cs else centroids[-1]
            ax_s.scatter([c_non[0]], [c_non[1]], s=16, facecolor="white", edgecolor=STROKE_SLATE, linewidths=0.75, zorder=5)
            ax_s.scatter([c_resp[0]], [c_resp[1]], s=18, facecolor=COL_SCP, edgecolor=STROKE_SLATE, linewidths=0.75, zorder=5.2)
            ax_s.add_patch(FancyArrowPatch(
                (c_non[0], c_non[1]), (c_resp[0], c_resp[1]),
                arrowstyle="-|>", mutation_scale=6.5, lw=0.92, color=STROKE_SLATE, shrinkA=1.8, shrinkB=1.5, zorder=5.5,
            ))

        xl0, xl1 = x0 - px, x1 + px
        yl0, yl1 = y0 - py, y1 + py
        ax_s.set_xlim(xl0, xl1); ax_s.set_ylim(yl0, yl1)
        ax_x0, ax_y0 = xl0 + 0.04 * (xl1 - xl0), yl0 + 0.05 * (yl1 - yl0)
        dx_a, dy_a = 0.20 * (xl1 - xl0), 0.22 * (yl1 - yl0)
        ax_s.plot([ax_x0, ax_x0 + dx_a], [ax_y0, ax_y0], color=INK, lw=0.65, clip_on=False)
        ax_s.plot([ax_x0, ax_x0], [ax_y0, ax_y0 + dy_a], color=INK, lw=0.65, clip_on=False)
        if (is_vert_ct and si == nsp - 1) or (not is_vert_ct and si == 0):
            ax_s.text(ax_x0 + 0.25 * dx_a, ax_y0 - 0.04 * (yl1 - yl0), str(xlabel), ha="left", va="top", fontsize=6.6, color=INK)
            ax_s.text(ax_x0 - 0.04 * (xl1 - xl0), ax_y0 + 0.25 * dy_a, str(ylabel), ha="right", va="bottom", rotation=90, fontsize=6.6, color=INK)
        ax_s.text(0.5 * (xl0 + xl1), yl1 - 0.01 * (yl1 - yl0), str(sp_name), ha="center", va="bottom", fontsize=6.8, color=INK)
        if si == 0 and p_badge:
            _p_badge(ax_s, 0.98, 0.96, p_badge, ha="right", va="top")

    if show_legend and first_ax is not None and len(groups) >= 2:
        ax_lg = _add_ax_mm(fig, W, H, bx, btop, bw, 3.2)
        ax_lg.axis("off")
        if is_traj:
            handles = [Line2D([], [], ls="", marker="o", ms=3.8, mfc=g_color_map.get(g, COL_SCP), mec=INK, mew=0.4, label=str(g)) for g in groups]
        else:
            handles = [
                Line2D([], [], color=g_color_map.get(groups[0], red_ramp[-2]), lw=1.3, label=str(groups[0])),
                Line2D([], [], color=g_color_map.get(groups[1], blue_ramp[-2]), lw=1.3, label=str(groups[1])),
            ]
        ax_lg.legend(handles=handles, loc="center", ncol=min(len(handles), 4), frameon=False, fontsize=6.65,
                     handlelength=1.0, handletextpad=0.22, columnspacing=0.65)
    return first_ax


# ==============================================================================
# Multi-module patient-by-feature heatmap
# ==============================================================================
def plot_heatmap_annotated(
    df: pd.DataFrame,
    ax=None,
    figsize=(6.4, 2.4),
    vmin=-1.8,
    vmax=1.8,
    cmap="onco",
    xlabel="Patients sorted by score",
    row_bar_label=None,
    row_bar_xlim=None,
    row_bar_xticks=None,
    track_labels=None,
    track_legend=None,
    score_label="Score",
    legend_ncol=6,
    show_module_legend=False,
    show_yticks=True,
    cut_col_idx=None,
    legend_top_pad=0.0,
    **_ignored,
):
    """Plot multi-module patient-by-feature heatmaps with score waterfall, top ribbons, and marginal bar.

    Fixed columns: row, col, value; optional module, module_color, score_val, track_1, track_2, track_3, row_bar, row_bar_color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    rows = list(dict.fromkeys(df["row"]))
    cols = list(dict.fromkeys(df["col"]))
    nr, nc = len(rows), len(cols)

    has_sc = "score_val" in df.columns and df["score_val"].notna().any()
    has_t1 = "track_1" in df.columns and df["track_1"].notna().any()
    has_t2 = "track_2" in df.columns and df["track_2"].notna().any()
    has_t3 = "track_3" in df.columns and df["track_3"].notna().any()
    has_t4 = "track_4" in df.columns and df["track_4"].notna().any()
    has_mod = "module" in df.columns and df["module"].notna().any()
    has_rbar = "row_bar" in df.columns and df["row_bar"].notna().any()

    max_rch = max((len(str(r)) for r in rows), default=6) if show_yticks else 0
    mod_mm = 3.2 if has_mod else 0.0
    lbl_mm = min(bw * 0.27, max(14.2, max_rch * 1.18 + 2.0)) if show_yticks else (14.0 if has_mod else 2.0)
    left_mm = lbl_mm + mod_mm
    rbar_mm = 19.5 if has_rbar else 1.2
    rgap_mm = 3.6 if has_rbar else 0.0

    t_cols_present = [c for c, ok in [("track_1", has_t1), ("track_2", has_t2), ("track_3", has_t3), ("track_4", has_t4)] if ok]
    n_tracks = len(t_cols_present)
    eff_ncol = max(1, min(len(track_legend), int(legend_ncol))) if track_legend else 1
    n_leg_rows = math.ceil(len(track_legend) / eff_ncol) if track_legend else 0
    leg_mm = (3.3 if n_leg_rows == 1 else (0.7 + 2.55 * n_leg_rows)) if track_legend else 0.5
    sc_mm = 4.6 if has_sc else 0.0
    tracks_mm = n_tracks * 2.45 + (0.6 if n_tracks > 0 else 0.0) + sc_mm
    top_total = float(legend_top_pad) + leg_mm + tracks_mm
    bot_mm = 7.4

    hm_w = max(18.0, bw - left_mm - rbar_mm - rgap_mm)
    hm_h = max(10.0, bh - top_total - bot_mm)
    hm_x = bx + left_mm
    hm_top = btop + top_total

    if track_legend:
        ax_lg = _add_ax_mm(fig, W, H, bx + 0.6, btop + float(legend_top_pad), bw - rbar_mm - 1.4, max(3.0, leg_mm - 0.3))
        ax_lg.axis("off")
        handles = [Patch(facecolor=c, edgecolor="none", label=lb) for lb, c in track_legend]
        ax_lg.legend(handles=handles, loc="center left", ncol=eff_ncol, frameon=False,
                     fontsize=6.5, handlelength=0.82, handletextpad=0.20, columnspacing=0.48, labelspacing=0.26)

    col_first = df.drop_duplicates("col").set_index("col")
    t_names = track_labels or ["Arm", "Stratum", "PFS"]
    cur_t = hm_top - 0.45
    for idx_rev, tcol in enumerate(reversed(t_cols_present)):
        ti = n_tracks - 1 - idx_rev
        cur_t -= 2.42
        ax_tr = _add_ax_mm(fig, W, H, hm_x, cur_t, hm_w, 1.62)
        c_arr = np.array([[to_rgb(str(col_first.loc[c, tcol])) for c in cols]])
        ax_tr.imshow(c_arr, aspect="auto", interpolation="nearest", rasterized=(nc > 120))
        ax_tr.set_xlim(-0.5, nc - 0.5); ax_tr.set_ylim(0.5, -0.5); ax_tr.axis("off")
        tlbl = t_names[ti] if ti < len(t_names) else tcol
        ax_tr.text(-0.014 * nc, 0.0, str(tlbl), ha="right", va="center", fontsize=6.6, color=INK, clip_on=False)

    if has_sc:
        cur_t -= 4.35
        ax_sc = _add_ax_mm(fig, W, H, hm_x, cur_t, hm_w, 3.75)
        sv_arr = np.array([float(col_first.loc[c, "score_val"]) for c in cols], dtype=float)
        xs_sc = np.arange(nc, dtype=float)
        ax_sc.axhline(0.0, color=G3, lw=0.45, ls=":")
        ax_sc.fill_between(xs_sc, 0.0, np.where(sv_arr >= 0, sv_arr, 0.0), color="#D6453E", alpha=0.85, lw=0, rasterized=(nc > 120))
        ax_sc.fill_between(xs_sc, 0.0, np.where(sv_arr < 0, sv_arr, 0.0), color="#1F7A8C", alpha=0.85, lw=0, rasterized=(nc > 120))
        if cut_col_idx is not None:
            ax_sc.axvline(float(cut_col_idx) - 0.5, color=INK, lw=0.65, ls="--")
        ax_sc.set_xlim(-0.5, nc - 0.5)
        _nonneg_sc = (float(np.nanmin(sv_arr)) >= -1e-6)
        s_lim = max(float(np.nanpercentile(np.abs(sv_arr), 98)), (0.35 if _nonneg_sc else 1.0))
        ax_sc.set_ylim((-0.05 * s_lim if _nonneg_sc else -s_lim * 1.08), s_lim * 1.10)
        ax_sc.axis("off")
        ax_sc.text(-0.014 * nc, (0.48 * s_lim if _nonneg_sc else 0.0), str(score_label), ha="right", va="center", fontsize=6.6, color=INK, clip_on=False)

    onco_cmap = LinearSegmentedColormap.from_list(
        "onco_vivid", ["#2E6EA6", "#5FA1CC", "#A9D3EA", "#F8FAFC", "#F7B385", "#E87A5D", "#C83E37"]
    )
    rdbu_cmap = LinearSegmentedColormap.from_list(
        "rdbu_crisp", ["#2166AC", "#4393C3", "#92C5DE", "#D1E5F0", "#F8FAFC", "#FBC4C4", "#EC7C7C", "#D64045", "#B2182B"]
    )
    sunset_cmap = LinearSegmentedColormap.from_list(
        "sunset_cima", ["#FFFDF6", "#FDE49E", "#F8A259", "#EB5E55", "#B52B65"]
    )
    tv_cmap = LinearSegmentedColormap.from_list(
        "tv_cima", ["#F4FBF9", "#7AD6E8", "#3B99DF", "#5E60CE", "#6930C3"]
    )
    if cmap == "onco":
        hm_cmap = onco_cmap
    elif cmap in ("rdbu", "RdBu_r"):
        hm_cmap = rdbu_cmap
    elif cmap == "sunset":
        hm_cmap = sunset_cmap
    elif cmap == "teal_violet":
        hm_cmap = tv_cmap
    elif cmap == "corr":
        hm_cmap = CORR_CMAP
    elif cmap == "div":
        hm_cmap = DIV_CMAP
    else:
        hm_cmap = plt.get_cmap(cmap)
    mat = df.pivot(index="row", columns="col", values="value").reindex(index=rows, columns=cols).to_numpy(float)
    ax_hm = _add_ax_mm(fig, W, H, hm_x, hm_top, hm_w, hm_h)
    im = ax_hm.imshow(np.clip(np.nan_to_num(mat, nan=0.0), vmin, vmax), aspect="auto",
                      cmap=hm_cmap, vmin=vmin, vmax=vmax, interpolation="nearest", rasterized=(nc > 80))

    row_first = df.drop_duplicates("row").set_index("row")
    if has_mod:
        mods = [str(row_first.loc[r, "module"]) for r in rows]
        ax_md = _add_ax_mm(fig, W, H, hm_x - mod_mm - 0.3, hm_top, mod_mm - 0.3, hm_h)
        ax_md.set_xlim(0, 1); ax_md.set_ylim(nr - 0.5, -0.5); ax_md.axis("off")
        def_mpal = ["#7E57C2", "#D64550", "#1F9D8B", "#E08A2E", "#3B6FB6", "#58B59B", DARK_GRAY]
        uniq_m = list(dict.fromkeys(mods))
        for mi, mname in enumerate(uniq_m):
            idxs = [i for i, m in enumerate(mods) if m == mname]
            y0_m, y1_m = min(idxs) - 0.46, max(idxs) + 0.46
            mc = str(row_first.loc[rows[idxs[0]], "module_color"]) if ("module_color" in row_first.columns and pd.notna(row_first.loc[rows[idxs[0]], "module_color"])) else def_mpal[mi % len(def_mpal)]
            ax_md.add_patch(Rectangle((0.12, y0_m), 0.82, y1_m - y0_m, facecolor=mc, edgecolor="none"))
            if max(idxs) < nr - 1:
                ax_hm.axhline(max(idxs) + 0.5, color="white", lw=0.85, zorder=3.5)
                ax_hm.axhline(max(idxs) + 0.5, color=INK, lw=0.35, zorder=3.6)
            if not show_yticks and (y1_m - y0_m) >= 1.8:
                ax_md.text(-0.15, 0.5 * (y0_m + y1_m), mname, ha="right", va="center", fontsize=6.7, fontweight="bold", color=mc, clip_on=False)

    if cut_col_idx is not None:
        ax_hm.axvline(float(cut_col_idx) - 0.5, color="white", lw=1.15, ls="--", zorder=4)
        ax_hm.axvline(float(cut_col_idx) - 0.5, color=INK, lw=0.45, ls="--", zorder=4.1)

    ax_hm.set_xlim(-0.5, nc - 0.5); ax_hm.set_ylim(nr - 0.5, -0.5)
    if show_yticks:
        ax_hm.set_yticks(np.arange(nr))
        ax_hm.set_yticklabels([str(r) for r in rows], fontsize=6.6, color=INK)
        ax_hm.tick_params(axis="y", length=0, pad=(mod_mm * 2.835 + 2.8) if has_mod else 1.5)
    else:
        ax_hm.set_yticks([])

    if nc > 30:
        xt = [0, int(cut_col_idx) - 1 if cut_col_idx else nc // 2, nc - 1]
        ax_hm.set_xticks(xt)
        ax_hm.set_xticklabels([str(x + 1) for x in xt], fontsize=6.65, color=INK)
    else:
        ax_hm.set_xticks(np.arange(nc))
        ax_hm.set_xticklabels([str(c) for c in cols], rotation=90, ha="center", fontsize=6.55, color=INK)
    ax_hm.tick_params(axis="x", length=1.2, pad=1.0)
    if xlabel:
        ax_hm.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)
    for sp in ax_hm.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.50); sp.set_color(INK)

    if has_rbar:
        rb_df = df.dropna(subset=["row_bar"]).drop_duplicates("row")
        rb_rows = rb_df["row"].astype(str).tolist()
        rb_vals = rb_df["row_bar"].to_numpy(float)
        ax_rb = _add_ax_mm(fig, W, H, hm_x + hm_w + rgap_mm + (8.5 if len(rb_rows) != nr else 0.0), hm_top,
                           rbar_mm - (9.0 if len(rb_rows) != nr else 0.8), hm_h)
        _tidy(ax_rb)
        y_rb = np.arange(len(rb_rows), dtype=float)[::-1] if len(rb_rows) != nr else np.arange(nr, dtype=float)
        for yi, (_, rw_b) in zip(y_rb, rb_df.iterrows()):
            v_b = float(rw_b["row_bar"])
            cb_i = str(rw_b["row_bar_color"]) if ("row_bar_color" in rb_df.columns and pd.notna(rw_b["row_bar_color"])) else COL_SCP
            ax_rb.barh(yi, v_b, height=0.66, color=cb_i, edgecolor=cima.darker(cb_i, 0.25), lw=0.38)
        if len(rb_rows) != nr:
            ax_rb.set_yticks(y_rb)
            ax_rb.set_yticklabels(rb_rows, fontsize=6.6, color=INK)
            ax_rb.tick_params(axis="y", length=0, pad=1.2)
            ax_rb.set_ylim(-0.58, len(rb_rows) - 0.42)
        else:
            ax_rb.set_yticks([])
            ax_rb.set_ylim(nr - 0.5, -0.5)
        r_lim = row_bar_xlim or (0.0, max(float(rb_vals.max()) * 1.16, 1.0))
        ax_rb.set_xlim(*r_lim)
        is_div_rbar = (float(r_lim[0]) < 0.0) and (float(r_lim[1]) > 0.0)
        if is_div_rbar:
            ax_rb.spines["left"].set_visible(False)
            ax_rb.axvline(0.0, color=INK, lw=0.55, zorder=3.0)
        if row_bar_xticks is not None:
            ax_rb.set_xticks(row_bar_xticks)
            if is_div_rbar:
                lbls_rb = [_minus(f"{x:g}") if x < 0 else (f"+{x:g}" if x > 0 else "0") for x in row_bar_xticks]
            else:
                lbls_rb = [f"{x:g}" for x in row_bar_xticks]
            ax_rb.set_xticklabels(lbls_rb, fontsize=6.55)
        if row_bar_label:
            ax_rb.set_xlabel(row_bar_label, fontsize=6.8, labelpad=1.1, color=INK)

        if top_total >= 3.6:
            ax_cb = _add_ax_mm(fig, W, H, hm_x + hm_w + rgap_mm, btop + 0.9, rbar_mm - 1.4, 1.5)
            cb = fig.colorbar(im, cax=ax_cb, orientation="horizontal", ticks=[vmin, 0, vmax])
            cb.set_ticklabels([_minus(f"{vmin:g}"), "0", f"+{vmax:g}"])
            cb.outline.set_linewidth(0.38)
            cb.ax.tick_params(labelsize=6.55, length=1.0, pad=0.6)
            if show_module_legend and has_mod and top_total >= 15.0:
                ax_mlg = _add_ax_mm(fig, W, H, hm_x + hm_w + rgap_mm - 1.2, btop + 6.2, rbar_mm + 0.8, top_total - 6.6)
                ax_mlg.axis("off")
                m_handles = []
                for mi_l, mname_l in enumerate(list(dict.fromkeys([str(row_first.loc[r, "module"]) for r in rows]))):
                    r0_m = next(r for r in rows if str(row_first.loc[r, "module"]) == mname_l)
                    mc_l = str(row_first.loc[r0_m, "module_color"]) if ("module_color" in row_first.columns and pd.notna(row_first.loc[r0_m, "module_color"])) else "#D6453E"
                    m_handles.append(Patch(facecolor=mc_l, edgecolor="none", label=mname_l))
                ax_mlg.legend(handles=m_handles, loc="center left", ncol=1, frameon=False,
                              fontsize=6.5, handlelength=0.82, handletextpad=0.22, labelspacing=0.24)
    return ax_hm


# ==============================================================================
# Multi-arm paired violin-box-jitter summary
# ==============================================================================
def plot_box_summary(
    df: pd.DataFrame,
    ax=None,
    figsize=(5.0, 3.0),
    ylabel="Predicted score (z)",
    ylim=None,
    yticks=None,
    ref_y=0.0,
    ctrl_divider_at=None,
    p_badge=None,
    top_ylabel="AUROC",
    top_ylim=(0.42, 1.02),
    top_yticks=None,
    top_ref=0.50,
    box_scale=1.0,
    plain_p=False,
    top_gap_mm=None,
    legend_over_axes=False,
    **_ignored,
):
    """Plot multi-arm paired violin-box-jitter distributions with optional upper AUROC and mechanism track.

    Fixed columns: group, subgroup, value; optional color, group_cat, cat_color, top_val, top_lo, top_hi.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    groups = list(dict.fromkeys(df["group"]))
    subgroups = list(dict.fromkeys(df["subgroup"]))
    ng, ns = len(groups), len(subgroups)
    has_top = ("top_val" in df.columns) and df["top_val"].notna().any() and (bh >= 32.0)
    has_cat = ("cat_color" in df.columns) and df["cat_color"].notna().any()

    left_mm = 11.2
    right_mm = 1.4
    max_gch = max((len(str(g)) for g in groups), default=6)
    rot_x = (ng >= 7) or (max_gch >= 8)
    bot_mm = min(12.8, max(9.4, max_gch * 0.85 + 1.8)) if rot_x else 7.4
    pw = max(14.0, bw - left_mm - right_mm)

    g_first = df.drop_duplicates("group").set_index("group")
    if has_top:
        leg_h = 4.0
        rib_h = 1.6 if has_cat else 0.0
        top_h = max(11.4 if len(str(top_ylabel)) >= 9 else 7.2, (bh - leg_h - rib_h - bot_mm - 2.0) * (0.33 if len(str(top_ylabel)) >= 9 else 0.27))
        _tgap = float(top_gap_mm) if top_gap_mm is not None else (2.1 if len(str(top_ylabel)) >= 9 else 1.5)
        main_top = btop + leg_h + rib_h + top_h + _tgap
        main_h = max(10.0, bh - (main_top - btop) - bot_mm)

        if has_cat:
            ax_rib = _add_ax_mm(fig, W, H, bx + left_mm, btop + leg_h, pw, rib_h - 0.2)
            ax_rib.set_xlim(-0.55, ng - 0.45); ax_rib.set_ylim(0, 1); ax_rib.axis("off")
            for gi, g in enumerate(groups):
                cc = str(g_first.loc[g, "cat_color"]) if pd.notna(g_first.loc[g, "cat_color"]) else COL_SCP
                ax_rib.add_patch(Rectangle((gi - 0.46, 0.0), 0.92, 1.0, facecolor=cc, edgecolor="white", lw=0.4))

        ax_t = _add_ax_mm(fig, W, H, bx + left_mm, btop + leg_h + rib_h, pw, top_h)
        _tidy(ax_t)
        if top_ref is not None:
            ax_t.axhline(float(top_ref), color=G3, lw=0.55, ls="--", zorder=1)
        if ctrl_divider_at is not None:
            ax_t.axvline(float(ctrl_divider_at), color=DARK_GRAY, lw=0.60, ls="--", zorder=1.5)
        per_sg_top = bool((ns >= 2) and any(df[df["group"] == g].drop_duplicates("subgroup")["top_val"].nunique(dropna=True) > 1 for g in groups))
        w_box_t = min(0.88, 0.70 * float(box_scale)) / max(ns, 1)
        gap_box_t = 0.025 if float(box_scale) > 1.05 else 0.04
        for gi, g in enumerate(groups):
            if gi % 2 == 1:
                ax_t.axvspan(gi - 0.46, gi + 0.46, color=ZEBRA, zorder=0)
            if per_sg_top:
                for si, sg in enumerate(subgroups):
                    sub_t = df[(df["group"] == g) & (df["subgroup"] == sg)]
                    if len(sub_t) == 0 or not sub_t["top_val"].notna().any():
                        continue
                    tv_s = float(sub_t["top_val"].dropna().iloc[0])
                    xc_t = gi + (si - 0.5 * (ns - 1)) * (w_box_t + gap_box_t)
                    cc_s = str(sub_t["color"].dropna().iloc[0]) if ("color" in sub_t.columns and sub_t["color"].notna().any()) else COL_SCP
                    ax_t.plot([xc_t, xc_t], [float(top_ref if top_ref is not None else 0.0), tv_s], color=cc_s, lw=1.0, alpha=0.65, zorder=2.5)
                    ax_t.scatter([xc_t], [tv_s], s=18, facecolor=cc_s, edgecolor=cima.darker(cc_s, 0.28), linewidths=0.55, zorder=3.8)
            else:
                tv = float(g_first.loc[g, "top_val"]) if pd.notna(g_first.loc[g, "top_val"]) else np.nan
                if not np.isfinite(tv):
                    continue
                cc = str(g_first.loc[g, "cat_color"]) if (has_cat and pd.notna(g_first.loc[g, "cat_color"])) else COL_SCP
                if "top_lo" in g_first.columns and pd.notna(g_first.loc[g, "top_lo"]) and "top_hi" in g_first.columns and pd.notna(g_first.loc[g, "top_hi"]):
                    ax_t.plot([gi, gi], [float(g_first.loc[g, "top_lo"]), float(g_first.loc[g, "top_hi"])],
                              color=cima.darker(cc, 0.22), lw=0.85, zorder=2.8)
                ax_t.plot([gi, gi], [float(top_ref if top_ref is not None else 0.5), tv], color=cc, lw=1.05, alpha=0.55, zorder=2.5)
                ax_t.scatter([gi], [tv], s=22, facecolor=cc, edgecolor=cima.darker(cc, 0.28), linewidths=0.58, zorder=3.8)
        ax_t.set_xlim(-0.55, ng - 0.45)
        ax_t.set_ylim(*top_ylim)
        ty_list = list(top_yticks) if top_yticks is not None else ([0.0, 1.0] if top_ylim[0] <= 0.05 else [0.5, 0.8])
        ax_t.set_yticks(ty_list)
        ax_t.set_yticklabels([_minus(f"{y:g}") for y in ty_list], fontsize=6.6)
        ax_t.set_xticks([])
        ax_t.spines["bottom"].set_color(G3)
        ax_t.set_ylabel(top_ylabel, fontsize=6.8, labelpad=1.2, color=INK)
        p_in_main_bot = bool(p_badge and float(df["top_val"].dropna().max()) > 0.85 and (ylim is not None and float(ylim[0]) < -2.5))
        if p_badge and not p_in_main_bot:
            _p_badge(ax_t, 0.99, 0.92, p_badge, ha="right", va="top", plain=plain_p)
    else:
        has_any_lbl = ("label" in df.columns) and df["label"].notna().any() and (df["label"].astype(str).str.strip() != "").any()
        top_pad = 8.0 if has_any_lbl else 3.8
        main_top = btop + top_pad
        main_h = max(10.0, bh - top_pad - bot_mm)

    ax_b = _add_ax_mm(fig, W, H, bx + left_mm, main_top, pw, main_h)
    _tidy(ax_b)

    if ref_y is not None:
        ax_b.axhline(float(ref_y), color=G3, lw=0.52, ls=":", zorder=1)
    if ctrl_divider_at is not None:
        ax_b.axvline(float(ctrl_divider_at), color=DARK_GRAY, lw=0.60, ls="--", zorder=1.5)

    def_cols = [NS_GRAY, COL_SCP, COL_MRNA, COL_MS]
    sg_cols = {}
    for si, sg in enumerate(subgroups):
        ssub = df[df["subgroup"] == sg]
        if "color" in ssub.columns and ssub["color"].notna().any():
            sg_cols[sg] = str(ssub["color"].dropna().iloc[0])
        else:
            sg_cols[sg] = COL_SCP if ("+" in str(sg) or "pcr" in str(sg).lower() and "non" not in str(sg).lower() or "scp" in str(sg).lower()) else def_cols[si % len(def_cols)]

    rng = np.random.default_rng(42)
    w_box = min(0.88, 0.70 * float(box_scale)) / max(ns, 1)
    for gi, g in enumerate(groups):
        if gi % 2 == 1:
            ax_b.axvspan(gi - 0.46, gi + 0.46, color=ZEBRA, zorder=0)
        present_sgs = [sg_k for sg_k in subgroups if len(df[(df["group"] == g) & (df["subgroup"] == sg_k) & df["value"].notna()]) > 0]
        n_loc = len(present_sgs)
        for si, sg in enumerate(subgroups):
            sub = df[(df["group"] == g) & (df["subgroup"] == sg) & df["value"].notna()]
            vals = sub["value"].to_numpy(float)
            if len(vals) == 0:
                continue
            gap_box = 0.025 if float(box_scale) > 1.05 else 0.04
            if n_loc == ns:
                si_eff, w_cur = si, w_box
                xc = gi + (si_eff - 0.5 * (ns - 1)) * (w_cur + gap_box)
            else:
                si_eff = present_sgs.index(sg)
                w_cur = min(0.50, min(0.88, 0.70 * float(box_scale)) / max(n_loc, 1))
                xc = gi + (si_eff - 0.5 * (n_loc - 1)) * (w_cur + gap_box)
            col = str(sub["color"].dropna().iloc[0]) if ("color" in sub.columns and sub["color"].notna().any()) else sg_cols[sg]
            # Half-violin density halo
            if len(vals) >= 6 and float(np.std(vals)) > 1e-6:
                try:
                    ys_v = np.linspace(float(np.min(vals)), float(np.max(vals)), 48)
                    dv = gaussian_kde(vals, bw_method=0.45)(ys_v)
                    dv = dv / max(float(dv.max()), 1e-9) * (0.46 * w_cur)
                    sgn_v = -1.0 if (n_loc > 1 and si_eff == 0) else 1.0
                    ax_b.fill_betweenx(ys_v, xc, xc + sgn_v * dv, color=cima.soft(col, 0.52), alpha=0.65, lw=0, zorder=2.0)
                except Exception:
                    pass
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            iqr = q75 - q25
            w_lo = float(np.min(vals[vals >= q25 - 1.5 * iqr])) if len(vals) else q25
            w_hi = float(np.max(vals[vals <= q75 + 1.5 * iqr])) if len(vals) else q75
            ax_b.plot([xc, xc], [w_lo, q25], color=cima.darker(col, 0.28), lw=0.65, zorder=2.5)
            ax_b.plot([xc, xc], [q75, w_hi], color=cima.darker(col, 0.28), lw=0.65, zorder=2.5)
            rf = 0.44 if float(box_scale) > 1.05 else 0.40
            ax_b.add_patch(Rectangle((xc - rf * w_cur, q25), 2.0 * rf * w_cur, max(q75 - q25, 0.04),
                                     facecolor=cima.soft(col, 0.38), edgecolor=cima.darker(col, 0.28), lw=0.68, zorder=3))
            ax_b.plot([xc - rf * w_cur, xc + rf * w_cur], [med, med], color=STROKE_SLATE, lw=1.10, zorder=3.6)
            has_lbl_col = ("label" in sub.columns) and sub["label"].notna().any()
            if len(vals) <= 42 or has_lbl_col:
                jit = rng.uniform(-0.26 * w_cur, 0.26 * w_cur, size=len(vals))
                xs_pts = xc + jit
                ax_b.scatter(xs_pts, vals, s=5.2, facecolor=col, edgecolor="none", alpha=0.74, zorder=3.2, rasterized=(len(df) > 200))
                if has_lbl_col:
                    for pt_x, pt_y, (_, r_lbl) in zip(xs_pts, vals, sub.iterrows()):
                        lbl_s = str(r_lbl.get("label") or "").strip()
                        if not lbl_s or lbl_s.lower() == "nan":
                            continue
                        tx = float(r_lbl["tx"]) if ("tx" in r_lbl and pd.notna(r_lbl["tx"])) else pt_x
                        ty = float(r_lbl["ty"]) if ("ty" in r_lbl and pd.notna(r_lbl["ty"])) else pt_y
                        ha_s = str(r_lbl["ha"]) if ("ha" in r_lbl and pd.notna(r_lbl["ha"])) else "left"
                        ax_b.scatter([pt_x], [pt_y], s=18.0, facecolor=col, edgecolor=STROKE_SLATE, linewidths=0.65, zorder=4.8)
                        ax_b.annotate(
                            lbl_s, xy=(pt_x, pt_y), xytext=(tx, ty),
                            fontsize=6.7, color=INK, ha=ha_s, va="center",
                            arrowprops=dict(arrowstyle="-", color=STROKE_SLATE, lw=0.45, shrinkA=0, shrinkB=1.5),
                            zorder=5.2, clip_on=False,
                        )
            else:
                v_pts = rng.choice(vals, size=42, replace=False)
                jit = rng.uniform(-0.26 * w_cur, 0.26 * w_cur, size=len(v_pts))
                ax_b.scatter(xc + jit, v_pts, s=5.0, facecolor=col, edgecolor="none", alpha=0.72, zorder=3.2, rasterized=(len(df) > 200))

    ax_b.set_xlim(-0.55, ng - 0.45)
    if ylim is not None:
        ax_b.set_ylim(*ylim)
    if yticks is not None:
        ax_b.set_yticks(yticks)
        ax_b.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.7)
    ax_b.set_xticks(np.arange(ng))
    ax_b.set_xticklabels([str(g) for g in groups], rotation=90 if rot_x else 0,
                         ha="center", fontsize=6.65, color=INK)
    ax_b.tick_params(axis="x", length=1.2, pad=1.1)
    ax_b.set_ylabel(ylabel, fontsize=6.9, labelpad=1.2, color=INK)

    if has_top and p_in_main_bot:
        _p_badge(ax_b, 0.98, 0.04, p_badge, ha="right", va="bottom", plain=plain_p)
    if has_top:
        ax_lg = _add_ax_mm(fig, W, H, bx + 0.3, btop, max(12.0, bw - 0.6), 3.1)
        ax_lg.axis("off")
        if "tox" in str(subgroups[-1]).lower():
            handles = [
                Patch(facecolor=cima.soft("#94A3B8", 0.30), edgecolor="#64748B", lw=0.6, label=str(subgroups[0])),
                Patch(facecolor=cima.soft("#1F9D8B", 0.25), edgecolor="#146C60", lw=0.6, label=f"{subgroups[-1]} (by mechanism)"),
            ]
        else:
            handles = [
                Patch(facecolor=cima.soft(sg_cols[sg], 0.35), edgecolor=cima.darker(sg_cols[sg], 0.25), lw=0.6, label=str(sg))
                for sg in subgroups
            ]
        if "group_cat" in df.columns and has_cat:
            seen_c = []
            for _, crw in df.drop_duplicates("group_cat").iterrows():
                gcat = str(crw["group_cat"])
                if gcat and gcat not in seen_c and gcat.lower() != "control" and len(handles) < 6:
                    seen_c.append(gcat)
                    handles.append(Patch(facecolor=str(crw["cat_color"]), edgecolor="none", label=gcat))
        ax_lg.legend(handles=handles, loc="center left", ncol=len(handles), frameon=False,
                     fontsize=6.5, handlelength=0.80, handletextpad=0.18, columnspacing=0.42)
    else:
        handles = [Patch(facecolor=cima.soft(sg_cols[sg], 0.35), edgecolor=cima.darker(sg_cols[sg], 0.25), lw=0.6, label=str(sg)) for sg in subgroups]
        if plain_p:
            ax_b.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.04), ncol=len(handles),
                        frameon=False, fontsize=6.55, handlelength=0.85, handletextpad=0.22, columnspacing=0.50, borderaxespad=0.0)
            if p_badge:
                _p_badge(ax_b, 0.02, 0.97, p_badge, ha="left", va="top", plain=True)
        elif not p_badge and len(handles) >= 3:
            if legend_over_axes:
                ax_lg = _add_ax_mm(fig, W, H, bx + left_mm - 1.5, btop, max(12.0, pw + 2.5), 3.3)
                ax_lg.axis("off")
                ax_lg.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
                             fontsize=6.5, handlelength=0.80, handletextpad=0.18, columnspacing=0.40)
            else:
                ax_lg = _add_ax_mm(fig, W, H, bx + 0.2, btop, max(12.0, bw - 0.4), 3.3)
                ax_lg.axis("off")
                ax_lg.legend(handles=handles, loc="center left", ncol=len(handles), frameon=False,
                             fontsize=6.55, handlelength=0.82, handletextpad=0.20, columnspacing=0.45)
        else:
            ax_b.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=len(handles),
                        frameon=False, fontsize=6.65, handlelength=0.95, handletextpad=0.25, columnspacing=0.65)
            if p_badge:
                _p_badge(ax_b, 1.0, 1.03, p_badge, ha="right", va="bottom", plain=False)
    return ax_b


# ==============================================================================
# Multi-readout dot/bubble matrix
# ==============================================================================
def plot_bubble_matrix(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.6, 3.4),
    cmap="corr",
    vmin=None,
    vmax=None,
    size_label="Hit (%)",
    color_label="Score",
    row_bar_label=None,
    row_bar_xlim=None,
    divider_after_col=None,
    show_top_colorbar=False,
    show_dot_legend=False,
    show_group_legend=False,
    dot_size_text=None,
    dot_ring_text=None,
    cbar_fmt="{:.2f}",
    dot_scale=1.0,
    xtick_rot=90,
    show_yticks=True,
    **_ignored,
):
    """Plot multi-readout dot/bubble matrix with top group strip and external legends.

    Fixed columns: row, col, size_val, color_val; optional col_group, sig, row_bar.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    rows = list(dict.fromkeys(df["row"]))
    cols = list(dict.fromkeys(df["col"]))
    nr, nc = len(rows), len(cols)
    has_rbar = "row_bar" in df.columns and df["row_bar"].notna().any()
    has_cgrp = "col_group" in df.columns and df["col_group"].notna().any()

    max_rch = max((len(str(r)) for r in rows), default=7)
    max_cch = max((len(str(c)) for c in cols), default=6)
    left_mm = (min(bw * 0.43, max(14.5, max_rch * 1.12 + 1.8)) if show_yticks else 1.0)
    rbar_mm = 13.5 if has_rbar else 0.0
    leg_mm = 13.5 if (bw >= 56.0 and not has_rbar and not show_top_colorbar) else 1.2
    top_pad = (10.4 if (show_dot_legend or show_group_legend) else 8.8) if (show_top_colorbar and has_cgrp) else (6.8 if show_top_colorbar else (3.2 if has_cgrp else 1.4))
    _rot = float(xtick_rot) if xtick_rot is not None else 90.0
    bot_mm = 7.2 if abs(_rot) < 5.0 else (min(11.5, max(8.2, max_cch * 0.68 + 2.4)) if abs(_rot) <= 55.0 else min(15.5, max(10.0, max_cch * 0.95 + 2.2)))

    mat_w = max(14.0, bw - left_mm - rbar_mm - leg_mm - 1.5)
    mat_h = max(10.0, bh - top_pad - bot_mm)
    ax_m = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, mat_w, mat_h)

    cvals = df["color_val"].dropna().to_numpy(float)
    svals = df["size_val"].dropna().to_numpy(float)
    if vmin is None:
        vmin = float(np.nanmin(cvals)) if len(cvals) else 0.0
    if vmax is None:
        vmax = float(np.nanmax(cvals)) if len(cvals) else 1.0
    s_max = max(float(np.nanmax(svals)) if len(svals) else 1.0, 1e-6)
    sunset_cm = LinearSegmentedColormap.from_list("sunset_vivid", ["#FFF4CC", "#F9C769", "#F08257", "#D94A4A", "#A8285C"])
    tv_cm = LinearSegmentedColormap.from_list("tv_vivid", ["#E6F5F2", "#48BFE3", "#5E60CE", "#6930C3"])
    cm_obj = sunset_cm if cmap == "sunset" else (tv_cm if cmap == "teal_violet" else (CORR_CMAP if cmap == "corr" else (DIV_CMAP if cmap == "div" else plt.get_cmap(cmap))))
    norm_c = Normalize(vmin=vmin, vmax=vmax)

    for r_i in range(nr):
        if r_i % 2 == 1:
            ax_m.axhspan(r_i - 0.5, r_i + 0.5, color=ZEBRA, zorder=0)
    if divider_after_col is not None:
        ax_m.axvline(float(divider_after_col), color=DARK_GRAY, lw=0.60, ls="--", zorder=1.5)

    for _, rw in df.iterrows():
        ri = rows.index(rw["row"])
        cj = cols.index(rw["col"])
        raw_cv = rw["color_val"]
        raw_sv = rw["size_val"]
        if pd.isna(raw_cv) or pd.isna(raw_sv) or not np.isfinite(float(raw_cv)) or not np.isfinite(float(raw_sv)):
            ax_m.text(cj, ri, "—", ha="center", va="center", fontsize=6.5, color=G3, zorder=3.5)
            continue
        sv = max(float(raw_sv), 0.0)
        cv = float(raw_cv)
        is_sig = bool(float(rw["sig"]) > 0) if ("sig" in df.columns and pd.notna(rw.get("sig"))) else (sv >= 0.25 * s_max)
        area = (10.0 + 62.0 * (sv / s_max)) * float(dot_scale)
        ax_m.scatter([cj], [ri], s=area, facecolor=cm_obj(norm_c(cv)),
                     edgecolor=STROKE_SLATE if is_sig else G3, linewidths=0.65 if is_sig else 0.35, zorder=3.5)

    if has_cgrp:
        ax_st = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad - 2.0, mat_w, 1.5)
        col_first = df.drop_duplicates("col").set_index("col")
        g_names = [str(col_first.loc[c, "col_group"]) for c in cols]
        ug = list(dict.fromkeys(g_names))
        g_pal = ["#D6453E", "#6C5CE7", "#E08A2E", "#2B6CB0", "#1F9D8B"]
        for j, c in enumerate(cols):
            gi = ug.index(g_names[j])
            c_st = str(col_first.loc[c, "col_group_color"]) if ("col_group_color" in col_first.columns and pd.notna(col_first.loc[c, "col_group_color"])) else g_pal[gi % len(g_pal)]
            ax_st.add_patch(Rectangle((j - 0.5, 0.0), 1.0, 1.0, facecolor=c_st, edgecolor="white", lw=0.4))
        ax_st.set_xlim(-0.5, nc - 0.5); ax_st.set_ylim(0, 1); ax_st.axis("off")

    ax_m.set_xlim(-0.55, nc - 0.45)
    ax_m.set_ylim(nr - 0.45, -0.55)
    if show_yticks:
        ax_m.set_yticks(np.arange(nr))
        ax_m.set_yticklabels([str(r) for r in rows], fontsize=6.65, color=INK)
    else:
        ax_m.set_yticks([])
    ax_m.set_xticks(np.arange(nc))
    _xha = "center" if (abs(_rot) < 5.0 or abs(_rot) > 80.0) else "right"
    ax_m.set_xticklabels([str(c) for c in cols], rotation=_rot, ha=_xha, rotation_mode=("anchor" if _xha == "right" else "default"), fontsize=6.6, color=INK)
    ax_m.tick_params(length=0, pad=1.2)
    for sp in ax_m.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.45); sp.set_color(G3)

    if has_rbar:
        ax_rb = _add_ax_mm(fig, W, H, bx + left_mm + mat_w + 1.8, btop + top_pad, rbar_mm - 1.2, mat_h)
        _tidy(ax_rb)
        r_first = df.drop_duplicates("row").set_index("row")
        rb_v = np.array([float(r_first.loc[r, "row_bar"]) if pd.notna(r_first.loc[r, "row_bar"]) else np.nan for r in rows], dtype=float)
        rb_pal = ["#1F9D8B", "#6C5CE7", "#E08A2E", "#D6453E", "#3B6FB6", "#5B9A68", "#8E6BBE"]
        for r_idx, r_nm in enumerate(rows):
            if not np.isfinite(rb_v[r_idx]):
                continue
            rc_b = str(r_first.loc[r_nm, "row_bar_color"]) if ("row_bar_color" in r_first.columns and pd.notna(r_first.loc[r_nm, "row_bar_color"])) else rb_pal[r_idx % len(rb_pal)]
            ax_rb.barh(float(r_idx), rb_v[r_idx], height=0.64, color=rc_b, edgecolor=cima.darker(rc_b, 0.22), lw=0.4)
        ax_rb.set_ylim(nr - 0.45, -0.55)
        rb_fin = rb_v[np.isfinite(rb_v)]
        rb_hi = float(np.max(rb_fin)) * 1.18 if len(rb_fin) else 0.1
        ax_rb.set_xlim(*(row_bar_xlim or (0.0, max(rb_hi, 0.1))))
        ax_rb.set_yticks([])
        if row_bar_label:
            ax_rb.set_xlabel(row_bar_label, fontsize=6.75, labelpad=1.0, color=INK)
    if show_top_colorbar:
        cb_span = (mat_w + 1.8 + rbar_mm - 1.2) if has_rbar else mat_w
        cb_w = min(20.0, max(12.0, cb_span - 2.0))
        cb_x = (bx + bw - cb_w - 2.6) if (show_dot_legend or (show_group_legend and has_cgrp)) else (bx + left_mm + 0.5 * (cb_span - cb_w))
        if show_dot_legend:
            ax_dlg = _add_ax_mm(fig, W, H, bx + 0.5, btop + 0.05, max(18.0, cb_x - bx - 3.5), 5.6)
            ax_dlg.set_xlim(0, 1); ax_dlg.set_ylim(0, 1); ax_dlg.axis("off")
            ax_dlg.scatter([0.04, 0.11], [0.73, 0.73], s=[16.0, 44.0], facecolor="#CBD5E1", edgecolor=G3, linewidths=0.4)
            ax_dlg.text(0.17, 0.73, str(dot_size_text or "Size: % concordant"), ha="left", va="center", fontsize=6.5, color=INK)
            ax_dlg.scatter([0.075], [0.23], s=32.0, facecolor="#F5B7B1", edgecolor=STROKE_SLATE, linewidths=0.75)
            ax_dlg.text(0.17, 0.23, str(dot_ring_text or "Ring: FDR < 0.05"), ha="left", va="center", fontsize=6.5, color=INK)
        elif show_group_legend and has_cgrp:
            col_f_lg = df.drop_duplicates("col").set_index("col")
            g_nms_lg = [str(col_f_lg.loc[c, "col_group"]) for c in cols]
            ug_lg = list(dict.fromkeys(g_nms_lg))
            g_pal_lg = ["#D6453E", "#6C5CE7", "#E08A2E", "#2B6CB0", "#1F9D8B"]
            g_handles = []
            for gi_l, gn_l in enumerate(ug_lg):
                sub_gl = col_f_lg[col_f_lg["col_group"].astype(str) == gn_l]
                gc_l = str(sub_gl["col_group_color"].dropna().iloc[0]) if ("col_group_color" in sub_gl.columns and sub_gl["col_group_color"].notna().any()) else g_pal_lg[gi_l % len(g_pal_lg)]
                g_handles.append(Patch(facecolor=gc_l, edgecolor="none", label=gn_l))
            ax_glg = _add_ax_mm(fig, W, H, bx + 0.2, btop + 0.3, max(16.0, cb_x - bx - 3.2), 5.4)
            ax_glg.axis("off")
            ax_glg.legend(handles=g_handles, loc="center left", ncol=min(len(g_handles), 4) if (cb_x - bx) >= 52.0 else (min(len(g_handles), 2) if (cb_x - bx) >= 35.0 else 1),
                          frameon=False, fontsize=6.55, handlelength=0.82, handleheight=0.82, handletextpad=0.25, columnspacing=0.60)
        ax_cbt = _add_ax_mm(fig, W, H, cb_x - 3.0, btop - 0.1, cb_w + 6.0, 2.3)
        ax_cbt.axis("off")
        ax_cbt.text(0.5, 0.5, str(color_label), ha="center", va="center", fontsize=6.6, color=INK)
        ax_cb = _add_ax_mm(fig, W, H, cb_x, btop + 2.3, cb_w, 1.5)
        sm = plt.cm.ScalarMappable(cmap=cm_obj, norm=norm_c)
        mid_v = 0.5 * (vmin + vmax)
        cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal", ticks=[vmin, mid_v, vmax])
        cb.set_ticklabels([_minus(cbar_fmt.format(vmin)), _minus(cbar_fmt.format(mid_v)), _minus(cbar_fmt.format(vmax))])
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(labelsize=6.5, length=1.0, pad=0.5, colors=INK)
    if (not has_rbar) and (not show_top_colorbar) and leg_mm >= 11.0:
        lx = bx + left_mm + mat_w + 1.8
        sl_h = min(14.5, max(11.8, bh * 0.50))
        ax_sl = _add_ax_mm(fig, W, H, lx, btop + 0.8, leg_mm - 0.8, sl_h)
        ax_sl.set_xlim(0, 1); ax_sl.set_ylim(0.0, 4.1); ax_sl.axis("off")
        ax_sl.text(0.02, 3.75, size_label, ha="left", va="center", fontsize=6.6, color=INK)
        for idx_s, frac in enumerate((0.25, 0.60, 1.00)):
            yv = 2.62 - idx_s * 1.06
            ax_sl.scatter([0.18], [yv], s=9.0 + 38.0 * frac, facecolor="#E2E8F0", edgecolor=INK, linewidths=0.50)
            ax_sl.text(0.46, yv, f"{int(round(frac * s_max))}", ha="left", va="center", fontsize=6.55, color=INK)
        cb_top = min(btop + bh - 4.8, btop + sl_h + 4.4)
        ax_cb = _add_ax_mm(fig, W, H, lx + 0.3, cb_top, leg_mm - 2.4, 1.5)
        sm = plt.cm.ScalarMappable(cmap=cm_obj, norm=norm_c)
        cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal", ticks=[vmin, vmax])
        cb.set_ticklabels([_minus(f"{vmin:.2g}"), f"{vmax:.2g}"])
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(labelsize=6.55, length=1.0, pad=0.6)
        cb.ax.set_title(color_label, fontsize=6.6, pad=1.6, color=INK)
    return ax_m


# ==============================================================================
# Multi-stage cubic-Bezier alluvial flow
# ==============================================================================
def plot_alluvial(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.4, 3.2),
    left_header="Subtype",
    right_header="Recommended arm",
    footer_stat=None,
    **_ignored,
):
    """Plot multi-stage cubic-Bezier alluvial reallocation flow.

    Fixed columns: source, target, value; optional source_color, target_color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    srcs = list(dict.fromkeys(df["source"]))
    tgts = list(dict.fromkeys(df["target"]))
    tot = max(float(df["value"].sum()), 1e-6)

    top_pad = 3.8
    bot_mm = 4.2 if footer_stat else 1.5
    ax_a = _add_ax_mm(fig, W, H, bx + 0.5, btop + top_pad, bw - 1.0, max(12.0, bh - top_pad - bot_mm))
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.02, 1.03)
    ax_a.axis("off")

    def _layout_nodes(items, col_nm, gap):
        avail = 1.0 - gap * max(0, len(items) - 1)
        cur = 1.0
        out = {}
        for it in items:
            h = avail * (float(df.loc[df[col_nm] == it, "value"].sum()) / tot)
            out[it] = [cur - h, cur]
            cur -= (h + gap)
        return out

    s_box = _layout_nodes(srcs, "source", 0.024)
    t_box = _layout_nodes(tgts, "target", 0.018)
    s_cur = {k: v[1] for k, v in s_box.items()}
    t_cur = {k: v[1] for k, v in t_box.items()}

    pal_s = ["#5A9EE0", "#E8625C", "#F5A05A", "#A587D6", "#58B59B", "#6E7684"]
    pal_t = ["#E8625C", "#D95F59", "#F5A05A", "#58B59B", "#5A9EE0", "#A587D6", "#7B88C8", "#9E9E9E"]
    s_cols, t_cols = {}, {}
    for i, s in enumerate(srcs):
        sub = df[df["source"] == s]
        s_cols[s] = str(sub["source_color"].dropna().iloc[0]) if ("source_color" in sub.columns and sub["source_color"].notna().any()) else pal_s[i % len(pal_s)]
    for j, t in enumerate(tgts):
        sub = df[df["target"] == t]
        t_cols[t] = str(sub["target_color"].dropna().iloc[0]) if ("target_color" in sub.columns and sub["target_color"].notna().any()) else pal_t[j % len(pal_t)]

    x_s0, x_s1 = 0.25, 0.295
    x_t0, x_t1 = 0.695, 0.74

    for _, rw in df.iterrows():
        s, t, val = rw["source"], rw["target"], float(rw["value"])
        if val <= 0:
            continue
        hs = (s_box[s][1] - s_box[s][0]) * (val / max(float(df.loc[df["source"] == s, "value"].sum()), 1e-6))
        ht = (t_box[t][1] - t_box[t][0]) * (val / max(float(df.loc[df["target"] == t, "value"].sum()), 1e-6))
        ys_top, ys_bot = s_cur[s], s_cur[s] - hs
        yt_top, yt_bot = t_cur[t], t_cur[t] - ht
        s_cur[s] = ys_bot
        t_cur[t] = yt_bot
        xm = 0.5 * (x_s1 + x_t0)
        verts = [
            (x_s1, ys_top), (xm, ys_top), (xm, yt_top), (x_t0, yt_top),
            (x_t0, yt_bot), (xm, yt_bot), (xm, ys_bot), (x_s1, ys_bot), (x_s1, ys_top),
        ]
        codes = [
            MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
        ]
        ax_a.add_patch(PathPatch(MplPath(verts, codes), facecolor=t_cols[t], edgecolor="none", alpha=0.34, zorder=2))

    al_h_mm = max(12.0, bh - top_pad - bot_mm)
    min_dy = 2.65 / al_h_mm

    def _decollide(items, boxes):
        pts = [(it, 0.5 * (boxes[it][0] + boxes[it][1])) for it in items if (boxes[it][1] - boxes[it][0]) >= 0.015]
        ys = [p[1] for p in pts]
        for i in range(1, len(ys)):
            if ys[i - 1] - ys[i] < min_dy:
                ys[i] = ys[i - 1] - min_dy
        if ys and ys[-1] < -0.01:
            shift = -0.01 - ys[-1]
            ys = [y + shift for y in ys]
            for i in range(len(ys) - 2, -1, -1):
                if ys[i] - ys[i + 1] < min_dy:
                    ys[i] = ys[i + 1] + min_dy
        return dict(zip([p[0] for p in pts], ys))

    s_yl = _decollide(srcs, s_box)
    t_yl = _decollide(tgts, t_box)
    for s in srcs:
        yb, yt = s_box[s]
        ax_a.add_patch(Rectangle((x_s0, yb), x_s1 - x_s0, max(yt - yb, 0.008),
                                 facecolor=s_cols[s], edgecolor="none", zorder=3))
        if s in s_yl:
            ax_a.text(x_s0 - 0.018, s_yl[s], str(s), ha="right", va="center", fontsize=6.65, color=INK)

    for t in tgts:
        yb, yt = t_box[t]
        ax_a.add_patch(Rectangle((x_t0, yb), x_t1 - x_t0, max(yt - yb, 0.008),
                                 facecolor=t_cols[t], edgecolor="none", zorder=3))
        if t in t_yl:
            ax_a.text(x_t1 + 0.018, t_yl[t], str(t), ha="left", va="center", fontsize=6.65, color=INK)

    ax_a.text(0.5 * (x_s0 + x_s1), 1.03, left_header, ha="center", va="bottom", fontsize=6.75, fontweight="bold", color=INK, clip_on=False)
    ax_a.text(0.5 * (x_t0 + x_t1), 1.03, right_header, ha="center", va="bottom", fontsize=6.75, fontweight="bold", color=INK, clip_on=False)
    if footer_stat:
        ax_a.text(0.50, -0.04, _minus(str(footer_stat)), ha="center", va="top", fontsize=6.75, color=INK, clip_on=False)
    return ax_a


# ==============================================================================
# Four-quadrant scatter with hit-proportion bar
# ==============================================================================
def plot_quadrant_scatter(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.2, 3.2),
    xlabel="mRNA reversal Spearman ρ",
    ylabel="SCP2000 reversal ρ",
    xlim=(-0.36, 0.56),
    ylim=(-0.34, 0.71),
    xticks=(-0.2, 0.0, 0.2, 0.4),
    yticks=(-0.2, 0.0, 0.2, 0.4, 0.6),
    thresh_y=0.14,
    thresh_x=None,
    top_counts_text=None,
    p_badge=None,
    show_diag=True,
    plain_p=False,
    square=False,
    top_mode="bar",
    plain_labels=False,
    **_ignored,
):
    """Plot 4-quadrant scatter with top hit-proportion bar and leader-line callouts.

    Fixed columns: x, y, category; optional color, label, tx, ty, ha.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    left_mm = 11.2
    right_mm = 1.4
    cats = list(dict.fromkeys(df["category"]))
    c_counts = [(c, int((df["category"] == c).sum())) for c in cats]
    tot_n = max(sum(n for _, n in c_counts), 1)
    pw_est = max(14.0, bw - left_mm - right_mm)
    _any_narrow = (str(top_mode).lower() != "legend") and (
        bool(top_counts_text) or any((cnt / tot_n) * pw_est < 3.2 for _, cnt in c_counts)
    )
    _hide_top = (str(top_mode).lower() == "none")
    bar_h = 0.0 if _hide_top else (4.6 if _any_narrow else 3.2)
    top_pad = 1.4 if _hide_top else (1.2 + bar_h + 0.9)
    bot_mm = 7.4
    pw_raw = max(14.0, bw - left_mm - right_mm)
    ph_raw = max(12.0, bh - top_pad - bot_mm)
    if square:
        side_q = min(pw_raw, ph_raw)
        pw = ph = side_q
        qx_off = bx + left_mm + 0.5 * (pw_raw - side_q)
    else:
        pw, ph = pw_raw, ph_raw
        qx_off = bx + left_mm

    # Top horizontal summary proportion bar
    cat_pal_def = {"SCP2000 FDR < 0.05": COL_SCP, "FDR < 0.05": COL_SCP, "Both / mRNA": COL_MRNA,
                   "SCP2000 > mRNA": "#E5A5A2", "Negative": NEG_BLUE, "NS": "#CBD5E1", "Other": "#CBD5E1"}

    if _hide_top:
        pass
    elif str(top_mode).lower() == "legend":
        ax_tb = _add_ax_mm(fig, W, H, qx_off, btop + 0.6, pw, bar_h - 0.3)
        ax_tb.axis("off")
        lg_handles = []
        for cn, _ in c_counts:
            sub_c = df[df["category"] == cn]
            cc = str(sub_c["color"].dropna().iloc[0]) if ("color" in sub_c.columns and sub_c["color"].notna().any()) else cat_pal_def.get(str(cn), "#CBD5E1")
            lg_handles.append(Line2D([], [], ls="", marker="o", ms=3.8, mfc=cc, mec=cima.darker(cc, 0.22) if cc != "#CBD5E1" else "none", mew=0.35, label=str(cn)))
        ax_tb.legend(handles=lg_handles, loc="center left", bbox_to_anchor=(-0.08, 0.5),
                     ncol=len(lg_handles), frameon=False, fontsize=6.55, handletextpad=0.18, columnspacing=0.48)
    elif _any_narrow:
        ax_tb = _add_ax_mm(fig, W, H, qx_off, btop + 0.6, pw, bar_h - 0.3)
        ax_tb.axis("off")
        ax_tb.set_xlim(0, tot_n); ax_tb.set_ylim(0, 1)
        cur_x = 0.0
        for cn, cnt in c_counts:
            sub_c = df[df["category"] == cn]
            cc = str(sub_c["color"].dropna().iloc[0]) if ("color" in sub_c.columns and sub_c["color"].notna().any()) else cat_pal_def.get(str(cn), "#CBD5E1")
            ax_tb.add_patch(Rectangle((cur_x, 0.03), cnt, 0.36, facecolor=cc, edgecolor="white", lw=0.35))
            cur_x += cnt
        hdr_s = str(top_counts_text) if top_counts_text else " | ".join(f"{cn} ({cnt})" for cn, cnt in c_counts)
        ax_tb.text(tot_n, 0.74, hdr_s, ha="right", va="center", fontsize=6.5, color=INK, clip_on=False)
    else:
        ax_tb = _add_ax_mm(fig, W, H, qx_off, btop + 0.6, pw, bar_h - 0.3)
        ax_tb.axis("off")
        ax_tb.set_xlim(0, tot_n); ax_tb.set_ylim(0, 1)
        cur_x = 0.0
        for cn, cnt in c_counts:
            sub_c = df[df["category"] == cn]
            cc = str(sub_c["color"].dropna().iloc[0]) if ("color" in sub_c.columns and sub_c["color"].notna().any()) else cat_pal_def.get(str(cn), "#CBD5E1")
            ax_tb.add_patch(Rectangle((cur_x, 0.05), cnt, 0.90, facecolor=cc, edgecolor="white", lw=0.4))
            seg_mm = (cnt / tot_n) * pw
            full_lbl = f"{cn} ({cnt})"
            txt_bar = full_lbl if seg_mm >= len(full_lbl) * 0.88 else (f"{cnt}" if seg_mm >= 3.2 else "")
            if txt_bar:
                ax_tb.text(cur_x + 0.5 * cnt, 0.50, txt_bar, ha="center", va="center",
                           fontsize=6.5, fontweight="bold" if cc in (COL_SCP, "#D6453E") else "normal",
                           color="white" if cc in (COL_SCP, NEG_BLUE, "#1F9D8B", "#D6453E", "#3B6FB6", "#6C5CE7") else INK)
            cur_x += cnt

    ax_q = _add_ax_mm(fig, W, H, qx_off, btop + top_pad, pw, ph)
    ax_q.axhline(0.0, color=INK, lw=0.58, zorder=1.5)
    ax_q.axvline(0.0, color=INK, lw=0.58, zorder=1.5)
    if show_diag:
        lo_d, hi_d = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
        ax_q.plot([lo_d, hi_d], [lo_d, hi_d], color=G3, lw=0.55, ls="--", zorder=1.4)
    if thresh_y is not None:
        ax_q.axhline(float(thresh_y), color="#64748B", lw=0.52, ls=":", alpha=0.80, zorder=1.4)
    if thresh_x is not None:
        ax_q.axvline(float(thresh_x), color="#64748B", lw=0.52, ls=":", alpha=0.80, zorder=1.4)

    for cn, _ in reversed(c_counts):
        sub_c = df[df["category"] == cn]
        cc = str(sub_c["color"].dropna().iloc[0]) if ("color" in sub_c.columns and sub_c["color"].notna().any()) else cat_pal_def.get(str(cn), "#CBD5E1")
        is_fg = (cc != "#CBD5E1") and (str(cn).upper() not in ("NS", "OTHER"))
        ax_q.scatter(sub_c["x"].to_numpy(float), sub_c["y"].to_numpy(float),
                     s=14.0 if is_fg else 7.5, facecolor=cc,
                     edgecolor=cima.darker(cc, 0.25) if is_fg else "none",
                     linewidths=0.35 if is_fg else 0.0, alpha=0.86 if is_fg else 0.58,
                     zorder=3.6 if is_fg else 2.2, rasterized=(len(df) > 120))

    if "label" in df.columns and df["label"].notna().any():
        lsub = df[df["label"].notna() & (df["label"].astype(str).str.strip() != "")]
        for _, rw in lsub.iterrows():
            xk, yk = float(rw["x"]), float(rw["y"])
            tx = float(rw["tx"]) if ("tx" in rw and pd.notna(rw["tx"])) else xk
            ty = float(rw["ty"]) if ("ty" in rw and pd.notna(rw["ty"])) else yk
            ha = str(rw["ha"]) if ("ha" in rw and pd.notna(rw["ha"])) else "left"
            ax_q.scatter([xk], [yk], s=24.0, facecolors="none", edgecolors=STROKE_SLATE, linewidths=0.80, zorder=5)
            if plain_labels:
                import matplotlib.patheffects as _pe_q
                t_q = ax_q.annotate(
                    str(rw["label"]), xy=(xk, yk), xytext=(tx, ty),
                    fontsize=6.5, fontweight="bold", color=INK, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#64748B", shrinkA=1.2, shrinkB=2.2),
                    zorder=6,
                )
                t_q.set_path_effects([_pe_q.withStroke(linewidth=1.8, foreground="white")])
            else:
                ax_q.annotate(
                    str(rw["label"]), xy=(xk, yk), xytext=(tx, ty),
                    fontsize=6.6, color=INK, ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.25", facecolor="white", edgecolor="#CBD5E1", lw=0.45, alpha=0.94),
                    arrowprops=dict(arrowstyle="-", lw=0.55, color="#475569", shrinkA=0.8, shrinkB=2.0),
                    zorder=6,
                )

    ax_q.set_xlim(*xlim); ax_q.set_ylim(*ylim)
    ax_q.set_xticks(list(xticks))
    ax_q.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.65)
    ax_q.set_yticks(list(yticks))
    ax_q.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.65)
    ax_q.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)
    ax_q.set_ylabel(ylabel, fontsize=6.9, labelpad=1.1, color=INK)
    for sp in ax_q.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.50); sp.set_color(INK)
    ax_q.tick_params(length=1.4, width=0.45, pad=1.1)

    if p_badge:
        _p_badge(ax_q, 0.98, 0.06, p_badge, ha="right", va="bottom", plain=plain_p)
    return ax_q


# ==============================================================================
# Multi-facet continuous curves with shaded bands
# ==============================================================================
def plot_line_ci(
    df: pd.DataFrame,
    ax=None,
    figsize=(4.8, 2.8),
    xlabel="Threshold probability (%)",
    ylabel="Net benefit",
    xlim=None,
    ylim=None,
    yticks=None,
    xticks=None,
    x_categorical=False,
    ref_y=0.0,
    show_legend=True,
    strip_bg=True,
    **_ignored,
):
    """Plot multi-facet continuous curves with shaded confidence/gain ribbons.

    Fixed columns: facet, group, x, y; optional lo, hi, color, ls, facet_color.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    facets = list(dict.fromkeys(df["facet"]))
    groups = list(dict.fromkeys(df["group"]))
    nf = len(facets)

    left_mm = 11.2
    right_mm = 1.2
    leg_mm = 3.6 if show_legend else 0.4
    hdr_mm = 3.2 if (strip_bg or nf > 1) else 0.0
    top_pad = leg_mm + hdr_mm + 0.4
    bot_mm = 7.4
    gap_f = 2.2 if nf > 1 else 0.0
    fw = (max(16.0, bw - left_mm - right_mm) - gap_f * max(0, nf - 1)) / max(nf, 1)
    fh = max(10.0, bh - top_pad - bot_mm)

    f_pal = ["#FAD4D1", "#E2D9F3", "#FDE2C4", "#D3EEF0"]
    g_pal_def = [COL_SCP, COL_MRNA, DARK_GRAY, G3, COL_MS]
    g_styles = {}

    first_ax = None
    for fi, fac in enumerate(facets):
        fx = bx + left_mm + fi * (fw + gap_f)
        fsub = df[df["facet"] == fac]
        fc_hdr = str(fsub["facet_color"].dropna().iloc[0]) if ("facet_color" in fsub.columns and fsub["facet_color"].notna().any()) else f_pal[fi % len(f_pal)]

        if hdr_mm > 0:
            ax_h = _add_ax_mm(fig, W, H, fx, btop + leg_mm, fw, hdr_mm)
            if strip_bg:
                ax_h.add_patch(Rectangle((0, 0), 1, 1, facecolor=fc_hdr, edgecolor="none"))
            ax_h.text(0.5, 0.5, str(fac), ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
            ax_h.set_xlim(0, 1); ax_h.set_ylim(0, 1); ax_h.axis("off")

        ax_f = _add_ax_mm(fig, W, H, fx, btop + top_pad, fw, fh)
        if first_ax is None:
            first_ax = ax_f
        _tidy(ax_f)
        if ref_y is not None:
            ax_f.axhline(float(ref_y), color=G3, lw=0.52, ls="--", zorder=1)

        x_cats = list(dict.fromkeys(fsub["x"].astype(str))) if x_categorical else None
        for gi, gname in enumerate(groups):
            gsub = fsub[fsub["group"] == gname]
            if gsub.empty:
                continue
            col = str(gsub["color"].dropna().iloc[0]) if ("color" in gsub.columns and gsub["color"].notna().any()) else g_pal_def[gi % len(g_pal_def)]
            ls = str(gsub["ls"].dropna().iloc[0]) if ("ls" in gsub.columns and gsub["ls"].notna().any()) else "-"
            g_styles[gname] = (col, ls)
            xs_raw = np.array([x_cats.index(str(v)) for v in gsub["x"]], dtype=float) if x_categorical else gsub["x"].to_numpy(float)
            ord_x = np.argsort(xs_raw, kind="mergesort")
            xs = xs_raw[ord_x]
            ys = gsub["y"].to_numpy(float)[ord_x]
            if "lo" in gsub.columns and gsub["lo"].notna().any() and "hi" in gsub.columns and gsub["hi"].notna().any():
                ax_f.fill_between(xs, gsub["lo"].to_numpy(float)[ord_x], gsub["hi"].to_numpy(float)[ord_x],
                                  color=col, alpha=0.16, lw=0, zorder=1.8)
            ax_f.plot(xs, ys, color=col, lw=1.35 if gi == 0 else 0.95, ls=ls, zorder=3.5 - gi * 0.2)
            if x_categorical and len(xs) <= 10:
                ax_f.scatter(xs, ys, s=11 if gi == 0 else 8, facecolor=col, edgecolor="white", linewidths=0.3, zorder=4)

        if ylim is not None:
            ax_f.set_ylim(*ylim)
        if yticks is not None:
            ax_f.set_yticks(yticks)
            if fi == 0:
                ax_f.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.65)
        if fi > 0:
            ax_f.set_yticklabels([])

        if x_categorical and x_cats:
            step = 2 if len(x_cats) >= 6 and fw < 32.0 else 1
            t_idx = list(range(0, len(x_cats), step))
            ax_f.set_xticks(t_idx)
            ax_f.set_xticklabels([x_cats[i] for i in t_idx], fontsize=6.6)
            ax_f.set_xlim(-0.35, len(x_cats) - 0.65)
        elif xticks is not None:
            ax_f.set_xticks(xticks)
            ax_f.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.6)
        if xlim is not None and not x_categorical:
            ax_f.set_xlim(*xlim)
        if fi == nf // 2:
            ax_f.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)
        if fi == 0:
            ax_f.set_ylabel(ylabel, fontsize=6.9, labelpad=1.1, color=INK)

    if show_legend and g_styles:
        ax_lg = _add_ax_mm(fig, W, H, bx + left_mm, btop, max(16.0, bw - left_mm - right_mm), leg_mm - 0.2)
        ax_lg.axis("off")
        handles = [Line2D([], [], color=c, lw=1.35 if i == 0 else 1.0, ls=ls, label=str(g))
                   for i, (g, (c, ls)) in enumerate(g_styles.items())]
        _n5 = len(handles) >= 5
        ax_lg.legend(handles=handles, loc="center left", ncol=min(len(handles), 5), frameon=False,
                     fontsize=(6.5 if _n5 else 6.65), handlelength=(0.75 if _n5 else 1.15),
                     handletextpad=(0.15 if _n5 else 0.25), columnspacing=(0.30 if _n5 else 0.70), borderaxespad=0.0)
    return first_ax


# ==============================================================================
# Multi-curve empirical ROC / enrichment
# ==============================================================================
def plot_roc(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.4, 3.1),
    xlabel="1 − specificity (FPR)",
    ylabel="Sensitivity (TPR)",
    p_badge=None,
    subtitle=None,
    show_legend=True,
    legend_ncol=1,
    legend_frame=True,
    legend_fs=6.65,
    legend_above=False,
    **_ignored,
):
    """Plot multi-curve empirical ROC or enrichment curves.

    Fixed columns: method, fpr, tpr; optional color, ls.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    methods = list(dict.fromkeys(df["method"]))
    left_mm = 10.6
    right_mm = 1.4
    top_pad = (9.6 if subtitle else 6.4) if legend_above else (3.8 if subtitle else 1.4)
    bot_mm = 7.4
    pw = max(12.0, bw - left_mm - right_mm)
    ph = max(12.0, bh - top_pad - bot_mm)
    side_r = min(pw, ph)
    ax_rx = bx + left_mm + 0.5 * (pw - side_r)
    ax_ry = btop + top_pad + 0.5 * (ph - side_r)

    ax_r = _add_ax_mm(fig, W, H, ax_rx, ax_ry, side_r, side_r)
    ax_r._fs_square_kind = "roc"
    _tidy(ax_r)
    ax_r.plot([0.0, 1.0], [0.0, 1.0], color=G3, ls="--", lw=0.58, zorder=1.2)

    def_cols = [COL_SCP, COL_MS, COL_MRNA, NEG_BLUE, DARK_GRAY]
    handles = []
    for gi, m in enumerate(methods):
        sub = df[df["method"] == m].sort_values(["fpr", "tpr"])
        col = str(sub["color"].dropna().iloc[0]) if ("color" in sub.columns and sub["color"].notna().any()) else def_cols[gi % len(def_cols)]
        ls = str(sub["ls"].dropna().iloc[0]) if ("ls" in sub.columns and sub["ls"].notna().any()) else "-"
        xs = sub["fpr"].to_numpy(float)
        ys = sub["tpr"].to_numpy(float)
        if gi == 0:
            ax_r.fill_between(xs, xs, ys, where=(ys >= xs), color=col, alpha=0.13, lw=0, zorder=1.5)
        ax_r.plot(xs, ys, color=col, ls=ls, lw=1.38 if gi == 0 else 1.05, zorder=3.8 - gi * 0.2)
        handles.append(Line2D([], [], color=col, ls=ls, lw=1.35 if gi == 0 else 1.05, label=str(m)))

    ax_r.set_xlim(-0.02, 1.02)
    ax_r.set_ylim(-0.02, 1.04)
    ax_r.set_xticks([0.0, 0.5, 1.0])
    ax_r.set_xticklabels(["0", "0.5", "1.0"], fontsize=6.7)
    ax_r.set_yticks([0.0, 0.5, 1.0])
    ax_r.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.7)
    ax_r.set_xlabel(xlabel, fontsize=6.9, labelpad=1.1, color=INK)
    ax_r.set_ylabel(ylabel, fontsize=6.9, labelpad=1.1, color=INK)
    if subtitle and not legend_above:
        ax_r.set_title(str(subtitle), fontsize=6.8, pad=2.0, color=INK)
    if show_legend and handles and legend_above:
        ax_lg = _add_ax_mm(fig, W, H, bx + 0.5, btop + (3.2 if subtitle else 0.2), max(12.0, bw - 1.0), 5.6)
        ax_lg.axis("off")
        ax_lg.legend(handles=handles, loc="center", ncol=int(legend_ncol), frameon=False,
                     fontsize=float(legend_fs), handlelength=0.85, handletextpad=0.22, labelspacing=0.14, columnspacing=0.45)
        if subtitle:
            ax_st = _add_ax_mm(fig, W, H, bx + 0.5, btop, max(12.0, bw - 1.0), 3.0)
            ax_st.axis("off")
            ax_st.text(0.5, 0.5, str(subtitle), ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK)
    elif show_legend and handles:
        leg = ax_r.legend(handles=handles, loc="lower right", ncol=legend_ncol, frameon=bool(legend_frame),
                          fontsize=float(legend_fs), handlelength=0.95, handletextpad=0.22, labelspacing=0.18,
                          borderpad=0.20, facecolor="#FFFFFF", edgecolor="#CBD5E1")
        if legend_frame:
            leg.get_frame().set_linewidth(0.45)
            leg.get_frame().set_alpha(0.94)
    if p_badge:
        _p_badge(ax_r, 0.04, 0.96, p_badge, ha="left", va="top")
    return ax_r


# ==============================================================================
# Differential enrichment volcano
# ==============================================================================
def plot_volcano(
    df: pd.DataFrame,
    ax=None,
    figsize=(3.6, 3.2),
    xlabel="Spearman ρ",
    ylabel="−log10(P)",
    xlim=None,
    ylim=None,
    xticks=None,
    yticks=None,
    fc_cut=0.12,
    p_cut=2.0,
    p_badge=None,
    show_legend=True,
    **_ignored,
):
    """Plot differential enrichment volcano with boxed leader-line callouts.

    Fixed columns: logfc, neg_log10_p; optional group, color, label, tx, ty, ha.
    """
    fig, W, H, (bx, btop, bw, bh) = _box_mm(ax, figsize)
    has_grp = "group" in df.columns and df["group"].notna().any()
    groups = list(dict.fromkeys(df["group"])) if has_grp else []
    left_mm = 10.6
    right_mm = 1.4
    top_pad = 4.6 if (show_legend and len(groups) > 1) else 1.4
    bot_mm = 7.4
    pw = max(12.0, bw - left_mm - right_mm)
    ph = max(12.0, bh - top_pad - bot_mm)

    ax_v = _add_ax_mm(fig, W, H, bx + left_mm, btop + top_pad, pw, ph)
    _tidy(ax_v)
    ax_v.axvline(0.0, color=G3, ls="--", lw=0.55, zorder=1.2)
    if p_cut is not None and p_cut > 0:
        ax_v.axhline(float(p_cut), color=G3, ls=":", lw=0.50, zorder=1.1)

    xv = df["logfc"].to_numpy(float)
    yv = df["neg_log10_p"].to_numpy(float)
    if xlim is None:
        sp = max(float(xv.max() - xv.min()), 0.2)
        xlim = (float(xv.min() - 0.14 * sp), float(xv.max() + 0.18 * sp))
    if ylim is None:
        ylim = (-0.04 * max(float(yv.max()), 5.0), float(yv.max()) * 1.14)

    def_gcols = [COL_SCP, DARK_GRAY, NEG_BLUE, COL_MRNA]
    handles = []
    if has_grp:
        for gi, g in enumerate(groups):
            gsub = df[df["group"] == g]
            gc = str(gsub["color"].dropna().iloc[0]) if ("color" in gsub.columns and gsub["color"].notna().any()) else def_gcols[gi % len(def_gcols)]
            mk = "D" if gi == 1 else "o"
            ax_v.scatter(gsub["logfc"].to_numpy(float), gsub["neg_log10_p"].to_numpy(float),
                         s=17.0 if gi <= 1 else 9.0, marker=mk, facecolor=gc,
                         edgecolor=cima.darker(gc, 0.22), linewidths=0.36, alpha=0.88, zorder=3.2 + gi * 0.2)
            handles.append(Line2D([], [], ls="", marker=mk, ms=3.6, mfc=gc, mec=cima.darker(gc, 0.22), mew=0.38, label=str(g)))
    else:
        sig_r = (xv >= fc_cut) & (yv >= (p_cut or 0))
        sig_l = (xv <= -fc_cut) & (yv >= (p_cut or 0))
        bg = ~(sig_r | sig_l)
        ax_v.scatter(xv[bg], yv[bg], s=8.0, facecolor="#CBD5E1", edgecolor="none", alpha=0.65, zorder=2.0)
        ax_v.scatter(xv[sig_l], yv[sig_l], s=16.0, facecolor=NEG_BLUE, edgecolor=cima.darker(NEG_BLUE, 0.22), linewidths=0.35, zorder=3.2)
        ax_v.scatter(xv[sig_r], yv[sig_r], s=16.0, facecolor=COL_SCP, edgecolor=cima.darker(COL_SCP, 0.22), linewidths=0.35, zorder=3.4)

    if "label" in df.columns and df["label"].notna().any():
        lsub = df[df["label"].notna() & (df["label"].astype(str).str.strip() != "")]
        for _, rw in lsub.iterrows():
            xk, yk = float(rw["logfc"]), float(rw["neg_log10_p"])
            tx = float(rw["tx"]) if ("tx" in rw and pd.notna(rw["tx"])) else xk
            ty = float(rw["ty"]) if ("ty" in rw and pd.notna(rw["ty"])) else yk
            ha = str(rw["ha"]) if ("ha" in rw and pd.notna(rw["ha"])) else "left"
            ax_v.scatter([xk], [yk], s=25.0, facecolors="none", edgecolors=INK, linewidths=0.78, zorder=5.0)
            ax_v.annotate(
                str(rw["label"]), xy=(xk, yk), xytext=(tx, ty),
                fontsize=6.65, fontstyle="italic", color=INK, ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.25", facecolor="white", edgecolor="#CBD5E1", lw=0.45, alpha=0.95),
                arrowprops=dict(arrowstyle="-", lw=0.55, color="#475569", shrinkA=0.8, shrinkB=2.0),
                zorder=6.0,
            )

    ax_v.set_xlim(*xlim)
    ax_v.set_ylim(*ylim)
    if xticks is not None:
        ax_v.set_xticks(xticks)
        ax_v.set_xticklabels([_minus(f"{x:g}") for x in xticks], fontsize=6.7)
    if yticks is not None:
        ax_v.set_yticks(yticks)
        ax_v.set_yticklabels([_minus(f"{y:g}") for y in yticks], fontsize=6.7)
    ax_v.set_xlabel(_minus(xlabel), fontsize=6.9, labelpad=1.1, color=INK)
    ax_v.set_ylabel(_minus(ylabel), fontsize=6.9, labelpad=1.1, color=INK)
    if show_legend and len(handles) > 1:
        ax_lg = _add_ax_mm(fig, W, H, bx + left_mm, btop, pw, 3.4)
        ax_lg.axis("off")
        ax_lg.legend(handles=handles, loc="center left", ncol=len(handles), frameon=False,
                     fontsize=6.65, handletextpad=0.18, columnspacing=0.55)
    if p_badge:
        _p_badge(ax_v, 0.98, 0.96, p_badge, ha="right", va="top")
    return ax_v
