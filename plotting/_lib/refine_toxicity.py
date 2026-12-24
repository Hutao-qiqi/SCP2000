"""Three-Layer / Three-Visual-Center (B + E + K) Clinical & Experimental Pharmacology refinement for Fig5 A-L (39 axes, 174 x 225 mm).

- Layer 1 (Row 1, y=0.8..59.4 mm):
  A (0):       Airy whole-body 7-organ anatomical safety pharmacology roadmap image (borderless callouts + 3-icon flow strip).
  B1 (1..6):   Visual Center #1 — 83 drugs x 7 normal cell-organ axes (6 on-target diagonal blocks + dashed-separated 7th row
               Hepatocyte Liver ctrl), explicit legends for ALL 3 top strips (Family, SPL %, FAERS+), 13 representative drugs.
  B2a (7):     Clinical FDA label exposure-incidence curve (Q1->Q5 mean +- SEM across 468 drug-organ pairs).
  B2b (8):     Stepped 4-tier FDA clinical incidence boxplots (<10%, 10-25%, 26-45%, >45% -> Spec. Z).
- Layer 2 (Row 2, y=62.2..107.6 mm):
  C (9,10):    4,705 PDX mice 2D therapeutic window (lightened #DCE3EC alpha=0.14 size=2.6 background cloud + 2-level KDE contours).
  D1 (11):     Compact paired boxplots + 83 drug dots (FAERS- vs FAERS+ Gut Z: SCP2000 vs mRNA).
  D2 (12):     Compact paired boxplots + 31 PDX regimen dots (Safe vs Toxic Host Z: SCP2000 vs mRNA).
  E1a (13..17):Visual Center #2 (left) — Dual-scale symmetric Sunitinib vs Axitinib 4-kinase stack:
               Endothelium [0, 12.2] (ticks 0, 6, 12) & Marrow HSPC [0, 2.2] (ticks 0, 1, 2 highlighting prominent crimson RET block).
  E1b (18..22):Visual Center #2 (right) — Paired FDA clinical label incidence (%) bars (HTN vs Myelo. for Sunitinib vs Axitinib).
  E2 (23):     Wide vertical pharmacology bar-dot cardiotoxicity assay (Erl, Tra, Sun, cKO, Sor, Osi).
  F (24):      Uncluttered Phase III TKI + ICI vs monotherapy 3-organ regression curves (zero muddy CI overlap, filled Combo vs open Mono).
- Layer 3 (Row 3, y=110.8..155.6 mm & Row 4, y=159.0..223.8 mm):
  G (25):      Murine acute dosing + 7,891 blind-measured MS phosphosites calibration.
  H (26,27):   True uniform 32-drug negative-feedback rebound quadrant (Drug ⊣ Kinase ⊣ mRNA ↑).
  I (28,29):   Tightened mouse-to-human clinical biopsy MS bridge (liver, colon, kidney icons + *** significance, zero white cavern).
  J (30..34):  17-kinase x 36-timepoint chronological matrix (softer [-0.58, 0.58] saturation) with 5 left modules & 2x2 legend.
  K (35,36):   Visual Center #3 (Half-Page Hero, x=59.4..139.4 mm!) — Renal IRI Day 0-14 dual bifurcation curves with true across-mouse
               mean +- SEM ribbons + individual per-mouse biological replicate points + Day 3->14 pre-scar fate-divergence window.
  L (37,38):   Compact dual paired boxplots + 16 connecting trajectories across 8 reversal arms (**) and 8 fibrosis cohorts (*).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


GEMSTONE_DIV_CMAP = LinearSegmentedColormap.from_list(
    "gemstone_div",
    ["#1D4E89", "#6BAED6", "#F8FAFC", "#E05252", "#8B1E2D"],
    N=256,
)

FIG5_DATA_FALLBACK = Path("./external_data/experiments/figure_studio/figures/Fig5/data")


def _b(fig, ax, x: float, y: float, r: float, b: float):
    """Dynamic millimeter box placement respecting actual page size (174 x 225 mm)."""
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    ax.set_position([x / W, 1.0 - b / H, (r - x) / W, (b - y) / H])


def _resolve_tsv(table_root, filename: str) -> Path:
    if table_root:
        tr = Path(table_root)
        for cand in (tr / filename, tr / "data" / filename, tr.parent / "data" / filename):
            if cand.is_file():
                return cand
    return FIG5_DATA_FALLBACK / filename


def _add_hbar(fig, x_mm: float, y_mm: float, w_mm: float, h_mm: float, cmap, vmin: float, vmax: float,
              label: str, ticks: list[float], ticklabels: list[str]):
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    ax_t = fig.add_axes([(x_mm - 3.0) / W, (H - (y_mm - 1.95) - 1.85) / H, (w_mm + 6.0) / W, 1.85 / H])
    ax_t.axis("off")
    ax_t.text(0.5, 0.45, label, ha="center", va="center", fontsize=6.5, color="#334155")
    cax = fig.add_axes([x_mm / W, (H - y_mm - h_mm) / H, w_mm / W, h_mm / H])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_ticklabels(ticklabels)
    cb.outline.set_linewidth(0.38)
    cb.ax.tick_params(labelsize=6.5, length=1.0, pad=0.45, colors="#334155")


def _redraw_split_pills(ax_tb, left_lbl: str, left_col: str, right_lbl: str, right_col: str):
    ax_tb.clear()
    ax_tb.axis("off")
    ax_tb.set_xlim(0.0, 1.0)
    ax_tb.set_ylim(0.0, 1.0)
    ax_tb.add_patch(Rectangle((0.0, 0.06), 0.484, 0.88, facecolor=left_col, edgecolor="none"))
    ax_tb.add_patch(Rectangle((0.516, 0.06), 0.484, 0.88, facecolor=right_col, edgecolor="none"))
    ax_tb.text(0.242, 0.50, left_lbl, ha="center", va="center", fontsize=6.55, fontweight="bold", color="white")
    ax_tb.text(0.758, 0.50, right_lbl, ha="center", va="center", fontsize=6.55, fontweight="bold", color="white")


def _fit_group_regressions(ax_s, df_s: pd.DataFrame, ls_cycle=("-", "--", "-."), ci_alpha: float = 0.09, lw: float = 1.24):
    for ln in list(ax_s.lines):
        if ln.get_linestyle() == "--" and ln.get_linewidth() > 0.9:
            ln.remove()
    for col_obj in list(ax_s.collections):
        if isinstance(col_obj, PolyCollection):
            col_obj.remove()
    for g_idx, (_grp_nm, grp_df) in enumerate(df_s.groupby("group", sort=False)):
        xv = grp_df["x"].to_numpy(float)
        yv = grp_df["y"].to_numpy(float)
        gcol = str(grp_df["color"].iloc[0])
        if len(xv) >= 4:
            sl, ic = np.polyfit(xv, yv, 1)
            xg = np.linspace(float(xv.min()), float(xv.max()), 50)
            yg = sl * xg + ic
            if ci_alpha > 0.0:
                resid = yv - (sl * xv + ic)
                s_err = float(np.sqrt(np.sum(resid ** 2) / max(len(xv) - 2, 1)))
                x_mu = float(np.mean(xv))
                s_xx = max(float(np.sum((xv - x_mu) ** 2)), 1e-9)
                ci = 1.65 * s_err * np.sqrt(1.0 / len(xv) + ((xg - x_mu) ** 2) / s_xx)
                ax_s.fill_between(xg, yg - ci, yg + ci, color=gcol, alpha=ci_alpha, lw=0, zorder=1.8 + 0.05 * g_idx)
            ax_s.plot(xg, yg, color=gcol, lw=lw, ls=ls_cycle[g_idx % len(ls_cycle)], zorder=3.9 - 0.05 * g_idx)


def refine(fig, table_root):
    if os.environ.get("FS_FIG", "Fig5") != "Fig5":
        return
    a = list(fig.axes)
    if len(a) < 39:
        return

    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4

    # ==========================================================================
    # LAYER 1 (Row 1, y=0.8..59.4 mm): Panel A (0) + Panel B [Visual Center #1] (1..8)
    # ==========================================================================
    _b(fig, a[0], 0.8, 0.7, 45.3, 59.3)

    _b(fig, a[1], 51.8, 0.65, 112.5, 2.95)
    lg_b1 = a[1].get_legend()
    if lg_b1 is not None:
        txs_b1 = [t.get_text() for t in lg_b1.get_texts()]
        hds_b1 = lg_b1.legend_handles if hasattr(lg_b1, "legend_handles") else lg_b1.legendHandles
        a[1].legend(
            handles=hds_b1, labels=txs_b1, loc="center left", ncol=5, frameon=False,
            fontsize=6.5, handlelength=0.55, handletextpad=0.16, columnspacing=0.38, borderaxespad=0.0,
        )

    ax_slg = fig.add_axes([51.4 / W, 1.0 - 5.35 / H, 61.5 / W, 2.25 / H])
    ax_slg.axis("off")
    strip_hds = [
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#C85A53", mec="none", label="SPL ≥40%"),
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#D99B52", mec="none", label="20–39%"),
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#CBD5E1", mec="none", label="<20%"),
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#C85A53", mec="none", label="FAERS ≥2"),
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#2B6CB0", mec="none", label="1"),
        Line2D([], [], ls="", marker="s", ms=3.3, mfc="#CBD5E1", mec="none", label="0"),
    ]
    ax_slg.legend(
        handles=strip_hds, loc="center left", ncol=6, frameon=False,
        fontsize=6.5, handlelength=0.48, handletextpad=0.14, columnspacing=0.32, borderaxespad=0.0,
    )

    _add_hbar(fig, 115.6, 2.65, 13.4, 1.08, GEMSTONE_DIV_CMAP, -1.75, 1.75, "Spec. Z",
              [-1.75, 0.0, 1.75], ["−1.8", "0", "+1.8"])

    _b(fig, a[4], 74.4,  5.95, 129.6,  7.08)    # Family
    _b(fig, a[3], 74.4,  8.15, 129.6,  9.28)    # SPL %
    _b(fig, a[2], 74.4, 10.35, 129.6, 11.48)    # FAERS+
    _b(fig, a[6], 71.5, 13.55,  73.9, 42.65)
    _b(fig, a[5], 74.4, 13.55, 129.6, 42.65)

    for t_mb1 in list(a[6].texts):
        t_mb1.remove()

    if a[5].images:
        a[5].images[0].set_cmap(GEMSTONE_DIV_CMAP)
        a[5].images[0].set_clim(-1.75, 1.75)

    a[5].axhline(5.5, color="#1E293B", lw=0.80, ls="--", zorder=5.0)
    a[5].set_xticks([])
    a[5].set_xlabel("")
    p_b1 = _resolve_tsv(table_root, "B1_83drugs_7axes.tsv")
    if p_b1.is_file():
        df_b1 = pd.read_csv(p_b1, sep="\t")
        cols_83 = list(dict.fromkeys(df_b1["col"]))
        rows_7 = list(dict.fromkeys(df_b1["row"]))
        piv_b1 = df_b1.pivot(index="row", columns="col", values="value").reindex(index=rows_7[:6], columns=cols_83)
        pk_idx = np.argmax(piv_b1.to_numpy(float), axis=0)
        b_bounds = [i - 0.5 for i in range(1, len(pk_idx)) if pk_idx[i] != pk_idx[i - 1]]
        for xb in b_bounds:
            a[5].plot([xb, xb], [-0.5, 5.5], color="#1E293B", lw=0.62, zorder=4.6)
            for ax_tr in (a[4], a[3], a[2]):
                ax_tr.axvline(xb, color="white", lw=0.55, zorder=4.5)

        rep13 = [
            "Sunitinib", "Axitinib",
            "Erlotinib", "Gefitinib", "Osimertinib",
            "Afatinib", "Neratinib",
            "Palbociclib", "Abemaciclib",
            "Trametinib", "Dasatinib",
            "Dabrafenib", "Ruxolitinib",
        ]
        c_lookup = {str(c).lower(): idx for idx, c in enumerate(cols_83)}
        found_drugs = sorted([(c_lookup[d.lower()], d) for d in rep13 if d.lower() in c_lookup], key=lambda t: t[0])
        n_fd = len(found_drugs)
        slots = np.array([float(idx) for idx, _ in found_drugs], dtype=float)
        min_gap = 6.35
        for _ in range(80):
            for k in range(1, n_fd):
                if slots[k] - slots[k - 1] < min_gap:
                    mid = 0.5 * (slots[k] + slots[k - 1])
                    slots[k - 1] = mid - 0.5 * min_gap
                    slots[k] = mid + 0.5 * min_gap
            if slots[0] < -0.5:
                slots -= (slots[0] + 0.5)
            if slots[-1] > 82.5:
                slots -= (slots[-1] - 82.5)
        for (true_x, d_lbl), slot_x in zip(found_drugs, slots):
            a[5].plot([true_x, true_x, slot_x, slot_x], [6.50, 6.66, 6.94, 7.08],
                      color="#475569", lw=0.46, clip_on=False, zorder=5.0)
            a[5].text(slot_x, 7.16, d_lbl, rotation=90, ha="center", va="top",
                      fontsize=6.5, color="#1E293B", clip_on=False, zorder=5.5)

    # B2a (a[7]): Clinical FDA SPL Exposure-Incidence Curve
    _b(fig, a[7], 141.2, 3.5, 172.2, 23.4)
    a[7].set_xlim(-0.35, 4.35)
    a[7].set_yticks([12, 24, 36])
    a[7].set_yticklabels(["12", "24", "36"], fontsize=6.5)
    a[7].yaxis.labelpad = 0.9
    a[7].xaxis.labelpad = 0.7
    a[7].tick_params(axis="x", labelsize=6.5, pad=0.7)
    for col_b2a in a[7].collections:
        if isinstance(col_b2a, PolyCollection):
            col_b2a.set_alpha(0.18)
    lg_7 = a[7].get_legend()
    if lg_7 is not None:
        txs_7 = [t.get_text() for t in lg_7.get_texts()]
        hds_7 = lg_7.legend_handles if hasattr(lg_7, "legend_handles") else lg_7.legendHandles
        a[7].legend(
            handles=hds_7, labels=txs_7, loc="lower left", bbox_to_anchor=(-0.18, 1.03),
            ncol=2, frameon=False, fontsize=6.5, handlelength=0.72,
            handletextpad=0.12, columnspacing=0.28, borderaxespad=0.0,
        )

    # B2b (a[8]): Stepped 4-tier FDA clinical incidence boxplots
    _b(fig, a[8], 141.2, 33.4, 172.2, 54.0)
    lg_8 = a[8].get_legend()
    if lg_8 is not None:
        lg_8.remove()
    a[8].set_xticklabels(["<10", "10–25", "26–45", ">45"], rotation=0, fontsize=6.5)
    a[8].set_xlabel("FDA SPL tier (%)", fontsize=6.7, labelpad=0.9, color="#1E293B")
    a[8].yaxis.labelpad = 0.9
    a[8].tick_params(axis="x", pad=0.8)
    step_cols = [("#DBEAFE", "#3B82F6"), ("#BFDBFE", "#2563EB"), ("#93C5FD", "#1D4ED8"), ("#60A5FA", "#1E3A8A")]
    rect_boxes_8 = [p for p in a[8].patches if isinstance(p, Rectangle) and p.get_width() < 0.85 and p.get_height() > 0.03]
    rect_boxes_8.sort(key=lambda p: p.get_x())
    for idx_rb, rb in enumerate(rect_boxes_8[:4]):
        fc_s, ec_s = step_cols[idx_rb]
        rb.set_facecolor(fc_s)
        rb.set_edgecolor(ec_s)

    # ==========================================================================
    # LAYER 2 (Row 2, y=62.2..107.6 mm):
    #   C (9,10), D (11,12), E [Visual Center #2] (13..23), F (24)
    # ==========================================================================
    _b(fig, a[9], 3.8, 61.8, 35.8, 64.6)
    a[9].clear()
    a[9].axis("off")
    a[9].legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=3.1, mfc="#1F9D8B", mec="none", alpha=0.88, label="Effective & safe"),
            Line2D([], [], ls="", marker="o", ms=3.1, mfc="#C85A53", mec="none", alpha=0.88, label="Loss ≥10%"),
        ],
        loc="center left", ncol=2, frameon=False, fontsize=6.5,
        handlelength=0.55, handletextpad=0.14, columnspacing=0.30, borderaxespad=0.0,
    )
    _b(fig, a[10], 9.6, 67.2, 36.2, 100.8)
    a[10].yaxis.labelpad = 0.9
    a[10].xaxis.labelpad = 0.9
    for col_c in a[10].collections:
        if isinstance(col_c, PathCollection) and len(col_c.get_offsets()) > 5:
            fc = col_c.get_facecolor()
            if len(fc) > 0 and (float(np.max(fc[0][:3]) - np.min(fc[0][:3])) < 0.12):
                col_c.set_sizes([2.7])
                col_c.set_facecolor("#B8C4D2")
                col_c.set_edgecolor("none")
                col_c.set_alpha(0.30)
            else:
                col_c.set_sizes([6.8])
                col_c.set_edgecolor("none")
                col_c.set_alpha(0.66)

    p_c = _resolve_tsv(table_root, "C_pdx4705_therapeutic_window.tsv")
    if p_c.is_file():
        df_c = pd.read_csv(p_c, sep="\t")
        gx_c, gy_c = np.mgrid[-106.0:280.0:64j, -1.5:36.5:64j]
        pos_c = np.vstack([gx_c.ravel(), gy_c.ravel()])
        for cat_nm in ("Effective & safe", "Host loss ≥10%"):
            sub_c = df_c[df_c["category"] == cat_nm]
            if len(sub_c) >= 20:
                try:
                    zc = gaussian_kde(np.vstack([sub_c["x"].to_numpy(float), sub_c["y"].to_numpy(float)]), bw_method=0.40)(pos_c).reshape(gx_c.shape)
                    zm = float(zc.max())
                    if zm > 0:
                        a[10].contour(gx_c, gy_c, zc, levels=[0.34 * zm, 0.70 * zm],
                                      colors=["#0C5246" if "safe" in cat_nm else "#7F1D1D"], linewidths=0.82, alpha=0.93, zorder=4.4)
                except Exception:
                    pass

    # Panel D1 (a[11]) & D2 (a[12]): Compact blind-spot paired boxplots freeing ~18 mm for Panel E!
    _b(fig, a[11], 46.0, 66.2, 65.8, 78.4)
    a[11].yaxis.labelpad = 0.7
    a[11].tick_params(axis="x", pad=0.5, labelsize=6.5)
    a[11].set_xticklabels(["SCP2000", "mRNA"], rotation=0, fontsize=6.5)
    lg_11 = a[11].get_legend()
    if lg_11 is not None:
        hds_11 = [
            Patch(facecolor="#CBD5E1", edgecolor="#475569", lw=0.55, label="FAERS−"),
            Patch(facecolor="#F2B8B5", edgecolor="#991B1B", lw=0.55, label="FAERS+"),
        ]
        a[11].legend(handles=hds_11, loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=2,
                     frameon=False, fontsize=6.5, handlelength=0.62, handletextpad=0.14, columnspacing=0.28, borderaxespad=0.0)
    def _d_pair_star(tsv_name: str, pos_lbl: str, neg_lbl: str) -> str:
        from scipy import stats as _sp_stats_d
        p_d = _resolve_tsv(table_root, tsv_name)
        if not p_d.is_file():
            return ""
        df_d = pd.read_csv(p_d, sep="\t")
        if "star" in df_d.columns and df_d["star"].notna().any():
            return str(df_d["star"].dropna().iloc[0]).strip()
        if "p_val" in df_d.columns and df_d["p_val"].notna().any():
            pv = float(df_d["p_val"].dropna().iloc[0])
        elif {"group", "subgroup", "value"}.issubset(df_d.columns):
            sub_scp = df_d[df_d["group"] == "SCP2000"]
            v_pos = sub_scp.loc[sub_scp["subgroup"] == pos_lbl, "value"].dropna().to_numpy(float)
            v_neg = sub_scp.loc[sub_scp["subgroup"] == neg_lbl, "value"].dropna().to_numpy(float)
            if len(v_pos) < 2 or len(v_neg) < 2:
                return ""
            _, pv = _sp_stats_d.mannwhitneyu(v_pos, v_neg, alternative="two-sided")
        else:
            return ""
        if not np.isfinite(pv):
            return ""
        return "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))

    _st_d1 = _d_pair_star("D1_preclinical_83drugs_boxes.tsv", "FAERS+", "FAERS−")
    if _st_d1:
        a[11].plot([-0.18, -0.18, 0.18, 0.18], [2.16, 2.45, 2.45, 2.16], color="#8B1E2D", lw=0.55, zorder=5.0)
        a[11].text(0.0, 2.48, _st_d1, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#8B1E2D")

    _b(fig, a[12], 46.0, 89.2, 65.8, 101.4)
    a[12].yaxis.labelpad = 0.7
    a[12].tick_params(axis="x", pad=0.5, labelsize=6.5)
    a[12].set_xticklabels(["SCP2000", "mRNA"], rotation=0, fontsize=6.5)
    lg_12 = a[12].get_legend()
    if lg_12 is not None:
        hds_12 = [
            Patch(facecolor="#CBD5E1", edgecolor="#475569", lw=0.55, label="Safe"),
            Patch(facecolor="#F2B8B5", edgecolor="#991B1B", lw=0.55, label="Toxic"),
        ]
        a[12].legend(handles=hds_12, loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2,
                     frameon=False, fontsize=6.5, handlelength=0.62, handletextpad=0.14, columnspacing=0.34, borderaxespad=0.0)
    _st_d2 = _d_pair_star("D2_pdx31_host_boxes.tsv", "Toxic", "Safe")
    if _st_d2:
        a[12].plot([-0.18, -0.18, 0.18, 0.18], [2.42, 2.72, 2.72, 2.42], color="#8B1E2D", lw=0.55, zorder=5.0)
        a[12].text(0.0, 2.74, _st_d2, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#8B1E2D")

    # ==========================================================================
    # Panel E [Visual Center #2, x=68.4..133.2 mm, w=64.8 mm]:
    #   E1a (13..17): Endoth. [0, 12.2] + Marrow HSPC [0, 2.2] (explicit 0,1,2 ticks so RET 1.23 jumps off page!)
    #   E1b (18..22): Paired FDA clinical label incidence (%) across HTN & Myelo. (Sunitinib vs Axitinib)
    #   E2  (23):     Wide murine in vivo cardiomyocyte survival-kinase shift (Erl, Tra, Sun, cKO, Sor, Osi)
    # ==========================================================================
    for ax_hdr in (a[13], a[15], a[18], a[20]):
        for p_rect in list(ax_hdr.patches):
            p_rect.remove()
        for t_hdr in ax_hdr.texts:
            t_hdr.set_fontweight("bold")
            t_hdr.set_fontsize(6.5)

    # 3-stratum target legend above E1a: Row 1 [VEGFR, PDGFRB/KIT], Row 2 [+PDGFRA/FLT3/RET]
    _b(fig, a[17], 72.0, 60.0, 113.5, 64.8)
    lg_e1 = a[17].get_legend()
    if lg_e1 is not None:
        txs_e1 = [t.get_text() for t in lg_e1.get_texts()]
        hds_e1 = list(lg_e1.legend_handles if hasattr(lg_e1, "legend_handles") else lg_e1.legendHandles)
        if len(hds_e1) == 3:
            hds_e1 = [hds_e1[0], hds_e1[2], hds_e1[1]]
            txs_e1 = [txs_e1[0], txs_e1[2], txs_e1[1]]
        a[17].legend(
            handles=hds_e1, labels=txs_e1, loc="center left", ncol=2, frameon=False,
            fontsize=6.5, handlelength=0.50, handletextpad=0.14, columnspacing=0.26,
            labelspacing=0.10, borderaxespad=0.0,
        )

    _b(fig, a[13], 75.2, 65.5,  85.2, 67.3)
    _b(fig, a[14], 75.2, 67.6,  85.2, 81.8)
    _b(fig, a[15], 89.8, 65.5,  99.8, 67.3)
    _b(fig, a[16], 89.8, 67.6,  99.8, 81.8)

    a[14].set_ylim(0.0, 12.2)
    a[14].set_yticks([0, 6, 12])
    a[14].set_yticklabels(["0", "6", "12"], fontsize=6.5)
    a[14].yaxis.labelpad = 0.7

    a[16].set_ylim(0.0, 2.2)
    a[16].set_yticks([0, 1, 2])
    a[16].set_yticklabels(["0", "1", "2"], fontsize=6.5)
    a[16].spines["left"].set_visible(True)
    a[16].tick_params(axis="y", length=1.6, width=0.48, pad=1.0)
    a[14].tick_params(axis="x", pad=0.7, labelsize=6.5)
    a[16].tick_params(axis="x", pad=0.7, labelsize=6.5)

    # Subtle vertical divider between Mechanistic Kinase Load (left) & Clinical FDA SPL Incidence (right)
    ax_ediv = fig.add_axes([101.6 / W, 1.0 - 82.4 / H, 0.8 / W, 17.6 / H])
    ax_ediv.axis("off")
    ax_ediv.plot([0.5, 0.5], [0.0, 1.0], color="#CBD5E1", lw=0.55, ls=":")

    # 2-drug stacked legend above E1b (Sunitinib / Axitinib) aligned neatly on the right
    _b(fig, a[22], 116.5, 60.0, 133.4, 64.8)
    lg_e1b = a[22].get_legend()
    if lg_e1b is not None:
        txs_e1b = [t.get_text() for t in lg_e1b.get_texts()]
        hds_e1b = lg_e1b.legend_handles if hasattr(lg_e1b, "legend_handles") else lg_e1b.legendHandles
        a[22].legend(
            handles=hds_e1b, labels=txs_e1b, loc="center right", ncol=1, frameon=False,
            fontsize=6.5, handlelength=0.52, handletextpad=0.14, labelspacing=0.10, borderaxespad=0.0,
        )

    _b(fig, a[18], 110.2, 65.5, 120.2, 67.3)
    _b(fig, a[19], 110.2, 67.6, 120.2, 81.8)
    _b(fig, a[20], 122.2, 65.5, 132.2, 67.3)
    _b(fig, a[21], 122.2, 67.6, 132.2, 81.8)

    a[19].set_ylim(0.0, 88.0)
    a[19].set_yticks([0, 40, 80])
    a[19].set_yticklabels(["0", "40", "80"], fontsize=6.5)
    a[19].set_ylabel("SPL (%)", fontsize=6.8, labelpad=0.8, color="#1E293B")
    a[21].set_ylim(0.0, 88.0)
    a[21].set_yticks([])
    a[21].spines["left"].set_visible(False)
    a[19].tick_params(axis="x", pad=0.7, labelsize=6.5)
    a[21].tick_params(axis="x", pad=0.7, labelsize=6.5)

    # Panel E2 (a[23]): Wide murine in vivo cardiomyocyte survival-kinase collapse spanning full width of E1!
    _b(fig, a[23], 75.2, 88.4, 132.2, 100.8)
    a[23].axhline(0.0, color="#94A3B8", lw=0.55, ls="--", zorder=1.2)
    a[23].set_ylim(-0.52, 0.25)
    a[23].set_yticks([-0.4, 0.0, 0.2])
    a[23].set_yticklabels(["−0.4", "0", "0.2"], fontsize=6.5)
    a[23].yaxis.labelpad = 0.8
    a[23].set_xticklabels(["Erl", "Tra", "Sun", "cKO", "Sor", "Osi"], rotation=0, ha="center", fontsize=6.5)
    a[23].tick_params(axis="x", labelsize=6.5, pad=0.8)
    p_e2 = _resolve_tsv(table_root, "E2_mouse_cardiotox_strip.tsv")
    if p_e2.is_file():
        df_e2 = pd.read_csv(p_e2, sep="\t")
        if "record_type" in df_e2.columns:
            df_e2 = df_e2[df_e2["record_type"].astype(str) == "organ"].copy()
        grps_e2 = list(dict.fromkeys(df_e2["group"]))
        cols_e2 = ["#3D9970", "#94A3B8", "#C85A53", "#C85A53", "#C85A53", "#C85A53"]
        for gi_e, g_e in enumerate(grps_e2):
            _g_vals = df_e2.loc[df_e2["group"] == g_e, "value"].dropna()
            if len(_g_vals) == 0:
                continue
            mu_e = float(_g_vals.mean())
            c_e = cols_e2[gi_e % len(cols_e2)]
            y0_b = min(0.0, mu_e)
            h_b = abs(mu_e)
            a[23].add_patch(Rectangle((gi_e - 0.28, y0_b), 0.56, h_b, facecolor=c_e, alpha=0.34,
                                      edgecolor=c_e, lw=0.65, zorder=1.6))
        from scipy import stats as _sp_stats
        _ref_e2 = df_e2.loc[df_e2["group"].isin(grps_e2[:2]), "value"].dropna().to_numpy(float)
        for gi_e, g_e in enumerate(grps_e2):
            if gi_e < 2:
                continue
            _vals_e = df_e2.loc[df_e2["group"] == g_e, "value"].dropna().to_numpy(float)
            if len(_vals_e) >= 2 and len(_ref_e2) >= 2:
                _, _pv_e = _sp_stats.ttest_ind(_vals_e, _ref_e2, equal_var=True)
                _st_e = "***" if _pv_e < 0.001 else ("**" if _pv_e < 0.01 else ("*" if _pv_e < 0.05 else ""))
                if _st_e:
                    a[23].text(float(gi_e), 0.03, _st_e, ha="center", va="bottom",
                               fontsize=6.5, fontweight="bold", color="#8B1E2D", zorder=5.0)

    # Panel F (a[24]): Uncluttered Phase III TKI + ICI vs Monotherapy 3-Organ Curves (ZERO muddy CI shading!)
    _b(fig, a[24], 143.4, 67.6, 172.0, 100.8)
    a[24].yaxis.labelpad = 0.8
    a[24].xaxis.labelpad = 0.8
    a[24].plot([0.0, 0.0], [-2.0, 79.0], color="#94A3B8", lw=0.55, ls="--", zorder=1.2)
    lg_f = a[24].get_legend()
    if lg_f is not None:
        txs_f = [t.get_text() for t in lg_f.get_texts()]
        hds_f = lg_f.legend_handles if hasattr(lg_f, "legend_handles") else lg_f.legendHandles
        a[24].legend(
            handles=hds_f, labels=txs_f, loc="lower left", bbox_to_anchor=(-0.10, 1.04),
            ncol=3, frameon=False, fontsize=6.5, handlelength=0.55,
            handletextpad=0.10, columnspacing=0.26, borderaxespad=0.0,
        )
    p_f = _resolve_tsv(table_root, "F_tki_ici_phase3_curve.tsv")
    if p_f.is_file():
        df_f = pd.read_csv(p_f, sep="\t")
        # Crisp regression lines without overlapping muddy CI ribbons
        _fit_group_regressions(a[24], df_f, ls_cycle=("-", "-", "-"), ci_alpha=0.0, lw=1.28)
        for col_f in a[24].collections:
            if isinstance(col_f, PathCollection):
                col_f.set_sizes([18.0])
        mono_f = df_f[df_f["is_combo"] == 0]
        for _, rw_mf in mono_f.iterrows():
            a[24].scatter([float(rw_mf["x"])], [float(rw_mf["y"])], s=17.0, facecolor="white",
                          edgecolor=str(rw_mf["color"]), linewidths=1.05, zorder=4.6)

    # ==========================================================================
    # LAYER 3 — ROW 3 (y=110.8..155.6 mm): G (25), H (26,27), I (28,29)
    # ==========================================================================
    _b(fig, a[25], 11.4, 115.6, 54.0, 149.6)
    a[25].yaxis.labelpad = 1.0
    a[25].xaxis.labelpad = 0.9
    lg_g = a[25].get_legend()
    if lg_g is not None:
        txs_g = [t.get_text() for t in lg_g.get_texts()]
        hds_g = lg_g.legend_handles if hasattr(lg_g, "legend_handles") else lg_g.legendHandles
        a[25].legend(
            handles=hds_g, labels=txs_g, loc="lower left", bbox_to_anchor=(-0.13, 1.03),
            ncol=2, frameon=False, fontsize=6.5, handletextpad=0.12, columnspacing=0.26, borderaxespad=0.0,
        )
    p_g = _resolve_tsv(table_root, "G_mouse_7891sites_scatter.tsv")
    if p_g.is_file():
        df_g = pd.read_csv(p_g, sep="\t")
        _fit_group_regressions(a[25], df_g, ls_cycle=("-", "--"), ci_alpha=0.09, lw=1.22)

    # Panel H (26, 27): True uniform 32-drug feedback quadrant + Drug ⊣ Kinase ⊣ mRNA ↑ cue
    _b(fig, a[26], 67.8, 111.0, 114.2, 113.8)
    _redraw_split_pills(a[26], "Feedback (11)", "#C85A53", "Other drugs (21)", "#526880")
    _b(fig, a[27], 67.8, 115.6, 114.2, 149.6)
    a[27].yaxis.labelpad = 1.0
    a[27].xaxis.labelpad = 0.9
    t_loop = a[27].text(
        0.975, 0.80, "Drug ⊣ Kinase\n⊣ mRNA ↑", transform=a[27].transAxes,
        ha="right", va="top", fontsize=6.5, fontweight="bold", color="#8B1E2D",
        linespacing=1.05, zorder=9.0,
    )
    t_loop.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])

    # Panel I (28, 29): Tightened human clinical biopsy MS bridge (zero empty white cavern!)
    _b(fig, a[29], 123.4, 110.8, 172.4, 113.8)
    lg_i = a[29].get_legend()
    if lg_i is not None:
        txs_i = [t.get_text() for t in lg_i.get_texts()]
        hds_i = lg_i.legend_handles if hasattr(lg_i, "legend_handles") else lg_i.legendHandles
        a[29].legend(
            handles=hds_i, labels=txs_i, loc="center left", ncol=2, frameon=False,
            fontsize=6.5, handletextpad=0.16, columnspacing=0.45, borderaxespad=0.0,
        )
    _b(fig, a[28], 150.4, 116.2, 171.8, 149.6)
    a[28].xaxis.labelpad = 0.9
    try:
        import fig5_assets as r4a
        for ic_x_mm, ic_y_mm, ic_w, ic_h, ic_key in [
            (122.6, 122.71, 3.9, 3.5, "organ_liver_human"),
            (122.8, 133.38, 3.5, 3.5, "organ_colon"),
            (122.8, 144.06, 3.5, 3.5, "organ_kidney"),
        ]:
            r4a.draw_icon_mm(fig, ic_x_mm, H - ic_y_mm - 0.5 * ic_h, ic_w, ic_h, ic_key, W_MM=W, H_MM=H, zorder=6.0)
    except Exception:
        pass
    p_i = _resolve_tsv(table_root, "I_human_biopsy_bridge_forest.tsv")
    if p_i.is_file():
        df_i = pd.read_csv(p_i, sep="\t")
        items_i = list(dict.fromkeys(df_i["item"]))
        ys_i = np.arange(len(items_i), dtype=float)[::-1]
        for yi_v, itm_i in zip(ys_i, items_i):
            sub_i = df_i[df_i["item"] == itm_i]
            _scp_i = sub_i[sub_i["endpoint"] == "SCP2000 phospho"].iloc[0]
            hi_s = float(_scp_i["hi"])
            _pv_i = float(_scp_i["p_val"])
            _st_i = "***" if _pv_i < 1e-3 else "**" if _pv_i < 1e-2 else "*" if _pv_i < 0.05 else ""
            a[28].text(
                hi_s + 0.006, yi_v + 0.16, _st_i,
                ha="left", va="center", fontsize=6.5, fontweight="bold", color="#8B1E2D", zorder=6.0,
            )

    # ==========================================================================
    # LAYER 3 — ROW 4 (y=159.0..223.8 mm):
    #   J (30..34), K [Visual Center #3 — HALF-PAGE HERO!] (35,36), L (37,38)
    # ==========================================================================
    _b(fig, a[30], 5.2, 158.6, 37.8, 163.6)
    lg_j = a[30].get_legend()
    if lg_j is not None:
        txs_j = [t.get_text() for t in lg_j.get_texts()]
        hds_j = list(lg_j.legend_handles if hasattr(lg_j, "legend_handles") else lg_j.legendHandles)
        if len(hds_j) == 4 and len(txs_j) == 4:
            hds_j = [hds_j[0], hds_j[2], hds_j[1], hds_j[3]]
            txs_j = [txs_j[0], txs_j[2], txs_j[1], txs_j[3]]
        a[30].legend(
            handles=hds_j, labels=txs_j, loc="center left", ncol=2, frameon=False,
            fontsize=6.5, handlelength=0.52, handletextpad=0.16,
            columnspacing=0.72, labelspacing=0.16, borderaxespad=0.0,
        )
    _add_hbar(fig, 44.4, 160.5, 12.4, 1.10, GEMSTONE_DIV_CMAP, -0.58, 0.58, "Kinase ΔZ",
              [-0.5, 0.0, 0.5], ["−0.5", "0", "+0.5"])
    _b(fig, a[32], 30.6, 164.6, 56.8, 165.8)    # Organ track
    _b(fig, a[31], 30.6, 167.0, 56.8, 168.2)    # Outcome track
    for ax_trk in (a[32], a[31]):
        ax_trk.tick_params(axis="y", length=0, pad=1.2)
        ax_trk.yaxis.labelpad = 1.4

    p_j = _resolve_tsv(table_root, "J_17kinases_36timepoints.tsv")
    if p_j.is_file():
        kin_17 = list(dict.fromkeys(pd.read_csv(p_j, sep="\t")["row"]))
        a[33].set_yticks(np.arange(len(kin_17)))
        a[33].set_yticklabels(kin_17, fontsize=6.5, color="#1E293B")
        a[33].tick_params(axis="y", length=0, pad=1.0)
    a[34].clear()
    a[34].set_visible(False)
    _b(fig, a[33], 30.6, 169.8, 56.8, 207.8)

    if a[33].images:
        a[33].images[0].set_cmap(GEMSTONE_DIV_CMAP)
        a[33].images[0].set_clim(-0.58, 0.58)

    ax_jmod = fig.add_axes([1.2 / W, 1.0 - 207.8 / H, 15.8 / W, 38.0 / H])
    ax_jmod.set_xlim(0.0, 1.0)
    ax_jmod.set_ylim(16.5, -0.5)
    ax_jmod.axis("off")
    mod_specs_5 = [
        (-0.32,  4.32,  2.0, "Profibrotic",  "#C85A53"),
        ( 4.68,  7.32,  6.0, "Inflammatory", "#D99B52"),
        ( 7.68, 11.32,  9.5, "Survival",     "#2B6CB0"),
        (11.68, 14.32, 13.0, "Vascular",     "#3D9970"),
        (14.68, 16.32, 15.5, "Housekeeping", "#64748B"),
    ]
    for y0_m, y1_m, yc_m, lbl_m, col_m in mod_specs_5:
        ax_jmod.plot([0.98, 0.98], [y0_m, y1_m], color=col_m, lw=1.35, solid_capstyle="butt", clip_on=False)
        ax_jmod.text(0.93, yc_m, lbl_m, ha="right", va="center", fontsize=6.5,
                     fontweight="bold", color="#1E293B", clip_on=False)

    a[33].set_xticks([])
    a[33].set_xlabel("")
    for xb_f in (2.5, 5.5, 15.5, 23.5):
        a[33].axvline(xb_f, color="#1E293B", lw=0.60, zorder=4.5)
        a[31].axvline(xb_f, color="white", lw=0.50, zorder=4.5)
        a[32].axvline(xb_f, color="white", lw=0.50, zorder=4.5)
    a[33].axvline(29.5, color="#1E293B", lw=0.50, ls="--", zorder=4.5)

    j_stage_bars = [
        (-0.35,  5.30,  2.5, -1.6, "center", "Rep.|CKD\nD1–14", "#475569"),
        ( 5.70, 15.30, 10.5,  9.9, "center", "IRI\n2h–12m",     "#2B6CB0"),
        (15.70, 23.30, 19.5, 21.1, "center", "Isch.\n16–30m",   "#D99B52"),
        (23.70, 35.35, 29.5, 32.2, "center", "Lung\nD14–56",    "#7E63B8"),
    ]
    for x_b0, x_b1, tick_cx, lbl_x, ha_s, stg_txt, bar_col in j_stage_bars:
        a[33].plot([x_b0, x_b1], [16.82, 16.82], color=bar_col, lw=1.22, solid_capstyle="butt", clip_on=False, zorder=5.0)
        a[33].plot([tick_cx, tick_cx], [16.82, 17.38], color="#334155", lw=0.52, clip_on=False, zorder=5.0)
        a[33].text(lbl_x, 17.62, stg_txt, ha=ha_s, va="top", linespacing=1.02,
                   fontsize=6.5, color="#1E293B", clip_on=False, zorder=5.5)

    # ==========================================================================
    # Panel K [Visual Center #3 — HALF-PAGE HERO! x=59.4..139.4 mm, ~80 mm wide x 64.8 mm tall]:
    #   K-left (a[35], 32.4 mm wide):  Havcr1 & ECM RNA surge together & subside together by Day 14
    #   K-right (a[36], 32.4 mm wide): Profibrotic 5-kinase completely separates at Day 3 & widens at Day 14
    #   Overlay subtle per-mouse physical replicate dots from K_per_mouse_replicates.tsv!
    # ==========================================================================
    _b(fig, a[35], 65.2, 167.2, 95.8, 215.2)
    a[35].set_xlim(-0.36, 3.36)
    a[35].set_yticks([0, 3, 6, 9])
    a[35].set_yticklabels(["0", "3", "6", "9"], fontsize=6.6)
    a[35].yaxis.labelpad = 1.0
    for col_k1 in a[35].collections:
        if isinstance(col_k1, PolyCollection):
            col_k1.set_alpha(0.18)
    a[35].axvspan(2.0, 3.36, facecolor="#F3F6FA", edgecolor="none", zorder=0.05)
    a[35].axvline(2.0, color="#CBD5E1", lw=0.55, ls=":", zorder=0.4)
    lg_35 = a[35].get_legend()
    if lg_35 is not None:
        txs_35 = [t.get_text() for t in lg_35.get_texts()]
        hds_35 = lg_35.legend_handles if hasattr(lg_35, "legend_handles") else lg_35.legendHandles
        a[35].legend(
            handles=hds_35, labels=txs_35, loc="upper left", bbox_to_anchor=(0.015, 0.995),
            ncol=1, frameon=False, fontsize=6.5, handlelength=0.95,
            handletextpad=0.20, labelspacing=0.14, borderaxespad=0.05,
        )

    _b(fig, a[36], 105.0, 167.2, 135.6, 215.2)
    a[36].set_xlim(-0.36, 3.38)
    a[36].set_yticks([-0.3, 0.0, 0.3])
    a[36].set_yticklabels(["−0.3", "0", "0.3"], fontsize=6.6)
    a[36].yaxis.labelpad = 1.0
    for col_k2 in a[36].collections:
        if isinstance(col_k2, PolyCollection):
            col_k2.set_alpha(0.19)
    a[36].axvspan(2.0, 3.38, facecolor="#FDF1EF", edgecolor="none", zorder=0.05)
    a[36].axvline(2.0, color="#D8B4B0", lw=0.58, ls=":", zorder=0.4)
    a[36].annotate(
        "", xy=(3.22, 0.318), xytext=(3.22, 0.088),
        arrowprops=dict(arrowstyle="<->", color="#8B1E2D", lw=0.72, mutation_scale=6.8, shrinkA=0, shrinkB=0),
        zorder=4.5,
    )
    lg_36 = a[36].get_legend()
    if lg_36 is not None:
        txs_36 = [t.get_text() for t in lg_36.get_texts()]
        hds_36 = lg_36.legend_handles if hasattr(lg_36, "legend_handles") else lg_36.legendHandles
        a[36].legend(
            handles=hds_36, labels=txs_36, loc="upper left", bbox_to_anchor=(0.015, 0.995),
            ncol=1, frameon=False, fontsize=6.5, handlelength=0.95,
            handletextpad=0.20, labelspacing=0.14, borderaxespad=0.05,
        )

    # Overlay subtle genuine per-mouse replicate points on BOTH K-left and K-right!
    p_kmice = _resolve_tsv(table_root, "K_per_mouse_replicates.tsv")
    if p_kmice.is_file():
        df_km = pd.read_csv(p_kmice, sep="\t")
        t_idx_map = {"d0": 0.0, "d1": 1.0, "d3": 2.0, "d14": 3.0}
        # Shared sham d0 physical mice (is_unique_physical_mouse == 1 at d0)
        sham_m = df_km[(df_km["time_label"] == "d0") & (df_km["is_unique_physical_mouse"] == 1)]
        if len(sham_m):
            jit_0 = np.linspace(-0.08, 0.08, len(sham_m))
            a[35].scatter(jit_0, sham_m["ecm_5gene_log2fc"].to_numpy(float),
                          s=9.0, facecolor="#64748B", edgecolor="none", alpha=0.34, zorder=2.4)
            a[36].scatter(jit_0, sham_m["profibrotic_5kinase_delta"].to_numpy(float),
                          s=10.5, facecolor="#64748B", edgecolor="none", alpha=0.36, zorder=2.4)
        # Post-IRI physical mice per arm (d1, d3, d14)
        for arm_short, arm_col, arm_mk, x_off in [
            ("CKD",    "#C85A53", "o", -0.055),
            ("Repair", "#3D9970", "s", +0.055),
        ]:
            sub_am = df_km[(df_km["arm_short"] == arm_short) & (df_km["time_label"].isin(["d1", "d3", "d14"]))]
            for tl_k, grp_tl in sub_am.groupby("time_label", sort=False):
                xb_m = t_idx_map[str(tl_k)] + x_off
                xs_m = np.linspace(xb_m - 0.022, xb_m + 0.022, len(grp_tl))
                # K-left: ECM 5-gene (filled) + Havcr1 (open) per-mouse replicates
                a[35].scatter(xs_m, grp_tl["ecm_5gene_log2fc"].to_numpy(float),
                              s=10.5, marker=arm_mk, facecolor=arm_col, edgecolor="white", linewidths=0.30,
                              alpha=0.46, zorder=2.7)
                a[35].scatter(xs_m, grp_tl["havcr1_log2fc"].to_numpy(float),
                              s=9.5, marker=arm_mk, facecolor="white", edgecolor=arm_col, linewidths=0.55,
                              alpha=0.46, zorder=2.5)
                # K-right: Profibrotic 5-kinase per-mouse replicates
                a[36].scatter(xs_m, grp_tl["profibrotic_5kinase_delta"].to_numpy(float),
                              s=12.0, marker=arm_mk, facecolor=arm_col, edgecolor="white", linewidths=0.32,
                              alpha=0.52, zorder=2.8)

    # Panel L-left (37) & L-right (38): Compact dual paired boxplots + 16 connecting trajectories
    _b(fig, a[37], 143.8, 167.2, 156.6, 215.2)
    _b(fig, a[38], 159.6, 167.2, 172.4, 215.2)

    from scipy import stats as _sp_stats_l
    for ax_l, ttl_l, tsv_l, box_hi_fc, box_hi_ec in [
        (a[37], "Reversal (12)", "L1_drug_reversal_boxes.tsv", "#CCFBF1", "#0F766E"),
        (a[38], "Fibrosis (8)",  "L2_fibrosis341_boxes.tsv",   "#FCE7E4", "#991B1B"),
    ]:
        lg_l = ax_l.get_legend()
        if lg_l is not None:
            lg_l.remove()
        ax_l.set_title(ttl_l, fontsize=6.5, fontweight="bold", pad=3.0, color="#1E293B")
        ax_l.set_xlim(-0.48, 1.48)
        ax_l.set_ylim(0.22, 1.08)
        ax_l.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax_l.yaxis.labelpad = 1.0
        ax_l.tick_params(axis="x", labelsize=6.5, pad=0.9)
        if ax_l is a[37]:
            ax_l.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=6.5)
        if ax_l is a[38]:
            ax_l.set_yticklabels([])
            ax_l.tick_params(axis="y", length=0)

        rboxes = [p for p in ax_l.patches if isinstance(p, Rectangle) and p.get_width() < 0.85 and p.get_height() > 0.02]
        rboxes.sort(key=lambda p: p.get_x())
        if len(rboxes) >= 2:
            rboxes[0].set_facecolor("#E2E8F0")
            rboxes[0].set_edgecolor("#475569")
            rboxes[1].set_facecolor(box_hi_fc)
            rboxes[1].set_edgecolor(box_hi_ec)

        p_star = ""
        p_l = _resolve_tsv(table_root, tsv_l)
        if p_l.is_file():
            df_l = pd.read_csv(p_l, sep="\t")
            _y0_list, _y1_list = [], []
            for _pid, psub in df_l.groupby("pair_id", sort=False):
                if len(psub) == 2:
                    y0_p = float(psub[psub["group"] == "mRNA"]["value"].iloc[0])
                    y1_p = float(psub[psub["group"] == "SCP"]["value"].iloc[0])
                    _y0_list.append(y0_p)
                    _y1_list.append(y1_p)
                    ax_l.plot([0.08, 0.92], [y0_p, y1_p], color="#64748B", lw=0.52, ls="--", alpha=0.68, zorder=2.6)
            if "p_val" in df_l.columns and df_l["p_val"].notna().any():
                _pv_l = float(df_l["p_val"].dropna().iloc[0])
            elif len(_y0_list) >= 2:
                _, _pv_l = _sp_stats_l.wilcoxon(_y1_list, _y0_list)
            else:
                _pv_l = float("nan")
            if np.isfinite(_pv_l):
                p_star = "***" if _pv_l < 0.001 else ("**" if _pv_l < 0.01 else ("*" if _pv_l < 0.05 else "ns"))

        ax_l.plot([0.0, 0.0, 1.0, 1.0], [1.01, 1.035, 1.035, 1.01], color="#1E293B", lw=0.55, zorder=5.0)
        if p_star:
            ax_l.text(0.5, 1.038, p_star, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1E293B")

    for ax_all in fig.axes:
        for t_obj in list(ax_all.texts) + list(ax_all.get_xticklabels()) + list(ax_all.get_yticklabels()):
            if t_obj.get_fontsize() < 6.5:
                t_obj.set_fontsize(6.5)
        for sp_lbl in (ax_all.xaxis.label, ax_all.yaxis.label, ax_all.title):
            if sp_lbl.get_fontsize() < 6.5:
                sp_lbl.set_fontsize(6.5)
        lg_cur = ax_all.get_legend()
        if lg_cur is not None:
            for lt in lg_cur.get_texts():
                if lt.get_fontsize() < 6.5:
                    lt.set_fontsize(6.5)
