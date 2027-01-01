"""
Layout and panel refinement module for Figure 6 clinical trial evaluations. Rebuilds
millimeter-positioned axes from source tables, draws diverging effect and AUC heatmaps
with masked missing entries, standardizes spine styling and typography, and resolves
panel tables across local or configured archive paths. Enables reproducible presentation
of biomarker stratification, treatment response, and survival outcomes across clinical
cohorts.
"""
from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
import matplotlib.image as mpimg

INK = "#1E293B"
MUTED = "#475569"
LIGHT = "#CBD5E1"
RED = "#D11F43"
BLUE = "#2961C9"
SLATE = "#64748B"
GRAY = "#8595A8"
TEAL = "#0D9488"
AMBER = "#D97706"
POS_R = "#C94F50"
NEG_R = "#386AB0"
DARK = "#233449"

CMAP_DIV = LinearSegmentedColormap.from_list(
    "scp_div",
    ["#1D4E89", "#5B9BD5", "#F8FAFC", "#EA7B6C", "#B91C2E"],
    N=256,
)
CMAP_AUC = LinearSegmentedColormap.from_list(
    "scp_auc",
    [
        (0.0 / 6.0, "#6E9FD1"),
        (1.0 / 6.0, "#B7D1EA"),
        (2.0 / 6.0, "#FAFAFA"),
        (3.0 / 6.0, "#F9DCD4"),
        (4.0 / 6.0, "#F2B3A6"),
        (5.0 / 6.0, "#E68383"),
        (6.0 / 6.0, "#D96066"),
    ],
    N=256,
)
CMAP_AUC.set_bad(color="#E5E7EB")


def _add_ax(fig, x, y, w, h, W=174.0, H=225.0):
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])


def _clean_ax(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        if s in keep:
            ax.spines[s].set_color("#334155")
            ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK, width=0.55, length=2.2, labelsize=6.5, pad=1.5)


def _panel_letter(fig, letter, x, y, W=174.0, H=225.0):
    fig.text(
        x / W, 1.0 - y / H, letter,
        fontsize=9.8, fontweight="bold", color=INK,
        ha="left", va="top", family="sans-serif",
    )


def _resolve_fig6_tsv(data_dir: Path, filename: str, panel_let: str = "") -> Path | None:
    """Resolve a Fig6 table from data_dir, repo Fig6/data, or configured Source Data roots."""
    local = data_dir / filename
    if local.is_file():
        return local
    repo_local = Path(__file__).resolve().parents[1] / "Fig6" / "data" / filename
    if repo_local.is_file():
        return repo_local
    try:
        import fs_tokens as fs
        reg_p = fs._resolve_registered_data_file(
            filename,
            fs._resolve_panels_tsv(),
            figure="Fig6",
            data_filename=filename,
            panel_id=Path(filename).stem,
        )
        if reg_p.is_file():
            return reg_p
    except Exception:
        pass
    import os
    cand_names = [filename, f"Fig6_{filename}"]
    if panel_let:
        cand_names.insert(0, f"Fig6_{panel_let}_{filename}")
    for env_key in ("SCP2000_SOURCE_DATA_ROOT", "FS_PANELS_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT"):
        raw_v = os.path.expandvars(os.environ.get(env_key, "").strip())
        if not raw_v:
            continue
        rt = Path(raw_v).expanduser().resolve()
        for sub in (rt / "curated_panels", rt / "Fig6" / "data", rt / "figures" / "Fig6" / "data", rt):
            if not sub.is_dir():
                continue
            for nm in cand_names:
                cand = sub / nm
                if cand.is_file():
                    return cand
    return None


def refine(fig, data_dir):
    W, H = 174.0, 225.0
    data_dir = Path(data_dir)

    for ax in list(fig.axes):
        fig.delaxes(ax)
    for t in list(fig.texts):
        t.remove()

    # ==========================================================================
    # ROW 1 (y = 1.0 .. 47.5 mm): A [1.5..66.5] + B [69.5..172.5] (Left: candidate comparison; Right: 8-row heatmap)
    # ==========================================================================
    ax_a = _add_ax(fig, 1.5, 1.0, 65.0, 36.2)
    ax_a.axis("off")
    _panel_letter(fig, "A", 1.5, 1.0)
    _fig6a_art = data_dir / "Fig6A_pr74_art_only.png"
    if not _fig6a_art.is_file():
        _fig6a_art = Path(__file__).resolve().parents[1] / "Fig6" / "data" / "Fig6A_pr74_art_only.png"
    if _fig6a_art.is_file():
        ax_a.imshow(mpimg.imread(_fig6a_art), interpolation="lanczos", aspect="equal")
    elif (data_dir / "Fig6_A_schematic_slot.png").is_file():
        # The archive image already contains both pathway labels and the formula.
        ax_a.set_position([1.5 / W, 1 - 47.5 / H, 65.0 / W, 46.5 / H])
        ax_a.imshow(mpimg.imread(data_dir / "Fig6_A_schematic_slot.png"), interpolation="lanczos")
    if _fig6a_art.is_file():
        # Unified formula typography at bottom of 6A
        fig.text(34.0 / W, 1.0 - 38.6 / H, "SCP2000", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#334155")
        fig.text(18.5 / W, 1.0 - 42.1 / H, "Immune signaling", ha="center", va="center", fontsize=6.5, fontweight="bold", color=RED)
        fig.text(50.5 / W, 1.0 - 42.1 / H, "Angiogenic signaling", ha="center", va="center", fontsize=6.5, fontweight="bold", color=TEAL)
        fig.text(18.5 / W, 1.0 - 45.4 / H, "Mean(LCK, IRAK1, RIPK2)", ha="center", va="center", fontsize=6.5, color=RED)
        fig.text(37.2 / W, 1.0 - 45.4 / H, "−", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
        fig.text(50.5 / W, 1.0 - 45.4 / H, "Mean(KDR, FLT1)", ha="center", va="center", fontsize=6.5, color=TEAL)

        # Panel B [69.5 .. 172.5]: Left ~38% candidate kinase comparison + Right ~62% streamlined 8-row patient heatmap
    _panel_letter(fig, "B", 69.5, 1.0)
    _p_bc = _resolve_fig6_tsv(data_dir, "B_kinase_components.tsv", panel_let="B")
    ax_bc = _add_ax(fig, 83.2, 6.4, 24.5, 34.4)
    if _p_bc is not None:
        df_bc = pd.read_csv(_p_bc, sep="\t")
        _clean_ax(ax_bc, keep=("left", "bottom"))
        ax_bc.axvline(0.0, color=MUTED, lw=0.7, ls="--", zorder=1)
        y_bc = [0.0, 0.9, 1.8, 3.0, 3.9, 5.25]
        ax_bc.axhline(2.4, color=LIGHT, lw=0.5, ls=":")
        ax_bc.axhline(4.55, color=LIGHT, lw=0.55)
        for idx, rw in df_bc.iterrows():
            if idx >= len(y_bc):
                break
            yp = y_bc[idx]
            est, lo, hi = float(rw["log2_hr"]), float(rw["lo"]), float(rw["hi"])
            col = str(rw["color"])
            if int(rw["is_diamond"]) == 1:
                verts = [(lo, yp), (est, yp - 0.25), (hi, yp), (est, yp + 0.25)]
                ax_bc.add_patch(Polygon(verts, facecolor=col, edgecolor=col, lw=0.6, zorder=4))
            else:
                ax_bc.plot([lo, hi], [yp, yp], color=col, lw=1.15, zorder=3)
                ax_bc.scatter([est], [yp], s=18, facecolor=col, edgecolor="white", linewidths=0.4, zorder=5)
        n_bc = min(len(df_bc), len(y_bc))
        ax_bc.set_yticks(y_bc[:n_bc])
        bc_lbls = ["Combined" if str(x) == "Five-kinase score" else str(x) for x in df_bc["label"].iloc[:n_bc]]
        ax_bc.set_yticklabels(bc_lbls, fontsize=6.5, color=INK)
        if n_bc > 0:
            ax_bc.get_yticklabels()[-1].set_fontweight("bold")
        ax_bc.tick_params(axis="y", length=0, pad=2.0)
        ax_bc.set_ylim(5.85, -0.60)
        ax_bc.set_xlim(-1.25, 1.15)
        ax_bc.set_xticks([-1, 0, 1])
        ax_bc.set_xticklabels(["−1", "0", "1"])
        ax_bc.set_xlabel("Interaction log₂(HR)", fontsize=6.5, color=INK, labelpad=1.2)
        fig.text(83.5 / W, 1.0 - 4.4 / H, "← Comb.", ha="left", va="center", fontsize=6.5, color=RED)
        fig.text(107.5 / W, 1.0 - 4.4 / H, "Sun. →", ha="right", va="center", fontsize=6.5, color=TEAL)
    else:
        fig.delaxes(ax_bc)

    df_b = pd.read_csv(data_dir / "B_javelin_726_heatmap.tsv", sep="\t")
    n_pt = df_b["col_idx"].nunique()
    bx0, bx1 = (123.5 if _p_bc is not None else 86.5), 172.0
    bw = bx1 - bx0
    meta = data_dir / "B_javelin_726_meta.tsv"
    if not meta.is_file() or _p_bc is None:
        warnings.warn(
            "Rendering the available Figure 6B measurements. Set SCP2000_FIGURE_AUX "
            "for the original score and treatment tracks and component estimates.",
            UserWarning, stacklevel=2,
        )
    med_x = None
    if meta.is_file():
        df_bm = pd.read_csv(meta, sep="\t").sort_values("col_idx")
        if not np.array_equal(df_bm["col_idx"], np.sort(df_b["col_idx"].unique())):
            raise ValueError("Figure 6B metadata must align with the heatmap columns.")
        med_x = int(df_bm["n_oof_hi"].iloc[0])
        ax_bleg = _add_ax(fig, 113.0, 0.9, 44.0, 3.4)
        ax_bleg.axis("off")
        leg_items = [(RED, "Combination"), (BLUE, "Sunitinib")]
        ax_bleg.legend(
            [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for c, _ in leg_items],
            [l for _, l in leg_items],
            loc="center left", ncol=2, frameon=False,
            fontsize=6.5, handlelength=0.8, handleheight=0.8,
            columnspacing=0.9, handletextpad=0.3, bbox_to_anchor=(0, 0.5),
        )

    ax_cb = _add_ax(fig, 158.0, 1.5, 13.8, 1.4)
    norm_b = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)
    cb = mpl.colorbar.ColorbarBase(ax_cb, cmap=CMAP_DIV, norm=norm_b, orientation="horizontal")
    cb.set_ticks([-2, 0, 2])
    cb.set_ticklabels(["−2", "0", "2"])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=0.8, colors=INK)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor("#475569")

    if med_x is not None:
        # Taller Five-kinase score track for clear continuous gradient + Treatment track
        ax_sc = _add_ax(fig, bx0, 5.4, bw, 4.2)
        xs = np.arange(n_pt)
        sc = df_bm["score_5k"].to_numpy(float)
        ax_sc.fill_between(xs, 0, np.maximum(sc, 0), color=RED, alpha=0.85, linewidth=0)
        ax_sc.fill_between(xs, 0, np.minimum(sc, 0), color=TEAL, alpha=0.85, linewidth=0)
        ax_sc.axhline(0, color="#94A3B8", lw=0.4, ls=":")
        ax_sc.axvline(med_x, color=INK, lw=0.6, ls="--")
        ax_sc.set_xlim(0, n_pt - 1)
        ax_sc.set_ylim(min(sc.min(), -2.2), max(sc.max(), 2.2))
        ax_sc.axis("off")
        fig.text((bx0 - 2.2) / W, 1.0 - 7.5 / H, "Combined", ha="right", va="center", fontsize=6.5, color=INK, linespacing=0.95)

        ax_tr = _add_ax(fig, bx0, 10.3, bw, 1.7)
        tr_rgb = np.zeros((1, n_pt, 3))
        c_red_rgb = mpl.colors.to_rgb(RED)
        c_blu_rgb = mpl.colors.to_rgb(BLUE)
        for i, a in enumerate(df_bm["arm_ind"].to_numpy(int)):
            tr_rgb[0, i] = c_red_rgb if a == 1 else c_blu_rgb
        ax_tr.imshow(tr_rgb, aspect="auto", interpolation="nearest")
        ax_tr.axvline(med_x, color="white", lw=0.6, ls="--")
        ax_tr.axis("off")
        fig.text((bx0 - 2.2) / W, 1.0 - 11.15 / H, "Treatment", ha="right", va="center", fontsize=6.5, color=INK)

    mod_groups = [
        ("Immune",   RED,   ["LCK", "IRAK1", "RIPK2"]),
        ("Vascular", TEAL,  ["KDR", "FLT1"]),
        ("RNA",      SLATE, ["Teff RNA", "Angio RNA", "Motzer-26"]),
    ]
    piv_b = df_b.pivot(index="row", columns="col_idx", values="value")
    y_cur = 13.0 if med_x is not None else 6.4
    row_h = 3.10 if med_x is not None else 3.9
    mod_gap = 1.45
    for m_idx, (m_nm, m_col, r_list) in enumerate(mod_groups):
        mh = row_h * len(r_list)
        ax_m = _add_ax(fig, bx0, y_cur, bw, mh)
        mat = piv_b.loc[r_list].to_numpy(float)
        ax_m.imshow(mat, aspect="auto", cmap=CMAP_DIV, norm=norm_b, interpolation="nearest")
        if med_x is not None:
            ax_m.axvline(med_x, color=INK, lw=0.6, ls="--")
        ax_m.set_yticks(np.arange(len(r_list)))
        ax_m.set_yticklabels(r_list, fontsize=6.5, color=INK)
        ax_m.tick_params(axis="y", length=0, pad=4.2)
        ax_m.set_xticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.45)
            sp.set_edgecolor("#475569")
        ax_bar = _add_ax(fig, bx0 - 1.4, y_cur, 0.85, mh)
        ax_bar.add_patch(Rectangle((0, 0), 1, 1, facecolor=m_col, edgecolor="none"))
        ax_bar.set_xlim(0, 1)
        ax_bar.set_ylim(0, 1)
        ax_bar.axis("off")
        if m_idx == len(mod_groups) - 1:
            ticks = [0, n_pt - 1] if med_x is None else [0, med_x - 1, n_pt - 1]
            ax_m.set_xticks(ticks, [str(t + 1) for t in ticks], fontsize=6.5, color=INK)
            ax_m.tick_params(axis="x", length=2.0, pad=1.2)
            ax_m.set_xlabel(f"JAVELIN Renal 101 (n = {n_pt})", fontsize=6.5, color=INK, labelpad=1.0)
        y_cur += mh + mod_gap

    # ROW 2 (y = 50.5 .. 98.5 mm): C [1.5..65.0] + D [69.0..107.0] + E [111.5..172.5]
    # ==========================================================================
    _panel_letter(fig, "C", 1.5, 50.2)
    df_c = pd.read_csv(data_dir / "C_2rct_km_matrix.tsv", sep="\t")

    ax_cleg = _add_ax(fig, 10.5, 49.8, 54.0, 3.6)
    ax_cleg.axis("off")
    c_handles = [
        Line2D([0], [0], color=RED, lw=1.4, ls="-", label="Combination"),
        Line2D([0], [0], color=BLUE, lw=1.4, ls="--", label="Sunitinib"),
    ]
    ax_cleg.legend(handles=c_handles, loc="center", ncol=2, frameon=False, fontsize=6.5, columnspacing=1.5, handlelength=1.6)

    # Matrix 2x2 KM layout: column headers (High score / Low score) + row headers (JAVELIN / IMmotion150)
    km_w, km_h = 23.4, 15.2
    km_xs = [12.8, 39.2]
    km_ys = [57.2, 77.6]
    col_hdrs = ["High score", "Low score"]
    trial_meta = [
        ("JAVELIN Renal 101", "JAVELIN",     18.0, [0, 6, 12, 18]),
        ("IMmotion150",       "IMmotion150", 24.0, [0, 12, 24]),
    ]
    for j, ch in enumerate(col_hdrs):
        fig.text((km_xs[j] + km_w / 2.0) / W, 1.0 - 55.2 / H, ch, ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
    for i, (_, t_short, _, _) in enumerate(trial_meta):
        fig.text(3.2 / W, 1.0 - (km_ys[i] + km_h / 2.0) / H, t_short, ha="center", va="center", rotation=90, fontsize=6.5, fontweight="bold", color=INK)
    fig.text(6.6 / W, 1.0 - 75.0 / H, "PFS probability", ha="center", va="center", rotation=90, fontsize=6.5, color=INK)

    for i, (t_key, t_short, tmax, xticks) in enumerate(trial_meta):
        for j, st_key in enumerate(col_hdrs):
            ax = _add_ax(fig, km_xs[j], km_ys[i], km_w, km_h)
            ax._fs_square_kind = "km"
            _clean_ax(ax)
            sub = df_c[(df_c["trial"] == t_key) & (df_c["stratum"] == st_key)]
            for g_nm, ls in [("Combination", "-"), ("Sunitinib", "--")]:
                g = sub[(sub["group"] == g_nm) & (sub["is_cens"] == 0)].sort_values("time")
                gc = sub[(sub["group"] == g_nm) & (sub["is_cens"] == 1)]
                col = RED if g_nm == "Combination" else BLUE
                ax.step(g["time"], g["surv"], where="post", color=col, lw=1.25, ls=ls)
                ax.fill_between(g["time"], g["surv_ci_lo"], g["surv_ci_hi"], step="post", color=col, alpha=0.13, linewidth=0)
                if len(gc):
                    ax.scatter(gc["time"], gc["surv"], marker="|", s=10, color=col, linewidths=0.55, zorder=4)
            ax.set_xlim(0, tmax)
            ax.set_ylim(0, 1.04)
            ax.set_xticks(xticks)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
            if i == 1:
                ax.set_xlabel("Months", fontsize=6.5, color=INK, labelpad=1.2)
            n_st = int(sub["n_stratum"].iloc[0])
            hr_v = float(sub["cohort_cox_hr"].dropna().iloc[0])
            p_s = str(sub["cohort_logrank_p_str"].dropna().iloc[0])
            if i == 0 and j == 0:
                ax.text(0.96, 0.95, f"n = {n_st}\nHR {hr_v:.2f}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.12)
                ax.text(0.05, 0.05, f"P = {p_s}", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=6.5, color=INK)
            elif i == 1 and j == 0:
                ax.text(0.96, 0.95, f"n = {n_st}\nHR {hr_v:.2f}\nP = {p_s}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.12)
            else:
                ax.text(0.05, 0.05, f"n = {n_st}\nHR {hr_v:.2f}\nP = {p_s}", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=6.5, color=INK, linespacing=1.12)

    # Panel D [69.3 .. 111.1]: IMmotion150 RECIST 4-category stacked bar shifted right for balanced C-D-E spacing
    _panel_letter(fig, "D", 69.3, 50.2)
    df_d = pd.read_csv(data_dir / "D_immotion_recist.tsv", sep="\t")
    fig.text(74.3 / W, 1.0 - 50.8 / H, "IMmotion150", ha="left", va="top", fontsize=6.8, fontweight="bold", color=INK)

    d_mac = [("CR", "#F43F5E"), ("PR", "#FB923C"), ("SD", "#38BDF8"), ("PD", "#818CF8")]
    ax_dleg = _add_ax(fig, 74.3, 53.6, 36.0, 3.0)
    ax_dleg.axis("off")
    ax_dleg.legend(
        [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for _, c in d_mac],
        [k for k, _ in d_mac],
        loc="center", ncol=4, frameon=False, fontsize=6.5,
        handlelength=0.8, handleheight=0.8, columnspacing=0.8, handletextpad=0.3,
    )

    ax_d = _add_ax(fig, 77.6, 56.8, 33.5, 32.8)
    _clean_ax(ax_d)
    bar_spec = [
        ("High score|Comb.", 0.0,  "Comb.", RED),
        ("High score|Sun.",  1.05, "Sun.",  BLUE),
        ("Low score|Comb.",  2.45, "Comb.", RED),
        ("Low score|Sun.",   3.50, "Sun.",  BLUE),
    ]
    states_ord = d_mac
    for samp_k, xpos, xlbl, _xcol in bar_spec:
        sub = df_d[df_d["sample"] == samp_k].set_index("state")
        bot = 0.0
        for st_k, st_c in states_ord:
            v = float(sub.loc[st_k, "value"])
            ax_d.bar(xpos, v, width=0.76, bottom=bot, color=st_c, edgecolor="white", linewidth=0.5)
            bot += v
        orr_v = float(sub["orr"].iloc[0])
        ax_d.text(xpos, orr_v / 2.0, f"{orr_v:.0f}%", ha="center", va="center", fontsize=6.5, fontweight="bold",
                  color="white")
    ax_d.set_xlim(-0.58, 4.08)
    ax_d.set_ylim(0, 104)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_ylabel("Patients (%)", fontsize=6.5, color=INK, labelpad=1.5)
    ax_d.set_xticks([b[1] for b in bar_spec])
    ax_d.set_xticklabels([b[2] for b in bar_spec], fontsize=6.5)
    for tick_lbl, (_, _, _, xcol) in zip(ax_d.get_xticklabels(), bar_spec):
        tick_lbl.set_color(xcol)
        tick_lbl.set_fontweight("bold")
    ax_d.axvline(1.75, color=LIGHT, lw=0.6, ls="--")
    # Two-tier boxed headers aligned to Row 2 bottom tangent (98.0 mm)
    ax_dbox = _add_ax(fig, 77.6, 94.0, 33.5, 4.0)
    ax_dbox.set_xlim(-0.58, 4.08)
    ax_dbox.set_ylim(0, 1)
    ax_dbox.axis("off")
    for x0_b, x1_b, b_lbl in [(-0.36, 1.41, "High score"), (2.09, 3.86, "Low score")]:
        ax_dbox.plot([x0_b, x0_b, x1_b, x1_b], [0.92, 0.72, 0.72, 0.92], color="#475569", lw=0.75, zorder=2)
        ax_dbox.text((x0_b + x1_b) / 2.0, 0.25, b_lbl, ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=3)

    # Panel E [113.0 .. 172.5]: Symmetric Head-to-Head Forest (Five-kinase score vs Motzer across all 4 rows)
    _panel_letter(fig, "E", 113.0, 50.2)
    df_e = pd.read_csv(data_dir / "E_interaction_forest.tsv", sep="\t")
    ax_eleg = _add_ax(fig, 125.5, 49.8, 47.0, 3.6)
    ax_eleg.axis("off")
    e_handles = [
        Line2D([0], [0], marker="o", color=RED, markerfacecolor=RED, markersize=4.2, lw=1.1, label="SCP2000"),
        Line2D([0], [0], marker="o", color=BLUE, markerfacecolor="white", markeredgewidth=1.1, markersize=4.2, lw=1.1, label="Motzer"),
    ]
    ax_eleg.legend(handles=e_handles, loc="center", ncol=2, frameon=False, fontsize=6.5, columnspacing=1.1, handlelength=1.2)

    ax_e = _add_ax(fig, 139.0, 56.8, 33.5, 36.8)
    _clean_ax(ax_e, keep=("left", "bottom"))
    ax_e.set_xscale("log")
    ax_e.axvline(1.0, color=MUTED, lw=0.75, ls="--", zorder=1)

    # 4 paired rows (each pair offset by +-0.22 around row center; divider before Joint model)
    row_centers = [0.50, 2.00, 3.55, 5.45]
    ylim_e_hi, ylim_e_lo = 6.25, -0.35
    e_span = ylim_e_hi - ylim_e_lo
    ax_e.axhline(4.50, color=LIGHT, lw=0.65)

    row_names = ["JAVELIN Renal 101", "IMmotion150", "Pooled (n = 903)", "Joint model"]
    for r_idx, r_name in enumerate(row_names):
        yc = row_centers[r_idx]
        sub_r = df_e[df_e["label"] == r_name]
        is_pool = (r_name == "Pooled (n = 903)")
        y_fig = 1.0 - (56.8 + 36.8 * ((yc - ylim_e_lo) / e_span)) / H
        fig.text(137.8 / W, y_fig, r_name, ha="right", va="center", fontsize=6.5,
                 fontweight="bold" if is_pool else "normal", color=INK)
        for _, rw in sub_r.iterrows():
            is_mot = str(rw["method"]) == "Motzer"
            yp = yc + (0.24 if is_mot else -0.24)
            est, lo, hi = float(rw["estimate"]), float(rw["lo"]), float(rw["hi"])
            col = str(rw["color"])
            if int(rw["is_diamond"]) == 1:
                verts = [(lo, yp), (est, yp - 0.18), (hi, yp), (est, yp + 0.18)]
                ax_e.add_patch(Polygon(
                    verts,
                    facecolor="white" if is_mot else col,
                    edgecolor=col, lw=0.95 if is_mot else 0.65, zorder=4,
                ))
            else:
                ax_e.plot([lo, hi], [yp, yp], color=col, lw=1.15, zorder=3)
                ax_e.scatter([est], [yp], s=18, facecolor="white" if is_mot else col,
                             edgecolor=col, linewidths=1.0, zorder=5)

    ax_e.set_ylim(ylim_e_hi, ylim_e_lo)
    ax_e.set_xlim(0.28, 1.32)
    ax_e.set_xticks([0.4, 0.7, 1.0])
    ax_e.set_xticklabels(["0.4", "0.7", "1.0"])
    ax_e.set_yticks([])
    ax_e.minorticks_off()
    ax_e.set_xlabel("Interaction HR (95% CI)", fontsize=6.5, color=INK, labelpad=1.5)

    # ROW 3 (y = 100.5 .. 142.0 mm): Panel F [1.5 .. 172.5] — Sleek Top-Faceted Multi-Arm Plot
    # ==========================================================================
    _panel_letter(fig, "F", 1.5, 100.2)
    df_f = pd.read_csv(data_dir / "F_ispy2_12arms_box.tsv", sep="\t")
    fig.text(12.0 / W, 1.0 - 100.6 / H, "I-SPY2 (n = 987)", ha="left", va="top", fontsize=6.8, fontweight="bold", color=INK)

    ax_fleg = _add_ax(fig, 40.0, 99.8, 76.0, 3.2)
    ax_fleg.axis("off")
    f_handles = [
        Rectangle((0, 0), 1, 1, facecolor=RED, edgecolor="none", label="pCR"),
        Rectangle((0, 0), 1, 1, facecolor=SLATE, edgecolor="none", label="Non-pCR"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=DARK, markersize=3.5, label="Targeted"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=DARK, markeredgewidth=0.95, markersize=3.5, label="Control"),
    ]
    ax_fleg.legend(handles=f_handles, loc="center left", ncol=4, frameon=False, fontsize=6.5, columnspacing=1.1, handlelength=0.9, handletextpad=0.35)

    arms_ord = list(dict.fromkeys(df_f["group"].tolist()))
    n_arms = len(arms_ord)
    fx0, fw = 12.0, 160.5

    # Cohesive 2-tier axis: AUROC (8.4 mm) + Tall Patient Distribution (18.2 mm)
    ax_ft = _add_ax(fig, fx0, 104.6, fw, 8.4)
    ax_fb = _add_ax(fig, fx0, 113.5, fw, 18.2)
    _clean_ax(ax_ft)
    _clean_ax(ax_fb)

    # Light background tint on Control column & alternating arms + single Control divider
    for idx_bg in range(n_arms - 1):
        if idx_bg % 2 == 1:
            ax_fb.axvspan(idx_bg - 0.48, idx_bg + 0.48, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    for ax_x in (ax_ft, ax_fb):
        ax_x.axvspan(n_arms - 1.48, n_arms - 0.45, facecolor="#EFF3F8", edgecolor="none", zorder=0)
        ax_x.axvline(10.5, color=SLATE, lw=0.75, ls="--", zorder=1)

    ax_ft.axhline(0.5, color=LIGHT, lw=0.6, ls="--", zorder=1)
    ax_fb.axhline(0.0, color=LIGHT, lw=0.55, ls=":", zorder=1)

    rng = np.random.default_rng(42)
    for idx, arm_nm in enumerate(arms_ord):
        sub = df_f[df_f["group"] == arm_nm]
        is_ctrl = int(sub["is_control"].iloc[0]) == 1
        auc_v = float(sub["top_val"].iloc[0])
        auc_lo = float(sub["top_lo"].iloc[0])
        auc_hi = float(sub["top_hi"].iloc[0])
        ax_ft.errorbar(
            [idx], [auc_v], yerr=[[max(auc_v - auc_lo, 0.0)], [max(auc_hi - auc_v, 0.0)]],
            fmt="o", markersize=3.6, color=DARK, ecolor=SLATE, elinewidth=0.85,
            capsize=1.3, capthick=0.7,
            markerfacecolor="white" if is_ctrl else DARK, markeredgecolor=DARK, markeredgewidth=0.9, zorder=4,
        )

        for sg, dx, col in [("Non-pCR", -0.18, SLATE), ("pCR", 0.18, RED)]:
            vals = sub[sub["subgroup"] == sg]["value"].to_numpy(float)
            if len(vals) == 0:
                continue
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            wlo = max(vals.min(), q1 - 1.5 * iqr)
            whi = min(vals.max(), q3 + 1.5 * iqr)
            # Subtle jittered patient points behind crisp filled box + white median bar
            jit = rng.uniform(-0.08, 0.08, size=len(vals))
            ax_fb.scatter(idx + dx + jit, vals, s=3.0, facecolor=col, edgecolor="none", alpha=0.22, zorder=2)
            ax_fb.plot([idx + dx, idx + dx], [wlo, q1], color=col, lw=0.7, zorder=3)
            ax_fb.plot([idx + dx, idx + dx], [q3, whi], color=col, lw=0.7, zorder=3)
            ax_fb.add_patch(Rectangle((idx + dx - 0.145, q1), 0.29, max(q3 - q1, 0.06),
                                      facecolor=mpl.colors.to_rgba(col, 0.72), edgecolor=col, linewidth=0.65, zorder=4))
            ax_fb.plot([idx + dx - 0.14, idx + dx + 0.14], [med, med], color="white", lw=1.25, zorder=5)

    ax_ft.set_xlim(-0.6, n_arms - 0.45)
    ax_ft.set_ylim(0.35, 1.00)
    ax_ft.set_yticks([0.5, 0.8])
    ax_ft.set_xticks([])
    ax_ft.set_ylabel("AUROC", fontsize=6.5, color=INK, labelpad=1.5, y=0.62)

    ax_fb.set_xlim(-0.6, n_arms - 0.45)
    ax_fb.set_ylim(-2.9, 4.45)
    ax_fb.set_yticks([-2, 0, 2, 4])
    ax_fb.set_ylabel("Phosphorylation (z)", fontsize=6.5, color=INK, labelpad=1.5, y=0.36)
    ax_fb.set_xticks(np.arange(n_arms))
    ax_fb.set_xticklabels(arms_ord, rotation=26, ha="right", rotation_mode="anchor", fontsize=6.5, color=INK)
    ax_fb.tick_params(axis="x", pad=1.0)

    # ==========================================================================
    # ROW 4 (y = 146.0 .. 180.6 mm): G & H exact top/bottom tangent alignment!
    # ==========================================================================
    _panel_letter(fig, "G", 1.5, 145.8)
    df_g = pd.read_csv(data_dir / "G_drug_response_matrix.tsv", sep="\t")
    g_rows_ord = list(dict.fromkeys(df_g["row"].tolist()))
    g_cols_ord = ["mRNA", "Phospho", "Reversal", "Combined"]
    g_cols_disp = ["mRNA", "Phosphorylation", "Reversal", "Combined"]
    piv_g = df_g.pivot(index="row", columns="col", values="value").loc[g_rows_ord, g_cols_ord]

    norm_g = TwoSlopeNorm(vmin=0.30, vcenter=0.50, vmax=0.90)
    gx0, gy0, gh = 26.0, 154.0, 26.6
    gw_half, g_gap = 26.0, 2.0

    # Compact AUROC colorbar for 6G
    ax_gcb = _add_ax(fig, 6.2, 147.2, 15.5, 1.5)
    gcb = mpl.colorbar.ColorbarBase(ax_gcb, cmap=CMAP_AUC, norm=norm_g, orientation="horizontal")
    gcb.set_ticks([0.3, 0.5, 0.9])
    gcb.set_ticklabels(["0.3", "0.5", "0.9"])
    gcb.ax.tick_params(labelsize=6.5, length=1.4, pad=0.8, colors=INK)
    gcb.outline.set_linewidth(0.4)
    gcb.outline.set_edgecolor("#475569")
    fig.text(13.95 / W, 1.0 - 146.1 / H, "AUROC", ha="center", va="bottom", fontsize=6.5, color=INK)

    def _draw_g_block(ax_b, col_indices, show_y):
        sub_mat = piv_g.iloc[:, col_indices].to_numpy(float)
        masked = np.ma.masked_invalid(sub_mat)
        ax_b.imshow(masked, aspect="auto", cmap=CMAP_AUC, norm=norm_g, interpolation="nearest")
        ax_b.set_yticks(np.arange(len(g_rows_ord)))
        ax_b.set_yticklabels(g_rows_ord if show_y else [], fontsize=6.5, color=INK)
        ax_b.set_xticks(np.arange(len(col_indices)))
        ax_b.set_xticklabels([g_cols_disp[c] for c in col_indices], fontsize=6.5, color=INK, rotation=25, ha="left", rotation_mode="anchor")
        ax_b.xaxis.tick_top()
        ax_b.tick_params(length=0, pad=1.8)
        for r_i in range(len(g_rows_ord)):
            for local_c, global_c in enumerate(col_indices):
                val = sub_mat[r_i, local_c]
                if not np.isfinite(val):
                    ax_b.text(local_c, r_i, "—", ha="center", va="center", fontsize=6.5, fontweight="normal", color="#000000")
                else:
                    ax_b.text(local_c, r_i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                              fontweight="normal", color="#000000")
        for x_v in np.arange(0.5, len(col_indices) - 0.5, 1.0):
            ax_b.axvline(x_v, color="white", lw=0.4)
        for y_v in np.arange(0.5, len(g_rows_ord) - 0.5, 1.0):
            ax_b.axhline(y_v, color="white", lw=0.4)
        for sp in ax_b.spines.values():
            sp.set_visible(False)

    ax_gm1 = _add_ax(fig, gx0, gy0, gw_half, gh)
    ax_gm2 = _add_ax(fig, gx0 + gw_half + g_gap, gy0, gw_half, gh)
    _draw_g_block(ax_gm1, [0, 1], show_y=True)
    _draw_g_block(ax_gm2, [2, 3], show_y=False)

    # Panel H [84.5 .. 172.5]: unified labels + CMI (bits) + Estimated pCR (%) with 43.25% on SCP2000
    _panel_letter(fig, "H", 84.5, 145.8)
    df_h = pd.read_csv(data_dir / "H_cmi_pcr_benchmark.tsv", sep="\t")
    h_name_map = {"Target phospho": "Phosphorylation"}
    h_labels = [h_name_map.get(str(x), str(x)) for x in df_h["group"].tolist()]
    ys_h = np.arange(len(df_h))
    obs_p = float(df_h["obs_pcr"].iloc[0])

    ax_hc = _add_ax(fig, 108.5, 148.2, 29.0, 28.0)
    ax_hp = _add_ax(fig, 141.5, 148.2, 31.0, 28.0)
    _clean_ax(ax_hc)
    _clean_ax(ax_hp)
    ax_hp.axvline(obs_p, color=INK, lw=0.75, ls="--", zorder=2)

    for i, rw in df_h.iterrows():
        cmi = float(rw["cmi_bits"])
        pcr = float(rw["pcr_pct"])
        lo, hi = float(rw["ci_lo"]), float(rw["ci_hi"])
        col = str(rw["color"])
        alp = 0.90 if i <= 2 else 0.65
        ax_hc.barh(i, cmi, height=0.62, color=col, alpha=alp, edgecolor="none", zorder=3)
        ax_hp.barh(i, pcr, height=0.62, color=col, alpha=alp, edgecolor="none", zorder=3)
        if np.isfinite(lo) and np.isfinite(hi):
            ax_hp.errorbar(
                pcr, i, xerr=[[max(pcr - lo, 0.0)], [max(hi - pcr, 0.0)]],
                fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.8, capthick=0.75, zorder=4,
            )
        if i == 0:
            x_txt = (hi + 1.4) if np.isfinite(hi) else (pcr + 1.4)
            ax_hp.text(x_txt, i, f"{pcr:.2f}%", ha="left", va="center", fontsize=6.5, fontweight="bold", color=RED)

    ax_hc.set_ylim(len(df_h) - 0.45, -0.55)
    ax_hc.set_xlim(0, 0.062)
    ax_hc.set_xticks([0, 0.03, 0.06])
    ax_hc.set_xticklabels(["0", "0.03", "0.06"])
    ax_hc.set_yticks(ys_h)
    ax_hc.set_yticklabels(h_labels, fontsize=6.5, color=INK)
    ax_hc.set_xlabel("CMI (bits)", fontsize=6.5, color=INK, labelpad=1.5)

    ax_hp.set_ylim(len(df_h) - 0.45, -0.55)
    ax_hp.set_xlim(0, 66)
    _obs_tick = round(obs_p, 1)
    ax_hp.set_xticks([0, 20, _obs_tick, 50])
    ax_hp.set_xticklabels(["0", "20", f"{_obs_tick:.1f}", "50"])
    ax_hp.set_yticks(ys_h)
    ax_hp.set_yticklabels([])
    ax_hp.set_xlabel("Estimated pCR (%)", fontsize=6.5, color=INK, labelpad=1.5)

    # ROW 5 (y = 184.5 .. 223.0 mm): I, J, K exact top (184.5) & bottom (223.0) tangent alignment!
    # ==========================================================================
    _panel_letter(fig, "I", 1.5, 184.5)
    fig.text(6.0 / W, 1.0 - 185.0 / H, "Cell-state factor 6 (CF6)", ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK)
    fig.text(44.0 / W, 1.0 - 185.0 / H, "CheckMate (n = 311)", ha="left", va="top", fontsize=6.5, color=MUTED)

    # Left half: 22-factor CheckMate treatment-interaction screen (log2(HR) vs -log10(q))
    _p_sc = _resolve_fig6_tsv(data_dir, "I_cf6_22factors_screen.tsv", panel_let="I")
    ax_is = _add_ax(fig, 8.8, 190.5, 22.8, 27.8)
    if _p_sc is not None:
        df_sc = pd.read_csv(_p_sc, sep="\t")
        _clean_ax(ax_is)
        fdr_y = -np.log10(0.05)
        ax_is.axvline(0.0, color=LIGHT, lw=0.6, ls=":", zorder=1)
        ax_is.axhline(fdr_y, color=RED, lw=0.7, ls="--", zorder=2)
        ax_is.text(-0.42, fdr_y + 0.05, "FDR = 0.05", ha="left", va="bottom", fontsize=6.5, color=RED)
        bg = df_sc[df_sc["is_cf6"] == 0]
        fg_rows = df_sc[df_sc["is_cf6"] == 1]
        ax_is.scatter(bg["log2_hr"], bg["neg_log10_q"], s=14, facecolor="#94A3B8", edgecolor="white", linewidths=0.3, alpha=0.85, zorder=3)
        if not fg_rows.empty:
            fg = fg_rows.iloc[0]
            ax_is.scatter([float(fg["log2_hr"])], [float(fg["neg_log10_q"])], s=28, facecolor=RED, edgecolor="white", linewidths=0.5, zorder=5)
            ax_is.text(float(fg["log2_hr"]) - 0.06, float(fg["neg_log10_q"]), "CF6", ha="right", va="center", fontsize=6.5, fontweight="bold", color=RED, zorder=6)
        ax_is.set_xlim(-0.46, 0.82)
        ax_is.set_ylim(-0.08, 1.92)
        ax_is.set_xticks([-0.4, 0, 0.4, 0.8])
        ax_is.set_xticklabels(["−0.4", "0", "0.4", "0.8"])
        ax_is.set_yticks([0, 0.8, 1.6])
        ax_is.set_xlabel("log₂(HR)", fontsize=6.5, color=INK, labelpad=1.0)
        ax_is.set_ylabel("−log₁₀(q)", fontsize=6.5, color=INK, labelpad=1.0)
    else:
        ax_is.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor="#F8FAFC")
        for sp in ax_is.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.5)
        ax_is.text(0.5, 0.5, "22-factor screen\n(unpack Source Data)", ha="center", va="center", fontsize=6.0, color=MUTED, transform=ax_is.transAxes)

    # Right half: CheckMate CF6 biological correlations (Pearson r) — 2 clean groups
    df_i = pd.read_csv(data_dir / "I_cf6_multiomics_matrix.tsv", sep="\t")
    sub_cm = df_i[df_i["block"] == "CheckMate (n = 311)"].reset_index(drop=True)
    keep_rows = ["Proteasome/CCT", "mTORC1/UPR", "TRIM28 S14", "MDH2 T235",
                 "Exhausted T", "M2 TAM", "Treg", "Cytotoxic CD8"]
    sub_cm = sub_cm[sub_cm["row"].isin(keep_rows)].copy()
    sub_cm["ord"] = sub_cm["row"].map({k: idx for idx, k in enumerate(keep_rows)})
    sub_cm = sub_cm.sort_values("ord").reset_index(drop=True)
    ax_im = _add_ax(fig, 52.0, 190.5, 16.0, 27.8)
    _clean_ax(ax_im, keep=("bottom",))
    ax_im.axvline(0.0, color=INK, lw=0.6)
    y_cm = []
    yc = 0.0
    for i, rw in sub_cm.iterrows():
        if i == 4:
            ax_im.axhline(yc - 0.15, color=LIGHT, lw=0.55, ls="--")
            yc += 0.45
        y_cm.append(yc)
        v = float(rw["value"])
        col = POS_R if v >= 0.15 else (NEG_R if v <= -0.15 else GRAY)
        ax_im.barh(yc, v, height=0.62, color=col, edgecolor="none", alpha=0.9)
        yc += 1.0
    ax_im.set_yticks(y_cm)
    ax_im.set_yticklabels(sub_cm["row"].tolist(), fontsize=6.5, color=INK)
    ax_im.tick_params(axis="y", length=0, pad=1.8)
    ax_im.set_ylim(yc - 0.4, -0.6)
    ax_im.set_xlim(-0.72, 0.75)
    ax_im.set_xticks([-0.6, 0, 0.6])
    ax_im.set_xticklabels(["−0.6", "0", "0.6"])
    ax_im.set_xlabel("Pearson r", fontsize=6.5, color=INK, labelpad=1.0)

    # Panel J [71.0 .. 105.5]: JAVELIN Renal 101 IHC Shaded IQR Boxes
    _panel_letter(fig, "J", 71.0, 184.5)
    df_j = pd.read_csv(data_dir / "J_javelin_ihc.tsv", sep="\t")
    fig.text(75.5 / W, 1.0 - 185.0 / H, "JAVELIN Renal 101", ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK)
    ax_jleg = _add_ax(fig, 75.0, 187.4, 30.0, 2.8)
    ax_jleg.axis("off")
    j_handles = [
        Rectangle((0, 0), 1, 1, facecolor=mpl.colors.to_rgba(BLUE, 0.35), edgecolor=BLUE, lw=0.8, label="CF6-low"),
        Rectangle((0, 0), 1, 1, facecolor=mpl.colors.to_rgba(RED, 0.35), edgecolor=RED, lw=0.8, label="CF6-high"),
    ]
    ax_jleg.legend(handles=j_handles, loc="center", ncol=2, frameon=False, fontsize=6.5, handlelength=0.9, columnspacing=0.8, handletextpad=0.3)

    ax_j = _add_ax(fig, 78.2, 190.5, 27.3, 26.8)
    _clean_ax(ax_j)
    j_grps = list(dict.fromkeys(df_j["group"].tolist()))
    for idx, g_lbl in enumerate(j_grps):
        sub = df_j[df_j["group"] == g_lbl]
        top_y = 0.0
        for sg, dx, col in [("CF6-low", -0.17, BLUE), ("CF6-high", 0.17, RED)]:
            rw = sub[sub["subgroup"] == sg].iloc[0]
            med, q1, q3 = float(rw["value"]), float(rw["iqr_lo"]), float(rw["iqr_hi"])
            top_y = max(top_y, q3)
            ax_j.add_patch(Rectangle((idx + dx - 0.13, q1), 0.26, max(q3 - q1, 0.15),
                                     facecolor=mpl.colors.to_rgba(col, 0.28), edgecolor=col, lw=0.85, zorder=3))
            ax_j.plot([idx + dx - 0.13, idx + dx + 0.13], [med, med], color=col, lw=1.6, zorder=4)
            ax_j.scatter([idx + dx], [med], s=14, color=col, zorder=5)
        by = top_y + 0.35
        ax_j.plot([idx - 0.17, idx - 0.17, idx + 0.17, idx + 0.17], [by, by + 0.22, by + 0.22, by], color=MUTED, lw=0.6)
        _pv_j = float(sub["p_val"].iloc[0])
        _st_j = "***" if _pv_j < 1e-3 else "**" if _pv_j < 1e-2 else "*" if _pv_j < 0.05 else ""
        ax_j.text(idx, by + 0.26, _st_j, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax_j.set_xlim(-0.55, len(j_grps) - 0.45)
    ax_j.set_ylim(0, 7.1)
    ax_j.set_yticks([0, 3, 6])
    ax_j.set_ylabel("Positive area (%)", fontsize=6.5, color=INK, labelpad=1.2)
    ax_j.set_xticks(np.arange(len(j_grps)))
    ax_j.set_xticklabels(j_grps, fontsize=6.5, color=INK)

    # Panel K [108.5 .. 172.5]: Matrix 2x2 KM matching 6C (IFNG-low/high cols, CF6-low/high rows)
    _panel_letter(fig, "K", 108.5, 184.5)
    df_k = pd.read_csv(data_dir / "K_checkmate_2x2_km.tsv", sep="\t")

    ax_kleg = _add_ax(fig, 118.0, 184.2, 54.0, 3.2)
    ax_kleg.axis("off")
    k_handles = [
        Line2D([0], [0], color=RED, lw=1.35, ls="-", label="Nivolumab"),
        Line2D([0], [0], color=BLUE, lw=1.35, ls="--", label="Everolimus"),
    ]
    ax_kleg.legend(handles=k_handles, loc="center", ncol=2, frameon=False, fontsize=6.5, columnspacing=1.4, handlelength=1.5)

    kw, kh = 24.4, 12.6
    kxs = [119.5, 147.6]
    kys = [190.8, 205.8]
    ifng_cols = ["IFNG-low", "IFNG-high"]
    cf6_rows = ["CF6-low", "CF6-high"]
    for j, ic in enumerate(ifng_cols):
        fig.text((kxs[j] + kw / 2.0) / W, 1.0 - 188.9 / H, ic, ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
    for i, cr in enumerate(cf6_rows):
        fig.text(110.2 / W, 1.0 - (kys[i] + kh / 2.0) / H, cr, ha="center", va="center", rotation=90, fontsize=6.5, fontweight="bold", color=INK)
    fig.text(113.6 / W, 1.0 - 204.5 / H, "OS probability", ha="center", va="center", rotation=90, fontsize=6.5, color=INK)

    for i, cr in enumerate(cf6_rows):
        for j, ic in enumerate(ifng_cols):
            ax = _add_ax(fig, kxs[j], kys[i], kw, kh)
            ax._fs_square_kind = "km"
            _clean_ax(ax)
            sub = df_k[(df_k["ifng"] == ic) & (df_k["cf6"] == cr)]
            for g_nm, ls in [("Nivolumab", "-"), ("Everolimus", "--")]:
                g = sub[(sub["group"] == g_nm) & (sub["is_cens"] == 0)].sort_values("time")
                gc = sub[(sub["group"] == g_nm) & (sub["is_cens"] == 1)]
                col = RED if g_nm == "Nivolumab" else BLUE
                ax.step(g["time"], g["surv"], where="post", color=col, lw=1.15, ls=ls)
                ax.fill_between(g["time"], g["surv_ci_lo"], g["surv_ci_hi"], step="post", color=col, alpha=0.12, linewidth=0)
                if len(gc):
                    ax.scatter(gc["time"], gc["surv"], marker="|", s=8, color=col, linewidths=0.5, zorder=4)
            ax.set_xlim(0, 60)
            ax.set_ylim(0, 1.04)
            ax.set_xticks([0, 30, 60])
            ax.set_xticklabels(["0", "30", "60"] if i == 1 else [])
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
            if i == 1:
                ax.set_xlabel("Months", fontsize=6.5, color=INK, labelpad=1.0)
            n_q = int(sub["n_quad"].iloc[0])
            hr_v = float(sub["cohort_cox_hr"].dropna().iloc[0])
            p_s = str(sub["cohort_logrank_p_str"].dropna().iloc[0])
            if i == 0 and j == 0:
                ax.text(0.97, 0.96, f"n = {n_q}\nHR {hr_v:.2f}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.08)
                ax.text(0.04, 0.04, f"P = {p_s}", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=6.5, color=INK)
            else:
                ax.text(0.97, 0.96, f"n = {n_q}\nHR {hr_v:.2f}\nP = {p_s}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.08)
