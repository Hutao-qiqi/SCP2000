"""
Composite renderer for Figure 7 target-story panels integrating receptor and kinase
signaling evidence beyond mRNA abundance. Resolves curated or spreadsheet-backed panel
tables, formats hazard ratios and scientific-notation P values, plots diverging activity
matrices, ROC curves, and cohort-level forest plots. Synthesizes proteomic, spatial,
perturbation, and clinical trial readouts to validate post-translational signaling
biomarkers.
"""
from pathlib import Path
import fs_tokens as fs
import numpy as np
import pandas as pd

_FIG7_PANEL_ID_MAP = {
    "A_cptac_30_29_rtks": "FigS19ij_CPTAC_30_29_RTKs",
    "Fig7a_PDXE_10_IGF1R_Vivo": "Fig7a_PDXE_10_IGF1R_Vivo",
    "Fig7a_Measured_Phospho_GT": "FigS19abc_CPTAC_TCGA_BRCA",
    "Fig7a_ISPY2_Ganitumab_PerPatient": "Fig7a_ISPY2_Ganitumab_PerPatient",
    "Fig7a_ISPY2_3Way_Quadrants": "Fig7a_ISPY2_3Way_Quadrants",
    "Fig7c_D1_RPPA_Validation": "FigS19_EGFR_WT_RPPA_Validation",
    "H_egfr_wt_crispr_chain": "FigS19_EGFR_WT_CRISPR_Chain",
    "Fig7b_SJSTEN_PerSample_Grad": "Fig7b_SJSTEN_PerSample_Grad",
    "Fig7d_TEN_Proteomics_PerFeature": "Fig7d_TEN_Proteomics_PerFeature",
    "Fig7e_18Cohorts_PerCohort": "Fig7e_18Cohorts_PerCohort",
    "Fig7e_18Cohorts_Pooled": "Fig7e_18Cohorts_Pooled",
    "Fig7f_FLT4_Visium_5Slides": "Fig7f_FLT4_Visium_5Slides",
    "Fig7f_PDXE_Infigratinib_PerModel": "Fig7f_PDXE_Infigratinib_PerModel",
}

_SUP_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def _fmt_hr_p(hr_val: float, p_val: float) -> str:
    hr_str = f"HR = {float(hr_val):.2f}"
    pv = float(p_val)
    if pv < 1e-3:
        mantissa, exp_str = f"{pv:.1e}".split("e")
        p_str = f"P = {mantissa}×10{str(int(exp_str)).translate(_SUP_MAP)}"
    elif pv < 0.05:
        p_str = f"P = {pv:.3f}"
    else:
        p_str = f"P = {pv:.2f}"
    return f"{hr_str}\n{p_str}"
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from plate_geometry import tidy, text, INK
from refine_vascular import intervals, scale
from sklearn.metrics import roc_curve

R="#D11F43"
B="#1D4ED8"
T="#059669"
V="#6D28D9"
Y="#94A3B8"
G="#72839D"

def key(fig,x,y,items):
    for label,col,step in items:
        fig.add_artist(Line2D([x/174],[1-y/225],transform=fig.transFigure,marker="s",ms=4.2,mew=0,color=col))
        text(fig,x+1.55,y,label,sz=6.5)
        x+=step

def matrix(ax,m,labels,lim=2):
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    _jdiv=_LSC.from_list("jewel_div",["#0C2D6B","#2B6CB0","#F8FAFC","#E11D48","#7F0925"])
    im=ax.imshow(m,cmap=_jdiv,vmin=-lim,vmax=lim,aspect="auto",interpolation="nearest")
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xticks([])
    ax.tick_params(length=0,labelsize=6.5,pad=1.5)
    for s in ax.spines.values():s.set_visible(False)
    return im

def render(
    fig,
    root,
    rows,
    skip_missing_images=False,
    *,
    curated_dir=None,
    xlsx_files=None,
    table_reader=None,
    resolve_panel=None,
):
    if len(fig.axes)!=2:
        raise ValueError("Expected Visium and registered section slots")
    fig.axes[0].set_visible(False)
    fig.axes[1].set_visible(False)
    _rt = Path(root)
    _allow_placeholder = bool(skip_missing_images) or not _rt.is_dir() or (curated_dir is not None) or bool(xlsx_files)
    _row_panel_map = {}
    for _r in (rows or []):
        _t = (_r.get("table") or "").strip()
        _p = (_r.get("panel") or _r.get("legend") or "").strip()
        if _t and _p:
            _row_panel_map[Path(_t).stem.lower()] = _p

    def ax(x,y,r,b):
        a=fig.add_axes([x/174,1-b/225,(r-x)/174,(b-y)/225])
        tidy(a)
        return a

    def _placeholder_box(a, label):
        a.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor="#F8FAFC")
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.5)
        a.text(0.5, 0.5, label, ha="center", va="center", fontsize=6.0, color="#64748B", transform=a.transAxes)

    def _resolve_table_path(name, *, fallback_rel=None, panel_id=None, panel_let=None):
        fname = name if name.endswith(".tsv") else f"{name}.tsv"
        stem = Path(fname).stem
        rt = _rt
        for cand in (rt / fname, rt / "data" / fname):
            if cand.is_file():
                return cand
        if fallback_rel:
            fb = rt.parent.parent / fallback_rel
            if fb.is_file():
                return fb
        pid = panel_id or _FIG7_PANEL_ID_MAP.get(stem)
        plet = panel_let or _row_panel_map.get(stem.lower(), "")
        if resolve_panel is not None and (curated_dir is not None or xlsx_files):
            for _cand_stem in ([stem] + ([pid] if pid and pid != stem else [])):
                _ref = resolve_panel(
                    "Fig7",
                    rt.parent,
                    {"panel": plet, "legend": plet, "type": "table", "table": f"data/{_cand_stem}.tsv"},
                    curated_dir=curated_dir,
                    xlsx_files=xlsx_files,
                )
                if _ref is not None:
                    return _ref
        if pid:
            try:
                reg, panels_path = fs._load_panels_registry(prefer_figure="Fig7")
                rec = reg.get(pid)
                if rec and rec.get("status") == "active":
                    resolved = fs._resolve_registered_data_file(
                        rec["current_file"],
                        panels_path,
                        figure=rec.get("figure", ""),
                        data_filename=rec.get("data_filename", ""),
                        panel_id=pid,
                    )
                    if resolved.is_file():
                        return resolved
            except Exception:
                pass
        resolved_cur = fs._resolve_registered_data_file(
            fname, fs._resolve_panels_tsv(), figure="Fig7", data_filename=fname, panel_id=pid or stem
        )
        if resolved_cur.is_file():
            return resolved_cur
        if curated_dir is not None:
            cdir = Path(curated_dir)
            if cdir.is_dir():
                for _nm in (
                    (f"Fig7_{plet}_{fname}" if plet else ""),
                    f"Fig7_{fname}",
                    fname,
                ):
                    if _nm and (cdir / _nm).is_file():
                        return cdir / _nm
        return None

    def _read_ref(ref):
        if table_reader is not None:
            return table_reader(ref)
        if isinstance(ref, tuple):
            return pd.read_excel(ref[0], sheet_name=ref[1])
        return pd.read_csv(ref, sep="\t")

    def data(name, *, fallback_rel=None, panel_id=None, panel_let=None, optional=False):
        ref = _resolve_table_path(name, fallback_rel=fallback_rel, panel_id=panel_id, panel_let=panel_let)
        if ref is None:
            if optional:
                return None
            raise FileNotFoundError(f"Missing Fig7 table {name!r} in {_rt} or configured Source Data roots")
        return _read_ref(ref)

    def tag(letter,x,y):
        text(fig,x,y,letter,"#101E32",True,9.4)
    tag("A",1.2,2.0)
    tag("B",115.5,1.8)
    tag("C",1.2,31.0)
    tag("D",77.5,31.0)
    tag("E",114.5,31.0)
    tag("F",1.2,60.2)
    tag("G",111.5,60.2)
    tag("H",147.0,60.2)
    tag("I",1.2,87.8)
    tag("J",60.5,87.8)
    tag("K",105.5,87.8)
    tag("L",1.2,117.5)
    tag("M",101.0,117.5)
    tag("N",1.2,153.5)
    tag("O",40.5,153.5)
    tag("P",78.5,153.5)
    tag("Q",124.5,153.5)
    tag("R",1.2,186.8)


    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import auc as _sk_auc, roc_auc_score as _sk_roc_auc
    from scipy.stats import gaussian_kde as _gkde
    import hashlib, io

    def _verified_tsv(local_name, rel_path, expected_sha256, panel_id=None, panel_let=None):
        src = _resolve_table_path(local_name, fallback_rel=rel_path, panel_id=panel_id, panel_let=panel_let)
        if src is None:
            raise FileNotFoundError(f"Missing Fig7 table {local_name!r} in {_rt} or configured Source Data roots")
        if isinstance(src, tuple):
            return _read_ref(src)
        payload = src.read_bytes()
        got = hashlib.sha256(payload).hexdigest()
        if expected_sha256 and got != expected_sha256:
            raise ValueError(f"Changed {src}: {got}")
        return pd.read_csv(io.BytesIO(payload), sep="\t")

    _jdiv = LinearSegmentedColormap.from_list("jewel_div", ["#0C2D6B", "#2B6CB0", "#F8FAFC", "#E11D48", "#7F0925"])
    _jdiv.set_bad("#E2E8F0")
    _rose = LinearSegmentedColormap.from_list("rose_seq", ["#FFF1F2", "#FDA4AF", "#E11D48", "#881337"])
    _rose.set_bad("#E2E8F0")
    _emld = LinearSegmentedColormap.from_list("emld_seq", ["#F0FDF4", "#6EE7B7", "#059669", "#064E3B"])
    _emld.set_bad("#E2E8F0")
    _viol = LinearSegmentedColormap.from_list("viol_seq", ["#EEF2FF", "#A5B4FC", "#4F46E5", "#312E81"])
    _viol.set_bad("#E2E8F0")

    # ==========================================================================
    # ROW 1: Panel A (29-RTK multitrack heatmap) + Panel B (10 PDX in vivo cohorts, n=341)
    # ==========================================================================
    rtk_df = _verified_tsv(
        "A_cptac_30_29_rtks",
        "FigS18/data/FigS19ij_CPTAC_30_29_RTKs.tsv",
        None,
        panel_id="FigS19ij_CPTAC_30_29_RTKs",
    )
    rtk_ord = rtk_df.dropna(subset=["pct_unactivated_ms_among_high_mrna"]).sort_values(
        "pct_unactivated_ms_among_high_mrna", ascending=False
    ).reset_index(drop=True)
    n_rtk = len(rtk_ord)
    rtk_syms = rtk_ord["rtk_symbol"].tolist()
    xs_r = np.arange(n_rtk)

    # Top track: Slate-gray solid sample-size bars (n_high_mrna_tumors_z_ge_05, upright "Tumors" label)
    a_n = ax(29.5, 2.6, 98.0, 6.8)
    n_hi = rtk_ord["n_high_mrna_tumors_z_ge_05"].to_numpy(float)
    a_n.bar(xs_r, n_hi, width=0.68, color="#94A3B8", edgecolor="none", zorder=2)
    a_n.set_xlim(-0.5, n_rtk - 0.5); a_n.set_ylim(0, max(n_hi) * 1.12)
    a_n.set_yticks([300]); a_n.set_xticks([])
    a_n.tick_params(axis="y", labelsize=6.5, pad=0.8, length=1.0)
    text(fig, 21.2, 4.7, "Tumors", ha="right", sz=6.5)

    # 2 aligned heatmap rows: MS inactive (%) and Pred. vs MS (r)
    mat_pct = rtk_ord["pct_unactivated_ms_among_high_mrna"].to_numpy(float)[None, :]
    mat_r   = rtk_ord["pearson_r_pred_vs_ms_phospho"].to_numpy(float)[None, :]

    a_h1 = ax(29.5, 7.6, 98.0, 11.6)
    im_p = a_h1.imshow(mat_pct, cmap=_rose, vmin=20.0, vmax=60.0, aspect="auto", interpolation="nearest")
    a_h1.set_yticks([0], ["Low phosphorylation (%)"])
    a_h1.set_xticks([]); a_h1.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
    for sp in a_h1.spines.values(): sp.set_visible(False)
    for gx_i in range(n_rtk - 1): a_h1.axvline(gx_i + 0.5, c="white", lw=0.45)

    a_h2 = ax(29.5, 12.2, 98.0, 16.2)
    im_g = a_h2.imshow(mat_r, cmap=_viol, vmin=0.0, vmax=0.60, aspect="auto", interpolation="nearest")
    a_h2.set_yticks([0], ["Pred. vs MS (r)"])
    a_h2.set_xticks(xs_r)
    a_h2.set_xticklabels(rtk_syms, rotation=90, ha="center", va="top", fontsize=6.5, color=INK)
    a_h2.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
    a_h2.tick_params(axis="x", length=1.0, width=0.35, labelsize=6.5, pad=0.6)
    for sp in a_h2.spines.values(): sp.set_visible(False)
    for gx_i in range(n_rtk - 1): a_h2.axvline(gx_i + 0.5, c="white", lw=0.45)

    cb_p = ax(99.4, 4.6, 100.5, 9.4)
    fig.colorbar(im_p, cax=cb_p, orientation="vertical", ticks=[20, 60])
    cb_p.tick_params(labelsize=6.5, pad=0.7, length=0.6)
    text(fig, 100.0, 3.3, "%", ha="center", sz=6.5)

    cb_g = ax(99.4, 14.2, 100.5, 19.0)
    fig.colorbar(im_g, cax=cb_g, orientation="vertical", ticks=[0.0, 0.6])
    cb_g.tick_params(labelsize=6.5, pad=0.7, length=0.6)
    text(fig, 100.0, 12.8, "r", ha="center", sz=6.5)

    # Panel B (Row 1 Right): 10 IGF1R-PI3K-AKT-mTOR PDX/PDMR in vivo efficacy cohorts (n = 341)
    pdx = data("Fig7a_PDXE_10_IGF1R_Vivo").sort_values("v2_spearman_rho", ascending=False).reset_index(drop=True)
    pdx_short = {
        "Ipatasertib (AKT1/2/3 Inhibitor)": "Ipatasertib",
        "Sapanisertib (mTORC1/2 Inhibitor)": "Sapanisertib",
        "Afuresertib (AKT1/2/3 Inhibitor)": "Afuresertib",
        "CLR457 (pan-PI3K Inhibitor)": "CLR457",
        "LFW527 + Everolimus (IGF1R TKI + mTOR)": "LFW527+Ever.",
        "LFW527 + Binimetinib (IGF1R TKI + MEK)": "LFW527+Bini.",
        "Everolimus (mTOR Inhibitor, In Vivo)": "Everolimus",
        "Buparlisib / BKM120 (pan-PI3K Inhibitor)": "Buparlisib",
        "Alpelisib / BYL719 (PI3Ka Inhibitor)": "Alpelisib",
        "Figitumumab (anti-IGF1R mAb, single agent)": "Figitumumab",
    }
    fig.add_artist(Line2D([127.5/174],[1-1.6/225],transform=fig.transFigure,marker="o",ms=3.6,mfc=R,mec="white",mew=0.35,ls="none"))
    text(fig, 129.0, 1.6, "Pred. ρ", sz=6.5)
    fig.add_artist(Line2D([142.5/174],[1-1.6/225],transform=fig.transFigure,marker="o",ms=3.4,mfc="white",mec="#64748B",mew=0.75,ls="none"))
    text(fig, 144.0, 1.6, "mRNA", sz=6.5)
    text(fig, 171.8, 1.6, "n", ha="right", sz=6.5, c=INK)
    a_pdx = ax(134.0, 3.6, 165.5, 22.4)
    a_pdx.axvline(0.0, color=G, ls="--", lw=0.65, zorder=1)
    for pi, pr in pdx.iterrows():
        if pi % 2 == 1:
            a_pdx.axhspan(pi - 0.48, pi + 0.48, color="#F8FAFC", zorder=0)
        a_pdx.plot([float(pr.v2_ci95_low), float(pr.v2_ci95_high)], [pi, pi], color=R, lw=0.9, zorder=3)
        a_pdx.scatter([float(pr.v2_spearman_rho)], [pi], s=12.0, fc=R, ec="white", lw=0.3, zorder=4)
        a_pdx.scatter([float(pr.igf1r_mrna_spearman_rho)], [pi], s=10.0, fc="white", ec="#64748B", lw=0.75, zorder=3)
        a_pdx.text(1.19, pi, f"{int(pr.n_pdx_models)}", ha="right", va="center", transform=a_pdx.get_yaxis_transform(), fontsize=6.5, color="#475569")
    a_pdx.set_yticks(range(len(pdx)), [pdx_short.get(r, r[:12]) for r in pdx["regimen"]])
    a_pdx.set_ylim(len(pdx) - 0.5, -0.5)
    a_pdx.set_xlim(-0.55, 0.88); a_pdx.set_xticks([-0.4, 0, 0.4, 0.8])
    a_pdx.tick_params(axis="y", length=0, pad=1.2, labelsize=6.5)
    a_pdx.set_xlabel(f"PDX in vivo ρ (n = {int(pdx.n_pdx_models.sum())})", fontsize=6.5, labelpad=0.5)

    # ROW 2: Spacious 3-panel row: C (I-SPY2 heatmap + LCM p-AKT anchor), D (HR+ ROC), E (Dual 2D contours)
    # ==========================================================================
    hm = data("A_heatmap")
    r_hm = list(hm.row.unique())
    z_all = hm.pivot(index="row", columns="col", values="value").loc[r_hm]
    u_all = hm.drop_duplicates("col").set_index("col")
    order = z_all.loc["SCP2000"].sort_values(kind="mergesort").index.tolist()
    z_sub = z_all.loc[["RPPA pIGF1R", "SCP2000", "IGF1R mRNA"], order]
    u = u_all.loc[order]
    row_disp_b = ["RPPA p-IGF1R", "Reversal", "IGF1R mRNA"]
    pcr_bin = (u["track_3"] != "#E2E8F0").astype(float).to_numpy()
    roll_pcr = pd.Series(pcr_bin).rolling(25, min_periods=10, center=True).mean().to_numpy() * 100.0
    data("Fig7a_Measured_Phospho_GT", optional=_allow_placeholder)

    key(fig, 17.5, 31.4, [("HR+", "#D97706", 9.5), ("HR−", "#0F766E", 9.5)])
    a_pcr = ax(17.5, 33.8, 67.0, 37.4)
    a_pcr.fill_between(np.arange(len(order)), 0, roll_pcr, color="#2EAD6D", alpha=0.22, lw=0)
    a_pcr.plot(np.arange(len(order)), roll_pcr, color="#1F8A5B", lw=0.95)
    a_pcr.set(xlim=(0, len(order) - 1), ylim=(0, 48), xticks=[], yticks=[40])
    a_pcr.set_yticklabels(["40%"], fontsize=6.5)
    a_pcr.set_ylabel("pCR", fontsize=6.5, labelpad=1.2)
    a_sub = ax(17.5, 39.0, 67.0, 40.1)
    sub_rgb = [to_rgb("#D97706") if str(c).upper() in ("#2B6CB0","#1D5CA8","#1F77B4","#3B82F6") else to_rgb("#0F766E") for c in u["track_1"]]
    a_sub.imshow([sub_rgb], aspect="auto", interpolation="nearest")
    a_sub.set_axis_off()
    text(fig, 16.7, 39.55, "Subtype", ha="right", sz=6.5)
    mat_b = ax(17.5, 40.9, 67.0, 53.2)
    im_b1 = matrix(mat_b, z_sub, row_disp_b, 1.85)
    for k in (0.5, 1.5): mat_b.axhline(k, c="white", lw=0.5)
    text(fig, 42.25, 55.4, f"I-SPY2 ganitumab (n = {len(order)})", ha="center", sz=6.5)
    text(fig, 68.5, 39.6, "Z", ha="center", sz=6.5)
    cb_b1 = ax(67.9, 40.9, 69.0, 53.2)
    fig.colorbar(im_b1, cax=cb_b1, orientation="vertical", ticks=[-1.8, 0, 1.8])
    cb_b1.tick_params(labelsize=6.5, pad=0.8, length=0.8)

    # 7D: Exact 20.0x20.0 mm square ROC in pure HR+ ganitumab patients (dynamic n and AUROC from A_roc.tsv)
    roc = data("A_roc")
    n_hr = int(roc["n_hr"].dropna().iloc[0]) if ("n_hr" in roc.columns and roc["n_hr"].notna().any()) else int((u["track_1"].isin(["#2B6CB0", "#1D5CA8", "#1F77B4", "#3B82F6"])).sum())
    text(fig, 94.5, 31.4, f"HR+ patients (n = {n_hr})", ha="center", sz=6.5, c=INK)
    a_roc = ax(84.5, 33.6, 104.5, 53.6)
    a_roc._fs_square_kind = "roc"
    a_roc.set_aspect("equal", adjustable="box")
    a_roc.plot([0, 1], [0, 1], ls=":", color=G, lw=0.6)
    c_in_rows = []
    for mpref, tag_r, col_r, ls_r, yy_r in [
        ("HR+ RPPA", "RPPA",     "#6D28D9", "-", 0.28),
        ("HR+ SCP",  "Reversal", R,         "-", 0.17),
        ("HR+ mRNA", "mRNA",     "#64748B", "-", 0.06),
    ]:
        sub = roc[roc["method"].astype(str).str.startswith(mpref)].sort_values(["fpr", "tpr"])
        if len(sub) == 0:
            raise ValueError(f"Missing ROC curve matching prefix: {mpref}")
        av = float(sub["auroc"].dropna().iloc[0]) if ("auroc" in sub.columns and sub["auroc"].notna().any()) else float(_sk_auc(sub.fpr, sub.tpr))
        a_roc.plot(sub.fpr, sub.tpr, color=col_r, ls=ls_r, lw=1.15)
        c_in_rows.append((f"{tag_r} {av:.3f}", col_r, ls_r, yy_r))
    a_roc.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    a_roc.set_ylabel("Sensitivity", fontsize=6.5, labelpad=1.0)
    a_roc.set_xlabel("1 − specificity", fontsize=6.5, labelpad=0.8)
    for txt_r, col_r, ls_r, yy_r in c_in_rows:
        a_roc.plot([0.28, 0.37], [yy_r, yy_r], color=col_r, ls=ls_r, lw=1.15, transform=a_roc.transAxes, zorder=5)
        a_roc.text(0.39, yy_r, txt_r, ha="left", va="center", transform=a_roc.transAxes, fontsize=6.5, color=INK, zorder=5)

    # 7E: Dual 20.0x20.0 mm 2D Conditional pCR % Contours (dynamic n from Fig7a_ISPY2_Ganitumab_PerPatient)
    pt_a = data("Fig7a_ISPY2_Ganitumab_PerPatient").dropna(subset=["scp2000_z", "rppa_pigf1r_z", "igf1r_mrna_z", "pcr"]).copy()
    q = data("Fig7a_ISPY2_3Way_Quadrants")
    q = q[q.arm.str.contains("Ganitumab", regex=False)].copy()
    def _qpct(df_sub, pref):
        return float(df_sub[df_sub.quadrant.str.startswith(pref)].iloc[0].pcr_rate_pct)
    gx, gy = np.mgrid[-2.3:2.3:60j, -2.3:2.3:60j]
    pcr_cmap = LinearSegmentedColormap.from_list("pcr_prob", ["#EEF2F7", "#F8FAFC", "#FECDD3", "#F43F5E", "#9F1239"])
    text(fig, 148.8, 31.2, f"I-SPY2 RPPA-paired (n = {len(pt_a)})", ha="center", sz=6.5, c=INK)
    for idx_q, (xcol, q_ttl, qx0, qx1, q_sub) in enumerate([
        ("scp2000_z",    "Reversal", 125.8, 145.3, q[q.three_way_scheme.str.contains("Predicted")]),
        ("igf1r_mrna_z", "IGF1R mRNA",    152.3, 171.8, q[q.three_way_scheme.str.contains("mRNA")]),
    ]):
        aq = ax(qx0, 33.1, qx1, 52.6)
        aq.set_aspect("equal", adjustable="box")
        xv = np.clip(pt_a[xcol].to_numpy(float), -2.2, 2.2)
        yv = np.clip(pt_a["rppa_pigf1r_z"].to_numpy(float), -2.2, 2.2)
        pcr_m = pt_a["pcr"].to_numpy(int) == 1
        bw = 0.95
        dx_g = gx[:, :, None] - xv[None, None, :]
        dy_g = gy[:, :, None] - yv[None, None, :]
        W_g = np.exp(-0.5 * (dx_g * dx_g + dy_g * dy_g) / (bw * bw))
        p_surf = 100.0 * (W_g * pcr_m[None, None, :].astype(float)).sum(axis=2) / np.maximum(W_g.sum(axis=2), 1e-9)
        aq.contourf(gx, gy, p_surf, levels=np.linspace(5, 42, 9), cmap=pcr_cmap, extend="both", alpha=0.88, zorder=0)
        mx, my = float(np.median(xv)), float(np.median(yv))
        aq.axvspan(mx - 0.03, mx + 0.03, color="#64748B", alpha=0.45, lw=0, zorder=2); aq.axhspan(my - 0.03, my + 0.03, color="#64748B", alpha=0.45, lw=0, zorder=2)
        aq.scatter(xv[~pcr_m], yv[~pcr_m], s=3.5, fc="#64748B", ec="none", alpha=0.45, zorder=3)
        aq.scatter(xv[pcr_m], yv[pcr_m], s=7.0, fc=R, ec="none", alpha=0.95, zorder=4)
        p_hh = _qpct(q_sub, "High Bulk & High"); p_lh = _qpct(q_sub, "Low Bulk & High")
        p_hl = _qpct(q_sub, "High Bulk & Low");  p_ll = _qpct(q_sub, "Low Bulk & Low")
        aq.text(0.97, 0.96, f"{p_hh:.0f}%", ha="right", va="top", transform=aq.transAxes, fontsize=6.5, fontweight="normal", color="white" if idx_q == 0 else INK, zorder=5)
        aq.text(0.05, 0.96, f"{p_lh:.0f}%", ha="left",  va="top", transform=aq.transAxes, fontsize=6.5, fontweight="normal", color=INK, zorder=5)
        aq.text(0.96, 0.04, f"{p_hl:.0f}%", ha="right", va="bottom", transform=aq.transAxes, fontsize=6.5, fontweight="normal", color=INK, zorder=5)
        aq.text(0.05, 0.04, f"{p_ll:.0f}%", ha="left",  va="bottom", transform=aq.transAxes, fontsize=6.5, fontweight="normal", color=INK, zorder=5)
        aq.set_xlim(-2.3, 2.3); aq.set_ylim(-2.3, 2.3)
        aq.set_xticks([-2, 2]); aq.set_yticks([-2, 2] if idx_q == 0 else [])
        if idx_q == 0:
            aq.set_ylabel("RPPA (z)", fontsize=6.5, labelpad=0.6)
        else:
            aq.spines["left"].set_visible(False)
        aq.set_xlabel(q_ttl, fontsize=6.5, labelpad=1.0)

    # ROW 3: Panels F (277 complete multi-omic WT-EGFR 4-layer heatmap) + G (CCLE/MCLP RPPA & CRISPR forest)
    # ==========================================================================
    d1 = data("Fig7c_D1_WT_Line_Scores", panel_let="F", optional=_allow_placeholder)
    rppa_d1 = data("Fig7c_D1_RPPA_Validation")
    cr_df = _verified_tsv(
        "H_egfr_wt_crispr_chain",
        "FigS18/data/FigS19_EGFR_WT_CRISPR_Chain.tsv",
        None,
        panel_id="FigS19_EGFR_WT_CRISPR_Chain",
    )
    if d1 is not None:
        drug_cols = ["lnIC50_sapitinib","lnIC50_erlotinib","lnIC50_lapatinib","lnIC50_gefitinib","lnIC50_afatinib","lnIC50_osimertinib","lnIC50_dasatinib","lnIC50_bosutinib"]
        lig_cols = ["expr_AREG","expr_TGFA","expr_BTC"]
        dep_cols = ["dep_EGFR","dep_ERBB2","dep_ERBB3"]
        d1_c = d1.dropna(subset=["EGFR_HER_Y","EGFR_HER_mRNA"] + lig_cols + dep_cols + drug_cols).sort_values("EGFR_HER_Y", kind="mergesort").reset_index(drop=True)
        n_c = len(d1_c)
        hi_cut = int((d1_c["EGFR_HER_Y"] < 1.25).sum()) - 0.5

        def _zclip(arr, flip=False):
            v = arr.astype(float)
            if flip: v = -v
            s = float(np.std(v))
            return np.clip((v - float(np.mean(v))) / (s if s > 1e-8 else 1.0), -2.0, 2.0)

        text(fig, 19.5, 60.4, f"EGFR/ERBB2-WT models (n = {n_c})", ha="left", sz=6.5, c=INK)

        # Top track: Pred. p-EGFR gradient (Row 3 left: 19.5..102.5)
        a_top2 = ax(19.5, 62.6, 102.5, 65.8)
        m_top2 = _zclip(d1_c["EGFR_HER_Y"].to_numpy())[None, :]
        im_f = a_top2.imshow(m_top2, cmap=_jdiv, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        a_top2.axvline(hi_cut, c="#0F172A", ls="--", lw=0.7)
        a_top2.set_yticks([0], ["Pred. p-EGFR"])
        a_top2.set_xticks([]); a_top2.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
        for sp in a_top2.spines.values(): sp.set_visible(False)

        # Layer 1: Autocrine ligands (AREG, TGFA, BTC)
        a_lig = ax(19.5, 66.4, 102.5, 70.6)
        m_lig = np.vstack([_zclip(d1_c[c].to_numpy()) for c in lig_cols])
        a_lig.imshow(m_lig, cmap=_jdiv, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        a_lig.axvline(hi_cut, c="#0F172A", ls="--", lw=0.7)
        for k in (0.5, 1.5): a_lig.axhline(k, c="white", lw=0.4)
        a_lig.set_yticks([1.0], ["Ligands (3)"])
        a_lig.set_xticks([]); a_lig.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
        for sp in a_lig.spines.values(): sp.set_visible(False)

        # Layer 2: CRISPR survival dependency (-Chronos: EGFR, ERBB2, ERBB3)
        a_dep = ax(19.5, 71.2, 102.5, 74.3)
        m_dep = np.vstack([_zclip(d1_c[c].to_numpy(), flip=True) for c in dep_cols])
        a_dep.imshow(m_dep, cmap=_jdiv, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        a_dep.axvline(hi_cut, c="#0F172A", ls="--", lw=0.7)
        for k in (0.5, 1.5): a_dep.axhline(k, c="white", lw=0.4)
        a_dep.set_yticks([1.0], ["CRISPR dep. (3)"])
        a_dep.set_xticks([]); a_dep.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
        for sp in a_dep.spines.values(): sp.set_visible(False)

        # Layer 3: 8 targeted drug sensitivities (-ln IC50 z-score: 6 EGFR/HER + 2 SFK)
        a_drg = ax(19.5, 74.8, 102.5, 83.2)
        m_drg = np.vstack([_zclip(d1_c[c].to_numpy(), flip=True) for c in drug_cols])
        a_drg.imshow(m_drg, cmap=_jdiv, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        a_drg.axvline(hi_cut, c="#0F172A", ls="--", lw=0.7)
        a_drg.axhline(5.5, c="white", lw=1.1)
        a_drg.set_yticks([2.5, 6.5], ["EGFRi (6)", "SFKi (2)"])
        a_drg.set_xticks([]); a_drg.tick_params(axis="y", length=0, labelsize=6.5, pad=1.2)
        for sp in a_drg.spines.values(): sp.set_visible(False)

        cb_f = ax(103.3, 66.6, 104.4, 78.8)
        fig.colorbar(im_f, cax=cb_f, orientation="vertical", ticks=[-2, 0, 2])
        cb_f.tick_params(labelsize=6.5, pad=0.7, length=0.6)
        text(fig, 103.85, 65.4, "Z", ha="center", sz=6.5)
    else:
        _placeholder_box(ax(19.5, 62.6, 102.5, 83.2), "Companion table:\nFig7c_D1_WT_Line_Scores.tsv\n(unpack Source Data)")

    # 7G Left (Row 3): Dual-cohort mRNA-adjusted RPPA validation (CCLE & MCLP positive sites)
    rppa_sel = [
        ("CCLE_RPPA", "HER2_pY1248_Caution", "HER2 pY1248"),
        ("CCLE_RPPA", "Shc_pY317",           "Shc pY317"),
        ("CCLE_RPPA", "EGFR_pY1068_Caution", "EGFR pY1068"),
        ("MCLP_RPPA", "HER2_pY1248",         "HER2 pY1248"),
        ("MCLP_RPPA", "EGFR_pY1068",         "EGFR pY1068"),
    ]
    fig.add_artist(Line2D([121.0/174],[1-60.4/225],transform=fig.transFigure,marker="o",ms=3.5,mfc=R,mec="white",mew=0.35,ls="none"))
    text(fig, 122.5, 60.4, "CCLE", sz=6.5)
    fig.add_artist(Line2D([132.5/174],[1-60.4/225],transform=fig.transFigure,marker="o",ms=3.5,mfc=V,mec="white",mew=0.35,ls="none"))
    text(fig, 134.0, 60.4, "MCLP", sz=6.5)
    a_rp = ax(124.5, 62.2, 144.5, 79.8)
    a_rp.axvline(0.0, color=G, ls="--", lw=0.6, zorder=1)
    rp_lbls = []
    for ri, (pan_k, ab_k, disp_k) in enumerate(rppa_sel):
        rr = rppa_d1[(rppa_d1.panel == pan_k) & (rppa_d1.antibody == ab_k)].iloc[0]
        rho_v = float(rr.partial_rho_adj_mRNA)
        se_z = 1.0 / np.sqrt(max(float(rr.n) - 4.0, 3.0))
        z0 = float(np.arctanh(np.clip(rho_v, -0.99, 0.99)))
        lo_r, hi_r = float(np.tanh(z0 - 1.96 * se_z)), float(np.tanh(z0 + 1.96 * se_z))
        col_rp = R if pan_k == "CCLE_RPPA" else V
        if ri % 2 == 1: a_rp.axhspan(ri - 0.48, ri + 0.48, color="#F8FAFC", zorder=0)
        a_rp.plot([lo_r, hi_r], [ri, ri], color=col_rp, lw=0.95, zorder=3)
        a_rp.scatter([rho_v], [ri], s=14.0, fc=col_rp, ec="white", lw=0.35, zorder=4)
        rp_lbls.append(disp_k)
    a_rp.set_yticks(range(len(rp_lbls)), rp_lbls)
    a_rp.set_ylim(len(rp_lbls) - 0.5, -0.5)
    a_rp.set_xlim(-0.05, 0.68); a_rp.set_xticks([0, 0.3, 0.6])
    a_rp.tick_params(axis="y", length=0, pad=1.0, labelsize=6.5)
    a_rp.set_xlabel("RPPA partial ρ", fontsize=6.5, labelpad=0.6)

    # 7G Right (Row 3): Full-cohort CRISPR survival dependency rate
    fig.add_artist(Line2D([152.5/174],[1-60.4/225],transform=fig.transFigure,marker="o",ms=3.5,mfc=R,mec=R,mew=0.65,ls="none"))
    text(fig, 154.0, 60.4, "High", sz=6.5)
    fig.add_artist(Line2D([162.5/174],[1-60.4/225],transform=fig.transFigure,marker="o",ms=3.4,mfc="white",mec="#64748B",mew=0.75,ls="none"))
    text(fig, 164.0, 60.4, "Low", sz=6.5)
    a_cr = ax(155.5, 62.2, 171.8, 79.8)
    cr_rows = [("EGFR", "EGFR"), ("ERBB2", "ERBB2"), ("ERBB3", "ERBB3")]
    for ci, (cg, clbl) in enumerate(cr_rows):
        if ci % 2 == 1: a_cr.axhspan(ci - 0.48, ci + 0.48, color="#F8FAFC", zorder=0)
        cr_r = cr_df[(cr_df.module == "EGFR_HER") & (cr_df.dep_gene == cg)].iloc[0]
        _n_rest = float(cr_r["n_rest"]) if ("n_rest" in cr_r.index and pd.notna(cr_r["n_rest"])) else 249.0
        _n_high = float(cr_r["n_high"]) if ("n_high" in cr_r.index and pd.notna(cr_r["n_high"])) else 34.0
        for frac_v, n_v, col_v, fc_v in [
            (float(cr_r.frac_dep_lt_m05_rest), _n_rest, "#64748B", "white"),
            (float(cr_r.frac_dep_lt_m05_high), _n_high, R,         R),
        ]:
            se_p = np.sqrt(max(frac_v * (1.0 - frac_v) / n_v, 1e-6))
            lo_p, hi_p = max(0.0, (frac_v - 1.96 * se_p) * 100.0), min(100.0, (frac_v + 1.96 * se_p) * 100.0)
            a_cr.plot([lo_p, hi_p], [ci, ci], color=col_v, lw=0.95, zorder=3)
            a_cr.scatter([frac_v * 100.0], [ci], s=14.0, fc=fc_v, ec=col_v, lw=0.8, zorder=4)
    a_cr.set_yticks([0, 1, 2], [c[1] for c in cr_rows])
    a_cr.set_ylim(2.55, -0.55); a_cr.set_xlim(0, 78); a_cr.set_xticks([0, 30, 60])
    a_cr.tick_params(axis="y", length=0, pad=1.0, labelsize=6.5)
    a_cr.set_xlabel("CRISPR dep. (%)", fontsize=6.5, labelpad=0.6)

    # 7D Left: 23-patient Healthy -> MPE -> TEN clinical skin biopsy heatmap
    skin=data("Fig7b_SJSTEN_PerSample_Grad")
    skin=skin[skin.severity_cohort=="GSE297863_Bulk_Skin_Healthy_MPE_TEN"].sort_values("severity_rank",kind="stable")
    cols=["jak_mrna_z","pred_jakstat_phospho_z","pred_stat1_s727_z","pred_stat5b_y699_z","pred_ripk1_s320_z","pred_tbk1_s172_z","pred_mlkl_s358_z"]
    if len(skin)!=23 or skin[cols].isna().any().any():raise ValueError("Check skin cohort")
    div_rich=LinearSegmentedColormap.from_list("div_rich",["#103778","#2E75B6","#F8FAFC","#E64848","#8B0A2B"])
    a=ax(16.0,91.0,51.0,108.5)
    im_c1=a.imshow(skin[cols].to_numpy().T,cmap=div_rich,vmin=-1.5,vmax=1.5,aspect="auto",interpolation="nearest")
    a.set_yticks(range(7),["JAK mRNA","JAK–STAT","STAT1 S727","STAT5B Y699","RIPK1 S320","TBK1 S172","MLKL S358"])
    a.set_xticks([])
    a.tick_params(length=0,labelsize=6.5,pad=1.5)
    for sp in a.spines.values():sp.set_visible(False)
    for n in range(6):a.axhline(n+.5,c="white",lw=.5)
    a.axhline(0.5,c="white",lw=1.1)
    a_st=ax(16.0,89.6,51.0,90.6)
    a_st.set_xlim(0,len(skin));a_st.set_ylim(0,1);a_st.set_axis_off()
    offset=0
    for k,(stage,g) in enumerate(skin.groupby("severity_stage",sort=False)):
        a_st.add_patch(Rectangle((offset,0),len(g),1.0,fc=[B,"#E08A2E",R][k],ec="white",lw=.5))
        center=16.0+35.0*(offset+len(g)*.5)/len(skin)
        text(fig,center,88.2,stage.replace("Healthy_Skin","Healthy"),[B,"#D97706",R][k],True,ha="center")
        offset+=len(g)
        if offset<len(skin):a.axvline(offset-.5,c="white",lw=1.2)
    text(fig,33.5,111.2,f"Skin biopsies (n = {len(skin)})",ha="center",sz=6.5)
    cb=ax(51.8,92.0,52.9,106.5)
    fig.colorbar(im_c1,cax=cb,orientation="vertical",ticks=[-1.5,0,1.5])
    cb.tick_params(labelsize=6.5,pad=0.8,length=.6)
    text(fig,52.35,90.6,"Z",ha="center",sz=6.5)

    # 7J: Independent Human TEN Proteomics (10,273 features across Skin MS + Spatial CK+/CD45+ DVP)
    prot=data("Fig7d_TEN_Proteomics_PerFeature")
    from matplotlib.colors import to_rgba as _to_rgba_g
    a=ax(68.5,91.0,97.5,108.5)
    a.axhline(0.0,color=G,ls="--",lw=0.6,zorder=1)
    p_mods=[("Skin MS","TEN\nMS"),("DVP CK+","CK+\nDVP"),("DVP CD45+","CD45+\nDVP")]
    rng_g=np.random.default_rng(7)
    for mi,(mkey,_) in enumerate(p_mods):
        if mi%2==1:
            a.axvspan(mi-0.48,mi+0.48,color="#F8FAFC",zorder=0)
        sub_m=prot[prot.modality==mkey]
        v_bg=sub_m[sub_m.feature_group=="Bg."]["pred_shift_z"].to_numpy(float)
        v_hi=sub_m[sub_m.feature_group!="Bg."]["pred_shift_z"].to_numpy(float)
        for pos_p,vals_p,col_p in [(mi-0.19,v_bg,"#64748B"),(mi+0.19,v_hi,R)]:
            a.boxplot(
                [vals_p],positions=[pos_p],widths=0.30,patch_artist=True,showfliers=False,
                whis=(5,95),manage_ticks=False,zorder=3,
                boxprops=dict(facecolor=_to_rgba_g(col_p,0.28),edgecolor=col_p,linewidth=0.8),
                medianprops=dict(color=col_p,linewidth=1.3),
                whiskerprops=dict(color=col_p,linewidth=0.7),
                capprops=dict(color=col_p,linewidth=0.7),
            )
        jit_g=rng_g.uniform(-0.07,0.07,size=len(v_hi))
        a.scatter(mi+0.19+jit_g,np.clip(v_hi,-2.2,4.4),s=4.0,fc=R,ec="none",alpha=0.75,zorder=4)
    a.set_xticks([0,1,2],[lbl for _,lbl in p_mods])
    a.set_xlim(-0.55,2.55); a.set_ylim(-2.2,4.6); a.set_yticks([-2,0,2,4])
    a.set_ylabel("TEN shift (Z)",fontsize=6.5,labelpad=1.0)
    key(fig,68.5,88.2,[("Background","#64748B",16.5),("JAK–IFN",R,12.5)])

    # 7K Left & Right: Tahoe-100M 361-drug scatter + JAKi ROC (20.0x20.0 mm squares)
    df=data("D_tahoe")
    a=ax(113.5,90.2,133.5,110.2)
    a._fs_square_kind="scatter"
    a.set_aspect("equal",adjustable="box")
    a.plot([0,1],[0,1],ls=":",color=G,lw=.6)
    others=df[df.category!="JAKi"]
    a.scatter(others.x,others.y,s=5.0,color="#879FBB",edgecolors="white",lw=.18,alpha=.76)
    hits=df[df.category=="JAKi"].set_index("drug",verify_integrity=True)
    markers=[("Tofacitinib",R,"o"),("Fedratinib",V,"D"),("Filgotinib",T,"^")]
    if set(hits.index)!={x[0] for x in markers}:raise ValueError("Check JAK inhibitor set")
    h_leg_pos=[(111.0,86.3),(126.5,86.3),(111.0,88.6)]
    for j,(name,c,mark) in enumerate(markers):
        z=hits.loc[name]
        a.scatter(z.x,z.y,s=20,marker=mark,fc=c,ec="white",lw=.55,zorder=4)
        gx_m,gy_m=h_leg_pos[j]
        fig.add_artist(Line2D([gx_m/174],[1-gy_m/225],transform=fig.transFigure,marker=mark,ms=3.5,mew=0,color=c))
        text(fig,gx_m+1.2,gy_m,name,sz=6.5)
    a.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xticks=[0,.5,1],yticks=[0,.5,1])
    a.set_xlabel(f"RNA reversal (%, n = {len(df)})",fontsize=6.5,labelpad=0.8)
    a.set_xticklabels(["0","50","100"])
    a.set_yticklabels(["0","50","100"])
    a.set_ylabel("Phospho (%)",fontsize=6.5,labelpad=1.0)

    a=ax(150.2,90.2,170.2,110.2)
    a._fs_square_kind="roc"
    a.set_aspect("equal",adjustable="box")
    a.plot([0,1],[0,1],color=G,ls=":",lw=.6)
    y_jaki=df.category.eq("JAKi")
    d_specs=[("y",V,"-","Skin phospho"),("kc_scp",V,"--","KC phospho"),("x","#64748B","-","Skin RNA"),("kc_rna","#64748B","--","KC RNA")]
    for j,(name,c,ls,lbl) in enumerate(d_specs):
        x,y,_=roc_curve(y_jaki,df[name])
        av=float(_sk_roc_auc(y_jaki,df[name]))
        a.step(x,y,where="post",color=c,ls=ls,lw=1.05)
        yy_h=0.42-j*0.12
        a.plot([0.03,0.09],[yy_h,yy_h],color=c,ls=ls,lw=1.1,transform=a.transAxes,zorder=6)
        a.text(0.105,yy_h,f"{lbl} {av:.3f}",ha="left",va="center",transform=a.transAxes,fontsize=6.5,color=INK,
               bbox=dict(fc="white",ec="none",alpha=0.92,pad=0.15),zorder=6)
    a.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1])
    a.set_xlabel("1 − specificity",fontsize=6.5,labelpad=0.8)
    a.set_ylabel("JAKi sensitivity",fontsize=6.5,labelpad=0.8)

    # Row 5: Panel F - KM-first clinical validation
    _eq_df = data("E_quad", optional=_allow_placeholder)
    eq = _eq_df.set_index("item") if _eq_df is not None else None
    pc = data("Fig7e_18Cohorts_PerCohort")
    pl = data("Fig7e_18Cohorts_Pooled").set_index("cohort_stratum")

    _inf_hr = None
    _inf_lo = None
    _inf_hi = None
    _inf_ne = "63 (OR)"
    _pm_ref = _resolve_table_path("Fig7f_PDXE_Infigratinib_PerModel", panel_id="Fig7f_PDXE_Infigratinib_PerModel")
    if _pm_ref is not None:
        _pm63 = _read_ref(_pm_ref)
        _inf_hr = float(_pm63["veh_or_per_sd"].iloc[0])
        _inf_lo = float(_pm63["veh_or_ci95_lo"].iloc[0])
        _inf_hi = float(_pm63["veh_or_ci95_hi"].iloc[0])
        _inf_ne = f"{len(_pm63)} (OR)"
    else:
        _d21_ref = _resolve_table_path("D_forest", fallback_rel="FigS21/data/D_forest.tsv")
        if _d21_ref is not None:
            _d21 = _read_ref(_d21_ref).set_index("item")
            if "PDXE Infigratinib" in _d21.index:
                _inf_hr = float(_d21.loc["PDXE Infigratinib", "hr"])
                _inf_lo = float(_d21.loc["PDXE Infigratinib", "lo"])
                _inf_hi = float(_d21.loc["PDXE Infigratinib", "hi"])
                _inf_ne = "63 (OR)"
        if _inf_hr is None and not _allow_placeholder:
            raise FileNotFoundError(
                "Missing Fig7f_PDXE_Infigratinib_PerModel (and fallback FigS21/data/D_forest.tsv)"
            )

    def _pl_ne(stratum_key):
        rw_p = pl.loc[stratum_key]
        return f"{int(rw_p['n_patients']):,} ({int(rw_p['n_events'])})"

    km_df = data("H_km_discordant", panel_let="L", optional=_allow_placeholder)
    sun_km = data("H_km_sunitinib_514", panel_let="L", optional=_allow_placeholder)
    av3 = ax(14.5, 122.0, 35.5, 143.0)
    if sun_km is not None:
        _n_sun = int(sun_km["n_total"].dropna().iloc[0]) if ("n_total" in sun_km.columns and sun_km["n_total"].notna().any()) else int(pl.loc["Prospective_3_Sunitinib_Monotherapy_Arms", "n_patients"])
        for g_v,c_v in [("V3_High",R),("V3_Low","#64748B")]:
            sv=sun_km[sun_km.group==g_v].sort_values("time_m")
            av3.step(sv.time_m,sv.surv,where="post",color=c_v,lw=1.15,zorder=3)
        av3.set_xlim(0,24); av3.set_ylim(0,1.08)
        av3.set_yticks([0.0,0.5,1.0]); av3.set_yticklabels(["0","50","100"]); av3.set_xticks([0,12,24])
        av3.set_ylabel("PFS (%)",fontsize=6.5,labelpad=0.8); av3.set_xlabel("Months",fontsize=6.5,labelpad=0.6)
        text(fig,25.0,119.3,f"3 RCC sunitinib cohorts\np-VEGFR3 (n = {_n_sun})",ha="center",sz=6.5,c=INK)
        _v3_sub = sun_km.loc[sun_km["group"] == "V3_High"]; av3.text(0.96,0.95,_fmt_hr_p(_v3_sub["cohort_cox_hr"].dropna().iloc[0], _v3_sub["cohort_logrank_p"].dropna().iloc[0]),ha="right",va="top",transform=av3.transAxes,fontsize=6.5,color=R)
        for klbl,kcol,kyy in [("High",R,0.65),("Low","#64748B",0.53)]:
            av3.plot([0.58,0.69],[kyy,kyy],color=kcol,lw=1.25,transform=av3.transAxes,zorder=5)
            av3.text(0.72,kyy,klbl,ha="left",va="center",transform=av3.transAxes,fontsize=6.5,color=INK,zorder=5)
    else:
        _placeholder_box(av3, "Companion KM:\nH_km_sunitinib_514.tsv")

    # KM 2: Low p-VEGFR3 despite high FLT4 mRNA (n = 92): combination vs sunitinib PFS
    acmb = ax(43.5, 122.0, 64.5, 143.0)
    if km_df is not None and eq is not None and "RNA-Hi / Pho-Lo" in eq.index:
        sub_c=km_df[km_df.group=="High_RNA_Low_pVEGFR3"]
        for arm_lbl,col_k in [("Combo",R),("Sunitinib","#64748B")]:
            ak_s=sub_c[sub_c.arm==arm_lbl].sort_values("time_m")
            acmb.step(ak_s.time_m,ak_s.surv,where="post",color=col_k,lw=1.15,zorder=3)
        acmb.set_xlim(0,24); acmb.set_ylim(0,1.08)
        acmb.set_yticks([0.0,0.5,1.0]); acmb.set_yticklabels([]); acmb.set_xticks([0,12,24])
        acmb.set_xlabel("Months",fontsize=6.5,labelpad=0.6)
        _eq_rw=eq.loc['RNA-Hi / Pho-Lo']
        _n_disc = str(_eq_rw['nev']).split('/')[0].strip() if ('nev' in _eq_rw.index and pd.notna(_eq_rw['nev'])) else "92"
        text(fig,54.0,119.3,f"FLT4-high / p-VEGFR3-low\n(n = {_n_disc})",ha="center",sz=6.5,c=INK)
        _eq_p=float(_eq_rw['p_val']) if ('p_val' in _eq_rw.index and pd.notna(_eq_rw['p_val'])) else np.nan
        _eq_txt=_fmt_hr_p(_eq_rw['hr'], _eq_p) if np.isfinite(_eq_p) else f"HR = {float(_eq_rw['hr']):.2f}"
        acmb.text(0.96,0.95,_eq_txt,ha="right",va="top",transform=acmb.transAxes,fontsize=6.5,color=R)
        for klbl,kcol,kyy in [("Combo",R,0.65),("Sunitinib","#64748B",0.53)]:
            acmb.plot([0.45,0.56],[kyy,kyy],color=kcol,lw=1.25,transform=acmb.transAxes,zorder=5)
            acmb.text(0.59,kyy,klbl,ha="left",va="center",transform=acmb.transAxes,fontsize=6.5,color=INK,zorder=5)
    else:
        _placeholder_box(acmb, "Companion KM:\nH_km_discordant.tsv")

    # KM 3: Joint p-VEGFR3 / p-FGFR1 2-receptor stratification across 3 sunitinib cohorts (n = 514)
    asun = ax(72.5, 122.0, 93.5, 143.0)
    if sun_km is not None:
        for g_k,c_k in [("Sensitive",R),("Resistant","#64748B")]:
            sk=sun_km[sun_km.group==g_k].sort_values("time_m")
            asun.step(sk.time_m,sk.surv,where="post",color=c_k,lw=1.15,zorder=3)
        asun.set_xlim(0,24); asun.set_ylim(0,1.08)
        asun.set_yticks([0.0,0.5,1.0]); asun.set_yticklabels([]); asun.set_xticks([0,12,24])
        asun.set_xlabel("Months",fontsize=6.5,labelpad=0.6)
        text(fig,83.0,119.3,"3 RCC sunitinib cohorts\np-VEGFR3 − p-FGFR1",ha="center",sz=6.5,c=INK)
        _sn_sub = sun_km.loc[sun_km["group"] == "Sensitive"]; asun.text(0.96,0.95,_fmt_hr_p(_sn_sub["cohort_cox_hr"].dropna().iloc[0], _sn_sub["cohort_logrank_p"].dropna().iloc[0]),ha="right",va="top",transform=asun.transAxes,fontsize=6.5,color=R)
        for klbl,kcol,kyy in [("High",R,0.65),("Low","#64748B",0.53)]:
            asun.plot([0.58,0.69],[kyy,kyy],color=kcol,lw=1.25,transform=asun.transAxes,zorder=5)
            asun.text(0.72,kyy,klbl,ha="left",va="center",transform=asun.transAxes,fontsize=6.5,color=INK,zorder=5)
    else:
        _placeholder_box(asun, "Companion KM:\nH_km_sunitinib_514.tsv")

    # 7M: Expanded 8-row p-FGFR1 bypass resistance forest plot + right-aligned n (events) at x=171.8
    jav_s = pc[(pc.study_name == "JAVELIN Renal 101") & (pc.regimen == "Sunitinib")].iloc[0]
    imm_s = pc[(pc.study_name == "IMmotion150") & (pc.regimen == "Sunitinib")].iloc[0]
    f_rows = [
        ("JAVELIN Sunitinib",      jav_s.fgfr1_4site_hr_per_sd, jav_s.fgfr1_4site_ci95_lo, jav_s.fgfr1_4site_ci95_hi, R, 0, f"{int(jav_s.n_patients)} ({int(jav_s.n_events)})"),
        ("IMmotion Sunitinib",     imm_s.fgfr1_4site_hr_per_sd, imm_s.fgfr1_4site_ci95_lo, imm_s.fgfr1_4site_ci95_hi, R, 0, f"{int(imm_s.n_patients)} ({int(imm_s.n_events)})"),
        ("3 sunitinib cohorts",    pl.loc["Prospective_3_Sunitinib_Monotherapy_Arms","fgfr1_4site_re_hr"], pl.loc["Prospective_3_Sunitinib_Monotherapy_Arms","fgfr1_4site_re_ci95_lo"], pl.loc["Prospective_3_Sunitinib_Monotherapy_Arms","fgfr1_4site_re_ci95_hi"], R, 1, _pl_ne("Prospective_3_Sunitinib_Monotherapy_Arms")),
        ("5 ccRCC anti-VEGF",      pl.loc["Prospective_5_ccRCC_AntiVEGF_Arms","fgfr1_4site_re_hr"], pl.loc["Prospective_5_ccRCC_AntiVEGF_Arms","fgfr1_4site_re_ci95_lo"], pl.loc["Prospective_5_ccRCC_AntiVEGF_Arms","fgfr1_4site_re_ci95_hi"], R, 1, _pl_ne("Prospective_5_ccRCC_AntiVEGF_Arms")),
        ("9 Anti-VEGF (no chemo)", pl.loc["Pure_9_AntiVEGF_NoChemo_Cohorts","fgfr1_4site_re_hr"], pl.loc["Pure_9_AntiVEGF_NoChemo_Cohorts","fgfr1_4site_re_ci95_lo"], pl.loc["Pure_9_AntiVEGF_NoChemo_Cohorts","fgfr1_4site_re_ci95_hi"], R, 1, _pl_ne("Pure_9_AntiVEGF_NoChemo_Cohorts")),
        ("18 anti-VEGF total",     pl.loc["All_18_NonFGFR_AntiVEGF_Cohorts","fgfr1_4site_re_hr"], pl.loc["All_18_NonFGFR_AntiVEGF_Cohorts","fgfr1_4site_re_ci95_lo"], pl.loc["All_18_NonFGFR_AntiVEGF_Cohorts","fgfr1_4site_re_ci95_hi"], R, 1, _pl_ne("All_18_NonFGFR_AntiVEGF_Cohorts")),
    ]
    if _inf_hr is not None:
        f_rows.append(("Infigratinib PDX", _inf_hr, _inf_lo, _inf_hi, T, 1, _inf_ne))
    f_rows.append(
        ("7 non-VEGF (ctrl)",      pl.loc["Negative_Control_7_NonAntiVEGF_Cohorts","fgfr1_4site_re_hr"], pl.loc["Negative_Control_7_NonAntiVEGF_Cohorts","fgfr1_4site_re_ci95_lo"], pl.loc["Negative_Control_7_NonAntiVEGF_Cohorts","fgfr1_4site_re_ci95_hi"], "#64748B", 0, _pl_ne("Negative_Control_7_NonAntiVEGF_Cohorts")),
    )
    f_df = pd.DataFrame([{"item":r0,"hr":float(r1),"lo":float(r2),"hi":float(r3),"color":r4,"pool":r5,"ne":r6} for r0,r1,r2,r3,r4,r5,r6 in f_rows])
    text(fig, 142.5, 117.3, "FGFR1 signaling & response", ha="center", sz=6.5, c=INK)
    text(fig, 171.8, 119.8, "n (events)", ha="right", sz=6.5, c=INK)
    e = ax(128.0, 121.5, 157.5, 144.0)
    intervals(e, f_df, (0.15, 2.2), [0.25, 0.5, 1, 2], "p-FGFR1 HR / OR")
    e.axhline(5.5, color="#CBD5E1", lw=0.65, ls="--", zorder=0)
    for ri, rr_k in f_df.iterrows():
        if ri % 2 == 1:
            e.axhspan(ri - 0.48, ri + 0.48, color="#F8FAFC", zorder=-1)
        e.text(1.485, ri, rr_k["ne"], ha="right", va="center", transform=e.get_yaxis_transform(), fontsize=6.5, color="#475569")

    # 7F-1: Single-cell UMAP (n=6,048 ccRCC ECs) colored by p-Y1230/31 with Tip-EC and Venous/LEC KDE contours
    import os as _os2
    from pathlib import Path as _Path2
    _rel_sc_npz = "experiments/bulk/flt4_visium_spatial_20261213/external_public_probe/li2022_mendeley/li2022_sc_ec_6048_v2_decoded.npz"
    _sc_candidates = []
    for _env_k in ("SCP2000_DATA_ROOT", "SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT"):
        _env_v = _os2.environ.get(_env_k, "").strip()
        if _env_v:
            _sc_candidates.append(_Path2(_env_v).expanduser() / _rel_sc_npz)
    _sc_candidates.append(_Path2(root) / "li2022_sc_ec_6048_v2_decoded.npz")
    sc_npz = next((_p for _p in _sc_candidates if _p.is_file()), None)
    a=ax(8.5,155.5,33.5,180.5)
    if sc_npz is None:
        a.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor="#F8FAFC")
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.5)
        a.text(0.5, 0.5, "Optional external scRNA UMAP\n(set SCP2000_DATA_ROOT)", ha="center", va="center", fontsize=6.0, color="#64748B", transform=a.transAxes)
    else:
        sc_bytes=sc_npz.read_bytes()
        if hashlib.sha256(sc_bytes).hexdigest()!="9d3125c2ba56c69420c74e981516683e03038166c133d0b13a0ec8b94d56cad9":
            raise ValueError("Changed li2022_sc_ec_6048_v2_decoded.npz")
        scd=np.load(io.BytesIO(sc_bytes),allow_pickle=True)
        u1=scd["umap1"].astype(np.float32);u2=scd["umap2"].astype(np.float32)
        ann=scd["annotation"].astype(str)
        zp_sc=scd["ptyr_knn"].astype(np.float32)
        zp_sc=(zp_sc-float(np.mean(zp_sc)))/max(float(np.std(zp_sc)),1e-6)
        ux0,ux1=float(np.percentile(u1,0.3))-1.2,float(np.percentile(u1,99.7))+1.2
        uy0,uy1=float(np.percentile(u2,0.3))-1.5,float(np.percentile(u2,99.7))+5.2
        a.set(xlim=(ux0,ux1),ylim=(uy0,uy1),xticks=[],yticks=[],facecolor="white")
        for sp in a.spines.values():sp.set_visible(False)
        # Color cells by p-Y1230/31 level (blue = low, coral-red = high)
        hi_m=zp_sc>=0.0
        a.scatter(u1[~hi_m],u2[~hi_m],s=1.15,fc="#4F79E0",ec="none",alpha=0.72,zorder=1,rasterized=True)
        a.scatter(u1[hi_m],u2[hi_m],s=1.15,fc="#F26A6A",ec="none",alpha=0.75,zorder=2,rasterized=True)
        # Overlaid crisp nested KDE contour lines: dark crimson (Tip-EC) vs dark navy (Quiescent/Venous/LEC)
        gux,guy=np.mgrid[ux0:ux1:70j, uy0:uy1:70j]
        gup=np.vstack([gux.ravel(),guy.ravel()])
        m_tip=np.isin(ann,["IGFBP3+_EC","Collagen_EC"])
        m_qui=np.isin(ann,["ACKR+_EC","IGF2+_EC","Lymphatic_EC"])
        kt=_gkde(np.vstack([u1[m_tip],u2[m_tip]]));zt=kt(gup).reshape(gux.shape)
        kq=_gkde(np.vstack([u1[m_qui],u2[m_qui]]));zq=kq(gup).reshape(gux.shape)
        a.contour(gux,guy,zt,levels=np.linspace(zt.max()*0.25,zt.max()*0.88,5),colors=["#8B0A2B"],linewidths=0.85,zorder=4)
        a.contour(gux,guy,zq,levels=np.linspace(zq.max()*0.25,zq.max()*0.88,5),colors=["#103778"],linewidths=0.85,zorder=4)
        # Minimal L-shaped UMAP1 / UMAP2 axes in bottom-left corner
        lx0=ux0+(ux1-ux0)*0.03;ly0=uy0+(uy1-uy0)*0.04
        alx=(ux1-ux0)*0.18;aly=(uy1-uy0)*0.18
        a.plot([lx0,lx0+alx],[ly0,ly0],color=INK,lw=0.85,zorder=6)
        a.plot([lx0,lx0],[ly0,ly0+aly],color=INK,lw=0.85,zorder=6)
        a.text(lx0+alx*0.62,ly0-(uy1-uy0)*0.04,"UMAP 1",ha="center",va="top",fontsize=6.5,color=INK)
        a.text(lx0-(ux1-ux0)*0.05,ly0+aly*0.62,"UMAP 2",ha="right",va="center",rotation=90,fontsize=6.5,color=INK)
        # In-plot legend inside top empty band of UMAP
        a.scatter([0.06],[0.95],s=14,marker="s",fc="#4F79E0",ec="none",transform=a.transAxes,zorder=6)
        a.text(0.12,0.95,"Low",ha="left",va="center",transform=a.transAxes,fontsize=6.5,color=INK,zorder=6)
        a.scatter([0.52],[0.95],s=14,marker="s",fc="#F26A6A",ec="none",transform=a.transAxes,zorder=6)
        a.text(0.58,0.95,"High",ha="left",va="center",transform=a.transAxes,fontsize=6.5,color=INK,zorder=6)
        a.plot([0.02,0.10],[0.85,0.85],color="#103778",lw=1.3,transform=a.transAxes,zorder=6)
        a.text(0.12,0.85,"LEC",ha="left",va="center",transform=a.transAxes,fontsize=6.5,color=INK,zorder=6)
        a.plot([0.48,0.56],[0.85,0.85],color="#8B0A2B",lw=1.3,transform=a.transAxes,zorder=6)
        a.text(0.58,0.85,"Tip-EC",ha="left",va="center",transform=a.transAxes,fontsize=6.5,color=INK,zorder=6)

    ss=data("Fig7f_FLT4_Visium_5Slides")
    if len(ss)!=5 or not ss.slide_id.is_unique:raise ValueError("Expected five paired sections")
    a=ax(46.0,158.0,72.5,179.0)
    a.axhline(0,c=G,ls="--",lw=.6,zorder=1)
    f_specs=[("flt4_rna","FLT4\nRNA"),("pvegfr3_y1230_31","Y1230/31"),("pvegfr3_6","6 sites")]
    from matplotlib.colors import to_rgba as _to_rgba
    jit=np.array([-0.045,-0.022,0.0,0.022,0.045])
    for k,(field,_) in enumerate(f_specs):
        if k%2==1:
            a.axvspan(k-0.48,k+0.48,color="#F8FAFC",zorder=0)
        v_lec=ss[field+"_lec_z"].to_numpy(float)
        v_tip=ss[field+"_tip_z"].to_numpy(float)
        for pos_b,vals_b,col_b in [(k-0.20,v_lec,T),(k+0.20,v_tip,R)]:
            a.boxplot(
                [vals_b],positions=[pos_b],widths=0.30,patch_artist=True,showfliers=False,
                whis=(0,100),manage_ticks=False,zorder=3,
                boxprops=dict(facecolor=_to_rgba(col_b,0.26),edgecolor=col_b,linewidth=0.85),
                medianprops=dict(color=col_b,linewidth=1.35),
                whiskerprops=dict(color=col_b,linewidth=0.75),
                capprops=dict(color=col_b,linewidth=0.75),
            )
            a.scatter(pos_b+jit,np.sort(vals_b),s=7.5,fc=col_b,ec="white",lw=0.35,alpha=0.92,zorder=4)
    a.set_xticks([0,1,2],[lbl for _,lbl in f_specs])
    a.set_xlim(-0.56,2.56)
    a.set_ylim(-0.42,1.05)
    a.set_yticks([-0.5,0,0.5,1.0])
    a.set_ylabel("Visium Z",fontsize=6.5)
    key(fig,49.5,153.5,[("LEC",T,11.5),("Tip-EC",R,11.5)])

    # 7P (Row 6 center-right): Multivariable Cox forest proving H&E p-Y1230/31 outperforms & reverses Bulk FLT4 mRNA
    kirc_cox = data("G_kirc_cox").copy()
    kirc_cox["color"] = [R if i == 0 else ("#0F766E" if i == 1 else "#64748B") for i in range(len(kirc_cox))]
    kirc_cox["pool"] = [1 if i == 0 else 0 for i in range(len(kirc_cox))]
    _n_kirc = int(kirc_cox["n"].dropna().iloc[0]) if ("n" in kirc_cox.columns and kirc_cox["n"].notna().any()) else 447
    text(fig, 110.5, 153.5, f"TCGA-KIRC (n = {_n_kirc})", ha="center", sz=6.5, c=INK)
    a_kirc = ax(100.0, 157.0, 121.0, 179.0)
    intervals(a_kirc, kirc_cox, (0.35, 2.5), [0.5, 1, 2], "Multivariable HR")
    for ri_k in range(len(kirc_cox)):
        if ri_k % 2 == 1:
            a_kirc.axhspan(ri_k - 0.48, ri_k + 0.48, color="#F8FAFC", zorder=-1)

    # 7G: Whole-slide WSI (+ top-left 20x H&E inset) + 960x960 20x fluorescence panels
    from matplotlib.figure import Figure as _OffFig
    from matplotlib.backends.backend_agg import FigureCanvasAgg as _OffAgg
    try:
        from render_xenium import views
        m=views()
    except (FileNotFoundError, ModuleNotFoundError):
        if not skip_missing_images:
            raise
        m=None

    def _render_roi_hires(order_r,rgb_r,sig_r,px=960,rx_arr=None,ry_arr=None,rw_v=None,rh_v=None):
        _rx=m["roi_x"] if rx_arr is None else rx_arr
        _ry=m["roi_y"] if ry_arr is None else ry_arr
        _rw=m["roi_w"] if rw_v is None else rw_v
        _rh=m["roi_h"] if rh_v is None else rh_v
        ff=_OffFig(figsize=(3.2,3.2),dpi=px/3.2,facecolor="#05070D")
        _OffAgg(ff)
        aa=ff.add_axes([0,0,1,1],facecolor="#05070D")
        aa.set(xlim=(0,_rw),ylim=(_rh,0),xticks=[],yticks=[])
        for sp in aa.spines.values():sp.set_visible(False)
        aa.scatter(_rx[order_r],_ry[order_r],s=1.55+1.45*sig_r[order_r],c=rgb_r[order_r],alpha=0.96,lw=0)
        ff.canvas.draw()
        buf=np.asarray(ff.canvas.buffer_rgba())[:,:,:3].copy()
        return buf

    panels_g=[
        ("Whole-slide H&E","he_wsi"),
        ("Whole-slide merged","comp_wsi"),
        ("20× p-VEGFR3 / CD31","roi_b"),
        ("20× p-FGFR1 / PanCK","roi_c"),
    ]
    for j,(title,mode_g) in enumerate(panels_g):
        left=14.5+j*42.1
        a=ax(left,189.2,left+31.0,220.2)
        a.set(xticks=[],yticks=[])
        for sp in a.spines.values():sp.set_visible(False)
        text(fig,left+15.5,187.3,title,INK,True,6.55,"center")
        if m is None:
            a.set(xlim=(0,1),ylim=(0,1),facecolor="#F3F4F6")
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_color("#D1D5DB"); sp.set_linewidth(0.5)
            a.text(0.5,0.5,f"Xenium asset:\n{title}\n(set SCP_XENIUM_DIR)",
                   ha="center",va="center",fontsize=6.0,color="#6B7280",transform=a.transAxes)
            continue
        if mode_g=="he_wsi":
            a.imshow(m["he_crop"],interpolation="lanczos")
            bx,by,bw,bh=m["box_he"]
            a.add_patch(Rectangle((bx,by),bw,bh,fill=False,ec="#1E293B",lw=1.1,ls="--",zorder=5))
            bx2,by2,bw2,bh2=m["box_he2"]
            a.add_patch(Rectangle((bx2,by2),bw2,bh2,fill=False,ec="#06B6D4",lw=1.1,ls="--",zorder=5))
            x0,x1=a.get_xlim();y1,y0=a.get_ylim()
            blen=(x1-x0)*2000.0/m["wsi_um"]
            sx0=x0+(x1-x0)*0.05;sy0=y1-(y1-y0)*0.07
            a.plot([sx0,sx0+blen],[sy0,sy0],color="#0F172A",lw=1.3,solid_capstyle="butt",zorder=6)
            a.text(sx0+blen*0.5,sy0-(y1-y0)*0.03,"2 mm",ha="center",va="bottom",fontsize=6.5,color="#0F172A",fontweight="bold",
                   bbox=dict(fc="white",ec="none",alpha=0.78,pad=0.25),zorder=6)
        elif mode_g=="comp_wsi":
            a.set_facecolor("#05070D")
            a.imshow(m["comp_wsi"],interpolation="lanczos")
            bx,by,bw,bh=m["box_wsi"]
            a.add_patch(Rectangle((bx,by),bw,bh,fill=False,ec="white",lw=0.95,ls="--",zorder=5))
            bx2,by2,bw2,bh2=m["box_wsi2"]
            a.add_patch(Rectangle((bx2,by2),bw2,bh2,fill=False,ec="#06B6D4",lw=0.95,ls="--",zorder=5))
            scale(a,2000,m["wsi_um"],"2 mm")
        else:
            if mode_g=="roi_b":
                order,rgb,sig=m["channels"][0]
                img_hi=_render_roi_hires(order,rgb,sig,px=960)
                a.imshow(img_hi,interpolation="lanczos",extent=[0,m["roi_w"],m["roi_h"],0])
                a.set(xlim=(0,m["roi_w"]),ylim=(m["roi_h"],0),aspect="equal",facecolor="#05070D")
                for sp in a.spines.values(): sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.75)
                # Matching ROI 1 20x H&E inset in quiet bottom-right corner
                ain1=a.inset_axes([0.63,0.03,0.34,0.34])
                ain1.imshow(m["he_roi"],interpolation="lanczos")
                ain1.set(xticks=[],yticks=[])
                for sp in ain1.spines.values(): sp.set_visible(True); sp.set_color("#FFFFFF"); sp.set_linewidth(0.85)
            else:
                order,rgb,sig=m["channels"][1]
                img_hi=_render_roi_hires(order,rgb,sig,px=960,rx_arr=m["roi2_x"],ry_arr=m["roi2_y"],rw_v=m["roi2_w"],rh_v=m["roi2_h"])
                a.imshow(img_hi,interpolation="lanczos",extent=[0,m["roi2_w"],m["roi2_h"],0])
                # Crisp light-pink thin solid PanCK+ tumor-nest contour proving tumor-epithelium localization of p-FGFR1
                pg = m["panck_grid"]
                gx_c = np.linspace(0, m["roi2_w"], pg.shape[1])
                gy_c = np.linspace(0, m["roi2_h"], pg.shape[0])
                a.contour(gx_c, gy_c, pg, levels=[0.30], colors=["#FBCFE8"], linewidths=[0.70], linestyles=["-"], alpha=0.92, zorder=4)
                a.set(xlim=(0,m["roi2_w"]),ylim=(m["roi2_h"],0),aspect="equal",facecolor="#05070D")
                for sp in a.spines.values(): sp.set_visible(True); sp.set_color("#06B6D4"); sp.set_linewidth(0.85)
                # Matching ROI 2 20x H&E inset in quiet bottom-right corner (symmetric with ROI 1)
                ain2=a.inset_axes([0.63,0.03,0.34,0.34])
                ain2.imshow(m["he_roi2"],interpolation="lanczos")
                ain2.set(xticks=[],yticks=[])
                for sp in ain2.spines.values(): sp.set_visible(True); sp.set_color("#FFFFFF"); sp.set_linewidth(0.85)
            scale(a,100,m["roi_um"],"100 µm")
    key(fig,16.0,222.6,[("DAPI","#1E40AF",13.5),("CD31","#DC2626",14.5),("Inferred p-VEGFR3","#16A34A",32.5),("Lymphatic","#C026D3",20.5),("PanCK","#F472B6",15.5),("α-SMA","#06B6D4",15.5),("Inferred p-FGFR1","#EA580C",30.0)])

    # 7Q (Row 6 right): Paired 18.0x18.0 mm square H&E OS KM curves (in-plot High/Low legend, right x=171.8)
    he_km = data("J_km_pantcga_he_288", panel_let="Q", optional=_allow_placeholder)
    if he_km is not None:
        _he_tki_df = he_km.loc[he_km["drug_class"] == "VEGFR-TKI"]
        _he_bev_df = he_km.loc[he_km["drug_class"] == "Bevacizumab"]
        he_specs=[
            ("VEGFR-TKI",   131.8, 149.8, f"TCGA VEGFR-TKI\n(n = {int(_he_tki_df['n_total'].dropna().iloc[0])})",  _fmt_hr_p(_he_tki_df["cohort_cox_hr"].dropna().iloc[0], _he_tki_df["cohort_logrank_p"].dropna().iloc[0]), R,   True),
            ("Bevacizumab", 153.8, 171.8, f"TCGA Bevacizumab\n(n = {int(_he_bev_df['n_total'].dropna().iloc[0])})", _fmt_hr_p(_he_bev_df["cohort_cox_hr"].dropna().iloc[0], _he_bev_df["cohort_logrank_p"].dropna().iloc[0]), INK, False),
        ]
        for hi_i,(dcls,x0_h,x1_h,ht_lbl,hr_h_lbl,hr_col,show_hy) in enumerate(he_specs):
            ah=ax(x0_h,161.0,x1_h,179.0)
            sub_h=he_km[he_km.drug_class==dcls]
            for g_lbl,c_h in [("High",R),("Low","#64748B")]:
                sh=sub_h[sub_h.group==g_lbl].sort_values("time_m")
                ah.step(sh.time_m,sh.surv,where="post",color=c_h,lw=1.15,zorder=3)
            ah.set_xlim(0,60); ah.set_ylim(0,1.08)
            ah.set_xticks([0,24,48])
            ah.set_xlabel("Months",fontsize=6.5,labelpad=0.6)
            if show_hy:
                ah.set_yticks([0.0,0.5,1.0]); ah.set_yticklabels(["0","50","100"])
                ah.set_ylabel("OS (%)",fontsize=6.5,labelpad=0.8)
                for li_q,(qlbl,qcol,qyy) in enumerate([("High",R,0.92),("Low","#64748B",0.79)]):
                    ah.plot([0.56,0.68],[qyy,qyy],color=qcol,lw=1.25,transform=ah.transAxes,zorder=5)
                    ah.text(0.71,qyy,qlbl,ha="left",va="center",transform=ah.transAxes,fontsize=6.5,color=INK,zorder=5)
            else:
                ah.set_yticks([0.0,0.5,1.0]); ah.set_yticklabels([])
            text(fig,(x0_h+x1_h)*0.5,157.5,ht_lbl,ha="center",sz=6.5,c=INK)
            ah.text(0.05,0.06,hr_h_lbl,ha="left",va="bottom",transform=ah.transAxes,fontsize=6.5,color=hr_col)
    else:
        for _x0_h, _x1_h, _lbl_h in (
            (131.8, 149.8, "Companion KM:\nVEGFR-TKI"),
            (153.8, 171.8, "Companion KM:\nBevacizumab"),
        ):
            _placeholder_box(ax(_x0_h, 161.0, _x1_h, 179.0), f"{_lbl_h}\n(J_km_pantcga_he_288)")
