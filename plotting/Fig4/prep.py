"""Prepares Figure 4 tabular inputs and panel metadata from archived single-cell, spatial, and survival evaluation tables. Aggregates QuRIE single-cell phosphoproteomics, Visium CytAssist glioblastoma and vascular colocalization metrics, GeoMx spatial zones, bulk proteomics validation, spatial ecotype Cox models, tumor-interface kinase heatmaps, and TCGA survival contrasts to map spatial signaling heterogeneity and prognostic associations."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
OUT = Path(os.environ.get("FS_OUT_DIR", "").strip() or (HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

os.environ["FS_FIG"] = "Fig4"
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs


def _resolve_state_table(filename: str) -> Path:
    """Resolve a Fig4 single-cell state table across Fig4/data and Source Data roots."""
    local = D / filename
    if local.is_file():
        return local
    stem = Path(filename).stem
    resolved_reg = fs._resolve_registered_data_file(
        filename,
        fs._resolve_panels_tsv(),
        figure="Fig4",
        data_filename=filename,
        panel_id=stem,
    )
    if resolved_reg.is_file():
        return resolved_reg
    roots: list[Path] = []
    for env_key in ("SCP2000_SOURCE_DATA_ROOT", "FS_PANELS_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT"):
        raw_v = os.path.expandvars(os.environ.get(env_key, "").strip())
        if raw_v:
            roots.append(Path(raw_v).expanduser().resolve())
    roots.extend([HERE.parents[1].resolve(), Path.cwd().resolve()])
    cand_names = (filename, f"Fig4_{filename}", f"Fig4_A_{filename}", f"Fig4a_{filename}")
    for rt in roots:
        for sub in (rt / "curated_panels", rt / "Fig4" / "data", rt / "figures" / "Fig4" / "data", rt):
            if not sub.is_dir():
                continue
            for nm in cand_names:
                cand = sub / nm
                if cand.is_file():
                    return cand
    raise FileNotFoundError(
        f"Missing required Fig4 state table {filename!r}. "
        "Unpack the Source Data archive and set SCP2000_SOURCE_DATA_ROOT "
        f"(or place {filename} in {D})."
    )


def hx(code: str) -> str:
    return chr(35) + code


COL_SCP = hx("E05A47")
COL_MRNA = hx("5B84B1")
COL_F0 = hx("C9975B")
COL_AB = hx("1F6F78")
COL_MS = hx("7B5EA7")
COL_DARK = hx("64748B")

ECO1_INDIGO = hx("3B6FB6")
ECO2_CORAL = hx("E05A47")
ECO3_TEAL = hx("2A9D8F")
ECO4_OCHRE = hx("D98A3C")


def fmt_p(pv: float) -> str:
    if pv < 1e-3:
        exp = int(math.floor(math.log10(max(pv, 1e-300))))
        mant = pv / (10.0 ** exp)
        return f"{mant:.1f}e{exp}"
    return f"{pv:.4f}" if pv < 0.01 else f"{pv:.3f}"


def main():
    meta: dict[str, dict] = {}

    q = fs.table("Fig4a_QuRIE_SingleCell_Phospho")
    q[["epitope", "readout_kind", "pool_r_parent_mRNA", "pool_r_scp_Y"]].to_csv(D / "QuRIE_source.tsv", sep="\t", index=False)
    t_a_win = fs.table("Fig4a_SC_Within_Lineage")
    t_a_roc = fs.table("Fig4a_SC14936_ROC_Curves")
    t_b_gbm = fs.table("Fig4b_CytAssist_GBM_Spots")
    t_c_zone = fs.table("Fig4c_Spatial_Zone_Grad")
    t_d_vis31 = fs.table("Fig4c_Visium_CytAssist_31Ab")
    t_d_a3 = fs.table("Fig4d_CytAssist_Vasc_Coloc")
    t_e_62 = fs.table("Fig4d_62Targets_Compartment")
    t_e_ccrcc = fs.table("Fig4d_CCRCC_Endoth_Deconv")
    t_f_ms84 = fs.table("FigS4c_BRCA73_MS_Sites_TopK")
    t_g_eco = fs.table("Fig4f_SpatialEcotype_TCGA")
    t_g_mcox = fs.table("FigS4g_TCGA_Stratified_Cox")
    t_h_2c = fs.table("Fig4f_TCGA_Druggable_2C")
    t_h_4c = fs.table("Fig4f_TCGA_HeadToHead_4C")
    t_h_s6f = fs.table("Fig4f_TCGA_PurityMKI67_Cox")
    t_h_r03b = fs.table("Fig4h_Nested_SubmRNA_Fixed")

    t_i_sum = fs.table("FigS4f_Interface_vs_Core_Summary")
    t_i_mat = fs.table("Fig4i_PanCancer29_Boundary_Kinases")
    t_j_pair = fs.table("Fig4j_BRCA_Paired_Interface_35um")
    t_k_8038 = fs.table("FigS4g_TCGA_8038_Survival_Patients")
    t_l_hot = fs.table("Fig4l_HotTumors_3901_SBCS_Patients")
    t_n_cox = fs.table("Fig4n_TCGA_8038_Boundary_Cox")

    u = pd.read_csv(_resolve_state_table("A_phospho_states.tsv"), sep="\t")
    if not (u.state_id.is_unique and len(u) == 14936 and u.dataset_key.nunique() == 297):
        raise ValueError('u.state_id.is_unique and len(u) == 14936 and u.dataset_key.nunique() == 297')
    ct = u.cell_type.str.lower().fillna("")
    u["subclass"] = "Other"
    patterns = [
        ("Epithelial", r"epithel|colonocyte|enterocyte|goblet|acinar|tuft cell|basal cell|keratinocyte|pneumocyte|hepatocyte|club cell|paneth|foveolar|mucous|intestinal crypt|enteroendocrine|ductal|urothelial|luminal cell"),
        ("Fibroblast", r"fibroblast|fibrocyte|myofibroblast|fibroblastic"),
        ("Endothelial", r"endothelial"),
        ("Myeloid", r"macrophage|monocyte|dendritic|myeloid|neututrophil|neutrophil|mast cell|microglia|granulocyte|eosinophil"),
        ("T/NK", r"\bt[ -](?:cell|helper|follicular|lymphocyte)|cd4|cd8|\bnk\b|natural killer|regulatory t|gamma-delta|mucosal invariant"),
        ("B/plasma", r"\bb cell|\bb lymphocyte|\bplasma cell|plasmablast"),
    ]
    for label, pat in patterns:
        u.loc[ct.str.contains(pat, regex=True), "subclass"] = label
    u.loc[u.lineage == "Malignant", "subclass"] = "Tumor"
    colors = {
        "Tumor": hx("DE465B"), "Epithelial": hx("F1A12C"), "Fibroblast": hx("029D82"),
        "Endothelial": hx("36B9CF"), "Myeloid": hx("7351BB"), "T/NK": hx("2167BD"),
        "B/plasma": hx("CE51A6"), "Other": hx("BCC6D0"),
    }
    u["color"] = u.subclass.map(colors)
    u["show_label"] = 0
    mapped = pd.read_csv(_resolve_state_table("A1_Y_total_cosine_map.tsv"), sep="\t").set_index("state_id")
    if not (mapped.index.is_unique and set(mapped.index) == set(u.state_id)):
        raise ValueError('mapped.index.is_unique and set(mapped.index) == set(u.state_id)')
    mapped = mapped.loc[u.state_id]
    if not ((mapped.dataset_key.to_numpy() == u.dataset_key.to_numpy()).all()):
        raise ValueError('(mapped.dataset_key.to_numpy() == u.dataset_key.to_numpy()).all()')
    for field in ["x", "y", "leiden"]:
        u[field] = mapped[field].to_numpy()
    if not (np.isfinite(u[["x", "y", "leiden"]].to_numpy()).all()):
        raise ValueError('np.isfinite(u[["x", "y", "leiden"]].to_numpy()).all()')
    u.sample(n=len(u), random_state=42).sort_values("subclass", key=lambda c: c.ne("Other").astype(int), kind="stable").to_csv(D / "A1_phospho_umap.tsv", sep="\t", index=False)

    cohort = pd.read_csv(_resolve_state_table("A_cohort_scores.tsv"), sep="\t")
    distribution = []
    for lin, group in zip(["T/NK Lineage", "Myeloid Lineage", "Stromal Lineage", "Vascular/Stromal"], ["T/NK", "Myeloid", "Stromal", "Identity"]):
        w = t_a_win[t_a_win.lineage == lin].iloc[0]
        for key, col, field in [("mRNA", hx("28A184"), "mRNA_AUROC"), ("SCP2000", hx("1856A2"), "phospho_AUROC")]:
            if group == "Identity":
                distribution.append((group, key, "pooled", w[field], col, w[field]))
            else:
                z = cohort[(cohort.lineage == lin) & cohort.eligible]
                if not (len(z) == int(w.n_eval_datasets_ge2)):
                    raise ValueError('len(z) == int(w.n_eval_datasets_ge2)')
                curve = t_a_roc[(t_a_roc.lineage == lin) & (t_a_roc.modality == ("mRNA" if key == "mRNA" else "SCP_all"))]
                if not (abs(float(curve.auroc.iloc[0]) - w[field]) < 0.0001):
                    raise ValueError('abs(float(curve.auroc.iloc[0]) - w[field]) < 0.0001')
                for _, d_rw in z.iterrows():
                    distribution.append((group, key, d_rw.cohort, d_rw[key], col, w["shared_ds_" + field]))
    pd.DataFrame(distribution, columns=["group", "subgroup", "cohort", "value", "color", "pooled"]).to_csv(D / "A2_replication.tsv", sep="\t", index=False)

    q_qc = q[q["pass_bcr_wetlab_qc"] == 1].copy()
    ab = q_qc[["epitope", "pool_r_parent_mRNA", "pool_r_scp_Y"]].copy()
    ab.columns = ["epitope", "x", "y"]
    ab["category"] = "QuRIE"
    ab["color"] = hx("3461AC")
    for e in ["p-Erk1/2", "p-S6", "p-Akt", "p-p38"]:
        ab.loc[ab.epitope == e, "color"] = hx("DA3D54")
    if not (len(ab) == 12 and (ab.y > ab.x).sum() == 11):
        raise AssertionError(f"Expected 11/12, got {(ab.y > ab.x).sum()}/{len(ab)}")
    ab.to_csv(D / "A3_QuRIE.tsv", sep="\t", index=False)

    gbm_sum = pd.DataFrame([{
        "slide": "CytAssist_FFPE_GBM",
        "n_spots": int(len(t_b_gbm)),
        "mean_x": round(float(t_b_gbm.iloc[:, 1].astype(float).mean()), 3),
    }])
    gbm_sum.to_csv(D / "B1_gbm_spots_summary.tsv", sep="\t", index=False)
    for sp_png in ("Fig4B_gbm_spatial.png", "Fig4D_breast_cytassist.png", "Fig4F_phoenix_wsi.png"):
        _f4_builder = HERE.parents[1] / "special/fig4_spatial/build_fig4_assets.py"
        if not (HERE.parents[1] / "special/fig4_spatial/out" / sp_png).is_file() and _f4_builder.is_file():
            subprocess.run([sys.executable, str(_f4_builder)], check=True)
            break

    b2_callouts = {
        ("Glioblastoma", "PTPRC_2"): ("GBM CD45", -0.14, 0.56, "left"),
        ("Glioblastoma", "MS4A1"): ("GBM CD20", -0.16, 0.42, "left"),
        ("Glioblastoma", "PECAM1"): ("GBM CD31", 0.30, 0.46, "left"),
        ("Breast", "PTPRC_2"): ("BRCA CD45", 0.04, 0.78, "left"),
        ("Breast", "MS4A1"): ("BRCA CD20", 0.48, 0.88, "left"),
    }
    b2_rows = []
    for _, rw_g in t_d_vis31.iterrows():
        cid = str(rw_g["cohort_id"])
        ab_id = str(rw_g["antibody_id"])
        coh_s = "GBM" if "Glioblastoma" in cid else "BRCA"
        c_key = ("Glioblastoma" if coh_s == "GBM" else "Breast", ab_id)
        xm = float(rw_g["pearson_r_own_mrna"])
        ys = float(rw_g["pearson_r_pred_phospho"])
        ccol = COL_SCP if coh_s == "GBM" else ECO1_INDIGO
        lbl_s, tx_v, ty_v, ha_v = b2_callouts.get(c_key, ("", np.nan, np.nan, "left"))
        b2_rows.append({
            "x": round(xm, 4), "y": round(ys, 4),
            "category": coh_s, "color": ccol,
            "label": lbl_s, "tx": tx_v, "ty": ty_v, "ha": ha_v,
        })
    pd.DataFrame(b2_rows).to_csv(D / "B2_gbm_ab_bars.tsv", sep="\t", index=False)

    zone_map = {"1": "C", "2": "M", "3": "S"}
    chan_fac = {
        ("GEO.GSE305267_Glioma_Paired", "p-RPS6 (S235/S236)"): ("GBM S6", hx("EAE4F5")),
        ("GEO.GSE305267_Glioma_Paired", "p-EGFR (Y1068)"): ("EGFR", hx("E3ECF7")),
        ("GEO.GSE305267_BrM_Paired", "p-RPS6 (S235/S236)"): ("BrM S6", hx("FCE7E4")),
        ("GEO.GSE305267_BrM_Paired", "p-ERK1/2 (T202/Y204)"): ("ERK", hx("FDEEDB")),
        ("GEO.GSE302749_GSE302839_Endometrial_MSI", "p-p90RSK (T359/S363)"): ("RSK1", hx("E2F2EF")),
    }
    c1_rows = []
    for _, zrw in t_c_zone.iterrows():
        key_c = (str(zrw["cohort_id"]), str(zrw["channel_label"]))
        if key_c not in chan_fac:
            continue
        fac, fcol = chan_fac[key_c]
        z_lbl = zone_map.get(str(zrw["spatial_zone"])[:1], "C")
        for g_lbl, m_c, s_c, col_g, ls_g in [
            ("Ab", "mean_z_measured_antibody", "se_z_measured_antibody", COL_AB, "-"),
            ("SCP", "mean_z_model_pred", "se_z_model_pred", COL_SCP, "-"),
            ("mRNA", "mean_z_own_mrna", None, COL_MRNA, "--"),
        ]:
            mv = float(zrw[m_c])
            sev = float(zrw[s_c]) if s_c is not None else 0.0
            c1_rows.append({
                "facet": fac, "facet_color": fcol,
                "group": g_lbl, "x": z_lbl, "y": round(mv, 4),
                "lo": round(mv - sev, 4) if s_c else np.nan,
                "hi": round(mv + sev, 4) if s_c else np.nan,
                "color": col_g, "ls": ls_g,
            })
    pd.DataFrame(c1_rows).to_csv(D / "C1_geomx_zones.tsv", sep="\t", index=False)

    a3_frs2 = t_d_a3[(t_d_a3["cohort_id"].str.contains("Breast")) & (t_d_a3["signal_name"] == "Pred_FRS2_Phospho_42Sites")].iloc[0]
    a3_fgfr = t_d_a3[(t_d_a3["cohort_id"].str.contains("Breast")) & (t_d_a3["signal_name"] == "FGFR1_Spot_mRNA")].iloc[0]

    d2_callouts = {
        ("Glioblastoma", "PTPRC_2"): ("CD45", -0.26, 0.42, "left"),
        ("Glioblastoma", "MS4A1"): ("CD20", 0.16, 0.34, "left"),
        ("Glioblastoma", "ITGAM"): ("CD11b", -0.32, 0.25, "left"),
    }
    d2_rows = [{
        "x": round(float(a3_fgfr["bivariate_morans_i_vs_EPCAM_tumor_antibody"]), 4),
        "y": round(float(a3_frs2["bivariate_morans_i_vs_EPCAM_tumor_antibody"]), 4),
        "category": "FRS2", "color": COL_SCP,
        "label": "FRS2", "tx": -0.32, "ty": 0.48, "ha": "left",
    }]
    for _, rw_g in t_d_vis31.iterrows():
        cid = str(rw_g["cohort_id"])
        ab_id = str(rw_g["antibody_id"])
        coh_s = "GBM" if "Glioblastoma" in cid else "BRCA"
        c_key = ("Glioblastoma" if coh_s == "GBM" else "Breast", ab_id)
        xm = float(rw_g["bivariate_morans_i_own_mrna"])
        ys = float(rw_g["bivariate_morans_i_pred_phospho"])
        ccol = COL_SCP if coh_s == "GBM" else ECO1_INDIGO
        lbl_s, tx_v, ty_v, ha_v = d2_callouts.get(c_key, ("", np.nan, np.nan, "left"))
        d2_rows.append({
            "x": round(xm, 4), "y": round(ys, 4),
            "category": coh_s, "color": ccol,
            "label": lbl_s, "tx": tx_v, "ty": ty_v, "ha": ha_v,
        })
    pd.DataFrame(d2_rows).to_csv(D / "D2_cytassist_morans.tsv", sep="\t", index=False)

    axes = t_e_62[["auroc_mrna_tumor_vs_all_tme", "auroc_predicted_activity_tumor_vs_all_tme"]].astype(float)
    if not (len(axes) == 62 and t_e_62.target_kinase.is_unique):
        raise ValueError('len(axes) == 62 and t_e_62.target_kinase.is_unique')
    x_62, y_62 = (axes - 0.5).T.values
    callouts_e1 = {
        "BRAF": (-0.335, 0.146, "center"),
        "FGFR1": (-0.235, 0.345, "center"),
        "ERBB2": (0.185, 0.492, "center"),
        "KDR": (0.31, -0.114, "center"),
    }
    e1_rows = []
    for idx_e, (_, erw) in enumerate(t_e_62.iterrows()):
        g_sym = str(erw["target_kinase"])
        x, y = float(x_62[idx_e]), float(y_62[idx_e])
        rna_side = "Tumor" if x > 0 else "TME"
        activity_side = "Tumor" if y > 0 else "TME"
        cnm = activity_side if rna_side == activity_side else "Discordant"
        ccol = {"Tumor": hx("3B6FB6"), "TME": hx("1F9D8B"), "Discordant": hx("D6453E")}[cnm]
        tx, ty, ha = callouts_e1.get(g_sym, (np.nan, np.nan, "left"))
        e1_rows.append(dict(
            x=round(x, 4), y=round(y, 4), category=cnm, color=ccol,
            label=g_sym if g_sym in callouts_e1 else "", tx=tx, ty=ty, ha=ha,
            target_kinase=g_sym, mRNA_AUROC=round(x + 0.5, 4), activity_AUROC=round(y + 0.5, 4),
            mRNA_side=rna_side, activity_side=activity_side,
        ))
    pd.DataFrame(e1_rows).to_csv(D / "E1_62targets_quadrant.tsv", sep="\t", index=False)

    cc_all = t_e_ccrcc[t_e_ccrcc["cohort_stratum"] == "All_Paired_PDC000128_n91"]
    e2_specs = [
        ("p-FRS2", "MS_FRS2_S221", "Pred_FRS2_Phospho_42Sites", COL_SCP, "-", 1),
        ("PROGENy", "MS_FRS2_S221", "Control_PROGENy_EGFR", COL_DARK, "--", 0),
        ("mRNA", "MS_FRS2_S221", "Control_FGFR1_mRNA", ECO1_INDIGO, "--", 0),
    ]
    e2_rows = []
    for r_lbl, ms_id, pred_id, c_hex, ls_s, fill_v in e2_specs:
        rw_c = cc_all[(cc_all["ms_target_id"] == ms_id) & (cc_all["predictor_id"] == pred_id)].iloc[0]
        for c_lbl, c_key in [
            ("Raw", "unadjusted_pearson_r"),
            ("−Endo", "partial_r_endo4"),
            ("−Str.", "partial_r_endo_plus_stroma"),
        ]:
            e2_rows.append({
                "group": r_lbl, "x": c_lbl,
                "mean": round(float(rw_c[c_key]), 4),
                "color": c_hex, "ls": ls_s, "filled": fill_v,
            })
    pd.DataFrame(e2_rows).to_csv(D / "E2_ccrcc_partial_tile.tsv", sep="\t", index=False)
    meta["data/E2_ccrcc_partial_tile.tsv"] = {}

    f2_rows = []
    for g_lbl, sg_lbl, col_k, col_hex in [
        ("Bulk", "Bulk", "r_wetlab_bulk_scp2000_Y", COL_MS),
        ("Cat.", "SCP2000", "r_he_phoenix_scp2000_D", COL_SCP),
        ("Tot.", "SCP2000", "r_he_phoenix_scp2000_Y", COL_F0),
        ("mRNA", "mRNA", "r_completed_parent_mrna", COL_MRNA),
        ("377g", "mRNA", "r_bare_377g_mrna", COL_DARK),
    ]:
        for v in t_f_ms84[col_k].dropna().to_numpy(float):
            f2_rows.append(dict(group=g_lbl, subgroup=sg_lbl, value=round(float(v), 5), color=col_hex))
    pd.DataFrame(f2_rows).to_csv(D / "F2_he_cptac84_ms.tsv", sep="\t", index=False)
    meta["data/F2_he_cptac84_ms.tsv"] = {}

    g1_rows = []
    for bm_k, h_lbl, c_ec in [
        ("JointMultiCox_3Eco_Eco4_Stromal_CAF", "Eco4 Stroma", ECO4_OCHRE),
        ("JointMultiCox_3Eco_Eco1_Proliferative", "Eco1 Mitotic", ECO1_INDIGO),
        ("JointMultiCox_3Eco_Eco3_Cytotoxic_Immune", "Eco3 Immune", ECO3_TEAL),
    ]:
        for ep in ("OS", "PFI"):
            prw = t_g_mcox[(t_g_mcox["biomarker"] == bm_k) & (t_g_mcox["endpoint"] == ep)].iloc[0]
            g1_rows.append({
                "item": h_lbl, "endpoint": ep,
                "hr": round(float(prw["hr_per_1sd_within_cancer"]), 4),
                "lo": float(prw["ci95_lo"]), "hi": float(prw["ci95_hi"]),
                "p_val": float(prw["stratified_wald_p"]),
                "p_text": fmt_p(float(prw["stratified_wald_p"])),
                "color": c_ec,
            })
    for ep in ("OS", "PFI"):
        sub_e = t_g_eco[(t_g_eco["ecotype"] == "Eco2_RTK_Epithelial_Remodeling") & (t_g_eco["endpoint"] == ep)].iloc[0]
        pv_v = float(sub_e["phospho_p_adj_mRNA"])
        g1_rows.append({
            "item": "Eco2 RTK", "endpoint": ep,
            "hr": round(float(sub_e["phospho_HR_adj_mRNA"]), 4),
            "lo": float(sub_e["phospho_ci95_lo"]),
            "hi": float(sub_e["phospho_ci95_hi"]),
            "p_val": pv_v, "p_text": fmt_p(pv_v),
            "color": ECO2_CORAL,
        })
    pd.DataFrame(g1_rows).to_csv(D / "G1_ecotype_cox.tsv", sep="\t", index=False)

    s6_os_j = t_h_s6f[(t_h_s6f["endpoint"] == "OS") & (t_h_s6f["feature_id"] == "Joint_8_Signaling_Programs_PredPhospho_KSEA")].iloc[0]
    s6_pfi_j = t_h_s6f[(t_h_s6f["endpoint"] == "PFI") & (t_h_s6f["feature_id"] == "Joint_8_Signaling_Programs_PredPhospho_KSEA")].iloc[0]
    r03_os = t_h_r03b[t_h_r03b["endpoint"] == "OS"].iloc[0]
    r03_pfi = t_h_r03b[t_h_r03b["endpoint"] == "PFI"].iloc[0]

    h1_rows = []
    for ep_lbl, s6_rw, r03_rw, col_ep, ls_ep, fill_ep in [
        ("OS", s6_os_j, r03_os, COL_SCP, "-", 1),
        ("PFI", s6_pfi_j, r03_pfi, COL_MRNA, "--", 0),
    ]:
        steps = [
            ("Base", float(s6_rw["c_index_M0_TNM_Age_Sex"])),
            ("+Pur", float(s6_rw["c_index_M1_plus_Purity"])),
            ("+Imm", float(r03_rw["c_index_M2_Clinical_Purity_CYT_CD8A_MKI67"])),
            ("+RNA", float(r03_rw["c_index_M3_plus_8Program_Substrate_mRNA_KSEA"])),
            ("+SCP", float(r03_rw["c_index_M4_plus_8Program_PredPhospho_KSEA"])),
        ]
        for st_lbl, cv in steps:
            h1_rows.append({
                "group": ep_lbl, "x": st_lbl, "mean": round(cv, 4),
                "color": col_ep, "ls": ls_ep, "filled": fill_ep,
            })
    pd.DataFrame(h1_rows).to_csv(D / "H1_nested_cindex.tsv", sep="\t", index=False)

    cdk1_rw = t_h_4c[(t_h_4c["endpoint"] == "OS") & (t_h_4c["feature"] == "CDK1:Y15")].iloc[0]
    wee1_rw = t_h_2c[(t_h_2c["endpoint"] == "OS") & (t_h_2c["feature"] == "WEE1")].iloc[0]
    s6k_rw = t_h_2c[(t_h_2c["endpoint"] == "OS") & (t_h_2c["feature"] == "RPS6KB1:S447")].iloc[0]
    erbb3_rw = t_h_2c[(t_h_2c["endpoint"] == "OS") & (t_h_2c["feature"] == "ERBB3:S982")].iloc[0]
    sp6_cdk_rw = t_h_s6f[(t_h_s6f["endpoint"] == "OS") & (t_h_s6f["feature_id"] == "SP6_PredPhospho_KSEA")].iloc[0]
    sp2_rw = t_h_s6f[(t_h_s6f["endpoint"] == "OS") & (t_h_s6f["feature_id"] == "SP2_PredPhospho_KSEA")].iloc[0]
    sp4_rw = t_h_s6f[(t_h_s6f["endpoint"] == "OS") & (t_h_s6f["feature_id"] == "SP4_PredPhospho_KSEA")].iloc[0]
    lck_s6f = t_h_s6f[(t_h_s6f["endpoint"] == "OS") & (t_h_s6f["feature_id"] == "Site_LCK_Y394_PredPhospho")].iloc[0]
    lck_32c = t_h_2c[(t_h_2c["endpoint"] == "OS") & (t_h_2c["feature"] == "LCK:Y394")].iloc[0]

    h2_df = pd.DataFrame([
        dict(item="CDK1:Y15", hr=float(cdk1_rw["pred_hr_per_sd"]), lo=float(cdk1_rw["pred_ci95_lo"]), hi=float(cdk1_rw["pred_ci95_hi"]), p_text=fmt_p(float(cdk1_rw["pred_wald_p"])), color=COL_SCP),
        dict(item="WEE1", hr=float(wee1_rw["joint_hr_per_cond_sd"]), lo=float(wee1_rw["joint_ci95_lo"]), hi=float(wee1_rw["joint_ci95_hi"]), p_text=fmt_p(float(wee1_rw["lrt_p_beyond_clin_mrna_f0"])), color=COL_SCP),
        dict(item="CDK9/12", hr=float(sp6_cdk_rw["adj_hr_per_sd"]), lo=float(sp6_cdk_rw["adj_ci95_lo"]), hi=float(sp6_cdk_rw["adj_ci95_hi"]), p_text=fmt_p(float(sp6_cdk_rw["lrt_p_vs_M2"])), color=COL_SCP),
        dict(item="S6K1:S447", hr=float(s6k_rw["joint_hr_per_cond_sd"]), lo=float(s6k_rw["joint_ci95_lo"]), hi=float(s6k_rw["joint_ci95_hi"]), p_text=fmt_p(float(s6k_rw["lrt_p_beyond_clin_mrna_f0"])), color=COL_SCP),
        dict(item="PKC/ERK", hr=float(sp2_rw["adj_hr_per_sd"]), lo=float(sp2_rw["adj_ci95_lo"]), hi=float(sp2_rw["adj_ci95_hi"]), p_text=fmt_p(float(sp2_rw["lrt_p_vs_M2"])), color=COL_SCP),
        dict(item="PDPK1", hr=float(sp4_rw["adj_hr_per_sd"]), lo=float(sp4_rw["adj_ci95_lo"]), hi=float(sp4_rw["adj_ci95_hi"]), p_text=fmt_p(float(sp4_rw["lrt_p_vs_M2"])), color=COL_SCP),
        dict(item="LCK:Y394", hr=float(lck_32c["joint_hr_per_cond_sd"]), lo=float(lck_32c["joint_ci95_lo"]), hi=float(lck_32c["joint_ci95_hi"]), p_text=fmt_p(float(lck_32c["lrt_p_beyond_clin_mrna_f0"])), color=COL_MRNA),
        dict(item="LCK (+CD8)", hr=float(lck_s6f["adj_hr_per_sd"]), lo=float(lck_s6f["adj_ci95_lo"]), hi=float(lck_s6f["adj_ci95_hi"]), p_text=fmt_p(float(lck_s6f["lrt_p_vs_M2"])), color=COL_MRNA),
        dict(item="ERBB3:S982", hr=float(erbb3_rw["joint_hr_per_cond_sd"]), lo=float(erbb3_rw["joint_ci95_lo"]), hi=float(erbb3_rw["joint_ci95_hi"]), p_text=fmt_p(float(erbb3_rw["lrt_p_beyond_clin_mrna_f0"])), color=COL_MRNA),
    ])
    h2_df.to_csv(D / "H2_multicox_forest.tsv", sep="\t", index=False)

    if not (len(t_i_sum) > 0 and set(["kinase", "paired_cohens_d"]).issubset(t_i_sum.columns) or len(t_i_sum.columns) >= 4):
        raise ValueError('len(t_i_sum) > 0 and set(["kinase", "paired_cohens_d"]).issubset(t_i_sum.columns) or len(t_i_sum.columns) >= 4')
    if not (len(t_i_mat) == 348 and t_i_mat["cancer"].nunique() == 29 and t_i_mat["kinase"].nunique() == 12):
        raise ValueError('len(t_i_mat) == 348 and t_i_mat["cancer"].nunique() == 29 and t_i_mat["kinase"].nunique() == 12')
    t_i_mat.to_csv(D / "I_boundary.tsv", sep="\t", index=False)
    i_counts = t_i_mat.drop_duplicates("cancer")[["cancer", "HE", "Immune", "CAF", "Tumor"]].copy()
    i_counts["index"] = "TCGA-" + i_counts["cancer"].astype(str)
    i_counts[["index", "HE", "CAF", "Tumor", "Immune"]].to_csv(D / "I_counts.tsv", sep="\t", index=False)

    if not (len(t_j_pair) == 2112 and set(t_j_pair["group"].unique()) == {"Q4", "Q1"}):
        raise ValueError('len(t_j_pair) == 2112 and set(t_j_pair["group"].unique()) == {"Q4", "Q1"}')
    t_j_pair.to_csv(D / "J_paired.tsv", sep="\t", index=False)

    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test

    pair_k = t_k_8038[["OS_months", "OS_event", "same_stage_high_eco4"]].astype(float)
    if not (pair_k.notna().all().all() and set(pair_k["OS_event"].unique()) == {0, 1}):
        raise ValueError('pair_k.notna().all().all() and set(pair_k["OS_event"].unique()) == {0, 1}')
    mod_k = CoxPHFitter().fit(pair_k, duration_col="OS_months", event_col="OS_event")
    high_k = pair_k["same_stage_high_eco4"].eq(1)
    lr_k = logrank_test(pair_k.loc[high_k, "OS_months"], pair_k.loc[~high_k, "OS_months"],
                        pair_k.loc[high_k, "OS_event"], pair_k.loc[~high_k, "OS_event"])
    ci_k = mod_k.confidence_intervals_.loc["same_stage_high_eco4"]
    pd.DataFrame([dict(
        panel="K", grouping="same_stage_high_eco4",
        n_high=int(high_k.sum()), n_low=int((~high_k).sum()),
        events_high=int(pair_k.loc[high_k, "OS_event"].sum()), events_low=int(pair_k.loc[~high_k, "OS_event"].sum()),
        HR_high_vs_low=float(mod_k.hazard_ratios_["same_stage_high_eco4"]),
        lower95=float(np.exp(ci_k.iloc[0])), upper95=float(np.exp(ci_k.iloc[1])),
        logrank_p=float(lr_k.p_value),
    )]).to_csv(D / "KL_OS_contrasts.tsv", sep="\t", index=False)

    k_frames, k_at = [], []
    for hv, grp, col_k in [(0, "Low", hx("2868A9")), (1, "High", hx("D73F53"))]:
        sel = t_k_8038.loc[t_k_8038["same_stage_high_eco4"] == hv]
        tv = sel["OS_months"].to_numpy(float)
        ev = sel["OS_event"].to_numpy(int)
        km = KaplanMeierFitter().fit(tv, event_observed=ev)
        times = np.union1d(tv, np.arange(0, 121, 40))
        risk = len(tv) - np.searchsorted(np.sort(tv), times, side="left")
        ci = km.confidence_interval_.reindex(times, method="ffill")
        k_frames.append(pd.DataFrame(dict(
            group=grp, color=col_k, time=times, surv=km.predict(times).to_numpy(),
            n_risk=risk, lo=ci.iloc[:, 0].values, hi=ci.iloc[:, 1].values,
        )))
        k_at.extend([[grp, t_m, int((tv >= t_m).sum())] for t_m in [0, 40, 80, 120]])
    pd.concat(k_frames).to_csv(D / "K_Eco4_OS.tsv", sep="\t", index=False)
    pd.DataFrame(k_at, columns=["group", "month", "at_risk"]).to_csv(D / "K_risk.tsv", sep="\t", index=False)

    sys.path.insert(0, str(HERE.parent / "_lib"))
    from fast_stratified_cox import fit_stratified_cox_fast
    hot = t_l_hot.copy()
    if not (hot.patient_id.is_unique and len(hot) == 3901 and int(hot.OS_event.sum()) == 1068):
        raise ValueError('hot.patient_id.is_unique and len(hot) == 3901 and int(hot.OS_event.sum()) == 1068')
    hot["stratum"] = hot.tcga_study + "_" + hot.stage_major.fillna("unknown")
    g_sb = hot.groupby("stratum").SBCS
    q1 = g_sb.transform("quantile", q=0.25)
    q3 = g_sb.transform("quantile", q=0.75)
    tails = hot[(q3 > q1) & ((hot.SBCS <= q1) | (hot.SBCS >= q3))].copy()
    tails["arm"] = (tails.SBCS >= q3.loc[tails.index]).astype(int)

    def _scox(df_s, col_s):
        res_c = fit_stratified_cox_fast(
            df_s.OS_months.values, df_s.OS_event.values.astype(int),
            df_s[[col_s]].values.astype(float), strata=df_s.stratum.values,
        )
        if not (res_c["converged"]):
            raise ValueError('res_c["converged"]')
        return dict(n=int(len(df_s)), events=int(df_s.OS_event.sum()),
                    hr=float(np.exp(res_c["beta"][0])), p=float(res_c["p"][0]))

    l_stats = dict(quartiles=_scox(tails, "arm"), full=_scox(hot, "high"))
    (D / "L_statistics.json").write_text(json.dumps(l_stats, indent=2), encoding="utf-8")

    l_frames, l_at = [], []
    for arm_v, lbl_v in [(0, "Low"), (1, "High")]:
        z_l = tails[tails.arm == arm_v]
        fit_l = KaplanMeierFitter().fit(z_l.OS_months, z_l.OS_event)
        l_frames.append(pd.DataFrame(dict(
            group=lbl_v, time=fit_l.timeline,
            surv=fit_l.survival_function_.iloc[:, 0].values,
            lo=fit_l.confidence_interval_.iloc[:, 0].values,
            hi=fit_l.confidence_interval_.iloc[:, 1].values,
        )))
        l_at.extend([[lbl_v, t_m, int((z_l.OS_months >= t_m).sum())] for t_m in [0, 40, 80, 120]])
    pd.concat(l_frames).to_csv(D / "L_quartiles.tsv", sep="\t", index=False)
    pd.DataFrame(l_at, columns=["group", "month", "at_risk"]).to_csv(D / "L_risk.tsv", sep="\t", index=False)

    if not (len(t_n_cox) == 13 and abs(float(t_n_cox.iloc[0]["hr"]) - float(g1_rows[0]["hr"])) < 1e-3):
        raise ValueError('len(t_n_cox) == 13 and abs(float(t_n_cox.iloc[0]["hr"]) - float(g1_rows[0]["hr"])) < 1e-3')
    t_n_cox.to_csv(D / "N_boundary.tsv", sep="\t", index=False)

    (D / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    fs.write_used_tables(str(OUT))


if __name__ == "__main__":
    main()
