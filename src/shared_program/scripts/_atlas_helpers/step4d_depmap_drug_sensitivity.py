#!/usr/bin/env python3
"""Step 4D: Cell Line Kinase State vs DepMap Pharmacogenomic Sensitivity (GDSC1/2, CTRP, PRISM) on Frozen Atlas v1.0.

Loads all 33 DepMap26Q1.* cohorts (1,763 profiles -> unique ModelID cell lines; single_lineage mode: v1_0 = F + bypass, state = bypass).
Evaluates 5 targeted pathway families across all 6 DepMap drug screens under 5 nested confounder models:
  M0: Raw Spearman across all cell lines
  M1: Partial rank correlation controlling OncotreeLineage
  M2: M1 + cell-line general drug sensitivity + 20-gene RNA proliferation score
  M3: M2 restricted to solid tumor lineages (Myeloid & Lymphoid excluded)
  M2_plus_mRNA: Partial rank correlation of v10_bypass / v10_total controlling M2 covariates PLUS matched module Kinase mRNA + RNA-KSEA!
Computes exact within-screen drug percentile rank (among all screened drugs) + 10,000x drug-set permutation tests + paired Wilcoxon vs RNA.
"""
from __future__ import annotations
import os

import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3_paired_multiomics_anchor import build_site_and_kinase_maps

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP2000_DATA_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT")
INDEX_TSV = ROOT / "experiments/bulk/atlas_discovery_20261125/01_index_and_overview/ATLAS_INDEX_FULL.tsv"
RNA_H5 = ROOT / "01_data/03_results/atlas/bulk/depmap_26q1_frozen_v1/rna_reference_quantile.h5"
VOCAB_H5 = ROOT / "experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna/GEO.GSE100327.h5"
MODEL_CSV = ROOT / "01_data/functional_genomics/raw/depmap_26q1/Model.csv"
PRIOR_TSV = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
DRUG_BASE = ROOT / "01_data/drug_response/raw"
OUT_DIR = ROOT / "experiments/bulk/atlas_discovery_20261125/07_cellline_depmap_drugs"

MODULES = {
    "EGFR_HER": ["EGFR", "ERBB2", "SRC", "MAP2K1"],
    "MAPK_ERK": ["MAPK1", "MAPK3", "MAP2K1", "MAP2K2", "BRAF", "RAF1", "RPS6KA1"],
    "SRC_RTK": ["SRC", "FYN", "LYN", "HCK", "BLK", "ABL1", "IGF1R", "INSR", "EGFR", "ERBB2"],
    "PI3K_AKT_MTOR": ["AKT1", "AKT2", "MTOR", "RPS6KB1", "PDPK1"],
    "CDK46_CELLCYCLE": ["CDK4", "CDK6", "CDK2", "CDK1"],
}

TARGET_DRUGS = {
    "EGFR_HER": {"afatinib", "lapatinib", "erlotinib", "gefitinib", "osimertinib", "neratinib", "sapitinib", "poziotinib", "canertinib", "dacomitinib"},
    "MAPK_ERK": {"trametinib", "selumetinib", "cobimetinib", "pd-0325901", "pd0325901", "mirdametinib", "refametinib", "binimetinib", "dabrafenib", "vemurafenib", "encorafenib", "sch772984", "ulixertinib"},
    "SRC_RTK": {"dasatinib", "bosutinib", "saracatinib", "ponatinib", "ibrutinib"},
    "PI3K_AKT_MTOR": {"alpelisib", "pictilisib", "taselisib", "buparlisib", "ipatasertib", "capivasertib", "mk-2206", "azd8055", "vistusertib", "dactolisib", "everolimus", "sirolimus", "temsirolimus"},
    "CDK46_CELLCYCLE": {"palbociclib", "ribociclib", "abemaciclib"},
}

BIOMARKER_SITES = [
    ("EGFR_HER", "EGFR:Y1068"),
    ("EGFR_HER", "EGFR:Y1173"),
    ("EGFR_HER", "GAB1:Y627"),
    ("MAPK_ERK", "MAPK1:Y187"),
    ("MAPK_ERK", "STMN1:S38"),
    ("SRC_RTK", "LYN:Y397"),
    ("SRC_RTK", "PXN:Y118"),
    ("PI3K_AKT_MTOR", "AKT1S1:T246"),
    ("PI3K_AKT_MTOR", "RPS6:S235"),
    ("CDK46_CELLCYCLE", "RB1:S780"),
    ("CDK46_CELLCYCLE", "RB1:S807"),
]

PROLIF = [
    "MKI67", "TOP2A", "BIRC5", "CCNB1", "CDK1", "PCNA", "MCM2", "CENPF", "BUB1", "AURKA",
    "TPX2", "CCNA2", "KIF2C", "UBE2C", "PTTG1", "RRM2", "TYMS", "CEP55", "MELK", "NUSAP1",
]
HEME = {"Myeloid", "Lymphoid"}
MIN_N = 35


def zvec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 1e-12 else 1.0)


def zdf(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=0)) / df.std(axis=0).replace(0, np.nan)


def load_drug_responses(meta: pd.DataFrame) -> pd.DataFrame:
    norm = lambda x: "".join(ch for ch in str(x).upper() if ch.isalnum())
    alias, amb = {}, set()
    for field in ["CellLineName", "StrippedCellLineName", "CCLEName"]:
        if field not in meta.columns:
            continue
        for mid, v in meta[field].dropna().items():
            key = norm(v)
            if key in alias and alias[key] != mid:
                amb.add(key)
            else:
                alias[key] = mid
    alias = {k: v for k, v in alias.items() if k not in amb}
    cosmic = meta["COSMICID"].dropna().astype(str).str.replace(r"\.0$", "", regex=True)
    vc = cosmic.value_counts()
    cm = {v: k for k, v in cosmic.items() if vc[v] == 1}
    comp = pd.read_csv(DRUG_BASE / "depmap_portal_20260620/PortalCompounds.csv").set_index("CompoundID")

    tables = []
    for tag in ["GDSC1", "GDSC2"]:
        d = pd.read_csv(DRUG_BASE / f"gdsc/{tag}_fitted_dose_response_24Jul22.csv")
        mid = d["CELL_LINE_NAME"].map(lambda n: alias.get(norm(n)))
        mid = mid.fillna(d["COSMIC_ID"].astype(str).str.replace(r"\.0$", "", regex=True).map(cm))
        tables.append(pd.DataFrame({"source": f"{tag}_LN_IC50", "id": mid, "drug": d["DRUG_NAME"].astype(str).str.lower().str.strip(), "response": d["LN_IC50"]}))
    d = pd.read_csv(DRUG_BASE / "prism/secondary-screen-dose-response-curve-parameters.csv", low_memory=False)
    tables.append(pd.DataFrame({"source": "PRISM_AUC", "id": d["depmap_id"], "drug": d["name"].astype(str).str.lower().str.strip(), "response": d["auc"]}))
    for tag in ["GDSC1", "GDSC2", "CTRP"]:
        d = pd.read_csv(DRUG_BASE / f"depmap_portal_20260620/{tag}AUCMatrix.csv", index_col=0)
        lg = d.rename_axis("id").reset_index().melt(id_vars="id", var_name="compound", value_name="response").dropna(subset=["response"])
        lg["drug"] = lg["compound"].map(comp["CompoundName"]).astype(str).str.lower().str.strip()
        lg["source"] = f"{tag}_AUC"
        tables.append(lg[["source", "id", "drug", "response"]])
    out = []
    for t in tables:
        t = t.dropna(subset=["id", "drug", "response"])
        t = t[t["drug"] != "nan"]
        out.append(t.groupby(["source", "id", "drug"], as_index=False)["response"].mean())
    return pd.concat(out, ignore_index=True)


def vectorized_partial_corr(ry: np.ndarray, Rx: np.ndarray, C: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Compute partial rank correlation between 1D ranked `ry` (n,) and 2D ranked `Rx` (n, m) given covariates `C`."""
    n = len(ry)
    if C is None or C.shape[1] == 0:
        ey = ry - ry.mean()
        Ex = Rx - Rx.mean(axis=0, keepdims=True)
        df = n - 2
    else:
        A = np.column_stack([np.ones(n), C])
        Y_all = np.column_stack([ry, Rx])
        B = np.linalg.lstsq(A, Y_all, rcond=None)[0]
        E_all = Y_all - A @ B
        ey = E_all[:, 0]
        Ex = E_all[:, 1:]
        df = max(2, n - 2 - C.shape[1])
    ey_norm = np.sqrt(max(np.sum(ey * ey), 1e-12))
    Ex_norm = np.maximum(np.sqrt(np.sum(Ex * Ex, axis=0)), 1e-12)
    r = (Ex.T @ ey) / (Ex_norm * ey_norm)
    r = np.clip(r, -0.999999, 0.999999)
    t_stat = r * np.sqrt(df / np.maximum(1.0 - r * r, 1e-12))
    p = 2.0 * stats.t.sf(np.abs(t_stat), df)
    return r, p


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_df = pd.read_csv(INDEX_TSV, sep="\t")
    dm_idx = idx_df[idx_df["cohort_id"].str.startswith("DepMap26Q1.")].copy()

    maps = build_site_and_kinase_maps()
    kin_to_col33 = {k: v[v < 33101] for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10}
    kins = sorted(kin_to_col33.keys())
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101}

    # 1. Load all 33 DepMap26Q1 Atlas H5 files (1,763 profiles -> aggregate by ModelID = sid.split('|')[0])
    print(f"[{time.time()-t0:.1f}s] Loading {len(dm_idx)} DepMap26Q1 cohorts ({dm_idx['n_samples'].sum()} profiles)...", flush=True)
    mids_all, v10_list, F_list, byp_list = [], [], [], []
    for _, r in dm_idx.iterrows():
        with h5py.File(r["h5_path"], "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            mids_all.extend([s.split("|")[0] for s in sids])
            v10_list.append(f["v1_0"][:, :33101].astype(np.float32))
            F_list.append(f["F"][:, :33101].astype(np.float32))
            byp_list.append(f["bypass"][:, :33101].astype(np.float32))

    V10_prof = np.vstack(v10_list)
    F_prof = np.vstack(F_list)
    BYP_prof = np.vstack(byp_list)

    # Average duplicate CDS profiles per ModelID
    prof_df = pd.DataFrame({"mid": mids_all, "idx": np.arange(len(mids_all))})
    grp_indices = prof_df.groupby("mid")["idx"].apply(list)
    unique_mids = sorted(grp_indices.index.tolist())
    V10_mat = np.vstack([V10_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])
    F_mat = np.vstack([F_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])
    BYP_mat = np.vstack([BYP_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])
    print(f"[{time.time()-t0:.1f}s] Aggregated to {len(unique_mids)} unique DepMap ModelIDs.", flush=True)

    # KSEA across 88 kinases
    def ksea_mat(X):
        Xd = X.astype(np.float64, copy=False)
        mu = Xd.mean(axis=1, keepdims=True)
        sd = np.maximum(Xd.std(axis=1, keepdims=True), 1e-8)
        Z = np.empty((Xd.shape[0], len(kins)), dtype=np.float64)
        for j, k in enumerate(kins):
            idx = kin_to_col33[k]
            Z[:, j] = (Xd[:, idx].mean(axis=1) - mu[:, 0]) * np.sqrt(len(idx)) / sd[:, 0]
        return pd.DataFrame(Z, index=unique_mids, columns=kins)

    Z_byp = ksea_mat(BYP_mat)   # pure biochemical signaling branch (state = v1_0 - F = bypass)
    Z_v10 = ksea_mat(V10_mat)   # F + bypass
    Z_F = ksea_mat(F_mat)       # protein baseline F

    # Load model-input RNA (depmap_26q1_frozen_v1)
    with h5py.File(VOCAB_H5, "r") as vf:
        rna_genes = list(vf["rna_vocabulary"].asstr()[:])
    with h5py.File(RNA_H5, "r") as rf:
        R_df = pd.DataFrame(rf["rna_reference_quantile"][:].astype(np.float64), index=rf["sample_id"].asstr()[:], columns=rna_genes)

    common_ids = [m for m in unique_mids if m in R_df.index]
    Z_byp = Z_byp.loc[common_ids]
    Z_v10 = Z_v10.loc[common_ids]
    Z_F = Z_F.loc[common_ids]
    R_df = R_df.loc[common_ids]
    Rc = R_df - R_df.mean(axis=0)
    rmu = Rc.mean(axis=1)
    rsd = Rc.std(axis=1).replace(0, 1.0)

    pr = pd.read_csv(PRIOR_TSV, sep="\t", dtype=str)
    pr = pr[pr.has_site.str.lower().eq("true")]
    rk_cols = {}
    for k in kins:
        subs = sorted(set(pr.loc[pr.kinase_gene == k, "substrate_gene"]) & set(Rc.columns))
        if len(subs) >= 5:
            rk_cols[k] = (Rc[subs].mean(axis=1) - rmu) * np.sqrt(len(subs)) / rsd
    Z_rnaksea = pd.DataFrame(rk_cols, index=common_ids)

    # Assemble module scores across 5 layers: v10_bypass, v10_total, v10_F, rna_ksea, kinase_mrna
    score_cols = {}
    for mod_name, m_kins in MODULES.items():
        score_cols[f"{mod_name}|v10_bypass"] = zvec(zdf(Z_byp[[k for k in m_kins if k in Z_byp]]).mean(axis=1).values)
        score_cols[f"{mod_name}|v10_total"] = zvec(zdf(Z_v10[[k for k in m_kins if k in Z_v10]]).mean(axis=1).values)
        score_cols[f"{mod_name}|v10_F"] = zvec(zdf(Z_F[[k for k in m_kins if k in Z_F]]).mean(axis=1).values)
        score_cols[f"{mod_name}|rna_ksea"] = zvec(zdf(Z_rnaksea[[k for k in m_kins if k in Z_rnaksea]]).mean(axis=1).values)
        score_cols[f"{mod_name}|kinase_mrna"] = zvec(zdf(Rc[[k for k in m_kins if k in Rc]]).mean(axis=1).values)

    prolif_s = pd.Series(zvec(zdf(Rc[[g for g in PROLIF if g in Rc]]).mean(axis=1).values), index=common_ids, name="prolif")
    S_df = pd.DataFrame(score_cols, index=common_ids)

    # Also extract canonical single-site scores for targeted drug validation
    mid_to_row = {m: i for i, m in enumerate(unique_mids)}
    c_rows = [mid_to_row[m] for m in common_ids]
    site_score_cols = {}
    for fam_m, gs in BIOMARKER_SITES:
        if gs in gene_site_to_col:
            col_i = gene_site_to_col[gs]
            site_score_cols[f"{fam_m}|{gs}|bypass"] = zvec(BYP_mat[c_rows, col_i])
            site_score_cols[f"{fam_m}|{gs}|v10_total"] = zvec(V10_mat[c_rows, col_i])
            pgene = gs.split(":")[0]
            if pgene in Rc.columns:
                site_score_cols[f"{fam_m}|{gs}|parent_mrna"] = zvec(Rc[pgene].values)
    Site_df = pd.DataFrame(site_score_cols, index=common_ids)

    meta = pd.read_csv(MODEL_CSV).drop_duplicates("ModelID").set_index("ModelID")
    print(f"[{time.time()-t0:.1f}s] Loading 6 DepMap drug screens...", flush=True)
    D = load_drug_responses(meta)
    D = D[D["id"].isin(S_df.index)].copy()
    D["rk"] = D.groupby(["source", "drug"])["response"].rank(pct=True)
    gen_sens = D.groupby(["source", "id"])["rk"].mean().rename("general")

    print(f"[{time.time()-t0:.1f}s] Running vectorized partial rank correlations across {D[['source','drug']].drop_duplicates().shape[0]} (screen, drug) curves...", flush=True)
    col_names = list(S_df.columns)
    all_rows = []
    incremental_rows = []  # M2 + matched RNA-KSEA + Kinase_mRNA!
    site_drug_rows = []

    # Pre-index everything onto integer row positions 0..len(common_ids)-1 for ultra-fast slicing!
    id_to_pos = {m: i for i, m in enumerate(common_ids)}
    X_full = S_df.values
    Site_full = Site_df.values
    prolif_full = prolif_s.values
    lin_series = meta["OncotreeLineage"].reindex(common_ids).fillna("Unknown")
    top_lins = lin_series.value_counts()
    keep_lins_global = top_lins[top_lins >= 8].index
    lin_dummies_full = pd.get_dummies(lin_series.where(lin_series.isin(keep_lins_global), "other"), drop_first=True).astype(np.float64).values
    is_solid_full = (~lin_series.isin(HEME)).values

    def fast_col_ranks(M2d: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(M2d, axis=0), axis=0).astype(np.float64)

    for src, D_src in D.groupby("source"):
        gen_map = gen_sens.loc[src].to_dict()
        gen_full = np.array([gen_map.get(m, np.nan) for m in common_ids], dtype=np.float64)
        for drug, g in D_src.groupby("drug"):
            if len(g) < MIN_N:
                continue
            pos = np.array([id_to_pos[i] for i in g["id"].values if i in id_to_pos], dtype=np.int32)
            y_vals = g["response"].values
            ok_g = np.isfinite(gen_full[pos]) & np.isfinite(prolif_full[pos]) & np.isfinite(y_vals)
            pos = pos[ok_g]
            y_vals = y_vals[ok_g]
            if len(pos) < MIN_N or len(np.unique(y_vals)) < 5:
                continue

            for model in ("M0", "M1", "M2", "M3"):
                if model == "M3":
                    sm = is_solid_full[pos]
                    if sm.sum() < MIN_N:
                        continue
                    p_use = pos[sm]
                    y_use = y_vals[sm]
                else:
                    p_use = pos
                    y_use = y_vals
                n_h = len(p_use)
                ry = stats.rankdata(y_use)
                Rx = fast_col_ranks(X_full[p_use])

                if model == "M0":
                    C = None
                else:
                    Ld = lin_dummies_full[p_use]
                    # Keep only dummy cols with >=3 lines in this subset to avoid rank deficiency
                    Ld = Ld[:, Ld.sum(axis=0) >= 3]
                    if model == "M1":
                        C = Ld
                    else:
                        C = np.column_stack([Ld, stats.rankdata(gen_full[p_use]), stats.rankdata(prolif_full[p_use])])

                r_vec, p_vec = vectorized_partial_corr(ry, Rx, C)
                for j, cname in enumerate(col_names):
                    mod_n, lay_n = cname.split("|")
                    all_rows.append((src, drug, model, mod_n, lay_n, n_h, float(r_vec[j]), float(p_vec[j])))

                # If this drug belongs to a target family and model == M2, also test M2 + matched Kinase_mRNA + RNA-KSEA AND canonical sites!
                if model == "M2":
                    for fam_m, dset in TARGET_DRUGS.items():
                        if drug in dset:
                            rk_idx = col_names.index(f"{fam_m}|rna_ksea")
                            km_idx = col_names.index(f"{fam_m}|kinase_mrna")
                            by_idx = col_names.index(f"{fam_m}|v10_bypass")
                            vt_idx = col_names.index(f"{fam_m}|v10_total")
                            C_plus_rna = np.column_stack([C, Rx[:, rk_idx], Rx[:, km_idx]])
                            r_inc, p_inc = vectorized_partial_corr(ry, Rx[:, [by_idx, vt_idx]], C_plus_rna)
                            incremental_rows.append({
                                "source": src, "drug": drug, "module": fam_m, "n": n_h,
                                "rho_M2_bypass": float(r_vec[by_idx]), "p_M2_bypass": float(p_vec[by_idx]),
                                "rho_M2_total": float(r_vec[vt_idx]), "p_M2_total": float(p_vec[vt_idx]),
                                "rho_M2_rna_ksea": float(r_vec[rk_idx]), "p_M2_rna_ksea": float(p_vec[rk_idx]),
                                "rho_M2_kinase_mrna": float(r_vec[km_idx]), "p_M2_kinase_mrna": float(p_vec[km_idx]),
                                "rho_M2_plus_RNA_bypass": float(r_inc[0]), "p_M2_plus_RNA_bypass": float(p_inc[0]),
                                "rho_M2_plus_RNA_total": float(r_inc[1]), "p_M2_plus_RNA_total": float(p_inc[1]),
                            })
                            # Single-site readout on M2
                            f_site_idx = [si for si, c in enumerate(Site_df.columns) if c.startswith(f"{fam_m}|")]
                            f_site_cols = [Site_df.columns[si] for si in f_site_idx]
                            if f_site_cols:
                                Rs = fast_col_ranks(Site_full[p_use][:, f_site_idx])
                                rs_v, ps_v = vectorized_partial_corr(ry, Rs, C)
                                for sj, scname in enumerate(f_site_cols):
                                    _, gs_lbl, sl_lbl = scname.split("|")
                                    site_drug_rows.append({
                                        "source": src, "drug": drug, "module": fam_m, "biomarker_site": gs_lbl,
                                        "layer": sl_lbl, "n": n_h, "rho_M2": float(rs_v[sj]), "p_M2": float(ps_v[sj]),
                                    })

    res_df = pd.DataFrame(all_rows, columns=["source", "drug", "model", "module", "layer", "n", "rho", "p"])
    # Compute exact ascending percentile of each drug within (source, model, module, layer) across all screened drugs!
    res_df["drug_pct_ascending"] = res_df.groupby(["source", "model", "module", "layer"])["rho"].rank(pct=True) * 100.0
    res_df["n_drugs_in_screen"] = res_df.groupby(["source", "model", "module", "layer"])["rho"].transform("count")

    # Save focus drug table (all target drugs across all screens & models)
    all_target_set = set().union(*TARGET_DRUGS.values())
    focus_df = res_df[res_df["drug"].isin(all_target_set)].copy()
    # Keep matched module rows
    matched_mask = np.array([r_drug in TARGET_DRUGS[r_mod] for r_drug, r_mod in zip(focus_df["drug"], focus_df["module"])])
    matched_df = focus_df[matched_mask].sort_values(["module", "drug", "source", "model", "layer"])
    matched_df.to_csv(OUT_DIR / "MATCHED_TARGET_DRUGS_ALL_SCREENS_MODELS.tsv", sep="\t", index=False)

    inc_df = pd.DataFrame(incremental_rows).sort_values(["module", "rho_M2_plus_RNA_bypass"])
    inc_df.to_csv(OUT_DIR / "INCREMENTAL_OVER_RNA_M2_TARGET_DRUGS.tsv", sep="\t", index=False)
    site_d_df = pd.DataFrame(site_drug_rows)
    site_d_df.to_csv(OUT_DIR / "CANONICAL_BIOMARKER_SITES_DEPMAP_M2.tsv", sep="\t", index=False)

    # Stratified Summary + 10,000x Drug-Set Permutation Test per (module, model, layer)
    print(f"[{time.time()-t0:.1f}s] Running 10,000x drug-set permutation tests across 5 families x 4 models...", flush=True)
    rng = np.random.default_rng(20261125)
    n_perm = 10000
    sum_rows = []

    for mod_name, dset in TARGET_DRUGS.items():
        sub_mod = res_df[res_df["module"] == mod_name]
        for model in ("M0", "M1", "M2", "M3"):
            sub_mm = sub_mod[sub_mod["model"] == model]
            # Pivot across layers for paired Wilcoxon on matched drug-screen curves
            m_hit = sub_mm[sub_mm["drug"].isin(dset)]
            piv_pct = m_hit.pivot_table(index=["source", "drug"], columns="layer", values="drug_pct_ascending")
            piv_rho = m_hit.pivot_table(index=["source", "drug"], columns="layer", values="rho")
            if len(piv_pct) == 0:
                continue

            # Pre-group full drug rank pools by source for fast permutation
            by_layer_src = {}
            for lay in ("v10_bypass", "v10_total", "v10_F", "rna_ksea", "kinase_mrna"):
                sub_l = sub_mm[sub_mm["layer"] == lay]
                pools, sizes, obs_pcts = [], [], []
                for src, sgrp in sub_l.groupby("source"):
                    hits_s = sgrp[sgrp["drug"].isin(dset)]["drug_pct_ascending"].values
                    if len(hits_s) > 0:
                        pools.append(sgrp["drug_pct_ascending"].values)
                        sizes.append(len(hits_s))
                        obs_pcts.extend(hits_s.tolist())
                obs_med = float(np.median(obs_pcts))
                # Draw random drug subsets of identical size per screen 10,000 times
                draws = []
                for pool, sz in zip(pools, sizes):
                    idx_d = rng.integers(0, len(pool), size=(n_perm, sz))
                    draws.append(pool[idx_d])
                all_draws = np.hstack(draws)  # (n_perm, total_curves)
                null_meds = np.median(all_draws, axis=1)
                perm_p = float((1 + np.sum(null_meds <= obs_med)) / (1 + n_perm))
                by_layer_src[lay] = (obs_med, float(np.median(piv_rho[lay].dropna())), perm_p)

            def pwil(la, lb):
                ab = piv_pct[[la, lb]].dropna()
                if len(ab) < 4:
                    return np.nan
                df_v = ab[la].values - ab[lb].values
                return float(stats.wilcoxon(df_v, alternative="less").pvalue) if not np.allclose(df_v, 0) else 1.0

            sum_rows.append({
                "module": mod_name,
                "model": model,
                "n_drug_screen_curves": len(piv_pct),
                "n_unique_drugs": piv_pct.index.get_level_values("drug").nunique(),
                "med_pct_v10_bypass": by_layer_src["v10_bypass"][0],
                "med_pct_v10_total": by_layer_src["v10_total"][0],
                "med_pct_v10_F": by_layer_src["v10_F"][0],
                "med_pct_rna_ksea": by_layer_src["rna_ksea"][0],
                "med_pct_kinase_mrna": by_layer_src["kinase_mrna"][0],
                "med_rho_v10_bypass": by_layer_src["v10_bypass"][1],
                "med_rho_v10_total": by_layer_src["v10_total"][1],
                "med_rho_rna_ksea": by_layer_src["rna_ksea"][1],
                "med_rho_kinase_mrna": by_layer_src["kinase_mrna"][1],
                "perm10k_p_v10_bypass": by_layer_src["v10_bypass"][2],
                "perm10k_p_v10_total": by_layer_src["v10_total"][2],
                "perm10k_p_rna_ksea": by_layer_src["rna_ksea"][2],
                "perm10k_p_kinase_mrna": by_layer_src["kinase_mrna"][2],
                "wilcoxon_bypass_vs_mrna_p": pwil("v10_bypass", "kinase_mrna"),
                "wilcoxon_total_vs_mrna_p": pwil("v10_total", "kinase_mrna"),
                "wilcoxon_bypass_vs_rnaksea_p": pwil("v10_bypass", "rna_ksea"),
            })

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "STRATIFIED_DEPMAP_PATHWAY_SUMMARY.tsv", sep="\t", index=False)

    # Lineage distribution of module bypass scores (to show cross-lineage signaling landscape across 33 DepMap lineages)
    lin_s = meta["OncotreeLineage"].reindex(S_df.index).fillna("Unknown")
    lin_df = S_df[[f"{m}|v10_bypass" for m in MODULES]].copy()
    lin_df["OncotreeLineage"] = lin_s.values
    lin_sum = lin_df.groupby("OncotreeLineage").agg(["count", "median"])
    lin_sum.columns = [f"{a}_{b}" for a, b in lin_sum.columns]
    lin_sum.reset_index().to_csv(OUT_DIR / "DEPMAP_LINEAGE_BYPASS_LANDSCAPE.tsv", sep="\t", index=False)

    print(f"[Step4D] Completed in {time.time()-t0:.1f}s.", flush=True)
    print("\n=== STRATIFIED DEPMAP SUMMARY (5 FAMILIES x M0..M3) ===")
    cols_show = ["module", "model", "n_drug_screen_curves", "med_pct_v10_bypass", "med_pct_v10_total", "med_pct_rna_ksea", "med_pct_kinase_mrna", "perm10k_p_v10_bypass", "perm10k_p_v10_total", "wilcoxon_bypass_vs_mrna_p", "wilcoxon_total_vs_mrna_p"]
    print(sum_df[cols_show].to_string(index=False))

    print("\n=== TOP INCREMENTAL HITS OVER MATCHED RNA (M2 + RNA-KSEA + Kinase_mRNA, p < 0.01) ===")
    sig_inc = inc_df[(inc_df["p_M2_plus_RNA_bypass"] < 0.01) | (inc_df["p_M2_plus_RNA_total"] < 0.01)].head(25)
    print(sig_inc[["module", "drug", "source", "n", "rho_M2_bypass", "rho_M2_total", "rho_M2_kinase_mrna", "rho_M2_plus_RNA_bypass", "p_M2_plus_RNA_bypass", "rho_M2_plus_RNA_total", "p_M2_plus_RNA_total"]].to_string(index=False))

    print("\n=== TOP CANONICAL PHOSPHOSITE DRUG SENSITIVITY HITS (M2, bypass p < 0.005) ===")
    piv_s = site_d_df.pivot_table(index=["module", "biomarker_site", "drug", "source", "n"], columns="layer", values=["rho_M2", "p_M2"])
    piv_s.columns = [f"{a}_{b}" for a, b in piv_s.columns]
    piv_s = piv_s.reset_index().sort_values("rho_M2_bypass")
    piv_s.to_csv(OUT_DIR / "CANONICAL_SITES_DEPMAP_PIVOT_M2.tsv", sep="\t", index=False)
    print(piv_s.head(20)[["module", "biomarker_site", "drug", "source", "n", "rho_M2_bypass", "p_M2_bypass", "rho_M2_v10_total", "rho_M2_parent_mrna"]].to_string(index=False))


if __name__ == "__main__":
    main()
