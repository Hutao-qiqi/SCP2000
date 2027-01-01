"""Evaluates kinase inhibitor toxicity prediction across 83 approved drugs in OpenFDA FAERS and
25 drugs in SIDER using normal human cell atlases and Human Protein Atlas reference
matrices. Outputs benchmark, cross-organ specificity, drug profile, positive-control
mechanism, and clinical trial bridge tables with bootstrap confidence intervals, permutation
nulls, and Benjamini-Hochberg correction.
"""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130")))
DATA_DIR = (Path(os.environ["REPRO_DATA_DIR"]) if "REPRO_DATA_DIR" in os.environ and (Path(os.environ["REPRO_DATA_DIR"]) / "fda_kinase_inhibitors_raw_check.tsv").exists() else ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130/data")
TAB_DIR = OUT_DIR / "tables"

rng = np.random.default_rng(20261130)


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving NaN positions."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ord = pv[order] * (float(m) / ranks)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = q_ord
    q[ok] = q_valid
    return q


# Canonical 7 Organ-Toxicity <-> Normal Cell-Type Pairs
CANONICAL_PAIRS = [
    ("Hypertension", "Hypertension", "Vascular_Endothelial", "Vascular_Endothelial",
     ["vascular endothelial cells"],
     ["HYPERTENSION", "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "HYPERTENSIVE CRISIS"]),
    ("Skin_Rash", "Skin_Rash", "Epidermal_Keratinocyte", "Epidermal_Keratinocyte",
     ["basal keratinocytes", "suprabasal keratinocytes"],
     ["RASH", "RASH MACULO-PAPULAR", "DERMATITIS ACNEIFORM", "ACNE", "ERYTHEMA", "PARONYCHIA", "SKIN FISSURES", "DRY SKIN"]),
    ("Diarrhea_Colitis", "Diarrhea_Colitis", "Intestinal_Epithelial", "Intestinal_Epithelial",
     ["enterocytes", "colonocytes", "enteric stem cells", "enteric transient amplifying cells"],
     ["DIARRHOEA", "COLITIS", "ENTEROCOLITIS", "FREQUENT BOWEL MOVEMENTS"]),
    ("Bleeding_Hemorrhage", "Bleeding_Hemorrhage", "Platelet_Megakaryocyte", "Platelet_Megakaryocyte",
     ["platelets", "megakaryocytes", "megakaryocyte progenitors", "megakaryocyte-erythroid progenitors"],
     ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "PURPURA", "ECCHYMOSIS"]),
    ("Myelosuppression", "Myelosuppression", "Hematopoietic_Progenitor", "Hematopoietic_Progenitor",
     ["hematopoietic stem cells", "erythrocyte progenitors", "neutrophil progenitors", "monocyte progenitors", "megakaryocyte-erythroid progenitors"],
     ["NEUTROPENIA", "THROMBOCYTOPENIA", "ANAEMIA", "LEUKOPENIA", "FEBRILE NEUTROPENIA", "PANCYTOPENIA", "MYELOSUPPRESSION"]),
    ("Pneumonitis_ILD", "Pneumonitis_ILD", "Alveolar_Epithelial", "Alveolar_Epithelial",
     ["alveolar cells type 1", "alveolar cells type 2", "transitional alveolar cells"],
     ["PNEUMONITIS", "INTERSTITIAL LUNG DISEASE", "PULMONARY FIBROSIS", "PULMONARY TOXICITY"]),
    ("Hepatotoxicity", "Hepatotoxicity", "Hepatocyte_Biliary", "Hepatocyte_Biliary",
     ["hepatocytes", "cholangiocytes"],
     ["ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATOTOXICITY", "HEPATIC FUNCTION ABNORMAL", "BLOOD BILIRUBIN INCREASED"]),
]


def boot_auc_ci(y, s, n_boot=2000):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(y)
    y, s = y[ok], s[ok]
    auc0 = float(roc_auc_score(y, s))
    pos_i = np.where(y == 1)[0]
    neg_i = np.where(y == 0)[0]
    b_aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pi = rng.choice(pos_i, size=len(pos_i), replace=True)
        ni = rng.choice(neg_i, size=len(neg_i), replace=True)
        idx = np.concatenate([pi, ni])
        b_aucs[b] = roc_auc_score(y[idx], s[idx])
    _, p_mwu = mannwhitneyu(s[pos_i], s[neg_i], alternative="greater")
    return auc0, float(np.percentile(b_aucs, 2.5)), float(np.percentile(b_aucs, 97.5)), float(p_mwu)


def perm_null(y, s, n_perm=1000):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(y)
    y, s = y[ok], s[ok]
    auc0 = roc_auc_score(y, s)
    p_aucs = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        yp = rng.permutation(y)
        p_aucs[i] = roc_auc_score(yp, s)
    emp_p = (1 + np.sum(p_aucs >= auc0)) / (n_perm + 1)
    return float(np.mean(p_aucs)), float(np.percentile(p_aucs, 95)), float(emp_p)


def _agg_targets(vec: np.ndarray, t_ix: list[int], mode: str = "mean") -> float:
    if not t_ix:
        return float("nan")
    return float(np.mean(vec[t_ix])) if mode == "mean" else float(np.max(vec[t_ix]))


def _safe_auc(y_arr: np.ndarray, s_arr) -> float:
    s = np.asarray(s_arr, dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(y_arr)
    if int(ok.sum()) < 4 or len(np.unique(y_arr[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y_arr[ok], s[ok]))


def _safe_spearman(x_arr, y_arr) -> float:
    x = np.asarray(x_arr, dtype=np.float64)
    y = np.asarray(y_arr, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 4:
        return float("nan")
    return float(spearmanr(x[ok], y[ok])[0])


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Drugs, OpenFDA FAERS (83 drugs), SIDER 4.1 (25 drugs)
    df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
    drug_list = df_drugs["drug_name"].tolist()
    df_faers = pd.concat([
        pd.read_csv(DATA_DIR / "openfda_faers_83drugs_exact_ror.tsv", sep="\t"),
        pd.read_csv(DATA_DIR / "openfda_lvef_vs_qt.tsv", sep="\t"),
    ], ignore_index=True).drop_duplicates(["drug_name", "toxicity"])
    df_sider_pt = pd.read_csv(DATA_DIR / "sider_matched_pt.tsv", sep="\t")
    df_sider_freq = pd.read_csv(DATA_DIR / "sider_matched_freq.tsv", sep="\t")

    total_faers_ki_reports = int(df_faers.groupby("drug_name")["n_drug_total"].first().sum())
    print(f"Total deduplicated per-drug FDA FAERS reports across 83 kinase inhibitors: {total_faers_ki_reports:,}")

    # 2. Load Both Normal Human Single-Cell Atlases
    z_sc = np.load(DATA_DIR / "sc_ref_5686_normal_matrices.npz", allow_pickle=True)
    sc_lins = [str(x) for x in z_sc["lineages"]]
    hgnc_422 = [str(x) for x in z_sc["hgnc_422"]]
    kdir_names = [str(x) for x in read_archive(z_sc, "kdir_names")]

    z_hpa = np.load(DATA_DIR / "hpa155_normal_sc_v2_decoded.npz", allow_pickle=True)
    hpa_cts = [str(x) for x in z_hpa["cell_types"]]
    hpa_genes = [str(x) for x in z_hpa["gene_names"]]
    hpa_g2i = {g: i for i, g in enumerate(hpa_genes)}
    X_hpa_log2 = np.log2(np.maximum(z_hpa["X_cpm"], 0.0) + 1.0)
    prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")

    mRNA_hpa = np.zeros_like(read_archive(z_hpa, "P_pathway"), dtype=np.float64)
    SubRNA_hpa = np.zeros_like(read_archive(z_hpa, "P_pathway"), dtype=np.float64)
    for ki, k in enumerate(hgnc_422):
        if k in hpa_g2i:
            mRNA_hpa[:, ki] = X_hpa_log2[:, hpa_g2i[k]]
        s_genes = [hpa_g2i[g] for g in set(prior_df[prior_df["kinase_gene"] == k]["substrate_gene"].dropna().astype(str)) if g in hpa_g2i]
        SubRNA_hpa[:, ki] = X_hpa_log2[:, s_genes].mean(axis=1) if s_genes else mRNA_hpa[:, ki]

    k_to_idx = {h: i for i, h in enumerate(hgnc_422)}
    for i, e in enumerate(kdir_names):
        k_to_idx[e] = i
    sc_l2i = {l: i for i, l in enumerate(sc_lins)}
    hpa_c2i = {c: i for i, c in enumerate(hpa_cts)}

    # Check Tahoe/sci-Plex overlap in DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5
    cmap_p = ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5"
    cmap_drugs = set()
    if cmap_p.exists():
        with h5py.File(cmap_p, "r") as f:
            for grp in f.keys():
                if isinstance(f[grp], h5py.Group) and "drug_names" in f[grp]:
                    for dn in f[grp]["drug_names"][:]:
                        cmap_drugs.add((dn.decode() if isinstance(dn, bytes) else str(dn)).strip().lower())
    n_cmap_overlap = sum(1 for d in drug_list if d.lower() in cmap_drugs)
    print(f"Drugs in Tahoe/sci-Plex DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5: {n_cmap_overlap} / {len(drug_list)}")

    # Helper to extract lineage x kinase matrices for both Atlases
    # Primary unified readout: P_pathway (raw uncentered predicted kinase signaling in normal cells)
    # Matched baselines: Target mRNA (log2(CPM+1)) and Substrate-gene mRNA (log2(CPM+1)) and F0 linear parent-RNA baseline
    N_PAIRS = len(CANONICAL_PAIRS)
    sc_v2_mat = np.zeros((N_PAIRS, len(hgnc_422)))
    sc_mrna_mat = np.zeros((N_PAIRS, len(hgnc_422)))
    sc_subrna_mat = np.zeros((N_PAIRS, len(hgnc_422)))
    sc_f0_mat = np.zeros((N_PAIRS, len(hgnc_422)))

    hpa_v2_mat = np.zeros((N_PAIRS, len(hgnc_422)))
    hpa_mrna_mat = np.zeros((N_PAIRS, len(hgnc_422)))
    hpa_subrna_mat = np.zeros((N_PAIRS, len(hgnc_422)))

    for pi, (_, _, sc_lin, _, hpa_list, _) in enumerate(CANONICAL_PAIRS):
        li = sc_l2i[sc_lin]
        sc_v2_mat[pi] = read_archive(z_sc, "mat_ppath")[li]
        sc_mrna_mat[pi] = z_sc["mat_mRNA"][li]
        sc_subrna_mat[pi] = z_sc["mat_SubmRNA"][li]
        sc_f0_mat[pi] = z_sc["mat_F0sub"][li]

        c_ix = [hpa_c2i[c] for c in hpa_list]
        hpa_v2_mat[pi] = read_archive(z_hpa, "P_pathway")[c_ix].mean(axis=0)
        hpa_mrna_mat[pi] = mRNA_hpa[c_ix].mean(axis=0)
        hpa_subrna_mat[pi] = SubRNA_hpa[c_ix].mean(axis=0)

    # Evaluate Benchmark Supplementary Table S1 (FAERS 83 drugs + SIDER 25 drugs) & Cross-Organ Specificity Matrix Supplementary Table S2
    t1_rows = []
    cross_sc = np.zeros((N_PAIRS, N_PAIRS))  # row = cell type, col = toxicity
    cross_hpa = np.zeros((N_PAIRS, N_PAIRS))

    drug_t_indices = [
        sorted({k_to_idx[t.strip()] for t in str(dr["all_targets"]).split(",") if t.strip() in k_to_idx})
        for _, dr in df_drugs.iterrows()
    ]

    for col_j, (tox_en, tox_zh, sc_lin, cell_zh, hpa_list, sider_pts) in enumerate(CANONICAL_PAIRS):
        sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
        y_faers = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in drug_list])
        ror_cont = np.array([float(sub_f.loc[d, "log2_ROR"]) for d in drug_list])

        # Cross-organ matrix (mean target signaling across each of the 7 cell types predicting toxicity col_j)
        for row_i in range(N_PAIRS):
            s_sc_ij = [_agg_targets(sc_v2_mat[row_i], t_ix, "mean") for t_ix in drug_t_indices]
            s_hp_ij = [_agg_targets(hpa_v2_mat[row_i], t_ix, "mean") for t_ix in drug_t_indices]
            cross_sc[row_i, col_j] = _safe_auc(y_faers, s_sc_ij)
            cross_hpa[row_i, col_j] = _safe_auc(y_faers, s_hp_ij)

        # Matched cell type scores (row_i == col_j)
        for atlas_name, v2_M, mr_M, sub_M in [
            ("Atlas_v2_Normal_SC_5686", sc_v2_mat, sc_mrna_mat, sc_subrna_mat),
            ("HPA_Normal_SC_155", hpa_v2_mat, hpa_mrna_mat, hpa_subrna_mat),
        ]:
            s_v2_mean = np.array([_agg_targets(v2_M[col_j], t_ix, "mean") for t_ix in drug_t_indices], dtype=np.float64)
            s_mr_mean = np.array([_agg_targets(mr_M[col_j], t_ix, "mean") for t_ix in drug_t_indices], dtype=np.float64)
            s_sb_mean = np.array([_agg_targets(sub_M[col_j], t_ix, "mean") for t_ix in drug_t_indices], dtype=np.float64)
            ok_eval = np.isfinite(s_v2_mean) & np.isfinite(y_faers)

            s_v2_max = np.array([_agg_targets(v2_M[col_j], t_ix, "max") for t_ix in drug_t_indices], dtype=np.float64)
            s_mr_max = np.array([_agg_targets(mr_M[col_j], t_ix, "max") for t_ix in drug_t_indices], dtype=np.float64)
            s_sb_max = np.array([_agg_targets(sub_M[col_j], t_ix, "max") for t_ix in drug_t_indices], dtype=np.float64)

            auc_v2, lo_v2, hi_v2, p_v2 = boot_auc_ci(y_faers, s_v2_mean)
            auc_mr, lo_mr, hi_mr, p_mr = boot_auc_ci(y_faers, s_mr_mean)
            auc_sb, lo_sb, hi_sb, p_sb = boot_auc_ci(y_faers, s_sb_mean)
            perm_mean, perm_95, perm_p = perm_null(y_faers, s_v2_mean)

            off_diag = [cross_sc[r, col_j] if "Atlas_v2" in atlas_name else cross_hpa[r, col_j] for r in range(N_PAIRS) if r != col_j]

            t1_rows.append({
                "database": "FDA_FAERS_83Drugs",
                "atlas": atlas_name,
                "toxicity_en": tox_en,
                "toxicity_zh": tox_zh,
                "normal_cell_en": sc_lin,
                "normal_cell_zh": cell_zh,
                "n_drugs": int(ok_eval.sum()),
                "n_positive": int(y_faers[ok_eval].sum()),
                "v2_AUROC": round(auc_v2, 4),
                "v2_CI95_low": round(lo_v2, 4),
                "v2_CI95_high": round(hi_v2, 4),
                "v2_MWU_p": p_v2,
                "Target_mRNA_AUROC": round(auc_mr, 4),
                "Delta_vs_mRNA": round(auc_v2 - auc_mr, 4),
                "Transcriptome_Baseline_AUROC": round(auc_sb, 4),
                "Delta_vs_Transcriptome": round(auc_v2 - auc_sb, 4),
                "Perm_Null_Mean_AUROC": round(perm_mean, 4),
                "Perm_p": round(perm_p, 5),
                "OffTarget_Cell_Mean_AUROC": round(float(np.mean(off_diag)), 4),
                "v2_MaxTarget_AUROC": round(_safe_auc(y_faers, s_v2_max), 4),
                "mRNA_MaxTarget_AUROC": round(_safe_auc(y_faers, s_mr_max), 4),
                "v2_Spearman_rho_log2ROR": round(_safe_spearman(s_v2_mean, ror_cont), 4),
                "mRNA_Spearman_rho_log2ROR": round(_safe_spearman(s_mr_mean, ror_cont), 4),
            })

        # SIDER 4.1 Evaluation on the 25 SIDER-indexed approved kinase inhibitors
        sider_drugs = sorted(df_sider_pt["drug_name"].unique())
        sider_d2i = {d: i for i, d in enumerate(drug_list)}
        s_idx_in_83 = [sider_d2i[d] for d in sider_drugs]
        freqs = []
        sider_freq_drugs = set(df_sider_freq["drug_name"].unique())
        sider_pt_drugs = set(df_sider_pt["drug_name"].unique())
        for d in sider_drugs:
            sub_pt = df_sider_pt[(df_sider_pt["drug_name"] == d) & (df_sider_pt["pt_upper"].isin(sider_pts))]
            sub_fr = df_sider_freq[(df_sider_freq["drug_name"] == d) & (df_sider_freq["pt_upper"].isin(sider_pts))]
            if len(sub_fr["freq_val"].dropna()) > 0:
                fv = float(sub_fr["freq_val"].dropna().max())
            elif len(sub_pt) > 0:
                fv = 0.01
            elif (d in sider_freq_drugs) or (d in sider_pt_drugs):
                fv = 0.0
            else:
                fv = float("nan")
            freqs.append(fv)
        freqs = np.array(freqs)
        # Use high label frequency (>=10% "very common" FDA label adverse reaction; if <4 positives, >=1% "common")
        yb_s = (freqs >= 0.10).astype(int)
        if yb_s.sum() < 4:
            yb_s = (freqs >= 0.01).astype(int)
        if 3 <= yb_s.sum() <= len(yb_s) - 3:
            for atlas_name, v2_M, mr_M, sub_M in [
                ("Atlas_v2_Normal_SC_5686", sc_v2_mat, sc_mrna_mat, sc_subrna_mat),
                ("HPA_Normal_SC_155", hpa_v2_mat, hpa_mrna_mat, hpa_subrna_mat),
            ]:
                sv2 = np.array([_agg_targets(v2_M[col_j], drug_t_indices[ii], "mean") for ii in s_idx_in_83], dtype=np.float64)
                smr = np.array([_agg_targets(mr_M[col_j], drug_t_indices[ii], "mean") for ii in s_idx_in_83], dtype=np.float64)
                ssb = np.array([_agg_targets(sub_M[col_j], drug_t_indices[ii], "mean") for ii in s_idx_in_83], dtype=np.float64)
                ok_s = np.isfinite(sv2) & np.isfinite(yb_s)
                auc_v2, lo_v2, hi_v2, p_v2 = boot_auc_ci(yb_s, sv2)
                perm_mean, _, perm_p = perm_null(yb_s, sv2)
                t1_rows.append({
                    "database": "SIDER_4.1_Label_Freq",
                    "atlas": atlas_name,
                    "toxicity_en": tox_en,
                    "toxicity_zh": tox_zh,
                    "normal_cell_en": sc_lin,
                    "normal_cell_zh": cell_zh,
                    "n_drugs": int(ok_s.sum()),
                    "n_positive": int(yb_s[ok_s].sum()),
                    "v2_AUROC": round(auc_v2, 4),
                    "v2_CI95_low": round(lo_v2, 4),
                    "v2_CI95_high": round(hi_v2, 4),
                    "v2_MWU_p": p_v2,
                    "Target_mRNA_AUROC": round(_safe_auc(yb_s, smr), 4),
                    "Delta_vs_mRNA": round(auc_v2 - _safe_auc(yb_s, smr), 4),
                    "Transcriptome_Baseline_AUROC": round(_safe_auc(yb_s, ssb), 4),
                    "Delta_vs_Transcriptome": round(auc_v2 - _safe_auc(yb_s, ssb), 4),
                    "Perm_Null_Mean_AUROC": round(perm_mean, 4),
                    "Perm_p": round(perm_p, 5),
                    "OffTarget_Cell_Mean_AUROC": np.nan,
                    "v2_MaxTarget_AUROC": round(_safe_auc(yb_s, [_agg_targets(v2_M[col_j], drug_t_indices[ii], "max") for ii in s_idx_in_83]), 4),
                    "mRNA_MaxTarget_AUROC": round(_safe_auc(yb_s, [_agg_targets(mr_M[col_j], drug_t_indices[ii], "max") for ii in s_idx_in_83]), 4),
                    "v2_Spearman_rho_log2ROR": round(_safe_spearman(sv2, freqs), 4),
                    "mRNA_Spearman_rho_log2ROR": round(_safe_spearman(smr, freqs), 4),
                })

    df_t1 = pd.DataFrame(t1_rows)
    df_t1["v2_MWU_q_BH"] = np.nan
    df_t1["Perm_q_BH"] = np.nan
    for (_db, _at), _idx_g in df_t1.groupby(["database", "atlas"]).groups.items():
        df_t1.loc[_idx_g, "v2_MWU_q_BH"] = bh_fdr(df_t1.loc[_idx_g, "v2_MWU_p"])
        df_t1.loc[_idx_g, "Perm_q_BH"] = bh_fdr(df_t1.loc[_idx_g, "Perm_p"])
    df_t1.to_csv(TAB_DIR / "TABLE1_NORMAL_SC_TOXICITY_BENCHMARK.tsv", sep="\t", index=False)

    print("\n=== SUMMARY OF TABLE 1: FDA FAERS (83 Drugs) ===")
    for aname in ["Atlas_v2_Normal_SC_5686", "HPA_Normal_SC_155"]:
        sub = df_t1[(df_t1["database"] == "FDA_FAERS_83Drugs") & (df_t1["atlas"] == aname)]
        print(f"\n[{aname}] Mean v2 AUROC = {sub['v2_AUROC'].mean():.4f} vs Target mRNA = {sub['Target_mRNA_AUROC'].mean():.4f} vs Transcriptome = {sub['Transcriptome_Baseline_AUROC'].mean():.4f} vs Off-Target Cell = {sub['OffTarget_Cell_Mean_AUROC'].mean():.4f} vs Perm Null = {sub['Perm_Null_Mean_AUROC'].mean():.4f}")
        print(f"  MaxTarget Mean v2 AUROC = {sub['v2_MaxTarget_AUROC'].mean():.4f} vs MaxTarget mRNA = {sub['mRNA_MaxTarget_AUROC'].mean():.4f}")
        print(sub[["toxicity_zh", "normal_cell_zh", "n_positive", "v2_AUROC", "Target_mRNA_AUROC", "Transcriptome_Baseline_AUROC", "OffTarget_Cell_Mean_AUROC", "Perm_Null_Mean_AUROC", "v2_MWU_p"]].to_string(index=False))

    print("\n=== SUMMARY OF SIDER 4.1 (25 Drugs) ===")
    sub_s = df_t1[(df_t1["database"] == "SIDER_4.1_Label_Freq") & (df_t1["atlas"] == "Atlas_v2_Normal_SC_5686")]
    print(sub_s[["toxicity_zh", "normal_cell_zh", "n_positive", "v2_AUROC", "Target_mRNA_AUROC", "Transcriptome_Baseline_AUROC", "v2_MWU_p"]].to_string(index=False))

    # Save Supplementary Table S2: Cross-Organ Specificity Matrix (7 cell types x 7 toxicities)
    cell_labels = [x[2] for x in CANONICAL_PAIRS]
    tox_labels = [x[0] for x in CANONICAL_PAIRS]
    df_cross_sc = pd.DataFrame(np.round(cross_sc, 4), index=cell_labels, columns=tox_labels)
    df_cross_sc.index.name = "normal_cell_lineage"
    df_cross_sc.to_csv(TAB_DIR / "TABLE2_CROSS_ORGAN_SPECIFICITY_MATRIX_ATLAS_V2.tsv", sep="\t")
    df_cross_hpa = pd.DataFrame(np.round(cross_hpa, 4), index=cell_labels, columns=tox_labels)
    df_cross_hpa.index.name = "normal_cell_lineage"
    df_cross_hpa.to_csv(TAB_DIR / "TABLE2B_CROSS_ORGAN_SPECIFICITY_MATRIX_HPA155.tsv", sep="\t")

    print("\n=== Cross-Organ Specificity Matrix (Atlas v2 Normal SC: Diagonal vs Off-Diagonal) ===")
    print(df_cross_sc.to_string())
    diag_vals = np.diag(cross_sc)
    off_vals = cross_sc[~np.eye(N_PAIRS, dtype=bool)]
    print(f"Diagonal matched AUROC mean = {diag_vals.mean():.4f} vs Off-diagonal mismatched AUROC mean = {off_vals.mean():.4f} (MWU p = {mannwhitneyu(diag_vals, off_vals, alternative='greater')[1]:.4e})")

    # Save Supplementary Table S3: Complete 83-Drug Normal Cell Activity & Real-World Adverse Event Atlas
    t3_rows = []
    sc_v2_colZ = (sc_v2_mat - sc_v2_mat.mean(axis=0, keepdims=True)) / np.maximum(sc_v2_mat.std(axis=0, keepdims=True), 1e-8)
    for di, dr in df_drugs.iterrows():
        d = dr["drug_name"]
        t_ix = drug_t_indices[di]
        row = {
            "drug_name": d,
            "drug_class": dr["drug_class"],
            "primary_kinase_targets": dr["all_targets"],
        }
        sub_f = df_faers[df_faers["drug_name"] == d].set_index("toxicity")
        row["faers_total_reports"] = int(sub_f["n_drug_total"].iloc[0])
        # Top hit normal cell type by selective activity
        row["is_non_protein_lipid_kinase"] = bool(dr.get("is_non_protein_lipid_kinase", False))
        row["downstream_proxy_targets"] = str(dr.get("downstream_proxy_targets", "")) if pd.notna(dr.get("downstream_proxy_targets", "")) else ""
        cell_scores_z = [_agg_targets(sc_v2_colZ[pi], t_ix, "mean") for pi in range(N_PAIRS)]
        if any(np.isfinite(cell_scores_z)):
            best_pi = int(np.nanargmax(cell_scores_z))
            row["top_predicted_normal_cell_en"] = CANONICAL_PAIRS[best_pi][2]
            row["top_predicted_normal_cell_zh"] = CANONICAL_PAIRS[best_pi][3]
            row["predicted_primary_organ_risk_zh"] = CANONICAL_PAIRS[best_pi][1]
        else:
            row["top_predicted_normal_cell_en"] = "Unmapped_NonProtein_LipidKinase"
            row["top_predicted_normal_cell_zh"] = "Unmapped_NonProtein_LipidKinase"
            row["predicted_primary_organ_risk_zh"] = "Unmapped_NonProtein_LipidKinase"
        for pi, (tox_en, tox_zh, sc_lin, _, _, sider_pts) in enumerate(CANONICAL_PAIRS):
            _v2_m = _agg_targets(sc_v2_mat[pi], t_ix, "mean")
            _mr_m = _agg_targets(sc_mrna_mat[pi], t_ix, "mean")
            row[f"v2_{sc_lin}"] = round(_v2_m, 4) if np.isfinite(_v2_m) else np.nan
            row[f"mRNA_{sc_lin}"] = round(_mr_m, 4) if np.isfinite(_mr_m) else np.nan
            row[f"FAERS_ROR_{tox_en}"] = round(float(sub_f.loc[tox_en, "ROR"]), 3)
            row[f"FAERS_pct_{tox_en}"] = round(float(sub_f.loc[tox_en, "prop_pct"]), 2)
            sub_sfr = df_sider_freq[(df_sider_freq["drug_name"] == d) & (df_sider_freq["pt_upper"].isin(sider_pts))]["freq_val"].dropna()
            row[f"SIDER_pct_{tox_en}"] = round(float(sub_sfr.max() * 100.0), 1) if len(sub_sfr) > 0 else np.nan
        t3_rows.append(row)
    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(TAB_DIR / "TABLE3_83_APPROVED_KINASE_DRUGS_NORMAL_CELL_PROFILES.tsv", sep="\t", index=False)

    # Save Supplementary Table S4: Positive Controls Summary (VEGFR->Endothelial/HTN, EGFR/HER2->Keratinocyte/Rash & Gut/Diarrhea, BTK->Platelet/Bleeding, FLT3/JAK->Marrow/Cytopenia)
    pos_ctrl_specs = [
        ("VEGFR Inhibitors (n=12)", ["VEGFR_TKI", "BCR_ABL_VEGFR_TKI"], "Hypertension", "Vascular_Endothelial", 0),
        ("EGFR/HER2 Inhibitors (n=9)", ["EGFR_HER_TKI"], "Skin_Rash", "Epidermal_Keratinocyte", 1),
        ("EGFR/HER2 Inhibitors (n=9)", ["EGFR_HER_TKI"], "Diarrhea_Colitis", "Intestinal_Epithelial", 2),
        ("BTK Inhibitors (n=4)", ["BTK_TKI"], "Bleeding_Hemorrhage", "Platelet_Megakaryocyte", 3),
        ("FLT3/JAK/ABL Inhibitors (n=19)", ["FLT3_CSF1R", "JAK_SYK_ROCK", "ABL_KIT_PDGFR_TKI"], "Myelosuppression", "Hematopoietic_Progenitor", 4),
    ]
    t4_rows = []
    for label, dclasses, tox_en, sc_lin, pi in pos_ctrl_specs:
        in_mask = df_t3["drug_class"].isin(dclasses)
        ror_in = df_t3.loc[in_mask, f"FAERS_ROR_{tox_en}"]
        ror_out = df_t3.loc[~in_mask, f"FAERS_ROR_{tox_en}"]
        pct_in = df_t3.loc[in_mask, f"FAERS_pct_{tox_en}"]
        pct_out = df_t3.loc[~in_mask, f"FAERS_pct_{tox_en}"]
        sider_in = df_t3.loc[in_mask, f"SIDER_pct_{tox_en}"].dropna()
        v2_in = df_t3.loc[in_mask, f"v2_{sc_lin}"]
        v2_out = df_t3.loc[~in_mask, f"v2_{sc_lin}"]
        _, p_ror = mannwhitneyu(ror_in.dropna(), ror_out.dropna(), alternative="greater")
        _, p_v2 = mannwhitneyu(v2_in.dropna(), v2_out.dropna(), alternative="greater")
        t4_rows.append({
            "positive_control_group": label,
            "target_normal_cell": sc_lin,
            "organ_toxicity": tox_en,
            "n_class_drugs": int(in_mask.sum()),
            "v2_activity_class_median": round(float(v2_in.median()), 4),
            "v2_activity_other_median": round(float(v2_out.median()), 4),
            "v2_enrichment_p": p_v2,
            "FAERS_ROR_class_median": round(float(ror_in.median()), 2),
            "FAERS_ROR_other_median": round(float(ror_out.median()), 2),
            "FAERS_pct_class_median": round(float(pct_in.median()), 2),
            "FAERS_pct_other_median": round(float(pct_out.median()), 2),
            "FAERS_enrichment_p": p_ror,
            "SIDER_label_pct_median": round(float(sider_in.median()), 1) if len(sider_in) > 0 else np.nan,
        })
    df_t4 = pd.DataFrame(t4_rows)
    df_t4["v2_enrichment_q_BH"] = bh_fdr(df_t4["v2_enrichment_p"])
    df_t4["FAERS_enrichment_q_BH"] = bh_fdr(df_t4["FAERS_enrichment_p"])
    df_t4.to_csv(TAB_DIR / "TABLE4_POSITIVE_CONTROLS_MECHANISM_AUDIT.tsv", sep="\t", index=False)
    print("\n=== Positive Controls Audit ===")
    print(df_t4.to_string(index=False))

    # Save Table 5: Clinical Efficacy & Normal-Cell Toxicity Coupling
    # Connect JAVELIN Renal 101 (Axitinib + Avelumab vs Sunitinib), ICON7 (Bevacizumab angiogenic axis),
    # and I-SPY2 (Neratinib, T-DM1+Pertuzumab, Ganitumab, MK-2206/AKT) to Normal Single-Cell Toxicity!
    print("\n=== Clinical Drugs Normal Cell Activity Check ===")
    for d_check in ["Axitinib", "Sunitinib", "Neratinib", "Capivasertib"]:
        r = df_t3[df_t3["drug_name"] == d_check].iloc[0]
        print(f"  {d_check:14s}: FAERS reports={r['faers_total_reports']:,} | "
              f"HTN ROR={r['FAERS_ROR_Hypertension']:.2f} (SIDER {r['SIDER_pct_Hypertension']}%) | "
              f"Rash ROR={r['FAERS_ROR_Skin_Rash']:.2f} (SIDER {r['SIDER_pct_Skin_Rash']}%) | "
              f"Diarrhea ROR={r['FAERS_ROR_Diarrhea_Colitis']:.2f} (SIDER {r['SIDER_pct_Diarrhea_Colitis']}%) | "
              f"Marrow ROR={r['FAERS_ROR_Myelosuppression']:.2f} (SIDER {r['SIDER_pct_Myelosuppression']}%)")

    t5_rows = [
        {
            "trial_cohort": "JAVELIN Renal 101 (Phase III, n=726)",
            "cancer_type_zh": "Renal cell carcinoma",
            "drug_regimen_zh": "Avelumab + Axitinib vs Sunitinib",
            "primary_targets": "KDR, FLT1, FLT4, PDGFRB, KIT, FLT3",
            "who_to_treat_zh": "High predicted angiogenic/VEGFR activity",
            "efficacy_v2_metric": "HR = 0.43 vs 1.06 (p = 3.2e-5); Sunitinib 3-cohort HR = 0.69 (p = 1.7e-10)",
            "efficacy_mrna_metric": "Beyond 26-gene mRNA & protein (conditional p = 0.0069)",
            "top_normal_cells_zh": "Vascular_Endothelial",
            "what_to_prevent_zh": "Hypertension; FLT3/KIT Myelosuppression",
            "primary_tox1_name": "Axitinib_Hypertension",
            "primary_tox1_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Axitinib", "FAERS_ROR_Hypertension"].iloc[0]),
            "primary_tox2_name": "Sunitinib_Hypertension",
            "primary_tox2_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Sunitinib", "FAERS_ROR_Hypertension"].iloc[0]),
            "secondary_tox1_name": "Axitinib_Myelosuppression",
            "secondary_tox1_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Axitinib", "FAERS_ROR_Myelosuppression"].iloc[0]),
            "secondary_tox2_name": "Sunitinib_Myelosuppression",
            "secondary_tox2_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Sunitinib", "FAERS_ROR_Myelosuppression"].iloc[0]),
        },
        {
            "trial_cohort": "ICON7 (Phase III, GSE140082, n=380)",
            "cancer_type_zh": "Ovarian carcinoma",
            "drug_regimen_zh": "Chemotherapy + Bevacizumab vs Chemotherapy",
            "primary_targets": "VEGFA -> KDR, FLT1",
            "who_to_treat_zh": "Low KDR/FLT1 phospho stratum (+7.7 mo PFS; high stratum HR=0.88)",
            "efficacy_v2_metric": "Low-phospho PFS HR = 0.57 (p = 0.0023) vs High HR = 0.88 (p = 0.46)",
            "efficacy_mrna_metric": "KDR/FLT1/TEK mRNA Low HR = 0.66 vs High HR = 0.74 (group diff p = 0.58)",
            "top_normal_cells_zh": "Vascular_Endothelial",
            "what_to_prevent_zh": "Hypertension",
            "primary_tox1_name": "",
            "primary_tox1_faers_ror": np.nan,
            "primary_tox2_name": "",
            "primary_tox2_faers_ror": np.nan,
            "secondary_tox1_name": "",
            "secondary_tox1_faers_ror": np.nan,
            "secondary_tox2_name": "",
            "secondary_tox2_faers_ror": np.nan,
        },
        {
            "trial_cohort": "I-SPY2 (GSE194040, Neratinib Arm, n=114)",
            "cancer_type_zh": "Breast carcinoma",
            "drug_regimen_zh": "Neratinib",
            "primary_targets": "ERBB2, EGFR, ERBB4",
            "who_to_treat_zh": "High predicted ERBB2/EGFR activity (pCR 61.4% vs 12.3%)",
            "efficacy_v2_metric": "AUROC = 0.806 (pCR 61.4% vs 12.3%, OR = 10.6)",
            "efficacy_mrna_metric": "Target mRNA AUROC = 0.655; Clinical HER2 AUROC = 0.539",
            "top_normal_cells_zh": "Intestinal_Epithelial; Epidermal_Keratinocyte",
            "what_to_prevent_zh": "Diarrhea_Colitis; Skin_Rash",
            "primary_tox1_name": "Neratinib_Diarrhea_Colitis",
            "primary_tox1_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Neratinib", "FAERS_ROR_Diarrhea_Colitis"].iloc[0]),
            "primary_tox2_name": "Neratinib_Skin_Rash",
            "primary_tox2_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Neratinib", "FAERS_ROR_Skin_Rash"].iloc[0]),
            "secondary_tox1_name": "",
            "secondary_tox1_faers_ror": np.nan,
            "secondary_tox2_name": "",
            "secondary_tox2_faers_ror": np.nan,
        },
        {
            "trial_cohort": "I-SPY2 (GSE194040, MK-2206 / AKT Arm, n=94)",
            "cancer_type_zh": "Breast carcinoma",
            "drug_regimen_zh": "MK-2206 (AKT inhibitor; Capivasertib FAERS proxy)",
            "primary_targets": "AKT1, AKT2, AKT3",
            "who_to_treat_zh": "High predicted AKT activity (pCR 50.0% vs 30.6%)",
            "efficacy_v2_metric": "AUROC = 0.685 (pCR 50.0% vs 30.6%)",
            "efficacy_mrna_metric": "AKT1/2/3 mRNA AUROC = 0.475",
            "top_normal_cells_zh": "Intestinal_Epithelial; Epidermal_Keratinocyte",
            "what_to_prevent_zh": "Diarrhea_Colitis; Skin_Rash",
            "primary_tox1_name": "Capivasertib_Diarrhea_Colitis",
            "primary_tox1_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Capivasertib", "FAERS_ROR_Diarrhea_Colitis"].iloc[0]),
            "primary_tox2_name": "Capivasertib_Skin_Rash",
            "primary_tox2_faers_ror": float(df_t3.loc[df_t3["drug_name"] == "Capivasertib", "FAERS_ROR_Skin_Rash"].iloc[0]),
            "secondary_tox1_name": "",
            "secondary_tox1_faers_ror": np.nan,
            "secondary_tox2_name": "",
            "secondary_tox2_faers_ror": np.nan,
        },
        {
            "trial_cohort": "I-SPY2 (GSE194040, Ganitumab Arm, n=106)",
            "cancer_type_zh": "Breast carcinoma",
            "drug_regimen_zh": "Ganitumab (anti-IGF1R mAb)",
            "primary_targets": "IGF1R, INSR",
            "who_to_treat_zh": "High predicted IGF1R activity (pCR 37.7% vs 7.5%)",
            "efficacy_v2_metric": "AUROC = 0.739 / Pure Virtual Phospho 0.682 (pCR 37.7% vs 7.5%)",
            "efficacy_mrna_metric": "IGF1R mRNA AUROC = 0.380 (inverted by ER transcription)",
            "top_normal_cells_zh": "Metabolic / Epithelial",
            "what_to_prevent_zh": "Hyperglycemia / Metabolic",
            "primary_tox1_name": "",
            "primary_tox1_faers_ror": np.nan,
            "primary_tox2_name": "",
            "primary_tox2_faers_ror": np.nan,
            "secondary_tox1_name": "",
            "secondary_tox1_faers_ror": np.nan,
            "secondary_tox2_name": "",
            "secondary_tox2_faers_ror": np.nan,
        },
    ]
    _df_t5 = pd.DataFrame(t5_rows)
    _df_t5["efficacy_metrics_provenance"] = "summary_imported_from_clinical_trial_modules_09_13_19"
    if "Neratinib" in df_t3["drug_name"].values:
        _nr_d = float(df_t3.loc[df_t3["drug_name"] == "Neratinib", "FAERS_ROR_Diarrhea_Colitis"].iloc[0])
        _nr_r = float(df_t3.loc[df_t3["drug_name"] == "Neratinib", "FAERS_ROR_Skin_Rash"].iloc[0])
        _df_t5.loc[_df_t5["trial_cohort"].str.contains("Neratinib", na=False), "what_to_prevent_zh"] = f"Diarrhea_Colitis(ROR={_nr_d:.2f}); Skin_Rash(ROR={_nr_r:.2f})"
    _df_t5.to_csv(TAB_DIR / "TABLE5_CLINICAL_TRIAL_EFFICACY_AND_TOXICITY_BRIDGE.tsv", sep="\t", index=False)
    print("\nSaved all 5 source tables cleanly!")


if __name__ == "__main__":
    main()
