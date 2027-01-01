#!/usr/bin/env python3
"""Evaluates predicted kinase activity across CCLE cell lines against GDSC1, GDSC2, and PRISM
kinase-inhibitor sensitivity profiles using Spearman correlations, partial Spearman
correlations controlling for target mRNA or tissue lineage, and top-quartile responder
AUROC. Outputs per-drug and summary tables with Benjamini-Hochberg correction to quantify
post-transcriptional drug sensitivity signal beyond transcript abundance.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import has_archive_key, read_archive, resolve_archive_file
import os, pickle, re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
(EXP_DIR / 'tables').mkdir(parents=True, exist_ok=True)

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


TARGET_SYNONYMS: Dict[str, List[str]] = {
    # Lipid PI3K subunits -> downstream PI3K-AKT-mTOR protein kinases (pathway-level mapping)
    "PIK3CA": ["AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "RPS6KB1"],
    "PIK3CB": ["AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "RPS6KB1"],
    "PIK3CD": ["AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "RPS6KB1"],
    "PIK3CG": ["AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "RPS6KB1"],
    "PI3K": ["AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "RPS6KB1"],
    # Standard GDSC/PRISM kinase target aliases and family tokens -> HGNC symbols
    "AKT": ["AKT1", "AKT2", "AKT3"],
    "ERK": ["MAPK1", "MAPK3"],
    "ERK1": ["MAPK3"],
    "ERK2": ["MAPK1"],
    "ERK1/2": ["MAPK1", "MAPK3"],
    "MEK": ["MAP2K1", "MAP2K2"],
    "MEK1": ["MAP2K1"],
    "MEK2": ["MAP2K2"],
    "MEK1/2": ["MAP2K1", "MAP2K2"],
    "RAF": ["ARAF", "BRAF", "RAF1"],
    "CRAF": ["RAF1"],
    "C-RAF": ["RAF1"],
    "JNK": ["MAPK8", "MAPK9", "MAPK10"],
    "JNK1": ["MAPK8"],
    "JNK2": ["MAPK9"],
    "JNK3": ["MAPK10"],
    "P38": ["MAPK11", "MAPK12", "MAPK13", "MAPK14"],
    "P38A": ["MAPK14"],
    "HER2": ["ERBB2"],
    "ERBB": ["EGFR", "ERBB2", "ERBB4"],
    "VEGFR": ["FLT1", "KDR", "FLT4"],
    "VEGFR1": ["FLT1"],
    "VEGFR2": ["KDR"],
    "VEGFR3": ["FLT4"],
    "PDGFR": ["PDGFRA", "PDGFRB"],
    "FGFR": ["FGFR1", "FGFR2", "FGFR3", "FGFR4"],
    "IGF-1R": ["IGF1R"],
    "IR": ["INSR"],
    "C-MET": ["MET"],
    "C-KIT": ["KIT"],
    "C-SRC": ["SRC"],
    "ABL": ["ABL1", "ABL2"],
    "BCR-ABL": ["ABL1"],
    "BCR_ABL": ["ABL1"],
    "AURORA": ["AURKA", "AURKB", "AURKC"],
    "AURORAA": ["AURKA"],
    "AURORAB": ["AURKB"],
    "CDK4/6": ["CDK4", "CDK6"],
    "CHK1": ["CHEK1"],
    "CHK2": ["CHEK2"],
    "JAK": ["JAK1", "JAK2", "JAK3", "TYK2"],
    "GSK3": ["GSK3A", "GSK3B"],
    "GSK-3": ["GSK3A", "GSK3B"],
    "PDK1": ["PDPK1"],
    "PKC": ["PRKCA", "PRKCB", "PRKCD", "PRKCE", "PRKCG", "PRKCQ"],
    "PKA": ["PRKACA", "PRKACB"],
    "ROCK": ["ROCK1", "ROCK2"],
    "PAK": ["PAK1", "PAK2", "PAK4"],
    "PIM": ["PIM1", "PIM2", "PIM3"],
    "IKK": ["CHUK", "IKBKB"],
    "MTORC1": ["MTOR"],
    "MTORC2": ["MTOR"],
    "M-TOR": ["MTOR"],
    "TRK": ["NTRK1", "NTRK2", "NTRK3"],
    "TRKA": ["NTRK1"],
    "TRKB": ["NTRK2"],
    "TRKC": ["NTRK3"],
    "TIE2": ["TEK"],
    "RON": ["MST1R"],
    "S6K": ["RPS6KB1", "RPS6KB2"],
    "RSK": ["RPS6KA1", "RPS6KA2", "RPS6KA3"],
    "CK1": ["CSNK1A1", "CSNK1D", "CSNK1E"],
    "CK2": ["CSNK2A1", "CSNK2A2"],
    "PLK": ["PLK1", "PLK2", "PLK3"],
    "DYRK": ["DYRK1A", "DYRK1B"],
    "MNK": ["MKNK1", "MKNK2"],
    "AMPK": ["PRKAA1", "PRKAA2"],
}


def parse_targets_to_422(raw_str: str, hgnc_set: Set[str], aliases: Dict[str, str]) -> Tuple[List[str], List[str], bool]:
    """Returns (matched_kinase_catalogs, matched_vocab_mrna_genes, is_direct_422_target)."""
    if not isinstance(raw_str, str) or not raw_str.strip() or raw_str.strip().lower() == "nan":
        return [], [], False
    tokens = [t.strip() for t in re.split(r"[,;/|\s]+", raw_str) if t.strip()]
    kin_direct = []
    kin_pathway = []
    mrna_raw = []
    for tok in tokens:
        up = tok.upper()
        cn = aliases.get(up, up)
        mrna_raw.append(cn)
        if cn in hgnc_set:
            kin_direct.append(cn)
        elif up in hgnc_set:
            kin_direct.append(up)
        elif up in TARGET_SYNONYMS:
            mapped_ks = [k for k in TARGET_SYNONYMS[up] if k in hgnc_set]
            if up in ("PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PI3K"):
                kin_pathway.extend(mapped_ks)
            else:
                kin_direct.extend(mapped_ks)
                mrna_raw.extend(mapped_ks)
    kin_direct = sorted(set(kin_direct))
    if kin_direct:
        return kin_direct, sorted(set(kin_direct)), True
    kin_pathway = sorted(set(kin_pathway))
    if kin_pathway:
        return kin_pathway, sorted(set(mrna_raw) | set(kin_pathway)), False
    return [], [], False


def partial_spearman(x: np.ndarray, y: np.ndarray, cov_mat: np.ndarray) -> Tuple[float, float]:
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    A = np.column_stack([np.ones(len(x)), cov_mat])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float(np.dot(ex, ey) / denom)
    df = max(1, len(x) - 2 - cov_mat.shape[1])
    t = r * np.sqrt(df / max(1e-12, 1.0 - r * r))
    return r, float(2.0 * stats.t.sf(abs(t), df))


def _decode_str_arr(arr) -> List[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]


def _scp2000_raw_cohorts_root() -> Path:
    raw = (
        os.environ.get("SCP2000_RAW_COHORTS_ROOT")
        or os.environ.get("SCP_ROOT")
        or "/set_SCP2000_RAW_COHORTS_ROOT"
    ).strip() or "/set_SCP2000_RAW_COHORTS_ROOT"
    return Path(raw).expanduser()


def _compute_ksea_from_ytotal_h5(
    ytot: np.ndarray,
    site_genes: List[str],
    common_ach: List[str],
    h_f: List[str],
    prior_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute substrate-level KSEA(Y_total) z-scores aligned to (common_ach, h_f)."""
    if prior_path is None or not prior_path.is_file():
        raise FileNotFoundError(
            "Missing kinase_substrate_prior_for_modeling_v1.tsv required for KSEA(Y_total); "
            f"got prior_path={prior_path}. Refusing to degrade to cis-autophosphorylation."
        )
    y64 = np.nan_to_num(np.asarray(ytot, dtype=np.float64), nan=0.0)
    mu = y64.mean(axis=1, keepdims=True)
    sd = np.maximum(y64.std(axis=1, ddof=1, keepdims=True), 1e-8)
    z_site = (y64 - mu) / sd
    sg_up = np.asarray([s.strip().upper() for s in site_genes], dtype=str)

    kin_to_cols: Dict[str, List[int]] = {}
    df_pr = pd.read_csv(prior_path, sep="\t")
    kcol = "kinase_gene" if "kinase_gene" in df_pr.columns else "enzyme_genesymbol"
    scol = "substrate_gene" if "substrate_gene" in df_pr.columns else "substrate"
    gene_to_idx: Dict[str, List[int]] = {}
    for i_s, sg in enumerate(sg_up):
        gene_to_idx.setdefault(sg, []).append(i_s)
    for kg, grp in df_pr.groupby(df_pr[kcol].astype(str).str.strip().str.upper()):
        cols = sorted({c for sg in grp[scol].astype(str).str.strip().str.upper() for c in gene_to_idx.get(sg, [])})
        if len(cols) >= 3:
            kin_to_cols[kg] = cols

    out = np.full((len(common_ach), len(h_f)), np.nan, dtype=np.float64)
    for j_k, hsym in enumerate(h_f):
        hu = hsym.strip().upper()
        cols = kin_to_cols.get(hu)
        if not cols:
            cols = np.flatnonzero(sg_up == hu).tolist()
        if cols:
            out[:, j_k] = z_site[:, cols].mean(axis=1) * np.sqrt(float(len(cols)))
    return pd.DataFrame(out, index=common_ach, columns=h_f)


def _load_primary_ccle_kinase_activity(
    hc: h5py.File, common_ach: List[str], h_f: List[str]
) -> Tuple[pd.DataFrame, str]:
    """Load KSEA(Y_total) or explicit K_direct without ever silently falling back to P_pathway."""
    for ksea_key in ("KSEA_Y_total", "Y_KSEA", "ksea_Y_total", "ksea_ytotal"):
        if ksea_key in hc and hc[ksea_key].shape == (len(common_ach), len(h_f)):
            return pd.DataFrame(hc[ksea_key][:], index=common_ach, columns=h_f), "KSEA_Y_total"

    prior_candidates = [
        DATA_DIR / "kinase_substrate_prior_for_modeling_v1.tsv",
        _scp2000_raw_cohorts_root() / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
    ]
    prior_p = next((p for p in prior_candidates if p.is_file()), None)
    if "Y_total" in hc and "gene_symbols" in hc:
        if prior_p is None:
            raise FileNotFoundError(
                "kinase_substrate_prior_for_modeling_v1.tsv not found in candidates: "
                + ", ".join(str(p) for p in prior_candidates)
            )
        sgenes = _decode_str_arr(hc["gene_symbols"][:])
        return _compute_ksea_from_ytotal_h5(hc["Y_total"][:], sgenes, common_ach, h_f, prior_p), "KSEA_Y_total"

    ytot_h5_env = os.environ.get("CCLE_YTOTAL_H5", "").strip()
    ytot_h5 = Path(ytot_h5_env) if ytot_h5_env else (DATA_DIR / "Y_total.h5")
    if ytot_h5.is_file():
        with h5py.File(ytot_h5, "r") as hy:
            sids = _decode_str_arr(hy["sample_ids"][:])
            smap = {s.split("|")[0].strip(): i for i, s in enumerate(sids)}
            if all(a in smap for a in common_ach):
                if prior_p is None:
                    raise FileNotFoundError(
                        "kinase_substrate_prior_for_modeling_v1.tsv not found in candidates: "
                        + ", ".join(str(p) for p in prior_candidates)
                    )
                r_idx = [smap[a] for a in common_ach]
                sgenes = _decode_str_arr(hy["gene_symbols"][:])
                return _compute_ksea_from_ytotal_h5(hy["Y_total"][:][r_idx], sgenes, common_ach, h_f, prior_p), "KSEA_Y_total"

    if has_archive_key(hc, "K_direct") and read_archive(hc, "K_direct").shape == (len(common_ach), len(h_f)):
        return pd.DataFrame(read_archive(hc, "K_direct")[:], index=common_ach, columns=h_f), "K_direct"

    kdir_h5_env = os.environ.get("CCLE_KDIRECT_H5", "").strip()
    kdir_h5 = Path(kdir_h5_env) if kdir_h5_env else (resolve_archive_file(DATA_DIR, "K_direct.h5"))
    if kdir_h5.is_file():
        with h5py.File(kdir_h5, "r") as hk:
            sids = _decode_str_arr(hk["sample_ids"][:])
            k_syms = _decode_str_arr(hk["hgnc_symbols"][:])
            smap = {s.split("|")[0].strip(): i for i, s in enumerate(sids)}
            kmap = {k.strip().upper(): j for j, k in enumerate(k_syms)}
            missing_s = [a for a in common_ach if a not in smap]
            missing_k = [k for k in h_f if k.strip().upper() not in kmap]
            if missing_s or missing_k:
                raise KeyError(
                    f"K_direct.h5 alignment mismatch: {len(missing_s)} missing samples, {len(missing_k)} missing kinases."
                )
            r_idx = [smap[a] for a in common_ach]
            c_idx = [kmap[k.strip().upper()] for k in h_f]
            mat = np.asarray(read_archive(hk, "K_direct")[:], dtype=np.float64)[np.ix_(r_idx, c_idx)]
            return pd.DataFrame(mat, index=common_ach, columns=h_f), "K_direct"

    raise FileNotFoundError(
        "Neither KSEA(Y_total) / Y_total.h5 nor explicit K_direct / K_direct.h5 was found in "
        f"{DATA_DIR}. Refusing to silently fall back to P_pathway under a K_direct metric name. "
        "Provide KSEA_Y_total/K_direct in ccle_1707_v2_and_mrna.h5 or set CCLE_KDIRECT_H5 / CCLE_YTOTAL_H5."
    )


def main() -> int:
    with h5py.File(DATA_DIR / "ccle_1707_v2_and_mrna.h5", "r") as hc:
        common_ach = _decode_str_arr(hc["common_ach"][:])
        h_f = _decode_str_arr(hc["hgnc_symbols"][:])
        vocab_19k = _decode_str_arr(hc["vocab_19938"][:])
        lin_list = _decode_str_arr(hc["lineage"][:])
        df_ppath = pd.DataFrame(read_archive(hc, "P_pathway")[:], index=common_ach, columns=h_f) if has_archive_key(hc, "P_pathway") else None
        df_primary, score_source = _load_primary_ccle_kinase_activity(hc, common_ach, h_f)
        df_mrna = pd.DataFrame(hc["rna_reference_quantile"][:], index=common_ach, columns=vocab_19k)
    print(f"[INFO] Primary CCLE kinase readout locked to explicit {score_source} (P_pathway kept strictly separate).")
    lin_s = pd.Series(lin_list, index=common_ach)
    with (DATA_DIR / "ccle_aligned_dose_response_screens.pkl").open("rb") as fh:
        drug_records = pickle.load(fh)["kinase_drug_records"]
    eval_rows = []
    for rec in drug_records:
        sens = rec["sensitivity_series"]
        idx = sens.index
        y = sens.to_numpy(dtype=np.float64)
        ks = rec["kinases_422"]
        ms = rec["mrna_genes"]
        if not ms:
            continue

        s_primary = np.nanmean(df_primary.loc[idx, ks].to_numpy(dtype=np.float64), axis=1)
        s_ppath = np.nanmean(df_ppath.loc[idx, ks].to_numpy(dtype=np.float64), axis=1) if df_ppath is not None else np.full(len(y), np.nan)
        if not np.isfinite(s_primary).all():
            fin = np.isfinite(s_primary) & np.isfinite(y)
            if fin.sum() < 15:
                continue
            idx = idx[fin]
            y = y[fin]
            s_primary = s_primary[fin]
            s_ppath = s_ppath[fin]
        s_mrna = df_mrna.loc[idx, ms].to_numpy(dtype=np.float64).mean(axis=1)
        if np.std(s_primary) < 1e-8 or np.std(s_mrna) < 1e-8 or np.std(y) < 1e-8:
            continue

        rho_v2, p_v2 = stats.spearmanr(s_primary, y)
        if np.isfinite(s_ppath).all() and np.std(s_ppath) > 1e-8:
            rho_ppath, p_ppath = stats.spearmanr(s_ppath, y)
        else:
            rho_ppath, p_ppath = np.nan, np.nan
        rho_mrna, p_mrna = stats.spearmanr(s_mrna, y)

        # Partial Spearman controlling for target mRNA (post-transcriptional drug sensitivity signal!)
        prho_v2_given_mrna, pp_v2_given_mrna = partial_spearman(s_primary, y, s_mrna[:, None])

        # Lineage-controlled partial Spearman
        l_sub = lin_s.loc[idx]
        vc_l = l_sub.value_counts()
        dum = pd.get_dummies(l_sub.where(l_sub.isin(vc_l[vc_l >= 5].index), "Other"), drop_first=True).to_numpy(dtype=np.float64)
        if dum.shape[1] > 0:
            lrho_v2, lp_v2 = partial_spearman(s_primary, y, dum)
            lrho_mrna, lp_mrna = partial_spearman(s_mrna, y, dum)
        else:
            lrho_v2, lp_v2 = rho_v2, p_v2
            lrho_mrna, lp_mrna = rho_mrna, p_mrna

        # Top-quartile sensitivity responder AUROC (top 25% most sensitive cell lines = 1)
        y_top25 = (y >= np.quantile(y, 0.75)).astype(int)
        auroc_v2 = roc_auc_score(y_top25, s_primary) if (0 < y_top25.sum() < len(y)) else np.nan
        auroc_mrna = roc_auc_score(y_top25, s_mrna) if (0 < y_top25.sum() < len(y)) else np.nan

        eval_rows.append({
            "dataset": rec["dataset"],
            "drug_id": rec["drug_id"],
            "drug_name": rec["drug_name"],
            "pathway_or_moa": rec["pathway_or_moa"],
            "raw_target_annotation": rec["raw_target_annotation"],
            "matched_kinase_catalogs": ",".join(ks),
            "is_direct_kinase_catalog_target": read_archive(rec, "is_direct_kinase_catalog_target"),
            "n_cell_lines": len(y),
            "sensitivity_metric": rec["metric_type"],
            "spearman_rho_v2": round(float(rho_v2), 4),
            "spearman_p_v2": float(p_v2),
            "spearman_rho_mrna": round(float(rho_mrna), 4),
            "spearman_p_mrna": float(p_mrna),
            "delta_rho_v2_minus_mrna": round(float(rho_v2 - rho_mrna), 4),
            "v2_score_source": score_source,
            "spearman_rho_ppath_posttrans": round(float(rho_ppath), 4),
            "spearman_p_ppath_posttrans": float(p_ppath),
            "partial_rho_v2_controlling_mrna": round(float(prho_v2_given_mrna), 4),
            "partial_p_v2_controlling_mrna": float(pp_v2_given_mrna),
            "lineage_adj_rho_v2": round(float(lrho_v2), 4),
            "lineage_adj_p_v2": float(lp_v2),
            "lineage_adj_rho_mrna": round(float(lrho_mrna), 4),
            "top25pct_responder_auroc_v2": round(float(auroc_v2), 4),
            "top25pct_responder_auroc_mrna": round(float(auroc_mrna), 4),
        })

    df_out = pd.DataFrame(eval_rows).sort_values("spearman_rho_v2", ascending=False).reset_index(drop=True)
    df_out["fdr_v2"] = bh_fdr(df_out["spearman_p_v2"].to_numpy())
    df_out["fdr_mrna"] = bh_fdr(df_out["spearman_p_mrna"].to_numpy())
    df_out["fdr_ppath_posttrans"] = bh_fdr(df_out["spearman_p_ppath_posttrans"].to_numpy())
    df_out["fdr_v2_controlling_mrna"] = bh_fdr(df_out["partial_p_v2_controlling_mrna"].to_numpy())
    df_out["fdr_lineage_adj_v2"] = bh_fdr(df_out["lineage_adj_p_v2"].to_numpy())

    out_p = EXP_DIR / "tables/TABLE2A_CCLE_GDSC_PRISM_ALL_DRUGS_SPEARMAN.tsv"
    df_out.to_csv(out_p, sep="\t", index=False)

    # Build summary table by dataset and overall
    summ_rows = []
    for scope_name, sub in [
        ("All Kinase-Targeted Screens (GDSC1 + GDSC2 + PRISM)", df_out),
        ("Direct kinase_catalog Targeted Screens Only", df_out[df_out["is_direct_kinase_catalog_target"]]),
        ("GDSC2 Fitted Dose-Response (-LN_IC50)", df_out[df_out["dataset"] == "GDSC2"]),
        ("GDSC1 Fitted Dose-Response (-LN_IC50)", df_out[df_out["dataset"] == "GDSC1"]),
        ("Broad PRISM Secondary Repurposing (-AUC)", df_out[df_out["dataset"] == "PRISM_Secondary"]),
        ("Clinically Actionable Drugs Validated (rho_v2 > 0 & FDR < 0.05)", df_out[(df_out["spearman_rho_v2"] > 0) & (df_out["fdr_v2"] < 0.05)]),
    ]:
        if len(sub) == 0:
            continue
        w_res = stats.wilcoxon(sub["spearman_rho_v2"], sub["spearman_rho_mrna"], alternative="greater") if len(sub) >= 10 else None
        summ_rows.append({
            "scope": scope_name,
            "n_drug_screens": int(len(sub)),
            "n_unique_drugs": int(sub["drug_name"].str.upper().nunique()),
            "n_pos_fdr05_v2": int(((sub["spearman_rho_v2"] > 0) & (sub["fdr_v2"] < 0.05)).sum()),
            "n_pos_fdr05_mrna": int(((sub["spearman_rho_mrna"] > 0) & (sub["fdr_mrna"] < 0.05)).sum()),
            "n_posttrans_fdr05_controlling_mrna": int(((sub["partial_rho_v2_controlling_mrna"] > 0) & (sub["fdr_v2_controlling_mrna"] < 0.05)).sum()),
            "median_rho_v2": round(float(sub["spearman_rho_v2"].median()), 4),
            "median_rho_mrna": round(float(sub["spearman_rho_mrna"].median()), 4),
            "v2_beats_mrna_fraction": round(float((sub["spearman_rho_v2"] > sub["spearman_rho_mrna"]).mean()), 4),
            "wilcoxon_v2_gt_mrna_p": float(w_res.pvalue) if w_res is not None else np.nan,
            "median_top25pct_auroc_v2": round(float(sub["top25pct_responder_auroc_v2"].median()), 4),
            "median_top25pct_auroc_mrna": round(float(sub["top25pct_responder_auroc_mrna"].median()), 4),
        })
    df_summ = pd.DataFrame(summ_rows)
    df_summ["primary_readout"] = score_source
    df_summ["wilcoxon_v2_gt_mrna_fdr"] = bh_fdr(df_summ["wilcoxon_v2_gt_mrna_p"].to_numpy())
    df_summ.to_csv(EXP_DIR / "tables/TABLE2B_CCLE_GDSC_PRISM_SUMMARY.tsv", sep="\t", index=False)

    print("\n=== TABLE 2B: CCLE + GDSC1/GDSC2/PRISM SUMMARY ===")
    print(df_summ.to_string(index=False))
    print("\n=== TOP 30 DRUG RECOMMENDATIONS BY SPEARMAN RHO (V2 vs mRNA) ===")
    cols = ["dataset", "drug_name", "matched_kinase_catalogs", "n_cell_lines", "spearman_rho_v2", "spearman_p_v2", "spearman_rho_mrna", "delta_rho_v2_minus_mrna", "partial_rho_v2_controlling_mrna", "top25pct_responder_auroc_v2"]
    print(df_out[cols].head(30).to_string(index=False))
    print("\n=== TOP 25 DRUGS WHERE V2 MOST STRONGLY OUTPERFORMS TARGET mRNA ===")
    sig_pos = df_out[(df_out["spearman_rho_v2"] > 0.12) & (df_out["fdr_v2"] < 0.05)].sort_values("delta_rho_v2_minus_mrna", ascending=False)
    print(sig_pos[cols].head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
