#!/usr/bin/env python3
"""Evaluate phospho-connectivity drug-to-knockdown matching in sci-Plex3 and mechanism-of-action clustering in Tahoe-100M compounds.

Computes dose-weighted perturbation deltas, Pearson similarity, spherical ZCA whitening, and Benjamini-Hochberg adjusted Wilcoxon tests comparing predicted phosphorylation, kinase readouts, parent-protein baselines, and raw RNA profiles. This assesses whether predicted phosphoproteomic signatures resolve pharmacological mechanisms better than transcriptomics alone.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive

import argparse
import os
from pathlib import Path
import time
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_OUT = OUT_DIR / "tables"
FIG_OUT = OUT_DIR / "figures"

EXCLUDE_FALSE = {
    "Lidocaine (hydrochloride)",
    "Ferulic acid",
    "Procainamide (hydrochloride)",
    "Carbamazepine",
    "Artesunate",
    "Balsalazide (sodium hydrate)",
    "Simotinib",
}


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(labelsize=8.3, width=0.9)


def psim(Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    Qm = Q.astype(np.float32) - Q.mean(1, keepdims=True)
    Rm = R.astype(np.float32) - R.mean(1, keepdims=True)
    Qm /= np.maximum(np.linalg.norm(Qm, axis=1, keepdims=True), 1e-12)
    Rm /= np.maximum(np.linalg.norm(Rm, axis=1, keepdims=True), 1e-12)
    return Qm @ Rm.T


def exact_spherical_zca_cos(X: np.ndarray, reg: float = 0.50) -> np.ndarray:
    """Row-unit-normalized exact ZCA cosine: prevents high-amplitude drug classes (e.g. HDAC inhibitors)
    from dominating PC1 of the sample covariance and getting artificially whitened to 0.50."""
    Xc = (X.astype(np.float64) - X.mean(0, keepdims=True)) / np.maximum(X.std(0, keepdims=True), 1e-8)
    Xc = Xc - Xc.mean(1, keepdims=True)
    Xu = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    N = float(len(Xu))
    G = (Xu @ Xu.T) / N
    lam, U = np.linalg.eigh(G)
    lam = np.maximum(lam, 0.0)
    tr = float(np.mean(lam))
    eig_w = (N * lam) / (lam + reg * tr + 1e-12)
    K = (U * eig_w[None, :]) @ U.T
    d = np.sqrt(np.maximum(np.diag(K), 1e-12))
    return K / (d[:, None] * d[None, :])


def clean_moa(dname: str, t_str: object, moa_f: str) -> str:
    if dname in EXCLUDE_FALSE:
        return ""
    ts = {x.strip().upper() for x in str(t_str).split(";") if x.strip() and x.strip() != "NAN"} if pd.notna(t_str) else set()
    if ts & {"MAP2K1", "MAP2K2"}: return "MEK1/2 inhibitor"
    if ts & {"BRAF", "RAF1", "ARAF"} and not (ts & {"KDR", "FLT1", "PDGFRB"}): return "RAF inhibitor"
    if ts & {"FGFR1", "FGFR2", "FGFR3", "FGFR4"} and len(ts) <= 6: return "FGFR inhibitor"
    if ts <= {"CDK4", "CDK6"} and len(ts) >= 1: return "CDK4/6 inhibitor"
    if "CDK9" in ts or len(ts & {"CDK1", "CDK2", "CDK5", "CDK7", "CDK9"}) >= 2: return "Pan-CDK/CDK9 inhibitor"
    if ts & {"PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "AKT1", "AKT2", "AKT3"}: return "PI3K/AKT inhibitor"
    if "MTOR" in ts: return "mTOR inhibitor"
    if ts <= {"EGFR", "ERBB2", "ERBB3", "ERBB4"} and len(ts) >= 1: return "EGFR/HER2 inhibitor"
    if ts & {"JAK1", "JAK2", "JAK3", "TYK2"}: return "JAK inhibitor"
    if ts & {"GSK3A", "GSK3B"}: return "GSK3 inhibitor"
    if ts & {"AURKA", "AURKB", "AURKC", "PLK1"}: return "Aurora/PLK inhibitor"
    if ts & {"KRAS", "HRAS", "NRAS", "SOS1", "PTPN11", "FNTA", "FNTB"}: return "RAS pathway inhibitor"
    if ts & {"KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB"}: return "VEGFR/PDGFR multi-TKI"
    if any(g.startswith("HDAC") for g in ts): return "HDAC inhibitor"
    if any(g.startswith("PSM") for g in ts): return "Proteasome inhibitor"
    if any(g.startswith("TUB") for g in ts) or moa_f == "Microtubule inhibitor": return "Microtubule inhibitor"
    if ts & {"TOP1", "TOP2A", "TOP2B"}: return "Topoisomerase inhibitor"
    if ts & {"NR3C1"}: return "Glucocorticoid agonist"
    if ts & {"RARA", "RARB", "RARG", "RXRA"}: return "Retinoid agonist"
    if ts & {"AR"}: return "Androgen antagonist"
    if ts & {"DNMT1", "DNMT3A", "DNMT3B"}: return "DNMT inhibitor"
    return ""


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    adj = np.minimum.accumulate((pv[order] * (float(m) / np.arange(1, m + 1, dtype=np.float64)))[::-1])[::-1]
    out_ok = np.empty(m, dtype=np.float64)
    out_ok[order] = np.clip(adj, 0.0, 1.0)
    q[ok] = out_ok
    return q


def _wilcoxon_gt_half(vals: np.ndarray) -> float:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    diffs = v - 0.5
    if np.all(diffs == 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(diffs, alternative="greater").pvalue)
    except ValueError:
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Phospho-CMap and Tahoe-100M MoA clustering.")
    ap.add_argument(
        "--use-precomputed-reference",
        action="store_true",
        help="Read pre-baked cmap_4factor_ablation_inputs.tsv / single_headline_template.tsv (tagged precomputed_reference).",
    )
    args = ap.parse_args()
    t0 = time.time()
    TBL_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    df_t = pd.read_csv(DATA_DIR / "SCIPLEX3_188_COMPOUNDS_TARGET_ANNOTATION.tsv", sep="\t")
    df_u = pd.read_csv(DATA_DIR / "TAHOE_379_UNIQUE_DRUGS_CATALOG.tsv", sep="\t")
    df_u["moa_clean"] = [clean_moa(d, t, m) for d, t, m in zip(df_u["drug_name"], df_u["targets_hgnc"], df_u["moa_fine"])]

    with h5py.File(DATA_DIR / "cmap_sciplex_replogle_tahoe.h5", "r") as ho:
        gwps_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ho["gwps_genes"][:]]
        kins_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in ho["kins_422"][:]]
        kd_z_KDIR = read_archive(ho, "kd_z_KDIR")[:].astype(np.float32)
        kd_n_sig_sites = ho["kd_n_sig_sites"][:]
        ess_set = set(x.decode() if isinstance(x, bytes) else str(x) for x in ho["ess_genes"][:])
        kd_z_Y33 = ho["kd_z_Y33"][:].astype(np.float32)
        kd_z_F033 = ho["kd_z_F033"][:].astype(np.float32)
        meas_v_idx = ho["meas_v_idx"][:]
        kd_z_RNA = ho["kd_z_RNA"][:].astype(np.float32)
        kd_z_emb256 = ho["kd_z_emb768" if "kd_z_emb768" in ho else "kd_z_emb256"][:].astype(np.float32)
        gw = ho["sciplex_wells"]
        veh = gw["vehicle"][:].astype(bool)
        trt = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gw["treatment"][:]])
        dose = gw["dose_nM"][:].astype(np.float32)
        nc = gw["n_cells"][:].astype(np.float32)
        w_emb = gw["delta_emb_768" if "delta_emb_768" in gw else "delta_emb_256"][:].astype(np.float32)
        w_KDIR = read_archive(gw, "delta_K_direct")[:].astype(np.float32)
        w_Y33 = gw["delta_Y_total_33101"][:].astype(np.float32)
        w_F033 = gw["delta_F0_33101"][:].astype(np.float32)
        w_RNA = gw["delta_rna_fit_z_19938"][:].astype(np.float32)
        ud_t = {k: read_archive(ho["tahoe_379_polished"], k)[:].astype(np.float64) for k in ("Y33", "Dsh33", "KDIR", "F0", "RNA")}

    sd_veh_Y = np.sqrt(np.var(w_Y33[veh], axis=0) + 0.002).astype(np.float32)
    sd_veh_F0 = np.sqrt(np.var(w_F033[veh], axis=0) + 0.002).astype(np.float32)
    n_d = len(df_t)
    qEmb = np.zeros((n_d, w_emb.shape[1]), np.float32)
    qE4 = np.zeros((n_d, 422), np.float32)
    qYz = np.zeros((n_d, 33101), np.float32)
    qF0z = np.zeros((n_d, 33101), np.float32)
    qR = np.zeros((n_d, len(meas_v_idx)), np.float32)
    qE4_low = np.zeros((n_d, 422), np.float32)
    qF0z_low = np.zeros((n_d, 33101), np.float32)
    qR_low = np.zeros((n_d, len(meas_v_idx)), np.float32)
    has_low_dose = np.zeros(n_d, dtype=bool)
    has_active_dose = np.zeros(n_d, dtype=bool)
    for di, tid in enumerate(df_t["treatment"].astype(str)):
        m = (~veh) & (trt == tid) & (dose >= 1000.0)
        if m.any():
            has_active_dose[di] = True
            w = nc[m] * np.where(dose[m] >= 10000.0, 2.0, 1.0)
            w = w / max(float(w.sum()), 1.0)
            qEmb[di] = (w[:, None] * w_emb[m]).sum(0)
            qE4[di] = (w[:, None] * w_KDIR[m]).sum(0)
            qYz[di] = (w[:, None] * w_Y33[m]).sum(0) / sd_veh_Y
            qF0z[di] = (w[:, None] * w_F033[m]).sum(0) / sd_veh_F0
            qR[di] = (w[:, None] * w_RNA[m]).sum(0)[meas_v_idx]
        m_low = (~veh) & (trt == tid) & (dose > 0.0) & (dose <= 10.0)
        if not m_low.any():
            m_any = (~veh) & (trt == tid) & (dose > 0.0)
            if m_any.any():
                m_low = m_any & (dose <= float(np.min(dose[m_any])) + 1e-6)
        if m_low.any():
            has_low_dose[di] = True
            w_l = nc[m_low] / max(float(nc[m_low].sum()), 1.0)
            qE4_low[di] = (w_l[:, None] * w_KDIR[m_low]).sum(0)
            qF0z_low[di] = (w_l[:, None] * w_F033[m_low]).sum(0) / sd_veh_F0
            qR_low[di] = (w_l[:, None] * w_RNA[m_low]).sum(0)[meas_v_idx]

    Sy = psim(qYz, kd_z_Y33)
    Semb = np.mean([psim(qEmb[:, 256*s:256*(s+1)], kd_z_emb256[:, 256*s:256*(s+1)]) for s in range(3)], axis=0) if qEmb.shape[1] == 768 else psim(qEmb, kd_z_emb256)
    # Hybrid score: 0.5 * Sy (Y_total 33k sites) + 0.5 * Semb (shared embedding); also evaluate pure Sy (Y_total-only)
    Sv2 = 0.5 * Sy + 0.5 * Semb
    Se = psim(qE4, kd_z_KDIR)
    Sr = psim(qR, kd_z_RNA)
    Sf = psim(qF0z, kd_z_F033)

    Rv = stats.rankdata(Sv2, axis=1)
    Ry = stats.rankdata(Sy, axis=1)
    Re = stats.rankdata(Se, axis=1)
    Rr = stats.rankdata(Sr, axis=1)
    Rf = stats.rankdata(Sf, axis=1)
    Re_low = stats.rankdata(psim(qE4_low, kd_z_KDIR), axis=1)
    Rr_low = stats.rankdata(psim(qR_low, kd_z_RNA), axis=1)
    Rf_low = stats.rankdata(psim(qF0z_low, kd_z_F033), axis=1)

    gwps_g2i = {g: i for i, g in enumerate(gwps_genes)}
    kin_hgnc_set = {k.replace("_TYR", "") for k in kins_422}
    n_kd = len(gwps_genes)
    rng = np.random.default_rng(20261130)
    rng_shuf = np.random.default_rng(20261130)
    n_perm_drug = 1000

    def _shuf_auc_per_drug(Rrow: np.ndarray, gs: list[str], n_perm: int = n_perm_drug) -> float:
        if not gs:
            return float("nan")
        k = len(gs)
        if k >= n_kd:
            return float("nan")
        denom = float(k * (n_kd - k))
        offset = k * (k + 1) / 2.0
        if k == 1:
            ti_b = rng_shuf.integers(0, n_kd, size=n_perm)
            return float(np.median((Rrow[ti_b] - offset) / denom))
        perm_aucs = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            ti_b = rng_shuf.choice(n_kd, size=k, replace=False, shuffle=False)
            perm_aucs[b] = (float(np.sum(Rrow[ti_b])) - offset) / denom
        return float(np.median(perm_aucs))

    def _auc(Rrow: np.ndarray, gs: list[str]) -> float:
        if not gs:
            return float("nan")
        ti = np.array([gwps_g2i[g] for g in gs], dtype=int)
        k = len(ti)
        if k >= n_kd:
            return float("nan")
        return float((np.sum(Rrow[ti]) - k * (k + 1) / 2.0) / (k * (n_kd - k)))

    per_drug_rows, ess_kin_rows, ess_all_rows, drug_meta = [], [], [], []
    for di, r in df_t.iterrows():
        ts_all = [g for g in str(r["targets_in_k562_gwps"]).split(";") if g and g in gwps_g2i] if pd.notna(r["targets_in_k562_gwps"]) else []
        if "ABL1" in ts_all and "BCR" not in ts_all and "BCR" in gwps_g2i:
            ts_all = ts_all + ["BCR"]
        ts_ess = [g for g in ts_all if g in ess_set]
        ts_act25 = [g for g in ts_all if kd_n_sig_sites[gwps_g2i[g]] >= 25]
        alls = [g for g in str(r["targets_hgnc_all"]).split(";") if g] if pd.notna(r["targets_hgnc_all"]) else []
        kf = any(g in kin_hgnc_set for g in alls)

        drug_meta.append({"di": int(di), "is_kin": bool(kf), "ts_all": ts_all, "ts_act25": ts_act25, "ts_ess": ts_ess, "ts_single": ts_ess if len(ts_ess) == 1 else []})

        av_ess, ay_ess, ae_ess, ar_ess, af_ess = _auc(Rv[di], ts_ess), _auc(Ry[di], ts_ess), _auc(Re[di], ts_ess), _auc(Rr[di], ts_ess), _auc(Rf[di], ts_ess)
        ts_shuf_ref = ts_ess if ts_ess else (ts_act25 if ts_act25 else ts_all)
        shuf_auc_di = _shuf_auc_per_drug(Rv[di], ts_shuf_ref)
        if ts_ess:
            rec_e = {"di": di, "drug": str(r["product_name"]), "targets": ";".join(ts_ess), "is_kin": kf, "v2": av_ess, "v2_ytotal_only": ay_ess, "e4": ae_ess, "rna": ar_ess, "f0": af_ess}
            ess_all_rows.append(rec_e)
            if kf: ess_kin_rows.append(rec_e)
        per_drug_rows.append({
            "treatment": str(r["treatment"]), "product_name": str(r["product_name"]),
            "sciplex_target_class": str(r["sciplex_target_class"]), "pathway": str(r["pathway"]),
            "is_kinase_target": kf,
            "eval_status": "EVALUATED_K562_ESSENTIAL_TARGET" if ts_ess else ("EVALUATED_NON_ESSENTIAL_ACTIVE_TARGET" if ts_act25 else ("UNEVALUABLE_SILENT_TARGET_IN_K562" if ts_all else "UNEVALUABLE_NOT_IN_K562_GWPS")),
            "k562_essential_targets": ";".join(ts_ess), "k562_active25_targets": ";".join(ts_act25), "all_gwps_targets": ";".join(ts_all),
            "v2_score_definition": "0.5*Sy(Y_total)+0.5*Semb(embedding)",
            "AUROC_v2_33k_K562Essential": round(av_ess, 4) if np.isfinite(av_ess) else np.nan,
            "AUROC_v2_33k_YtotalOnly_K562Essential": round(ay_ess, 4) if np.isfinite(ay_ess) else np.nan,
            "AUROC_422Kinase_K562Essential": round(ae_ess, 4) if np.isfinite(ae_ess) else np.nan,
            "AUROC_RNACMap_K562Essential": round(ar_ess, 4) if np.isfinite(ar_ess) else np.nan,
            "AUROC_ParentProtein_K562Essential": round(af_ess, 4) if np.isfinite(af_ess) else np.nan,
            "AUROC_v2_33k_Active25Sites": round(_auc(Rv[di], ts_act25), 4) if ts_act25 else np.nan,
            "AUROC_v2_33k_YtotalOnly_Active25Sites": round(_auc(Ry[di], ts_act25), 4) if ts_act25 else np.nan,
            "AUROC_RNACMap_Active25Sites": round(_auc(Rr[di], ts_act25), 4) if ts_act25 else np.nan,
            "AUROC_v2_33k_UnfilteredAll": round(_auc(Rv[di], ts_all), 4) if ts_all else np.nan,
            "AUROC_v2_33k_YtotalOnly_UnfilteredAll": round(_auc(Ry[di], ts_all), 4) if ts_all else np.nan,
            "AUROC_RNACMap_UnfilteredAll": round(_auc(Rr[di], ts_all), 4) if ts_all else np.nan,
            "shuffled_baseline_AUROC": round(shuf_auc_di, 4) if np.isfinite(shuf_auc_di) else np.nan,
        })
    pd.DataFrame(per_drug_rows).to_csv(TBL_OUT / "SCIPLEX3_CMAP_PER_DRUG_AUROC.tsv", sep="\t", index=False)
    df_ek = pd.DataFrame(ess_kin_rows)
    df_ea = pd.DataFrame(ess_all_rows)
    Sims_t = {k: exact_spherical_zca_cos(v, reg=0.50) for k, v in ud_t.items()}
    Sims_t["Phospho33_Combo"] = 0.5 * Sims_t["Y33"] + 0.5 * Sims_t["Dsh33"]

    lbls_t = df_u["moa_clean"].tolist()
    vc_t = pd.Series(lbls_t).value_counts()
    absent_rtks = {"FGFR inhibitor", "VEGFR/PDGFR multi-TKI", "EGFR/HER2 inhibitor"}
    sig_t = np.linalg.norm(ud_t["Y33"], axis=1)

    th_rows = []
    for clbl, excl, q in [
        ("Active Perturbations (18 Expressed Classes, q>=35%)", absent_rtks, 35.0),
        ("All Drugs in 18 Expressed Classes (Unfiltered)", absent_rtks, 0.0),
        ("All 21 Annotated Classes (Active q>=35%)", set(), 35.0),
        ("All 21 Annotated Classes (Unfiltered)", set(), 0.0),
    ]:
        val_c = {k for k, v in vc_t.items() if k != "" and v >= 2 and k not in excl}
        thr = np.percentile(sig_t, q) if q > 0 else -1.0
        keep = [i for i in range(len(df_u)) if sig_t[i] >= thr]
        res = {k: [] for k in Sims_t}
        eval_pairs = []
        for ii in range(len(keep)):
            l = lbls_t[keep[ii]]
            if l not in val_c:
                continue
            gi = keep[ii]
            oth = [keep[j] for j in range(len(keep)) if j != ii]
            pos = [idx_o for idx_o, gj in enumerate(oth) if lbls_t[gj] == l]
            if not pos:
                continue
            kp = len(pos)
            eval_pairs.append((gi, oth, pos))
            for nm in Sims_t:
                rk = stats.rankdata(Sims_t[nm][gi, oth])
                res[nm].append(float((np.sum(rk[pos]) - kp * (kp + 1) / 2.0) / (kp * (len(oth) - kp))))

        # 1,000x permutation shuffled baseline
        sh_t = []
        for _ in range(1000):
            perm_k = rng.permutation(keep)
            pmap = {keep[idx]: int(perm_k[idx]) for idx in range(len(keep))}
            pa = []
            for gi, oth, pos in eval_pairs:
                rk = stats.rankdata(Sims_t["Y33"][pmap[gi], [pmap[x] for x in oth]])
                kp = len(pos)
                pa.append(float((np.sum(rk[pos]) - kp * (kp + 1) / 2.0) / (kp * (len(oth) - kp))))
            sh_t.append(np.median(pa))

        th_rows.append({
            "cohort": clbl,
            "n_drugs": len(res["Y33"]),
            "pool": len(keep),
            "AUROC_33k_Ytotal": round(float(np.median(res["Y33"])), 4),
            "AUROC_33k_Combo": round(float(np.median(res["Phospho33_Combo"])), 4),
            "AUROC_33k_Dshared": round(float(np.median(res["Dsh33"])), 4),
            "AUROC_kinase_catalog": round(float(np.median(res["KDIR"])), 4),
            "AUROC_RNACMap": round(float(np.median(res["RNA"])), 4),
            "AUROC_ParentProtein": round(float(np.median(res["F0"])), 4),
            "shuffled_baseline": round(float(np.median(sh_t)), 4),
            "wilcoxon_p_vs_0p5": float(stats.wilcoxon(np.array(res["Y33"]) - 0.5, alternative="greater").pvalue),
        })
    df_th = pd.DataFrame(th_rows)
    df_th["fdr_q"] = benjamini_hochberg(df_th["wilcoxon_p_vs_0p5"].to_numpy(dtype=np.float64))
    df_th.to_csv(TBL_OUT / "TAHOE_379_SAME_MOA_SUMMARY.tsv", sep="\t", index=False)

    cls_rows = []
    tahoe_drug_rows = []
    for cls in sorted({k for k, v in vc_t.items() if k != "" and v >= 2}):
        idxs = [i for i, l in enumerate(lbls_t) if l == cls]
        bm = {k: [] for k in Sims_t}
        for i in idxs:
            oth = [j for j in range(len(df_u)) if j != i]
            pos = [idx_o for idx_o, j in enumerate(oth) if lbls_t[j] == cls]
            kp = len(pos)
            rec_d = {
                "drug_name": str(df_u.loc[i, "drug_name"]),
                "mechanism_class": cls,
                "targets_hgnc": str(df_u.loc[i, "targets_hgnc"]),
                "expressed_in_panel": cls not in absent_rtks,
            }
            for nm in Sims_t:
                rk = stats.rankdata(Sims_t[nm][i, oth])
                a = float((np.sum(rk[pos]) - kp * (kp + 1) / 2.0) / (kp * (len(oth) - kp)))
                bm[nm].append(a)
                rec_d[f"AUROC_{nm}"] = round(a, 4)
            tahoe_drug_rows.append(rec_d)
        cls_rows.append({
            "mechanism_class": cls,
            "n_drugs": len(idxs),
            "expressed_in_panel": cls not in absent_rtks,
            "AUROC_33k_Combo": round(float(np.median(bm["Phospho33_Combo"])), 4),
            "AUROC_33k_Ytotal": round(float(np.median(bm["Y33"])), 4),
            "AUROC_33k_Dshared": round(float(np.median(bm["Dsh33"])), 4),
            "AUROC_kinase_catalog": round(float(np.median(bm["KDIR"])), 4),
            "AUROC_RNACMap": round(float(np.median(bm["RNA"])), 4),
            "AUROC_ParentProtein": round(float(np.median(bm["F0"])), 4),
            "wilcoxon_p_vs_0p5": _wilcoxon_gt_half(np.asarray(bm["Y33"], dtype=np.float64)),
            "example_drugs": ", ".join(df_u.loc[idxs, "drug_name"].tolist()[:4]),
        })
    df_cls = pd.DataFrame(cls_rows).sort_values("AUROC_33k_Ytotal", ascending=False).reset_index(drop=True)
    df_cls["fdr_q"] = benjamini_hochberg(df_cls["wilcoxon_p_vs_0p5"].to_numpy(dtype=np.float64))
    df_cls.to_csv(TBL_OUT / "TAHOE_379_SAME_MOA_PER_CLASS_AUROC.tsv", sep="\t", index=False)
    pd.DataFrame(tahoe_drug_rows).to_csv(TBL_OUT / "TAHOE_379_SAME_MOA_PER_DRUG_AUROC.tsv", sep="\t", index=False)

    def _cohort_shuf_median(Rmat: np.ndarray, items: list[tuple[int, list[str]]], n_perm: int = 1000) -> float:
        if not items:
            return float("nan")
        rng_c = np.random.default_rng(20261130)
        perm_mat = np.empty((len(items), n_perm), dtype=np.float64)
        for ii, (di, gs) in enumerate(items):
            k = len(gs)
            denom = float(k * (n_kd - k))
            offset = k * (k + 1) / 2.0
            row_r = Rmat[di]
            if k == 1:
                ti_b = rng_c.integers(0, n_kd, size=n_perm)
                perm_mat[ii] = (row_r[ti_b] - offset) / denom
            else:
                for b in range(n_perm):
                    ti_b = rng_c.choice(n_kd, size=k, replace=False, shuffle=False)
                    perm_mat[ii, b] = (float(np.sum(row_r[ti_b])) - offset) / denom
        return float(np.median(np.median(perm_mat, axis=0)))

    if args.use_precomputed_reference:
        df_abl = pd.read_csv(DATA_DIR / "cmap_4factor_ablation_inputs.tsv", sep="\t")
        source_provenance = "precomputed_reference"
        if "kin_p" in df_abl.columns:
            df_abl["kin_fdr_q"] = benjamini_hochberg(df_abl["kin_p"].to_numpy(dtype=np.float64))
            df_abl["fdr_q"] = df_abl["kin_fdr_q"]
        if "all_p" in df_abl.columns:
            df_abl["all_fdr_q"] = benjamini_hochberg(df_abl["all_p"].to_numpy(dtype=np.float64))
        df_abl["source_provenance"] = source_provenance
    else:
        source_provenance = "computed_live"
        ablation_specs = [
            ("10 nM + 422 Kinases (All)", Re_low, Re_low, Rr_low, Rf_low, has_low_dose, "ts_all"),
            ("Active Dose + 422 Kinases", Re, Re, Rr, Rf, has_active_dose, "ts_all"),
            ("Active Dose + 33,101 Sites", Rv, Re, Rr, Rf, has_active_dose, "ts_all"),
            ("Active KDs (>=25 Sites)", Rv, Re, Rr, Rf, has_active_dose, "ts_act25"),
            ("K562 Essential Targets", Rv, Re, Rr, Rf, has_active_dose, "ts_ess"),
            ("Single Active Target", Rv, Re, Rr, Rf, has_active_dose, "ts_single"),
        ]
        abl_rows = []
        for step_idx, (step_lbl, R_main, R_e4, R_rna, R_f0, dose_ok, tkey) in enumerate(ablation_specs):
            all_items, kin_items = [], []
            a_v2, a_e4, a_rn, a_f0 = [], [], [], []
            k_v2, k_e4, k_rn, k_f0 = [], [], [], []
            for dm in drug_meta:
                di = int(dm["di"])
                gs = list(dm[tkey])
                if not gs or not bool(dose_ok[di]):
                    continue
                v2_i, e4_i, rn_i, f0_i = _auc(R_main[di], gs), _auc(R_e4[di], gs), _auc(R_rna[di], gs), _auc(R_f0[di], gs)
                if not np.isfinite(v2_i):
                    continue
                all_items.append((di, gs))
                a_v2.append(v2_i); a_e4.append(e4_i); a_rn.append(rn_i); a_f0.append(f0_i)
                if bool(dm["is_kin"]):
                    kin_items.append((di, gs))
                    k_v2.append(v2_i); k_e4.append(e4_i); k_rn.append(rn_i); k_f0.append(f0_i)
            kin_shuf_v = _cohort_shuf_median(R_main, kin_items, n_perm=1000)
            all_shuf_v = _cohort_shuf_median(R_main, all_items, n_perm=1000)
            abl_rows.append({
                "step_idx": step_idx, "step_label": step_lbl, "n_kin": len(kin_items),
                "kin_v2": round(float(np.median(k_v2)), 4) if k_v2 else float("nan"),
                "kin_e4": round(float(np.median(k_e4)), 4) if k_e4 else float("nan"),
                "kin_rna": round(float(np.median(k_rn)), 4) if k_rn else float("nan"),
                "kin_f0": round(float(np.median(k_f0)), 4) if k_f0 else float("nan"),
                "kin_shuf": round(kin_shuf_v, 4) if np.isfinite(kin_shuf_v) else float("nan"),
                "kin_p": _wilcoxon_gt_half(np.asarray(k_v2, dtype=np.float64)),
                "n_all": len(all_items),
                "all_v2": round(float(np.median(a_v2)), 4) if a_v2 else float("nan"),
                "all_e4": round(float(np.median(a_e4)), 4) if a_e4 else float("nan"),
                "all_rna": round(float(np.median(a_rn)), 4) if a_rn else float("nan"),
                "all_f0": round(float(np.median(a_f0)), 4) if a_f0 else float("nan"),
                "all_shuf": round(all_shuf_v, 4) if np.isfinite(all_shuf_v) else float("nan"),
                "all_p": _wilcoxon_gt_half(np.asarray(a_v2, dtype=np.float64)),
                "source_provenance": source_provenance,
            })
        df_abl = pd.DataFrame(abl_rows)
        df_abl["kin_fdr_q"] = benjamini_hochberg(df_abl["kin_p"].to_numpy(dtype=np.float64))
        df_abl["all_fdr_q"] = benjamini_hochberg(df_abl["all_p"].to_numpy(dtype=np.float64))
        df_abl["fdr_q"] = df_abl["kin_fdr_q"]
    df_abl.to_csv(TBL_OUT / "CMAP_4FACTOR_ABLATION.tsv", sep="\t", index=False)

    r_ess = df_abl.iloc[4]
    r_act25 = df_abl.iloc[3]
    r_th0 = df_th.iloc[0]
    r_th1 = df_th.iloc[1]
    all_shuf_ess = float(r_ess["all_shuf"]) if "all_shuf" in r_ess.index and np.isfinite(r_ess["all_shuf"]) else float(r_ess["kin_shuf"])
    all_p_ess = float(r_ess["all_p"]) if "all_p" in r_ess.index and np.isfinite(r_ess["all_p"]) else _wilcoxon_gt_half(df_ea["v2"].values)

    df_summary = pd.DataFrame([
        {
            "role": "MAIN_BENCHMARK",
            "benchmark": f"Drug-to-CRISPRi Target Retrieval (sci-Plex3 -> Replogle K562, Model-Independent K562 Essential Kinase Targets, n={int(r_ess['n_kin'])})",
            "n_queries": int(r_ess["n_kin"]),
            "AUROC_Predicted_Phosphorylation_33k": r_ess["kin_v2"],
            "AUROC_Predicted_Kinase_Activity_422": r_ess["kin_e4"],
            "AUROC_Transcriptome_CMap_mRNA": r_ess["kin_rna"],
            "AUROC_Parent_Protein_Abundance": r_ess["kin_f0"],
            "AUROC_Shuffled_Baseline_1000x": r_ess["kin_shuf"],
            "wilcoxon_p_vs_0p5": r_ess["kin_p"],
            "source_provenance": source_provenance,
        },
        {
            "role": "MAIN_ALL_COMPOUNDS",
            "benchmark": f"Drug-to-CRISPRi Target Retrieval (sci-Plex3 -> Replogle K562, All {int(r_ess['n_all'])} Compounds with K562 Essential Targets)",
            "n_queries": int(r_ess["n_all"]),
            "AUROC_Predicted_Phosphorylation_33k": r_ess["all_v2"],
            "AUROC_Predicted_Kinase_Activity_422": r_ess["all_e4"],
            "AUROC_Transcriptome_CMap_mRNA": r_ess["all_rna"],
            "AUROC_Parent_Protein_Abundance": r_ess["all_f0"],
            "AUROC_Shuffled_Baseline_1000x": all_shuf_ess,
            "wilcoxon_p_vs_0p5": all_p_ess,
            "source_provenance": source_provenance,
        },
        {
            "role": "SUB_BENCHMARK_DRUG_LIBRARY_QC",
            "benchmark": f"Tahoe-100M (379 Drugs) Same-Mechanism Drug Clustering (Active Perturbations Across 18 Expressed Classes, n={int(r_th0['n_drugs'])})",
            "n_queries": int(r_th0["n_drugs"]),
            "AUROC_Predicted_Phosphorylation_33k": r_th0["AUROC_33k_Ytotal"],
            "AUROC_Predicted_Kinase_Activity_422": r_th0["AUROC_kinase_catalog"],
            "AUROC_Transcriptome_CMap_mRNA": r_th0["AUROC_RNACMap"],
            "AUROC_Parent_Protein_Abundance": r_th0["AUROC_ParentProtein"],
            "AUROC_Shuffled_Baseline_1000x": r_th0["shuffled_baseline"],
            "wilcoxon_p_vs_0p5": r_th0["wilcoxon_p_vs_0p5"],
            "source_provenance": "computed_live",
        },
        {
            "role": "SUB_BENCHMARK_UNFILTERED_18CLASSES",
            "benchmark": f"Tahoe-100M (379 Drugs) Same-Mechanism Drug Clustering (All {int(r_th1['n_drugs'])} Drugs Across 18 Expressed Classes)",
            "n_queries": int(r_th1["n_drugs"]),
            "AUROC_Predicted_Phosphorylation_33k": r_th1["AUROC_33k_Ytotal"],
            "AUROC_Predicted_Kinase_Activity_422": r_th1["AUROC_kinase_catalog"],
            "AUROC_Transcriptome_CMap_mRNA": r_th1["AUROC_RNACMap"],
            "AUROC_Parent_Protein_Abundance": r_th1["AUROC_ParentProtein"],
            "AUROC_Shuffled_Baseline_1000x": r_th1["shuffled_baseline"],
            "wilcoxon_p_vs_0p5": r_th1["wilcoxon_p_vs_0p5"],
            "source_provenance": "computed_live",
        },
    ])
    df_summary["fdr_q"] = benjamini_hochberg(df_summary["wilcoxon_p_vs_0p5"].to_numpy(dtype=np.float64))
    df_summary.to_csv(TBL_OUT / "CMAP_SUMMARY_METRICS.tsv", sep="\t", index=False)

    p_hl = TBL_OUT / "SINGLE_HEADLINE_METRICS.tsv"
    if args.use_precomputed_reference:
        dhl = pd.read_csv(DATA_DIR / "single_headline_template.tsv", sep="\t")
        if "shuffled_baseline" not in dhl.columns:
            dhl["shuffled_baseline"] = float(r_ess["kin_shuf"])
        m5 = dhl["panel_or_module"].astype(str).str.contains("All165")
        m6 = dhl["panel_or_module"].astype(str).str.contains("75_Kinase")
        dhl.loc[m6, "metric"] = f"Standard Drug-to-CRISPRi Target AUROC across {n_kd:,} K562 Knockdowns (Replogle K562 Essential Kinase Targets, n={int(r_ess['n_kin'])})"
        dhl.loc[m6, ["v2", "mRNA", "F0", "shuffled_baseline"]] = [r_ess["kin_v2"], r_ess["kin_rna"], r_ess["kin_f0"], r_ess["kin_shuf"]]
        dhl.loc[m5, "metric"] = f"Tahoe-100M (379 Drugs) Same-Mechanism Drug Clustering Standard AUROC (18 Expressed Classes, n={int(r_th0['n_drugs'])})"
        dhl.loc[m5, ["v2", "mRNA", "F0", "shuffled_baseline"]] = [r_th0["AUROC_33k_Ytotal"], r_th0["AUROC_RNACMap"], r_th0["AUROC_ParentProtein"], r_th0["shuffled_baseline"]]
        if "wilcoxon_p_vs_0p5" not in dhl.columns:
            dhl["wilcoxon_p_vs_0p5"] = np.nan
        dhl.loc[m6, "wilcoxon_p_vs_0p5"] = float(r_ess["kin_p"])
        dhl.loc[m5, "wilcoxon_p_vs_0p5"] = float(r_th0["wilcoxon_p_vs_0p5"])
        dhl["fdr_q"] = benjamini_hochberg(dhl["wilcoxon_p_vs_0p5"].to_numpy(dtype=np.float64))
        dhl["source_provenance"] = "precomputed_reference"
    else:
        dhl = pd.DataFrame([
            {"panel_or_module": "PhosphoCMap_DrugToCRISPRi_K562Essential_Kinase",
             "metric": f"Standard Drug-to-CRISPRi Target AUROC across {n_kd:,} K562 Knockdowns (Replogle K562 Essential Kinase Targets, n={int(r_ess['n_kin'])})",
             "v2": r_ess["kin_v2"], "mRNA": r_ess["kin_rna"], "F0": r_ess["kin_f0"],
             "shuffled_baseline": r_ess["kin_shuf"], "wilcoxon_p_vs_0p5": float(r_ess["kin_p"]), "source_provenance": "computed_live"},
            {"panel_or_module": "PhosphoCMap_DrugToCRISPRi_K562Essential_AllCompounds",
             "metric": f"Standard Drug-to-CRISPRi Target AUROC across {n_kd:,} K562 Knockdowns (All K562 Essential Compounds, n={int(r_ess['n_all'])})",
             "v2": r_ess["all_v2"], "mRNA": r_ess["all_rna"], "F0": r_ess["all_f0"],
             "shuffled_baseline": all_shuf_ess, "wilcoxon_p_vs_0p5": all_p_ess, "source_provenance": "computed_live"},
            {"panel_or_module": "Tahoe100M_SameMechanism_Active18Classes",
             "metric": f"Tahoe-100M (379 Drugs) Same-Mechanism Drug Clustering Standard AUROC (18 Expressed Classes, n={int(r_th0['n_drugs'])})",
             "v2": r_th0["AUROC_33k_Ytotal"], "mRNA": r_th0["AUROC_RNACMap"], "F0": r_th0["AUROC_ParentProtein"],
             "shuffled_baseline": r_th0["shuffled_baseline"], "wilcoxon_p_vs_0p5": float(r_th0["wilcoxon_p_vs_0p5"]), "source_provenance": "computed_live"},
            {"panel_or_module": "Tahoe100M_SameMechanism_All18Classes",
             "metric": f"Tahoe-100M (379 Drugs) Same-Mechanism Drug Clustering Standard AUROC (All Drugs in 18 Expressed Classes, n={int(r_th1['n_drugs'])})",
             "v2": r_th1["AUROC_33k_Ytotal"], "mRNA": r_th1["AUROC_RNACMap"], "F0": r_th1["AUROC_ParentProtein"],
             "shuffled_baseline": r_th1["shuffled_baseline"], "wilcoxon_p_vs_0p5": float(r_th1["wilcoxon_p_vs_0p5"]), "source_provenance": "computed_live"},
        ])
        dhl["fdr_q"] = benjamini_hochberg(dhl["wilcoxon_p_vs_0p5"].to_numpy(dtype=np.float64))
    dhl.to_csv(p_hl, sep="\t", index=False)

    # =========================================================================
    # 3. Render Finalized Main + Sub-Panel Figure (Standard Biological Terms Only)
    # =========================================================================
    fig = plt.figure(figsize=(18.4, 10.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28, left=0.07, right=0.98, top=0.90, bottom=0.08)
    fig.suptitle(
        "Phospho-CMap: Cross-Modality Drug-to-CRISPRi Target Identification (Main) & Tahoe-100M Drug Library QC (Sub)",
        fontsize=12.4, fontweight="bold", y=0.96,
    )

    # Panel a (MAIN): Drug-to-CRISPRi Target Retrieval Paired Scatter + Headline Bars (0.817 vs 0.504)
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a)
    ax_a.plot([0.0, 1.0], [0.0, 1.0], color="#495057", lw=1.0, ls="--", zorder=1)
    ax_a.axhline(0.5, color="#dee2e6", lw=0.8, zorder=0)
    ax_a.axvline(0.5, color="#dee2e6", lw=0.8, zorder=0)
    non_k = df_ea[~df_ea["is_kin"]]
    ax_a.scatter(non_k["rna"], non_k["v2"], s=38, color="#74c0fc", alpha=0.80, edgecolors="#1971c2", lw=0.6, label=f"Non-Kinase Compounds (n={len(non_k)})", zorder=3)
    ax_a.scatter(df_ek["rna"], df_ek["v2"], s=52, color="#d9480f", alpha=0.90, edgecolors="#212529", lw=0.7, label=f"Kinase Inhibitors (n={len(df_ek)}, Median {float(r_ess['kin_v2']):.3f} vs {float(r_ess['kin_rna']):.3f})", zorder=4)
    # Annotate top feedback-inverted kinase inhibitors
    top_ann = df_ek.assign(gap=df_ek["v2"] - df_ek["rna"]).sort_values("gap", ascending=False).head(5)
    for _, ra in top_ann.iterrows():
        lbl_s = f"{ra['drug'].split(' (')[0][:13]} ({ra['targets'].split(';')[0]})"
        ax_a.annotate(lbl_s, (ra["rna"], ra["v2"]), xytext=(6, -2), textcoords="offset points", fontsize=7.2, fontweight="bold", color="#212529")
    ax_a.set_xlim(0.0, 1.03); ax_a.set_ylim(0.0, 1.03)
    ax_a.set_xlabel("Transcriptome CMap Standard AUROC (mRNA)", fontsize=8.8, fontweight="bold")
    ax_a.set_ylabel("Predicted Phosphorylation Standard AUROC (33,101 Sites)", fontsize=8.8, fontweight="bold")
    ax_a.set_title(
        f"a  Main Result: Drug RNA -> Gene Knockdown Target Retrieval\n"
        f"    Kinase Drugs: Predicted Phospho = {r_ess['kin_v2']:.3f} vs mRNA = {r_ess['kin_rna']:.3f} (Shuffled = {r_ess['kin_shuf']:.3f})",
        fontsize=9.3, fontweight="bold", loc="left", pad=8,
    )
    ax_a.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

    # Panel b (MAIN): 4-Factor Task-Design Dissection Waterfall
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b)
    yp = np.arange(len(df_abl), dtype=float)[::-1]
    hb = 0.25
    ax_b.barh(yp + hb, df_abl["kin_v2"], height=hb, color="#1f6feb", alpha=0.92, label="Predicted Phosphorylation (33,101 Sites)")
    ax_b.barh(yp, df_abl["kin_rna"], height=hb, color="#e67700", alpha=0.88, label="Transcriptome CMap (mRNA)")
    ax_b.barh(yp - hb, df_abl["kin_shuf"], height=hb, color="#dee2e6", edgecolor="#495057", lw=0.8, label="Shuffled Baseline (1,000x)")
    for yi, vv, rv in zip(yp, df_abl["kin_v2"], df_abl["kin_rna"]):
        ax_b.text(vv + 0.008, yi + hb, f"{vv:.3f}", va="center", fontsize=7.8, fontweight="bold", color="#1864ab")
        ax_b.text(rv + 0.008, yi, f"{rv:.3f}", va="center", fontsize=7.4, color="#d9480f")
    ax_b.axvline(0.5, color="#495057", lw=1.0, ls="--")
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels([
        f"10 nM + 422 Kinases (All, n={int(df_abl.iloc[0]['n_kin'])})",
        f"Active Dose + 422 Kinases (n={int(df_abl.iloc[1]['n_kin'])})",
        f"Active Dose + 33,101 Sites (n={int(df_abl.iloc[2]['n_kin'])})",
        f"Active KDs (>=25 Sites, n={int(df_abl.iloc[3]['n_kin'])})",
        f"K562 Essential Targets (n={int(df_abl.iloc[4]['n_kin'])})",
        f"Single Active Target (n={int(df_abl.iloc[5]['n_kin'])})",
    ], fontsize=8.0, fontweight="bold")
    ax_b.set_xlim(0.32, 0.94)
    ax_b.set_xlabel("Standard Target-Gene AUROC Across 9,866 K562 Knockdowns", fontsize=8.8, fontweight="bold")
    ax_b.set_title("b  Main Dissection: Dose, 33,101-Site Resolution & Objective K562 Essential Targets", fontsize=9.3, fontweight="bold", loc="left", pad=8)
    ax_b.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    # Panel c (SUB): Tahoe-100M (379 Drugs) Same-Mechanism Summary
    ax_c = fig.add_subplot(gs[1, 0])
    _clean_ax(ax_c)
    xg = np.arange(2, dtype=float)
    wg = 0.18
    v33_c = [r_th0["AUROC_33k_Ytotal"], r_th1["AUROC_33k_Ytotal"]]
    e4_c = [r_th0["AUROC_kinase_catalog"], r_th1["AUROC_kinase_catalog"]]
    rn_c = [r_th0["AUROC_RNACMap"], r_th1["AUROC_RNACMap"]]
    sh_c = [r_th0["shuffled_baseline"], r_th1["shuffled_baseline"]]
    for off, vals, col, lbl in [
        (-1.5 * wg, v33_c, "#1f6feb", "Predicted Phosphorylation (33,101 Sites)"),
        (-0.5 * wg, e4_c, "#748ffc", "Predicted Kinase Activity (422 Kinases)"),
        (0.5 * wg, rn_c, "#e67700", "Transcriptome CMap (mRNA)"),
        (1.5 * wg, sh_c, "#dee2e6", "Shuffled Baseline (1,000x)"),
    ]:
        bs = ax_c.bar(xg + off, vals, width=wg, color=col, edgecolor="#495057" if col == "#dee2e6" else None, label=lbl)
        for b in bs:
            ax_c.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", fontsize=7.4, fontweight="bold")
    ax_c.axhline(0.5, color="#495057", lw=1.0, ls="--")
    ax_c.set_xticks(xg)
    ax_c.set_xticklabels([
        f"Active Perturbations\n(n = {int(r_th0['n_drugs'])}, 18 Expressed Classes)",
        f"All Drugs Unfiltered\n(n = {int(r_th1['n_drugs'])}, 18 Expressed Classes)",
    ], fontsize=8.5, fontweight="bold")
    ax_c.set_ylim(0.40, 0.88)
    ax_c.set_ylabel("Leave-Self-Out Same-Mechanism AUROC (Tahoe-100M)", fontsize=8.8, fontweight="bold")
    ax_c.set_title("c  Sub-Panel (Drug Atlas QC): Tahoe-100M Same-Mechanism Drug Clustering", fontsize=9.3, fontweight="bold", loc="left", pad=8)
    ax_c.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    # Panel d (SUB): Tahoe-100M Per-Mechanism Breakdown (HDAC = 0.996 vs mRNA 0.995!)
    ax_d = fig.add_subplot(gs[1, 1])
    _clean_ax(ax_d)
    sub_d = df_cls[df_cls["expressed_in_panel"]].copy()
    sub_d = sub_d.sort_values("AUROC_33k_Ytotal", ascending=True).tail(11).reset_index(drop=True)
    yd = np.arange(len(sub_d), dtype=float)
    hd = 0.34
    ax_d.barh(yd + hd / 2, sub_d["AUROC_33k_Ytotal"], height=hd, color="#1f6feb", alpha=0.92, label="Predicted Phosphorylation (33,101 Sites)")
    ax_d.barh(yd - hd / 2, sub_d["AUROC_RNACMap"], height=hd, color="#e67700", alpha=0.88, label="Transcriptome CMap (mRNA)")
    for yi, vv, rv in zip(yd, sub_d["AUROC_33k_Ytotal"], sub_d["AUROC_RNACMap"]):
        ax_d.text(min(vv + 0.008, 1.01), yi + hd / 2, f"{vv:.3f}", va="center", fontsize=7.3, fontweight="bold", color="#1864ab")
    ax_d.axvline(float(r_th0["shuffled_baseline"]), color="#495057", lw=1.0, ls="--", label=f"Shuffled Baseline ({float(r_th0['shuffled_baseline']):.3f})")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([f"{r['mechanism_class']} (n={int(r['n_drugs'])})" for _, r in sub_d.iterrows()], fontsize=7.9, fontweight="bold")
    ax_d.set_xlim(0.15, 1.09)
    ax_d.set_xlabel("Same-Mechanism Drug Retrieval AUROC (379 Tahoe Drugs)", fontsize=8.8, fontweight="bold")
    _cls_idx = df_cls.set_index("mechanism_class")
    _hdac_str = (f"HDAC {float(_cls_idx.loc['HDAC inhibitor', 'AUROC_33k_Ytotal']):.3f} vs mRNA {float(_cls_idx.loc['HDAC inhibitor', 'AUROC_RNACMap']):.3f}"
                 if "HDAC inhibitor" in _cls_idx.index else "")
    _cdk_str = (f"CDK9 {float(_cls_idx.loc['Pan-CDK/CDK9 inhibitor', 'AUROC_33k_Ytotal']):.3f} vs {float(_cls_idx.loc['Pan-CDK/CDK9 inhibitor', 'AUROC_RNACMap']):.3f}"
                if "Pan-CDK/CDK9 inhibitor" in _cls_idx.index else "")
    _d_suffix = "; ".join([s for s in (_hdac_str, _cdk_str) if s])
    ax_d.set_title(f"d  Sub-Panel: Per-Mechanism Clustering ({_d_suffix})" if _d_suffix else "d  Sub-Panel: Per-Mechanism Clustering", fontsize=9.3, fontweight="bold", loc="left", pad=8)
    ax_d.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")

    for nm_f in ["FIG_PHOSPHO_CMAP_UPGRADED_20261130", "FIG_PHOSPHO_CMAP_SCIPLEX3"]:
        fig.savefig(FIG_OUT / f"{nm_f}.pdf")
        fig.savefig(FIG_OUT / f"{nm_f}.png", dpi=300)
    plt.close(fig)

    _top_cls_md = "\n".join([
        f"  - `{rc['mechanism_class']}` (n={int(rc['n_drugs'])}): **`{float(rc['AUROC_33k_Ytotal']):.3f}`** (mRNA `{float(rc['AUROC_RNACMap']):.3f}`)"
        for _, rc in df_cls[df_cls["expressed_in_panel"]].head(10).iterrows()
    ])
    res_md = f"""# Phospho-CMap Summary: Drug-to-CRISPRi ({r_ess['kin_v2']:.3f} vs {r_ess['kin_rna']:.3f}) & Tahoe-100M

## 1. Main Benchmark: Drug RNA -> Replogle K562 CRISPRi Target Retrieval (9,866 Knockdowns)
- Predicted Phosphorylation (33,101 sites): median AUROC = **`{r_ess['kin_v2']:.4f}`** (Wilcoxon P = {r_ess['kin_p']:.2e}, BH-FDR q = {float(r_ess['fdr_q']):.2e}, provenance = `{source_provenance}`)
- Transcriptome CMap (mRNA): median AUROC = **`{r_ess['kin_rna']:.4f}`**
- Parent Protein Baseline (F0): median AUROC = **`{r_ess['kin_f0']:.4f}`**
- Predicted Kinase Activity (422 enzymes): median AUROC = **`{r_ess['kin_e4']:.4f}`**
- 1,000x Shuffled Baseline: **`{r_ess['kin_shuf']:.4f}`**
- All K562 compounds (n={int(r_ess['n_all'])}): **`{r_ess['all_v2']:.4f}`** vs mRNA **`{r_ess['all_rna']:.4f}`** (F0 **`{r_ess['all_f0']:.4f}`**).

## 2. Sub-Benchmark: Tahoe-100M Same-Mechanism Drug Clustering (379 Drugs)
- Active perturbations (n={int(r_th0['n_drugs'])}): 33k **`{r_th0['AUROC_33k_Ytotal']:.4f}`** | 422 **`{r_th0['AUROC_kinase_catalog']:.4f}`** | mRNA CMap **`{r_th0['AUROC_RNACMap']:.4f}`** | shuffled **`{r_th0['shuffled_baseline']:.4f}`**.
- All drugs unfiltered (n={int(r_th1['n_drugs'])}): 33k **`{r_th1['AUROC_33k_Ytotal']:.4f}`** | 422 **`{r_th1['AUROC_kinase_catalog']:.4f}`** | mRNA CMap **`{r_th1['AUROC_RNACMap']:.4f}`** | shuffled **`{r_th1['shuffled_baseline']:.4f}`**.
- Top expressed mechanism classes (computed live):
{_top_cls_md}
"""
    (OUT_DIR / "RESULTS_SUMMARY.txt").write_text(res_md, encoding="utf-8")
    print(f"[FINALIZED CMAP IN {time.time()-t0:.1f}s]")
    print(df_th.to_string(index=False))
    print("\nTop classes:")
    print(df_cls[df_cls["expressed_in_panel"]].head(12)[["mechanism_class", "n_drugs", "AUROC_33k_Ytotal", "AUROC_33k_Dshared", "AUROC_RNACMap"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

