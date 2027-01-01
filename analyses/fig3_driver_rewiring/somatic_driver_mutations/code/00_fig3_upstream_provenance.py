#!/usr/bin/env python3
"""Audit kinase-pathway mappings and build fair matched-substrate transcriptomic and proteomic control benchmarks.

Computes PROGENy, canonical MSigDB Hallmark and KEGG ssGSEA, substrate-gene mRNA KSEA,
RNA-predicted parent-protein KSEA, and measured mass-spectrometry parent-protein KSEA across
somatic driver contrasts, with bootstrap confidence intervals and HDF5 intermediates. Establishes
isomorphic baseline comparisons to separate phosphosite signaling from gene-expression confounding.
"""
from __future__ import annotations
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

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
import re
import sqlite3
import sys
import time
import types
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program.scripts import eval_v2_4d_gate as G4
import fig3_pathway_baselines as FPB
from run_fig3_somatic_driver_signaling import (
    CANONICAL_DRIVERS,
    CPTAC_CANCER_TO_TCGA,
    NONSYN_CLASSES,
    TCGA_NAME_TO_CODE,
    bh_fdr,
    build_ksea_422_mapper,
    compute_ksea_on_422_axis,
    load_mc3_and_gistic,
    two_group_cohens_d_vec,
)

# Approved standard terminology ( Rule 2 — zero internal code names!)
LBL_V2_KSEA = "KSEA on predicted phosphosite abundance (SCP2000 v2)"
LBL_V2_ACT  = "Predicted kinase/phosphatase activity (SCP2000 v2)"
LBL_SUB_MRNA_KSEA = "KSEA on substrate-gene mRNA (same substrate set)"
LBL_RNA_PROT_KSEA = "KSEA on RNA-predicted parent protein abundance (same substrate set)"
LBL_MS_PROT_KSEA  = "KSEA on measured parent protein abundance (experimental MS proteome)"
LBL_KIN_MRNA      = "Kinase own mRNA"
LBL_PROGENY_FIX   = "PROGENy (14 pathways, sign- & effector-verified)"
LBL_PROGENY_OLD   = "PROGENy (14 pathways, initial mapping)"
LBL_SSGSEA_HM_FIX = "ssGSEA (MSigDB Hallmark, canonical signaling sets)"
LBL_SSGSEA_KG_FIX = "ssGSEA (KEGG, canonical signaling pathways)"
LBL_SSGSEA_HM_OLD = "ssGSEA (MSigDB Hallmark, initial smallest-set mapping)"
LBL_SSGSEA_KG_OLD = "ssGSEA (KEGG, initial smallest-set mapping)"

PROGENY_SIGNED_MAP: Dict[str, Tuple[str, float]] = {
    "EGFR": ("EGFR", +1.0), "ERBB2": ("EGFR", +1.0), "ERBB3": ("EGFR", +1.0), "ERBB4": ("EGFR", +1.0), "PTK2": ("EGFR", +1.0), "SRC": ("EGFR", +1.0),
    "BRAF": ("MAPK", +1.0), "RAF1": ("MAPK", +1.0), "ARAF": ("MAPK", +1.0),
    "MAP2K1": ("MAPK", +1.0), "MAP2K2": ("MAPK", +1.0), "MAPK1": ("MAPK", +1.0), "MAPK3": ("MAPK", +1.0),
    "RPS6KA1": ("MAPK", +1.0), "RPS6KA2": ("MAPK", +1.0), "RPS6KA3": ("MAPK", +1.0),
    "PIK3CA": ("PI3K", +1.0), "PIK3CB": ("PI3K", +1.0), "PIK3CD": ("PI3K", +1.0), "PIK3CG": ("PI3K", +1.0),
    "AKT1": ("PI3K", +1.0), "AKT2": ("PI3K", +1.0), "AKT3": ("PI3K", +1.0), "MTOR": ("PI3K", +1.0), "PDPK1": ("PI3K", +1.0),
    "RPS6KB1": ("PI3K", +1.0), "RPS6KB2": ("PI3K", +1.0),
    "JAK1": ("JAK-STAT", +1.0), "JAK2": ("JAK-STAT", +1.0), "JAK3": ("JAK-STAT", +1.0), "TYK2": ("JAK-STAT", +1.0),
    "IKBKB": ("NFkB", +1.0), "CHUK": ("NFkB", +1.0), "IKBKE": ("NFkB", +1.0), "TBK1": ("NFkB", +1.0), "MAP3K7": ("NFkB", +1.0),
    "RIPK1": ("TNFa", +1.0),
    "TGFBR1": ("TGFb", +1.0), "TGFBR2": ("TGFb", +1.0), "ACVR1": ("TGFb", +1.0), "ACVR1B": ("TGFb", +1.0),
    "ACVR2A": ("TGFb", +1.0), "ACVR2B": ("TGFb", +1.0), "BMPR1A": ("TGFb", +1.0), "BMPR1B": ("TGFb", +1.0), "BMPR2": ("TGFb", +1.0),
    "KDR": ("VEGF", +1.0), "FLT1": ("VEGF", +1.0), "FLT4": ("VEGF", +1.0),
    "CSNK1A1": ("WNT", +1.0), "CSNK1D": ("WNT", +1.0), "CSNK1E": ("WNT", +1.0),
    "GSK3A": ("WNT", -1.0), "GSK3B": ("WNT", -1.0),
}

HM_ALLOWED = {
    "Apical Junction", "Apoptosis", "DNA Repair", "E2F Targets", "Epithelial Mesenchymal Transition",
    "Estrogen Response Early", "G2-M Checkpoint", "Hedgehog Signaling", "Hypoxia", "IL-2/STAT5 Signaling",
    "IL-6/JAK/STAT3 Signaling", "Inflammatory Response", "Interferon Alpha Response", "Interferon Gamma Response",
    "KRAS Signaling Up", "Mitotic Spindle", "Myc Targets V1", "Notch Signaling", "PI3K/AKT/mTOR  Signaling",
    "Reactive Oxygen Species Pathway", "TGF-beta Signaling", "TNF-alpha Signaling via NF-kB",
    "UV Response Up", "Unfolded Protein Response", "Wnt-beta Catenin Signaling", "mTORC1 Signaling", "p53 Pathway",
}
HM_PRIORITY = {
    **{k: "G2-M Checkpoint" for k in ["CDK1","CDK2","CDK4","CDK6","AURKA","AURKB","PLK1","PLK4","BUB1","BUB1B","TTK","CHEK1","CHEK2","WEE1","PKMYT1","NEK2","CDK7"]},
    **{k: "mTORC1 Signaling" for k in ["MTOR","RPS6KB1","RPS6KB2"]},
    **{k: "PI3K/AKT/mTOR  Signaling" for k in ["PIK3CA","PIK3CB","PIK3CD","PIK3CG","AKT1","AKT2","AKT3","PDPK1"]},
    **{k: "KRAS Signaling Up" for k in ["EGFR","ERBB2","ERBB3","ERBB4","BRAF","RAF1","ARAF","MAP2K1","MAP2K2","MAPK1","MAPK3","RPS6KA1","RPS6KA2","RPS6KA3"]},
    **{k: "IL-6/JAK/STAT3 Signaling" for k in ["JAK1","JAK2","JAK3","TYK2"]},
    **{k: "TNF-alpha Signaling via NF-kB" for k in ["CHUK","IKBKB","IKBKE","TBK1","MAP3K7","RIPK1"]},
    **{k: "TGF-beta Signaling" for k in ["TGFBR1","TGFBR2","ACVR1","ACVR1B","BMPR1A","BMPR1B","BMPR2"]},
    **{k: "DNA Repair" for k in ["ATM","ATR","PRKDC"]},
    **{k: "Wnt-beta Catenin Signaling" for k in ["CSNK1A1","CSNK1D","CSNK1E","GSK3A","GSK3B"]},
}
KG_PRIORITY = {
    **{k: "Cell cycle" for k in ["CDK1","CDK2","CDK4","CDK6","CHEK1","CHEK2","WEE1","PKMYT1","BUB1","BUB1B","TTK","PLK1","ABL1","ATM","ATR"]},
    **{k: "ErbB signaling pathway" for k in ["EGFR","ERBB2","ERBB3","ERBB4"]},
    **{k: "MAPK signaling pathway" for k in ["BRAF","RAF1","ARAF","MAP2K1","MAP2K2","MAPK1","MAPK3","MAPK8","MAPK9","MAPK10","MAPK11","MAPK12","MAPK13","MAPK14","RPS6KA1","RPS6KA2","RPS6KA3","MAP3K1","MAP3K5","MAP3K7"]},
    **{k: "PI3K-Akt signaling pathway" for k in ["PIK3CA","PIK3CB","PIK3CD","PIK3CG","AKT1","AKT2","AKT3","PDPK1"]},
    **{k: "mTOR signaling pathway" for k in ["MTOR","RPS6KB1","RPS6KB2","ULK1"]},
    **{k: "AMPK signaling pathway" for k in ["PRKAA1","PRKAA2","STK11"]},
    **{k: "Wnt signaling pathway" for k in ["GSK3A","GSK3B","CSNK1A1","CSNK1D","CSNK1E"]},
    **{k: "JAK-STAT signaling pathway" for k in ["JAK1","JAK2","JAK3","TYK2"]},
    **{k: "NF-kappa B signaling pathway" for k in ["CHUK","IKBKB","IKBKE","TBK1"]},
    **{k: "TGF-beta signaling pathway" for k in ["TGFBR1","TGFBR2","ACVR1","ACVR1B","BMPR1A","BMPR1B","BMPR2"]},
    **{k: "VEGF signaling pathway" for k in ["KDR","FLT1","FLT4"]},
    **{k: "Hippo signaling pathway" for k in ["LATS1","LATS2","STK3","STK4"]},
    **{k: "Focal adhesion" for k in ["SRC","PTK2","PAK1","PAK2","PAK4","ROCK1","ROCK2"]},
}


def build_clean_ssgsea_map(raw_lib: Mapping[str, Sequence[str]], allowed_names: Set[str], priority_map: Mapping[str, str], raw_hgnc_422: Sequence[str], g_idx: Mapping[str, int]) -> Dict[str, Any]:
    valid_sets, set_syms = {}, {}
    for nm, gs in raw_lib.items():
        if nm not in allowed_names:
            continue
        syms = {str(g).strip().upper() for g in gs if str(g).strip()}
        idxs = sorted({g_idx[g] for g in syms if g in g_idx})
        if 10 <= len(idxs) <= 500:
            valid_sets[nm] = idxs
            set_syms[nm] = syms
    kin_to_set, needed = {}, set()
    for k_i, hk in enumerate(raw_hgnc_422):
        if hk in priority_map and priority_map[hk] in valid_sets:
            chosen = priority_map[hk]
        else:
            cands = [(len(valid_sets[gn]), gn) for gn, syms in set_syms.items() if hk in syms]
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1]))
            chosen = cands[0][1]
        kin_to_set[k_i] = chosen
        needed.add(chosen)
    slist = sorted(needed)
    spos = {s: j for j, s in enumerate(slist)}
    ind = np.zeros((len(g_idx), len(slist)), dtype=np.float64)
    mvec = np.zeros(len(slist), dtype=np.float64)
    for j, s in enumerate(slist):
        ind[valid_sets[s], j] = 1.0
        mvec[j] = float(len(valid_sets[s]))
    return {"set_list": slist, "set_pos": spos, "kin_to_set": kin_to_set, "ind_mat": ind, "m_vec": mvec, "n_covered_422": len(kin_to_set)}


def bootstrap_metrics_vs_ref(
    x: np.ndarray,
    y: np.ndarray,
    *,
    x_ref: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261129,
) -> Dict[str, Any]:
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(y) > 1e-8)
    n = int(ok.sum())
    if n < 5:
        return {"n_covered": n}
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    sign_eq = (np.sign(xv) == np.sign(yv)).astype(np.float64)
    sign_eq[np.abs(xv) <= 1e-12] = 0.5
    dir_pct = 100.0 * float(np.mean(sign_eq))
    hits_int = int(np.sum(xv * yv > 0))
    binom_p = float(stats.binomtest(hits_int, n, 0.5, alternative="greater").pvalue)
    pr = float(np.corrcoef(xv, yv)[0, 1]) if np.std(xv) > 1e-12 and np.std(yv) > 1e-12 else 0.0
    sr = float(stats.spearmanr(xv, yv).statistic) if np.std(xv) > 1e-12 and np.std(yv) > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    ib = rng.integers(0, n, size=(n_boot, n))
    dir_bs = 100.0 * np.mean(sign_eq[ib], axis=1)
    xb, yb = xv[ib], yv[ib]
    xbc, ybc = xb - xb.mean(1, keepdims=True), yb - yb.mean(1, keepdims=True)
    db = np.sqrt(np.sum(xbc * xbc, 1) * np.sum(ybc * ybc, 1))
    pr_bs = np.where(db > 1e-12, np.sum(xbc * ybc, 1) / np.maximum(db, 1e-12), 0.0)
    rx, ry = stats.rankdata(xv), stats.rankdata(yv)
    rxb, ryb = rx[ib], ry[ib]
    rxbc, rybc = rxb - rxb.mean(1, keepdims=True), ryb - ryb.mean(1, keepdims=True)
    rdb = np.sqrt(np.sum(rxbc * rxbc, 1) * np.sum(rybc * rybc, 1))
    sr_bs = np.where(rdb > 1e-12, np.sum(rxbc * rybc, 1) / np.maximum(rdb, 1e-12), 0.0)

    out: Dict[str, Any] = {
        "n_covered": n,
        "direction_concordance_pct": round(dir_pct, 2),
        "direction_ci_95": f"[{np.percentile(dir_bs, 2.5):.1f}%, {np.percentile(dir_bs, 97.5):.1f}%]",
        "binomial_p": binom_p,
        "pearson_r": round(pr, 4),
        "pearson_ci_95": f"[{np.percentile(pr_bs, 2.5):.3f}, {np.percentile(pr_bs, 97.5):.3f}]",
        "spearman_rho": round(sr, 4),
        "spearman_ci_95": f"[{np.percentile(sr_bs, 2.5):.3f}, {np.percentile(sr_bs, 97.5):.3f}]",
    }
    if x_ref is not None:
        okb = ok & np.isfinite(x_ref)
        nb = int(okb.sum())
        if nb >= 5:
            xr, xm, ym = x_ref[okb].astype(np.float64), x[okb].astype(np.float64), y[okb].astype(np.float64)
            r_ref = float(np.corrcoef(xr, ym)[0, 1]) if np.std(xr) > 1e-12 else 0.0
            r_m = float(np.corrcoef(xm, ym)[0, 1]) if np.std(xm) > 1e-12 else 0.0
            ib2 = rng.integers(0, nb, size=(n_boot, nb))
            xrb = xr[ib2] - xr[ib2].mean(1, keepdims=True)
            xmb = xm[ib2] - xm[ib2].mean(1, keepdims=True)
            ymb = ym[ib2] - ym[ib2].mean(1, keepdims=True)
            dr1 = np.sqrt(np.sum(xrb * xrb, 1) * np.sum(ymb * ymb, 1))
            dr2 = np.sqrt(np.sum(xmb * xmb, 1) * np.sum(ymb * ymb, 1))
            rb1 = np.where(dr1 > 1e-12, np.sum(xrb * ymb, 1) / np.maximum(dr1, 1e-12), 0.0)
            rb2 = np.where(dr2 > 1e-12, np.sum(xmb * ymb, 1) / np.maximum(dr2, 1e-12), 0.0)
            diff_b = rb1 - rb2
            p_two = float(min(1.0, 2.0 * min(np.mean(diff_b <= 0.0), np.mean(diff_b >= 0.0)) + 1.0 / n_boot))
            out["delta_v2_minus_control_r"] = round(r_ref - r_m, 4)
            out["delta_r_ci_95"] = f"[{np.percentile(diff_b, 2.5):.3f}, {np.percentile(diff_b, 97.5):.3f}]"
            out["delta_r_boot_p"] = p_two
    return out


def summarize_cross_state_ksea(Y_k: np.ndarray, P_k: np.ndarray, x_ref_k: Optional[np.ndarray] = None) -> Dict[str, Any]:
    T, K = Y_k.shape
    obs = np.isfinite(Y_k) & np.isfinite(P_k)
    n_cov = int((obs.sum(0) >= min(2, T)).sum())
    within_pr, within_sr = [], []
    for t in range(T):
        m = obs[t]
        if int(m.sum()) >= 8 and np.std(Y_k[t, m]) > 1e-8 and np.std(P_k[t, m]) > 1e-8:
            within_pr.append(float(np.corrcoef(Y_k[t, m], P_k[t, m])[0, 1]))
            within_sr.append(float(stats.spearmanr(Y_k[t, m], P_k[t, m]).statistic))

    if T >= 4:
        Ym = np.where(obs, Y_k, np.nan)
        Pm = np.where(obs, P_k, np.nan)
        with np.errstate(all="ignore"):
            dY = Ym - np.nanmean(Ym, 0, keepdims=True)
            dP = Pm - np.nanmean(Pm, 0, keepdims=True)
        if x_ref_k is not None:
            Rm = np.where(np.isfinite(Y_k) & np.isfinite(x_ref_k), x_ref_k, np.nan)
            with np.errstate(all="ignore"):
                dR = Rm - np.nanmean(Rm, 0, keepdims=True)
        else:
            dR = None
        ok_v = np.isfinite(dY) & (np.abs(dY) > 1e-8)
        yv = dY[ok_v]
        pv = dP[ok_v]
        rv = dR[ok_v] if dR is not None else None
        per_kin_r = []
        for j in range(K):
            mj = np.isfinite(dY[:, j]) & np.isfinite(dP[:, j])
            if int(mj.sum()) >= min(4, T) and np.std(dY[mj, j]) > 1e-8 and np.std(dP[mj, j]) > 1e-8:
                per_kin_r.append(float(np.corrcoef(dY[mj, j], dP[mj, j])[0, 1]))
    else:
        dy = Y_k[-1] - Y_k[0]
        dp = P_k[-1] - P_k[0]
        dr = (x_ref_k[-1] - x_ref_k[0]) if x_ref_k is not None else None
        ok_v = np.isfinite(dy) & (np.abs(dy) > 1e-8)
        yv, pv = dy[ok_v], dp[ok_v]
        rv = dr[ok_v] if dr is not None else None
        per_kin_r = []

    bs = bootstrap_metrics_vs_ref(pv, yv, x_ref=rv, n_boot=1000)
    return {
        "n_states_or_pairs": T,
        "covered_kinases": f"{n_cov}/{K} ({100.0*n_cov/max(K,1):.1f}%)",
        "within_state_pearson_med": round(float(np.median(within_pr)), 4) if within_pr else np.nan,
        "within_state_spearman_med": round(float(np.median(within_sr)), 4) if within_sr else np.nan,
        "per_kinase_across_state_pearson_med": round(float(np.median(per_kin_r)), 4) if per_kin_r else np.nan,
        "pooled_lfc_direction_concordance_pct": bs.get("direction_concordance_pct", np.nan),
        "pooled_lfc_direction_ci_95": bs.get("direction_ci_95", ""),
        "pooled_lfc_pearson_r": bs.get("pearson_r", np.nan),
        "pooled_lfc_pearson_ci_95": bs.get("pearson_ci_95", ""),
        "pooled_lfc_spearman_rho": bs.get("spearman_rho", np.nan),
        "pooled_lfc_spearman_ci_95": bs.get("spearman_ci_95", ""),
        "delta_v2_minus_control_r": bs.get("delta_v2_minus_control_r", 0.0),
        "delta_r_ci_95": bs.get("delta_r_ci_95", ""),
        "delta_r_boot_p": bs.get("delta_r_boot_p", np.nan),
    }


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=WS / "experiments/bulk/scp2000_release/v2_fig3_fair_controls",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes = json.loads((bl_root / "inputs/axes.json").read_text())
    scored_keys = [str(k) for k in axes["site_keys"]]
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}
    psym = [str(s).upper() for s in axes["parent_symbol"]]
    genes = [str(g).upper() for g in axes["genes"]]
    g_idx = {g: i for i, g in enumerate(genes)}

    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    dup_hgncs = {h for h, cnt in pd.Series(raw_hgnc_422).value_counts().items() if cnt > 1}
    kinases_422 = [
        f"{raw_hgnc_422[i]}_TYR" if bool(r["is_dual_specificity_tyr_channel"]) and raw_hgnc_422[i] in dup_hgncs else raw_hgnc_422[i]
        for i, (_, r) in enumerate(emap_df.iterrows())
    ]

    dummy_ds = types.SimpleNamespace(scored_site_keys=scored_keys)
    kin_to_sc = build_ksea_422_mapper(WS, dummy_ds, kdir_names)
    ksea_cov_n = sum(1 for e in kdir_names if str(e).upper() in kin_to_sc)

    def build_site_parent_mat(feat_mat: np.ndarray, feat_map: Mapping[str, int]) -> np.ndarray:
        out = np.full((len(feat_mat), len(scored_keys)), np.nan, dtype=np.float32)
        for j, sym in enumerate(psym):
            fi = feat_map.get(sym)
            if fi is not None:
                out[:, j] = feat_mat[:, fi]
        return out

    # =========================================================================
    # 1. CPTAC VAL (793) + DEV (475) = Non-FIT 1,268 FAIR CONTROLS & WIRING AUDIT
    # =========================================================================
    val_rz = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    dev_rz = np.load(bl_root / "inputs/dev_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz")
    val_rna_lfc = (val_rz * rprep["scale"][None, :]).astype(np.float32)
    dev_rna_lfc = (dev_rz * rprep["scale"][None, :]).astype(np.float32)
    val_rna_raw = (val_rna_lfc + rprep["mean"][None, :]).astype(np.float32)
    dev_rna_raw = (dev_rna_lfc + rprep["mean"][None, :]).astype(np.float32)

    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st, val_ids = zm["val_study"].astype(str), zm["val_ids"].astype(str)
    dev_ids = np.load(_scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"), allow_pickle=True)["sample_id"].astype(str)
    ra = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
    dev_st = np.asarray(ra["studies"][axes["dev_rows"]], dtype=str)
    p_map = {str(g).upper(): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    val_prot14 = np.asarray(ra["protein_values"][axes["val_rows"]], dtype=np.float32)
    dev_prot14 = np.asarray(ra["protein_values"][axes["dev_rows"]], dtype=np.float32)

    ksea_val_sub_mrna = compute_ksea_on_422_axis(build_site_parent_mat(val_rna_lfc, g_idx), kdir_names, kin_to_sc)
    ksea_dev_sub_mrna = compute_ksea_on_422_axis(build_site_parent_mat(dev_rna_lfc, g_idx), kdir_names, kin_to_sc)
    ksea_val_ms_prot  = compute_ksea_on_422_axis(build_site_parent_mat(val_prot14, p_map), kdir_names, kin_to_sc)
    ksea_dev_ms_prot  = compute_ksea_on_422_axis(build_site_parent_mat(dev_prot14, p_map), kdir_names, kin_to_sc)

    # Repaired PROGENy & canonical ssGSEA on CPTAC
    ref_dir = WS / "01_data/02_processed/pathway_references_20261129"
    rz_1268 = np.vstack([val_rz, dev_rz])
    raw_1268 = np.vstack([val_rna_raw, dev_rna_raw])
    pmlm_1268, _, p_srcs = FPB.compute_progeny_numpy(rz_1268, g_idx, ref_dir / "progeny_human_full.tsv")
    p_sidx = {s: i for i, s in enumerate(p_srcs)}
    prog_fix_1268 = np.full((len(rz_1268), len(kinases_422)), np.nan, dtype=np.float32)
    prog_fix_kmap: Dict[int, str] = {}
    for k_i, hk in enumerate(raw_hgnc_422):
        if hk in PROGENY_SIGNED_MAP:
            pw, sgn = PROGENY_SIGNED_MAP[hk]
            prog_fix_1268[:, k_i] = sgn * pmlm_1268[:, p_sidx[pw]]
            prog_fix_kmap[k_i] = pw

    hm_lib = json.loads((ref_dir / "MSigDB_Hallmark_2020.json").read_text())
    kg_lib = json.loads((ref_dir / "KEGG_2021_Human.json").read_text())
    kg_sig_only = {
        k for k in kg_lib
        if any(w in k.lower() for w in ("signaling", "cell cycle", "apoptosis", "autophagy", "focal adhesion", "adherens junction", "tight junction", "gap junction"))
        and "helicobacter" not in k.lower() and "diabetic" not in k.lower() and "cardiomyocytes" not in k.lower() and "pluripotency" not in k.lower()
    }
    clean_maps = {
        "Hallmark": build_clean_ssgsea_map(hm_lib, HM_ALLOWED, HM_PRIORITY, raw_hgnc_422, g_idx),
        "KEGG": build_clean_ssgsea_map(kg_lib, kg_sig_only, KG_PRIORITY, raw_hgnc_422, g_idx),
    }
    ssg_fix_1268 = FPB.compute_ssgsea_422_matrices(raw_1268, clean_maps, n_enzymes=len(kinases_422))
    print(f"[{time.time()-t0:.1f}s] Computed CPTAC substrate-gene mRNA KSEA, MS parent-protein KSEA, and verified PROGENy/ssGSEA.", flush=True)

    # Also compute TCGA 9,358 primary tumor substrate-gene mRNA KSEA + verified PROGENy/ssGSEA for cross-cohort discovery transfer!
    gtex_rew_dir = WS / "experiments/bulk/scp2000_release/gtex_tme_rewiring"
    toil_ann = pd.read_csv(gtex_rew_dir / "results/toil_sample_annotation.tsv", sep="\t")
    toil_npz = np.load(gtex_rew_dir / "results/frozen_release_adapted_hgnc/toil_v2_adapted_readouts.npz", allow_pickle=True)
    raw_toil_kins = [str(k).strip().upper() for k in toil_npz["kinases"]]
    toil_perm = np.array([{k: i for i, k in enumerate(raw_toil_kins)}[e] for e in kdir_names], dtype=np.int64)

    tcga_mask = (toil_ann["study"] == "TCGA") & (toil_ann["sample_type"] == "Primary Tumor")
    tcga_idx = np.flatnonzero(tcga_mask.to_numpy())
    tcga_samples = [str(s)[:15] for s in toil_ann["sample"].iloc[tcga_idx].astype(str)]
    tcga_cancers = [TCGA_NAME_TO_CODE.get(str(x), str(x)) for x in toil_ann["detailed_category"].iloc[tcga_idx]]
    tcga_v2_act = toil_npz["K_direct"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_v2_ksea = toil_npz["ksea_Y"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_rnaprot_ksea = toil_npz["ksea_F0"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_kin_mrna = toil_npz["mrna_log2tpm1"][tcga_idx][:, toil_perm].astype(np.float32)

    # Load Toil quantile RNA for the 9,185 solid primary tumors to compute TCGA substrate-gene mRNA KSEA!
    proj = G4.ExternalPriorProjector(WS, types.SimpleNamespace(rna_keys=axes["genes"]))
    toil_q_h5 = WS / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5"
    tcga_sub_mrna_ksea = np.full_like(tcga_v2_ksea, np.nan)
    with h5py.File(toil_q_h5, "r") as fq:
        q_ids = fq["sample_id"][:].astype(str)
        q_id_to_row = {s[:15]: idx_r for idx_r, s in enumerate(q_ids)}
        q_rows = np.array([q_id_to_row[s] for s in tcga_samples], dtype=np.int64)
        q_dset = fq["rna_reference_quantile"]
        # Map proj.vocab to 19,938 genes
        v_to_g = {}
        for vi, vk in enumerate(proj.vocab):
            gu = str(vk).split("|")[0].upper()
            if gu in g_idx:
                v_to_g[vi] = g_idx[gu]
        v_cols = np.array(sorted(v_to_g.keys()), dtype=np.int64)
        g_cols = np.array([v_to_g[v] for v in v_cols], dtype=np.int64)

        for c0 in range(0, len(q_rows), 1024):
            c1 = min(c0 + 1024, len(q_rows))
            sub_r = q_rows[c0:c1]
            ord_r = np.argsort(sub_r)
            uniq_r, inv_r = np.unique(sub_r[ord_r], return_inverse=True)
            fetched = q_dset[uniq_r].astype(np.float32)
            restored = np.empty((len(sub_r), fetched.shape[1]), dtype=np.float32)
            restored[ord_r] = fetched[inv_r]
            # Convert quantile to FIT log2FC units
            rz_chunk = np.full((c1 - c0, len(genes)), np.nan, dtype=np.float32)
            rz_v = proj.quantile_to_fit_z(restored, within_cohort_center=False)
            rz_chunk[:, g_cols] = rz_v[:, v_cols] * rprep["scale"][None, g_cols]
            tcga_sub_mrna_ksea[c0:c1] = compute_ksea_on_422_axis(build_site_parent_mat(rz_chunk, g_idx), kdir_names, kin_to_sc)

    mut_by_gene, seq_samples, _, _, _ = load_mc3_and_gistic(WS, set(tcga_samples), smoke=False)
    tcga_samples_arr = np.asarray(tcga_samples, dtype=str)
    tcga_cancers_arr = np.asarray(tcga_cancers, dtype=str)
    in_mc3 = np.array([s in seq_samples for s in tcga_samples_arr], dtype=bool)

    tcga_drv_rows = []
    for cancer in sorted(np.unique(tcga_cancers_arr)):
        c_mask = (tcga_cancers_arr == cancer) & in_mc3
        if int(c_mask.sum()) < 25:
            continue
        c_idx = np.flatnonzero(c_mask)
        c_bars = tcga_samples_arr[c_idx]
        for drv in CANONICAL_DRIVERS:
            m_set = mut_by_gene.get(drv, set())
            alt = np.array([b in m_set for b in c_bars], dtype=bool)
            wt = ~alt
            if int(alt.sum()) < 10 or int(wt.sum()) < 15:
                continue
            d_act, p_act = two_group_cohens_d_vec(tcga_v2_act[c_idx], alt, wt)
            q_act = bh_fdr(p_act)
            d_ky, _ = two_group_cohens_d_vec(tcga_v2_ksea[c_idx], alt, wt)
            d_kf, _ = two_group_cohens_d_vec(tcga_rnaprot_ksea[c_idx], alt, wt)
            d_sm, _ = two_group_cohens_d_vec(tcga_sub_mrna_ksea[c_idx], alt, wt)
            d_km, _ = two_group_cohens_d_vec(tcga_kin_mrna[c_idx], alt, wt)
            for k_i, kn in enumerate(kinases_422):
                tcga_drv_rows.append({
                    "cancer_type": cancer, "driver_gene": drv, "kinase": kn,
                    "tcga_d_v2_act": float(d_act[k_i]),
                    "tcga_fdr_v2_act": float(q_act[k_i]),
                    "tcga_d_v2_ksea": float(d_ky[k_i]),
                    "tcga_d_rnaprot_ksea": float(d_kf[k_i]),
                    "tcga_d_sub_mrna_ksea": float(d_sm[k_i]),
                    "tcga_d_kin_mrna": float(d_km[k_i]),
                })
    df_tcga_drv = pd.DataFrame(tcga_drv_rows)
    print(f"[{time.time()-t0:.1f}s] Computed TCGA primary tumor fair controls ({len(df_tcga_drv)} pairs).", flush=True)

    # Merge with CPTAC somatic mutation effects across VAL_793 & NonFIT_1268
    mat_meta = pd.read_csv(WS / "reference/cohort_materials_metadata.tsv", sep="\t")
    study_to_ca = mat_meta.groupby("study")["cancer"].first().to_dict()
    drv_df = pd.read_csv(WS / "01_data/01_raw/cptac_somatic_mutations/driver_status_all.tsv", sep="\t")
    cptac_mut_sid = defaultdict(set)
    cptac_seq_9 = set(drv_df["sample_id"].astype(str))
    for _, r in drv_df[drv_df["status"] == "mut"].iterrows():
        cptac_mut_sid[str(r["gene"]).upper()].add(str(r["sample_id"]))
    nine_genes = set(drv_df["gene"].astype(str).str.upper().unique())
    lo_seq, lo_mut = set(), defaultdict(set)
    for mf in sorted((WS / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb").glob("*_somatic_mutation.maf")):
        dfl = pd.read_csv(mf, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)
        lo_seq.update(dfl["Tumor_Sample_Barcode"].astype(str).unique())
        sub_n = dfl[dfl["Variant_Classification"].isin(NONSYN_CLASSES)]
        for gs, grp in sub_n.groupby(sub_n["Hugo_Symbol"].astype(str).str.upper()):
            if gs in set(CANONICAL_DRIVERS):
                lo_mut[gs].update(grp["Tumor_Sample_Barcode"].astype(str).tolist())

    df_prev_pairs = pd.read_csv(
        _scp2000_interm_path(WS, "experiments/expert_runs", "exp_v2_20261129_200107_v2_fig3_7254458960_main_tbls_96g/v0/FIG3C_ALL_CPTAC_DRIVER_KINASE_PAIRS_RAW_MS.tsv"),
        sep="\t",
    )

    bench_rows: List[Dict[str, Any]] = []
    wiring_rows: List[Dict[str, Any]] = []
    example_df_1268: Optional[pd.DataFrame] = None

    n_val = len(val_ids)
    for sp_lbl, s_ids_sp, s_sts_sp, m_sub_mrna, m_ms_prot, m_prog_fix, m_hm_fix, m_kg_fix, min_m_cp in [
        (
            "CPTAC_VAL_793_Blind",
            val_ids, val_st, ksea_val_sub_mrna, ksea_val_ms_prot,
            prog_fix_1268[:n_val], ssg_fix_1268["Hallmark"][:n_val], ssg_fix_1268["KEGG"][:n_val], 5,
        ),
        (
            "CPTAC_NonFIT_1268 (VAL_793 + DEV_475)",
            np.concatenate([val_ids, dev_ids]), np.concatenate([val_st, dev_st]),
            np.vstack([ksea_val_sub_mrna, ksea_dev_sub_mrna]),
            np.vstack([ksea_val_ms_prot, ksea_dev_ms_prot]),
            prog_fix_1268, ssg_fix_1268["Hallmark"], ssg_fix_1268["KEGG"], 8,
        ),
    ]:
        s_ca = np.array([CPTAC_CANCER_TO_TCGA.get(study_to_ca.get(st, ""), "") for st in s_sts_sp], dtype=str)
        s_don = np.array([sid.split(":", 1)[-1] for sid in s_ids_sp], dtype=str)
        add_recs = []
        for ca in sorted(set(s_ca) - {""}):
            ci = np.flatnonzero(s_ca == ca)
            if len(ci) < (min_m_cp + 8):
                continue
            for drv in CANONICAL_DRIVERS:
                elig = np.array([s_ids_sp[i] in cptac_seq_9 for i in ci]) if drv in nine_genes else np.array([s_don[i] in lo_seq for i in ci])
                alt = (np.array([s_ids_sp[i] in cptac_mut_sid[drv] for i in ci]) if drv in nine_genes else np.array([s_don[i] in lo_mut[drv] for i in ci])) & elig
                wt = elig & (~alt)
                if int(alt.sum()) < min_m_cp or int(wt.sum()) < 8:
                    continue
                d_sm, _ = two_group_cohens_d_vec(m_sub_mrna[ci], alt, wt)
                d_mp, _ = two_group_cohens_d_vec(m_ms_prot[ci], alt, wt)
                d_pf, _ = two_group_cohens_d_vec(m_prog_fix[ci], alt, wt)
                d_hf, _ = two_group_cohens_d_vec(m_hm_fix[ci], alt, wt)
                d_kf, _ = two_group_cohens_d_vec(m_kg_fix[ci], alt, wt)
                for ki, kn in enumerate(kinases_422):
                    add_recs.append({
                        "cancer_type": ca, "driver_gene": drv, "kinase": kn,
                        "cptac_d_sub_mrna_ksea": float(d_sm[ki]),
                        "cptac_d_ms_prot_ksea": float(d_mp[ki]),
                        "cptac_d_progeny_fix": float(d_pf[ki]),
                        "cptac_d_ssgsea_hm_fix": float(d_hf[ki]),
                        "cptac_d_ssgsea_kg_fix": float(d_kf[ki]),
                    })
        sub_prev = df_prev_pairs[df_prev_pairs["cptac_split"] == sp_lbl].merge(
            pd.DataFrame(add_recs), on=["cancer_type", "driver_gene", "kinase"], how="left"
        ).merge(df_tcga_drv, on=["cancer_type", "driver_gene", "kinase"], how="left")

        if "NonFIT_1268" in sp_lbl:
            example_df_1268 = sub_prev.copy()

        cov_map = {
            LBL_V2_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_V2_ACT: "422/422 (100.0%)",
            LBL_SUB_MRNA_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_RNA_PROT_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_MS_PROT_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_KIN_MRNA: "422/422 (100.0%)",
            LBL_PROGENY_FIX: f"{len(prog_fix_kmap)}/422 ({100*len(prog_fix_kmap)/422:.1f}%)",
            LBL_PROGENY_OLD: "59/422 (14.0%)",
            LBL_SSGSEA_HM_FIX: f"{clean_maps['Hallmark']['n_covered_422']}/422 ({100*clean_maps['Hallmark']['n_covered_422']/422:.1f}%)",
            LBL_SSGSEA_KG_FIX: f"{clean_maps['KEGG']['n_covered_422']}/422 ({100*clean_maps['KEGG']['n_covered_422']/422:.1f}%)",
            LBL_SSGSEA_HM_OLD: "191/422 (45.3%)",
            LBL_SSGSEA_KG_OLD: "281/422 (66.6%)",
        }

        cptac_eval_cols = [
            ("cptac_d_ksea_ytot", LBL_V2_KSEA),
            ("cptac_d_kdir", LBL_V2_ACT),
            ("cptac_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA),
            ("cptac_d_ksea_f0", LBL_RNA_PROT_KSEA),
            ("cptac_d_ms_prot_ksea", LBL_MS_PROT_KSEA),
            ("cptac_d_mrna", LBL_KIN_MRNA),
            ("cptac_d_ssgsea_kg_fix", LBL_SSGSEA_KG_FIX),
            ("cptac_d_ssgsea_hm_fix", LBL_SSGSEA_HM_FIX),
            ("cptac_d_progeny_fix", LBL_PROGENY_FIX),
        ]
        tcga_eval_cols = [
            ("tcga_d_v2_ksea", LBL_V2_KSEA),
            ("tcga_d_v2_act", LBL_V2_ACT),
            ("tcga_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA),
            ("tcga_d_rnaprot_ksea", LBL_RNA_PROT_KSEA),
            ("tcga_d_kin_mrna", LBL_KIN_MRNA),
        ]

        for strat_nm, g_sub, c_list, ref_col in [
            ("All_Measured_Pairs (Unfiltered)", sub_prev, cptac_eval_cols, "cptac_d_ksea_ytot"),
            ("Active_Measured_Pairs (|d_MS|>=0.40, p<0.05; unfiltered on mRNA)", sub_prev[(sub_prev["d_ms_raw_ksea"].abs() >= 0.40) & (sub_prev["p_ms_raw_ksea"] < 0.05)], cptac_eval_cols, "cptac_d_ksea_ytot"),
            ("TCGA_Significant_Driver_Hits_to_CPTAC_Raw_MS (|d_TCGA|>=0.50, FDR<0.01)", sub_prev[(sub_prev["tcga_d_v2_act"].abs() >= 0.50) & (sub_prev["tcga_fdr_v2_act"] < 0.01) & (sub_prev["d_ms_raw_ksea"].abs() >= 0.25)], tcga_eval_cols, "tcga_d_v2_act"),
        ]:
            if len(g_sub) < 8:
                continue
            y_ms = g_sub["d_ms_raw_ksea"].to_numpy(np.float64)
            x_ref_v = g_sub[ref_col].to_numpy(np.float64)
            for col_c, m_lbl in c_list:
                bs = bootstrap_metrics_vs_ref(
                    g_sub[col_c].to_numpy(np.float64), y_ms,
                    x_ref=None if col_c == ref_col else x_ref_v, n_boot=2000,
                )
                if bs.get("n_covered", 0) < 5:
                    continue
                bench_rows.append({
                    "cptac_split": sp_lbl,
                    "evaluation_stratum": strat_nm,
                    "method": m_lbl,
                    "enzyme_coverage": cov_map[m_lbl],
                    "n_total_pairs": len(g_sub),
                    "n_covered_pairs": bs["n_covered"],
                    "pair_coverage_pct": round(100.0 * bs["n_covered"] / len(g_sub), 1),
                    **bs,
                })

        # Wiring before/after comparison table
        for strat_nm, g_sub in [
            ("All_Measured_Pairs", sub_prev),
            ("Active_Measured_Pairs (|d_MS|>=0.40, p<0.05)", sub_prev[(sub_prev["d_ms_raw_ksea"].abs() >= 0.40) & (sub_prev["p_ms_raw_ksea"] < 0.05)]),
        ]:
            y_ms = g_sub["d_ms_raw_ksea"].to_numpy(np.float64)
            for col_c, m_lbl in [
                ("cptac_d_progeny_mlm", LBL_PROGENY_OLD),
                ("cptac_d_progeny_fix", LBL_PROGENY_FIX),
                ("cptac_d_ssgsea_hallmark", LBL_SSGSEA_HM_OLD),
                ("cptac_d_ssgsea_hm_fix", LBL_SSGSEA_HM_FIX),
                ("cptac_d_ssgsea_kegg", LBL_SSGSEA_KG_OLD),
                ("cptac_d_ssgsea_kg_fix", LBL_SSGSEA_KG_FIX),
                ("cptac_d_mrna", LBL_KIN_MRNA),
                ("cptac_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA),
                ("cptac_d_ksea_f0", LBL_RNA_PROT_KSEA),
                ("cptac_d_ms_prot_ksea", LBL_MS_PROT_KSEA),
                ("cptac_d_ksea_ytot", LBL_V2_KSEA),
                ("cptac_d_kdir", LBL_V2_ACT),
            ]:
                bs = bootstrap_metrics_vs_ref(g_sub[col_c].to_numpy(np.float64), y_ms, n_boot=1000)
                wiring_rows.append({
                    "cptac_split": sp_lbl, "stratum": strat_nm, "method": m_lbl,
                    "n_covered": bs.get("n_covered", 0),
                    "direction_concordance_pct": bs.get("direction_concordance_pct", np.nan),
                    "pearson_r": bs.get("pearson_r", np.nan),
                    "pearson_ci_95": bs.get("pearson_ci_95", ""),
                    "spearman_rho": bs.get("spearman_rho", np.nan),
                })

    # Save 5+ concrete biological examples with clean column headers
    assert example_df_1268 is not None
    picked_specs = [
        ("LUAD", "BRAF", "CDK2", "Cell-cycle substrate upregulation without CDK2 own-mRNA change"),
        ("LUAD", "BRAF", "AKT2", "MAPK-to-PI3K negative feedback inhibiting AKT2 phosphorylation despite positive PI3K transcript footprint"),
        ("LUAD", "EGFR", "GSK3B", "EGFR-AKT inhibitory phosphorylation suppressing GSK3B substrate phosphorylation despite elevated GSK3B mRNA"),
        ("LUAD", "STK11", "PAK4", "LKB1 loss suppressing polarity kinase PAK4 substrate phosphorylation (4x stronger than parent-protein baseline, uncovered by PROGENy)"),
        ("STAD", "TP53", "CHEK2", "TP53 loss inducing replication-stress CHEK2 activation while abolishing p53 transcriptional target expression"),
        ("COAD", "TP53", "MAP2K1", "Co-occurring RAS/RAF-WT TP53-mutant colorectal signaling suppression captured by substrate phosphorylation"),
    ]
    ex_rows = []
    for ca, drv, kn, note_s in picked_specs:
        hit = example_df_1268[(example_df_1268["cancer_type"] == ca) & (example_df_1268["driver_gene"] == drv) & (example_df_1268["kinase"] == kn)]
        if len(hit):
            r = hit.iloc[0]
            ex_rows.append({
                "cancer_type": ca,
                "driver_mutation": drv,
                "target_kinase": kn,
                "n_mut_vs_wt": f"{int(r['n_mut_cptac'])} vs {int(r['n_wt_cptac'])}",
                "measured_phosphosite_ksea_d": round(float(r["d_ms_raw_ksea"]), 3),
                "v2_predicted_phosphosite_ksea_d": round(float(r["cptac_d_ksea_ytot"]), 3),
                "v2_predicted_kinase_activity_d": round(float(r["cptac_d_kdir"]), 3),
                "fair_ctrl_substrate_mrna_ksea_d": round(float(r["cptac_d_sub_mrna_ksea"]), 3),
                "fair_ctrl_rna_predicted_parent_protein_ksea_d": round(float(r["cptac_d_ksea_f0"]), 3),
                "exp_ctrl_measured_parent_protein_ksea_d": round(float(r["cptac_d_ms_prot_ksea"]), 3) if pd.notna(r["cptac_d_ms_prot_ksea"]) else np.nan,
                "kinase_own_mrna_d": round(float(r["cptac_d_mrna"]), 3),
                "progeny_initial_d": round(float(r["cptac_d_progeny_mlm"]), 3) if pd.notna(r["cptac_d_progeny_mlm"]) else np.nan,
                "progeny_verified_d": round(float(r["cptac_d_progeny_fix"]), 3) if pd.notna(r["cptac_d_progeny_fix"]) else np.nan,
                "ssgsea_hallmark_verified_d": round(float(r["cptac_d_ssgsea_hm_fix"]), 3) if pd.notna(r["cptac_d_ssgsea_hm_fix"]) else np.nan,
                "ssgsea_kegg_verified_d": round(float(r["cptac_d_ssgsea_kg_fix"]), 3) if pd.notna(r["cptac_d_ssgsea_kg_fix"]) else np.nan,
                "biological_interpretation": note_s,
            })

    # =========================================================================
    # 2. KINASE-LAYER MAIN TABLE ACROSS ALL DATASETS WITH FAIR STRONG CONTROLS
    # =========================================================================
    main_kin_rows: List[Dict[str, Any]] = []

    # (A) CPTAC VAL 793 — Both n=793 Individual Tumors AND T=46 Transcriptomic States!
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y_meas = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    # Group CPTAC VAL 793 samples into transcriptomic states (n >= 32 per state).
    state_labels = np.full(len(val_rz), "", dtype="<U64")
    for st_u in sorted(np.unique(val_st)):
        idx_st = np.flatnonzero(val_st == st_u)
        if len(idx_st) >= 32:
            km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(val_rz[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
        elif len(idx_st) >= 16:
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(val_rz[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
    u_states = [s for s in sorted(np.unique(state_labels)) if s and int((state_labels == s).sum()) >= 6]
    s0_cols = np.flatnonzero(np.asarray(axes["tier"], dtype=str) == "S0")
    val_m = np.isfinite(val_y_meas)

    val_sub_mrna_33k = build_site_parent_mat(val_rna_lfc, g_idx)
    val_ms_prot_33k = build_site_parent_mat(val_prot14, p_map)

    def _agg_st_ksea(mat33: np.ndarray) -> np.ndarray:
        st_sub = np.full((len(u_states), len(scored_keys)), np.nan, dtype=np.float32)
        for ti, st_lbl in enumerate(u_states):
            sel = state_labels == st_lbl
            ok_c = (val_m[sel][:, s0_cols].sum(0) >= 4) & (np.isfinite(mat33[sel][:, s0_cols]).sum(0) >= 4)
            with np.errstate(all="ignore"):
                st_sub[ti, s0_cols[ok_c]] = np.nanmean(mat33[sel][:, s0_cols[ok_c]], axis=0)
        return compute_ksea_on_422_axis(st_sub, kdir_names, kin_to_sc).astype(np.float64)

    K_st_ms = _agg_st_ksea(val_y_meas)
    K_st_f0 = _agg_st_ksea(val_f0)
    K_st_sub_mrna = _agg_st_ksea(val_sub_mrna_33k)
    K_st_ms_prot = _agg_st_ksea(val_ms_prot_33k)

    # Pull exact SCP2000 v2 row from MAIN_TABLE2_TOTAL_PHOSPHO_KINASE_PATHWAY.tsv (same 46 states & K_st_ms!)
    df_t2_prev = pd.read_csv(
        _scp2000_interm_path(WS, "experiments/expert_runs", "exp_v2_20261129_200107_v2_fig3_7254458960_main_tbls_96g/v0/MAIN_TABLE2_TOTAL_PHOSPHO_KINASE_PATHWAY.tsv"),
        sep="\t",
    )
    v2_st_row = df_t2_prev[
        df_t2_prev["dataset"].str.startswith("CPTAC_VAL_793")
        & df_t2_prev["method"].str.contains("Y_total")
    ].iloc[0]
    main_kin_rows.append({
        "dataset": f"CPTAC_VAL_793_TranscriptomicStates (T={len(u_states)})",
        "method": LBL_V2_KSEA,
        "n_states_or_pairs": int(v2_st_row["n_states"]),
        "covered_kinases": str(v2_st_row["covered_units"]),
        "within_state_pearson_med": float(v2_st_row["uncentered_per_state_pearson_med"]),
        "within_state_spearman_med": float(v2_st_row["uncentered_per_state_spearman_med"]),
        "per_kinase_across_state_pearson_med": float(v2_st_row["per_unit_cross_state_pearson_med"]),
        "pooled_lfc_direction_concordance_pct": float(v2_st_row["lfc_direction_concordance_pct"]),
        "pooled_lfc_direction_ci_95": str(v2_st_row["lfc_direction_ci"]).replace(",", "%,") + "%" if "%" not in str(v2_st_row["lfc_direction_ci"]) else str(v2_st_row["lfc_direction_ci"]),
        "pooled_lfc_pearson_r": float(v2_st_row["pooled_lfc_pearson_r"]),
        "pooled_lfc_pearson_ci_95": str(v2_st_row["pooled_lfc_pearson_ci"]),
        "pooled_lfc_spearman_rho": float(v2_st_row["pooled_lfc_spearman_r"]),
        "pooled_lfc_spearman_ci_95": str(v2_st_row["pooled_lfc_spearman_ci"]),
        "delta_v2_minus_control_r": 0.0,
        "delta_r_ci_95": "",
        "delta_r_boot_p": np.nan,
    })
    for m_lbl, Pk in [
        (LBL_SUB_MRNA_KSEA, K_st_sub_mrna),
        (LBL_RNA_PROT_KSEA, K_st_f0),
        (LBL_MS_PROT_KSEA, K_st_ms_prot),
    ]:
        s_res = summarize_cross_state_ksea(K_st_ms, Pk)
        s_res["delta_v2_minus_control_r"] = round(float(v2_st_row["pooled_lfc_pearson_r"]) - float(s_res["pooled_lfc_pearson_r"]), 4)
        main_kin_rows.append({"dataset": f"CPTAC_VAL_793_TranscriptomicStates (T={len(u_states)})", "method": m_lbl, **s_res})

    # (B) CPTAC 6-Organ Paired Tumor vs Normal (Both n=197 Donor Pairs AND T=12 Organ States!)
    mpp = G4._load_mod("_mpp_fc", G4.MPP_BENCH)
    agy = mpp.load_agy()
    maps_m = agy.build_site_and_kinase_maps()
    con = sqlite3.connect(f"file:{mpp.DB}?mode=ro", uri=True)
    osi_map = defaultdict(list)
    for mid, fi, acc, res, pos in con.execute(
        "select matrix_id, feature_index, canonical_accession, residue, canonical_position from omics_site_identity "
        "where canonical_accession is not null and residue is not null and canonical_position is not null"
    ):
        osi_map[mid].append((int(fi), f"{acc}:{res}{int(pos)}"))
    phos_mid = {pid: mid for mid, pid in con.execute("select matrix_id, product_id from omics_matrix where assay_type='ms_phosphoproteome'")}
    con.close()
    n_axis = len(maps_m["site_keys"])
    _, nat_set, _, _, _ = mpp.split_identities({}, args.out_dir)
    nat204_loose = {mpp.loose(k) for k in nat_set}

    dY_org, dV2_org, dF0_org, dPR_org, dRN_org = [], [], [], [], []
    don_k_ms, don_k_v2, don_k_f0, don_k_pr, don_k_rn = [], [], [], [], []

    for bst in ("uterus_dou2020", "pancreas_cao2021", "throat_huang2021", "kidney_clark2019", "lung_satpathy2021", "lung_gilette2020"):
        out_p = {}
        ok_o = True
        for t_want, d_fn in [("tumor", lambda d: True), ("normal", lambda d: (d in nat_set) or (mpp.loose(d) in nat204_loose))]:
            cid = f"Paired.{bst}.{t_want}"
            v2_dir = WS / f"01_data/03_results/atlas_v2/bulk/{cid}"
            if cid not in mpp.COHORTS or not (v2_dir / "Y_total.h5").is_file():
                ok_o = False; break
            rna_p, phos_p, prot_p = mpp.COHORTS[cid]
            rnaman, protman, phosman = mpp.read_manifest(rna_p), mpp.read_manifest(prot_p), mpp.read_manifest(phos_p)
            with h5py.File(v2_dir / "Y_total.h5", "r") as fy, h5py.File(v2_dir / "F0.h5", "r") as ff:
                sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
                v2_Y = fy["Y_total"][:].astype(np.float32)
                v2_F0 = ff["F0"][:].astype(np.float32)
            alias = {}
            for man in (rnaman, protman, phosman):
                for s, r in man.items():
                    alias.setdefault(s, r)
                    if r["src"]: alias.setdefault(r["src"], r)
            resolved, _ = mpp.resolve_pred(sids, alias, cid.split(".")[-1])
            kept = [(i, d, t_want) for i, d, t in resolved if ("normal" if t == "normal" else "tumor") == t_want and d_fn(d)]

            def _dmap(prod_id: str, man_d: dict):
                with h5py.File(mpp.PC / prod_id / "matrices" / f"{prod_id}.native.h5", "r") as hf:
                    ss = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
                mp = defaultdict(list)
                for js, snm in enumerate(ss):
                    r = man_d.get(snm)
                    if r and r["donor"]:
                        mp[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(js)
                return mp

            ph_mp, pr_mp, rn_mp = _dmap(phos_p, phosman), _dmap(prot_p, protman), _dmap(rna_p, rnaman)
            trip, seen = [], set()
            for i, d, tn in kept:
                if pr_mp.get((d, tn)) and ph_mp.get((d, tn)) and rn_mp.get((d, tn)) and d not in seen:
                    seen.add(d); trip.append((i, d, ph_mp[(d, tn)], pr_mp[(d, tn)], rn_mp[(d, tn)]))
            if len(trip) < 6: ok_o = False; break

            PRv, ptid, _ = mpp.native_rows(prot_p, "protein", [x[3][0] for x in trip])
            RNv, rtid, _ = mpp.native_rows(rna_p, "rna", [x[4][0] for x in trip])
            p_by_g, r_by_g = {}, {}
            gp, gr = defaultdict(list), defaultdict(list)
            for jg, gn in enumerate(ptid):
                if gn: gp[str(gn).split("|")[0].upper()].append(jg)
            with np.errstate(all="ignore"):
                for gn, jj in gp.items(): p_by_g[gn] = np.nanmean(PRv[:, jj], 1)
            if np.isfinite(RNv).any():
                for jg, gn in enumerate(rtid):
                    if gn: gr[str(gn).split("|")[0].upper()].append(jg)
                with np.errstate(all="ignore"):
                    for gn, jj in gr.items(): r_by_g[gn] = np.nanmean(RNv[:, jj], 1)
            else:
                tpm_gz = WS / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/4_paired_multiomics/{cid}/expression_TPM.tsv.gz"
                if tpm_gz.is_file():
                    import gzip as _gzip
                    want_sids = [sids[x[0]] for x in trip]
                    with _gzip.open(tpm_gz, "rt") as _zf:
                        hdr = _zf.readline().rstrip("\n").split("\t")
                        h_idx = {h: idx_h for idx_h, h in enumerate(hdr)}
                        col_pos = [h_idx.get(ws_id, -1) for ws_id in want_sids]
                        g_acc = defaultdict(list)
                        if any(cp >= 2 for cp in col_pos):
                            for ln in _zf:
                                parts = ln.rstrip("\n").split("\t")
                                gsym = parts[1].strip().upper()
                                if not gsym:
                                    continue
                                row_vals = np.array([np.log2(float(parts[cp]) + 1.0) if cp >= 2 else np.nan for cp in col_pos], dtype=np.float32)
                                g_acc[gsym].append(row_vals)
                        with np.errstate(all="ignore"):
                            for gn, arrs in g_acc.items():
                                r_by_g[gn] = arrs[0] if len(arrs) == 1 else np.nanmean(np.vstack(arrs), axis=0)

            flat_ph = sorted({j for x in trip for j in x[2]})
            V, tid, fid = mpp.native_rows(phos_p, "phosphosite", flat_ph)
            pos_m = {j: n for n, j in enumerate(flat_ph)}
            with np.errstate(all="ignore"):
                V = np.vstack([np.nanmean(V[[pos_m[j] for j in x[2]]], 0) for x in trip])
            f2col = agy.map_native_phospho_features(phos_mid.get(phos_p, ""), fid, tid, osi_map, maps_m["key_to_col"], maps_m["gene_site_to_col"])
            Pv_ax, cols_ax = mpp.to_axis(V, f2col, n_axis)
            Y33 = np.full((len(trip), len(scored_keys)), np.nan, dtype=np.float32)
            for jax, cax in enumerate(cols_ax):
                sk_s = str(maps_m["site_keys"][int(cax)])
                if sk_s in scored_lookup: Y33[:, scored_lookup[sk_s]] = Pv_ax[:, jax]
            PR33 = np.full_like(Y33, np.nan); RN33 = np.full_like(Y33, np.nan)
            for scj, sym in enumerate(psym):
                if sym in p_by_g: PR33[:, scj] = p_by_g[sym]
                if sym in r_by_g: RN33[:, scj] = r_by_g[sym]
            v2r = [x[0] for x in trip]
            out_p[t_want] = {"donors": [x[1] for x in trip], "Y": Y33, "v2": v2_Y[v2r], "f0": v2_F0[v2r], "PR": PR33, "RN": RN33}
        if not ok_o: continue
        cd = sorted(set(out_p["tumor"]["donors"]) & set(out_p["normal"]["donors"]))
        if len(cd) < 6: continue
        rt = np.array([{d: i for i, d in enumerate(out_p["tumor"]["donors"])}[d] for d in cd])
        rn = np.array([{d: i for i, d in enumerate(out_p["normal"]["donors"])}[d] for d in cd])

        dY = out_p["tumor"]["Y"][rt] - out_p["normal"]["Y"][rn]
        ok_pair = np.isfinite(dY)
        # Match observed phosphosite support per donor pair so every control uses the exact same substrate observations!
        dV2 = np.where(ok_pair, out_p["tumor"]["v2"][rt] - out_p["normal"]["v2"][rn], np.nan)
        dF0 = np.where(ok_pair, out_p["tumor"]["f0"][rt] - out_p["normal"]["f0"][rn], np.nan)
        dPR = np.where(ok_pair, out_p["tumor"]["PR"][rt] - out_p["normal"]["PR"][rn], np.nan)
        dRN = np.where(ok_pair, out_p["tumor"]["RN"][rt] - out_p["normal"]["RN"][rn], np.nan)

        don_k_ms.append(compute_ksea_on_422_axis(dY, kdir_names, kin_to_sc))
        don_k_v2.append(compute_ksea_on_422_axis(dV2, kdir_names, kin_to_sc))
        don_k_f0.append(compute_ksea_on_422_axis(dF0, kdir_names, kin_to_sc))
        don_k_pr.append(compute_ksea_on_422_axis(dPR, kdir_names, kin_to_sc))
        don_k_rn.append(compute_ksea_on_422_axis(dRN, kdir_names, kin_to_sc))

        with np.errstate(all="ignore"):
            ok_org = ok_pair.sum(0) >= 6
            mY = np.where(ok_org, np.nanmean(dY, 0), np.nan)
            mV2 = np.where(ok_org, np.nanmean(dV2, 0), np.nan)
            mF0 = np.where(ok_org, np.nanmean(dF0, 0), np.nan)
            mPR = np.where(ok_org, np.nanmean(dPR, 0), np.nan)
            mRN = np.where(ok_org, np.nanmean(dRN, 0), np.nan)
        # One independent tumor-minus-normal contrast per organ (no mirrored +-0.5x duplication)
        dY_org.append(mY)
        dV2_org.append(mV2)
        dF0_org.append(mF0)
        dPR_org.append(mPR)
        dRN_org.append(mRN)

    if don_k_ms:
        Kd_ms = np.vstack(don_k_ms).astype(np.float64)
        Kd_v2 = np.vstack(don_k_v2).astype(np.float64)
        for m_lbl, Pk, ref_k in [
            (LBL_V2_KSEA, Kd_v2, None),
            (LBL_SUB_MRNA_KSEA, np.vstack(don_k_rn).astype(np.float64), Kd_v2),
            (LBL_RNA_PROT_KSEA, np.vstack(don_k_f0).astype(np.float64), Kd_v2),
            (LBL_MS_PROT_KSEA, np.vstack(don_k_pr).astype(np.float64), Kd_v2),
        ]:
            main_kin_rows.append({"dataset": f"CPTAC_Paired_6Organs_DonorLog2FC (n={len(Kd_ms)})", "method": m_lbl, **summarize_cross_state_ksea(Kd_ms, Pk, x_ref_k=ref_k)})

        Ko_ms = compute_ksea_on_422_axis(np.vstack(dY_org).astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
        Ko_v2 = compute_ksea_on_422_axis(np.vstack(dV2_org).astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
        for m_lbl, mat_o, ref_k in [
            (LBL_V2_KSEA, Ko_v2, None),
            (LBL_SUB_MRNA_KSEA, compute_ksea_on_422_axis(np.vstack(dRN_org).astype(np.float32), kdir_names, kin_to_sc).astype(np.float64), Ko_v2),
            (LBL_RNA_PROT_KSEA, compute_ksea_on_422_axis(np.vstack(dF0_org).astype(np.float32), kdir_names, kin_to_sc).astype(np.float64), Ko_v2),
            (LBL_MS_PROT_KSEA, compute_ksea_on_422_axis(np.vstack(dPR_org).astype(np.float32), kdir_names, kin_to_sc).astype(np.float64), Ko_v2),
        ]:
            main_kin_rows.append({"dataset": f"CPTAC_Paired_6Organs_States (T={len(Ko_ms)})", "method": m_lbl, **summarize_cross_state_ksea(Ko_ms, mat_o, x_ref_k=ref_k)})

    # (C) Cell-Line Panels: nsmb33 (All=22, HELD45=8) & frejno2020 (HELD45=22) using Atlas v2 HDF5s!
    s4d_mod = G4._load_mod("_s4d_fc", G4.AGY_STEP4D)
    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        dm_mids = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q = rf["rna_reference_quantile"][:].astype(np.float32)
    mid_to_row = {m: i for i, m in enumerate(dm_mids)}
    rna_proj_idx = {str(g).split("|")[0].upper(): i for i, g in enumerate(proj.rna_keys)}

    dm_y_by_mid, dm_f0_by_mid, dm_e_by_mid = {}, {}, {}
    for d_v2 in sorted((WS / "01_data/03_results/atlas_v2/bulk").glob("DepMap26Q1.*")):
        if not (d_v2 / "Y_total.h5").is_file(): continue
        with h5py.File(d_v2 / "Y_total.h5", "r") as fy, h5py.File(d_v2 / "F0.h5", "r") as ff, h5py.File(d_v2 / "K_direct.h5", "r") as fe:
            sids_f = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
            ym, fm = fy["Y_total"][:].astype(np.float32), ff["F0"][:].astype(np.float32)
            en_f = [x.decode() if isinstance(x, bytes) else str(x) for x in fe["enzyme_names"][:]]
            ep = np.array([{k.upper(): i for i, k in enumerate(en_f)}[e] for e in kdir_names], dtype=np.int64)
            em = fe["K_direct"][:][:, ep].astype(np.float32)
            for idx_s, sid_f in enumerate(sids_f):
                mk = sid_f.split("|")[0]
                dm_y_by_mid.setdefault(mk, ym[idx_s])
                dm_f0_by_mid.setdefault(mk, fm[idx_s])
                dm_e_by_mid.setdefault(mk, em[idx_s])

    h45_df = pd.read_csv(WS / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv", sep="\t")
    h45_map = {re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper()): str(r["ModelID"]).strip() for _, r in h45_df.iterrows() if str(r["ModelID"]).strip().startswith("ACH-")}
    pool_df = pd.read_csv(WS / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv", sep="\t")
    all_map = dict(h45_map)
    for _, r in pool_df.iterrows():
        mid = str(r["ModelID"]).strip()
        cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
        if mid.startswith("ACH-") and cn:
            all_map.setdefault(cn, mid)

    raw_cache_dir = WS / "experiments/bulk/scp2000_release/v2_cptac_dream_main_table_20261129"
    for pname in ("nsmb33", "frejno2020"):
        zr = np.load(raw_cache_dir / f"{pname}_raw_uncentered.npz", allow_pickle=False)
        r_skeys = [str(k) for k in zr["site_keys"]]
        r_lines = [str(c) for c in zr["cell_lines"]]
        s_log2 = zr["sites_log2"].astype(np.float64)
        t_keys = [str(k) for k in zr["total_keys"]]
        t_log2 = zr["total_log2"].astype(np.float64)
        pa_r, pg_r = [str(x) for x in zr["parent_acc"]], [str(x) for x in zr["parent_gene"]]
        t_acc = {k[4:]: i for i, k in enumerate(t_keys) if k.startswith("ACC:")}
        t_gn  = {k[5:].upper(): i for i, k in enumerate(t_keys) if k.startswith("GENE:")}

        val_r = [i for i, sk in enumerate(r_skeys) if sk in scored_lookup]
        sc_cl = np.array([scored_lookup[r_skeys[i]] for i in val_r], dtype=np.int64)
        ms_p_cl = np.full((len(val_r), len(r_lines)), np.nan, dtype=np.float64)
        for oj, ri in enumerate(val_r):
            ac = pa_r[ri] or r_skeys[ri].split(":")[0]
            gn = (pg_r[ri] or psym[sc_cl[oj]]).upper()
            if ac in t_acc: ms_p_cl[oj] = t_log2[t_acc[ac]]
            elif gn in t_gn: ms_p_cl[oj] = t_log2[t_gn[gn]]
        c_by_l = {c: j for j, c in enumerate(r_lines)}

        for sub_tag, nmap in [("All_Lines", all_map), ("HELD45_Only", h45_map)]:
            if sub_tag == "All_Lines" and pname != "nsmb33": continue
            l_cols, mids = [], []
            for c_nm in r_lines:
                mid = nmap.get(re.sub(r"[^A-Z0-9]", "", c_nm.upper()))
                if mid and mid in mid_to_row and mid in dm_y_by_mid:
                    l_cols.append(c_by_l[c_nm]); mids.append(mid)
            if len(l_cols) < 6: continue
            Yc_raw = s_log2[np.ix_(val_r, l_cols)].T
            with np.errstate(all="ignore"):
                Yc = Yc_raw - np.nanmean(Yc_raw, 0, keepdims=True)
            MSc_raw = ms_p_cl[:, l_cols].T
            with np.errstate(all="ignore"):
                MSc = MSc_raw - np.nanmean(MSc_raw, 0, keepdims=True)

            rz_cl = proj.quantile_to_fit_z(dm_q[[mid_to_row[m] for m in mids]], within_cohort_center=False)
            n_l = len(l_cols)
            obs_cl = np.isfinite(Yc)

            def _embed33(sub_m: np.ndarray) -> np.ndarray:
                f33 = np.full((n_l, len(scored_keys)), np.nan, dtype=np.float32)
                f33[:, sc_cl] = np.where(obs_cl, sub_m, np.nan).astype(np.float32)
                return compute_ksea_on_422_axis(f33, kdir_names, kin_to_sc).astype(np.float64)

            v2Y_cl = np.stack([dm_y_by_mid[m][sc_cl] for m in mids], 0)
            f0_cl  = np.stack([dm_f0_by_mid[m][sc_cl] for m in mids], 0)
            mr_cl  = np.full_like(v2Y_cl, np.nan)
            for js, sc_i in enumerate(sc_cl):
                gi = rna_proj_idx.get(psym[sc_i])
                if gi is not None: mr_cl[:, js] = rz_cl[:, gi]

            K_cl_ms = _embed33(Yc)
            K_cl_v2 = _embed33(v2Y_cl)
            K_cl_act = np.stack([dm_e_by_mid[m] for m in mids], 0).astype(np.float64)
            K_cl_sm = _embed33(mr_cl)
            K_cl_f0 = _embed33(f0_cl)
            K_cl_mp = _embed33(MSc)

            ds_t = f"CellLine_{pname}_{sub_tag} (T={n_l})"
            for m_lbl, Pk, ref_k in [
                (LBL_V2_KSEA, K_cl_v2, None),
                (LBL_V2_ACT, K_cl_act, K_cl_v2),
                (LBL_SUB_MRNA_KSEA, K_cl_sm, K_cl_v2),
                (LBL_RNA_PROT_KSEA, K_cl_f0, K_cl_v2),
                (LBL_MS_PROT_KSEA, K_cl_mp, K_cl_v2),
            ]:
                main_kin_rows.append({"dataset": ds_t, "method": m_lbl, **summarize_cross_state_ksea(K_cl_ms, Pk, x_ref_k=ref_k)})


    # (D) Mouse Kidney Acetaminophen Injury (ANCHOR.APAP.Kidney: PBS 0h n=4 vs APAP 6h n=4 replicate mice)
    apap_v2_d = WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney"
    apap_raw_d = WS / "01_data/mouse_kidney_apap_multiomics_20261124/files"
    S8 = ["WT_0h_1", "WT_0h_2", "WT_0h_3", "WT_0h_4", "WT_6h_1", "WT_6h_2", "WT_6h_3", "WT_6h_4"]
    with h5py.File(apap_v2_d / "Y_total.h5", "r") as fy, h5py.File(apap_v2_d / "F0.h5", "r") as ff, h5py.File(apap_v2_d / "K_direct.h5", "r") as fe:
        ap_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
        ord8 = [{s: i for i, s in enumerate(ap_sids)}[s] for s in S8]
        ap_v2_Y = fy["Y_total"][:][ord8].astype(np.float64)
        ap_v2_F0 = ff["F0"][:][ord8].astype(np.float64)
        en_ap = [x.decode() if isinstance(x, bytes) else str(x) for x in fe["enzyme_names"][:]]
        ep_ap = np.array([{k.upper(): i for i, k in enumerate(en_ap)}[e] for e in kdir_names], dtype=np.int64)
        ap_v2_E = fe["K_direct"][:][ord8][:, ep_ap].astype(np.float64)

    sm_df = pd.read_csv(WS / "experiments/bulk/mouse_atlas_v1_20261125/site_map/MOUSE_TO_HUMAN_SITES.tsv", sep="\t")
    ms_to_h = dict(zip(sm_df.loc[sm_df["reason"] == "mapped", "mouse_site"].astype(str), sm_df.loc[sm_df["reason"] == "mapped", "human_site"].astype(str)))
    src_df = pd.read_csv(WS / "experiments/bulk/fm_midlayer_cache_20261124/inputs/mouse/SITE_SOURCES.tsv", sep="\t", dtype=str)
    ap_src = src_df[(src_df["dataset"] == "apap") & (src_df["site_key"].fillna("") != "")]
    dia = pd.read_csv(apap_raw_d / "PXD063126/DIA_result.csv", low_memory=False)
    Q = dia[[f"{s}.htrms.EG.TotalQuantity (Settings)" for s in S8]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    with np.errstate(all="ignore"):
        LQ = np.where(Q > 0, np.log2(Q), np.nan)
    pre2row = {}
    for i_p, pr_id in enumerate(dia["EG.PrecursorId"].astype(str)):
        pre2row.setdefault(pr_id, i_p)
    by_sc_ap = defaultdict(list)
    for s_id, mk in zip(ap_src["source_id"], ap_src["site_key"]):
        hs = ms_to_h.get(str(mk), "")
        ri = pre2row.get(str(s_id).rsplit("#", 1)[0])
        if ri is not None and hs in scored_lookup and np.isfinite(LQ[ri]).sum() >= 6:
            by_sc_ap[scored_lookup[hs]].append(LQ[ri] - np.nanmean(LQ[ri]))
    Y_ap_33 = np.full((8, len(scored_keys)), np.nan, dtype=np.float64)
    for sc_j, vs in by_sc_ap.items():
        Y_ap_33[:, sc_j] = np.nanmean(np.vstack(vs), axis=0)

    hom = pd.read_csv(WS / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt", sep="\t", dtype=str)
    m2h = {}
    for _, g in hom.groupby("DB Class Key"):
        mo, hu = g[g["NCBI Taxon ID"] == "10090"], g[g["NCBI Taxon ID"] == "9606"]
        if len(mo) == 1 and len(hu) == 1:
            m2h[mo["Symbol"].iloc[0]] = hu["Symbol"].iloc[0].upper()
    ens = pd.read_csv(WS / "01_data/mouse_cc_multiomics_20261123/files/reference/MRK_ENSEMBL.rpt", sep="\t", header=None, dtype=str, usecols=[1, 5])
    ens2sym = dict(zip(ens[5], ens[1]))
    rc_ap = pd.read_csv(apap_raw_d / "GSE295115/GSE295115_raw_counts_matrix.tsv.gz", sep="\t")
    cpm_ap = rc_ap[S8].to_numpy(np.float64) / np.maximum(rc_ap[S8].sum(0).to_numpy(np.float64)[None, :], 1.0) * 1e6
    h_syms_ap = [m2h.get(ens2sym.get(str(e).split(".")[0], ""), "") for e in rc_ap.iloc[:, 0]]
    df_ap_l2 = np.log2(pd.DataFrame(cpm_ap, index=h_syms_ap).loc[lambda d: d.index != ""].groupby(level=0).mean() + 1.0)
    ap_rn_by_g = {str(g): (row.to_numpy() - np.mean(row.to_numpy())) for g, row in df_ap_l2.iterrows()}

    pt_ap = pd.read_csv(apap_raw_d / "PXD063122/DIA_result.csv", low_memory=False).drop_duplicates("PG.ProteinGroups")
    pq_ap = np.log2(pt_ap[[f"{s}.htrms.PG.Quantity" for s in S8]].apply(pd.to_numeric, errors="coerce").to_numpy(float))
    acc2gn = {}
    with gzip.open(WS / "01_data/uniprot_mouse_UP000000589_20261124/UP000000589_mouse_canonical.fasta.gz", "rt") as gz_f:
        for line in gz_f:
            if line.startswith(">") and "GN=" in line:
                mm = re.search(r"GN=(\S+)", line)
                if mm: acc2gn[line.split("|")[1]] = mm.group(1)
    gsym_pt = pt_ap["PG.ProteinGroups"].fillna("").astype(str).str.split(";").str[0].map(lambda s: m2h.get(acc2gn.get(s, ""), ""))
    with np.errstate(all="ignore"):
        pq_ap = pq_ap - np.nanmedian(pq_ap, 0, keepdims=True)
    ap_pr_by_g = {}
    for hg, grp in pd.DataFrame(pq_ap, index=gsym_pt).groupby(level=0):
        if hg:
            with np.errstate(all="ignore"):
                v_p = np.nanmean(grp.to_numpy(), 0)
                ap_pr_by_g[str(hg)] = v_p - np.nanmean(v_p)

    RN_ap_33 = np.full_like(Y_ap_33, np.nan)
    PR_ap_33 = np.full_like(Y_ap_33, np.nan)
    for sc_j, sym in enumerate(psym):
        if sym in ap_rn_by_g: RN_ap_33[:, sc_j] = ap_rn_by_g[sym]
        if sym in ap_pr_by_g: PR_ap_33[:, sc_j] = ap_pr_by_g[sym]

    with np.errstate(all="ignore"):
        Y_ap_2 = np.vstack([np.nanmean(Y_ap_33[:4], 0), np.nanmean(Y_ap_33[4:], 0)])
        obs_ap2 = np.isfinite(Y_ap_2)
        V2_ap_2 = np.where(obs_ap2, np.vstack([np.nanmean(ap_v2_Y[:4], 0), np.nanmean(ap_v2_Y[4:], 0)]), np.nan)
        F0_ap_2 = np.where(obs_ap2, np.vstack([np.nanmean(ap_v2_F0[:4], 0), np.nanmean(ap_v2_F0[4:], 0)]), np.nan)
        RN_ap_2 = np.where(obs_ap2, np.vstack([np.nanmean(RN_ap_33[:4], 0), np.nanmean(RN_ap_33[4:], 0)]), np.nan)
        PR_ap_2 = np.where(obs_ap2, np.vstack([np.nanmean(PR_ap_33[:4], 0), np.nanmean(PR_ap_33[4:], 0)]), np.nan)
        E_ap_2  = np.vstack([np.mean(ap_v2_E[:4], 0), np.mean(ap_v2_E[4:], 0)])

    K_ap_ms = compute_ksea_on_422_axis(Y_ap_2.astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
    K_ap_v2 = compute_ksea_on_422_axis(V2_ap_2.astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
    K_ap_sm = compute_ksea_on_422_axis(RN_ap_2.astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
    K_ap_f0 = compute_ksea_on_422_axis(F0_ap_2.astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)
    K_ap_mp = compute_ksea_on_422_axis(PR_ap_2.astype(np.float32), kdir_names, kin_to_sc).astype(np.float64)

    for m_lbl, Pk, ref_k in [
        (LBL_V2_ACT, E_ap_2, None),
        (LBL_V2_KSEA, K_ap_v2, E_ap_2),
        (LBL_SUB_MRNA_KSEA, K_ap_sm, E_ap_2),
        (LBL_RNA_PROT_KSEA, K_ap_f0, E_ap_2),
        (LBL_MS_PROT_KSEA, K_ap_mp, E_ap_2),
    ]:
        main_kin_rows.append({"dataset": "Mouse_Kidney_APAP_6h_vs_PBS_0h (T=2, n=4+4 Replicate Mice)", "method": m_lbl, **summarize_cross_state_ksea(K_ap_ms, Pk, x_ref_k=ref_k)})

    pd.DataFrame(wiring_rows).to_csv(args.out_dir / "WIRING_AUDIT_BEFORE_AFTER.tsv", sep="\t", index=False)
    pd.DataFrame(ex_rows).to_csv(args.out_dir / "FIVE_CONCRETE_EXAMPLES.tsv", sep="\t", index=False)
    pd.DataFrame(bench_rows).to_csv(args.out_dir / "FIG3C_FAIR_CONTROLS_BENCHMARK.tsv", sep="\t", index=False)
    pd.DataFrame(main_kin_rows).to_csv(args.out_dir / "KINASE_MAIN_TABLE_FAIR_CONTROLS.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] ALL TABLES WRITTEN TO {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
