#!/usr/bin/env python3
"""Evaluate histology-to-phosphosignaling fidelity and spatial region positive controls across Visium slides.

Invokes spot-level correlation and sequencing-depth analyses for full and held-out slide splits,
then tests expected immune, stromal, and epithelial kinase enrichment on block-level KSEA outputs
using within-slide permutations and Benjamini-Hochberg FDR. Verifies that predicted kinase activity
tracks histologically distinct tumor compartments.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
HERE = Path(__file__).resolve().parent


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def main() -> int:
    for sub, pred_fn in [("spot_full154", "spot_pred.npz"), ("spot_lopo", "spot_heldout_pred.npz")]:
        out_sub = OUT_DIR / sub
        out_sub.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA_DIR / sub / "paper_metric_by_slide.tsv", out_sub / "paper_metric_by_slide.tsv")
        env = dict(os.environ, SPOT_DIR=str(DATA_DIR / sub), SPOT_PRED=pred_fn, OUT_SUB=str(out_sub))
        subprocess.check_call([sys.executable, str(HERE / "spot_v2_analyze_clean.py")], env=env)
        subprocess.check_call([sys.executable, str(HERE / "spot_depth_axis_clean.py")], env=env)

    # Region positive control (1,000x within-slide stratified permutation on 8x8 block KSEA(Y_total) outputs)
    rz = np.load(DATA_DIR / "spot_lopo/region_pc_v2.npz", allow_pickle=True)
    if "Y_KSEA" in rz:
        ksea_mat = np.asarray(rz["Y_KSEA"], dtype=np.float64)
    elif "Y_total" in rz and "W_ksea" in rz:
        Y = np.asarray(rz["Y_total"], dtype=np.float64)
        W = np.asarray(rz["W_ksea"], dtype=np.float64)
        mu = np.nanmean(Y, axis=1, keepdims=True)
        sd = np.maximum(np.nanstd(Y, axis=1, ddof=1, keepdims=True), 1e-8)
        ksea_mat = np.nan_to_num((Y - mu) / sd, nan=0.0) @ W
        if "ksea_valid" in rz:
            ksea_mat[:, ~np.asarray(rz["ksea_valid"], dtype=bool)] = np.nan
    else:
        raise KeyError(
            "spot_lopo/region_pc_v2.npz lacks substrate-based `Y_KSEA` (`KSEA(Y_total)`). "
            "Deprecated P_pathway/K_direct headline readouts are forbidden; regenerate region_pc_v2.npz with Y_KSEA."
        )

    bs = rz["slide"].astype(str)
    lab = rz["label"].astype(str)
    enz = [str(e) for e in rz["enz"]]
    ref_tsv = Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"
    alias_to_hgnc: dict[str, str] = {}
    if ref_tsv.is_file():
        df_ref = pd.read_csv(ref_tsv, sep="\t", dtype=str)
        ec = "enzyme_name" if "enzyme_name" in df_ref.columns else "enzyme_422_name"
        for en, hg in zip(df_ref[ec], df_ref["hgnc_symbol"]):
            eu, hu = str(en).strip().upper(), str(hg).strip().upper()
            if eu and hu:
                alias_to_hgnc[eu] = hu
                alias_to_hgnc.setdefault(hu, hu)
    enz_hgnc = (
        [str(h).strip().upper() for h in rz["enz_hgnc"]]
        if "enz_hgnc" in rz
        else [alias_to_hgnc.get(e.strip().upper(), e.strip().upper()) for e in enz]
    )
    enz_lookup: dict[str, int] = {}
    for idx_e, (e_raw, e_hg) in enumerate(zip(enz, enz_hgnc)):
        enz_lookup.setdefault(e_hg, idx_e)
        enz_lookup.setdefault(e_raw.strip().upper(), idx_e)
    O = OUT_DIR / "spot_lopo"
    O.mkdir(parents=True, exist_ok=True)
    EXP = {
        "immune": ["LCK", "ZAP70", "ITK", "SYK", "BTK"],
        "stroma": ["PDGFRB", "PDGFRA", "TGFBR2", "DDR2"],
        "epithelial": ["EGFR", "ERBB2", "ERBB3", "EPHA2"],
    }
    rng = np.random.default_rng(20261130)
    rows = []
    for reg, ks in EXP.items():
        for k in ks:
            k_up = k.strip().upper()
            k_hg = alias_to_hgnc.get(k_up, k_up)
            j = enz_lookup.get(k_hg, enz_lookup.get(k_up))
            if j is None:
                continue
            if not np.isfinite(ksea_mat[:, j]).any():
                rows.append(dict(
                    layer="Y_KSEA", region=reg, kinase=k, ksea_coverage_status="uncovered (<5 substrates)",
                    slides=0, mean_diff_in_region=np.nan, perm_p_one_sided=np.nan,
                ))
                continue
            stat, null = 0.0, np.zeros(1000)
            n_used = 0
            for s in sorted(set(bs)):
                m = (bs == s) & (lab != "mixed") & np.isfinite(ksea_mat[:, j])
                x, y = ksea_mat[m, j], lab[m]
                if (y == reg).sum() < 2 or (y != reg).sum() < 2:
                    continue
                n_used += 1
                d = x[y == reg].mean() - x[y != reg].mean()
                stat += d
                for b in range(1000):
                    yp = rng.permutation(y)
                    null[b] += x[yp == reg].mean() - x[yp != reg].mean()
            if n_used:
                rows.append(dict(
                    layer="Y_KSEA", region=reg, kinase=k, ksea_coverage_status="covered",
                    slides=n_used, mean_diff_in_region=stat / n_used,
                    perm_p_one_sided=(1 + (null >= stat).sum()) / 1001.0,
                ))

    T = pd.DataFrame(rows)
    T["bh_fdr_q"] = np.round(bh_fdr(T["perm_p_one_sided"].to_numpy()), 6)
    T.to_csv(O / "region_pc_kinases.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(T.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
