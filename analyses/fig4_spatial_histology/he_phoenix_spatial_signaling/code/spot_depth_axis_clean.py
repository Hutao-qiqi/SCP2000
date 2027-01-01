"""Quantify how Visium spot sequencing depth drives within-slide histology RNA prediction correlations.

Compares predicted and measured total UMI counts, per-gene log10 count Pearson correlations,
library-size-normalized log2 CPM correlations, and depth-regressed log10 count correlations at
single-spot and radius-2 neighborhood scales. Writes `depth_axis.tsv` to separate tissue-density
effects from gene-specific transcriptional variation prior to phosphoproteomic inference.
"""
import os
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
import scipy.sparse as sp
O = Path(os.environ.get("SPOT_DIR", os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "experiments/bulk/scp2000_release/he_path2space/spot_lopo")))
z = np.load(O / os.environ.get("SPOT_PRED", "spot_heldout_pred.npz"), allow_pickle=True); slide = z["slide"].astype(str); grid = z["grid"]
C = {"meas": np.rint(10 ** z["measured"].astype(np.float64) - 1).clip(0), "pred": np.maximum(10 ** z["pred"].astype(np.float64) - 1, 0)}
rows, cols = [], []
for s in sorted(set(slide)):
    m = np.flatnonzero(slide == s); tr = cKDTree(grid[m])
    for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
        rows += [i] * len(nb); cols += list(m[nb])
NB = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(slide), len(slide)))
def rcols(A, B):
    a = A - A.mean(0); b = B - B.mean(0); den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.where(den > 1e-12, (a * b).sum(0) / np.where(den > 1e-12, den, 1), np.nan)
def resid(Xm, t):
    T = np.column_stack([np.ones(len(t)), t]); b, *_ = np.linalg.lstsq(T, Xm, rcond=None); return Xm - T @ b
out = []
for level in ("spot", "nb2"):
    L = {k: (v if level == "spot" else np.asarray(NB @ v)) for k, v in C.items()}
    for s in sorted(set(slide)):
        m = slide == s; Pm, Mm = L["pred"][m], L["meas"][m]
        tp, tm = np.log10(Pm.sum(1) + 1), np.log10(Mm.sum(1) + 1)
        lp, lm = np.log10(Pm + 1), np.log10(Mm + 1)
        cp = np.log2(Pm / np.maximum(Pm.sum(1, keepdims=True), 1) * 1e6 + 1); cm = np.log2(Mm / np.maximum(Mm.sum(1, keepdims=True), 1) * 1e6 + 1)
        out.append(dict(level=level, slide=s, r_total_counts=float(np.corrcoef(tp, tm)[0, 1]),
                        median_r_log10_counts=np.nanmedian(rcols(lp, lm)), median_r_log2cpm=np.nanmedian(rcols(cp, cm)),
                        median_r_log10_depth_regressed=np.nanmedian(rcols(resid(lp, tp), resid(lm, tm)))))
T = pd.DataFrame(out); OUT_SUB = Path(os.environ["OUT_SUB"]); OUT_SUB.mkdir(parents=True, exist_ok=True); T.to_csv(OUT_SUB / "depth_axis.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(T.round(3).to_string()); print(T.groupby("level").median(numeric_only=True).round(3).to_string())
