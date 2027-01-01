"""Benchmark within-slide agreement between histology-predicted and measured Visium arms across molecular layers.

Computes median within-slide Pearson correlations, slide-level Wilcoxon p-values, and Benjamini-Hochberg
FDR across log2 CPM transcripts, mapped model inputs, parent-protein baseline KSEA, and
predicted-phosphosite KSEA at spot and radius-2 neighborhood resolution. Outputs summary and
per-enzyme tables to diagnose spatial signal retention from RNA to kinase activity.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import scipy.sparse as sp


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


def r_within_with_slide_p(A: np.ndarray, B: np.ndarray, slide: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-feature median within-slide Pearson r and slide-level one-sided Wilcoxon p (r > 0)."""
    per_slide = []
    for s in sorted(set(slide)):
        m = slide == s
        a = A[m].astype(np.float64)
        b = B[m].astype(np.float64)
        a = a - np.nanmean(a, axis=0)
        b = b - np.nanmean(b, axis=0)
        den = np.sqrt(np.nansum(a * a, axis=0) * np.nansum(b * b, axis=0))
        r_s = np.where(den > 1e-12, np.nansum(a * b, axis=0) / np.where(den > 1e-12, den, 1.0), np.nan)
        per_slide.append(r_s)
    mat = np.stack(per_slide, axis=0)  # [n_slides, n_features]
    med_r = np.nanmedian(mat, axis=0)
    pvals = np.full(mat.shape[1], np.nan, dtype=np.float64)
    for j in range(mat.shape[1]):
        vals = mat[:, j]
        vals = vals[np.isfinite(vals)]
        nz = vals[np.abs(vals) > 1e-12]
        if len(nz) >= 3:
            try:
                pvals[j] = float(stats.wilcoxon(nz, alternative="greater").pvalue)
            except Exception:
                pvals[j] = np.nan
    return med_r, pvals


def _load_enzyme_hgnc_map() -> dict[str, str]:
    ref_tsv = Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"
    if not ref_tsv.is_file():
        return {}
    df = pd.read_csv(ref_tsv, sep="\t", dtype=str)
    ec = "enzyme_name" if "enzyme_name" in df.columns else "enzyme_422_name"
    out: dict[str, str] = {}
    for en, hg in zip(df[ec], df["hgnc_symbol"]):
        eu, hu = str(en).strip().upper(), str(hg).strip().upper()
        if eu and hu:
            out[eu] = hu
            out.setdefault(hu, hu)
    return out


def main() -> int:
    _repro_d = Path(os.environ.get("REPRO_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
    _def_spot = str(_repro_d / "spot_lopo") if (_repro_d / "spot_lopo").is_dir() else os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "experiments/bulk/scp2000_release/he_path2space/spot_lopo")
    O = Path(os.environ.get("SPOT_DIR", _def_spot))
    z = np.load(O / os.environ.get("SPOT_PRED", "spot_heldout_pred.npz"), allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    slide = z["slide"].astype(str)
    meta_z = np.load(O / "v2_meta.npz", allow_pickle=True)
    enz = [str(e) for e in meta_z["enz"]]
    hgnc_map = _load_enzyme_hgnc_map()
    if "enz_hgnc" in meta_z:
        enz_hgnc = [str(h).strip().upper() for h in meta_z["enz_hgnc"]]
    else:
        enz_hgnc = [hgnc_map.get(e.strip().upper(), e.strip().upper()) for e in enz]
    gi = {g.strip().upper(): i for i, g in enumerate(genes)}

    grid = z["grid"]
    rows, cols = [], []
    for s in sorted(set(slide)):
        m = np.flatnonzero(slide == s)
        tr = cKDTree(grid[m])
        for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
            rows += [i] * len(nb)
            cols += list(m[nb])
    NB = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(slide), len(slide)))
    C = {
        "meas": np.rint(10 ** z["measured"].astype(np.float64) - 1).clip(0),
        "pred": np.maximum(10 ** z["pred"].astype(np.float64) - 1, 0),
    }
    logcpm = lambda X: np.log2(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e6 + 1)

    summ, per = [], []
    in_panel = np.array([h in gi for h in enz_hgnc])
    eg = [gi[h] for h in enz_hgnc if h in gi]
    DATA_ROOT = Path(os.environ.get("REPRO_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    vj = np.load(DATA_ROOT / "enz_to_v2_input_idx.npy")

    for level in ("spot", "nb2"):
        L = {k: (v if level == "spot" else np.asarray(NB @ v)) for k, v in C.items()}
        V = {k: np.load(O / f"v2_{k}_{level}.npz", allow_pickle=True) for k in ("meas", "pred")}
        if "Y_KSEA" not in V["pred"] or "Y_KSEA" not in V["meas"]:
            raise KeyError(
                f"v2_*_{level}.npz lacks substrate-based `Y_KSEA` (`KSEA(Y_total)`). "
                "Deprecated P_pathway/K_direct headline readouts are forbidden; regenerate via `00_run_v2_spots_provenance.py`."
            )
        ksea_valid = (
            np.asarray(V["pred"]["ksea_valid"], dtype=bool)
            if "ksea_valid" in V["pred"]
            else np.isfinite(V["pred"]["Y_KSEA"]).any(axis=0)
        )

        r_all, p_all = r_within_with_slide_p(logcpm(L["pred"]), logcpm(L["meas"]), slide)
        layers = {"rna_logcpm_all_genes": (r_all, p_all)}

        own_r, own_p = np.full(len(enz), np.nan), np.full(len(enz), np.nan)
        own_r[in_panel], own_p[in_panel] = r_within_with_slide_p(logcpm(L["pred"])[:, eg], logcpm(L["meas"])[:, eg], slide)
        layers["rna_logcpm_own_gene"] = (own_r, own_p)

        fz_r, fz_p = np.full(len(enz), np.nan), np.full(len(enz), np.nan)
        ok = in_panel & (vj >= 0)
        fz_r[ok], fz_p[ok] = r_within_with_slide_p(V["pred"]["fit_z"][:, vj[ok]], V["meas"]["fit_z"][:, vj[ok]], slide)
        layers["fit_z_own_gene"] = (fz_r, fz_p)

        yk_r, yk_p = r_within_with_slide_p(V["pred"]["Y_KSEA"], V["meas"]["Y_KSEA"], slide)
        yk_r[~ksea_valid] = np.nan
        yk_p[~ksea_valid] = np.nan
        layers["Y_KSEA"] = (yk_r, yk_p)

        if "F0_KSEA" in V["pred"] and "F0_KSEA" in V["meas"]:
            fk_r, fk_p = r_within_with_slide_p(V["pred"]["F0_KSEA"], V["meas"]["F0_KSEA"], slide)
            fk_r[~ksea_valid] = np.nan
            fk_p[~ksea_valid] = np.nan
            layers["F0_KSEA"] = (fk_r, fk_p)

        for name, (r_vec, p_vec) in layers.items():
            q_vec = bh_fdr(p_vec)
            if name == "rna_logcpm_all_genes":
                summ.append(dict(
                    level=level, layer=name, group="all genes",
                    n=int(np.isfinite(r_vec).sum()),
                    median_r=float(np.nanmedian(r_vec)),
                    n_fdr_lt_0_05=int((q_vec < 0.05).sum()),
                ))
                continue
            for grp, msk in (("gene in panel", in_panel), ("gene not in panel", ~in_panel)):
                rr = r_vec[msk]
                qq = q_vec[msk]
                summ.append(dict(
                    level=level, layer=name, group=grp,
                    n=int(np.isfinite(rr).sum()),
                    median_r=float(np.nanmedian(rr)) if np.isfinite(rr).any() else np.nan,
                    n_fdr_lt_0_05=int((qq < 0.05).sum()),
                ))
            per.append(pd.DataFrame(dict(
                level=level, layer=name, enzyme=enz, in_panel=in_panel,
                ksea_covered=ksea_valid, r=r_vec, slide_wilcoxon_p=p_vec, bh_fdr_q=q_vec,
            )))
        sd = {
            k: dict(
                fit_z_std=float(np.nanstd(V[k]["fit_z"])),
                Y_KSEA_within_slide_sd=float(np.nanmedian([np.nanmean(np.nanstd(V[k]["Y_KSEA"][slide == s][:, ksea_valid], axis=0)) for s in sorted(set(slide))])),
            )
            for k in V
        }
        print(level, "scale", sd, flush=True)

    S = pd.DataFrame(summ)
    OUT_SUB = Path(os.environ["OUT_SUB"])
    OUT_SUB.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT_SUB / "v2_fidelity_summary.tsv", sep="\t", index=False)
    pd.concat(per, ignore_index=True).to_csv(OUT_SUB / "v2_fidelity_per_enzyme.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
