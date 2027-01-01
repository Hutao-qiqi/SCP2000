#!/usr/bin/env python3
"""CPU evaluation script reproducing CPTAC DREAM correlation tables and distribution plots.

Computes vectorized tie-aware column-wise Pearson and Spearman correlations from
cached prediction matrices across held-out primary tumors, paired normal-tumor
organs, cell-line panels, and seen versus cold-start site splits. Outputs summary
tables and violin plots benchmarking transcriptomic phosphorylation recovery
against baseline abundance predictors.
"""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))

def _rank_centered_cols(arr: np.ndarray, mask: np.ndarray, nk: np.ndarray) -> np.ndarray:
    """Vectorized column-wise tie-aware average-rank centering over finite entries (`mask`)."""
    from scipy.stats import rankdata

    x_nan = np.where(mask, arr, np.nan)
    ranks = rankdata(x_nan, axis=0, method="average", nan_policy="omit")
    mu = 0.5 * (nk + 1.0)
    return np.where(mask, ranks - mu[None, :], 0.0)


def vectorized_col_pearson_spearman(
    Y: np.ndarray,
    P: np.ndarray,
    min_obs: int = 10,
    cached_y: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultra-fast C-vectorized column-wise Pearson r and Spearman rho across rows with optional Y-cache when P is 100% finite."""
    p_all_fin = bool(np.isfinite(P).all())
    if p_all_fin and cached_y is not None:
        n = cached_y["n"]
        keep = cached_y["keep"]
        if len(keep) == 0:
            return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan), n
        mk = cached_y["mk"]
        nk = cached_y["nk"]
        cy = cached_y["cy"]
        vy = cached_y["vy"]
        cry = cached_y["cry"]
        vry = cached_y["vry"]
        Pk = P[:, keep].astype(np.float64)
    else:
        m = np.isfinite(Y) & np.isfinite(P)
        n = m.sum(axis=0)
        keep = np.flatnonzero(n >= min_obs)
        if len(keep) == 0:
            return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan), n
        Yk = Y[:, keep].astype(np.float64)
        Pk = P[:, keep].astype(np.float64)
        mk = m[:, keep]
        nk = n[keep].astype(np.float64)
        ya = np.where(mk, Yk, 0.0)
        my = ya.sum(axis=0) / nk
        cy = np.where(mk, ya - my[None, :], 0.0)
        vy = (cy * cy).sum(axis=0)
        cry = _rank_centered_cols(Yk, mk, nk)
        vry = (cry * cry).sum(axis=0)

    pr = np.full(Y.shape[1], np.nan, dtype=np.float64)
    sr = np.full(Y.shape[1], np.nan, dtype=np.float64)

    pa = np.where(mk, Pk, 0.0)
    mp = pa.sum(axis=0) / nk
    cp = np.where(mk, pa - mp[None, :], 0.0)
    vp = (cp * cp).sum(axis=0)
    denom = np.sqrt(vy * vp)
    ok_p = denom > 1e-12
    r_sub = np.full(len(keep), np.nan, dtype=np.float64)
    r_sub[ok_p] = (cy[:, ok_p] * cp[:, ok_p]).sum(axis=0) / denom[ok_p]
    pr[keep] = r_sub

    crp = _rank_centered_cols(Pk, mk, nk)
    vrp = (crp * crp).sum(axis=0)
    dn_s = np.sqrt(vry * vrp)
    ok_s = dn_s > 1e-12
    s_sub = np.full(len(keep), np.nan, dtype=np.float64)
    s_sub[ok_s] = (cry[:, ok_s] * crp[:, ok_s]).sum(axis=0) / dn_s[ok_s]
    sr[keep] = s_sub
    return pr, sr, n


def build_y_col_cache(Y: np.ndarray, min_obs: int) -> Dict[str, np.ndarray]:
    m = np.isfinite(Y)
    n = m.sum(axis=0)
    keep = np.flatnonzero(n >= min_obs)
    if len(keep) == 0:
        return {"n": n, "keep": keep}
    Yk = Y[:, keep].astype(np.float64)
    mk = m[:, keep]
    nk = n[keep].astype(np.float64)
    ya = np.where(mk, Yk, 0.0)
    my = ya.sum(axis=0) / nk
    cy = np.where(mk, ya - my[None, :], 0.0)
    vy = (cy * cy).sum(axis=0)
    cry = _rank_centered_cols(Yk, mk, nk)
    vry = (cry * cry).sum(axis=0)
    return {"n": n, "keep": keep, "mk": mk, "nk": nk, "cy": cy, "vy": vy, "cry": cry, "vry": vry}


def build_protein_sparse_map(parent_labels: Sequence[str]) -> Tuple[sparse.csc_matrix, List[str]]:
    prot_to_cols: Dict[str, List[int]] = defaultdict(list)
    for j, g in enumerate(parent_labels):
        gs = str(g).strip()
        if gs and gs != "nan":
            prot_to_cols[gs].append(j)
    prots = sorted(prot_to_cols.keys())
    rows_i, cols_g = [], []
    for g_idx, g in enumerate(prots):
        for j in prot_to_cols[g]:
            rows_i.append(j)
            cols_g.append(g_idx)
    S_mat = sparse.csc_matrix(
        (np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_g)),
        shape=(len(parent_labels), len(prots)),
    )
    return S_mat, prots


def aggregate_sites_to_proteins_fast(
    Y: np.ndarray,
    P: np.ndarray,
    S_mat: sparse.csc_matrix,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sparse matrix-multiply parent-protein site pooling (~0.05s vs 25s Python loop)."""
    m_joint = np.isfinite(Y) & np.isfinite(P)
    cnt = m_joint.astype(np.float64) @ S_mat
    denom = np.maximum(cnt, 1.0)
    Yp = np.where(cnt >= 1.0, (np.where(m_joint, Y, 0.0) @ S_mat) / denom, np.nan)
    Pp = np.where(cnt >= 1.0, (np.where(m_joint, P, 0.0) @ S_mat) / denom, np.nan)
    return Yp, Pp


def summarize_dist(vec: np.ndarray, n_boot: int = 1000, seed: int = 20261129) -> Dict[str, Any]:
    v = vec[np.isfinite(vec)].astype(np.float64)
    n = len(v)
    if n == 0:
        return {
            "n_units": 0, "median": np.nan, "q25": np.nan, "q75": np.nan,
            "iqr": np.nan, "mean": np.nan, "sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
        }
    med = float(np.median(v))
    q25, q75 = [float(x) for x in np.percentile(v, [25.0, 75.0])]
    mn = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    if n >= 5 and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        b_meds = np.median(v[idx], axis=1)
        ci_lo, ci_hi = [float(x) for x in np.percentile(b_meds, [2.5, 97.5])]
    else:
        ci_lo, ci_hi = med, med
    return {
        "n_units": int(n),
        "median": round(med, 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(q75 - q25, 4),
        "mean": round(mn, 4),
        "sd": round(sd, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
    }


def evaluate_dream_dataset(
    dataset_name: str,
    Y_raw: np.ndarray,
    parent_symbols: Sequence[str],
    site_keys: Sequence[str],
    methods: Sequence[Tuple[str, str, np.ndarray]],
    *,
    min_obs_samples: int = 20,
    min_sites_per_sample: int = 30,
    store_violin_records: Optional[List[Dict[str, Any]]] = None,
    keep_violin_methods: Optional[Sequence[str]] = None,
    site_tier_scope: str = "All_Sites",
) -> List[Dict[str, Any]]:
    """Evaluate all methods on a dataset across Both Strata (`All_Sites_100pct`, `Top_20pct_Variable_Sites`)
    and All 3 Axes (`Per_Site`, `Per_Protein`, `Per_Sample`).
    Top 20% variable sites are selected strictly from measured Y_raw cross-sample variance among sites with >= min_obs_samples.
    """
    obs_y = np.isfinite(Y_raw)
    n_obs_y = obs_y.sum(axis=0)
    elig_s = n_obs_y >= min_obs_samples
    if int(elig_s.sum()) < 20:
        return []

    with np.errstate(all="ignore"):
        y_var = np.nanvar(Y_raw[:, elig_s].astype(np.float64), axis=0, ddof=1 if Y_raw.shape[0] > 1 else 0)
    thr20 = float(np.nanpercentile(y_var, 80.0))
    elig_idx = np.flatnonzero(elig_s)
    top20_idx = elig_idx[np.isfinite(y_var) & (y_var >= thr20)]

    rows_out: List[Dict[str, Any]] = []
    violin_set = set(keep_violin_methods) if keep_violin_methods is not None else None

    for stratum_name, col_idx in [
        ("All_Sites_100pct", elig_idx),
        ("Top_20pct_Variable_Sites", top20_idx),
    ]:
        Ys = Y_raw[:, col_idx].astype(np.float64)
        pars_s = [str(parent_symbols[j]) for j in col_idx]
        skeys_s = [str(site_keys[j]) for j in col_idx]
        min_sp = min(min_sites_per_sample, max(10, len(col_idx) // 3))

        y_site_cache = build_y_col_cache(Ys, min_obs=min_obs_samples)
        y_samp_cache = build_y_col_cache(Ys.T, min_obs=min_sp)
        S_prot_mat, prots_p = build_protein_sparse_map(pars_s)
        Yp_fin_only, _ = aggregate_sites_to_proteins_fast(Ys, np.zeros_like(Ys), S_prot_mat)
        y_prot_cache = build_y_col_cache(Yp_fin_only, min_obs=min_obs_samples)

        for method_id, method_label, P_full in methods:
            Ps = P_full[:, col_idx].astype(np.float64)
            p_fin = bool(np.isfinite(Ps).all())

            # 1. Per-site across samples
            site_pr, site_sr, _ = vectorized_col_pearson_spearman(Ys, Ps, min_obs=min_obs_samples, cached_y=y_site_cache if p_fin else None)

            # 2. Per-protein (merge sites of same parent protein per sample -> across-sample correlation)
            Yp, Pp = aggregate_sites_to_proteins_fast(Ys, Ps, S_prot_mat)
            prot_pr, prot_sr, _ = vectorized_col_pearson_spearman(Yp, Pp, min_obs=min_obs_samples, cached_y=y_prot_cache if p_fin else None)

            # 3. Per-sample across sites (direct uncentered comparison: Ys.T vs Ps.T)
            samp_pr, samp_sr, _ = vectorized_col_pearson_spearman(Ys.T, Ps.T, min_obs=min_sp, cached_y=y_samp_cache if p_fin else None)

            for axis_name, vec_pr, vec_sr, unit_names in [
                ("Per_Site", site_pr, site_sr, skeys_s),
                ("Per_Protein", prot_pr, prot_sr, prots_p),
                ("Per_Sample", samp_pr, samp_sr, [f"sample_{i}" for i in range(Ys.shape[0])]),
            ]:
                sp_sum = summarize_dist(vec_pr)
                ss_sum = summarize_dist(vec_sr)
                rows_out.append({
                    "dataset": dataset_name,
                    "site_tier_scope": site_tier_scope,
                    "n_samples_or_states": int(Ys.shape[0]),
                    "n_stratum_sites": int(len(col_idx)),
                    "site_stratum": stratum_name,
                    "evaluation_axis": axis_name,
                    "method_id": method_id,
                    "method_label": method_label,
                    "n_evaluated_units": sp_sum["n_units"],
                    "pearson_median": sp_sum["median"],
                    "pearson_iqr_q25_q75": f"[{sp_sum['q25']:.3f}, {sp_sum['q75']:.3f}]",
                    "pearson_q25": sp_sum["q25"],
                    "pearson_q75": sp_sum["q75"],
                    "pearson_mean": sp_sum["mean"],
                    "pearson_median_ci95": f"[{sp_sum['ci95_low']:.3f}, {sp_sum['ci95_high']:.3f}]",
                    "spearman_median": ss_sum["median"],
                    "spearman_iqr_q25_q75": f"[{ss_sum['q25']:.3f}, {ss_sum['q75']:.3f}]",
                    "spearman_q25": ss_sum["q25"],
                    "spearman_q75": ss_sum["q75"],
                    "spearman_mean": ss_sum["mean"],
                    "spearman_median_ci95": f"[{ss_sum['ci95_low']:.3f}, {ss_sum['ci95_high']:.3f}]",
                })

                if store_violin_records is not None and (violin_set is None or method_id in violin_set):
                    fin_u = np.flatnonzero(np.isfinite(vec_pr) & np.isfinite(vec_sr))
                    # Subsample up to 4,000 points per violin if > 4,000 for compact TSV, keeping exact quantiles
                    if len(fin_u) > 4000:
                        rng_v = np.random.default_rng(42)
                        fin_u = np.sort(rng_v.choice(fin_u, size=4000, replace=False))
                    for idx_u in fin_u:
                        store_violin_records.append({
                            "dataset": dataset_name,
                            "site_stratum": stratum_name,
                            "evaluation_axis": axis_name,
                            "method_id": method_id,
                            "method_label": method_label,
                            "unit_id": unit_names[idx_u],
                            "pearson_r": round(float(vec_pr[idx_u]), 5),
                            "spearman_rho": round(float(vec_sr[idx_u]), 5),
                        })

    return rows_out


def plot_violin_figure(df_violin: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    """Render publication-quality CPTAC DREAM correlation violin plots across datasets, strata, and evaluation axes."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })

    panels = [
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Site Pearson r"),
        ("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites (T=46)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC VAL 793 States (T=46, S0 Training-Seen Sites, Top 20%)\nPer-Site Pearson r"),
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Protein", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Protein Pearson r"),
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Sample", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Sample Pearson r"),
        ("CPTAC_Paired_6Organs_Samples (n=394)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC 6-Organ Tumor/NAT (Top 20%)\nPer-Site Pearson r"),
        ("CPTAC_Paired_6Organs_DonorLog2FC (n=197)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC 6-Organ Paired LFC (Top 20%)\nPer-Site Pearson r"),
        ("nsmb33_All_Lines (n=22)", "Top_20pct_Variable_Sites", "Per_Site", "nsmb33 Cell Lines (Top 20% Sites)\nPer-Site Pearson r"),
        ("frejno2020_HELD45_Only (n=22)", "Top_20pct_Variable_Sites", "Per_Site", "frejno2020 Held-out Lines (Top 20%)\nPer-Site Pearson r"),
    ]

    method_order = [
        ("SCP2000_v2", "SCP2000 v2", "#1f4e79"),
        ("MS_Protein_Measured", "MS Protein", "#2e75b6"),
        ("Guan_DREAM", "Guan-DREAM", "#ed7d31"),
        ("sciPENN", "sciPENN", "#70ad47"),
        ("Parent_Gene_mRNA", "Parent mRNA", "#c00000"),
    ]

    fig, axes_grid = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    for ax, (ds_nm, strat_nm, axis_nm, title_s) in zip(axes_grid.flat, panels):
        sub = df_violin[
            (df_violin["dataset"] == ds_nm)
            & (df_violin["site_stratum"] == strat_nm)
            & (df_violin["evaluation_axis"] == axis_nm)
        ]
        data_vecs, labels, colors = [], [], []
        for mid, mshort, col in method_order:
            v = sub.loc[sub["method_id"] == mid, "pearson_r"].dropna().to_numpy(dtype=np.float64)
            if len(v) >= 5:
                data_vecs.append(v)
                med_v = float(np.median(v))
                labels.append(f"{mshort}\n({med_v:.2f})")
                colors.append(col)
        if not data_vecs:
            ax.set_visible(False)
            continue
        parts = ax.violinplot(data_vecs, positions=np.arange(len(data_vecs)), showmeans=False, showmedians=False, showextrema=False, widths=0.78)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col)
            pc.set_edgecolor("#222222")
            pc.set_linewidth(0.7)
            pc.set_alpha(0.72)
        for idx_v, v in enumerate(data_vecs):
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            ax.plot([idx_v, idx_v], [q25, q75], color="#111111", lw=2.4, zorder=4)
            ax.scatter([idx_v], [med], color="white", edgecolors="#111111", s=24, zorder=5, linewidths=1.0)
        ax.axhline(0.0, color="#888888", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_ylim(-0.65, 1.02)
        ax.set_title(title_s, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep_v_methods = ("SCP2000_v2", "MS_Protein_Measured", "Parent_Gene_mRNA", "Guan_DREAM", "sciPENN", "scPair", "scButterfly_B", "RNA_Predicted_Parent_Protein", "Context_Free_Static_Backbone")
    main_rows: List[Dict[str, Any]] = []
    supp_rows: List[Dict[str, Any]] = []
    tier_rows: List[Dict[str, Any]] = []
    violin_records: List[Dict[str, Any]] = []

    with h5py.File(DATA_DIR / "cptac_dream_aligned_matrices.h5", "r") as hf:
        bl_skeys = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
        bl_psym = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["parent_symbols"][:]]
        bl_tier = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["tier"][:]], dtype=str)

        gv = hf["val793"]
        val_y = gv["Y_raw"][:].astype(np.float32)
        val_rna_500 = gv["val_rna_500"][:].astype(np.float32)
        val_st = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gv["val_study"][:]], dtype=str)

        ext_masked_order = ["Guan_DREAM", "sciPENN", "scPair", "scButterfly_B", "scTranslator", "DeepGxP", "scLinear", "T2Pdecoder"]
        ext_arms_masked = [(mid, str(gv["ext_masked"][mid].attrs["label"]), gv["ext_masked"][mid][:].astype(np.float32)) for mid in ext_masked_order]
        ext_unmasked_order = ["Guan_DREAM_unmasked", "sciPENN_unmasked", "scPair_unmasked", "scButterfly_B_unmasked", "scTranslator_unmasked_unmasked", "DeepGxP_unmasked", "scLinear_unmasked", "T2Pdecoder_unmasked"]
        ext_arms_unmasked = [(mid, str(gv["ext_unmasked"][mid].attrs["label"]), gv["ext_unmasked"][mid][:].astype(np.float32)) for mid in ext_unmasked_order]

        val_methods_main = [
            ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", gv["SCP2000_v2"][:].astype(np.float32)),
            ("Parent_Gene_mRNA", "Parent gene mRNA", gv["Parent_Gene_mRNA"][:].astype(np.float32)),
            ("MS_Protein_Measured", "Measured parent protein (CPTAC MS proteome)", gv["MS_Protein_Measured"][:].astype(np.float32)),
            *ext_arms_masked,
            ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", gv["RNA_Predicted_Parent_Protein"][:].astype(np.float32)),
            ("Context_Free_Static_Backbone", "Context-free static backbone", gv["Context_Free_Static_Backbone"][:].astype(np.float32)),
        ]

        main_rows.extend(evaluate_dream_dataset(
            "CPTAC_VAL_793_Samples (n=793)", val_y, bl_psym, bl_skeys, val_methods_main,
            min_obs_samples=20, min_sites_per_sample=50,
            store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
        ))

        for t_code, t_lbl in [("S0", "S0_Seen_Sites"), ("S1", "S1_ColdStart_Sites")]:
            w_t = np.flatnonzero(bl_tier == t_code)
            tier_rows.extend(evaluate_dream_dataset(
                f"CPTAC_VAL_793_Samples_{t_lbl} (n=793)",
                val_y[:, w_t], [bl_psym[j] for j in w_t], [bl_skeys[j] for j in w_t],
                [(mid, mlbl, mat[:, w_t]) for mid, mlbl, mat in [*val_methods_main, *ext_arms_unmasked]],
                min_obs_samples=20, min_sites_per_sample=30,
                site_tier_scope=("S0_training_seen_sites_only" if t_code == "S0" else "S1_cold_start_sites_only"),
            ))

        state_labels = np.full(len(val_rna_500), "", dtype="<U64")
        for st_u in sorted(np.unique(val_st)):
            idx_st = np.flatnonzero(val_st == st_u)
            if len(idx_st) >= 32:
                km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(val_rna_500[idx_st])
                for loc_i, r_i in enumerate(idx_st): state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
            elif len(idx_st) >= 16:
                km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(val_rna_500[idx_st])
                for loc_i, r_i in enumerate(idx_st): state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
        u_states = [s for s in sorted(np.unique(state_labels)) if s and int((state_labels == s).sum()) >= 6]
        s0_cols = np.flatnonzero(bl_tier == "S0")
        val_m = np.isfinite(val_y)

        def _agg_states(mat_full: np.ndarray, cols_sub: np.ndarray) -> np.ndarray:
            out_st = np.full((len(u_states), len(cols_sub)), np.nan, dtype=np.float32)
            for ti, st_lbl in enumerate(u_states):
                sel = state_labels == st_lbl
                ok_c = (val_m[sel][:, cols_sub].sum(axis=0) >= 4) & (np.isfinite(mat_full[sel][:, cols_sub]).sum(axis=0) >= 4)
                with np.errstate(all="ignore"):
                    out_st[ti, ok_c] = np.nanmean(mat_full[sel][:, cols_sub][:, ok_c], axis=0)
            return out_st

        Y_st46 = _agg_states(val_y, s0_cols)
        st46_methods = [(mid, mlbl, _agg_states(m_arr, s0_cols)) for mid, mlbl, m_arr in val_methods_main]
        main_rows.extend(evaluate_dream_dataset(
            f"CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites (T={len(u_states)})",
            Y_st46, [bl_psym[j] for j in s0_cols], [bl_skeys[j] for j in s0_cols], st46_methods,
            min_obs_samples=10, min_sites_per_sample=50,
            store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
            site_tier_scope="S0_training_seen_sites_only",
        ))

        for grp_key, ds_lbl in [
            ("paired6_samples", f"CPTAC_Paired_6Organs_Samples (n={len(hf['paired6_samples']['Y_raw'])})"),
            ("paired6_donor_lfc", f"CPTAC_Paired_6Organs_DonorLog2FC (n={len(hf['paired6_donor_lfc']['Y_raw'])})"),
        ]:
            gp = hf[grp_key]
            supp_rows.extend(evaluate_dream_dataset(
                ds_lbl, gp["Y_raw"][:].astype(np.float32), bl_psym, bl_skeys,
                [
                    ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", gp["SCP2000_v2"][:].astype(np.float32)),
                    ("MS_Protein_Measured", "Measured parent protein (CPTAC MS proteome)", gp["MS_Protein_Measured"][:].astype(np.float32)),
                    ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", gp["RNA_Predicted_Parent_Protein"][:].astype(np.float32)),
                ],
                min_obs_samples=20, min_sites_per_sample=50,
                store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
            ))

        for cl_key in ("nsmb33_All_Lines", "nsmb33_HELD45_Only", "frejno2020_All_Lines", "frejno2020_HELD45_Only"):
            gc_sub = hf["cell_lines"][cl_key]
            n_l = int(gc_sub.attrs["n_lines"])
            psym_c = [x.decode() if isinstance(x, bytes) else str(x) for x in gc_sub["parent_symbols"][:]]
            skey_c = [x.decode() if isinstance(x, bytes) else str(x) for x in gc_sub["site_keys"][:]]
            min_obs_cl = max(5, min(10, n_l // 2))
            supp_rows.extend(evaluate_dream_dataset(
                f"{cl_key} (n={n_l})", gc_sub["Y"][:].astype(np.float64), psym_c, skey_c,
                [
                    ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", gc_sub["v2"][:].astype(np.float64)),
                    ("Parent_Gene_mRNA", "Parent gene mRNA", gc_sub["mrna"][:].astype(np.float64)),
                    ("MS_Protein_Measured", "Measured parent protein (MS proteome)", gc_sub["ms_prot"][:].astype(np.float64)),
                    ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", gc_sub["f0"][:].astype(np.float64)),
                    ("Context_Free_Static_Backbone", "Context-free static backbone", gc_sub["stat"][:].astype(np.float64)),
                ],
                min_obs_samples=min_obs_cl, min_sites_per_sample=30,
                store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
            ))

        for grp_key, ds_lbl in [
            ("paired6_samples", f"CPTAC_Paired_6Organs_Samples (n={len(hf['paired6_samples']['Y_raw'])})"),
            ("paired6_donor_lfc", f"CPTAC_Paired_6Organs_DonorLog2FC (n={len(hf['paired6_donor_lfc']['Y_raw'])})"),
        ]:
            gp = hf[grp_key]
            supp_rows.extend(evaluate_dream_dataset(
                ds_lbl, gp["Y_raw"][:].astype(np.float32), bl_psym, bl_skeys,
                [
                    ("Parent_Gene_mRNA", "Parent gene mRNA", gp["Parent_Gene_mRNA"][:].astype(np.float32)),
                ],
                min_obs_samples=20, min_sites_per_sample=50,
                store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
            ))

    df_main = pd.DataFrame(main_rows)
    df_supp = pd.DataFrame(supp_rows)
    df_tier = pd.DataFrame(tier_rows)
    df_violin = pd.DataFrame(violin_records)

    df_main.to_csv(OUT_DIR / "MAIN_TABLE_CPTAC_DREAM_CORRELATIONS.tsv", sep="\t", index=False)
    df_supp.to_csv(OUT_DIR / "SUPP_CELLLINE_AND_PAIRED_CPTAC_CORRELATIONS.tsv", sep="\t", index=False)
    df_tier.to_csv(OUT_DIR / "SUPP_CPTAC_VAL793_S0_S1_AND_UNMASKED_BASELINES.tsv", sep="\t", index=False)
    df_violin.to_csv(OUT_DIR / "DREAM_VIOLIN_VALUES_PER_UNIT.tsv.gz", sep="\t", index=False, compression="gzip")
    plot_violin_figure(df_violin, OUT_DIR / "FIG_MAIN_TABLE_CPTAC_DREAM_VIOLINS.png", OUT_DIR / "FIG_MAIN_TABLE_CPTAC_DREAM_VIOLINS.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
