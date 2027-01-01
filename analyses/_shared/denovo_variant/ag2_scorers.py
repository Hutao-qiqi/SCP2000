#!/usr/bin/env python3
"""Evaluates variant effect predictions across causality, sign, and magnitude tasks using precision-recall curves, dual-gate activity calling, cross-context specificity indices, cluster propagation norms, and motif recovery against experimental kinase position-specific scoring matrices. These metrics quantify whether sequence-level perturbations produce biologically accurate, context-restricted signaling shifts rather than noisy background variation."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, min_precision: float = 0.90) -> float:
    """Compute maximum Recall achieved at Precision >= min_precision."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
        return 0.0
    prec, rec, _ = precision_recall_curve(yt, ys)
    ok = prec[:-1] >= min_precision
    return float(rec[:-1][ok].max()) if ok.any() else 0.0


def sign_accuracy_recall_metrics(
    obs_delta: np.ndarray, pred_delta: np.ndarray, min_acc: float = 0.90
) -> Dict[str, float]:
    """AG2 Sign task: Sign concordance, Sign-Accuracy-Recall AUC, Recall@90% Sign Accuracy, & Sign@90% Recall."""
    m = np.isfinite(obs_delta) & np.isfinite(pred_delta) & (np.abs(obs_delta) > 1e-9)
    obs, prd = obs_delta[m].astype(np.float64), pred_delta[m].astype(np.float64)
    n = len(obs)
    if n < 4:
        return {
            "n": int(n),
            "sign_concordance": np.nan,
            "sign_binom_p_1s": np.nan,
            "sign_acc_recall_auc": np.nan,
            "recall_at_90pct_sign_acc": 0.0,
            "sign_acc_at_90pct_recall": np.nan,
        }
    order = np.argsort(-np.abs(prd))
    correct = ((obs[order] * prd[order]) > 0).astype(np.float64)
    cum_acc = np.cumsum(correct) / np.arange(1, n + 1, dtype=np.float64)
    rec = np.arange(1, n + 1, dtype=np.float64) / float(n)
    valid_k = np.arange(1, n + 1) >= min(3, n)
    ok90 = valid_k & (cum_acc >= min_acc)
    rec90 = float(rec[ok90].max()) if ok90.any() else 0.0
    k90 = max(0, min(n - 1, int(math.ceil(0.90 * n)) - 1))
    sign_at_90rec = float(cum_acc[k90])
    sar_auc = float(np.trapezoid(cum_acc, rec) if hasattr(np, "trapezoid") else np.trapz(cum_acc, rec))
    n_pos = int(correct.sum())
    pval = float(stats.binomtest(n_pos, n, 0.5, alternative="greater").pvalue)
    return {
        "n": int(n),
        "sign_concordance": round(float(correct.mean()), 4),
        "sign_binom_p_1s": round(pval, 6),
        "sign_acc_recall_auc": round(sar_auc, 4),
        "recall_at_90pct_sign_acc": round(rec90, 4),
        "sign_acc_at_90pct_recall": round(sign_at_90rec, 4),
    }


def dual_gate_score_and_calls(
    pred_delta: np.ndarray,
    d_wt: np.ndarray,
    d_mut: np.ndarray,
    tau_delta: float = 0.08,
    tau_active: float = -0.05,
    parent_expr_z: Optional[np.ndarray] = None,
    tau_expr: float = -1.5,
) -> Dict[str, np.ndarray]:
    """AG2 2D Dual-Gate Caller: requires both |Delta D| > tau_delta AND max(D_WT, D_MUT) > tau_active."""
    mag = np.abs(pred_delta)
    max_act = np.maximum(d_wt, d_mut)
    act_gate = 1.0 / (1.0 + np.exp(-6.0 * (max_act - tau_active)))
    if parent_expr_z is not None:
        expr_gate = 1.0 / (1.0 + np.exp(-3.0 * (parent_expr_z - tau_expr)))
        act_gate = act_gate * expr_gate
        hard_call = (mag > tau_delta) & (max_act > tau_active) & (parent_expr_z > tau_expr)
    else:
        hard_call = (mag > tau_delta) & (max_act > tau_active)
    return {
        "dual_score": mag * act_gate,
        "single_score": mag,
        "dual_call": hard_call,
        "single_call": mag > tau_delta,
        "max_activity": max_act,
    }


def cross_context_specificity_metrics(delta_matrix_ctx_x_var: np.ndarray, tau_call: float = 0.05) -> Dict[str, np.ndarray]:
    """Classify variant breadth across contexts (Single-context / Lineage-restricted / Broad, cf. AG2 Fig. 5g)."""
    abs_m = np.abs(delta_matrix_ctx_x_var)
    n_ctx = abs_m.shape[0]
    active_cnt = (abs_m > tau_call).sum(axis=0)
    # Tau tissue-specificity index (Yanai et al.): 0 = broad housekeeping, 1 = single-context specific
    max_v = np.maximum(abs_m.max(axis=0, keepdims=True), 1e-8)
    tau_idx = ((1.0 - abs_m / max_v).sum(axis=0)) / max(n_ctx - 1, 1)
    z_ctx = (delta_matrix_ctx_x_var - delta_matrix_ctx_x_var.mean(axis=0, keepdims=True)) / (
        delta_matrix_ctx_x_var.std(axis=0, keepdims=True) + 1e-6
    )
    cls = np.where(active_cnt <= 1, "Single-Context", np.where(active_cnt <= max(2, n_ctx // 2), "Lineage-Restricted", "Broad"))
    return {"active_context_count": active_cnt, "tau_specificity": tau_idx, "context_z": z_ctx, "breadth_class": cls}


def cluster_allosteric_l2_score(delta_sites_matrix: np.ndarray, site_to_cluster: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """AG2 TraitGym-style cluster L2 propagation score & max |Delta D| across sites of a protein/cluster."""
    uniq_c = np.unique(site_to_cluster)
    l2_out = np.zeros((delta_sites_matrix.shape[0], len(uniq_c)), dtype=np.float64)
    mx_out = np.zeros((delta_sites_matrix.shape[0], len(uniq_c)), dtype=np.float64)
    for ci, c_val in enumerate(uniq_c):
        sel = site_to_cluster == c_val
        sub = delta_sites_matrix[:, sel]
        l2_out[:, ci] = np.linalg.norm(sub, axis=1)
        mx_out[:, ci] = np.max(np.abs(sub), axis=1)
    return l2_out, mx_out


def ag2_three_task_metrics(
    is_causal: Optional[np.ndarray],
    obs_delta: Optional[np.ndarray],
    pred_delta: np.ndarray,
    d_wt: Optional[np.ndarray] = None,
    d_mut: Optional[np.ndarray] = None,
    rsa_vals: Optional[np.ndarray] = None,
    tau_delta: float = 0.08,
    tau_active: float = -0.05,
) -> Dict[str, Any]:
    """Unified AG2 3-task evaluation: Causality + Sign + Magnitude + Surface/Ordered vs Buried stratification."""
    out: Dict[str, Any] = {}
    if d_wt is not None and d_mut is not None:
        dg = dual_gate_score_and_calls(pred_delta, d_wt, d_mut, tau_delta=tau_delta, tau_active=tau_active)
        dual_score = dg["dual_score"]
        mag_score = dg["single_score"]
        out["dual_gate_call_rate"] = round(float(np.mean(dg["dual_call"])), 4)
    else:
        mag_score = np.abs(pred_delta)
        dual_score = mag_score

    if is_causal is not None:
        m = np.isfinite(dual_score) & np.isfinite(is_causal)
        yt = is_causal[m].astype(int)
        ys = dual_score[m].astype(float)
        ys_raw = mag_score[m].astype(float)
        if len(np.unique(yt)) == 2:
            out["causality_auprc_dual"] = round(float(average_precision_score(yt, ys)), 4)
            out["causality_auroc_dual"] = round(float(roc_auc_score(yt, ys)), 4)
            out["causality_recall_at_90prec_dual"] = round(recall_at_precision(yt, ys, 0.90), 4)
            out["causality_recall_at_80prec_dual"] = round(recall_at_precision(yt, ys, 0.80), 4)
            out["causality_auprc_single_gate"] = round(float(average_precision_score(yt, ys_raw)), 4)

    if obs_delta is not None:
        out.update(sign_accuracy_recall_metrics(obs_delta, pred_delta))
        m = np.isfinite(obs_delta) & np.isfinite(pred_delta)
        if m.sum() >= 5 and np.std(pred_delta[m]) > 1e-12 and np.std(obs_delta[m]) > 1e-12:
            rho, p_rho = stats.spearmanr(obs_delta[m], pred_delta[m])
            pr, p_pr = stats.pearsonr(obs_delta[m], pred_delta[m])
            out["magnitude_spearman_rho"] = round(float(rho), 4)
            out["magnitude_spearman_p"] = float(p_rho)
            out["magnitude_pearson_r"] = round(float(pr), 4)
            out["magnitude_pearson_p"] = float(p_pr)
            if rsa_vals is not None:
                surf = m & (rsa_vals >= 0.25)
                bur = m & (rsa_vals < 0.25)
                if surf.sum() >= 5 and np.std(pred_delta[surf]) > 1e-12 and np.std(obs_delta[surf]) > 1e-12:
                    out["surface_rsa_ge_025_n"] = int(surf.sum())
                    out["surface_spearman_rho"] = round(float(stats.spearmanr(obs_delta[surf], pred_delta[surf])[0]), 4)
                    out["surface_sign_auc"] = sign_accuracy_recall_metrics(obs_delta[surf], pred_delta[surf])["sign_acc_recall_auc"]
                    out["surface_sign_concordance"] = round(float(((obs_delta[surf] * pred_delta[surf]) > 0).mean()), 4)
                if bur.sum() >= 5 and np.std(pred_delta[bur]) > 1e-12 and np.std(obs_delta[bur]) > 1e-12:
                    out["buried_rsa_lt_025_n"] = int(bur.sum())
                    out["buried_spearman_rho"] = round(float(stats.spearmanr(obs_delta[bur], pred_delta[bur])[0]), 4)
                    out["buried_sign_auc"] = sign_accuracy_recall_metrics(obs_delta[bur], pred_delta[bur])["sign_acc_recall_auc"]
                    out["buried_sign_concordance"] = round(float(((obs_delta[bur] * pred_delta[bur]) > 0).mean()), 4)
    return out


def ism_pssm_motif_similarity(
    ism_offsets: np.ndarray,
    ism_alt_aas: Sequence[str],
    ism_deltas: np.ndarray,
    pssm_pos_list: Sequence[int],
    pssm_row_pos_x_26: np.ndarray,
) -> Dict[str, float]:
    """Compare a site's ±7 aa Saturated ISM attribution matrix against a kinase's experimental Johnson/Yaron PSSM."""
    pos_to_j = {int(p): j for j, p in enumerate(pssm_pos_list)}
    v_ism: List[float] = []
    v_pssm: List[float] = []
    # Center ISM per offset so WT reference offset cancels cleanly
    off_means: Dict[int, float] = {}
    for off in np.unique(ism_offsets):
        if off != 0:
            off_means[int(off)] = float(np.mean(ism_deltas[ism_offsets == off]))
    for off, alt, dv in zip(ism_offsets.tolist(), ism_alt_aas, ism_deltas.tolist()):
        off_i = int(off)
        if off_i == 0 or off_i not in pos_to_j or len(alt) != 1 or not ("A" <= alt <= "Z"):
            continue
        pj = pos_to_j[off_i]
        pv = float(pssm_row_pos_x_26[pj, ord(alt) - 65])
        # Center PSSM across the 20 standard amino acids at that position
        aa20_vals = [pssm_row_pos_x_26[pj, ord(a) - 65] for a in AA20]
        pv_c = pv - float(np.mean(aa20_vals))
        iv_c = float(dv) - off_means.get(off_i, 0.0)
        if np.isfinite(pv_c) and np.isfinite(iv_c):
            v_ism.append(iv_c)
            v_pssm.append(pv_c)
    if len(v_ism) < 20 or np.std(v_ism) < 1e-12 or np.std(v_pssm) < 1e-12:
        return {"pearson_r": 0.0, "cosine_sim": 0.0, "n_entries": len(v_ism)}
    a = np.asarray(v_ism, dtype=np.float64)
    b = np.asarray(v_pssm, dtype=np.float64)
    r = float(np.corrcoef(a, b)[0, 1])
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"pearson_r": round(r, 4), "cosine_sim": round(cos, 4), "n_entries": len(v_ism)}
