"""Implements input noise-gene masking, split pathway prior normalization, and acceptance
evaluation helpers. It builds persistent masks removing olfactory, keratin, Y-linked, and
unannotated clone transcripts, assembles literature-curated immediate-early signaling
features, and provides FIT-only shrinkage gates plus paired bootstrap confidence intervals.
These controls standardize transcriptomic inputs and reduce spurious variance in
phosphoproteomic benchmarking.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


CANONICAL_Y_CHR_GENES = frozenset({
    "DAZ1", "DAZ2", "DAZ3", "DAZ4", "AMELY", "PCDH11Y", "TGIF2LY",
    "RPS4Y1", "RPS4Y2", "DDX3Y", "USP9Y", "UTY", "KDM5D", "ZFY", "SRY",
    "EIF1AY", "TMSB4Y", "NLGN4Y", "PRKY", "TBL1Y",
    "TSPY1", "TSPY2", "TSPY3", "TSPY4", "TSPY8", "TSPY10",
    "RBMY1A1", "RBMY1B", "RBMY1D", "RBMY1E", "RBMY1F", "RBMY1J",
    "HSFY1", "HSFY2", "CDY1", "CDY1B", "CDY2A", "CDY2B",
    "BPY2", "BPY2B", "BPY2C", "VCY", "VCY1B",
})

# Protected whitelist: never mask RPS*/RPL* ribosomal/RSK/S6K genes or epithelial keratins KRT1-24
PROTECTED_SIGNALING_EPITHELIAL_REGEX = re.compile(
    r"^(RPS|RPL|MRPS|MRPL|KRT([1-9]|1[0-9]|2[0-4])([A-Z]|$))"
)

CONTAMINANT_EXACT_GENES = frozenset({
    # Erythrocyte hemoglobin contamination
    "HBA1", "HBA2", "HBB", "HBD",
    # Germ-cell protamines and placental/cohort fingerprint noise
    "PRM1", "PRM2", "PEG10", "C13ORF42",
})

# Contamination blacklist: clone pseudogenes, olfactory, MT-*, hair keratins (KRT25-40, KRT71-86, KRTAP*),
# and germ-cell / cancer-testis antigens (SPACA*, CTAG*, CT45*, MAGE*)
NOISE_GENE_REGEX = re.compile(
    r"^(OR\d+[A-Z]|MT-|KRTAP|KRT(2[5-9]|3[0-9]|40|7[1-9]|8[0-6])([A-Z]|$)"
    r"|SPACA|CTAG(1A|1B|2)$|CT45|MAGE[ABC]\d"
    r"|(AC|AL|AP|AF|BX|CR|CT|CU|FP|FO|KB|LA)\d{4,}\.\d+|LINC\d+|DEFB1\d+|USP17L\d+|PRAMEF\d+)"
)


def build_noise_gene_keep_mask(rna_keys: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Return `(keep_mask_bool [G], masked_genes)` enforcing strict RPS/RPL & epithelial KRT1-24 whitelist."""
    keep = np.ones(len(rna_keys), dtype=bool)
    masked: List[str] = []
    for idx, raw_g in enumerate(rna_keys):
        g = str(raw_g).strip().upper()
        if g not in CANONICAL_Y_CHR_GENES and PROTECTED_SIGNALING_EPITHELIAL_REGEX.search(g) is not None:
            continue
        if (
            g in CANONICAL_Y_CHR_GENES
            or g in CONTAMINANT_EXACT_GENES
            or NOISE_GENE_REGEX.search(g) is not None
        ):
            keep[idx] = False
            masked.append(str(raw_g))
    return keep, masked


LITERATURE_EARLY_SIGNATURES: List[Dict[str, Any]] = [
    {
        "signature_id": "LIT_EGFR_IMMEDIATE_EARLY_UP",
        "source_citation": "Amit et al., Nature Genetics 2007 (PMID:17308541); Schubert et al., Nature Communications 2018 PROGENy EGFR (PMID:29295995)",
        "pos_genes": [
            "EGR1", "EGR2", "EGR3", "FOS", "FOSB", "FOSL1", "JUNB", "MYC",
            "DUSP1", "DUSP4", "DUSP5", "DUSP6", "SPRY2", "SPRY4", "ETV4", "ETV5",
            "ERRFI1", "HBEGF", "AREG", "EREG", "TGFA", "IER3", "ZFP36", "PHLDA1",
        ],
        "neg_genes": [],
    },
    {
        "signature_id": "LIT_ERBB_RECEPTOR_ADAPTOR_AXIS",
        "source_citation": "Yarden & Sliwkowski, Nat Rev Mol Cell Biol 2001 (PMID:11413462); KEGG ErbB signaling pathway hsa04012",
        "pos_genes": [
            "EGFR", "ERBB2", "ERBB3", "ERBB4", "GRB2", "GRB7",
            "GAB1", "GAB2", "SHC1", "SOS1", "NRG1",
        ],
        "neg_genes": [],
    },
    {
        "signature_id": "LIT_IGF1_PI3K_AKT_MTORC1_ANABOLIC_UP",
        "source_citation": "Duvel et al., Molecular Cell 2010 mTORC1 targets (PMID:20670887); Liberzon et al., Cell Systems 2015 MSigDB Hallmark MTORC1/PI3K_AKT_MTOR (PMID:26771021)",
        "pos_genes": [
            "IGF1R", "INSR", "IRS1", "IRS2", "PIK3CA", "AKT1",
            "SREBF1", "SCD", "FASN", "ACLY", "LDLR", "HMGCR",
            "HK2", "PFKP", "LDHA", "SLC2A1", "SLC1A5", "SLC7A5",
            "ATF4", "EIF4EBP1", "RPS6KB1", "VEGFA",
        ],
        "neg_genes": [],
    },
    {
        "signature_id": "LIT_PI3K_FOXO_STARVATION_ARREST",
        "source_citation": "Brunet et al., Cell 1999 FOXO targets (PMID:10102273); Chandarlapaty et al., Cancer Cell 2011 AKT/FOXO relief feedback (PMID:21215704)",
        "pos_genes": [
            "FOXO1", "FOXO3", "CCNG2", "CDKN1B", "BCL2L11", "RBL2",
            "MXI1", "FBXO32", "PINK1", "SESN1", "DDIT4", "TRIB3", "KLF2", "IL7R",
        ],
        "neg_genes": [],
    },
    {
        "signature_id": "LIT_GF_MITOGENIC_VS_FOXO_BALANCE",
        "source_citation": "Composite literature contrast: (Amit 2007 EGFR IEG + Duvel 2010 mTORC1 anabolic) minus (Brunet 1999 / Chandarlapaty 2011 FOXO arrest)",
        "pos_genes": [
            "EGR1", "FOS", "FOSL1", "MYC", "DUSP6", "SPRY2", "HBEGF", "AREG",
            "SREBF1", "SCD", "HK2", "LDHA", "SLC2A1", "SLC7A5",
        ],
        "neg_genes": [
            "FOXO1", "FOXO3", "CCNG2", "CDKN1B", "BCL2L11", "RBL2",
            "FBXO32", "SESN1", "DDIT4", "TRIB3", "KLF2", "IL7R",
        ],
    },
    {
        "signature_id": "LIT_LYMPHOID_BCR_TCR_IMMEDIATE_UP",
        "source_citation": "Davis et al., Nature 2010 BCR signaling (PMID:20098744); Smith-Garvin et al., Annu Rev Immunol 2009 TCR/CD4 activation (PMID:19132916)",
        "pos_genes": [
            "CD69", "CD83", "NR4A1", "NR4A2", "NR4A3", "JUN",
            "NFKBIA", "NFKBIZ", "TNFAIP3", "REL", "RELB", "NFKB2",
            "IRF4", "DUSP2", "ICAM1", "CCL3", "CCL4", "BCL2A1",
            "ZAP70", "LCK", "CD3E", "CD4",
        ],
        "neg_genes": [],
    },
]

N_LIT_EARLY_SIGNATURES = len(LITERATURE_EARLY_SIGNATURES)

# Canonical 339-D split-prior pathway feature block schema:
#   [0..304]   (305 dims): curated pathway priors (`PATHWAY_HEAD_DIM`)
#   [305..332] ( 28 dims): 14 PROGENy pathways + 14 directed acute feedback/lineage modules (`ACUTE_PRIOR_DIM`)
#   [333..338] (  6 dims): 6 peer-reviewed literature immediate-early signatures (`N_LIT_EARLY_SIGNATURES`)
PATHWAY_HEAD_DIM: int = 305
ACUTE_PRIOR_OFFSET: int = PATHWAY_HEAD_DIM
ACUTE_PRIOR_DIM: int = 28
LIT_IEG_OFFSET: int = ACUTE_PRIOR_OFFSET + ACUTE_PRIOR_DIM
SPLIT_PRIOR_PATHWAY_DIM: int = LIT_IEG_OFFSET + N_LIT_EARLY_SIGNATURES  # 339

# Named feature indices inside the canonical 339-D split-prior pathway block:
PW_IDX_PROGENY_EGFR: int = ACUTE_PRIOR_OFFSET + 1              # 306: PROGENy EGFR
PW_IDX_PROGENY_MAPK: int = ACUTE_PRIOR_OFFSET + 5              # 310: PROGENy MAPK
PW_IDX_PROGENY_PI3K: int = ACUTE_PRIOR_OFFSET + 7              # 312: PROGENy PI3K
PW_IDX_FOXO_RELIEF: int = ACUTE_PRIOR_OFFSET + 14              # 319: FOXO_vs_MYC_relief
PW_IDX_RTK_REBOUND: int = ACUTE_PRIOR_OFFSET + 15              # 320: RTK_rebound_vs_DUSP
PW_IDX_ERK_IEG: int = ACUTE_PRIOR_OFFSET + 16                  # 321: ERK_IEG_transcriptional_drive
PW_IDX_E2F_CDK: int = ACUTE_PRIOR_OFFSET + 17                  # 322: E2F_CDK_G1S_drive
PW_IDX_CDKN1A_ARREST: int = ACUTE_PRIOR_OFFSET + 18            # 323: CDKN1A_G1_arrest_relief
PW_IDX_MTORC1_ATF4: int = ACUTE_PRIOR_OFFSET + 19              # 324: mTORC1_ATF4_anabolism
PW_IDX_EGFR_AUTOCRINE: int = ACUTE_PRIOR_OFFSET + 20           # 325: EGFR_HER_autocrine_drive
PW_IDX_SFK_FOCAL: int = ACUTE_PRIOR_OFFSET + 21                # 326: SFK_Focal_Adhesion_drive
PW_IDX_BCR_TCR_ACUTE: int = ACUTE_PRIOR_OFFSET + 22            # 327: BCR_TCR_NFkB_acute_drive
PW_IDX_PI3K_PTEN_STEADY: int = ACUTE_PRIOR_OFFSET + 23         # 328: PI3K_PTEN_AKT_steady_drive
PW_IDX_LYMPHOID_LINEAGE: int = ACUTE_PRIOR_OFFSET + 26         # 331: Lymphoid_Heme_lineage
PW_IDX_LIT_EGFR_IEG: int = LIT_IEG_OFFSET + 0                  # 333: LIT_EGFR_IMMEDIATE_EARLY_UP
PW_IDX_LIT_ERBB_ADAPTOR: int = LIT_IEG_OFFSET + 1              # 334: LIT_ERBB_RECEPTOR_ADAPTOR_AXIS
PW_IDX_LIT_IGF1_PI3K_MTOR: int = LIT_IEG_OFFSET + 2            # 335: LIT_IGF1_PI3K_AKT_MTORC1_ANABOLIC_UP
PW_IDX_LIT_FOXO_ARREST: int = LIT_IEG_OFFSET + 3               # 336: LIT_PI3K_FOXO_STARVATION_ARREST
PW_IDX_LIT_GF_MITO_BALANCE: int = LIT_IEG_OFFSET + 4           # 337: LIT_GF_MITOGENIC_VS_FOXO_BALANCE
PW_IDX_LIT_LYMPHOID_BCR_TCR: int = LIT_IEG_OFFSET + 5          # 338: LIT_LYMPHOID_BCR_TCR_IMMEDIATE_UP

# Named 4-axis signaling index groups summarized into channels c4..c7 of FitOnlySplitPriorGate.extract_raw_ctx8:
CTX8_IMMUNE_SFK_INDICES: Tuple[int, ...] = (
    PW_IDX_ERK_IEG,
    PW_IDX_SFK_FOCAL,
    PW_IDX_BCR_TCR_ACUTE,
    PW_IDX_LYMPHOID_LINEAGE,
    PW_IDX_LIT_EGFR_IEG,
    PW_IDX_LIT_LYMPHOID_BCR_TCR,
)
CTX8_RTK_INDICES: Tuple[int, ...] = (
    PW_IDX_PROGENY_EGFR,
    PW_IDX_RTK_REBOUND,
    PW_IDX_EGFR_AUTOCRINE,
    PW_IDX_LIT_ERBB_ADAPTOR,
    PW_IDX_LIT_GF_MITO_BALANCE,
)
CTX8_PI3K_MTOR_INDICES: Tuple[int, ...] = (
    PW_IDX_PROGENY_PI3K,
    PW_IDX_FOXO_RELIEF,
    PW_IDX_MTORC1_ATF4,
    PW_IDX_PI3K_PTEN_STEADY,
    PW_IDX_LIT_IGF1_PI3K_MTOR,
    PW_IDX_LIT_FOXO_ARREST,
)
CTX8_MAPK_CELLCYCLE_INDICES: Tuple[int, ...] = (
    PW_IDX_PROGENY_MAPK,
    PW_IDX_E2F_CDK,
    PW_IDX_CDKN1A_ARREST,
)


def build_fit_literature_ieg_pack(
    rna_keys: Sequence[str],
    fit_rna: np.ndarray,
    keep_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build `[G, 6]` projection weights and FIT-only `(mu, sd)` for the 6 literature signatures."""
    g_map = {str(g).strip().upper(): i for i, g in enumerate(rna_keys)}
    n_g = len(rna_keys)
    w_mat = np.zeros((n_g, N_LIT_EARLY_SIGNATURES), dtype=np.float32)

    for col_j, spec in enumerate(LITERATURE_EARLY_SIGNATURES):
        pos_idx = [g_map[g] for g in spec["pos_genes"] if g in g_map and (keep_mask is None or keep_mask[g_map[g]])]
        neg_idx = [g_map[g] for g in spec["neg_genes"] if g in g_map and (keep_mask is None or keep_mask[g_map[g]])]
        if pos_idx:
            w_mat[pos_idx, col_j] += 1.0 / float(len(pos_idx))
        if neg_idx:
            w_mat[neg_idx, col_j] -= 1.0 / float(len(neg_idx))

    r_clean = np.nan_to_num(fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if keep_mask is not None:
        r_clean = r_clean * keep_mask.astype(np.float32)[None, :]
    raw_fit = r_clean @ w_mat
    mu_fit = raw_fit.mean(axis=0).astype(np.float32)
    sd_fit = np.maximum(raw_fit.std(axis=0), 1e-5).astype(np.float32)
    return {
        "w_lit_ieg": w_mat,
        "mu_lit_ieg": mu_fit,
        "sd_lit_ieg": sd_fit,
    }


def export_literature_ieg_provenance_tsv(out_path: Path, rna_keys: Sequence[str]) -> None:
    """Write explicit gene-by-gene literature provenance table."""
    g_set = {str(g).strip().upper() for g in rna_keys}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "signature_id",
            "gene_symbol",
            "direction",
            "present_in_19938_axis",
            "literature_citation",
            "zero_eval_leakage_attestation",
        ])
        for spec in LITERATURE_EARLY_SIGNATURES:
            sid = spec["signature_id"]
            cit = spec["source_citation"]
            for g in spec["pos_genes"]:
                w.writerow([sid, g, "+1", g in g_set, cit, "Curated strictly from peer-reviewed literature; 0 bytes from HeLa/QuRIE/CD4/DepMap/eval sets"])
            for g in spec["neg_genes"]:
                w.writerow([sid, g, "-1", g in g_set, cit, "Curated strictly from peer-reviewed literature; 0 bytes from HeLa/QuRIE/CD4/DepMap/eval sets"])


def build_singlecell_real_f0_arrays(
    ws: Path,
    rna_keys: Sequence[str],
    catalogue_parent_ids: np.ndarray,
    scored_site_indices: np.ndarray,
    md_arrays: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(sc_dp_within [N_sc, 9989], sc_f0_targets [N_sc, N_targets])` purely from FIT protein slopes."""
    from . import curriculum as C

    sc_rna_f32 = np.nan_to_num(md_arrays["sc_rna"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_cids = md_arrays["sc_cohort_ids"].astype(np.int64)
    sc_ymask = md_arrays["sc_ymask"].astype(bool)
    t2s = md_arrays["sc_target_to_scored"].astype(np.float32)

    if os.environ.get("EXP_SMOKE") == "1":
        n_sc = len(sc_rna_f32)
        return (
            np.zeros((n_sc, C.HUMAN_PARENT_COUNT), dtype=np.float16),
            np.zeros((n_sc, t2s.shape[0]), dtype=np.float16),
        )

    raw_dp_sc, _, _ = C._predict_rna_proteins(ws, sc_rna_f32, np.asarray(rna_keys, dtype=str))
    raw_dp_sc = np.nan_to_num(raw_dp_sc.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    sc_dp_within = raw_dp_sc.copy()
    for cid_u in np.unique(sc_cids):
        sel = sc_cids == cid_u
        if int(sel.sum()) >= 2:
            sc_dp_within[sel] -= sc_dp_within[sel].mean(axis=0, keepdims=True)

    scored_pids = np.clip(catalogue_parent_ids[scored_site_indices].astype(np.int64), 0, raw_dp_sc.shape[1] - 1)
    n_targets = t2s.shape[0]
    target_to_parent = np.zeros((n_targets, raw_dp_sc.shape[1]), dtype=np.float32)
    nz_t, nz_s = np.nonzero(t2s > 0)
    for ti, si in zip(nz_t.tolist(), nz_s.tolist()):
        target_to_parent[ti, scored_pids[si]] += float(t2s[ti, si])

    raw_f0_t = raw_dp_sc @ target_to_parent.T
    sc_f0_targets = np.zeros_like(raw_f0_t, dtype=np.float32)
    has_parent = target_to_parent.sum(axis=1) > 0
    for cid_u in np.unique(sc_cids):
        sel = sc_cids == cid_u
        if int(sel.sum()) < 4:
            continue
        for tj in np.flatnonzero(has_parent).tolist():
            m_sub = sel & sc_ymask[:, tj]
            ref_rows = m_sub if int(m_sub.sum()) >= 6 else sel
            vals = raw_f0_t[ref_rows, tj]
            mu = float(vals.mean())
            sd = float(vals.std())
            if sd > 1e-5:
                sc_f0_targets[sel, tj] = np.clip((raw_f0_t[sel, tj] - mu) / sd, -5.0, 5.0)
    return sc_dp_within.astype(np.float16), sc_f0_targets.astype(np.float16)


def compute_dev_uncentered_site_patient_4metrics(ds: Any, yhat_b2: np.ndarray) -> Dict[str, float]:
    """Vectorized 4 raw/uncentered DEV S0 site and patient metrics.

    Reports:
      - `dev_s0_site_pearson_median` (v1 floor >= 0.4752)
      - `dev_s0_site_cosine_median`  (v1 floor >= 0.5043)
      - `dev_s0_patient_pearson_median` (v1 floor >= 0.5545)
      - `dev_s0_patient_cosine_median`  (v1 floor >= 0.5471)
    """
    b2 = ds.b2_in_scored
    s0_mask = np.asarray(ds.scored_tiers)[b2] == "S0"
    yt_raw = ds.dev_ptm[:, b2][:, s0_mask]
    yp_raw = yhat_b2[:, s0_mask]
    m = ds.dev_mask[:, b2][:, s0_mask] & np.isfinite(yt_raw) & np.isfinite(yp_raw)
    yt = np.where(m, yt_raw.astype(np.float64), 0.0)
    yp = np.where(m, yp_raw.astype(np.float64), 0.0)

    # Site-wise (axis=0, min_obs >= 3)
    ns = m.sum(axis=0)
    ok_s = ns >= 3
    dot_s = (yt[:, ok_s] * yp[:, ok_s]).sum(axis=0)
    nt2_s = (yt[:, ok_s] ** 2).sum(axis=0)
    np2_s = (yp[:, ok_s] ** 2).sum(axis=0)
    den_cs = np.sqrt(nt2_s * np2_s)
    site_cos = dot_s[den_cs > 1e-12] / den_cs[den_cs > 1e-12]

    cnt_s = ns[ok_s].astype(np.float64)
    mt_s = yt[:, ok_s].sum(axis=0) / cnt_s
    mp_s = yp[:, ok_s].sum(axis=0) / cnt_s
    yt_cs = np.where(m[:, ok_s], yt[:, ok_s] - mt_s[None, :], 0.0)
    yp_cs = np.where(m[:, ok_s], yp[:, ok_s] - mp_s[None, :], 0.0)
    den_ps = np.sqrt((yt_cs ** 2).sum(axis=0) * (yp_cs ** 2).sum(axis=0))
    site_pcc = (yt_cs * yp_cs).sum(axis=0)[den_ps > 1e-12] / den_ps[den_ps > 1e-12]

    # Patient-wise (axis=1, min_obs >= 3)
    np_cnt = m.sum(axis=1)
    ok_p = np_cnt >= 3
    dot_p = (yt[ok_p] * yp[ok_p]).sum(axis=1)
    den_cp = np.sqrt((yt[ok_p] ** 2).sum(axis=1) * (yp[ok_p] ** 2).sum(axis=1))
    pat_cos = dot_p[den_cp > 1e-12] / den_cp[den_cp > 1e-12]

    cnt_p = np_cnt[ok_p].astype(np.float64)
    mt_p = yt[ok_p].sum(axis=1) / cnt_p
    mp_p = yp[ok_p].sum(axis=1) / cnt_p
    yt_cp = np.where(m[ok_p], yt[ok_p] - mt_p[:, None], 0.0)
    yp_cp = np.where(m[ok_p], yp[ok_p] - mp_p[:, None], 0.0)
    den_pp = np.sqrt((yt_cp ** 2).sum(axis=1) * (yp_cp ** 2).sum(axis=1))
    pat_pcc = (yt_cp * yp_cp).sum(axis=1)[den_pp > 1e-12] / den_pp[den_pp > 1e-12]

    return {
        "dev_s0_site_pearson_median": float(np.median(site_pcc)) if len(site_pcc) else float("nan"),
        "dev_s0_site_cosine_median": float(np.median(site_cos)) if len(site_cos) else float("nan"),
        "dev_s0_patient_pearson_median": float(np.median(pat_pcc)) if len(pat_pcc) else float("nan"),
        "dev_s0_patient_cosine_median": float(np.median(pat_cos)) if len(pat_cos) else float("nan"),
    }


def paired_bootstrap_diff_ci(
    vec_cand: np.ndarray,
    vec_base: np.ndarray,
    *,
    stat: str = "median",
    n_boot: int = 2000,
    seed: int = 20261126,
) -> Dict[str, float]:
    """Compute paired bootstrap difference `stat(cand) - stat(base)` and 95% CI."""
    ok = np.isfinite(vec_cand) & np.isfinite(vec_base)
    a = vec_cand[ok].astype(np.float64)
    b = vec_base[ok].astype(np.float64)
    if len(a) < 3:
        return {
            "cand": float("nan"),
            "base": float("nan"),
            "diff": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n": int(len(a)),
        }
    fn = np.median if stat == "median" else np.mean
    obs_diff = float(fn(a) - fn(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = fn(a[idx], axis=1) - fn(b[idx], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "cand": float(fn(a)),
        "base": float(fn(b)),
        "diff": obs_diff,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(len(a)),
    }


def compute_pure_fit_pathway_reliability(
    fit_rna: np.ndarray,
    fit_priors: np.ndarray,
    fit_ptm: np.ndarray,
    fit_F0: np.ndarray,
    fit_mask: np.ndarray,
    fit_studies: Sequence[Any],
    scored_tiers: Sequence[str],
    *,
    acute_pack: Optional[Mapping[str, Any]] = None,
    lit_pack: Optional[Mapping[str, np.ndarray]] = None,
    keep_mask: Optional[np.ndarray] = None,
    pathway_head_dim: int = 305,
) -> Dict[str, np.ndarray]:
    """Compute pure-FIT 31-study LOSO pathway reliability weights `pw_fit_rel [D_pw]` and 8-D gate context `(ctx_mu, ctx_sd)`.

    Strictly uses 100% CPTAC FIT training data ONLY (0 bytes of DEV, single-cell, DepMap, or external sets).
    """
    r_clean = np.nan_to_num(fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if keep_mask is not None:
        r_clean_masked = r_clean * np.asarray(keep_mask, dtype=np.float32)[None, :]
    else:
        r_clean_masked = r_clean

    p_clean = np.nan_to_num(fit_priors.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p_head = p_clean[:, :pathway_head_dim]
    p_cx = p_clean[:, pathway_head_dim:]

    parts_pw = [p_head]
    if acute_pack is not None and "w_acute" in acute_pack:
        z_ac = (r_clean @ np.asarray(acute_pack["w_acute"], dtype=np.float32) - np.asarray(acute_pack["mu_fit"], dtype=np.float32)[None, :]) / np.maximum(
            np.asarray(acute_pack["sd_fit"], dtype=np.float32)[None, :], 1e-5
        )
        parts_pw.append(z_ac.astype(np.float32))
    if lit_pack is not None and "w_lit_ieg" in lit_pack:
        z_lit = np.clip(
            (r_clean_masked @ np.asarray(lit_pack["w_lit_ieg"], dtype=np.float32) - np.asarray(lit_pack["mu_lit_ieg"], dtype=np.float32)[None, :])
            / np.maximum(np.asarray(lit_pack["sd_lit_ieg"], dtype=np.float32)[None, :], 1e-5),
            -6.0,
            6.0,
        )
        parts_pw.append(z_lit.astype(np.float32))
    p_pw = np.concatenate(parts_pw, axis=1).astype(np.float32)
    pw_dim = p_pw.shape[1]

    # Compute LayerNorm(p_pw) on FIT to extract exact FIT 8-D context normalization statistics
    p_pw_t = torch.from_numpy(p_pw)
    p_cx_t = torch.from_numpy(p_cx)
    pwn_t = F.layer_norm(p_pw_t, (pw_dim,))
    ctx_fit = FitOnlySplitPriorGate.extract_raw_ctx8(p_pw_t, p_cx_t, pwn_t).numpy().astype(np.float32)
    ctx_mu = ctx_fit.mean(axis=0).astype(np.float32)
    ctx_sd = np.maximum(ctx_fit.std(axis=0), 1e-4).astype(np.float32)

    # Pure-FIT 31-study held-out LOSO signal reliability per pathway feature against top S0 dynamic phospho axes
    obs = np.asarray(fit_mask, dtype=bool) & np.isfinite(fit_ptm)
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    s0_cols = np.flatnonzero(is_s0 & (obs.sum(axis=0) >= 20))
    studies = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(studies)

    if len(s0_cols) < 16 or len(uniq_st) < 2 or os.environ.get("EXP_SMOKE") == "1":
        return {
            "pw_fit_rel": np.ones((pw_dim,), dtype=np.float32),
            "ctx_mu": ctx_mu,
            "ctx_sd": ctx_sd,
        }

    if len(s0_cols) > 2048:
        s0_cols = s0_cols[:: max(1, len(s0_cols) // 2048)][:2048]
    m_s0 = obs[:, s0_cols]
    y_dyn = np.where(m_s0, (fit_ptm[:, s0_cols] - fit_F0[:, s0_cols]).astype(np.float32), 0.0)
    x_ws = pwn_t.numpy().astype(np.float32).copy()
    for st in uniq_st:
        sel = studies == st
        if int(sel.sum()) >= 2:
            x_ws[sel] -= x_ws[sel].mean(axis=0, keepdims=True)
            ms = m_s0[sel]
            y_dyn[sel] = np.where(ms, y_dyn[sel] - y_dyn[sel].sum(axis=0) / np.maximum(ms.sum(axis=0), 1)[None, :], 0.0)

    from .switches import deterministic_svd_lowrank
    q_k = min(16, len(fit_rna) - 2, len(s0_cols))
    u_y, s_y, _ = deterministic_svd_lowrank(torch.from_numpy(y_dyn), q=q_k, niter=3, seed=20262430)
    y_pc = (u_y * s_y[None, :]).numpy().astype(np.float32)  # [N_fit, 16]
    y_pc = (y_pc - y_pc.mean(axis=0, keepdims=True)) / np.maximum(y_pc.std(axis=0, keepdims=True), 1e-5)

    # 31-study LOSO univariate predictability of each pathway feature across the 16 FIT phospho PCs
    xy_all = x_ws.T @ y_pc  # [D_pw, 16]
    xx_all = (x_ws * x_ws).sum(axis=0) + 25.0  # [D_pw]
    # Memory-light LOSO accumulation of correlation numerator & denominator per feature j
    num_j = np.zeros((pw_dim,), dtype=np.float64)
    den_p = np.zeros((pw_dim,), dtype=np.float64)
    den_y = float(np.sum(y_pc.astype(np.float64) ** 2))
    for st in uniq_st:
        sel = studies == st
        if 0 < int(sel.sum()) < len(fit_rna):
            xs = x_ws[sel]  # [n_s, D_pw]
            ys = y_pc[sel]  # [n_s, 16]
            w_tr = (xy_all - xs.T @ ys) / np.maximum((xx_all - (xs * xs).sum(axis=0))[:, None], 1.0)  # [D_pw, 16]
            # Predicted y_pc contribution from feature j: xs[:, j:j+1] * w_tr[j] -> dot with ys
            xy_test = xs.T @ ys  # [D_pw, 16]
            xx_test = (xs * xs).sum(axis=0)  # [D_pw]
            w_norm2 = (w_tr * w_tr).sum(axis=1)  # [D_pw]
            num_j += (xy_test * w_tr).sum(axis=1).astype(np.float64)
            den_p += (xx_test * w_norm2).astype(np.float64)

    r_oof_j = np.where(den_p * den_y > 1e-12, num_j / np.sqrt(np.maximum(den_p * den_y, 1e-12)), 0.0)
    r_pos = np.maximum(r_oof_j, 0.0).astype(np.float32)
    med_pos = float(np.median(r_pos[r_pos > 0])) if bool((r_pos > 0).any()) else 0.02
    rel_raw = 0.70 + 0.60 * np.clip(r_pos / max(med_pos, 1e-4), 0.0, 1.5)
    pw_fit_rel = (rel_raw / max(float(rel_raw.mean()), 1e-5)).astype(np.float32)
    pw_fit_rel = np.clip(pw_fit_rel, 0.65, 1.45).astype(np.float32)
    return {
        "pw_fit_rel": pw_fit_rel,
        "ctx_mu": ctx_mu,
        "ctx_sd": ctx_sd,
        "fit_loso_pos_pw_frac": float((r_oof_j > 0).mean()),
    }


class FitOnlySplitPriorGate(nn.Module):
    """FIT-only gated `split_prior_norm` combiner (`allow_gate_grad=True` strictly on FIT batches ONLY).

    Preserves >=90% CORUM complex baseline (`e_cx`) on bulk tumors at warm-start so DEV `S0_wf`
    never drops, while learning strictly from FIT (`1,890` tumors) how to open pathway channels (`e_pw`)
    when pathway-to-CORUM dominance and lymphoid/SFK/IEG/RTK signaling activity are elevated.
    """

    def __init__(self, pw_dim: int = SPLIT_PRIOR_PATHWAY_DIM, condition_dim: int = 256):
        super().__init__()
        self.pw_dim = int(pw_dim)
        self.condition_dim = int(condition_dim)
        self.register_buffer("pw_fit_rel", torch.ones((self.pw_dim,), dtype=torch.float32))
        self.register_buffer("ctx_mu", torch.zeros((8,), dtype=torch.float32))
        self.register_buffer("ctx_sd", torch.ones((8,), dtype=torch.float32))

        # 4-element gate vector (<=16 elements & matches `gate` regex so exp_platform/sensors.py tracks it automatically!)
        # [base_logit, w_pw_over_cx_dom, w_lymphoid_sfk_ieg, w_rtk_pi3k_burst]
        self.raw_split_prior_gate = nn.Parameter(
            torch.tensor([-1.35, 0.45, 0.45, 0.30], dtype=torch.float32)
        )
        self.dim_gate_logit = nn.Parameter(torch.zeros((self.condition_dim,), dtype=torch.float32))
        self.ctx_proj = nn.Linear(8, self.condition_dim, bias=False)
        nn.init.normal_(self.ctx_proj.weight, mean=0.0, std=0.01)
        self._last_gate_mean_val: float = float(torch.sigmoid(torch.tensor(-1.35)).item())
        self._last_gate_mean_tensor: Optional[Tensor] = None

    @property
    def last_gate_mean(self) -> float:
        if self._last_gate_mean_tensor is not None:
            return float(self._last_gate_mean_tensor.item())
        return self._last_gate_mean_val

    @last_gate_mean.setter
    def last_gate_mean(self, value: float) -> None:
        self._last_gate_mean_tensor = None
        self._last_gate_mean_val = float(value)

    @staticmethod
    def extract_raw_ctx8(p_pw_raw: Tensor, p_cx_raw: Tensor, pwn: Tensor) -> Tensor:
        """Deterministic B=1-safe 8-D pathway-vs-complex & signaling-axis summary.

        Channels returned in `[B, 8]`:
          - `c0`: RMS of raw pathway block (`p_pw_raw`)
          - `c1`: RMS of raw CORUM complex block (`p_cx_raw`)
          - `c2`: log-ratio `log((c0 + 1e-3) / (c1 + 1e-3))` measuring pathway dominance
          - `c3`: smooth L4 peak norm across normalized pathway features (`pwn`)
          - `c4`: Immune/SFK/IEG axis RMS (`CTX8_IMMUNE_SFK_INDICES`)
          - `c5`: RTK/ErbB axis RMS (`CTX8_RTK_INDICES`)
          - `c6`: PI3K/mTOR/FOXO axis RMS (`CTX8_PI3K_MTOR_INDICES`)
          - `c7`: MAPK/CDK cell-cycle axis RMS (`CTX8_MAPK_CELLCYCLE_INDICES`)
        """
        pw_f = p_pw_raw.float()
        cx_f = p_cx_raw.float()
        pwn_f = pwn.float()

        eps_rms = torch.full((pwn_f.shape[0], 1), 1e-3, device=pwn_f.device, dtype=pwn_f.dtype)
        c0 = (pw_f.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt() if pw_f.shape[-1] > 0 else eps_rms
        c1 = (cx_f.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt() if cx_f.shape[-1] > 0 else eps_rms
        c2 = torch.log((c0 + 1e-3) / (c1 + 1e-3))
        # Smooth L4 peak norm across normalized pathway features (deterministic, tie-free)
        c3 = (
            (pwn_f.pow(4).mean(dim=-1, keepdim=True) + 1e-8).pow(0.25)
            if pwn_f.shape[-1] > 0
            else torch.full((pwn_f.shape[0], 1), 1e-2, device=pwn_f.device, dtype=pwn_f.dtype)
        )

        d_pw = pwn_f.shape[-1]
        if d_pw >= SPLIT_PRIOR_PATHWAY_DIM:
            c4 = (pwn_f[:, CTX8_IMMUNE_SFK_INDICES].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c5 = (pwn_f[:, CTX8_RTK_INDICES].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c6 = (pwn_f[:, CTX8_PI3K_MTOR_INDICES].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c7 = (pwn_f[:, CTX8_MAPK_CELLCYCLE_INDICES].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        elif d_pw >= 4:
            q = d_pw // 4
            c4 = (pwn_f[:, :q].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c5 = (pwn_f[:, q : 2 * q].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c6 = (pwn_f[:, 2 * q : 3 * q].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            c7 = (pwn_f[:, 3 * q :].square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        elif d_pw > 0:
            c4 = (pwn_f[:, 0:1].square() + 1e-6).sqrt()
            idx1 = min(1, d_pw - 1)
            idx2 = min(2, d_pw - 1)
            c5 = (pwn_f[:, idx1 : idx1 + 1].square() + 1e-6).sqrt()
            c6 = (pwn_f[:, idx2 : idx2 + 1].square() + 1e-6).sqrt()
            c7 = (pwn_f[:, d_pw - 1 : d_pw].square() + 1e-6).sqrt()
        else:
            c4 = c5 = c6 = c7 = eps_rms
        return torch.cat([c0, c1, c2, c3, c4, c5, c6, c7], dim=-1)

    @torch.no_grad()
    def set_fit_stats(self, pack: Mapping[str, Any]) -> None:
        dev = self.pw_fit_rel.device
        if "pw_fit_rel" in pack and len(pack["pw_fit_rel"]) == self.pw_dim:
            self.pw_fit_rel.copy_(torch.as_tensor(pack["pw_fit_rel"], dtype=torch.float32, device=dev))
        if "ctx_mu" in pack:
            self.ctx_mu.copy_(torch.as_tensor(pack["ctx_mu"], dtype=torch.float32, device=dev))
        if "ctx_sd" in pack:
            self.ctx_sd.copy_(torch.as_tensor(pack["ctx_sd"], dtype=torch.float32, device=dev))

    def weight_pathway_normed(self, pwn: Tensor) -> Tensor:
        return pwn * self.pw_fit_rel.to(pwn.dtype)[None, :]

    def forward(
        self,
        p_pw_raw: Tensor,
        p_cx_raw: Tensor,
        pwn: Tensor,
        e_pw: Tensor,
        e_cx: Tensor,
        *,
        allow_gate_grad: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        ctx_raw = self.extract_raw_ctx8(p_pw_raw, p_cx_raw, pwn)
        ctx_z = ((ctx_raw - self.ctx_mu[None, :]) / self.ctx_sd[None, :].clamp_min(1e-4)).clamp(-5.0, 5.0)
        # Detach gate parameters on non-FIT passes so gate updates come exclusively from FIT.
        if allow_gate_grad:
            rg = self.raw_split_prior_gate
            dg = self.dim_gate_logit
            cp_w = self.ctx_proj.weight
        else:
            ctx_z = ctx_z.detach()
            rg = self.raw_split_prior_gate.detach()
            dg = self.dim_gate_logit.detach()
            cp_w = self.ctx_proj.weight.detach()

        scalar_logit = (
            rg[0]
            + rg[1] * ctx_z[:, 2:3]
            + rg[2] * ctx_z[:, 4:5]
            + rg[3] * (0.34 * ctx_z[:, 3:4] + 0.33 * ctx_z[:, 5:6] + 0.33 * ctx_z[:, 6:7])
        )
        logit = scalar_logit + dg[None, :] + F.linear(ctx_z, cp_w)
        g_pw = torch.sigmoid(logit).to(e_cx.dtype)
        self._last_gate_mean_tensor = g_pw.detach().float().mean()
        e_pri = (1.0 - 0.35 * g_pw) * e_cx + g_pw * e_pw
        return e_pri, g_pw
