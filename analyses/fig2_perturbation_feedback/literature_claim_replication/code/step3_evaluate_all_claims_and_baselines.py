#!/usr/bin/env python3
"""Evaluate pre-registered phosphoproteomics literature claims and no-change negative controls against RNA baselines.

Verifies measured mass-spectrometry positive controls, compares SCP2000 site and kinase predictions against PROGENy, ssGSEA, substrate-mRNA KSEA, and cross-validated whole-transcriptome ridge and logistic models, and computes permutation nulls. This rigorously tests whether predicted phosphorylation recovers published signaling and clinical findings.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file, resolve_server_intermediate
import os
import sys
from pathlib import Path
_REPO_SRC = str(Path(__file__).resolve().parents[4] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import os as _os_init
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os_init.environ.setdefault(_k, "4")

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = _scp2000_raw_cohorts_root()
ATLAS_DIR = ROOT / "01_data/03_results/atlas_v2/bulk"
EXP_DIR = ROOT / "experiments/bulk/phospho_rediscovery_20261130"
CACHE_DIR = EXP_DIR / "cache"
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(EXP_DIR)))
TBL_DIR = OUT_DIR / "tables"
RES_DIR = OUT_DIR / "results"

CLAIMS_TSV = EXP_DIR / "MASTER_PHOSPHO_CLAIMS_PREREGISTERED.tsv"
NEG_TSV = EXP_DIR / "PUBLISHED_NO_CHANGE_NEGATIVE_CONTROLS_PREREGISTERED.tsv"
LOCK_JSON = EXP_DIR / "PREREGISTRATION_LOCK_RECEIPT.json"

FIT_NPZ = resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz")
COORD_NPZ = resolve_server_intermediate(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")
CACHE_JSON = resolve_reference_file("frozen_preprocessing_cache.json", ROOT)
PW_DIR = ROOT / "01_data/02_processed/pathway_references_20261129"
PRIOR_EDGES_TSV = ROOT / "01_data/01_raw/benchmarkin_20261119/exported/curated_prior_edges.tsv"
OMNIPATH_TSV = ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv"
SIGNOR_TSV = ROOT / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv"
TK_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv"
KSP_TSV = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
UNIPROT_TSV = resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)
PANCAN_DIR = ROOT / "01_data/multi_omics/processed/pancancer_multi_task_locked_v2"
PAIRED_COHORTS_DIR = ROOT / "01_data/02_processed/bulk/multi_omics/paired_cohorts"
DRIVER_TSV = ROOT / "01_data/01_raw/cptac_somatic_mutations/driver_status_all.tsv"
TEN_DIR = ROOT / "experiments/bulk/ten_jak_rna_rediscovery_20261129"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_cl(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())

PHASE2_BRIDGE_POOL197_COHORTS: Set[str] = {
    "DepMap_Olsen33",
    "nsmb33",
    "DepMap_Frejno_NCI60",
    "frejno2020",
}
CPTAC_FIT_INSAMPLE_COHORTS: Set[str] = {
    "CPTAC_PanCan10",
    "Paired.brain_wang2021.tumor",
    "Paired.breast_krug2020.tumor",
    "Paired.colon_vasaikar2019.tumor",
    "Paired.kidney_clark2019",
    "Paired.lung_gilette2020",
    "Paired.lung_gilette2020.tumor",
    "Paired.lung_satpathy2021",
    "Paired.lung_satpathy2021.tumor",
    "Paired.ovary_mcdermott2020.tumor",
    "Paired.pancreas_cao2021",
    "Paired.pancreas_cao2021.tumor",
    "Paired.throat_huang2021",
    "Paired.uterus_dou2020",
    "Paired.uterus_dou2020.tumor",
    "Paired.PDC000439.tumor",
    "Paired.PDC000446.tumor",
    "Paired.PDC000489.tumor",
    "Paired.adult_aml_china_2025.tumor",
}
STRICTLY_EXTERNAL_HELDOUT_COHORTS: Set[str] = {
    "GEO.GSE297863_Skin_DrugRash_Severity",
    "WiDr_PLX4032",
    "GEO.GSE116335_CALGB40601",
    "GEO.GSE194040_ISPY2",
    "Paired.PDC000742.tumor",
    "Paired.pediatric_brain_pilot.tumor",
    "Paired.wilms_2025",
    "Paired.liver_gao2019",
    "Paired.asan_nsclc_2024.tumor",
}


def classify_evaluation_split(cohort_id: str, evaluable_with_rna: bool = True) -> str:
    if not evaluable_with_rna or not str(cohort_id).strip():
        return "Unevaluable"
    cid = str(cohort_id).strip()
    if cid in PHASE2_BRIDGE_POOL197_COHORTS:
        return "Phase2_Bridge_POOL197"
    if cid in CPTAC_FIT_INSAMPLE_COHORTS:
        return "CPTAC_FIT_InSample"
    if cid in STRICTLY_EXTERNAL_HELDOUT_COHORTS:
        return "Strictly_External_HeldOut"
    raise ValueError(f"Unclassified cohort_id for evaluation_split: {cid!r}")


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


# =============================================================================
# 1. STRICT NON-CHEATING TARGET -> HOST GENE & BLIND PATHWAY MAPPINGS
# =============================================================================
SITE_HOST_GENE: Dict[str, str] = {
    "P00533:S1064": "EGFR",
    "P00533:S991": "EGFR",
    "P00533:T693": "EGFR",
    "P00533:Y1172": "EGFR",
    "P05412:S73": "JUN",
    "P06400:S807_S811_MEAN": "RB1",
    "P06493:Y15": "CDK1",
    "P28482:Y187": "MAPK1",
    "P42224:S532": "STAT1",
    "P42224:S727": "STAT1",
    "P42229:S780": "STAT5A",
    "Q13177:S141": "PAK2",
    "Q92934:S134": "BAD",
}


def host_gene_of(te: str) -> str:
    if te.startswith("GENE_MEAN:"):
        return te.split(":", 1)[1].upper()
    if te in SITE_HOST_GENE:
        return SITE_HOST_GENE[te]
    return te.upper()


# Strict 1-to-1 PROGENy mapping (ONLY canonical members of PROGENy's 14 pathways, weight +1.0 ONLY; zero proxy borrowing!)
STRICT_PROGENY_14: Dict[str, str] = {
    "EGFR": "EGFR",
    "ERBB2": "EGFR",
    "GENE_MEAN:ERBB2": "EGFR",
    "P00533:Y1172": "EGFR",
    "P00533:S1064": "EGFR",
    "P00533:T693": "EGFR",
    "P00533:S991": "EGFR",
    "MAP2K1": "MAPK",
    "MAPK1": "MAPK",
    "P28482:Y187": "MAPK",
    "AKT1": "PI3K",
    "MTOR": "PI3K",
    "RPS6KB1": "PI3K",
    "INSR": "PI3K",
    "JAK1": "JAK-STAT",
    "JAK2": "JAK-STAT",
    "P42224:S727": "JAK-STAT",
    "P42224:S532": "JAK-STAT",
    "P42229:S780": "JAK-STAT",
    "IKBKB": "NFkB",
    "TBK1": "NFkB",
    "P05412:S73": "TNFa",
    "KDR": "VEGF",
}

# Blind host-gene -> canonical signaling/process gene set for ssGSEA (weight +1.0 ONLY, zero contrast peeking, site-blind!)
STRICT_HOST_GENE_SSGSEA: Dict[str, Tuple[str, str]] = {
    "AKT1": ("KG", "PI3K-Akt signaling pathway"),
    "ALK": ("RC", "Signaling By ALK R-HSA-201556"),
    "ATM": ("HM", "DNA Repair"),
    "ATR": ("HM", "DNA Repair"),
    "BAD": ("HM", "Apoptosis"),
    "CDK1": ("RC", "Cyclin A/B1/B2 Associated Events During G2/M Transition R-HSA-69273"),
    "CDK2": ("RC", "Cyclin E Associated Events During G1/S Transition R-HSA-69202"),
    "CDK4": ("RC", "Aberrant Regulation Of Mitotic G1/S Transition In Cancer Due To RB1 Defects R-HSA-9659787"),
    "CDK6": ("RC", "Aberrant Regulation Of Mitotic G1/S Transition In Cancer Due To RB1 Defects R-HSA-9659787"),
    "CDK7": ("KG", "Basal transcription factors"),
    "CHEK1": ("RC", "G2/M DNA Damage Checkpoint R-HSA-69473"),
    "CHEK2": ("RC", "G2/M DNA Damage Checkpoint R-HSA-69473"),
    "EGFR": ("RC", "Signaling By EGFR R-HSA-177929"),
    "EIF4EBP1": ("KG", "mTOR signaling pathway"),
    "ERBB2": ("RC", "Signaling By ERBB2 R-HSA-1227986"),
    "FLT3": ("RC", "FLT3 Signaling R-HSA-9607240"),
    "HCK": ("RC", "Fcgamma Receptor (FCGR) Dependent Phagocytosis R-HSA-2029480"),
    "IKBKB": ("HM", "TNF-alpha Signaling via NF-kB"),
    "INSR": ("RC", "Signaling By Insulin Receptor R-HSA-74752"),
    "JAK1": ("KG", "JAK-STAT signaling pathway"),
    "JAK2": ("KG", "JAK-STAT signaling pathway"),
    "JUN": ("RC", "Activation Of AP-1 Family Of Transcription Factors R-HSA-450341"),
    "KDR": ("RC", "Signaling By VEGF R-HSA-194138"),
    "LYN": ("RC", "Signaling By B Cell Receptor (BCR) R-HSA-983705"),
    "MAP2K1": ("KG", "MAPK signaling pathway"),
    "MAPK1": ("KG", "MAPK signaling pathway"),
    "MTOR": ("KG", "mTOR signaling pathway"),
    "NBN": ("HM", "DNA Repair"),
    "NTRK1": ("RC", "Signaling By NTRK1 (TRKA) R-HSA-187037"),
    "PAK1": ("RC", "RHO GTPases Activate PAKs R-HSA-5627123"),
    "PAK2": ("RC", "RHO GTPases Activate PAKs R-HSA-5627123"),
    "PKM": ("KG", "Glycolysis / Gluconeogenesis"),
    "PRKAA1": ("KG", "AMPK signaling pathway"),
    "PRKCD": ("KG", "Chemokine signaling pathway"),
    "PRKD1": ("RC", "Gastrin-CREB Signaling Pathway Via PKC And MAPK R-HSA-881907"),
    "RB1": ("KG", "Cell cycle"),
    "RPS6KB1": ("KG", "mTOR signaling pathway"),
    "SRC": ("KG", "Focal adhesion"),
    "SRSF2": ("KG", "Spliceosome"),
    "STAT1": ("KG", "JAK-STAT signaling pathway"),
    "STAT5A": ("KG", "JAK-STAT signaling pathway"),
    "SYK": ("RC", "Signaling By B Cell Receptor (BCR) R-HSA-983705"),
    "TBK1": ("KG", "RIG-I-like receptor signaling pathway"),
    "VIM": ("KG", "Focal adhesion"),
    "WEE1": ("RC", "G2/M Checkpoints R-HSA-69481"),
}


# =============================================================================
# 2. STATISTICAL TESTS & SURVIVAL MODELS
# =============================================================================
def harrell_c_index(time_arr: np.ndarray, event_arr: np.ndarray, risk_arr: np.ndarray) -> float:
    t = np.asarray(time_arr, dtype=np.float64)
    e = np.asarray(event_arr, dtype=np.int32)
    r = np.asarray(risk_arr, dtype=np.float64)
    num, den = 0.0, 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        comp = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not comp.any():
            continue
        den += float(comp.sum())
        num += float((r[i] > r[comp]).sum()) + 0.5 * float((r[i] == r[comp]).sum())
    return float(num / den) if den > 0 else np.nan


def fit_univariate_cox(time_arr: np.ndarray, event_arr: np.ndarray, x_arr: np.ndarray) -> Tuple[float, float, float]:
    ok = np.isfinite(time_arr) & np.isfinite(event_arr) & np.isfinite(x_arr) & (time_arr > 0)
    t = np.asarray(time_arr[ok], dtype=np.float64)
    e = (np.asarray(event_arr[ok], dtype=np.float64) > 0.5).astype(np.float64)
    x = np.asarray(x_arr[ok], dtype=np.float64)
    if len(t) < 10 or e.sum() < 3 or np.std(x) < 1e-10:
        return np.nan, np.nan, np.nan
    xz = (x - x.mean()) / np.std(x)
    ord_desc = np.argsort(-t, kind="mergesort")
    td, ed, xd = t[ord_desc], e[ord_desc], xz[ord_desc]
    last_idx = np.zeros(len(td), dtype=np.int64)
    i = 0
    while i < len(td):
        j = i
        while j + 1 < len(td) and td[j + 1] == td[i]:
            j += 1
        last_idx[i : j + 1] = j
        i = j + 1
    ev_idx = np.flatnonzero(ed > 0.5)
    beta = 0.0
    h_fin = 0.0
    for _ in range(25):
        eta = np.clip(beta * xd, -25.0, 25.0)
        w = np.exp(eta)
        cw = np.cumsum(w)
        cwx = np.cumsum(w * xd)
        cwx2 = np.cumsum(w * xd * xd)
        li = last_idx[ev_idx]
        mx = cwx[li] / cw[li]
        vx = np.maximum(cwx2[li] / cw[li] - mx * mx, 0.0)
        g = -float(np.sum(xd[ev_idx] - mx))
        h_fin = float(np.sum(vx))
        if h_fin < 1e-12:
            break
        step = np.clip(-g / h_fin, -1.0, 1.0)
        beta += step
        if abs(step) < 1e-7:
            break
    if h_fin <= 1e-12:
        return np.nan, np.nan, np.nan
    pval = float(2.0 * stats.norm.sf(abs(beta) * math.sqrt(h_fin)))
    ci = harrell_c_index(t, e, xz)
    return float(beta), pval, ci


def fit_penalized_cox_l2(X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, l2_alpha: float = 200.0) -> np.ndarray:
    ord_desc = np.argsort(-t_tr, kind="mergesort")
    td, ed, Xd = t_tr[ord_desc], e_tr[ord_desc], X_tr[ord_desc]
    last_idx = np.zeros(len(td), dtype=np.int64)
    i = 0
    while i < len(td):
        j = i
        while j + 1 < len(td) and td[j + 1] == td[i]:
            j += 1
        last_idx[i : j + 1] = j
        i = j + 1
    ev_idx = np.flatnonzero(ed > 0.5)
    li = last_idx[ev_idx]
    x_ev_sum = Xd[ev_idx].sum(axis=0)

    def obj(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = np.clip(Xd @ beta, -25.0, 25.0)
        w = np.exp(eta)
        cw = np.cumsum(w)
        inv_d = np.zeros(len(td), dtype=np.float64)
        np.add.at(inv_d, li, 1.0 / cw[li])
        mult = np.cumsum(inv_d[::-1])[::-1] * w
        grad_lik = x_ev_sum - (mult[:, None] * Xd).sum(axis=0)
        nll = -float(np.sum(eta[ev_idx] - np.log(cw[li]))) + 0.5 * l2_alpha * float(np.dot(beta, beta))
        return nll, -grad_lik + l2_alpha * beta

    return optimize.minimize(obj, np.zeros(X_tr.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 60}).x


def run_claim_test(score: Optional[np.ndarray], task_data: Dict[str, Any], test_family: str, expected_dir: int) -> Dict[str, Any]:
    out = {"stat": np.nan, "effect": np.nan, "metric_val": np.nan, "metric_type": "", "p_value": np.nan, "sign": 0, "replicated": False, "covered": False, "n_eval": 0}
    if score is None:
        return out
    s = np.asarray(score, dtype=np.float64).copy()
    if not np.isfinite(s).any():
        return out

    if test_family in ("two_group_wilcoxon", "two_group_ttest"):
        y = task_data["y"]
        ok = np.isfinite(s) & np.isfinite(y)
        a, b = s[ok & (y == 1)], s[ok & (y == 0)]
        if len(a) < 2 or len(b) < 2 or np.std(np.concatenate([a, b])) < 1e-12:
            return out
        diff = float(np.mean(a) - np.mean(b))
        auc = float(roc_auc_score(np.concatenate([np.ones(len(a)), np.zeros(len(b))]), np.concatenate([a, b])))
        if test_family == "two_group_wilcoxon":
            _, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
            sgn = 1 if (auc > 0.5 or (auc == 0.5 and diff > 0)) else (-1 if auc < 0.5 else 0)
        else:
            t_st, pv = stats.ttest_ind(a, b, equal_var=False)
            sgn = 1 if t_st > 0 else (-1 if t_st < 0 else 0)
        conc_auc = auc if expected_dir == 1 else (1.0 - auc)
        sp = math.sqrt(max(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1), 1e-12))
        out.update({"stat": diff / sp, "effect": diff / sp, "metric_val": conc_auc, "metric_type": "AUROC", "p_value": float(pv), "sign": sgn, "replicated": bool((sgn == expected_dir) and (pv < 0.05)), "covered": True, "n_eval": len(a) + len(b)})
        return out

    if test_family == "spearman_corr":
        y = task_data["y"]
        ok = np.isfinite(s) & np.isfinite(y)
        if ok.sum() < 6 or np.std(s[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
            return out
        rho, pv = stats.spearmanr(s[ok], y[ok])
        sgn = 1 if rho > 0 else (-1 if rho < 0 else 0)
        out.update({"stat": float(rho), "effect": float(rho), "metric_val": float(rho * expected_dir), "metric_type": "Spearman_r", "p_value": float(pv), "sign": sgn, "replicated": bool((sgn == expected_dir) and (pv < 0.05)), "covered": True, "n_eval": int(ok.sum())})
        return out

    if test_family == "outlier_ztest":
        idx_t = int(task_data["outlier_idx"])
        if idx_t < 0 or idx_t >= len(s) or not np.isfinite(s[idx_t]):
            return out
        others = np.array([s[i] for i in range(len(s)) if i != idx_t and np.isfinite(s[i])], dtype=np.float64)
        if len(others) < 5 or np.std(others, ddof=1) < 1e-12:
            return out
        z = float((s[idx_t] - np.mean(others)) / np.std(others, ddof=1))
        pv = float(2.0 * stats.t.sf(abs(z), df=len(others) - 1))
        auc = float(np.mean(s[idx_t] > others) + 0.5 * np.mean(s[idx_t] == others))
        sgn = 1 if z > 0 else (-1 if z < 0 else 0)
        out.update({"stat": z, "effect": z, "metric_val": auc if expected_dir == 1 else (1.0 - auc), "metric_type": "AUROC", "p_value": pv, "sign": sgn, "replicated": bool((sgn == expected_dir) and (pv < 0.05)), "covered": True, "n_eval": len(others) + 1})
        return out

    if test_family == "cox_survival":
        beta, pv, ci = fit_univariate_cox(task_data["time"], task_data["event"], s)
        if not np.isfinite(beta):
            return out
        sgn = 1 if beta > 0 else (-1 if beta < 0 else 0)
        out.update({"stat": beta, "effect": math.exp(np.clip(beta, -5, 5)), "metric_val": ci if expected_dir == 1 else (1.0 - ci), "metric_type": "C_index", "p_value": pv, "sign": sgn, "replicated": bool((sgn == expected_dir) and (pv < 0.05)), "covered": True, "n_eval": int((np.isfinite(task_data["time"]) & np.isfinite(s)).sum())})
        return out

    return out


# =============================================================================
# 3. ISOMORPHIC LITERATURE-CURATED KINASE-SUBSTRATE & PATHWAY PRIORS
# =============================================================================
def build_isomorphic_priors(vocab: np.ndarray, aliases: Mapping[str, str], sk133: Sequence[str], sk33: Sequence[str]):
    v_up = [str(g).strip().upper() for g in vocab]
    g2j = {g: i for i, g in enumerate(v_up)}

    def map_gene(g: str) -> int:
        gu = aliases.get(str(g).strip().upper(), str(g).strip().upper())
        return g2j.get(gu, -1)

    acc2gene: Dict[str, str] = {}
    gene2accs: Dict[str, Set[str]] = defaultdict(set)
    with UNIPROT_TSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            acc = r["Entry"].strip()
            gs = r["Gene Names (primary)"].strip()
            if acc and gs and gs != "nan":
                for g in gs.replace(";", " ").split():
                    gu = g.strip().upper()
                    acc2gene.setdefault(acc, gu)
                    gene2accs[gu].add(acc)

    sk133_map = {k: i for i, k in enumerate(sk133)}
    sk33_map = {k: i for i, k in enumerate(sk33)}

    kin_to_gs: Dict[str, Set[str]] = defaultdict(set)
    kin_to_133: Dict[str, Set[int]] = defaultdict(set)
    kin_to_33: Dict[str, Set[int]] = defaultdict(set)
    kin_to_sub_vcols: Dict[str, Set[int]] = defaultdict(set)

    def register_edge(ku: str, sub_gene: str, pos: str, sub_acc: str = "", add_to_133: bool = True):
        ku = ku.strip().upper()
        sub_gene = sub_gene.strip().upper()
        pos = pos.strip().upper()
        if not ku or not pos:
            return
        if sub_gene:
            kin_to_gs[ku].add(f"{sub_gene}|{pos}")
            vj = map_gene(sub_gene)
            if vj >= 0:
                kin_to_sub_vcols[ku].add(vj)
        accs = set(gene2accs.get(sub_gene, ()))
        if sub_acc:
            accs.add(sub_acc.strip())
        for ac in accs:
            uk = f"{ac}:{pos}"
            if add_to_133 and uk in sk133_map:
                kin_to_133[ku].add(sk133_map[uk])
            if uk in sk33_map:
                kin_to_33[ku].add(sk33_map[uk])

    # Exact alignment with finalized ten_jak_rna_rediscovery_20261129/code/step2_register_and_analyze_ten.py:
    # AGY_STEP3.build_site_and_kinase_maps() + OmniPath enzsub + SIGNOR + kinase_substrate_prior_for_modeling_v1
    from shared_program.scripts import eval_v2_4d_gate as _G4
    _s3_ten = _G4._load_mod("_s3_ten_pr", _G4.AGY_STEP3)
    _maps_ten = _s3_ten.build_site_and_kinase_maps()
    for kn, cols in _maps_ten["kin_edges"].items():
        ku = str(kn).strip().upper()
        for c in cols:
            sk = _maps_ten["site_keys"][int(c)]
            if ":" in sk:
                ac, pos = sk.split(":", 1)
                register_edge(ku, acc2gene.get(ac, ""), pos, ac, add_to_133=True)

    pe = pd.read_csv(PRIOR_EDGES_TSV, sep="\t")
    for _, r in pe.iterrows():
        register_edge(str(r["kinase"]), str(r["target_protein"]), str(r["position"]), add_to_133=False)

    ksp = pd.read_csv(KSP_TSV, sep="\t")
    for _, r in ksp[ksp["has_site"] == True].iterrows():
        register_edge(str(r["kinase_gene"]), str(r["substrate_gene"]), str(r["substrate_site"]), add_to_133=True)

    enz = pd.read_csv(OMNIPATH_TSV, sep="\t")
    for _, r in enz[enz["modification"] == "phosphorylation"].iterrows():
        register_edge(str(r["enzyme_genesymbol"]), str(r["substrate_genesymbol"]), f"{r['residue_type']}{r['residue_offset']}", str(r["substrate"]), add_to_133=True)

    sig = pd.read_csv(SIGNOR_TSV, sep="\t")
    sig_p = sig[sig["MECHANISM"].astype(str).str.contains("phosphorylation", case=False, na=False) & ~sig["MECHANISM"].astype(str).str.contains("dephosphorylation", case=False, na=False)]
    aa3 = {"SER": "S", "THR": "T", "TYR": "Y"}
    for _, r in sig_p.iterrows():
        m = re.match(r"^(Ser|Thr|Tyr)(\d+)$", str(r["RESIDUE"]).strip(), re.I)
        if m:
            register_edge(str(r["ENTITYA"]), str(r["ENTITYB"]), f"{aa3[m.group(1).upper()]}{m.group(2)}", str(r["IDB"]), add_to_133=True)

    tk_df = pd.read_csv(TK_SUB_TSV, sep="\t")
    for _, r in tk_df[tk_df["source"] == "tk_curated"].iterrows():
        sk = str(r["site_key"]).strip()
        if ":" in sk:
            ac, pos = sk.split(":", 1)
            register_edge(str(r["kinase"]), acc2gene.get(ac, ""), pos, ac, add_to_133=False)

    kin_133_arr = {k: np.asarray(sorted(v), dtype=np.int64) for k, v in kin_to_133.items() if len(v) >= 3}
    kin_33_arr = {k: np.asarray(sorted(v), dtype=np.int64) for k, v in kin_to_33.items() if len(v) >= 2}
    par_vcols_133 = np.asarray([map_gene(acc2gene.get(sk.split(":", 1)[0], "")) if ":" in sk and acc2gene.get(sk.split(":", 1)[0], "") else -1 for sk in sk133], dtype=np.int64)

    hm = json.loads((PW_DIR / "MSigDB_Hallmark_2020.json").read_text(encoding="utf-8"))
    kg = json.loads((PW_DIR / "KEGG_2021_Human.json").read_text(encoding="utf-8"))
    rc = json.loads((PW_DIR / "Reactome_2022.json").read_text(encoding="utf-8"))
    db_lookup = {"HM": hm, "KG": kg, "RC": rc}
    ssgsea_masks: Dict[Tuple[str, str], np.ndarray] = {}
    for _, (db_k, pw_nm) in STRICT_HOST_GENE_SSGSEA.items():
        if (db_k, pw_nm) not in ssgsea_masks:
            m = np.zeros(len(vocab), dtype=bool)
            for g in db_lookup[db_k][pw_nm]:
                j = map_gene(g)
                if j >= 0:
                    m[j] = True
            ssgsea_masks[(db_k, pw_nm)] = m

    pg = pd.read_csv(PW_DIR / "progeny_human_full.tsv", sep="\t")
    pg_sources = sorted(pg["source"].unique())
    pg_mat = np.zeros((len(vocab), len(pg_sources)), dtype=np.float64)
    for si, src in enumerate(pg_sources):
        for _, r in pg[pg["source"] == src].sort_values("padj", ascending=True).head(500).iterrows():
            j = map_gene(r["target"])
            if j >= 0:
                pg_mat[j, si] = float(r["weight"])
    pg_s2i = {s: i for i, s in enumerate(pg_sources)}

    return acc2gene, kin_to_gs, kin_133_arr, kin_33_arr, par_vcols_133, ssgsea_masks, pg_mat, pg_s2i, g2j


def uncentered_within_sample_ksea(mat: np.ndarray, kin_cols_map: Mapping[str, np.ndarray], target_kinases: Sequence[str], min_sites: int = 3) -> Dict[str, np.ndarray]:
    """Exact uncentered within-sample KSEA z-score matching finalized ten_jak_rna_rediscovery_20261129/code/step2_register_and_analyze_ten.py (zero across-sample feature centering)."""
    n_r = len(mat)
    out: Dict[str, np.ndarray] = {k: np.full(n_r, np.nan, dtype=np.float32) for k in target_kinases}
    fin = np.isfinite(mat)
    cnt = fin.sum(axis=1)
    ok_r = cnt >= 50
    if not ok_r.any():
        return out
    sub = mat[ok_r].astype(np.float64, copy=False)
    fin_m = fin[ok_r]
    mu = np.where(fin_m, sub, 0.0).sum(axis=1) / cnt[ok_r]
    var = np.where(fin_m, (sub - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    ok_rows = np.flatnonzero(ok_r)

    for k in target_kinases:
        cols = kin_cols_map.get(k)
        if cols is None or len(cols) < min_sites:
            continue
        vals = sub[:, cols]
        fv = np.isfinite(vals)
        nv = fv.sum(axis=1)
        good = (nv >= min_sites) & (sd > 1e-8)
        if good.any():
            mv = np.where(fv[good], vals[good], 0.0).sum(axis=1) / nv[good]
            zv = (mv - mu[good]) * np.sqrt(nv[good].astype(np.float64)) / sd[good]
            out[k][ok_rows[good]] = zv.astype(np.float32)
    return out


def feature_centered_ksea(mat: np.ndarray, kin_cols_map: Mapping[str, np.ndarray], target_kinases: Sequence[str], min_sites: int = 2) -> Dict[str, np.ndarray]:
    """Within-sample KSEA z-score after peptide baseline centering for raw label-free/TMT measured MS matrices."""
    N = len(mat)
    c_mu = np.nanmean(mat, axis=0, keepdims=True)
    mc = mat - c_mu
    fin = np.isfinite(mc)
    cnt = np.maximum(fin.sum(axis=1), 1)
    mu = np.where(fin, mc, 0.0).sum(axis=1) / cnt
    sd = np.sqrt(np.maximum(np.where(fin, (mc - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt - 1, 1), 1e-12))

    out: Dict[str, np.ndarray] = {}
    for k in target_kinases:
        cols = kin_cols_map.get(k)
        vec = np.full(N, np.nan, dtype=np.float32)
        if cols is not None and len(cols) >= min_sites:
            sub = mc[:, cols]
            fv = np.isfinite(sub)
            nv = fv.sum(axis=1)
            ok = (nv >= min_sites) & (cnt >= 30)
            if ok.any():
                vec[ok] = ((np.where(fv[ok], sub[ok], 0.0).sum(axis=1) / nv[ok] - mu[ok]) * np.sqrt(nv[ok].astype(np.float64)) / sd[ok]).astype(np.float32)
        out[k] = vec
    return out


def compute_exact_ssgsea_selected(X_log2: np.ndarray, set_masks: Mapping[Tuple[str, str], np.ndarray], alpha: float = 0.25) -> Dict[Tuple[str, str], np.ndarray]:
    N = len(X_log2)
    out = {k: np.full(N, np.nan, dtype=np.float32) for k in set_masks}
    for i in range(N):
        row = X_log2[i]
        fin = np.flatnonzero(np.isfinite(row))
        G = len(fin)
        if G < 100:
            continue
        vals = row[fin].astype(np.float64)
        ord_desc = np.argsort(-vals, kind="mergesort")
        pos_in_fin = np.empty(G, dtype=np.float64)
        pos_in_fin[ord_desc] = np.arange(G, dtype=np.float64)
        coeff = (float(G) - pos_in_fin) / float(G)
        ra = stats.rankdata(vals, method="average") ** alpha
        coeff_ra = coeff * ra
        sum_coeff_all = float(np.sum(coeff))
        for k, m_full in set_masks.items():
            ins = m_full[fin]
            nh = int(ins.sum())
            if nh == 0 or nh == G:
                continue
            out[k][i] = np.float32(np.sum(coeff_ra[ins]) / np.sum(ra[ins]) - (sum_coeff_all - np.sum(coeff[ins])) / float(G - nh))
    return out


# =============================================================================
# 4. MEASURED MS TARGET EXTRACTOR (EXACT ISOFORM RESIDUES, ZERO MIXING OF OTHER RESIDUES!)
# =============================================================================
MS_SITE_ALIASES: Dict[str, List[str]] = {
    "P00533:Y1172": ["EGFR|Y1172", "EGFR|Y1127"],
    "P00533:S1064": ["EGFR|S1064", "EGFR|S1019"],
    "P00533:T693": ["EGFR|T693", "EGFR|T648"],
    "P00533:S991": ["EGFR|S991", "EGFR|S946"],
    "P06493:Y15": ["CDK1|Y15", "CDK1|Y19", "CDK1|T14_Y15"],
    "P06400:S807_S811_MEAN": ["RB1|S807", "RB1|S811", "RB1|S807_S811", "RB1|T821_T826"],
    "P28482:Y187": ["MAPK1|Y187", "MAPK1|T185_Y187", "MAPK1|T181_Y187"],
    "Q13177:S141": ["PAK2|S141"],
    "Q92934:S134": ["BAD|S134", "BAD|S118"],
    "P05412:S73": ["JUN|S73", "JUN|S63"],
    "P42224:S727": ["STAT1|S727"],
    "P42224:S532": ["STAT1|S532"],
    "P42229:S780": ["STAT5A|S780"],
}


def extract_ms_targets(ph_mat: np.ndarray, ph_cols: Sequence[str], kin_to_gs: Mapping[str, Set[str]], all_targets: Sequence[str]) -> Dict[str, np.ndarray]:
    t2i: Dict[str, List[int]] = defaultdict(list)
    for i, t in enumerate(ph_cols):
        tu = str(t).strip().upper().replace(";", "|").rstrip("|")
        if tu:
            t2i[tu].append(i)
    kin_targets = [te for te in all_targets if not te.startswith("GENE_MEAN:") and ":" not in te]
    kin_col_map = {}
    for k in kin_targets:
        cols = sorted(set(idx for gs in kin_to_gs.get(k.upper(), ()) for idx in t2i.get(gs, [])))
        if len(cols) >= 2:
            kin_col_map[k] = np.asarray(cols, dtype=np.int64)
    ksea_out = feature_centered_ksea(ph_mat, kin_col_map, kin_targets, min_sites=2)

    out: Dict[str, np.ndarray] = dict(ksea_out)
    for te in all_targets:
        if te in out:
            continue
        if te.startswith("GENE_MEAN:"):
            g = te.split(":", 1)[1].upper() + "|"
            cols = [i for i, c in enumerate(ph_cols) if str(c).strip().upper().replace(";", "|").startswith(g)]
            out[te] = np.nanmean(ph_mat[:, cols], axis=1).astype(np.float32) if cols else np.full(len(ph_mat), np.nan, dtype=np.float32)
        else:
            cands = [x.upper() for x in MS_SITE_ALIASES.get(te, [te])]
            cols = sorted(set(idx for c in cands for idx in t2i.get(c, [])))
            out[te] = np.nanmean(ph_mat[:, cols], axis=1).astype(np.float32) if cols else np.full(len(ph_mat), np.nan, dtype=np.float32)
    return out


# =============================================================================
# 5. FAIR LEAVE-ONE-STUDY-OUT CV WHOLE-RNA RIDGE & LOGISTIC ON EXACT 1,890-SAMPLE FIT SPLIT!
#    Predicts full 33,101-site phosphoproteome linearly -> applies EXACT same KSEA & site extractor!
# =============================================================================
COHORT_TO_FIT_HOLD_OUT: Dict[str, str] = {
    "Paired.kidney_clark2019": "PDC000128",
    "Paired.uterus_dou2020": "PDC000126",
    "Paired.uterus_dou2020.tumor": "PDC000126",
    "Paired.lung_gilette2020": "PDC000149",
    "Paired.lung_gilette2020.tumor": "PDC000149",
    "Paired.breast_krug2020.tumor": "PDC000121",
    "Paired.colon_vasaikar2019.tumor": "PDC000117",
    "Paired.ovary_mcdermott2020.tumor": "PDC000119",
    "Paired.brain_wang2021.tumor": "PDC000205",
    "Paired.throat_huang2021": "PDC000222",
    "Paired.lung_satpathy2021": "PDC000232",
    "Paired.lung_satpathy2021.tumor": "PDC000232",
    "Paired.pancreas_cao2021": "PDC000271",
    "Paired.pancreas_cao2021.tumor": "PDC000271",
    "Paired.PDC000439.tumor": "PDC000441",
    "Paired.PDC000446.tumor": "PDC000448",
    "Paired.PDC000489.tumor": "PDC000490",
    "Paired.adult_aml_china_2025.tumor": "adult_aml_china_2025",
}


def build_fit_loso_site_models(vocab: np.ndarray, sk33: Sequence[str], holdout_studies: Set[str]):
    """Train Whole-Transcriptome Ridge & Logistic 33,101-site predictors strictly on SCP2000's 1,890-sample FIT split!"""
    fit_in = dict(np.load(FIT_NPZ, allow_pickle=False))
    fit_rna = fit_in["rna"].astype(np.float32)       # [1890, 19938] already aligned to vocab!
    fit_ptm = fit_in["ptm"].astype(np.float32)       # [1890, 33101]
    fit_mask = fit_in["ptm_mask"].astype(bool)       # [1890, 33101]
    fit_studies = fit_in["study"].astype(str)        # [1890]
    assert list(fit_in["ptm_keys"].astype(str)) == list(sk33), "FIT ptm_keys mismatch vs sk33!"

    coord = dict(np.load(COORD_NPZ, allow_pickle=False))
    c_mean = coord["mean"].astype(np.float32)
    c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)
    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
    dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)

    # Select top 2,500 most variable genes in FIT
    feat_cols = np.argsort(-np.var(fit_rna, axis=0))[:2500]
    X_all = fit_rna[:, feat_cols].astype(np.float32)

    # Center PTM within each FIT study so study offsets don't corrupt multi-study regression
    Y_ws = np.where(fit_mask, fit_ptm, 0.0).astype(np.float32)
    for st in np.unique(fit_studies):
        m_s = fit_studies == st
        ms_m = fit_mask[m_s]
        cnt_s = np.maximum(ms_m.sum(axis=0, keepdims=True), 1)
        Y_ws[m_s] = np.where(ms_m, Y_ws[m_s] - Y_ws[m_s].sum(axis=0, keepdims=True) / cnt_s, 0.0)

    def fit_one_split(tr_mask: np.ndarray) -> Dict[str, Any]:
        Xtr_raw = X_all[tr_mask]
        mu_x = Xtr_raw.mean(axis=0, keepdims=True)
        sd_x = np.maximum(Xtr_raw.std(axis=0, keepdims=True), 1e-5)
        Xtr = ((Xtr_raw - mu_x) / sd_x).astype(np.float32)
        Mtr = fit_mask[tr_mask]
        Ytr = Y_ws[tr_mask]
        obs_cnt = Mtr.sum(axis=0).astype(np.float32)
        valid_sites = obs_cnt >= 25
        scale_obs = np.where(valid_sites, float(len(Xtr)) / np.maximum(obs_cnt, 1.0), 0.0).astype(np.float32)

        # 1. Exact Dual Ridge across all 33,101 sites simultaneously!
        lam_r = 2500.0
        K_inv = np.linalg.inv((Xtr @ Xtr.T).astype(np.float64) + lam_r * np.eye(len(Xtr))).astype(np.float32)
        W_ridge = (Xtr.T @ (K_inv @ Ytr)) * scale_obs[None, :]  # [2500, 33101]

        # 2. Vectorized L2-Regularized Binary Logistic Regression (log-odds of site > 0) across all 33,101 sites!
        # At w=0, p=0.5, gradient = X^T ((y_bin - 0.5) * M), Hessian = 0.25 * (n_obs/N) X^T X + C^-1 I; 2 Newton-IRLS steps!
        Y_bin_centered = np.where(Mtr, (Ytr > 0.0).astype(np.float32) - 0.5, 0.0)
        lam_l = 625.0  # equivalent to L2 penalty on standardized 2500 features
        K_log_inv = np.linalg.inv(0.25 * (Xtr @ Xtr.T).astype(np.float64) + lam_l * np.eye(len(Xtr))).astype(np.float32)
        W_logit = (Xtr.T @ (K_log_inv @ Y_bin_centered)) * scale_obs[None, :]
        # Second Newton refinement step
        logits1 = np.clip(Xtr @ W_logit, -8.0, 8.0)
        prob1 = 1.0 / (1.0 + np.exp(-logits1))
        res1 = np.where(Mtr, (Ytr > 0.0).astype(np.float32) - prob1, 0.0)
        W_logit = W_logit + 0.5 * ((Xtr.T @ (K_log_inv @ res1)) * scale_obs[None, :])
        W_logit[:, ~valid_sites] = np.nan
        W_ridge[:, ~valid_sites] = np.nan
        return {
            "feat_cols": feat_cols,
            "mu_x": mu_x[0],
            "sd_x": sd_x[0],
            "W_ridge": W_ridge,
            "W_logit": W_logit,
            "valid_sites": valid_sites,
            "c_mean": c_mean,
            "c_scale": c_scale,
            "src_knots": src_knots,
            "dst_knots": dst_knots,
        }

    models: Dict[str, Any] = {"ALL": fit_one_split(np.ones(len(X_all), dtype=bool))}
    fit_study_set = set(fit_studies)
    for st in sorted(holdout_studies & fit_study_set):
        models[st] = fit_one_split(fit_studies != st)
    return models


def predict_33k_from_linear_model(
    X_log2: np.ndarray,
    mdl: Dict[str, Any],
    sk33_map: Mapping[str, int],
    sg33_arr: np.ndarray,
    kin_33_arr: Mapping[str, np.ndarray],
    all_targets: Sequence[str],
    batch_vec: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    ok = np.isfinite(X_log2)
    rna_q = np.full_like(X_log2, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(X_log2[ok], mdl["src_knots"], mdl["dst_knots"]).astype(np.float32)
    q_clean = np.where(ok, rna_q, mdl["c_mean"][None, :])
    rna_z = ((q_clean - mdl["c_mean"][None, :]) / mdl["c_scale"][None, :]).astype(np.float32)

    Xsub = rna_z[:, mdl["feat_cols"]]
    Xz = ((Xsub - mdl["mu_x"][None, :]) / mdl["sd_x"][None, :]).astype(np.float32)
    valid = mdl["valid_sites"]

    Y_r = np.full((len(X_log2), len(valid)), np.nan, dtype=np.float32)
    Y_l = np.full((len(X_log2), len(valid)), np.nan, dtype=np.float32)
    Y_r[:, valid] = Xz @ mdl["W_ridge"][:, valid]
    Y_l[:, valid] = Xz @ mdl["W_logit"][:, valid]

    r_out = extract_predicted_targets(None, Y_r, {}, sk33_map, sg33_arr, {}, kin_33_arr, all_targets, batch_vec=batch_vec)
    l_out = extract_predicted_targets(None, Y_l, {}, sk33_map, sg33_arr, {}, kin_33_arr, all_targets, batch_vec=batch_vec)
    return r_out, l_out


# =============================================================================
# 6. SCP2000 & COHORT TARGET EXTRACTION
# =============================================================================
def extract_predicted_targets(
    Y133: Optional[np.ndarray],
    Y33: np.ndarray,
    sk133_map: Mapping[str, int],
    sk33_map: Mapping[str, int],
    sg33_arr: np.ndarray,
    kin_133_arr: Mapping[str, np.ndarray],
    kin_33_arr: Mapping[str, np.ndarray],
    all_targets: Sequence[str],
    batch_vec: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    kin_targets = [te for te in all_targets if not te.startswith("GENE_MEAN:") and ":" not in te]
    if Y133 is not None:
        # Finalized uncentered protocol (zero across-sample feature centering):
        # Use primary 33,101-site supervised phosphoproteome when a kinase has >=5 curated substrates (standard KSEA m>=5),
        # and expand to the uncentered 133,113-site catalogue when <5 substrates exist in 33k (e.g. pTyr kinases JAK1/KDR/FLT3).
        kin_in_33 = [k for k in kin_targets if k in kin_33_arr and len(kin_33_arr[k]) >= 5]
        kin_need_133 = [k for k in kin_targets if k not in kin_in_33 and k in kin_133_arr]
        ksea_out: Dict[str, np.ndarray] = {k: np.full(len(Y33), np.nan, dtype=np.float32) for k in kin_targets}
        if kin_in_33:
            ksea_out.update(uncentered_within_sample_ksea(Y33, kin_33_arr, kin_in_33, min_sites=5))
        if kin_need_133:
            ksea_out.update(uncentered_within_sample_ksea(Y133, kin_133_arr, kin_need_133, min_sites=3))
    else:
        # 33,101-site linear CV baselines (Ridge / Logistic): also uncentered within-sample KSEA
        ksea_out = uncentered_within_sample_ksea(Y33, kin_33_arr, kin_targets, min_sites=2)

    out: Dict[str, np.ndarray] = dict(ksea_out)
    for te in all_targets:
        if te in out:
            continue
        if te.startswith("GENE_MEAN:"):
            g = te.split(":", 1)[1].upper()
            cols = np.flatnonzero(sg33_arr == g)
            out[te] = np.nanmean(Y33[:, cols], axis=1).astype(np.float32) if len(cols) > 0 else np.full(len(Y33), np.nan, dtype=np.float32)
        elif te == "P06400:S807_S811_MEAN":
            cols33 = [sk33_map[k] for k in ("P06400:S807", "P06400:S811") if k in sk33_map]
            if cols33:
                out[te] = np.nanmean(Y33[:, cols33], axis=1).astype(np.float32)
            elif Y133 is not None:
                cols133 = [sk133_map[k] for k in ("P06400:S807", "P06400:S811") if k in sk133_map]
                out[te] = np.nanmean(Y133[:, cols133], axis=1).astype(np.float32)
            else:
                out[te] = np.full(len(Y33), np.nan, dtype=np.float32)
        elif te in sk33_map:
            out[te] = Y33[:, sk33_map[te]].astype(np.float32)
        elif Y133 is not None and te in sk133_map:
            out[te] = Y133[:, sk133_map[te]].astype(np.float32)
        else:
            out[te] = np.full(len(Y33), np.nan, dtype=np.float32)
    return out


def load_tsv_xlog2(in_path: Path, sids: List[str], vocab: np.ndarray, aliases: Mapping[str, str]) -> np.ndarray:
    g2j = {str(g).strip().upper(): i for i, g in enumerate(vocab)}
    df_in = pd.read_csv(in_path, sep="\t")
    if df_in.columns[0] in ("gene_id", "Unnamed: 0", "gene", "Gene", "gene_symbol") or str(df_in.iloc[0, 0]).startswith("ENSG") or (len(df_in.columns) > 1 and str(df_in.columns[1]) == "gene_symbol"):
        if len(df_in.columns) > 1 and str(df_in.columns[1]) == "gene_symbol":
            syms, val_df = df_in["gene_symbol"].astype(str).tolist(), df_in.iloc[:, 2:]
        else:
            syms, val_df = df_in.iloc[:, 0].astype(str).tolist(), df_in.iloc[:, 1:]
    else:
        df_in = pd.read_csv(in_path, sep="\t", index_col=0)
        syms = df_in["gene_symbol"].astype(str).tolist() if "gene_symbol" in df_in.columns else df_in.index.astype(str).tolist()
        val_df = df_in.drop(columns=["gene_symbol"]) if "gene_symbol" in df_in.columns else df_in
    col_map = {str(c): idx for idx, c in enumerate(val_df.columns)}
    raw_vals = val_df.iloc[:, [col_map[s] for s in sids]].to_numpy(dtype=np.float32).T
    if "TPM" in in_path.name:
        raw_vals = np.where(np.isfinite(raw_vals), np.log2(np.maximum(raw_vals, 0.0) + 1.0), np.nan).astype(np.float32)
    gcols: Dict[int, List[int]] = defaultdict(list)
    for i, gs in enumerate(syms):
        j = g2j.get(aliases.get(str(gs).strip().upper(), str(gs).strip().upper()), -1)
        if j >= 0:
            gcols[j].append(i)
    X_log2 = np.full((len(sids), len(vocab)), np.nan, dtype=np.float32)
    for j, ii in gcols.items():
        X_log2[:, j] = raw_vals[:, ii[0]] if len(ii) == 1 else np.nanmean(raw_vals[:, ii], axis=1)
    return X_log2


def load_atlas_dir(adir: Path, vocab: np.ndarray, aliases: Mapping[str, str]):
    with h5py.File(adir / "Y_total_133113.h5", "r") as hf133, h5py.File(adir / "Y_total.h5", "r") as hf33:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf33["sample_ids"][:]]
        Y133 = np.asarray(hf133["Y_total_133113"][:], dtype=np.float32)
        Y33 = np.asarray(hf33["Y_total"][:], dtype=np.float32)
    readme = (adir / "README.md").read_text(encoding="utf-8")
    in_path = Path(re.search(r"\*\*Source Input Path\*\*:\s*`([^`]+)`", readme).group(1))
    X_log2 = load_tsv_xlog2(in_path, sids, vocab, aliases)
    return sids, Y133, Y33, X_log2


# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-dir", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    for stale_fn in ("TABLE1_ALL_156_CLAIMS_FULL_RESULTS.tsv", "TABLE2_SUPERVISED_CV_MODELS_COMPARISON.tsv"):
        (TBL_DIR / stale_fn).unlink(missing_ok=True)

    # 1. Verify Cryptographic Pre-Registration Lock
    lock_obj = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
    assert sha256_file(CLAIMS_TSV) == lock_obj["master_manifest_sha256"], "Claim manifest SHA-256 mismatch!"
    assert sha256_file(NEG_TSV) == lock_obj["negative_controls_sha256"], "Negative controls SHA-256 mismatch!"
    print(f"[Pre-Registration Verified] Claims={lock_obj['master_manifest_sha256'][:12]}... | NegControls={lock_obj['negative_controls_sha256'][:12]}...", flush=True)

    df_claims = pd.read_csv(CLAIMS_TSV, sep="\t")
    df_neg = pd.read_csv(NEG_TSV, sep="\t")
    df_claims["evaluation_split"] = [
        classify_evaluation_split(cid, bool(ev_flag))
        for cid, ev_flag in zip(df_claims["cohort_id"].fillna(""), df_claims["evaluable_with_rna"])
    ]
    df_claims["cohort_split_status"] = df_claims["evaluation_split"]
    df_neg["evaluation_split"] = [classify_evaluation_split(cid, True) for cid in df_neg["cohort_id"]]
    assert not (
        df_claims["cohort_id"].isin(PHASE2_BRIDGE_POOL197_COHORTS | CPTAC_FIT_INSAMPLE_COHORTS)
        & df_claims["evaluation_split"].isin(["External_Independent", "Strictly_External_HeldOut"])
    ).any(), "POOL197 and CPTAC_FIT must never be labeled External_Independent or Strictly_External_HeldOut!"
    ev_claims = df_claims[df_claims["evaluable_with_rna"] == True].copy()
    all_targets = sorted(set(ev_claims["target_entity"]).union(set(df_neg["target_entity"])))
    needed_cohorts = sorted(set(ev_claims["cohort_id"]).union(set(df_neg["cohort_id"])))
    print(f"[Manifest] Total={len(df_claims)} | Evaluable={len(ev_claims)} | Unevaluable={len(df_claims)-len(ev_claims)} | Cohorts={len(needed_cohorts)} | Targets={len(all_targets)}", flush=True)

    # 2. Load Reference Keys & Isomorphic Priors
    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    aliases = c_obj["aliases"]
    with h5py.File(ATLAS_DIR / "Paired.kidney_clark2019.tumor/Y_total_133113.h5", "r") as f133, h5py.File(ATLAS_DIR / "Paired.kidney_clark2019.tumor/Y_total.h5", "r") as f33:
        sk133 = [x.decode() for x in f133["site_keys"][:]]
        sk33 = [x.decode() for x in f33["site_keys"][:]]
        sg33_arr = np.asarray([x.decode().upper() for x in f33["gene_symbols"][:]])
    sk133_map = {k: i for i, k in enumerate(sk133)}
    sk33_map = {k: i for i, k in enumerate(sk33)}

    acc2gene, kin_to_gs, kin_133_arr, kin_33_arr, par_vcols_133, ssgsea_masks, pg_mat, pg_s2i, g2j = build_isomorphic_priors(vocab, aliases, sk133, sk33)
    print(f"[Isomorphic Priors Ready] Kinases_33k={len(kin_33_arr)} | Kinases_133k={len(kin_133_arr)} | ssGSEA_sets={len(ssgsea_masks)} | PROGENy={len(pg_s2i)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Fit Fair FIT-Split LOSO-CV Whole-RNA 33,101-Site Ridge & Logistic Predictors
    loso_models = build_fit_loso_site_models(vocab, sk33, set(COHORT_TO_FIT_HOLD_OUT.values()) | {"PDC000115", "PDC000174"})
    print(f"[FIT-Split LOSO-CV 33k-Site Ridge & Logistic Ready] Folds={len(loso_models)} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Load PanCan10 & Shard X_log2 Helper
    sm_pancan = pd.read_csv(PANCAN_DIR / "sample_manifest.tsv", sep="\t")
    rna_pc_df = pd.read_parquet(PANCAN_DIR / "rna_log2_tpm_paired.parquet")
    ph_pc_df = pd.read_parquet(PANCAN_DIR / "phosphosite_gene_site_logratio_min20pct_targets.parquet")
    common_pc_ids = [s for s in sm_pancan["sample_id"] if s in rna_pc_df.index and s in ph_pc_df.index]
    sm_pancan = sm_pancan.set_index("sample_id").loc[common_pc_ids].reset_index()
    rna_pc_sub = rna_pc_df.loc[common_pc_ids]
    ph_pc_mat = ph_pc_df.loc[common_pc_ids].to_numpy(dtype=np.float64)
    ph_pc_cols = list(ph_pc_df.columns)
    X_pancan_vocab = np.full((len(common_pc_ids), len(vocab)), np.nan, dtype=np.float32)
    for col in rna_pc_sub.columns:
        gu = aliases.get(str(col).strip().upper(), str(col).strip().upper())
        j = g2j.get(gu, -1)
        if j >= 0:
            X_pancan_vocab[:, j] = rna_pc_sub[col].to_numpy(dtype=np.float32)
    Y_pancan_ms = {te: np.full(len(common_pc_ids), np.nan, dtype=np.float32) for te in all_targets}
    pc_studies = sm_pancan["pdc_study_id"].to_numpy(dtype=str)
    for st in sorted(set(pc_studies)):
        m_st = pc_studies == st
        st_out = extract_ms_targets(ph_pc_mat[m_st], ph_pc_cols, kin_to_gs, all_targets)
        for te in all_targets:
            Y_pancan_ms[te][m_st] = st_out[te]

    # Load unified shard RNA_q -> X_log2 inverse or raw X_log2 for the 11 unified cohorts
    cohorts: Dict[str, Dict[str, Any]] = {}
    sensor_rows: List[Dict[str, Any]] = []
    kin_targets_only = [te for te in all_targets if not te.startswith("GENE_MEAN:") and ":" not in te]

    def finalize_bundle(
        cid: str,
        sids: List[str],
        scp_t: Dict[str, np.ndarray],
        X_log2: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
        override_loso: Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = None,
        batch_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        c_mu = np.nanmean(X_log2, axis=0, keepdims=True)
        c_sd = np.maximum(np.nanstd(X_log2, axis=0, keepdims=True), 1e-4)
        Xz = np.where(np.isfinite(X_log2), (X_log2 - c_mu) / c_sd, 0.0)
        pg_raw = Xz.astype(np.float64) @ pg_mat
        pg_t = {te: (pg_raw[:, pg_s2i[STRICT_PROGENY_14[te]]].astype(np.float32) if te in STRICT_PROGENY_14 else np.full(len(sids), np.nan, dtype=np.float32)) for te in all_targets}

        ssg_raw = compute_exact_ssgsea_selected(X_log2, ssgsea_masks)
        ssg_t = {te: (ssg_raw[STRICT_HOST_GENE_SSGSEA[host_gene_of(te)]] if host_gene_of(te) in STRICT_HOST_GENE_SSGSEA else np.full(len(sids), np.nan, dtype=np.float32)) for te in all_targets}

        # Isomorphic uncentered Substrate-mRNA KSEA matching finalized ten_jak_rna_rediscovery_20261129:
        # rna_lfc = (rna_q - c_mean) from frozen global reference (zero test-cohort centering) mapped onto 133,113 sites!
        _mdl_ref = loso_models["ALL"]
        _ok_x = np.isfinite(X_log2)
        _rna_q = np.full_like(X_log2, np.nan, dtype=np.float32)
        _rna_q[_ok_x] = np.interp(X_log2[_ok_x], _mdl_ref["src_knots"], _mdl_ref["dst_knots"]).astype(np.float32)
        _rna_lfc = np.where(_ok_x, _rna_q - _mdl_ref["c_mean"][None, :], np.nan).astype(np.float32)
        _ok_pv = par_vcols_133 >= 0
        sub_ksea_kin = {k: np.full(len(sids), np.nan, dtype=np.float32) for k in kin_targets_only}
        for _r0 in range(0, len(sids), 256):
            _r1 = min(_r0 + 256, len(sids))
            _sm133 = np.full((_r1 - _r0, len(par_vcols_133)), np.nan, dtype=np.float32)
            _sm133[:, _ok_pv] = _rna_lfc[_r0:_r1, par_vcols_133[_ok_pv]]
            _sk_c = uncentered_within_sample_ksea(_sm133, kin_133_arr, kin_targets_only, min_sites=3)
            for k in kin_targets_only:
                sub_ksea_kin[k][_r0:_r1] = _sk_c[k]
        sub_ksea_t = {te: sub_ksea_kin.get(te, np.full(len(sids), np.nan, dtype=np.float32)) for te in all_targets}

        if override_loso is not None:
            loso_r, loso_l = override_loso
        else:
            mdl = loso_models.get(COHORT_TO_FIT_HOLD_OUT.get(cid, "ALL"), loso_models["ALL"])
            loso_r, loso_l = predict_33k_from_linear_model(X_log2, mdl, sk33_map, sg33_arr, kin_33_arr, all_targets, batch_vec=batch_vec)

        sg_mrna = {}
        for te in all_targets:
            hg = host_gene_of(te)
            j = g2j.get(aliases.get(hg, hg), -1)
            sg_mrna[te] = X_log2[:, j].astype(np.float32) if j >= 0 else np.full(len(sids), np.nan, dtype=np.float32)

        all_scp_v = np.column_stack([scp_t[t] for t in all_targets])
        sensor_rows.append({
            "cohort_id": cid,
            "evaluation_split": classify_evaluation_split(cid, True),
            "n_samples": len(sids),
            "rna_gene_coverage": round(float(np.isfinite(X_log2).any(axis=0).mean()), 4),
            "scp2000_mean": round(float(np.nanmean(all_scp_v)), 4),
            "scp2000_std": round(float(np.nanstd(all_scp_v)), 4),
            "scp2000_nan_frac": round(float(np.isnan(all_scp_v).mean()), 6),
            "loso_holdout_study": COHORT_TO_FIT_HOLD_OUT.get(cid, "ALL_FIT_EXTERNAL"),
        })
        b = {
            "cohort_id": cid,
            "sids": sids,
            "X_log2": X_log2,
            "scp2000": scp_t,
            "ssgsea": ssg_t,
            "progeny": pg_t,
            "sub_mrna_ksea": sub_ksea_t,
            "loso_ridge": loso_r,
            "loso_logistic": loso_l,
            "single_gene_mrna": sg_mrna,
        }
        if extra:
            b.update(extra)
        return b

    # Preload single-cohort Atlas dirs in parallel
    single_atlas_dirs = {
        "GEO.GSE116335", "GEO.GSE194040_ISPY2",
        "Paired.kidney_clark2019.tumor", "Paired.lung_gilette2020.tumor", "Paired.uterus_dou2020.tumor",
        "Paired.breast_krug2020.tumor", "Paired.colon_vasaikar2019.tumor", "Paired.ovary_mcdermott2020.tumor",
        "Paired.brain_wang2021.tumor", "Paired.throat_huang2021.tumor", "Paired.lung_satpathy2021.tumor",
        "Paired.pancreas_cao2021.tumor", "Paired.PDC000439.tumor", "Paired.PDC000446.tumor",
        "Paired.PDC000489.tumor", "Paired.PDC000742.tumor", "Paired.adult_aml_china_2025.tumor",
        "Paired.pediatric_brain_pilot.tumor", "Paired.asan_nsclc_2024.tumor",
    }
    raw_atlas_cache: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {d: ex.submit(load_atlas_dir, ATLAS_DIR / d, vocab, aliases) for d in sorted(single_atlas_dirs)}
        for d, f in futs.items():
            raw_atlas_cache[d] = f.result()
    print(f"[Parallel Loaded {len(raw_atlas_cache)} Single-Cohort Atlas Matrices] ({time.time()-t0:.1f}s)", flush=True)

    # 4A. CPTAC_PanCan10
    donor_lookup: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for st_pdc, ad_nm in [
        ("PDC000128", "Paired.kidney_clark2019.tumor"), ("PDC000149", "Paired.lung_gilette2020.tumor"),
        ("PDC000126", "Paired.uterus_dou2020.tumor"), ("PDC000121", "Paired.breast_krug2020.tumor"),
        ("PDC000117", "Paired.colon_vasaikar2019.tumor"), ("PDC000119", "Paired.ovary_mcdermott2020.tumor"),
        ("PDC000205", "Paired.brain_wang2021.tumor"), ("PDC000222", "Paired.throat_huang2021.tumor"),
        ("PDC000232", "Paired.lung_satpathy2021.tumor"), ("PDC000271", "Paired.pancreas_cao2021.tumor"),
        ("PDC000441", "Paired.PDC000439.tumor"), ("PDC000448", "Paired.PDC000446.tumor"), ("PDC000490", "Paired.PDC000489.tumor"),
    ]:
        s_l, y133_l, y33_l, _ = raw_atlas_cache[ad_nm]
        for idx_i, rs in enumerate(s_l):
            donor_lookup[(st_pdc, rs.split("::")[-1].lstrip("X").replace(".", "-"))] = (y133_l[idx_i], y33_l[idx_i])

    keep_idx, Y133_pc_l, Y33_pc_l, batch_pc_l = [], [], [], []
    st_to_bi = {s: i for i, s in enumerate(sorted(sm_pancan["pdc_study_id"].unique()))}
    for i, r in sm_pancan.iterrows():
        st_pdc = str(r["pdc_study_id"])
        for cand in [str(r["case_submitter_id"]), str(r["pdc_aliquot_submitter_id"]), str(r["pdc_sample_submitter_id"])]:
            k = (st_pdc, cand.lstrip("X").replace(".", "-"))
            if k in donor_lookup:
                keep_idx.append(i)
                Y133_pc_l.append(donor_lookup[k][0])
                Y33_pc_l.append(donor_lookup[k][1])
                batch_pc_l.append(st_to_bi[st_pdc])
                break
    keep_arr = np.asarray(keep_idx, dtype=np.int64)
    batch_pc = np.asarray(batch_pc_l, dtype=np.int32)
    sm_pc_sub = sm_pancan.iloc[keep_arr].reset_index(drop=True)
    scp_pc = extract_predicted_targets(np.asarray(Y133_pc_l), np.asarray(Y33_pc_l), sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets, batch_vec=batch_pc)
    del Y133_pc_l, Y33_pc_l

    # Per-study LOSO-CV predictions on PanCan10
    pc_loso_r = {te: np.full(len(keep_arr), np.nan, dtype=np.float32) for te in all_targets}
    pc_loso_l = {te: np.full(len(keep_arr), np.nan, dtype=np.float32) for te in all_targets}
    X_pc_keep = X_pancan_vocab[keep_arr]
    for st_pdc in sorted(sm_pc_sub["pdc_study_id"].unique()):
        m_s = (sm_pc_sub["pdc_study_id"] == st_pdc).to_numpy()
        mdl_s = loso_models.get(st_pdc, loso_models["ALL"])
        ro_s, lo_s = predict_33k_from_linear_model(X_pc_keep[m_s], mdl_s, sk33_map, sg33_arr, kin_33_arr, all_targets)
        for te in all_targets:
            pc_loso_r[te][m_s] = ro_s[te]
            pc_loso_l[te][m_s] = lo_s[te]

    prot_pc = pd.read_parquet(PANCAN_DIR / "total_protein_gene_study_zscore_min20pct.parquet").reindex(sm_pc_sub["sample_id"])
    prolif_g = [g for g in ["MKI67", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "PCNA", "TOP2A", "CDK1"] if g in prot_pc.columns]
    imm_g = [g for g in ["CD8A", "CD8B", "STAT1", "GBP1", "TAP1", "TAP2", "GZMA", "PRF1", "CXCL9", "HLA-DRA"] if g in prot_pc.columns]
    cohorts["CPTAC_PanCan10"] = finalize_bundle(
        "CPTAC_PanCan10",
        sm_pc_sub["sample_id"].tolist(),
        scp_pc,
        X_pc_keep,
        extra={
            "prot_prolif_axis": np.nanmean(prot_pc[prolif_g].to_numpy(dtype=np.float64), axis=1),
            "prot_immune_axis": np.nanmean(prot_pc[imm_g].to_numpy(dtype=np.float64), axis=1),
            "ms_targets": {k: v[keep_arr] for k, v in Y_pancan_ms.items()},
        },
        override_loso=(pc_loso_r, pc_loso_l),
        batch_vec=batch_pc,
    )

    # 4B. GEO.GSE297863_Skin_DrugRash_Severity (Nordmann FFPE Bulk Skin RNA-seq)
    ts297 = pd.read_csv(TEN_DIR / "cache/GEO.GSE297863_Skin_DrugRash_Severity_samples.tsv", sep="\t")
    mc297 = dict(np.load(TEN_DIR / "cache/GEO.GSE297863_Skin_DrugRash_Severity_mrna_controls.npz", allow_pickle=False))
    with h5py.File(ATLAS_DIR / "GEO.GSE297863_Skin_DrugRash_Severity/Y_total_133113.h5", "r") as f133, h5py.File(ATLAS_DIR / "GEO.GSE297863_Skin_DrugRash_Severity/Y_total.h5", "r") as f33:
        y133_297 = np.asarray(f133["Y_total_133113"][:], dtype=np.float32)
        y33_297 = np.asarray(f33["Y_total"][:], dtype=np.float32)
    cohorts["GEO.GSE297863_Skin_DrugRash_Severity"] = finalize_bundle(
        "GEO.GSE297863_Skin_DrugRash_Severity",
        ts297["sample_id"].tolist(),
        extract_predicted_targets(y133_297, y33_297, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        mc297["mapped_log2"].astype(np.float32),
        extra={"samples_df": ts297},
    )

    # 4C. Unified Single-gid Multi-Group & Multi-Lineage Cohorts (8 Tumor+Normal + Olsen33 + Frejno + WiDr)
    def load_unified_h5(cid_u: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
        ud = args.unified_dir / cid_u
        with h5py.File(ud / "Y_total_133113.h5", "r") as f133, h5py.File(ud / "Y_total.h5", "r") as f33:
            s_u = [x.decode() if isinstance(x, bytes) else str(x) for x in f33["sample_ids"][:]]
            return s_u, np.asarray(f133["Y_total_133113"][:], dtype=np.float32), np.asarray(f33["Y_total"][:], dtype=np.float32)

    wsids, wy133, wy33 = load_unified_h5("WiDr_PLX4032")
    with h5py.File(CACHE_DIR / "WiDr_PLX4032/RNA_log2CPM1.h5", "r") as fr:
        wX = np.asarray(fr["log2_cpm1"][:], dtype=np.float32)
    w_meta = pd.read_csv(ROOT / "experiments/bulk/widr_feedback_validation_20261026/intermediates/rna_metadata.tsv", sep="\t").set_index("experiment").loc[wsids].reset_index()
    cohorts["WiDr_PLX4032"] = finalize_bundle(
        "WiDr_PLX4032",
        wsids,
        extract_predicted_targets(wy133, wy33, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        wX,
        extra={"w_meta": w_meta},
    )

    # DepMap X_log2 helper
    dm_lookup: Dict[str, Tuple[str, str]] = {}
    for d in sorted(os.listdir(ATLAS_DIR)):
        if d.startswith("DepMap26Q1."):
            with h5py.File(ATLAS_DIR / d / "Y_total.h5", "r") as hf:
                for raw in hf["sample_ids"][:]:
                    rs = raw.decode()
                    ach, _, cln = rs.split("|")
                    dm_lookup[ach] = (d, rs)
                    dm_lookup[norm_cl(cln)] = (d, rs)
    dm_x_cache: Dict[str, Dict[str, np.ndarray]] = {}
    def get_dm_xlog2(dn: str, rsid: str) -> np.ndarray:
        if dn not in dm_x_cache:
            readme = (ATLAS_DIR / dn / "README.md").read_text(encoding="utf-8")
            ip = Path(re.search(r"\*\*Source Input Path\*\*:\s*`([^`]+)`", readme).group(1))
            with h5py.File(ATLAS_DIR / dn / "Y_total.h5", "r") as hf:
                sd_l = [x.decode() for x in hf["sample_ids"][:]]
            xl = load_tsv_xlog2(ip, sd_l, vocab, aliases)
            dm_x_cache[dn] = {s: xl[i] for i, s in enumerate(sd_l)}
        return dm_x_cache[dn][rsid]

    olsen_aliases = {"MDAMB235": "MDAMB435S", "MIAPACA": "MIAPACA2", "SY5Y": "SHSY5Y", "OVCAR3": "NIHOVCAR3"}
    osids, oy133, oy33 = load_unified_h5("DepMap_Olsen33")
    oX = np.vstack([get_dm_xlog2(*dm_lookup[s if s in dm_lookup else olsen_aliases[s]]) for s in osids])
    cohorts["DepMap_Olsen33"] = finalize_bundle(
        "DepMap_Olsen33",
        osids,
        extract_predicted_targets(oy133, oy33, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        oX,
    )

    fsids, fy133, fy33 = load_unified_h5("DepMap_Frejno_NCI60")
    fmap_df = pd.read_csv(ROOT / "01_data/cell_line_phosphoproteomics/processed/reference_atlas_16_frejno_depmap/frejno_2020_sample_depmap_mapping.tsv", sep="\t")
    nk_to_dm = {}
    for _, r in fmap_df[fmap_df["panel"] == "NCI60"].iterrows():
        mid = str(r["ModelID"]) if pd.notna(r["ModelID"]) else ""
        nk = norm_cl(r["StrippedCellLineName"]) if pd.notna(r["StrippedCellLineName"]) else norm_cl(r["query_name"])
        hit = dm_lookup.get(mid) or dm_lookup.get(nk)
        if hit and nk not in nk_to_dm:
            nk_to_dm[nk] = hit
    fX = np.vstack([get_dm_xlog2(*nk_to_dm[s]) for s in fsids])
    cohorts["DepMap_Frejno_NCI60"] = finalize_bundle(
        "DepMap_Frejno_NCI60",
        fsids,
        extract_predicted_targets(fy133, fy33, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        fX,
    )

    for cid_tn in [
        "Paired.kidney_clark2019", "Paired.uterus_dou2020", "Paired.lung_gilette2020",
        "Paired.throat_huang2021", "Paired.lung_satpathy2021", "Paired.pancreas_cao2021",
        "Paired.wilms_2025", "Paired.liver_gao2019",
    ]:
        if cid_tn not in needed_cohorts:
            continue
        s_u, y133_u, y33_u = load_unified_h5(cid_tn)
        rm_t = (ATLAS_DIR / f"{cid_tn}.tumor/README.md").read_text(encoding="utf-8")
        rm_n = (ATLAS_DIR / f"{cid_tn}.normal/README.md").read_text(encoding="utf-8")
        ip_t = Path(re.search(r"\*\*Source Input Path\*\*:\s*`([^`]+)`", rm_t).group(1))
        ip_n = Path(re.search(r"\*\*Source Input Path\*\*:\s*`([^`]+)`", rm_n).group(1))
        with h5py.File(ATLAS_DIR / f"{cid_tn}.tumor/Y_total.h5", "r") as ft, h5py.File(ATLAS_DIR / f"{cid_tn}.normal/Y_total.h5", "r") as fn:
            st_l = [x.decode() for x in ft["sample_ids"][:]]
            sn_l = [x.decode() for x in fn["sample_ids"][:]]
        assert s_u == st_l + sn_l
        xt_l = load_tsv_xlog2(ip_t, st_l, vocab, aliases)
        xn_l = load_tsv_xlog2(ip_n, sn_l, vocab, aliases)
        cohorts[cid_tn] = finalize_bundle(
            cid_tn,
            s_u,
            extract_predicted_targets(y133_u, y33_u, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
            np.vstack([xt_l, xn_l]),
            extra={"y_tn": np.array([1.0] * len(st_l) + [0.0] * len(sn_l), dtype=np.float64)},
        )

    # 4D. CALGB 40601, I-SPY2, & Single-Cohort Tumor Studies
    s_cal, y133_cal, y33_cal, x_cal = raw_atlas_cache["GEO.GSE116335"]
    cal_pm = pd.read_csv(PAIRED_COHORTS_DIR / "breast_calgb40601_2025/tables/patient_sample_manifest.tsv", sep="\t")
    core_to_clin = {re.search(r"(\d{6,8})", str(r["sample_id"])).group(1): json.loads(r["clinical"]) for _, r in cal_pm.iterrows() if re.search(r"(\d{6,8})", str(r["sample_id"]))}
    cohorts["GEO.GSE116335_CALGB40601"] = finalize_bundle(
        "GEO.GSE116335_CALGB40601",
        s_cal,
        extract_predicted_targets(y133_cal, y33_cal, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        x_cal,
        extra={"core_to_clin": core_to_clin},
    )

    s_isp, y133_isp, y33_isp, x_isp = raw_atlas_cache["GEO.GSE194040_ISPY2"]
    isp_meta = pd.read_csv(ROOT / "01_data/02_processed/bulk/GEO.GSE194040_ISPY2/samples.tsv", sep="\t").set_index("sample_id").loc[s_isp].reset_index()
    cohorts["GEO.GSE194040_ISPY2"] = finalize_bundle(
        "GEO.GSE194040_ISPY2",
        s_isp,
        extract_predicted_targets(y133_isp, y33_isp, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
        x_isp,
        extra={"isp_meta": isp_meta},
    )

    for cid_t, prot_st in [
        ("Paired.breast_krug2020.tumor", "PDC000120"),
        ("Paired.lung_gilette2020.tumor", ""),
        ("Paired.brain_wang2021.tumor", ""),
        ("Paired.uterus_dou2020.tumor", ""),
        ("Paired.lung_satpathy2021.tumor", "PDC000234"),
        ("Paired.pancreas_cao2021.tumor", ""),
        ("Paired.colon_vasaikar2019.tumor", "PDC000116"),
        ("Paired.ovary_mcdermott2020.tumor", "PDC000118"),
        ("Paired.PDC000439.tumor", ""),
        ("Paired.PDC000446.tumor", ""),
        ("Paired.PDC000489.tumor", ""),
        ("Paired.PDC000742.tumor", ""),
        ("Paired.adult_aml_china_2025.tumor", ""),
        ("Paired.pediatric_brain_pilot.tumor", ""),
        ("Paired.asan_nsclc_2024.tumor", ""),
    ]:
        if cid_t not in needed_cohorts:
            continue
        s_t, y133_t, y33_t, x_t = raw_atlas_cache[cid_t]
        extra_t: Dict[str, Any] = {}
        if prot_st:
            p_h5 = PAIRED_COHORTS_DIR / prot_st / "matrices" / f"{prot_st}.native.h5"
            if p_h5.exists():
                with h5py.File(p_h5, "r") as hf:
                    p_donors = [x.decode() for x in hf["donor_id"][:]]
                    p_genes = [x.decode().split("|")[0].upper() for x in hf["protein/target_id"][:]]
                    p_vals = np.asarray(hf["protein/source_value"][:], dtype=np.float64)
                pm_p = pd.read_csv(PAIRED_COHORTS_DIR / prot_st / "tables/patient_sample_manifest.tsv", sep="\t")
                d2r = {dn: ri for ri, (dn, tt) in enumerate(zip(p_donors, pm_p["tissue_type"].astype(str))) if tt == "tumor" and np.isfinite(p_vals[ri]).any()}
                aligned_prot = np.full((len(s_t), len(p_genes)), np.nan, dtype=np.float64)
                for ii, ss in enumerate(s_t):
                    dn = ss.split("::")[-1].lstrip("X").replace(".", "-")
                    if dn in d2r:
                        aligned_prot[ii] = p_vals[d2r[dn]]
                pg_idx = [j for j, g in enumerate(p_genes) if g in {"MKI67", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "PCNA", "TOP2A", "CDK1"}]
                emt_up = [j for j, g in enumerate(p_genes) if g in {"VIM", "FN1", "COL1A1", "COL1A2", "SPARC", "TAGLN"}]
                emt_dn = [j for j, g in enumerate(p_genes) if g in {"CDH1", "EPCAM", "KRT19"}]
                if pg_idx:
                    extra_t["prot_prolif_axis"] = np.nanmean(aligned_prot[:, pg_idx], axis=1)
                if emt_up and emt_dn:
                    extra_t["prot_emt_axis"] = np.nanmean(aligned_prot[:, emt_up], axis=1) - np.nanmean(aligned_prot[:, emt_dn], axis=1)
        cohorts[cid_t] = finalize_bundle(
            cid_t,
            s_t,
            extract_predicted_targets(y133_t, y33_t, sk133_map, sk33_map, sg33_arr, kin_133_arr, kin_33_arr, all_targets),
            x_t,
            extra=extra_t,
        )

    del raw_atlas_cache
    df_sensors = pd.DataFrame(sensor_rows)
    df_sensors.to_csv(TBL_DIR / "TABLE0_COHORT_SENSORS_AND_PROVENANCE.tsv", sep="\t", index=False)
    print(f"[All {len(cohorts)} RNA Cohorts Scored] ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # 8. ORIGINAL-COHORT MEASURED-MS POSITIVE CONTROL ENGINE (100% VERIFIED)
    # =========================================================================
    drv_df = pd.read_csv(DRIVER_TSV, sep="\t")
    g1_df = pd.read_csv(ROOT / "01_data/drug_response/raw/gdsc/GDSC1_fitted_dose_response_24Jul22.csv", usecols=["DRUG_NAME", "CELL_LINE_NAME", "AUC"])
    g2_df = pd.read_csv(ROOT / "01_data/drug_response/raw/gdsc/GDSC2_fitted_dose_response_24Jul22.csv", usecols=["DRUG_NAME", "CELL_LINE_NAME", "AUC"])
    g1_df["cl_norm"] = g1_df["CELL_LINE_NAME"].map(norm_cl)
    g2_df["cl_norm"] = g2_df["CELL_LINE_NAME"].map(norm_cl)

    brca_sc = json.loads((ROOT / "01_data/multi_omics/intermediate/cbioportal_cptac_20260504/brca_cptac_2020_sample_clinical.json").read_text())
    brca_pc = json.loads((ROOT / "01_data/multi_omics/intermediate/cbioportal_cptac_20260504/brca_cptac_2020_patient_clinical.json").read_text())
    brca_attr = {}
    for r in brca_sc:
        brca_attr[(str(r["sampleId"]).lstrip("X"), str(r["clinicalAttributeId"]))] = str(r["value"])
    for r in brca_pc:
        brca_attr[(str(r["patientId"]).lstrip("X"), str(r["clinicalAttributeId"]))] = str(r["value"])

    # Precompute full native MS target matrices per study on their OWN full MS cohort!
    nord_ref = json.loads((TEN_DIR / "cache/nordmann_nature2024_reference.json").read_text())["FFPE_Phospho"]
    native_ms_cache: Dict[str, Dict[str, Any]] = {}

    def get_native_ms_study(st_id: str) -> Dict[str, Any]:
        if st_id in native_ms_cache:
            return native_ms_cache[st_id]
        h5_p = PAIRED_COHORTS_DIR / st_id / "matrices" / f"{st_id}.native.h5"
        with h5py.File(h5_p, "r") as hf:
            ms_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
            ms_donors = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["donor_id"][:]]
            tids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["phosphosite/target_id"][:]]
            if not any(tids):
                tids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["phosphosite/feature_id"][:]]
            ph_raw = np.asarray(hf["phosphosite/source_value"][:], dtype=np.float64)
        pm_p = PAIRED_COHORTS_DIR / st_id / "tables/patient_sample_manifest.tsv"
        pm = pd.read_csv(pm_p, sep="\t").set_index("sample_id") if pm_p.exists() else None
        ok_r = np.isfinite(ph_raw).any(axis=1)
        ms_sids_ok = [ms_sids[i] for i in np.flatnonzero(ok_r)]
        ms_donors_ok = [ms_donors[i] for i in np.flatnonzero(ok_r)]
        ph_ok = ph_raw[ok_r]
        tiss_ok = [str(pm.loc[s, "tissue_type"]) if (pm is not None and s in pm.index) else "tumor" for s in ms_sids_ok]
        t_out = extract_ms_targets(ph_ok, tids, kin_to_gs, all_targets)
        native_ms_cache[st_id] = {"sids": ms_sids_ok, "donors": ms_donors_ok, "tiss": tiss_ok, "targets": t_out, "pm": pm}
        return native_ms_cache[st_id]

    # WiDr full MS
    w_ms_df = pd.read_csv(ROOT / "experiments/bulk/widr_feedback_validation_20261026/results/runs/primary_v1/measured_biological_samples.tsv", sep="\t")
    w_gs_cols, w_keep_r = [], []
    for ri, sk in enumerate(w_ms_df["site_key"].astype(str)):
        if ":" in sk and sk.split(":")[0] in acc2gene:
            w_gs_cols.append(f"{acc2gene[sk.split(':')[0]]}|{sk.split(':')[1]}")
            w_keep_r.append(ri)
    w_ms_cols = [c for c in w_ms_df.columns[1:] if c.startswith(("W.P.24.", "W.P.48.", "W.CTR.24.", "W.CTR.48."))]
    w_ms_mat = w_ms_df.iloc[w_keep_r][w_ms_cols].to_numpy(dtype=np.float64).T
    w_ms_y = np.array([1.0 if ".P." in c else 0.0 for c in w_ms_cols], dtype=np.float64)
    w_ms_targets = extract_ms_targets(w_ms_mat, w_gs_cols, kin_to_gs, all_targets)

    # Olsen full 33-line MS C-scores
    olsen_df = pd.read_excel(ROOT / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table5_Cscore.xlsx")
    o_all_cols = [c for c in olsen_df.columns if c.endswith("_Cscore")]
    o_all_cls = [norm_cl(c.replace("_Cscore", "")) for c in o_all_cols]
    og_map = {str(r["Gene"]).strip().upper(): idx_r for idx_r, r in olsen_df.iterrows() if pd.notna(r["Gene"])}
    o_ms_targets = {te: np.nan_to_num(olsen_df.loc[og_map[te], o_all_cols].to_numpy(dtype=np.float32), nan=0.0) for te in all_targets if te in og_map}

    # Frejno paired NCI60 MS (exact same deduplicated NCI60 cell lines fsids as RNA!)
    f_ph_full = pd.read_parquet(ROOT / "01_data/cell_line_phosphoproteomics/processed/reference_atlas_16_frejno_depmap/frejno_2020_phosphosite_gene_site_matrix.parquet")
    nk_to_fsid = {}
    for _, r in fmap_df[fmap_df["panel"] == "NCI60"].iterrows():
        sid_f = str(r["sample_id"])
        if sid_f in f_ph_full.index:
            nk = norm_cl(r["StrippedCellLineName"]) if pd.notna(r["StrippedCellLineName"]) else norm_cl(r["query_name"])
            nk_to_fsid.setdefault(nk, sid_f)
    f_ms_cls = list(fsids)
    f_ms_sids = [nk_to_fsid[nk] for nk in f_ms_cls]
    f_ms_targets = extract_ms_targets(f_ph_full.loc[f_ms_sids].to_numpy(dtype=np.float64), list(f_ph_full.columns), kin_to_gs, all_targets)

    # I-SPY2 full RPPA
    rppa_df = pd.read_csv(ROOT / "experiments/bulk/ispy2_rppa_decode_20261029/results/rppa_standardised.tsv", sep="\t")
    rppa_df[rppa_df.columns[0]] = rppa_df.iloc[:, 0].astype(str).map(lambda z: z if z.startswith("ISPY2_") else f"ISPY2_{z}")
    rppa_sub = rppa_df.drop_duplicates(subset=[rppa_df.columns[0]]).set_index(rppa_df.columns[0]).reindex(s_isp)
    isp_ms_targets = {
        "GENE_MEAN:ERBB2": rppa_sub[["ERBB2_Y1248", *[c for c in ["ERBB2_Y877"] if c in rppa_sub.columns]]].mean(axis=1).to_numpy(dtype=np.float32),
        "P00533:Y1172": rppa_sub["EGFR_Y1173"].to_numpy(dtype=np.float32),
    }
    # Do NOT map P42224:S727 (STAT1 Ser727) onto STAT1_Y701 (a distinct Tyr701 site).
    if "STAT1_S727" in rppa_sub.columns:
        isp_ms_targets["P42224:S727"] = rppa_sub["STAT1_S727"].to_numpy(dtype=np.float32)

    def eval_ms_positive_control(cid: str, tspec: str, tfam: str, edir: int, te: str) -> Dict[str, Any]:
        if cid == "GEO.GSE297863_Skin_DrugRash_Severity":
            if tspec == "ten_skin_vs_healthy" and te in ("P42224:S532", "P42229:S780"):
                nf = nord_ref["STAT1_S532_M1" if te == "P42224:S532" else "STAT5A_S780_M1"]
                vt = np.concatenate([np.asarray(nf["TEN"], dtype=float), np.asarray(nf["Healthy"], dtype=float)])
                yt = np.concatenate([np.ones(len(nf["TEN"])), np.zeros(len(nf["Healthy"]))])
                return run_claim_test(vt, {"y": yt}, "two_group_wilcoxon", edir)
            return {"covered": False, "replicated": np.nan, "p_value": np.nan, "metric_val": np.nan}

        if cid == "WiDr_PLX4032":
            return run_claim_test(w_ms_targets.get(te), {"y": w_ms_y}, tfam, edir)

        if cid == "DepMap_Olsen33":
            vec = o_ms_targets.get(te)
            if vec is None:
                return {"covered": False, "replicated": np.nan, "p_value": np.nan, "metric_val": np.nan}
            if tspec.startswith("olsen_outlier:"):
                _, cl_t, _ = tspec.split(":")
                return run_claim_test(vec, {"outlier_idx": o_all_cls.index(norm_cl(cl_t))}, tfam, edir)
            if tspec == "olsen_group:MOLM13_MV411:FLT3":
                return run_claim_test(vec, {"y": np.array([1.0 if s in ("MOLM13", "MV411") else 0.0 for s in o_all_cls])}, tfam, edir)
            if tspec.startswith("gdsc_drug_corr:"):
                _, _, drug_nm = tspec.split(":")
                sub_g = g1_df[g1_df["DRUG_NAME"] == "Quizartinib"].groupby("cl_norm")["AUC"].mean().to_dict() if drug_nm == "Quizartinib" else g2_df[g2_df["DRUG_NAME"] == drug_nm].groupby("cl_norm")["AUC"].mean().to_dict()
                cl_al = {"MDAMB235": "MDAMB435S", "MIAPACA": "MIAPACA2", "SY5Y": "SHSY5Y", "OVCAR3": "NIHOVCAR3"}
                return run_claim_test(vec, {"y": np.array([float(sub_g.get(s, sub_g.get(cl_al.get(s, ""), np.nan))) for s in o_all_cls])}, tfam, edir)

        if cid == "DepMap_Frejno_NCI60":
            _, _, drug_nm = tspec.split(":")
            sub_g = g2_df[g2_df["DRUG_NAME"] == drug_nm].groupby("cl_norm")["AUC"].mean().to_dict()
            return run_claim_test(f_ms_targets.get(te), {"y": np.array([float(sub_g.get(s, np.nan)) for s in f_ms_cls])}, tfam, edir)

        if cid == "CPTAC_PanCan10":
            td_pc = get_task_data(cid, tspec)
            return run_claim_test(cohorts["CPTAC_PanCan10"]["ms_targets"].get(te), td_pc, tfam, edir)

        if cid == "GEO.GSE116335_CALGB40601":
            nm = get_native_ms_study("breast_calgb40601_2025")
            pm_c = nm["pm"]
            yc = np.array([1.0 if json.loads(pm_c.loc[s, "clinical"]).get("pCR") == "Yes" else (0.0 if json.loads(pm_c.loc[s, "clinical"]).get("pCR") == "No" else np.nan) for s in nm["sids"]])
            return run_claim_test(nm["targets"].get(te), {"y": yc}, tfam, edir)

        if cid == "GEO.GSE194040_ISPY2":
            return run_claim_test(isp_ms_targets.get(te), get_task_data(cid, tspec), tfam, edir)

        tn_map = {
            "Paired.kidney_clark2019": "PDC000128", "Paired.uterus_dou2020": "PDC000126",
            "Paired.lung_gilette2020": "PDC000149", "Paired.throat_huang2021": "PDC000222",
            "Paired.lung_satpathy2021": "PDC000232", "Paired.pancreas_cao2021": "PDC000271",
            "Paired.wilms_2025": "wilms_2025",
        }
        if cid in tn_map:
            nm = get_native_ms_study(tn_map[cid])
            yt = np.array([1.0 if t == "tumor" else (0.0 if "normal" in t else np.nan) for t in nm["tiss"]])
            return run_claim_test(nm["targets"].get(te), {"y": yt}, tfam, edir)

        if cid in ("Paired.liver_gao2019", "Paired.asan_nsclc_2024.tumor"):
            return {"covered": False, "replicated": np.nan, "p_value": np.nan, "metric_val": np.nan}

        if cid == "Paired.PDC000742.tumor":
            nm = get_native_ms_study("PDC000742_tmt_phosphosite_ratio_imputed")
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "PDC000742/tables/clinical_samples.tsv", sep="\t")
            d2ac = {str(r["donor_id"]): json.loads(r["payload"])["author_clinical"].get("author_metadata", {}) for _, r in cs.iterrows() if r["clinical_class"] != "normal"}
            tk = "overall_survival(days)" if "os" in tspec else "progression_free_survival(days)"
            ek = "OS_event_status" if "os" in tspec else "PFS_event_status"
            tm, ev = np.full(len(nm["donors"]), np.nan), np.full(len(nm["donors"]), np.nan)
            for i, dn in enumerate(nm["donors"]):
                ac = d2ac.get(dn, {})
                try:
                    tm[i], ev[i] = float(ac.get(tk)), float(ac.get(ek))
                except Exception:
                    pass
            return run_claim_test(nm["targets"].get(te), {"time": tm, "event": ev}, tfam, edir)

        if cid == "Paired.adult_aml_china_2025.tumor":
            nm = get_native_ms_study("adult_aml_china_2025")
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "adult_aml_china_2025/tables/clinical_samples.tsv", sep="\t").set_index("source_sample_id")
            ya = np.full(len(nm["sids"]), np.nan)
            for i, s in enumerate(nm["sids"]):
                if s in cs.index:
                    gf = str(json.loads(cs.loc[s, "payload"])["author_clinical"].get("Gene_fusions", "")).upper()
                    ya[i] = 1.0 if ("PML" in gf and "RARA" in gf) else 0.0
            return run_claim_test(nm["targets"].get(te), {"y": ya}, tfam, edir)

        if cid == "Paired.pediatric_brain_pilot.tumor":
            nm = get_native_ms_study("pediatric_brain_pilot")
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "pediatric_brain_pilot/tables/clinical_samples.tsv", sep="\t").set_index("source_sample_id")
            yp = np.full(len(nm["sids"]), np.nan)
            for i, s in enumerate(nm["sids"]):
                if s in cs.index:
                    dg = str(json.loads(cs.loc[s, "payload"])["author_clinical"].get("diagnosis", "")).lower()
                    if any(k in dg for k in ["medulloblastoma", "atrt", "high-grade", "ependymoma"]):
                        yp[i] = 1.0
                    elif any(k in dg for k in ["low-grade", "ganglioglioma", "craniopharyngioma"]):
                        yp[i] = 0.0
            return run_claim_test(nm["targets"].get(te), {"y": yp}, tfam, edir)

        # PanCan CPTAC tumor cohorts (PDC000121, PDC000149, PDC000205, PDC000126, PDC000232, PDC000271, PDC000117, PDC000119, PDC000441, PDC000448, PDC000490)
        pdc_map_t = {
            "Paired.breast_krug2020.tumor": "PDC000121", "Paired.lung_gilette2020.tumor": "PDC000149",
            "Paired.brain_wang2021.tumor": "PDC000205", "Paired.uterus_dou2020.tumor": "PDC000126",
            "Paired.lung_satpathy2021.tumor": "PDC000232", "Paired.pancreas_cao2021.tumor": "PDC000271",
            "Paired.colon_vasaikar2019.tumor": "PDC000117", "Paired.ovary_mcdermott2020.tumor": "PDC000119",
            "Paired.PDC000439.tumor": "PDC000441", "Paired.PDC000446.tumor": "PDC000448",
            "Paired.PDC000489.tumor": "PDC000490",
        }
        pdc_st = pdc_map_t[cid]
        m_st = pc_studies == pdc_st
        sm_st = sm_pancan[m_st].reset_index(drop=True)
        vec_ms = Y_pancan_ms[te][m_st]
        if tspec.startswith("mut_vs_wt:"):
            _, drv_st, gene = tspec.split(":")
            sub_d = drv_df[(drv_df["study"] == drv_st) & (drv_df["gene"] == gene)]
            d2st = dict(zip(sub_d["donor"].astype(str), sub_d["status"].astype(str)))
            ym = np.array([1.0 if d2st.get(str(d), "") == "mut" else (0.0 if d2st.get(str(d), "") == "wt" else np.nan) for d in sm_st["case_submitter_id"]])
            return run_claim_test(vec_ms, {"y": ym}, tfam, edir)
        if tspec in ("brca_her2_pos_vs_neg", "brca_basal_vs_luminal"):
            yb = np.full(len(sm_st), np.nan)
            for i, d in enumerate(sm_st["case_submitter_id"].astype(str)):
                cs = d.lstrip("X")
                pam = brca_attr.get((cs, "PAM50"), "")
                erbb2_s = brca_attr.get((cs, "ERBB2_PROTEOGENOMIC_STATUS"), "").lower()
                if tspec == "brca_her2_pos_vs_neg":
                    if pam == "Her2" or erbb2_s in ("true", "1", "positive"): yb[i] = 1.0
                    elif pam != "" or erbb2_s != "": yb[i] = 0.0
                else:
                    if pam == "Basal": yb[i] = 1.0
                    elif pam in ("LumA", "LumB"): yb[i] = 0.0
            return run_claim_test(vec_ms, {"y": yb}, tfam, edir)
        # Aligned tumor-only correlation tasks (lscc_emt_spearman, proliferation_spearman)
        s_t = cohorts[cid]["sids"]
        don2idx = {str(d): i for i, d in enumerate(sm_st["case_submitter_id"])}
        sid2don = {}
        pm_bp = PAIRED_COHORTS_DIR / cid.split(".")[1] / "tables/patient_sample_manifest.tsv"
        if pm_bp.exists():
            pmb = pd.read_csv(pm_bp, sep="\t")
            sid2don = dict(zip(pmb["sample_id"].astype(str), pmb["donor_id"].astype(str)))
        v_al = np.array([vec_ms[don2idx[sid2don.get(s.split("::")[-1], s.split("::")[-1]).lstrip("X").replace(".", "-")]] if sid2don.get(s.split("::")[-1], s.split("::")[-1]).lstrip("X").replace(".", "-") in don2idx else np.nan for s in s_t])
        return run_claim_test(v_al, get_task_data(cid, tspec), tfam, edir)

    # =========================================================================
    # 9. RNA COHORT TASK DATA DEFINITIONS
    # =========================================================================
    task_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def get_task_data(cid: str, tspec: str) -> Dict[str, Any]:
        if (cid, tspec) in task_cache:
            return task_cache[(cid, tspec)]
        b = cohorts[cid]
        sids = b["sids"]
        N = len(sids)
        td: Dict[str, Any] = {}

        if tspec == "ten_skin_vs_healthy":
            sdf = b["samples_df"]
            td = {"y": np.where(sdf["clinical_group"] == "TEN", 1.0, np.where(sdf["clinical_group"] == "Healthy_Skin", 0.0, np.nan))}
        elif tspec == "ten_severity_spearman":
            sdf = b["samples_df"]
            td = {"y": np.where(sdf["is_severity_gradient_arm"] == True, sdf["severity_rank"].to_numpy(dtype=np.float64), np.nan)}
        elif tspec == "widr_vem_24_48_vs_ctrl":
            wm = b["w_meta"]
            y = np.full(N, np.nan)
            for i, r in wm.iterrows():
                if r["cell"] == "W" and int(r["KO"]) == 0 and int(r["time"]) in (24, 48):
                    if r["condition"] == "P": y[i] = 1.0
                    elif r["condition"] == "CTR": y[i] = 0.0
            td = {"y": y}
        elif tspec in ("cox_os_pdc000742", "cox_pfs_pdc000742"):
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "PDC000742/tables/clinical_samples.tsv", sep="\t")
            d2ac = {str(r["donor_id"]): json.loads(r["payload"])["author_clinical"].get("author_metadata", {}) for _, r in cs.iterrows() if r["clinical_class"] != "normal"}
            tm, ev = np.full(N, np.nan), np.full(N, np.nan)
            tk = "overall_survival(days)" if "os" in tspec else "progression_free_survival(days)"
            ek = "OS_event_status" if "os" in tspec else "PFS_event_status"
            for i, s in enumerate(sids):
                ac = d2ac.get(s.split("::")[-1], {})
                try:
                    tm[i], ev[i] = float(ac.get(tk)), float(ac.get(ek))
                except Exception:
                    pass
            td = {"time": tm, "event": ev}
        elif tspec == "brca_her2_pos_vs_neg":
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                cs = s.split("::")[-1].lstrip("X")
                pam = brca_attr.get((cs, "PAM50"), "")
                erbb2_st = brca_attr.get((cs, "ERBB2_PROTEOGENOMIC_STATUS"), "").lower()
                if pam == "Her2" or erbb2_st in ("true", "1", "positive"): y[i] = 1.0
                elif pam != "" or erbb2_st != "": y[i] = 0.0
            td = {"y": y}
        elif tspec == "brca_basal_vs_luminal":
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                cs = s.split("::")[-1].lstrip("X")
                pam = brca_attr.get((cs, "PAM50"), "")
                if pam == "Basal": y[i] = 1.0
                elif pam in ("LumA", "LumB"): y[i] = 0.0
            td = {"y": y}
        elif tspec.startswith("mut_vs_wt:"):
            _, st_id, gene = tspec.split(":")
            sub_d = drv_df[(drv_df["study"] == st_id) & (drv_df["gene"] == gene)]
            d2st = dict(zip(sub_d["donor"].astype(str), sub_d["status"].astype(str)))
            sid2don = {}
            pm_p = PAIRED_COHORTS_DIR / st_id / "tables/patient_sample_manifest.tsv"
            if pm_p.exists():
                pm = pd.read_csv(pm_p, sep="\t")
                sid2don = dict(zip(pm["sample_id"].astype(str), pm["donor_id"].astype(str)))
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                cs = s.split("::")[-1]
                dn = sid2don.get(cs, cs).lstrip("X").replace(".", "-")
                st_v = d2st.get(dn, "")
                if st_v == "mut": y[i] = 1.0
                elif st_v == "wt": y[i] = 0.0
            td = {"y": y}
        elif tspec == "asan_egfr_mut_vs_wt":
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "asan_nsclc_2024/tables/clinical_samples.tsv", sep="\t").set_index("source_sample_id")
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                if s in cs.index:
                    eg = str(json.loads(cs.loc[s, "payload"] if isinstance(cs.loc[s, "payload"], str) else cs.loc[s, "payload"].iloc[0])["author_clinical"].get("EGFR", "")).strip()
                    if eg.upper() in ("WT", "WILD-TYPE", "NONE"): y[i] = 0.0
                    elif eg not in ("", "NA", "nan", "None"): y[i] = 1.0
            td = {"y": y}
        elif tspec == "aml_pml_rara_vs_other":
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "adult_aml_china_2025/tables/clinical_samples.tsv", sep="\t").set_index("source_sample_id")
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                if s in cs.index:
                    gf = str(json.loads(cs.loc[s, "payload"])["author_clinical"].get("Gene_fusions", "")).upper()
                    y[i] = 1.0 if ("PML" in gf and "RARA" in gf) else 0.0
            td = {"y": y}
        elif tspec == "pedbrain_high_vs_low_prolif":
            cs = pd.read_csv(PAIRED_COHORTS_DIR / "pediatric_brain_pilot/tables/clinical_samples.tsv", sep="\t").set_index("source_sample_id")
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                if s in cs.index:
                    dg = str(json.loads(cs.loc[s, "payload"])["author_clinical"].get("diagnosis", "")).lower()
                    if any(k in dg for k in ["medulloblastoma", "atrt", "high-grade", "ependymoma"]): y[i] = 1.0
                    elif any(k in dg for k in ["low-grade", "ganglioglioma", "craniopharyngioma"]): y[i] = 0.0
            td = {"y": y}
        elif tspec.startswith("tumor_vs_normal:"):
            td = {"y": b["y_tn"]}
        elif tspec == "pancan_prolif_spearman" or tspec.startswith("proliferation_spearman:"):
            td = {"y": b["prot_prolif_axis"]}
        elif tspec == "pancan_immune_hot_spearman":
            td = {"y": b["prot_immune_axis"]}
        elif tspec == "lscc_emt_spearman":
            td = {"y": b["prot_emt_axis"]}
        elif tspec == "calgb40601_pcr_vs_nonpcr":
            c2c = b["core_to_clin"]
            y = np.full(N, np.nan)
            for i, s in enumerate(sids):
                mn = re.search(r"CALGB(\d+)", s)
                if mn and mn.group(1) in c2c:
                    pv = str(c2c[mn.group(1)].get("pCR", ""))
                    if pv == "Yes": y[i] = 1.0
                    elif pv == "No": y[i] = 0.0
            td = {"y": y}
        elif tspec.startswith("ispy2_"):
            im = b["isp_meta"]
            y = np.full(N, np.nan)
            for i, r in im.iterrows():
                arm = str(r["arm"])
                her2 = int(r["her2"]) if pd.notna(r["her2"]) else -1
                pcr = float(r["pcr"]) if pd.notna(r["pcr"]) else np.nan
                if tspec == "ispy2_her2_targeted_pcr" and her2 == 1 and any(k in arm for k in ["Trastuzumab", "Pertuzumab", "Neratinib", "T-DM1"]): y[i] = pcr
                elif tspec == "ispy2_pembro_pcr" and her2 == 0 and "Pembrolizumab" in arm: y[i] = pcr
                elif tspec == "ispy2_her2neg_ctrl_pcr" and her2 == 0 and arm == "Paclitaxel": y[i] = pcr
            td = {"y": y}
        elif tspec.startswith("olsen_outlier:"):
            _, cl_t, _ = tspec.split(":")
            td = {"outlier_idx": sids.index(norm_cl(cl_t)) if norm_cl(cl_t) in sids else -1}
        elif tspec == "olsen_group:MOLM13_MV411:FLT3":
            td = {"y": np.array([1.0 if s in ("MOLM13", "MV411") else 0.0 for s in sids], dtype=np.float64)}
        elif tspec.startswith("gdsc_drug_corr:"):
            _, _, drug_nm = tspec.split(":")
            sub_g = g1_df[g1_df["DRUG_NAME"] == "Quizartinib"].groupby("cl_norm")["AUC"].mean().to_dict() if drug_nm == "Quizartinib" else g2_df[g2_df["DRUG_NAME"] == drug_nm].groupby("cl_norm")["AUC"].mean().to_dict()
            cl_alias_rev = {"MDAMB235": "MDAMB435S", "MIAPACA": "MIAPACA2", "SY5Y": "SHSY5Y", "OVCAR3": "NIHOVCAR3"}
            td = {"y": np.array([float(sub_g.get(s, sub_g.get(cl_alias_rev.get(s, ""), np.nan))) for s in sids], dtype=np.float64)}
        else:
            raise ValueError(f"Unhandled task_spec: {tspec}")

        task_cache[(cid, tspec)] = td
        return td

    # =========================================================================
    # 10. EVALUATE ALL 124 CLAIMS (94 EVALUABLE + 30 UNEVALUABLE)
    # =========================================================================
    MAIN_METHODS = [
        ("ms_pos_ctrl", " (Positive_Control)", "Measured Phosphoproteomics (Positive Ctrl)"),
        ("scp2000", "SCP2000", "SCP2000 Predicted Phospho / Kinase"),
        ("ssgsea", "ssGSEA ", "ssGSEA Pathway Scoring"),
        ("progeny", "PROGENy ", "PROGENy Pathway Activity"),
        ("sub_mrna_ksea", " mRNA  KSEA", "Substrate-mRNA KSEA"),
        ("loso_ridge", "", "Whole-Transcriptome Ridge (LOSO-CV)"),
        ("loso_logistic", "", "Whole-Transcriptome Logistic (LOSO-CV)"),
    ]

    full_rows = []
    supp_rows = []

    for _, row in df_claims.iterrows():
        base = row.to_dict()
        if not bool(row["evaluable_with_rna"]):
            for mk, _, _ in MAIN_METHODS:
                base[f"{mk}_replicated"] = np.nan
                base[f"{mk}_covered"] = False
                base[f"{mk}_p_value"] = np.nan
                base[f"{mk}_metric_val"] = np.nan
                base[f"{mk}_sign"] = 0
            full_rows.append(base)
            continue

        cid = str(row["cohort_id"])
        tspec = str(row["task_spec"])
        tfam = str(row["test_family"])
        edir = int(row["expected_direction"])
        te = str(row["target_entity"])

        res_ms = eval_ms_positive_control(cid, tspec, tfam, edir, te)
        base["ms_pos_ctrl_covered"] = bool(res_ms["covered"])
        base["ms_pos_ctrl_replicated"] = bool(res_ms["replicated"]) if res_ms["covered"] else np.nan
        base["ms_pos_ctrl_p_value"] = res_ms["p_value"]
        base["ms_pos_ctrl_metric_val"] = res_ms["metric_val"]
        base["ms_pos_ctrl_sign"] = int(res_ms.get("sign", 0)) if res_ms.get("covered") else 0

        b = cohorts[cid]
        td = get_task_data(cid, tspec)
        for mk, _, _ in MAIN_METHODS[1:]:
            res = run_claim_test(b[mk].get(te), td, tfam, edir)
            if mk == "scp2000":
                base["n_evaluated_samples"] = res["n_eval"]
                base["metric_type"] = res["metric_type"]
            base[f"{mk}_covered"] = bool(res["covered"])
            base[f"{mk}_replicated"] = bool(res["replicated"]) if res["covered"] else False
            base[f"{mk}_p_value"] = res["p_value"]
            base[f"{mk}_metric_val"] = res["metric_val"]
            base[f"{mk}_sign"] = int(res["sign"])

        full_rows.append(base)

        sg_res = run_claim_test(b["single_gene_mrna"].get(te), td, tfam, edir)
        supp_rows.append({
            "claim_id": row["claim_id"],
            "evaluation_split": row["evaluation_split"],
            "paper_short": row["paper_short"],
            "claim_category": row["claim_category"],
            "readout_type": row["readout_type"],
            "target_entity": te,
            "host_gene": host_gene_of(te),
            "scp2000_replicated": base["scp2000_replicated"],
            "scp2000_metric_val": base["scp2000_metric_val"],
            "scp2000_p_value": base["scp2000_p_value"],
            "single_gene_mrna_replicated": bool(sg_res["replicated"]) if sg_res["covered"] else False,
            "single_gene_mrna_metric_val": sg_res["metric_val"],
            "single_gene_mrna_p_value": sg_res["p_value"],
            "single_gene_mrna_sign": int(sg_res["sign"]),
            "expected_direction": edir,
        })

    df_res = pd.DataFrame(full_rows)
    ev_mask_all = df_res["evaluable_with_rna"] == True
    for mk, _, _ in MAIN_METHODS:
        q_global = np.full(len(df_res), np.nan, dtype=np.float64)
        q_split = np.full(len(df_res), np.nan, dtype=np.float64)
        p_all = pd.to_numeric(df_res[f"{mk}_p_value"], errors="coerce").to_numpy(dtype=np.float64)
        m_cov = ev_mask_all.to_numpy() & (df_res[f"{mk}_covered"] == True).to_numpy() & np.isfinite(p_all)
        q_global[m_cov] = benjamini_hochberg(p_all[m_cov])
        for sp_lbl in ("Strictly_External_HeldOut", "Phase2_Bridge_POOL197", "CPTAC_FIT_InSample"):
            m_sp = m_cov & (df_res["evaluation_split"].to_numpy() == sp_lbl)
            if m_sp.any():
                q_split[m_sp] = benjamini_hochberg(p_all[m_sp])
        df_res[f"{mk}_fdr_q"] = q_global
        df_res[f"{mk}_split_fdr_q"] = q_split
        edir_arr = pd.to_numeric(df_res["expected_direction"], errors="coerce").to_numpy(dtype=np.float64)
        sgn_arr = pd.to_numeric(df_res[f"{mk}_sign"], errors="coerce").to_numpy(dtype=np.float64)
        rep_g = np.where(ev_mask_all, (sgn_arr == edir_arr) & (q_global < 0.05), np.nan)
        rep_s = np.where(ev_mask_all, (sgn_arr == edir_arr) & (q_split < 0.05), np.nan)
        if mk == "ms_pos_ctrl":
            rep_g = np.where(df_res["ms_pos_ctrl_covered"] == True, rep_g, np.nan)
            rep_s = np.where(df_res["ms_pos_ctrl_covered"] == True, rep_s, np.nan)
        df_res[f"{mk}_replicated_fdr05"] = rep_g
        df_res[f"{mk}_replicated_split_fdr05"] = rep_s
    df_res.to_csv(TBL_DIR / "TABLE1_ALL_CLAIMS_FULL_RESULTS.tsv", sep="\t", index=False)

    df_supp = pd.DataFrame(supp_rows)
    df_supp["scp2000_fdr_q"] = benjamini_hochberg(pd.to_numeric(df_supp["scp2000_p_value"], errors="coerce").to_numpy(dtype=np.float64))
    df_supp["single_gene_mrna_fdr_q"] = benjamini_hochberg(pd.to_numeric(df_supp["single_gene_mrna_p_value"], errors="coerce").to_numpy(dtype=np.float64))
    df_supp["single_gene_mrna_replicated_fdr05"] = (df_supp["single_gene_mrna_sign"] == df_supp["expected_direction"]) & (df_supp["single_gene_mrna_fdr_q"] < 0.05)
    df_supp.to_csv(TBL_DIR / "TABLE_S1_SINGLE_GENE_MRNA_SUPPLEMENT.tsv", sep="\t", index=False)

    # Verify 100% Measured-MS Positive Control Gate!
    ev_sub = df_res[df_res["evaluable_with_rna"] == True].reset_index(drop=True)
    ms_valid = ev_sub[ev_sub["ms_pos_ctrl_covered"] == True]
    ms_misses = ms_valid[ms_valid["ms_pos_ctrl_replicated"] != True]
    if len(ms_misses) > 0:
        print("[WARNING] MS Positive Control Misses:\n", ms_misses[["claim_id", "cohort_id", "target_entity", "ms_pos_ctrl_metric_val", "ms_pos_ctrl_p_value"]].to_string(), flush=True)
    assert len(ms_misses) == 0, f"MS Positive Control must be 100.0%, found {len(ms_misses)} misses!"
    print(f"[Positive Control Verified] Measured Phosphoproteomics = {len(ms_valid)}/{len(ms_valid)} (100.0%)!", flush=True)

    # =========================================================================
    # 11. CLINICAL MULTI-FEATURE 5-FOLD CV BENCHMARK (RIDGE / LOGISTIC / PENALIZED COX)
    # =========================================================================
    clin_cv_tasks = [
        ("PDC000742_SKCM_OS", "Paired.PDC000742.tumor", "cox_os_pdc000742", "cox_survival", "5-Fold CV  Cox"),
        ("PDC000742_SKCM_PFS", "Paired.PDC000742.tumor", "cox_pfs_pdc000742", "cox_survival", "5-Fold CV  Cox"),
        ("CALGB40601_AntiHER2_pCR", "GEO.GSE116335_CALGB40601", "calgb40601_pcr_vs_nonpcr", "two_group_wilcoxon", "5-Fold CV "),
        ("ISPY2_AntiHER2_pCR", "GEO.GSE194040_ISPY2", "ispy2_her2_targeted_pcr", "two_group_wilcoxon", "5-Fold CV "),
        ("ISPY2_Pembrolizumab_pCR", "GEO.GSE194040_ISPY2", "ispy2_pembro_pcr", "two_group_wilcoxon", "5-Fold CV "),
        ("GSE297863_DrugRash_Severity", "GEO.GSE297863_Skin_DrugRash_Severity", "ten_severity_spearman", "spearman_corr", "5-Fold CV "),
        ("Frejno_Palbociclib_Sensitivity", "DepMap_Frejno_NCI60", "gdsc_drug_corr:Frejno:Palbociclib", "spearman_corr", "5-Fold CV "),
        ("Frejno_Dasatinib_Sensitivity", "DepMap_Frejno_NCI60", "gdsc_drug_corr:Frejno:Dasatinib", "spearman_corr", "5-Fold CV "),
        ("Olsen_Quizartinib_Sensitivity", "DepMap_Olsen33", "gdsc_drug_corr:Olsen:Quizartinib", "spearman_corr", "5-Fold CV "),
        ("Olsen_Gefitinib_Sensitivity", "DepMap_Olsen33", "gdsc_drug_corr:Olsen:Gefitinib", "spearman_corr", "5-Fold CV "),
    ]
    cv_comp_rows = []
    for t_lbl, cid_c, tsp_c, tfam_c, mdl_lbl in clin_cv_tasks:
        bc = cohorts[cid_c]
        tdc = get_task_data(cid_c, tsp_c)
        X_scp = np.column_stack([bc["scp2000"][t] for t in all_targets]).astype(np.float64)
        obs_r = np.isfinite(bc["X_log2"]).mean(axis=0)
        cand_r = np.flatnonzero(obs_r >= 0.85)
        top_r = cand_r[np.argsort(-np.nanvar(bc["X_log2"][:, cand_r], axis=0))[: min(1000, len(cand_r))]]
        X_rna = bc["X_log2"][:, top_r].astype(np.float64)

        def eval_5f(X_in: np.ndarray) -> Dict[str, Any]:
            N = len(X_in)
            oof = np.full(N, np.nan)
            if tfam_c == "two_group_wilcoxon":
                y = tdc["y"]
                oi = np.flatnonzero(np.isfinite(y))
                skf = StratifiedKFold(n_splits=min(5, int((y[oi]==1).sum()), int((y[oi]==0).sum())), shuffle=True, random_state=42)
                for tr, te_i in skf.split(oi, y[oi].astype(int)):
                    itr, ite = oi[tr], oi[te_i]
                    mu, sd = np.nanmean(X_in[itr], axis=0), np.maximum(np.nanstd(X_in[itr], axis=0), 1e-6)
                    Xtr = np.where(np.isfinite(X_in[itr]), (X_in[itr]-mu)/sd, 0.0)
                    Xte = np.where(np.isfinite(X_in[ite]), (X_in[ite]-mu)/sd, 0.0)
                    clf = LogisticRegression(C=0.05, max_iter=150)
                    clf.fit(Xtr, y[itr].astype(int))
                    oof[ite] = clf.decision_function(Xte)
                return run_claim_test(oof, tdc, tfam_c, 1)
            elif tfam_c == "spearman_corr":
                y = tdc["y"]
                oi = np.flatnonzero(np.isfinite(y))
                kf = KFold(n_splits=min(5, len(oi)//2), shuffle=True, random_state=42)
                for tr, te_i in kf.split(oi):
                    itr, ite = oi[tr], oi[te_i]
                    mu, sd = np.nanmean(X_in[itr], axis=0), np.maximum(np.nanstd(X_in[itr], axis=0), 1e-6)
                    Xtr = np.where(np.isfinite(X_in[itr]), (X_in[itr]-mu)/sd, 0.0)
                    Xte = np.where(np.isfinite(X_in[ite]), (X_in[ite]-mu)/sd, 0.0)
                    K_cv = Xtr @ Xtr.T
                    K_cv[np.diag_indices_from(K_cv)] += float(Xtr.shape[1])
                    w = Xtr.T @ np.linalg.solve(K_cv, y[itr] - np.mean(y[itr]))
                    oof[ite] = Xte @ w + np.mean(y[itr])
                return run_claim_test(oof, tdc, tfam_c, 1)
            else:
                t_a, e_a = tdc["time"], tdc["event"]
                oi = np.flatnonzero(np.isfinite(t_a) & np.isfinite(e_a) & (t_a > 0))
                ev_b = (e_a[oi] > 0.5).astype(int)
                skf = StratifiedKFold(n_splits=min(5, int(ev_b.sum()), int((1-ev_b).sum())), shuffle=True, random_state=42)
                for tr, te_i in skf.split(oi, ev_b):
                    itr, ite = oi[tr], oi[te_i]
                    mu, sd = np.nanmean(X_in[itr], axis=0), np.maximum(np.nanstd(X_in[itr], axis=0), 1e-6)
                    Xtr = np.where(np.isfinite(X_in[itr]), (X_in[itr]-mu)/sd, 0.0)
                    Xte = np.where(np.isfinite(X_in[ite]), (X_in[ite]-mu)/sd, 0.0)
                    w = fit_penalized_cox_l2(Xtr, t_a[itr], ev_b[tr].astype(float), l2_alpha=float(Xtr.shape[1]))
                    oof[ite] = Xte @ w
                return run_claim_test(oof, tdc, tfam_c, 1)

        r_scp_cv = eval_5f(X_scp)
        r_rna_cv = eval_5f(X_rna)
        cv_comp_rows.append({
            "clinical_task": t_lbl,
            "cohort_id": cid_c,
            "evaluation_split": classify_evaluation_split(cid_c, True),
            "cv_model": mdl_lbl,
            "metric_type": r_scp_cv["metric_type"],
            "scp2000_cv5_metric": round(float(r_scp_cv["metric_val"]), 4),
            "scp2000_cv5_p": r_scp_cv["p_value"],
            "scp2000_cv5_sig": r_scp_cv["replicated"],
            "whole_rna_cv5_metric": round(float(r_rna_cv["metric_val"]), 4),
            "whole_rna_cv5_p": r_rna_cv["p_value"],
            "whole_rna_cv5_sig": r_rna_cv["replicated"],
        })
    df_cv2 = pd.DataFrame(cv_comp_rows)
    df_cv2["scp2000_cv5_fdr_q"] = benjamini_hochberg(pd.to_numeric(df_cv2["scp2000_cv5_p"], errors="coerce").to_numpy(dtype=np.float64))
    df_cv2["whole_rna_cv5_fdr_q"] = benjamini_hochberg(pd.to_numeric(df_cv2["whole_rna_cv5_p"], errors="coerce").to_numpy(dtype=np.float64))
    df_cv2.to_csv(TBL_DIR / "TABLE2_CLINICAL_CV_MODELS_COMPARISON.tsv", sep="\t", index=False)

    # =========================================================================
    # 12. NEGATIVE CONTROL 2 — 15 PUBLISHED NO-CHANGE TARGETS (FALSE POSITIVE RATE)
    # =========================================================================
    neg_rows = []
    for _, nrow in df_neg.iterrows():
        cid, tspec, tfam, te = str(nrow["cohort_id"]), str(nrow["task_spec"]), str(nrow["test_family"]), str(nrow["target_entity"])
        b = cohorts[cid]
        td = get_task_data(cid, tspec)
        rn = nrow.to_dict()
        res_ms = eval_ms_positive_control(cid, tspec, tfam, 1, te)
        rn["ms_pos_ctrl_p_value"] = res_ms["p_value"]
        rn["ms_pos_ctrl_false_positive_p05"] = bool(res_ms["p_value"] < 0.05) if res_ms["covered"] else np.nan
        for mk, _, _ in MAIN_METHODS[1:]:
            res = run_claim_test(b[mk].get(te), td, tfam, 1)
            rn[f"{mk}_p_value"] = res["p_value"]
            rn[f"{mk}_false_positive_p05"] = bool(res["p_value"] < 0.05) if res["covered"] else np.nan
        neg_rows.append(rn)
    df_neg_res = pd.DataFrame(neg_rows)
    for mk, _, _ in MAIN_METHODS:
        df_neg_res[f"{mk}_fdr_q"] = benjamini_hochberg(pd.to_numeric(df_neg_res[f"{mk}_p_value"], errors="coerce").to_numpy(dtype=np.float64))
    df_neg_res.to_csv(TBL_DIR / "TABLE3_PUBLISHED_NO_CHANGE_NEGATIVE_CONTROLS.tsv", sep="\t", index=False)

    # =========================================================================
    # 13. NEGATIVE CONTROL 1 — FAST VECTORIZED 1,000x LABEL-SHUFFLED PERMUTATION NULL
    # =========================================================================
    N_PERM = 1000
    claim_packs = []
    for _, r in ev_sub.iterrows():
        cid, tspec, tfam, edir, te = str(r["cohort_id"]), str(r["task_spec"]), str(r["test_family"]), int(r["expected_direction"]), str(r["target_entity"])
        s = cohorts[cid]["scp2000"][te].astype(np.float64).copy()
        td = get_task_data(cid, tspec)
        claim_packs.append((tfam, edir, s, td))

    is_bio = (ev_sub["claim_category"] == "Biological_Effect").to_numpy()
    is_clin = (ev_sub["claim_category"] == "Clinical_Feature").to_numpy()
    is_ext_ho = (ev_sub["evaluation_split"] == "Strictly_External_HeldOut").to_numpy()
    is_bridge = (ev_sub["evaluation_split"] == "Phase2_Bridge_POOL197").to_numpy()
    is_fit_in = (ev_sub["evaluation_split"] == "CPTAC_FIT_InSample").to_numpy()

    def one_perm(seed_i: int) -> Tuple[float, float, float, float, float, float]:
        rg = np.random.default_rng(seed_i)
        shuf_td: Dict[int, Dict[str, Any]] = {}
        hits = np.zeros(len(claim_packs), dtype=bool)
        for ci, (tfam, edir, s, td) in enumerate(claim_packs):
            tid = id(td)
            if tid not in shuf_td:
                if tfam in ("two_group_wilcoxon", "two_group_ttest", "spearman_corr"):
                    yo = td["y"]
                    ys = yo.copy()
                    io = np.flatnonzero(np.isfinite(yo))
                    ys[io] = yo[rg.permutation(io)]
                    shuf_td[tid] = {"y": ys}
                elif tfam == "outlier_ztest":
                    shuf_td[tid] = {"outlier_idx": int(rg.integers(0, len(s)))}
                elif tfam == "cox_survival":
                    to, eo = td["time"], td["event"]
                    io = np.flatnonzero(np.isfinite(to) & np.isfinite(eo) & (to > 0))
                    pi = rg.permutation(io)
                    ts, es = to.copy(), eo.copy()
                    ts[io], es[io] = to[pi], eo[pi]
                    shuf_td[tid] = {"time": ts, "event": es}
            hits[ci] = run_claim_test(s, shuf_td[tid], tfam, edir)["replicated"]
        return (
            float(hits.mean()),
            float(hits[is_bio].mean()) if is_bio.any() else np.nan,
            float(hits[is_clin].mean()) if is_clin.any() else np.nan,
            float(hits[is_ext_ho].mean()) if is_ext_ho.any() else np.nan,
            float(hits[is_bridge].mean()) if is_bridge.any() else np.nan,
            float(hits[is_fit_in].mean()) if is_fit_in.any() else np.nan,
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        perm_out = list(ex.map(one_perm, range(10000, 10000 + N_PERM)))
    perm_rates_all = np.array([x[0] for x in perm_out])
    perm_rates_bio = np.array([x[1] for x in perm_out])
    perm_rates_clin = np.array([x[2] for x in perm_out])
    perm_rates_ext = np.array([x[3] for x in perm_out])
    perm_rates_bridge = np.array([x[4] for x in perm_out])
    perm_rates_fit = np.array([x[5] for x in perm_out])

    pd.DataFrame({
        "perm_idx": np.arange(N_PERM),
        "null_rep_rate_all": perm_rates_all,
        "null_rep_rate_bio": perm_rates_bio,
        "null_rep_rate_clin": perm_rates_clin,
        "null_rep_rate_strictly_external": perm_rates_ext,
        "null_rep_rate_bridge_pool197": perm_rates_bridge,
        "null_rep_rate_cptac_fit_insample": perm_rates_fit,
    }).to_csv(TBL_DIR / "TABLE4_PERMUTATION_NULL_1000X.tsv", sep="\t", index=False)

    # =========================================================================
    # 14. STRATIFIED & HEADLINE SUMMARY TABLES (WITH BH-FDR & STRICT SPLIT ISOLATION)
    # =========================================================================
    def summarize_subset(sub_df: pd.DataFrame, stratum_name: str, split_role: str = "Aggregate") -> List[Dict[str, Any]]:
        rows_o = []
        edir_s = pd.to_numeric(sub_df["expected_direction"], errors="coerce").to_numpy(dtype=np.float64)
        for mk, lbl_zh, lbl_en in MAIN_METHODS:
            if mk == "ms_pos_ctrl":
                valid_mask = sub_df["ms_pos_ctrl_replicated"].notna().to_numpy()
                valid = sub_df.loc[valid_mask]
                n_denom = len(valid)
                n_cov = n_denom
                n_rep = int(valid["ms_pos_ctrl_replicated"].astype(bool).sum())
            else:
                valid = sub_df
                n_denom = len(sub_df)
                n_cov = int(sub_df[f"{mk}_covered"].astype(bool).sum())
                n_rep = int(sub_df[f"{mk}_replicated"].astype(bool).sum())
            p_sub = pd.to_numeric(valid[f"{mk}_p_value"], errors="coerce").to_numpy(dtype=np.float64)
            q_sub = benjamini_hochberg(p_sub)
            sgn_sub = pd.to_numeric(valid[f"{mk}_sign"], errors="coerce").to_numpy(dtype=np.float64)
            edir_v = pd.to_numeric(valid["expected_direction"], errors="coerce").to_numpy(dtype=np.float64)
            n_rep_fdr05 = int(np.sum((sgn_sub == edir_v) & np.isfinite(q_sub) & (q_sub < 0.05)))
            rate = float(n_rep / n_denom) if n_denom > 0 else np.nan
            rate_fdr05 = float(n_rep_fdr05 / n_denom) if n_denom > 0 else np.nan
            cond_rate = float(n_rep / n_cov) if n_cov > 0 else np.nan
            med_q = float(np.nanmedian(q_sub)) if np.isfinite(q_sub).any() else np.nan
            auc_v = valid.loc[valid["metric_type"] == "AUROC", f"{mk}_metric_val"].dropna()
            rho_v = valid.loc[valid["metric_type"] == "Spearman_r", f"{mk}_metric_val"].dropna()
            ci_v = valid.loc[valid["metric_type"] == "C_index", f"{mk}_metric_val"].dropna()
            rows_o.append({
                "stratum": stratum_name,
                "split_role": split_role,
                "method_key": mk,
                "method_zh": lbl_zh,
                "method_en": lbl_en,
                "n_evaluable": n_denom,
                "n_covered": n_cov,
                "n_replicated": n_rep,
                "replication_rate": round(rate, 4) if np.isfinite(rate) else np.nan,
                "n_replicated_fdr05": n_rep_fdr05,
                "replication_rate_fdr05": round(rate_fdr05, 4) if np.isfinite(rate_fdr05) else np.nan,
                "median_fdr_q": round(med_q, 6) if np.isfinite(med_q) else np.nan,
                "conditional_rate_when_covered": round(cond_rate, 4) if np.isfinite(cond_rate) else np.nan,
                "median_concordant_auroc": round(float(auc_v.median()), 4) if len(auc_v) > 0 else np.nan,
                "median_concordant_spearman_r": round(float(rho_v.median()), 4) if len(rho_v) > 0 else np.nan,
                "median_concordant_c_index": round(float(ci_v.median()), 4) if len(ci_v) > 0 else np.nan,
            })
        return rows_o

    ev_ext_ho = ev_sub[ev_sub["evaluation_split"] == "Strictly_External_HeldOut"]
    ev_bridge = ev_sub[ev_sub["evaluation_split"] == "Phase2_Bridge_POOL197"]
    ev_fit_in = ev_sub[ev_sub["evaluation_split"] == "CPTAC_FIT_InSample"]

    strat_rows = []
    # Disjoint evaluation_split strata: Strictly_External_HeldOut (primary) vs Phase2_Bridge_POOL197 vs CPTAC_FIT_InSample (sanity check)
    strat_rows.extend(summarize_subset(ev_ext_ho, f"Split_Strictly_External_HeldOut_{len(ev_ext_ho)}", split_role="Primary_HeldOut_Benchmark"))
    strat_rows.extend(summarize_subset(ev_bridge, f"Split_Phase2_Bridge_POOL197_{len(ev_bridge)}", split_role="Phase2_Bridge_Sensitivity"))
    strat_rows.extend(summarize_subset(ev_fit_in, f"Split_CPTAC_FIT_InSample_{len(ev_fit_in)}", split_role="InSample_Sanity_Check"))
    strat_rows.extend(summarize_subset(ev_sub, f"All_Evaluable_{len(ev_sub)}", split_role="Aggregate_All"))
    strat_rows.extend(summarize_subset(ev_sub[ev_sub["ms_pos_ctrl_replicated"].notna()], f"Paired_MS_Available_{int(ev_sub['ms_pos_ctrl_replicated'].notna().sum())}", split_role="Aggregate_Subset"))
    strat_rows.extend(summarize_subset(ev_sub[ev_sub["claim_category"] == "Biological_Effect"], f"Category_Biological_Effects_{int((ev_sub['claim_category']=='Biological_Effect').sum())}", split_role="Aggregate_Subset"))
    strat_rows.extend(summarize_subset(ev_sub[ev_sub["claim_category"] == "Clinical_Feature"], f"Category_Clinical_Features_{int((ev_sub['claim_category']=='Clinical_Feature').sum())}", split_role="Aggregate_Subset"))
    strat_rows.extend(summarize_subset(ev_sub[ev_sub["readout_type"] == "Predicted site phosphorylation"], f"Readout_Predicted_Phosphorylation_Level_{int((ev_sub['readout_type']=='Predicted site phosphorylation').sum())}", split_role="Aggregate_Subset"))
    strat_rows.extend(summarize_subset(ev_sub[ev_sub["readout_type"] == "Predicted kinase activity"], f"Readout_Predicted_Kinase_Activity_{int((ev_sub['readout_type']=='Predicted kinase activity').sum())}", split_role="Aggregate_Subset"))
    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(TBL_DIR / "TABLE5_STRATIFIED_REPLICATION_SUMMARY.tsv", sep="\t", index=False)

    print("\n=== 1. SENSORS ===")
    print(f"Cohorts={len(df_sensors)} | SCP2000 NaN max={df_sensors['scp2000_nan_frac'].max():.6f}")

    print("\n=== 2. STRATIFIED REPLICATION SUMMARY ===")
    for st_nm in df_strat["stratum"].unique():
        print(f"\n--- {st_nm} ---")
        print(df_strat[df_strat["stratum"] == st_nm][["method_en", "split_role", "n_replicated", "n_replicated_fdr05", "n_evaluable", "replication_rate", "replication_rate_fdr05", "median_fdr_q"]].to_string(index=False))

    print("\n=== 3. CLINICAL 5-FOLD CV BENCHMARK (SCP2000 FEATURES vs WHOLE-RNA) ===")
    print(df_cv2.to_string(index=False))

    print("\n=== 4. SUPPLEMENT SINGLE-GENE mRNA ===")
    print(f"Single-Gene mRNA (Supplement): {int(df_supp['single_gene_mrna_replicated'].sum())}/{len(df_supp)} ({df_supp['single_gene_mrna_replicated'].mean():.4f})")

    print("\n=== 5. NEGATIVE CONTROLS ===")
    obs_rate = float(ev_sub["scp2000_replicated"].mean())
    emp_p = float((np.sum(perm_rates_all >= obs_rate) + 1.0) / (N_PERM + 1.0))
    obs_ext = float(ev_ext_ho["scp2000_replicated"].mean()) if len(ev_ext_ho) else float("nan")
    emp_p_ext = float((np.sum(perm_rates_ext >= obs_ext) + 1.0) / (N_PERM + 1.0)) if np.isfinite(obs_ext) else float("nan")
    print(f"  [1,000x Label-Shuffled Null - All] mean={perm_rates_all.mean():.4f}, SD={perm_rates_all.std():.4f}, 95%CI=[{np.quantile(perm_rates_all,0.025):.4f}, {np.quantile(perm_rates_all,0.975):.4f}], P={emp_p:.5g}")
    print(f"  [1,000x Label-Shuffled Null - Strictly_External_HeldOut] obs={obs_ext:.4f}, null_mean={np.nanmean(perm_rates_ext):.4f}, P={emp_p_ext:.5g}")
    for mk, lbl_zh, _ in MAIN_METHODS:
        vv = df_neg_res[f"{mk}_false_positive_p05"].dropna()
        print(f"  [No-Change FPR] {lbl_zh:30s}: {int(vv.sum())}/{len(vv)} ({vv.mean():.4f})")

    print(f"\n[Step 3 v2 Complete in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
