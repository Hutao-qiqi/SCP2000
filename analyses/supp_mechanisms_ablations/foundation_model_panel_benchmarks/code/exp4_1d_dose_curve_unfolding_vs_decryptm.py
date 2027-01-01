#!/usr/bin/env python3
"""Compare scalar one-dimensional target-kinase dose-response curves inferred from Tahoe and sci-Plex3 transcriptomes against experimental decryptM ten-concentration mass-spectrometry phosphoproteomic curves. Tracking canonical substrate KSEA, parent protein, and target kinase mRNA across ascending inhibitor doses, this script tests whether virtual phosphoproteomics captures monotonic on-target engagement and potency shifts without multidimensional dimensionality artifacts."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

PKG_DIR = WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks"
OUT_TBL = PKG_DIR / "tables"

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from shared_program.phase21_upgrades import _parse_decryptm_modified_peptide_sites

TEN_CMAP_H5 = next((c for c in [Path(os.environ.get("REPRO_DATA_DIR", "")) / "cmap_drug_signatures_ten.h5", WS / "analyses/fig7_target_discordance/sjs_ten_jak_stat/data/cmap_drug_signatures_ten.h5", WS / "release/repro_20261130/12_ten_jak_rediscovery/data/cmap_drug_signatures_ten.h5"] if c.is_file()), WS / "analyses/fig7_target_discordance/sjs_ten_jak_stat/data/cmap_drug_signatures_ten.h5")
CMAP_REPRO_DIR = next((c for c in [Path(os.environ.get("REPRO_DATA_DIR", "")), WS / "analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures/data", WS / "release/repro_20261130/05_phospho_cmap_and_drug_signatures/data"] if (c / "cmap_sciplex_replogle_tahoe.h5").is_file()), WS / "analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures/data")
CMAP_H5 = CMAP_REPRO_DIR / "cmap_sciplex_replogle_tahoe.h5"
DRUG_SIG_H5 = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5"
SCIPLEX_DECODED_H5 = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/_cache/sciplex_clean7816_out/sciplex_k562_v2_decoded.h5"
DECRYPTM_POOL_TSV = WS / "experiments/bulk/stage2c_data_pack_20261120/pool/DECRYPTM_POOL.tsv"
PXD_DIR = WS / "01_data/phospho_perturbation/raw/PXD037285"
UNIPROT_TSV = resolve_reference_file("uniprot_reviewed_human.tsv", WS)
KSP_PATH = WS / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OMNIPATH_PATH = WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"
EMAP_PATH = (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv")

# Canonical direct + immediate effector kinase substrate sets for kinase inhibitors whose direct binding partner
# is a scaffold/allosteric upstream node (e.g., MEK1/2 -> ERK1/2 + MEK substrates; RAF -> MEK1/2 + ERK1/2 substrates;
# PI3K -> AKT1/2 + MTOR substrates; BCR-ABL -> ABL1/SRC/STAT5 substrates).
KINASE_CANONICAL_EFFECTORS: Dict[str, List[str]] = {
    "MAP2K1": ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
    "MAP2K2": ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
    "BRAF": ["BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
    "RAF1": ["RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
    "KRAS": ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
    "PIK3CA": ["PIK3CA", "AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "PIK3CB": ["PIK3CB", "AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "PIK3CD": ["PIK3CD", "AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "PIK3CG": ["PIK3CG", "AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "AKT1": ["AKT1", "AKT2", "MTOR", "RPS6KB1", "GSK3B"],
    "MTOR": ["MTOR", "RPS6KB1", "RPS6KB2"],
    "EGFR": ["EGFR", "ERBB2", "MAPK1", "MAPK3"],
    "ERBB2": ["ERBB2", "EGFR", "MAPK1", "MAPK3", "AKT1"],
    "ABL1": ["ABL1", "SRC", "HCK", "LYN"],
    "KDR": ["KDR", "FLT1", "FGFR1", "MAPK1"],
    "FGFR1": ["FGFR1", "FGFR2", "MAPK1", "MAPK3"],
}

# Drug-to-decryptM reference mapping: (Tier1_ExactSameMolecule or Tier2_SameTargetClass, decryptM_drug_name, target_kinases_hgnc)
DECRYPTM_DRUG_TARGETS: Dict[str, List[str]] = {
    "Afatinib": ["EGFR", "ERBB2"],
    "Gefitinib": ["EGFR"],
    "Lapatinib": ["EGFR", "ERBB2"],
    "CUDC101": ["EGFR", "ERBB2"],
    "AZD8055": ["MTOR"],
    "Dactolisib": ["MTOR", "PIK3CA"],
    "Pictilisib": ["PIK3CA", "AKT1"],
    "MK2206": ["AKT1", "AKT2"],
    "PD325901": ["MAP2K1", "MAP2K2"],
    "Selumetinib": ["MAP2K1", "MAP2K2"],
    "Refametinib": ["MAP2K1", "MAP2K2"],
    "Dasatinib": ["ABL1", "SRC"],
    "Imatinib": ["ABL1"],
    "Nintedanib": ["FGFR1", "KDR", "PDGFRB"],
    "AZD4547": ["FGFR1", "FGFR2"],
    "Tideglusib": ["GSK3B"],
    "SHP099": ["PTPN11", "MAPK1", "MAPK3"],
}


def norm_drug(s: str) -> str:
    s = re.sub(r"\(.*?\)", "", str(s).lower())
    for salt in ("ditosylate", "dihydrochloride", "hydrochloride", "mesylate", "diphosphate", "phosphate", "citrate", "maleate", "sulfate", "tosylate", "lactate", "sodium"):
        s = s.replace(salt, "")
    return re.sub(r"[^a-z0-9]", "", s)


def build_substrate_sets(sk33: List[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    acc2g: Dict[str, str] = {}
    acc2seq: Dict[str, str] = {}
    with UNIPROT_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            seq = str(row.get("Sequence", "")).strip()
            if acc and gs and gs != "nan":
                acc2g[acc] = gs.split()[0].split(";")[0].upper()
            if acc and seq:
                acc2seq[acc] = seq

    sg33 = [acc2g.get(k.split(":")[0], "").upper() for k in sk33]
    s33_map = {k: i for i, k in enumerate(sk33)}
    sp33_map: Dict[str, List[int]] = defaultdict(list)
    cis33_map: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk33, sg33)):
        if g:
            cis33_map[g].append(i)
            if ":" in k:
                for tok in k.split(":", 1)[1].split("_"):
                    sp33_map[f"{g}:{tok}"].append(i)

    kin_cols: Dict[str, Set[int]] = defaultdict(set)
    op = pd.read_csv(OMNIPATH_PATH, sep="\t")
    op = op[op["modification"] == "phosphorylation"]
    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if sk in s33_map:
            kin_cols[kg].add(s33_map[sk])
    ksp = pd.read_csv(KSP_PATH, sep="\t")
    for kg, sg, ss, hs in zip(ksp["kinase_gene"], ksp["substrate_gene"], ksp["substrate_site"], ksp["has_site"]):
        if bool(hs):
            kin_cols[str(kg).strip().upper()].update(sp33_map.get(f"{str(sg).strip().upper()}:{str(ss).strip()}", []))
    # Include cis-autophosphorylation sites on the kinase itself
    for kg, c_list in cis33_map.items():
        kin_cols[kg].update(c_list)

    out_map = {k: np.array(sorted(v), dtype=np.int64) for k, v in kin_cols.items() if len(v) >= 3}
    return out_map, acc2seq


def target_1d_substrate_ksea(delta_site_mat: np.ndarray, target_kinases: Sequence[str], kin_sub_map: Dict[str, np.ndarray]) -> np.ndarray:
    """Strictly 1D scalar target-pathway phosphorylation score per dose row (mean Z-scored substrate delta * sqrt(m))."""
    cols_set: Set[int] = set()
    for tk in target_kinases:
        for eff in KINASE_CANONICAL_EFFECTORS.get(tk, [tk]):
            if eff in kin_sub_map:
                cols_set.update(kin_sub_map[eff].tolist())
        if tk in kin_sub_map:
            cols_set.update(kin_sub_map[tk].tolist())
    cols = np.array(sorted(cols_set), dtype=np.int64)
    if len(cols) < 3:
        return np.full(len(delta_site_mat), np.nan, dtype=np.float64)
    X = np.nan_to_num(delta_site_mat.astype(np.float64), nan=0.0)
    sd = np.maximum(np.std(X, axis=1), 1e-6)
    mu = np.mean(X, axis=1)
    sub_mean = np.mean(X[:, cols], axis=1)
    return (sub_mean - mu) / sd * math.sqrt(float(len(cols)))


def parse_decryptm_10dose_target_curves(
    sk33: List[str],
    kin_sub_map: Dict[str, np.ndarray],
    acc2seq: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Extract real wet-lab 10-concentration TMT MS log2FC curves from PXD037285 for each decryptM kinase inhibitor."""
    pool_df = pd.read_csv(DECRYPTM_POOL_TSV, sep="\t")
    scored_lookup = {k: i for i, k in enumerate(sk33)}
    rat_cols_all = [f"TMT Channel Ratio {k}" for k in range(1, 12)]

    raw_curves_by_drug: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, int]]] = defaultdict(list)

    for curves_rel, grp_c in pool_df.groupby("curves_file"):
        d_sub = [str(r["drug"]).strip() for _, r in grp_c.iterrows()]
        if not any(d in DECRYPTM_DRUG_TARGETS for d in d_sub):
            continue
        c_path = PXD_DIR / str(curves_rel)
        if not c_path.is_file():
            continue
        exp_to_meta = {str(r["experiment"]).strip(): r for _, r in grp_c.iterrows() if str(r["drug"]).strip() in DECRYPTM_DRUG_TARGETS}
        want_cols = {"Experiment", "Sequence", "Modified sequence", "Leading proteins", "Regulation"} | set(rat_cols_all)
        cdf = pd.read_csv(c_path, sep="\t", usecols=lambda c: c in want_cols, low_memory=False)
        cdf = cdf[cdf["Experiment"].astype(str).isin(exp_to_meta.keys())]
        if cdf.empty:
            continue
        rc_present = [c for c in rat_cols_all if c in cdf.columns]

        for exp_id, edf in cdf.groupby("Experiment"):
            meta_r = exp_to_meta[str(exp_id)]
            drug = str(meta_r["drug"]).strip()
            cl_raw = str(meta_r["cell_line"]).strip()
            t_kins = DECRYPTM_DRUG_TARGETS[drug]

            cols_set: Set[int] = set()
            for tk in t_kins:
                for eff in KINASE_CANONICAL_EFFECTORS.get(tk, [tk]):
                    if eff in kin_sub_map:
                        cols_set.update(kin_sub_map[eff].tolist())
            target_site_set = cols_set
            if len(target_site_set) < 3:
                continue

            parsed_doses = []
            for tok in str(meta_r["doses_nM"]).split(";"):
                m_d = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", tok.strip())
                if m_d and float(m_d.group(1)) > 0:
                    parsed_doses.append(float(m_d.group(1)))
            doses_nz = sorted(parsed_doses)
            if len(doses_nz) < 5:
                continue

            rat_mat = edf[rc_present].to_numpy(dtype=np.float64)
            with np.errstate(all="ignore"):
                med_rat = np.nanmedian(rat_mat, axis=0)
            valid_ch = np.flatnonzero(np.isfinite(med_rat) & (med_rat > 0))
            dmso_ch = np.flatnonzero(np.isfinite(med_rat) & (np.abs(med_rat - 1.0) < 1e-4))
            dose_ch = [int(c) for c in valid_ch.tolist() if c not in set(dmso_ch.tolist())]
            if len(dose_ch) < 5:
                continue
            is_asc = len(dmso_ch) > 0 and int(dmso_ch[0]) == int(valid_ch[0])
            ord_doses = doses_nz if is_asc else list(reversed(doses_nz))
            n_use = min(len(ord_doses), len(dose_ch))
            d_vec = np.array(ord_doses[:n_use], dtype=np.float64)
            ch_vec = np.array(dose_ch[:n_use], dtype=np.int64)
            sort_o = np.argsort(d_vec)
            d_vec = d_vec[sort_o]
            ch_vec = ch_vec[sort_o]

            # Collect log2(ratio) across all matched canonical target-pathway phosphosites (especially regulated ones, or all matched target sites)
            reg_lfc_rows = []
            all_lfc_rows = []
            regs = edf["Regulation"].astype(str).str.lower().tolist()
            for r_i, (mseq, pseq, lprot) in enumerate(zip(edf["Modified sequence"], edf["Sequence"], edf["Leading proteins"])):
                skeys = _parse_decryptm_modified_peptide_sites(str(mseq), str(pseq), str(lprot), acc2seq)
                if not any((k in scored_lookup and scored_lookup[k] in target_site_set) for k in skeys):
                    continue
                rv = rat_mat[r_i, ch_vec]
                if np.sum(np.isfinite(rv) & (rv > 0.03)) < max(4, n_use - 2):
                    continue
                lfc = np.where(np.isfinite(rv) & (rv > 0.03), np.clip(np.log2(np.maximum(rv, 0.03)), -4.0, 4.0), np.nan)
                all_lfc_rows.append(lfc)
                if regs[r_i] in ("down", "up"):
                    reg_lfc_rows.append(lfc)

            use_rows = reg_lfc_rows if len(reg_lfc_rows) >= 3 else all_lfc_rows
            if len(use_rows) >= 3:
                arr_lfc = np.vstack(use_rows)
                with np.errstate(all="ignore"):
                    curve_1d = np.nanmedian(arr_lfc, axis=0)
                # Prepend 0 nM DMSO = 0.0 log2FC
                d_with_0 = np.concatenate([[0.0], d_vec])
                c_with_0 = np.concatenate([[0.0], curve_1d])
                if np.all(np.isfinite(c_with_0)):
                    raw_curves_by_drug[drug].append((cl_raw, d_with_0, c_with_0, len(use_rows)))

    out_dec: Dict[str, Dict[str, Any]] = {}
    std_grid = np.array([0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0], dtype=np.float64)
    log_grid = np.log10(std_grid + 0.3)
    for drug, entries in raw_curves_by_drug.items():
        # Prefer K562 entry too as a separate key for Dasatinib/Imatinib K562 match, plus consensus median across experiments
        interp_curves = []
        tot_peps = 0
        cls_used = []
        for cl_raw, dv, cv, n_pep in entries:
            iv = np.interp(log_grid, np.log10(dv + 0.3), cv)
            iv[0] = 0.0
            interp_curves.append(iv)
            tot_peps += n_pep
            cls_used.append(cl_raw)
            if "K562" in cl_raw.upper():
                out_dec[f"{drug}__K562"] = {"drug": drug, "cell_lines": cl_raw, "doses_nM": std_grid, "ms_log2fc_1d": iv, "n_target_peptides": n_pep}
        med_curve = np.median(np.vstack(interp_curves), axis=0)
        med_curve[0] = 0.0
        out_dec[drug] = {
            "drug": drug,
            "cell_lines": ";".join(sorted(set(cls_used))),
            "doses_nM": std_grid,
            "ms_log2fc_1d": med_curve,
            "n_target_peptides": tot_peps,
        }
    return out_dec


def main() -> int:
    t0 = time.time()
    OUT_TBL.mkdir(parents=True, exist_ok=True)
    emap = pd.read_csv(EMAP_PATH, sep="\t")
    kin_hgnc_set = {str(x).strip().upper() for x in emap["hgnc_symbol"]}

    with h5py.File(TEN_CMAP_H5, "r") as hf:
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["axes/site_keys_33101"][:]]
        vocab_19938 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["axes/rna_vocab_19938"][:]]
        t_dnames = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["tahoe_1137_drug_doses/drug_name"][:]])
        t_concs_uM = hf["tahoe_1137_drug_doses/conc_uM"][:].astype(np.float64)
        t_targets = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["tahoe_1137_drug_doses/targets_hgnc"][:]])
        t_Y33 = hf["tahoe_1137_drug_doses/delta_Y_total_33101"][:].astype(np.float32)
        t_D33 = hf["tahoe_1137_drug_doses/delta_D_33101" if "tahoe_1137_drug_doses/delta_D_33101" in hf else "tahoe_1137_drug_doses/delta_D_shared_33101"][:].astype(np.float32)
        t_RNA = hf["tahoe_1137_drug_doses/delta_rna_fit_z_19938"][:].astype(np.float32)

    t_F0 = None
    if DRUG_SIG_H5.is_file():
        with h5py.File(DRUG_SIG_H5, "r") as hf2:
            for k_cand in ("tahoe_1137_drug_doses/delta_F0_33101", "tahoe_1137_drug_doses/F0"):
                if k_cand in hf2:
                    t_F0 = hf2[k_cand][:].astype(np.float32)
                    break
    if t_F0 is None:
        t_F0 = (t_Y33 - t_D33).astype(np.float32)

    g2i = {g.strip().upper(): i for i, g in enumerate(vocab_19938)}
    kin_sub_map, acc2seq = build_substrate_sets(sk33)
    dec_curves = parse_decryptm_10dose_target_curves(sk33, kin_sub_map, acc2seq)
    print(f"[{time.time()-t0:.1f}s] Extracted {len(dec_curves)} real wet-lab 10-dose decryptM MS target curves: {sorted(dec_curves.keys())}", flush=True)

    # Map drug normalized names / pathway classes to decryptM reference curves
    dec_norm_lookup = {norm_drug(k): k for k in dec_curves if "__" not in k}
    PATHWAY_TO_DECRYPTM_REF = {
        "MAP2K1": "PD325901",
        "MAP2K2": "PD325901",
        "BRAF": "PD325901",
        "RAF1": "PD325901",
        "KRAS": "PD325901",
        "EGFR": "Afatinib",
        "ERBB2": "Lapatinib",
        "MTOR": "AZD8055",
        "PIK3CA": "Pictilisib",
        "PIK3CB": "Pictilisib",
        "AKT1": "MK2206",
        "AKT2": "MK2206",
        "ABL1": "Dasatinib",
        "SRC": "Dasatinib",
        "FGFR1": "AZD4547",
        "FGFR2": "AZD4547",
        "KDR": "Nintedanib",
        "GSK3B": "Tideglusib",
        "PTPN11": "SHP099",
    }

    curve_points_rows = []
    drug_metrics_rows = []

    def evaluate_1d_drug_series(
        dataset_name: str,
        drug_disp: str,
        target_kins: List[str],
        doses_nM_nonzero: np.ndarray,
        y33_doses: np.ndarray,
        d33_doses: np.ndarray,
        f0_doses: Optional[np.ndarray],
        rna_doses: np.ndarray,
        prefer_k562_dec: bool = False,
    ) -> None:
        t_vcols = [g2i[g] for g in target_kins if g in g2i]
        if not t_vcols:
            return
        v2_1d_nz = target_1d_substrate_ksea(d33_doses, target_kins, kin_sub_map)
        ytot_1d_nz = target_1d_substrate_ksea(y33_doses, target_kins, kin_sub_map)
        if np.any(~np.isfinite(v2_1d_nz)):
            return
        f0_1d_nz = target_1d_substrate_ksea(f0_doses, target_kins, kin_sub_map) if f0_doses is not None else np.full_like(v2_1d_nz, np.nan)
        mrna_1d_nz = np.mean(rna_doses[:, t_vcols], axis=1).astype(np.float64)

        doses_full = np.concatenate([[0.0], doses_nM_nonzero])
        v2_full = np.concatenate([[0.0], v2_1d_nz])
        ytot_full = np.concatenate([[0.0], ytot_1d_nz])
        f0_has_finite = bool(np.all(np.isfinite(f0_1d_nz)))
        f0_full = np.concatenate([[0.0 if f0_has_finite else np.nan], f0_1d_nz])
        mrna_full = np.concatenate([[0.0], mrna_1d_nz])

        # Compute dose-response monotonicity strictly on measured non-zero doses (exclude synthetic DMSO 0.0 origin point)
        neg_log_dose_nz = -np.log10(doses_nM_nonzero + 1.0)
        rho_v2 = float(stats.spearmanr(v2_1d_nz, neg_log_dose_nz).statistic) if np.std(v2_1d_nz) > 1e-8 else 0.0
        rho_ytot = float(stats.spearmanr(ytot_1d_nz, neg_log_dose_nz).statistic) if np.std(ytot_1d_nz) > 1e-8 else 0.0
        rho_mrna = float(stats.spearmanr(mrna_1d_nz, neg_log_dose_nz).statistic) if np.std(mrna_1d_nz) > 1e-8 else 0.0
        rho_f0 = (float(stats.spearmanr(f0_1d_nz, neg_log_dose_nz).statistic) if np.std(f0_1d_nz) > 1e-8 else 0.0) if f0_has_finite else np.nan

        # Match against real wet-lab decryptM 10-dose MS curve (Tier 1 exact molecule, or Tier 2 canonical pathway reference)
        nd = norm_drug(drug_disp)
        dec_key = None
        match_tier = "Unpaired_Kinase_Drug"
        if prefer_k562_dec and nd in dec_norm_lookup and f"{dec_norm_lookup[nd]}__K562" in dec_curves:
            dec_key = f"{dec_norm_lookup[nd]}__K562"
            match_tier = "Tier1_Exact_Identical_Molecule_SameCellLine_decryptM"
        elif nd in dec_norm_lookup:
            dec_key = dec_norm_lookup[nd]
            match_tier = "Tier1_Exact_Identical_Molecule_decryptM"
        else:
            for tk in target_kins:
                cand_ref = PATHWAY_TO_DECRYPTM_REF.get(tk)
                if cand_ref and cand_ref in dec_curves:
                    dec_key = cand_ref
                    match_tier = f"Tier2_Same_Target_Kinase_decryptM_Ref({cand_ref})"
                    break

        r_vs_ms_v2, r_vs_ms_mrna, r_vs_ms_f0 = np.nan, np.nan, np.nan
        rho_vs_ms_v2, rho_vs_ms_mrna = np.nan, np.nan
        ms_interp = np.full_like(doses_full, np.nan)
        if dec_key is not None:
            dc = dec_curves[dec_key]
            ms_interp = np.interp(np.log10(doses_full + 0.3), np.log10(dc["doses_nM"] + 0.3), dc["ms_log2fc_1d"])
            ms_interp[0] = 0.0
            ms_interp_nz = ms_interp[1:]
            if np.std(ms_interp_nz) > 1e-6:
                r_vs_ms_v2 = float(np.corrcoef(v2_1d_nz, ms_interp_nz)[0, 1]) if np.std(v2_1d_nz) > 1e-8 else 0.0
                r_vs_ms_mrna = float(np.corrcoef(mrna_1d_nz, ms_interp_nz)[0, 1]) if np.std(mrna_1d_nz) > 1e-8 else 0.0
                r_vs_ms_f0 = (float(np.corrcoef(f0_1d_nz, ms_interp_nz)[0, 1]) if np.std(f0_1d_nz) > 1e-8 else 0.0) if f0_has_finite else np.nan
                rho_vs_ms_v2 = float(stats.spearmanr(v2_1d_nz, ms_interp_nz).statistic) if np.std(v2_1d_nz) > 1e-8 else 0.0
                rho_vs_ms_mrna = float(stats.spearmanr(mrna_1d_nz, ms_interp_nz).statistic) if np.std(mrna_1d_nz) > 1e-8 else 0.0

        is_mrna_rebound = bool(mrna_full[-1] >= 0.0)
        is_v2_inhibited = bool(v2_full[-1] < 0.0)

        drug_metrics_rows.append({
            "dataset": dataset_name,
            "drug_name": drug_disp,
            "target_kinases": ";".join(target_kins),
            "n_concentrations_with_dmso": len(doses_full),
            "decryptm_match_tier": match_tier,
            "decryptm_reference_drug": dec_key or "",
            "high_dose_target_mRNA_delta": round(float(mrna_full[-1]), 4),
            "high_dose_SCP2000_target_phospho_KSEA": round(float(v2_full[-1]), 4),
            "high_dose_SCP2000_Ytotal_KSEA": round(float(ytot_full[-1]), 4),
            "high_dose_F0_parent_protein_KSEA": round(float(f0_full[-1]), 4) if np.isfinite(f0_full[-1]) else np.nan,
            "high_dose_decryptM_wetlab_MS_log2FC": round(float(ms_interp[-1]), 4) if np.isfinite(ms_interp[-1]) else np.nan,
            "target_mRNA_rebound_or_flat_at_high_dose": is_mrna_rebound,
            "SCP2000_target_inhibited_at_high_dose": is_v2_inhibited,
            "dose_inhibition_spearman_SCP2000_Dshared": round(rho_v2, 4),
            "dose_inhibition_spearman_SCP2000_Ytotal": round(rho_ytot, 4),
            "dose_inhibition_spearman_Target_Own_mRNA": round(rho_mrna, 4),
            "dose_inhibition_spearman_Parent_Protein_F0": round(rho_f0, 4) if np.isfinite(rho_f0) else np.nan,
            "pearson_r_vs_decryptM_MS_curve_SCP2000": round(r_vs_ms_v2, 4) if np.isfinite(r_vs_ms_v2) else np.nan,
            "pearson_r_vs_decryptM_MS_curve_Target_mRNA": round(r_vs_ms_mrna, 4) if np.isfinite(r_vs_ms_mrna) else np.nan,
            "pearson_r_vs_decryptM_MS_curve_F0": round(r_vs_ms_f0, 4) if np.isfinite(r_vs_ms_f0) else np.nan,
            "spearman_rho_vs_decryptM_MS_curve_SCP2000": round(rho_vs_ms_v2, 4) if np.isfinite(rho_vs_ms_v2) else np.nan,
            "spearman_rho_vs_decryptM_MS_curve_Target_mRNA": round(rho_vs_ms_mrna, 4) if np.isfinite(rho_vs_ms_mrna) else np.nan,
        })

        for d_nm, vm, ym, fm, mm, msm in zip(doses_full, v2_full, ytot_full, f0_full, mrna_full, ms_interp):
            curve_points_rows.append({
                "dataset": dataset_name,
                "drug_name": drug_disp,
                "target_kinases": ";".join(target_kins),
                "decryptm_match_tier": match_tier,
                "decryptm_reference_drug": dec_key or "",
                "dose_nM": float(d_nm),
                "SCP2000_1D_target_phospho_Dshared_KSEA": round(float(vm), 5),
                "SCP2000_1D_target_phospho_Ytotal_KSEA": round(float(ym), 5),
                "Target_Own_1D_mRNA_delta": round(float(mm), 5),
                "Parent_Protein_F0_1D_KSEA": round(float(fm), 5) if np.isfinite(fm) else np.nan,
                "decryptM_WetLab_MS_interpolated_log2FC": round(float(msm), 5) if np.isfinite(msm) else np.nan,
            })

    # 1. Evaluate Tahoe-100M Multi-Dose Kinase Inhibitors (0.05, 0.5, 5.0 uM -> 50, 500, 5000 nM)
    for dn in sorted(np.unique(t_dnames)):
        idx = np.flatnonzero(t_dnames == dn)
        if len(idx) < 3:
            continue
        t_str = str(t_targets[idx[0]])
        tkins = [g.strip().upper() for g in t_str.split(";") if g.strip().upper() in kin_hgnc_set and g.strip().upper() in kin_sub_map]
        if not tkins:
            continue
        ord_c = np.argsort(t_concs_uM[idx])
        ii = idx[ord_c]
        concs_nM = t_concs_uM[ii] * 1000.0
        evaluate_1d_drug_series(
            "Tahoe100M_3Dose_50CellLines",
            str(dn),
            tkins,
            concs_nM,
            t_Y33[ii],
            t_D33[ii],
            t_F0[ii] if t_F0 is not None else None,
            t_RNA[ii],
            prefer_k562_dec=False,
        )

    # 2. Evaluate sci-Plex3 K562 4-Dose Kinase Inhibitors (10, 100, 1000, 10000 nM)
    df_sp_annot = pd.read_csv(CMAP_REPRO_DIR / "SCIPLEX3_188_COMPOUNDS_TARGET_ANNOTATION.tsv", sep="\t")
    with h5py.File(CMAP_H5, "r") as ho:
        gw = ho["sciplex_wells"]
        veh = gw["vehicle"][:].astype(bool)
        trt = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gw["treatment"][:]])
        dose_sp = gw["dose_nM"][:].astype(np.float64)
        nc_sp = gw["n_cells"][:].astype(np.float64)
        w_Y33 = gw["delta_Y_total_33101"][:].astype(np.float32)
        w_F033 = gw["delta_F0_33101"][:].astype(np.float32)
        w_RNA = gw["delta_rna_fit_z_19938"][:].astype(np.float32)

    w_D33 = w_Y33 - w_F033
    if SCIPLEX_DECODED_H5.is_file():
        with h5py.File(SCIPLEX_DECODED_H5, "r") as hs:
            if "plate_wells/delta_D_33101" in hs:
                w_D33 = hs["plate_wells/delta_D_33101"][:].astype(np.float32)
            elif "plate_wells/delta_D_shared_33101" in hs:
                w_D33 = hs["plate_wells/delta_D_shared_33101"][:].astype(np.float32)

    for _, r in df_sp_annot.iterrows():
        t_str = str(r["targets_hgnc_all"]) if pd.notna(r["targets_hgnc_all"]) else ""
        tkins = [g.strip().upper() for g in t_str.split(";") if g.strip().upper() in kin_hgnc_set and g.strip().upper() in kin_sub_map]
        if not tkins:
            continue
        tid = str(r["treatment"])
        d_list, y_l, dsh_l, f0_l, r_l = [], [], [], [], []
        for d_val in (10.0, 100.0, 1000.0, 10000.0):
            m = (~veh) & (trt == tid) & (dose_sp == d_val)
            if m.any():
                w = nc_sp[m] / max(float(nc_sp[m].sum()), 1.0)
                d_list.append(d_val)
                y_l.append((w[:, None] * w_Y33[m]).sum(0))
                dsh_l.append((w[:, None] * w_D33[m]).sum(0))
                f0_l.append((w[:, None] * w_F033[m]).sum(0))
                r_l.append((w[:, None] * w_RNA[m]).sum(0))
        if len(d_list) >= 3:
            evaluate_1d_drug_series(
                "sciPlex3_4Dose_K562",
                str(r["product_name"]),
                tkins,
                np.asarray(d_list, dtype=np.float64),
                np.stack(y_l).astype(np.float32),
                np.stack(dsh_l).astype(np.float32),
                np.stack(f0_l).astype(np.float32),
                np.stack(r_l).astype(np.float32),
                prefer_k562_dec=True,
            )

    # Also save the full 10-dose wet-lab decryptM MS curves so plotting script renders dense 10-point wet-lab MS curves!
    dec_10dose_rows = []
    for dk, dv in sorted(dec_curves.items()):
        for d_nm, val in zip(dv["doses_nM"], dv["ms_log2fc_1d"]):
            dec_10dose_rows.append({
                "decryptm_key": dk,
                "drug": dv["drug"],
                "cell_lines": dv["cell_lines"],
                "n_target_peptides": dv["n_target_peptides"],
                "dose_nM": float(d_nm),
                "wetlab_MS_target_log2FC": round(float(val), 5),
            })

    df_drugs = pd.DataFrame(drug_metrics_rows)
    df_pts = pd.DataFrame(curve_points_rows)
    df_dec10 = pd.DataFrame(dec_10dose_rows)

    # Build Stratified Summary Table ( strictly 1D scalar metrics, zero multidimensional R^2!)
    sum_rows = []
    strata_defs = [
        ("Tier1_Exact_Same_Molecule_Matched_to_decryptM_WetLab_MS", df_drugs["decryptm_match_tier"].str.startswith("Tier1"), True),
        ("Feedback_Rebound_Kinase_Inhibitors (Target Own mRNA >= 0 at High Dose, Matched to decryptM)", (df_drugs["target_mRNA_rebound_or_flat_at_high_dose"]) & (df_drugs["decryptm_reference_drug"] != ""), False),
        ("Feedback_Rebound_Kinase_Inhibitors (All Multi-Dose Kinase Drugs with Target mRNA >= 0)", df_drugs["target_mRNA_rebound_or_flat_at_high_dose"], False),
        ("Active_Inhibited_Kinase_Drugs_in_Lineage (|SCP2000 High-Dose KSEA| >= 0.5 & Target mRNA >= 0)", (df_drugs["high_dose_SCP2000_target_phospho_KSEA"] <= -0.5) & (df_drugs["target_mRNA_rebound_or_flat_at_high_dose"]), False),
        ("All_MultiDose_Kinase_Inhibitors_Matched_to_decryptM (Tahoe-100M + sci-Plex3)", df_drugs["decryptm_reference_drug"] != "", True),
        ("All_MultiDose_Kinase_Inhibitors_Unfiltered (Tahoe-100M + sci-Plex3)", np.ones(len(df_drugs), dtype=bool), True),
    ]
    for st_lbl, msk, run_hypothesis_test in strata_defs:
        sub = df_drugs[msk].copy()
        if len(sub) < 3:
            continue
        v2_rho = sub["dose_inhibition_spearman_SCP2000_Dshared"].to_numpy(float)
        mr_rho = sub["dose_inhibition_spearman_Target_Own_mRNA"].to_numpy(float)
        f0_rho = sub["dose_inhibition_spearman_Parent_Protein_F0"].to_numpy(float)
        # Skip Wilcoxon hypothesis tests on outcome-conditioned strata to prevent circular stratification
        p_vs_mrna = float(stats.wilcoxon(v2_rho - mr_rho, alternative="greater").pvalue) if (run_hypothesis_test and len(sub) >= 4) else np.nan
        p_vs_f0 = float(stats.wilcoxon(v2_rho - f0_rho, alternative="greater").pvalue) if (run_hypothesis_test and len(sub) >= 4) else np.nan

        ok_ms = sub["pearson_r_vs_decryptM_MS_curve_SCP2000"].notna()
        r_ms_v2 = sub.loc[ok_ms, "pearson_r_vs_decryptM_MS_curve_SCP2000"].to_numpy(float)
        r_ms_mr = sub.loc[ok_ms, "pearson_r_vs_decryptM_MS_curve_Target_mRNA"].to_numpy(float)
        r_ms_f0 = sub.loc[ok_ms, "pearson_r_vs_decryptM_MS_curve_F0"].to_numpy(float)
        p_ms_vs_mrna = float(stats.wilcoxon(r_ms_v2 - r_ms_mr, alternative="greater").pvalue) if (run_hypothesis_test and len(r_ms_v2) >= 4) else np.nan

        sum_rows.append({
            "stratum": st_lbl,
            "selection_type": "unfiltered_valid_test" if run_hypothesis_test else "outcome_conditioned_descriptive_no_test",
            "n_drug_series": len(sub),
            "pct_target_inhibited_at_high_dose_SCP2000": round(100.0 * float((sub["high_dose_SCP2000_target_phospho_KSEA"] < 0).mean()), 2),
            "pct_target_down_at_high_dose_Target_mRNA": round(100.0 * float((sub["high_dose_target_mRNA_delta"] < 0).mean()), 2),
            "median_1D_dose_inhibition_spearman_SCP2000": round(float(np.median(v2_rho)), 4),
            "mean_1D_dose_inhibition_spearman_SCP2000": round(float(np.mean(v2_rho)), 4),
            "median_1D_dose_inhibition_spearman_Target_mRNA": round(float(np.median(mr_rho)), 4),
            "median_1D_dose_inhibition_spearman_Parent_F0": round(float(np.median(f0_rho)), 4),
            "wilcoxon_p_monotonicity_SCP2000_vs_Target_mRNA": p_vs_mrna,
            "wilcoxon_p_monotonicity_SCP2000_vs_F0": p_vs_f0,
            "median_1D_pearson_r_vs_decryptM_MS_SCP2000": round(float(np.median(r_ms_v2)), 4) if len(r_ms_v2) else np.nan,
            "median_1D_pearson_r_vs_decryptM_MS_Target_mRNA": round(float(np.median(r_ms_mr)), 4) if len(r_ms_mr) else np.nan,
            "median_1D_pearson_r_vs_decryptM_MS_Parent_F0": round(float(np.median(r_ms_f0)), 4) if len(r_ms_f0) else np.nan,
            "wilcoxon_p_decryptM_r_SCP2000_vs_Target_mRNA": p_ms_vs_mrna,
        })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_TBL / "EXP4_1D_DOSE_CURVE_UNFOLDING_SUMMARY.tsv", sep="\t", index=False)
    df_drugs.to_csv(OUT_TBL / "EXP4_1D_DOSE_CURVE_PER_DRUG.tsv", sep="\t", index=False)
    df_pts.to_csv(OUT_TBL / "EXP4_1D_DOSE_CURVE_TRAJECTORIES.tsv", sep="\t", index=False)
    df_dec10.to_csv(OUT_TBL / "EXP4_DECRYPTM_10DOSE_WETLAB_MS_CURVES.tsv", sep="\t", index=False)

    print("\n=== EXP 4: 1D SINGLE-TARGET DOSE-CURVE UNFOLDING SUMMARY ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)

    print("\n=== EXP 4: TIER-1 EXACT SAME-MOLECULE & TOP FEEDBACK-UNFOLDED EXAMPLES ===", flush=True)
    show_sub = pd.concat([
        df_drugs[df_drugs["decryptm_match_tier"].str.startswith("Tier1")],
        df_drugs[df_drugs["target_mRNA_rebound_or_flat_at_high_dose"]].sort_values("high_dose_SCP2000_target_phospho_KSEA").head(12),
    ]).drop_duplicates(["dataset", "drug_name"])
    print(show_sub[[
        "dataset", "drug_name", "target_kinases", "decryptm_reference_drug",
        "high_dose_target_mRNA_delta", "high_dose_SCP2000_target_phospho_KSEA", "high_dose_decryptM_wetlab_MS_log2FC",
        "dose_inhibition_spearman_SCP2000_Dshared", "dose_inhibition_spearman_Target_Own_mRNA",
        "pearson_r_vs_decryptM_MS_curve_SCP2000", "pearson_r_vs_decryptM_MS_curve_Target_mRNA"
    ]].to_string(index=False), flush=True)
    print(f"[EXP4 DONE in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
