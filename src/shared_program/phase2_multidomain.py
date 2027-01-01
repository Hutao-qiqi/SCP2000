"""Constructs the multi-domain training cache and auxiliary neural modules for phosphoproteomic
modeling. It implements an uncentered lineage FiLM encoder, a monotone negative-feedback
acute signaling head grounded in PROGENy and directed FOXO/RTK contrasts, and a single-cell
observation head that strips library confounds. This enforces directional feedback biology
while isolating conserved signaling states from tissue and technical effects.
"""
from __future__ import annotations

import csv
import gzip
import importlib.util
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .switches import deterministic_svd_lowrank

DEFAULT_PHASE2_CACHE_DIR = "experiments/bulk/v2_phase2_multidomain_cache_20261125"
VALID_MULTIDOMAIN_MODES: Tuple[str, ...] = ("none", "stage2_merge", "stage12_joint")
VALID_ACUTE_MODES: Tuple[str, ...] = ("all_samples", "contrast_only")

# 14 human PROGENy pathways + 14 directed transcriptional feedback / proliferation / lineage modules = 28 dims
PROGENY_PATHWAYS: Tuple[str, ...] = (
    "Androgen", "EGFR", "Estrogen", "Hypoxia", "JAK-STAT", "MAPK", "NFkB",
    "PI3K", "TGFb", "TNFa", "Trail", "VEGF", "WNT", "p53",
)

DIRECTED_GENE_SETS: Dict[str, Tuple[List[str], List[str]]] = {
    "FOXO_vs_MYC_relief": (
        [
            "FOXO3", "FOXO1", "FOXO4", "PIK3IP1", "TXNIP", "BCL2L11", "HBP1", "CCNG2",
            "MXI1", "BTG1", "BTG2", "KLF2", "KLF4", "SESN1", "SESN3", "FBXO32",
            "CDKN1B", "PINK1", "ULK1", "GABARAPL1", "PNPLA2", "PDK4",
        ],
        [
            "MYC", "ODC1", "LDHA", "HK2", "SLC2A1", "PKM", "ENO1", "RRM2",
            "CCND1", "CDK4", "EIF4EBP1", "EIF4A1", "RPS6", "RPLP0", "NOP56", "FBL",
            "SREBF1", "FASN", "SCD", "ACLY",
        ],
    ),
    "RTK_rebound_vs_DUSP": (
        [
            "IGF1R", "INSR", "IRS1", "IRS2", "ERBB3", "ERBB2", "FGFR2", "FGFR3",
            "PDGFRB", "KIT", "GAB2", "FOXO3", "PIK3IP1",
        ],
        [
            "DUSP6", "DUSP4", "DUSP5", "SPRY2", "SPRY4", "SPRED1", "SPRED2",
            "ETV4", "ETV5", "ETV1", "PHLDA1", "PHLDA2", "EGR1", "FOSL1",
        ],
    ),
    "ERK_IEG_transcriptional_drive": (
        [
            "DUSP6", "DUSP4", "DUSP5", "SPRY2", "SPRY4", "ETV4", "ETV5", "ETV1",
            "PHLDA1", "PHLDA2", "EGR1", "EGR3", "FOSL1", "FOS", "JUNB", "IER3",
            "MAFF", "CCN1", "AREG", "EREG", "HMGA2",
        ],
        ["FOXO3", "TXNIP", "PIK3IP1", "BTG1", "TOB1", "KLF2"],
    ),
    "E2F_CDK_G1S_drive": (
        [
            "E2F1", "E2F2", "CCNE1", "CCNE2", "CCNA2", "CCNB1", "CDK1", "CDK2",
            "MKI67", "TOP2A", "RRM2", "TYMS", "PCNA", "MCM2", "MCM4", "MCM6",
            "MCM7", "CDC6", "CDC20", "AURKA", "AURKB", "PLK1", "BUB1", "FOXM1", "MYBL2",
        ],
        ["CDKN1A", "CDKN1B", "CDKN2B", "BTG1", "BTG2", "CCNG2", "GADD45A", "YPEL3"],
    ),
    "CDKN1A_G1_arrest_relief": (
        ["CDKN1A", "CDKN1B", "BTG1", "BTG2", "CCNG2", "GADD45A", "SESN1", "TP53I3", "MDM2", "FAS"],
        ["E2F1", "CCNA2", "CDK1", "TOP2A", "RRM2", "MKI67", "MCM6", "FOXM1"],
    ),
    "mTORC1_ATF4_anabolism": (
        [
            "ASNS", "PSAT1", "PHGDH", "SHMT2", "MTHFD2", "SLC7A5", "SLC7A11", "SLC1A5",
            "TRIB3", "DDIT4", "VEGFA", "LDHA", "HK2", "PFKP", "FASN", "SCD", "SQLE", "HMGCR",
        ],
        ["TXNIP", "PIK3IP1", "FOXO3", "ULK1", "SESN1", "SESN2", "PRKAB1"],
    ),
    "EGFR_HER_autocrine_drive": (
        [
            "EGFR", "TGFA", "AREG", "EREG", "HBEGF", "BTC", "EPGN", "ITGB4", "ITGA6",
            "KRT16", "KRT17", "SFN", "LAMC2", "LAMA3", "PHLDA1", "DUSP6", "MET",
        ],
        ["FOXO3", "TXNIP", "BCL2L11", "IGFBP3"],
    ),
    "SFK_Focal_Adhesion_drive": (
        [
            "SRC", "YES1", "FYN", "PTK2", "PXN", "CAV1", "CAV2", "AXL", "ITGB1",
            "ITGA5", "ITGAV", "ITGB3", "FN1", "THBS1", "CCN2", "CYR61", "TAGLN",
            "ACTA2", "VIM", "SNAI2", "YAP1", "WWTR1",
        ],
        ["CDH1", "EPCAM", "CLDN3", "CLDN4", "RAB25"],
    ),
    "BCR_TCR_NFkB_acute_drive": (
        [
            "NFKBIA", "NFKBIE", "RELB", "NFKB2", "BIRC3", "TNFAIP3", "CCL3", "CCL4",
            "CD83", "CD69", "EGR2", "EGR3", "MYC", "IRF4", "ICAM1", "TRAF1", "NR4A1", "NR4A3",
        ],
        ["TXNIP", "FOXO1", "KLF2", "BTG1", "SELL", "IL7R"],
    ),
    "PI3K_PTEN_AKT_steady_drive": (
        [
            "AKT1", "AKT2", "PIK3CA", "MTOR", "RPS6KB1", "SLC2A1", "HK2", "LDHA",
            "FASN", "SCD", "SREBF1", "MYC", "CCND1", "BCL2L1", "MCL1",
        ],
        ["PTEN", "PIK3IP1", "INPP4B", "PHLPP1", "FOXO3", "TXNIP", "BCL2L11"],
    ),
    "JAK_STAT_cytokine_drive": (
        ["STAT1", "STAT3", "SOCS1", "SOCS3", "IRF1", "IRF9", "ISG15", "MX1", "OAS1", "CXCL10", "GBP1", "PIM1"],
        [],
    ),
    "EMT_mesenchymal_vs_epithelial": (
        ["VIM", "FN1", "ZEB1", "ZEB2", "SNAI2", "TWIST1", "CDH2", "COL1A1", "COL3A1", "SPARC", "AXL"],
        ["CDH1", "EPCAM", "OCLN", "CLDN4", "CLDN7", "KRT8", "KRT18", "KRT19", "GRHL2"],
    ),
    "Lymphoid_Heme_lineage": (
        ["PTPRC", "CD3D", "CD3E", "CD2", "LCK", "ZAP70", "CD19", "MS4A1", "CD79A", "BTK", "SYK", "LYN", "IKZF1"],
        ["EPCAM", "KRT8", "KRT18", "COL1A1", "FN1"],
    ),
    "Neural_Glial_lineage": (
        ["SOX2", "SOX9", "OLIG2", "GFAP", "S100B", "NCAM1", "MAP2", "TUBB3", "PTPRZ1", "BCAN", "NES"],
        ["EPCAM", "KRT8", "PTPRC"],
    ),
}


def _resolve_raw_cohorts_root(ws: Path) -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    return Path(val).expanduser().resolve() if val else ws


def _resolve_intermediates_root(ws: Path, default_rel: str) -> Path:
    val = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if val:
        p = Path(val).expanduser()
        return p.resolve() if p.is_absolute() else (ws / p)
    return ws / default_rel


def _resolve_first_existing(candidates: Sequence[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    return None


def _load_module_if_exists(mod_name: str, mod_path: Optional[Path]) -> Optional[Any]:
    if mod_path is None or not mod_path.is_file():
        return None
    sys_saved = list(sys.path)
    try:
        sys.path.insert(0, str(mod_path.parent))
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = sys_saved


def _load_canonical_kinase_404_names(ws: Path) -> List[str]:
    raw_root = _resolve_raw_cohorts_root(ws)
    kin_path = _resolve_first_existing([
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
        raw_root / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
    ])
    if kin_path is not None:
        kin_df = pd.read_csv(kin_path, sep="\t")
        if "kinase_404_name" in kin_df.columns:
            return kin_df["kinase_404_name"].astype(str).tolist()
    ref_path = Path(__file__).resolve().parent / "kinase_hgnc_reference.tsv"
    if ref_path.is_file():
        ref_df = pd.read_csv(ref_path, sep="\t")
        if "enzyme_type" in ref_df.columns:
            ref_df = ref_df[ref_df["enzyme_type"].astype(str) == "kinase_404"]
        col = "enzyme_name" if "enzyme_name" in ref_df.columns else ref_df.columns[0]
        return ref_df[col].astype(str).tolist()
    return []


def _load_canonical_kinase_substrate_maps(
    ws: Path,
    catalogue_site_keys: Sequence[str],
    *,
    require_f_axis: bool = False,
) -> Dict[str, Any]:
    """Load kinase->site_index maps; never substitute catalogue_site_keys for the F[:, :33101] axis when require_f_axis=True."""
    raw_root = _resolve_raw_cohorts_root(ws)
    cat_keys = [str(k) for k in catalogue_site_keys]
    cat_lookup = {k: i for i, k in enumerate(cat_keys)}

    s3_path = _resolve_first_existing([
        ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py",
        raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py",
    ])
    if require_f_axis:
        if s3_path is None:
            raise FileNotFoundError(
                "Unable to locate step3_paired_multiomics_anchor.py for the F[:, :33101] site axis."
            )
        s3_mod = _load_module_if_exists("_s3_kin_prior", s3_path)
        if s3_mod is None or not hasattr(s3_mod, "build_site_and_kinase_maps"):
            raise ValueError(
                f"{s3_path} does not expose build_site_and_kinase_maps() for the F[:, :33101] site axis."
            )
        s3_maps = s3_mod.build_site_and_kinase_maps()
        if not isinstance(s3_maps, Mapping) or "site_keys" not in s3_maps or len(s3_maps["site_keys"]) == 0:
            raise ValueError(
                "step3_paired_multiomics_anchor.build_site_and_kinase_maps() returned missing or empty site_keys."
            )
        return {**s3_maps, "site_keys_source": "step3"}

    prior_tsv = _resolve_first_existing([
        ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        raw_root / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
    ])
    if prior_tsv is not None:
        gene_pos_lookup: Dict[str, List[int]] = {}
        kin_edges: Dict[str, List[int]] = {}
        with prior_tsv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            fnames = set(reader.fieldnames or [])
            has_site_col = "has_site" if "has_site" in fnames else None
            kin_col = next(
                (
                    c
                    for c in (
                        "kinase_hgnc",
                        "kinase_gene",
                        "kinase_symbol",
                        "kinase",
                        "enzyme_genesymbol",
                        "enzyme",
                        "KINASE",
                    )
                    if c in fnames
                ),
                None,
            )
            sk_col = next(
                (c for c in ("site_key", "substrate_site_key", "site_id", "phosphosite_key") if c in fnames),
                None,
            )
            acc_col = next(
                (
                    c
                    for c in ("substrate_uniprot", "substrate_acc", "substrate", "uniprot_id", "uniprot", "SUB_ACC_ID")
                    if c in fnames
                ),
                None,
            )
            gene_col = next(
                (c for c in ("substrate_gene", "substrate_genesymbol", "SUB_GENE") if c in fnames),
                None,
            )
            pos_col = next(
                (c for c in ("substrate_site", "residue_pos", "site", "mod_rsd", "SUB_MOD_RSD") if c in fnames),
                None,
            )
            res_col = next((c for c in ("residue_type", "residue", "res") if c in fnames), None)
            off_col = next((c for c in ("residue_offset", "position", "pos") if c in fnames), None)
            if gene_col is not None:
                uniprot_p = _resolve_first_existing([
                    ws / "reference/uniprot_reviewed_human.tsv",
                    raw_root / "reference/uniprot_reviewed_human.tsv",
                ])
                if uniprot_p is not None:
                    acc_to_gene_local: Dict[str, str] = {}
                    with uniprot_p.open("r", encoding="utf-8") as ufh:
                        for urow in csv.DictReader(ufh, delimiter="\t"):
                            u_acc = str(urow.get("Entry", "") or "").strip()
                            g_str = str(urow.get("Gene Names (primary)", "") or "").strip()
                            if u_acc and g_str and g_str.lower() != "nan":
                                acc_to_gene_local[u_acc] = g_str.split()[0].split(";")[0].upper()
                    for ci, ck in enumerate(cat_keys):
                        parts = ck.split(":", 1)
                        if len(parts) == 2:
                            gn = acc_to_gene_local.get(parts[0], "")
                            if gn:
                                gene_pos_lookup.setdefault(f"{gn}:{parts[1].upper()}", []).append(ci)
            if kin_col is not None:
                for row in reader:
                    if has_site_col is not None:
                        hs = str(row.get(has_site_col, "") or "").strip().lower()
                        if hs in ("false", "0", "", "nan", "none"):
                            continue
                    kn = str(row.get(kin_col, "") or "").strip().upper()
                    if not kn or kn == "NAN":
                        continue
                    matched: List[int] = []
                    if sk_col is not None:
                        sk_val = str(row.get(sk_col, "") or "").strip()
                        ci = cat_lookup.get(sk_val)
                        if ci is not None:
                            matched.append(ci)
                    if not matched:
                        rp = ""
                        if pos_col is not None:
                            raw_pos = str(row.get(pos_col, "") or "").strip()
                            if raw_pos and raw_pos.lower() != "nan":
                                ci = cat_lookup.get(raw_pos)
                                if ci is not None:
                                    matched.append(ci)
                                else:
                                    rp = raw_pos.split("-", 1)[0].upper()
                        if not matched and not rp and res_col is not None and off_col is not None:
                            rt = str(row.get(res_col, "") or "").strip().upper()
                            ro = str(row.get(off_col, "") or "").strip()
                            if rt and ro and rt != "NAN" and ro.isdigit():
                                rp = f"{rt}{ro}"
                        if not matched and rp and acc_col is not None:
                            acc = str(row.get(acc_col, "") or "").split("-", 1)[0].strip()
                            ci = cat_lookup.get(f"{acc}:{rp}") if acc else None
                            if ci is not None:
                                matched.append(ci)
                        if not matched and rp and gene_col is not None:
                            gn = str(row.get(gene_col, "") or "").strip().upper()
                            if gn and gn != "NAN":
                                matched.extend(gene_pos_lookup.get(f"{gn}:{rp}", ()))
                    if matched:
                        kin_edges.setdefault(kn, []).extend(matched)
        if kin_edges:
            return {
                "site_keys": cat_keys,
                "kin_edges": {k: sorted(set(v)) for k, v in kin_edges.items()},
                "site_keys_source": "catalogue",
            }

    s3_mod = _load_module_if_exists("_s3_kin_prior", s3_path)
    if s3_mod is not None and hasattr(s3_mod, "build_site_and_kinase_maps"):
        s3_maps = s3_mod.build_site_and_kinase_maps()
        return {**s3_maps, "site_keys_source": "step3"}
    return {"site_keys": cat_keys, "kin_edges": {}, "site_keys_source": "catalogue_empty"}



def build_acute_and_kinase_prior_pack(
    ws: Path,
    rna_keys: Sequence[str],
    fit_rna: np.ndarray,
    fit_studies: Sequence[str],
    fit_group_ids: np.ndarray,
    catalogue_site_keys: Sequence[str],
    kinase404_raw: np.ndarray,
) -> Dict[str, Any]:
    """Construct pure-RNA PROGENy+FOXO/RTK projection matrices and static 5-axis kinase-substrate masks."""
    genes = [str(g).strip().upper() for g in rna_keys]
    g2i = {g: i for i, g in enumerate(genes)}
    g_dim = len(genes)

    prog_path = ws / "01_data/pathway_prior/raw/progeny_20261121/progeny_human_top500.tsv"
    prog_df = pd.read_csv(prog_path, sep="\t")

    cols_w: List[np.ndarray] = []
    col_names: List[str] = []

    for pw in PROGENY_PATHWAYS:
        vec = np.zeros(g_dim, dtype=np.float32)
        sub = prog_df[prog_df["source"] == pw]
        for _, r in sub.iterrows():
            gi = g2i.get(str(r["target"]).strip().upper())
            if gi is not None:
                vec[gi] = float(r["weight"])
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec /= nrm
        cols_w.append(vec)
        col_names.append(f"PROGENy_{pw}")

    for d_name, (pos_g, neg_g) in DIRECTED_GENE_SETS.items():
        vec = np.zeros(g_dim, dtype=np.float32)
        pos_idx = [g2i[g] for g in pos_g if g in g2i]
        neg_idx = [g2i[g] for g in neg_g if g in g2i]
        if pos_idx:
            vec[pos_idx] = 1.0 / float(len(pos_idx))
        if neg_idx:
            vec[neg_idx] -= 1.0 / float(len(neg_idx))
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec /= nrm
        cols_w.append(vec)
        col_names.append(d_name)

    w_acute = np.column_stack(cols_w).astype(np.float32)  # [19938, 28]
    r_fit_clean = np.nan_to_num(fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw_fit = r_fit_clean @ w_acute
    mu_fit = raw_fit.mean(axis=0).astype(np.float32)
    sd_fit = np.maximum(raw_fit.std(axis=0), 1e-5).astype(np.float32)

    st_arr = np.asarray(fit_studies).astype(str)
    r_fit_ws = r_fit_clean.copy()
    for s in np.unique(st_arr):
        sel = st_arr == s
        if sel.sum() >= 2:
            r_fit_ws[sel] -= r_fit_ws[sel].mean(axis=0, keepdims=True)
    ws_fit = r_fit_ws @ w_acute
    sd_ws_fit = np.maximum(ws_fit.std(axis=0), 1e-5).astype(np.float32)

    max_g = 256
    rna_g_means = np.zeros((max_g, 28), dtype=np.float32)
    rna_g_has = np.zeros((max_g,), dtype=bool)
    for g in np.unique(fit_group_ids):
        gi = int(g)
        if 0 <= gi < max_g:
            rna_g_means[gi] = raw_fit[fit_group_ids == gi].mean(axis=0).astype(np.float32)
            rna_g_has[gi] = True

    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    r_t = torch.from_numpy(r_fit_clean - r_fit_clean.mean(axis=0, keepdims=True))
    _, _, v_lin = deterministic_svd_lowrank(r_t, q=256, niter=(1 if is_smoke else 4), seed=20261501)
    lin_basis = v_lin.numpy().astype(np.float32)
    lin_fit_proj = r_fit_clean @ lin_basis
    lin_mu = lin_fit_proj.mean(axis=0).astype(np.float32)
    lin_sd = np.maximum(lin_fit_proj.std(axis=0), 1e-5).astype(np.float32)

    k404_names = _load_canonical_kinase_404_names(ws)
    k404_idx = {k: i for i, k in enumerate(k404_names)}
    maps = _load_canonical_kinase_substrate_maps(ws, catalogue_site_keys)

    cat_lookup = {str(k): i for i, k in enumerate(catalogue_site_keys)}
    axis_site_keys = [str(k) for k in maps["site_keys"]]

    AXIS_PSP_KINASES: List[List[str]] = [
        ["MAPK1", "MAPK3", "MAP2K1", "MAP2K2", "BRAF", "RAF1", "RPS6KA1", "RPS6KA2", "RPS6KA3"],
        ["AKT1", "AKT2", "AKT3", "MTOR", "RPS6KB1", "RPS6KB2", "SGK1", "PDPK1"],
        ["CDK4", "CDK6", "CDK2", "CDK1"],
        ["EGFR", "ERBB2", "ERBB4", "MET", "FGFR1", "FGFR2", "IGF1R", "INSR"],
        ["SRC", "FYN", "LYN", "YES1", "LCK", "HCK", "ABL1", "PTK2", "BTK", "SYK"],
    ]
    AXIS_K404_NAMES: List[List[str]] = [
        ["ERK1", "ERK2", "MEK1", "MEK2", "RSK1", "RSK2", "RSK3", "RSK4", "BRAF", "RAF1"],
        ["AKT1", "AKT2", "AKT3", "MTOR", "P70S6K", "P70S6KB", "SGK1", "PDK1"],
        ["CDK4", "CDK6", "CDK2", "CDK1", "CDK3"],
        ["EGFR", "HER2", "HER4", "MET", "FGFR1", "FGFR2", "IGF1R", "INSR"],
        ["SRC", "FYN", "LYN", "YES", "LCK", "HCK", "ABL1", "FAK", "BTK", "SYK"],
    ]

    n_cat = len(catalogue_site_keys)
    m_kin = np.zeros((n_cat, 5), dtype=np.float32)
    k404_clean = np.nan_to_num(kinase404_raw.astype(np.float32), nan=0.0)

    for ax_i in range(5):
        for kn in AXIS_PSP_KINASES[ax_i]:
            for col_idx in maps["kin_edges"].get(kn, []):
                if 0 <= int(col_idx) < len(axis_site_keys):
                    sk = axis_site_keys[int(col_idx)]
                    ci = cat_lookup.get(sk)
                    if ci is not None:
                        m_kin[ci, ax_i] = 1.0
        k_cols = [k404_idx[nm] for nm in AXIS_K404_NAMES[ax_i] if nm in k404_idx]
        if k_cols:
            max_pct = k404_clean[:, k_cols].max(axis=1)
            motif_w = np.clip((max_pct - 96.0) / 4.0, 0.0, 1.0) * 0.45
            m_kin[:, ax_i] = np.maximum(m_kin[:, ax_i], motif_w)

    return {
        "col_names": col_names,
        "w_acute": w_acute,
        "mu_fit": mu_fit,
        "sd_fit": sd_fit,
        "sd_ws_fit": sd_ws_fit,
        "rna_g_means": rna_g_means,
        "rna_g_has": rna_g_has,
        "lin_basis": lin_basis,
        "lin_mu": lin_mu,
        "lin_sd": lin_sd,
        "m_kin_catalogue": m_kin,
    }


class NativeLineageEncoder(nn.Module):
    """Uncentered 19,938-gene human cellular lineage encoder driving 3-layer FiLM."""

    def __init__(
        self,
        rna_dim: int = 19938,
        prior_dim: int = 333,
        lineage_svd_dim: int = 256,
        out_dim: int = 256,
        dropout_p: float = 0.20,
        *,
        mask_noise_genes: bool = False,
        split_prior_norm: bool = False,
        split_prior_gated: bool = False,
        lowrank_skip_dim: int = 0,
        pure_lineage_no_acute_tail: bool = False,
        pathway_head_dim: int = 305,
        acute_tail_dim: int = 28,
    ):
        super().__init__()
        self.rna_dim = int(rna_dim)
        self.prior_dim = int(prior_dim)
        self.lineage_svd_dim = int(lineage_svd_dim)
        self.out_dim = int(out_dim)
        self.dropout_p = float(dropout_p)
        self.mask_noise_genes = bool(mask_noise_genes)
        self.split_prior_norm = bool(split_prior_norm)
        self.split_prior_gated = bool(split_prior_gated)
        self.lowrank_skip_dim = max(0, int(lowrank_skip_dim))
        self.pure_lineage_no_acute_tail = bool(pure_lineage_no_acute_tail)
        self.pathway_head_dim = int(pathway_head_dim)
        self.acute_tail_dim = max(0, int(acute_tail_dim))
        if self.split_prior_norm and self.split_prior_gated:
            self.raw_lin_pw_gate: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-0.65, dtype=torch.float32))
        else:
            self.raw_lin_pw_gate = None

        self.register_buffer("ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("lin_basis", torch.zeros((self.rna_dim, self.lineage_svd_dim), dtype=torch.float32))
        self.register_buffer("lin_mu", torch.zeros((self.lineage_svd_dim,), dtype=torch.float32))
        self.register_buffer("lin_sd", torch.ones((self.lineage_svd_dim,), dtype=torch.float32))
        self.register_buffer("fit_out_mean", torch.zeros((self.out_dim,), dtype=torch.float32))
        if self.mask_noise_genes:
            self.register_buffer("rna_keep_mask", torch.ones((self.rna_dim,), dtype=torch.bool))
        else:
            self.rna_keep_mask = None

        in_dim = self.lineage_svd_dim + self.prior_dim
        pw_dim = self.pathway_head_dim + self.acute_tail_dim
        if self.split_prior_norm and self.prior_dim > pw_dim:
            cx_dim = self.prior_dim - pw_dim
            self.lin_block_norm = nn.LayerNorm(self.lineage_svd_dim)
            self.pw_block_norm = nn.LayerNorm(pw_dim)
            self.cx_block_norm = nn.LayerNorm(cx_dim)
            self.in_norm = nn.Identity()
        else:
            self.lin_block_norm = None
            self.pw_block_norm = None
            self.cx_block_norm = None
            self.in_norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        if self.lowrank_skip_dim > 0:
            # Low-rank bottleneck skip to stabilize conditioning on wide prior projections
            self.skip = None
            self.skip_down: Optional[nn.Linear] = nn.Linear(in_dim, self.lowrank_skip_dim, bias=False)
            self.skip_up: Optional[nn.Linear] = nn.Linear(self.lowrank_skip_dim, out_dim)
            nn.init.normal_(self.skip_down.weight, mean=0.0, std=0.75 / math.sqrt(float(in_dim)))
            nn.init.orthogonal_(self.skip_up.weight, gain=0.45)
            nn.init.zeros_(self.skip_up.bias)
            nn.init.normal_(self.net[0].weight, mean=0.0, std=0.80 / math.sqrt(float(in_dim)))
            nn.init.zeros_(self.net[0].bias)
            nn.init.orthogonal_(self.net[2].weight, gain=0.45)
            nn.init.zeros_(self.net[2].bias)
        else:
            self.skip = nn.Linear(in_dim, out_dim)
            self.skip_down = None
            self.skip_up = None
            nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.net[-1].bias)
            nn.init.normal_(self.skip.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.skip.bias)
        self.out_norm = nn.LayerNorm(out_dim)

    def conditioning_reg_loss(self) -> Tensor:
        """Keep `net[2]` well-conditioned and bound wide input projections."""
        w2 = self.net[2].weight.float()
        gram = w2.T @ w2
        tr_mean = (gram.diagonal().mean().detach()).clamp_min(1e-4)
        eye = torch.eye(w2.shape[1], device=w2.device, dtype=torch.float32)
        iso_pen = ((gram / tr_mean - eye).square().mean()) * 0.0025
        if self.skip_down is not None and self.skip_up is not None:
            sd_w = self.skip_down.weight.float()
            g_sd = sd_w @ sd_w.T
            tr_sd = (g_sd.diagonal().mean().detach()).clamp_min(1e-4)
            eye_r = torch.eye(sd_w.shape[0], device=sd_w.device, dtype=torch.float32)
            iso_pen = iso_pen + ((g_sd / tr_sd - eye_r).square().mean()) * 0.002
        return iso_pen

    @torch.no_grad()
    def set_rna_keep_mask(self, keep_mask: np.ndarray) -> None:
        if self.rna_keep_mask is not None:
            self.rna_keep_mask.copy_(torch.as_tensor(keep_mask, dtype=torch.bool, device=self.rna_keep_mask.device))

    @torch.no_grad()
    def set_lineage_basis(self, lin_basis: np.ndarray, lin_mu: np.ndarray, lin_sd: np.ndarray) -> None:
        dev = self.lin_basis.device
        self.lin_basis.copy_(torch.as_tensor(lin_basis, dtype=torch.float32, device=dev))
        self.lin_mu.copy_(torch.as_tensor(lin_mu, dtype=torch.float32, device=dev))
        self.lin_sd.copy_(torch.as_tensor(lin_sd, dtype=torch.float32, device=dev))
        self.ready.fill_(True)

    def _apply_skip(self, x_in: Tensor) -> Tensor:
        if self.skip_down is not None and self.skip_up is not None:
            return self.skip_up(self.skip_down(x_in))
        assert self.skip is not None
        return self.skip(x_in)

    def _encode_uncentered(
        self,
        rna: Tensor,
        full_priors: Tensor,
        *,
        deterministic: bool = False,
        allow_gate_grad: bool = False,
    ) -> Tensor:
        r_clean = torch.nan_to_num(rna.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if self.rna_keep_mask is not None:
            r_clean = r_clean * self.rna_keep_mask.to(r_clean.dtype)[None, :]
        z_lin = (torch.matmul(r_clean, self.lin_basis.float()) - self.lin_mu[None, :]) / self.lin_sd[None, :].clamp_min(1e-5)
        p_clean = torch.nan_to_num(full_priors.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if self.pw_block_norm is not None and self.cx_block_norm is not None and self.lin_block_norm is not None:
            p_head = p_clean[:, :self.pathway_head_dim]
            if self.acute_tail_dim > 0:
                p_tail = torch.zeros_like(p_clean[:, -self.acute_tail_dim:]) if self.pure_lineage_no_acute_tail else p_clean[:, -self.acute_tail_dim:]
                p_pw = torch.cat([p_head, p_tail], dim=-1)
                p_cx = p_clean[:, self.pathway_head_dim : -self.acute_tail_dim]
            else:
                p_pw = p_head
                p_cx = p_clean[:, self.pathway_head_dim:]
            in_tot = float(self.lineage_svd_dim + self.prior_dim)
            if self.raw_lin_pw_gate is not None:
                rg_l = self.raw_lin_pw_gate if allow_gate_grad else self.raw_lin_pw_gate.detach()
                g_lin = torch.sigmoid(rg_l)
                zl_n = self.lin_block_norm(z_lin) * ((in_tot / (2.5 * float(self.lineage_svd_dim))) ** 0.5)
                pw_n = self.pw_block_norm(p_pw) * ((in_tot / (3.0 * float(p_pw.shape[-1]))) ** 0.5) * (0.20 + 0.80 * g_lin) * (0.35 if self.pure_lineage_no_acute_tail else 1.0)
                cx_n = self.cx_block_norm(p_cx) * ((in_tot / (1.8 * float(p_cx.shape[-1]))) ** 0.5)
            else:
                zl_n = self.lin_block_norm(z_lin) * ((in_tot / (3.0 * float(self.lineage_svd_dim))) ** 0.5)
                pw_n = self.pw_block_norm(p_pw) * ((in_tot / (3.0 * float(p_pw.shape[-1]))) ** 0.5)
                cx_n = self.cx_block_norm(p_cx) * ((in_tot / (3.0 * float(p_cx.shape[-1]))) ** 0.5)
            x = torch.cat([zl_n, pw_n, cx_n], dim=-1)
        else:
            if self.pure_lineage_no_acute_tail and self.acute_tail_dim > 0 and p_clean.shape[-1] >= self.acute_tail_dim:
                p_clean = torch.cat(
                    [p_clean[:, :-self.acute_tail_dim], torch.zeros_like(p_clean[:, -self.acute_tail_dim:])],
                    dim=-1,
                )
            x = self.in_norm(torch.cat([z_lin, p_clean], dim=-1))
        if self.training and not deterministic and self.dropout_p > 0.0:
            x_d = F.dropout(x, p=self.dropout_p, training=True)
            h = F.dropout(F.gelu(self.net[0](x_d)), p=self.dropout_p, training=True)
            raw = 0.50 * self._apply_skip(x_d) + 0.50 * self.net[2](h)
        else:
            raw = 0.50 * self._apply_skip(x) + 0.50 * self.net(x)
        return self.out_norm(raw)

    @torch.no_grad()
    def refresh_fit_anchor(self, fit_rna: Tensor, fit_full_priors: Tensor) -> None:
        if not bool(self.ready.item()):
            return
        raw_fit = self._encode_uncentered(fit_rna, fit_full_priors, deterministic=True)
        self.fit_out_mean.copy_(raw_fit.mean(dim=0))

    def forward(
        self,
        rna: Tensor,
        full_priors: Tensor,
        ref_fit_rna: Optional[Tensor] = None,
        ref_fit_full_priors: Optional[Tensor] = None,
        *,
        group_ids: Optional[Tensor] = None,
        deterministic: bool = False,
        allow_gate_grad: bool = False,
    ) -> Tensor:
        if not bool(self.ready.item()):
            return rna.new_zeros((rna.shape[0], self.out_dim))
        raw = self._encode_uncentered(rna, full_priors, deterministic=deterministic, allow_gate_grad=allow_gate_grad)
        if ref_fit_rna is not None and ref_fit_full_priors is not None and ref_fit_rna.shape[0] > 0:
            with torch.no_grad():
                ref_mean = self._encode_uncentered(ref_fit_rna, ref_fit_full_priors, deterministic=True).mean(dim=0, keepdim=True)
        else:
            ref_mean = self.fit_out_mean[None, :]
        out = raw - ref_mean
        if self.training and self.pure_lineage_no_acute_tail and group_ids is not None and out.shape[0] >= 2:
            # During training only, pool isogenic perturbation / metacell groups ((180<=gid<256) or (960<=gid<990))
            # so acute stimulation or KO does not fabricate lineage shifts; eval mode stays strictly sample-independent.
            iso_mask = ((group_ids >= 180) & (group_ids < 256)) | ((group_ids >= 960) & (group_ids < 990))
            if bool(iso_mask.any().item()):
                out = out.clone()
                for ug in torch.unique(group_ids[iso_mask]).tolist():
                    sel_u = group_ids == int(ug)
                    if int(sel_u.sum().item()) >= 2:
                        out[sel_u] = out[sel_u].mean(dim=0, keepdim=True)
        return out.to(rna.dtype)


class MonotoneAcuteFeedbackHead(nn.Module):
    """PROGENy + Directed FOXO/RTK Acute Feedback Module with Non-Positive Monotone Guarantee (-softplus(w) <= 0).

    Supports:
      - `acute_mode == 'all_samples'` (legacy compatibility)
      - `acute_mode == 'contrast_only'` (disequilibrium-gated):
          * Steady-state single samples never apply negative weights to RTK receptors (`ERBB2/ERBB3/IGF1R/IRS`)
            and never compress positive signaling by `0.04x`; non-positive FOXO arrest on single samples only
            activates under explicit disequilibrium (`FOXO` elevated while `MAPK/IEG` targets are suppressed).
          * Paired acute contrasts (`forward_paired_contrast(rna_trt, rna_ctl)`) apply full `-softplus(w) <= 0`
            to both `Delta FOXO` and `Delta RTK_rebound` (`ERBB3/IGF1R/IRS1/2` acute drug rebound).
    """

    def __init__(
        self,
        rna_dim: int = 19938,
        n_acute_priors: int = 28,
        n_axes: int = 5,
        program_dim: int = 64,
        acute_mode: str = "all_samples",
        init_nonzero_du: bool = True,
        strict_contrast_only: bool = False,
        single_site_scale: float = 15.0,
        ablate_prior_injection: bool = False,
        heldout_edge_mask: Optional[Any] = None,
        allow_eval_batch_pooling: bool = False,
    ):
        super().__init__()
        if acute_mode not in VALID_ACUTE_MODES:
            raise ValueError(f"Unsupported acute_mode={acute_mode!r}; expected {VALID_ACUTE_MODES}")
        self.rna_dim = int(rna_dim)
        self.n_acute_priors = int(n_acute_priors)
        self.n_axes = int(n_axes)
        self.program_dim = int(program_dim)
        self.acute_mode = str(acute_mode)
        self.strict_contrast_only = bool(strict_contrast_only)
        self.single_site_scale = float(single_site_scale)
        self.ablate_prior_injection = bool(ablate_prior_injection)
        self.allow_eval_batch_pooling = bool(allow_eval_batch_pooling)
        self._heldout_edge_mask: Optional[Tensor] = None
        self._fit_single_mono_mean_loaded: bool = False

        self.register_buffer("ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("w_acute", torch.zeros((self.rna_dim, self.n_acute_priors), dtype=torch.float32))
        self.register_buffer("mu_fit", torch.zeros((self.n_acute_priors,), dtype=torch.float32))
        self.register_buffer("sd_fit", torch.ones((self.n_acute_priors,), dtype=torch.float32))
        self.register_buffer("sd_ws_fit", torch.ones((self.n_acute_priors,), dtype=torch.float32))
        self.register_buffer("rna_g_means", torch.zeros((256, self.n_acute_priors), dtype=torch.float32))
        self.register_buffer("rna_g_has", torch.zeros((256,), dtype=torch.bool))
        self.register_buffer("m_kin_catalogue", torch.zeros((133113, self.n_axes), dtype=torch.float32))
        self.register_buffer("m_kin_single_norm", torch.zeros((133113, self.n_axes), dtype=torch.float32), persistent=False)
        self.register_buffer("fit_mono_mean", torch.zeros((self.n_axes,), dtype=torch.float32))
        self.register_buffer("fit_single_mono_mean", torch.zeros((self.n_axes,), dtype=torch.float32), persistent=False)

        self.recalibrated_init = bool(init_nonzero_du)
        if self.recalibrated_init:
            # Recalibrated initialization with active axis amplitude and rank-5 orthogonal projection on acute_to_du
            self.raw_w_neg_feedback = nn.Parameter(torch.full((self.n_axes, 2), 0.35, dtype=torch.float32))
            self.raw_w_pos_drive = nn.Parameter(torch.full((self.n_axes, 2), 0.45, dtype=torch.float32))
            self.raw_axis_amp = nn.Parameter(torch.full((self.n_axes,), -0.85, dtype=torch.float32))
            self.acute_to_du = nn.Linear(self.n_axes, self.program_dim, bias=False)
            nn.init.orthogonal_(self.acute_to_du.weight, gain=0.04)
        else:
            self.raw_w_neg_feedback = nn.Parameter(torch.zeros((self.n_axes, 2), dtype=torch.float32))
            self.raw_w_pos_drive = nn.Parameter(torch.zeros((self.n_axes, 2), dtype=torch.float32))
            self.raw_axis_amp = nn.Parameter(torch.full((self.n_axes,), -2.1, dtype=torch.float32))
            self.acute_to_du = nn.Linear(self.n_axes, self.program_dim, bias=False)
            nn.init.zeros_(self.acute_to_du.weight)
        if heldout_edge_mask is not None:
            self.set_heldout_edge_mask(heldout_edge_mask)

    @property
    def neg_feedback_weights(self) -> Tensor:
        """Strictly non-positive monotone weights (-softplus(w) <= 0)."""
        return -F.softplus(self.raw_w_neg_feedback)

    @property
    def pos_drive_weights(self) -> Tensor:
        return F.softplus(self.raw_w_pos_drive)

    @torch.no_grad()
    def set_heldout_edge_mask(self, heldout_edge_mask: Optional[Any]) -> None:
        """Set or clear optional boolean mask of held-out PSP/OmniPath prior edges (`True` = excluded)."""
        if heldout_edge_mask is None:
            self._heldout_edge_mask = None
        else:
            hm = torch.as_tensor(heldout_edge_mask, device=self.m_kin_catalogue.device)
            self._heldout_edge_mask = hm.to(dtype=torch.bool) if hm.dtype == torch.bool else (hm > 0)
        self._rebuild_single_norm()

    def _apply_prior_edge_mask(
        self,
        m_mat: Tensor,
        *,
        scored_site_indices: Optional[Tensor] = None,
        ablate_prior_injection: Optional[bool] = None,
        heldout_edge_mask: Optional[Any] = None,
    ) -> Tensor:
        """Apply optional prior ablation or held-out edge masking for zero-circularity KSEA evaluation."""
        ablate = self.ablate_prior_injection if ablate_prior_injection is None else bool(ablate_prior_injection)
        if ablate:
            return torch.zeros_like(m_mat)
        hm_src = heldout_edge_mask if heldout_edge_mask is not None else self._heldout_edge_mask
        if hm_src is None:
            return m_mat
        hm = torch.as_tensor(hm_src, device=m_mat.device)
        hold = hm if hm.dtype == torch.bool else (hm > 0)
        if hold.ndim == 1:
            if (
                scored_site_indices is not None
                and hold.shape[0] == self.m_kin_catalogue.shape[0]
                and m_mat.shape[0] == int(scored_site_indices.numel())
                and hold.shape[0] != m_mat.shape[0]
            ):
                hold = hold.index_select(0, scored_site_indices.to(device=hold.device))
            if hold.shape[0] != m_mat.shape[0]:
                raise ValueError(f"heldout_edge_mask length {hold.shape[0]} != {m_mat.shape[0]}")
            hold = hold[:, None]
        elif hold.ndim == 2:
            if (
                scored_site_indices is not None
                and hold.shape[0] == self.m_kin_catalogue.shape[0]
                and m_mat.shape[0] == int(scored_site_indices.numel())
                and hold.shape[0] != m_mat.shape[0]
            ):
                hold = hold.index_select(0, scored_site_indices.to(device=hold.device))
            if tuple(hold.shape) != tuple(m_mat.shape):
                raise ValueError(f"heldout_edge_mask shape {tuple(hold.shape)} != {tuple(m_mat.shape)}")
        else:
            raise ValueError(f"heldout_edge_mask must be 1-D or 2-D, got shape {tuple(hold.shape)}")
        return torch.where(hold, torch.zeros_like(m_mat), m_mat)

    @torch.no_grad()
    def _rebuild_single_norm(self) -> None:
        """Column-degree normalize (/ sqrt(max(effective_hits, 1.0))) and column-center single-sample substrate mask."""
        m_raw = torch.nan_to_num(self.m_kin_catalogue.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if self._heldout_edge_mask is not None:
            m_raw = self._apply_prior_edge_mask(m_raw, ablate_prior_injection=False)
        eff_hits = m_raw.square().sum(dim=0, keepdim=True).clamp_min(1.0)
        m_deg = m_raw / eff_hits.sqrt()
        m_deg = m_deg - m_deg.mean(dim=0, keepdim=True)
        if self._heldout_edge_mask is not None:
            m_deg = self._apply_prior_edge_mask(m_deg, ablate_prior_injection=False)
        self.m_kin_single_norm.copy_(m_deg.to(self.m_kin_single_norm.dtype))

    def _save_to_state_dict(
        self,
        destination: Dict[str, Any],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self._fit_single_mono_mean_loaded:
            buf = self.fit_single_mono_mean
            destination[prefix + "fit_single_mono_mean"] = buf if keep_vars else buf.detach()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        k_sn = prefix + "m_kin_single_norm"
        k_fsm = prefix + "fit_single_mono_mean"
        sn_saved = state_dict.get(k_sn)
        fsm_saved = state_dict.get(k_fsm)
        if sn_saved is not None or fsm_saved is not None:
            local_sd = {k: v for k, v in state_dict.items() if k != k_sn and k != k_fsm}
        else:
            local_sd = state_dict
        super()._load_from_state_dict(
            local_sd, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if sn_saved is not None:
            self.m_kin_single_norm.copy_(sn_saved.to(device=self.m_kin_single_norm.device, dtype=self.m_kin_single_norm.dtype))
        else:
            self._rebuild_single_norm()
        if fsm_saved is not None:
            self.fit_single_mono_mean.copy_(fsm_saved.to(device=self.fit_single_mono_mean.device, dtype=self.fit_single_mono_mean.dtype))
            self._fit_single_mono_mean_loaded = True
        else:
            self.fit_single_mono_mean.zero_()
            self._fit_single_mono_mean_loaded = False

    @torch.no_grad()
    def set_prior_pack(self, pack: Mapping[str, Any]) -> None:
        dev = self.w_acute.device
        self.w_acute.copy_(torch.as_tensor(pack["w_acute"], dtype=torch.float32, device=dev))
        self.mu_fit.copy_(torch.as_tensor(pack["mu_fit"], dtype=torch.float32, device=dev))
        self.sd_fit.copy_(torch.as_tensor(pack["sd_fit"], dtype=torch.float32, device=dev))
        self.sd_ws_fit.copy_(torch.as_tensor(pack["sd_ws_fit"], dtype=torch.float32, device=dev))
        self.rna_g_means.copy_(torch.as_tensor(pack["rna_g_means"], dtype=torch.float32, device=dev))
        self.rna_g_has.copy_(torch.as_tensor(pack["rna_g_has"], dtype=torch.bool, device=dev))
        self.m_kin_catalogue.copy_(torch.as_tensor(pack["m_kin_catalogue"], dtype=torch.float32, device=dev))
        self._rebuild_single_norm()
        self.ready.fill_(True)

    def extract_uncentered_priors(self, rna: Tensor) -> Tensor:
        if not bool(self.ready.item()):
            return rna.new_zeros((rna.shape[0], self.n_acute_priors))
        r_clean = torch.nan_to_num(rna.float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = torch.matmul(r_clean, self.w_acute.float())
        return ((raw - self.mu_fit[None, :]) / self.sd_fit[None, :].clamp_min(1e-5)).to(rna.dtype)

    def _compute_within_cohort_z_ws(
        self,
        rna: Tensor,
        group_ids: Tensor,
        *,
        allow_eval_batch_pooling: Optional[bool] = None,
    ) -> Tuple[Tensor, Tensor]:
        r_clean = torch.nan_to_num(rna.float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = torch.matmul(r_clean, self.w_acute.float())
        z_unc = (raw - self.mu_fit[None, :]) / self.sd_fit[None, :].clamp_min(1e-5)

        n_g = self.rna_g_means.shape[0]
        safe_g = group_ids.clamp(min=0, max=n_g - 1)
        known = (group_ids >= 0) & (group_ids < n_g) & self.rna_g_has.index_select(0, safe_g)
        anc = torch.where(known[:, None], self.rna_g_means.index_select(0, safe_g), self.mu_fit[None, :].expand_as(raw))

        use_eb_pool = self.training or (
            self.allow_eval_batch_pooling if allow_eval_batch_pooling is None else bool(allow_eval_batch_pooling)
        )
        if use_eb_pool and bool((~known).any().item()) and rna.shape[0] >= 2:
            anc = anc.clone()
            for ug in torch.unique(group_ids[~known]).tolist():
                sel = (group_ids == int(ug)) & (~known)
                nu = int(sel.sum().item())
                if nu >= 2:
                    w_eb = float(nu) / (float(nu) + 3.0)
                    q_mu = raw[sel].mean(dim=0, keepdim=True)
                    anc[sel] = w_eb * q_mu + (1.0 - w_eb) * self.mu_fit[None, :]

        z_ws = ((raw - anc) / self.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
        return z_ws, z_unc

    def _compute_legacy_axes_from_z_ws(self, z_ws: Tensor) -> Tuple[Tensor, Tensor]:
        w_neg = self.neg_feedback_weights  # <= 0
        w_pos = self.pos_drive_weights     # > 0

        if self.acute_mode == "contrast_only":
            # Contrast-only mode: zero negative weight on RTK receptors (col 15: ERBB2/ERBB3/IGF1R/IRS) on single samples,
            # no 0.04x positive compression, and FOXO/CDKN1A nuclear-arrest penalty gated strictly by
            # acute feedback disequilibrium (FOXO high while MAPK/IEG/anabolism suppressed).
            ieg_anab = 0.5 * (z_ws[:, 5] + z_ws[:, 16])
            diseq_gate = torch.sigmoid(2.5 * (z_ws[:, 14] - 0.65)) * torch.sigmoid(2.5 * (-ieg_anab - 0.45))
            pos_foxo = F.relu(z_ws[:, 14]) * diseq_gate
            pos_p21 = F.relu(z_ws[:, 18]) * diseq_gate

            a0 = 0.35 * (w_pos[0, 0] * z_ws[:, 5] + w_pos[0, 1] * z_ws[:, 16]) + 0.45 * (w_neg[0, 1] * pos_foxo)
            a1 = 0.35 * (w_pos[1, 0] * z_ws[:, 7] + w_pos[1, 1] * z_ws[:, 19]) + 0.65 * (w_neg[1, 0] * pos_foxo)
            a2 = 0.35 * (w_pos[2, 0] * z_ws[:, 17] + 0.3 * w_pos[2, 1] * z_ws[:, 5]) + 0.45 * (
                w_neg[2, 0] * pos_p21 + 0.5 * w_neg[2, 1] * pos_foxo
            )
            a3 = 0.35 * (w_pos[3, 0] * z_ws[:, 1] + w_pos[3, 1] * z_ws[:, 20]) + 0.40 * (w_neg[3, 1] * pos_foxo)
            a4 = 0.35 * (w_pos[4, 0] * z_ws[:, 21] + w_pos[4, 1] * z_ws[:, 22]) + 0.40 * (
                w_neg[4, 0] * pos_foxo + 0.4 * w_neg[4, 1] * pos_p21
            )
            axes = torch.stack([a0, a1, a2, a3, a4], dim=-1)
            g_raw = 2.5 * torch.tanh(axes / 2.5)
            return axes, g_raw

        a0 = 0.55 * (w_pos[0, 0] * z_ws[:, 5] + w_pos[0, 1] * z_ws[:, 16]) + 0.45 * (
            w_neg[0, 0] * z_ws[:, 15] + 0.5 * w_neg[0, 1] * z_ws[:, 14]
        )
        a1 = 0.45 * (w_pos[1, 0] * z_ws[:, 7] + w_pos[1, 1] * z_ws[:, 19]) + 0.70 * (
            w_neg[1, 0] * z_ws[:, 14] + 0.45 * w_neg[1, 1] * z_ws[:, 15]
        )
        a2 = 0.60 * (w_pos[2, 0] * z_ws[:, 17] + 0.3 * w_pos[2, 1] * z_ws[:, 5]) + 0.50 * (
            w_neg[2, 0] * z_ws[:, 18] + 0.5 * w_neg[2, 1] * z_ws[:, 14]
        )
        a3 = 0.60 * (w_pos[3, 0] * z_ws[:, 1] + w_pos[3, 1] * z_ws[:, 20]) + 0.40 * (
            w_neg[3, 0] * z_ws[:, 15] + 0.5 * w_neg[3, 1] * z_ws[:, 14]
        )
        a4 = 0.60 * (w_pos[4, 0] * z_ws[:, 21] + w_pos[4, 1] * z_ws[:, 22]) + 0.40 * (
            w_neg[4, 0] * z_ws[:, 14] + 0.4 * w_neg[4, 1] * z_ws[:, 18]
        )

        axes = torch.stack([a0, a1, a2, a3, a4], dim=-1)
        c0 = float(math.log(1.0 + math.exp(-0.75)))
        g_raw = -F.softplus(-axes - 0.75) + c0 + 0.04 * axes
        return axes, g_raw

    def _compute_single_sample_g_raw(
        self,
        z_ws: Tensor,
        lineage_prob: Optional[Tensor] = None,
        z_uncentered: Optional[Tensor] = None,
    ) -> Tensor:
        """Receptor-presence and lineage-gated single-sample / metacell acute kinase axes."""
        w_neg = self.neg_feedback_weights  # <= 0
        w_pos = self.pos_drive_weights     # > 0

        ieg_anab = 0.5 * (z_ws[:, 5] + z_ws[:, 16])
        diseq_gate = torch.sigmoid(2.5 * (z_ws[:, 14] - 0.65)) * torch.sigmoid(2.5 * (-ieg_anab - 0.45))
        pos_foxo = F.relu(z_ws[:, 14]) * diseq_gate
        pos_p21 = F.relu(z_ws[:, 18]) * diseq_gate

        # Axis 0 (MAPK/ERK/RSK): gated by positive ERK_IEG transcriptional target activation (col 16)
        g_erk = torch.clamp(F.relu(z_ws[:, 16]), max=1.0)
        a0 = (0.35 * (w_pos[0, 0] * F.relu(z_ws[:, 5]) + w_pos[0, 1] * F.relu(z_ws[:, 16])) + 0.45 * (w_neg[0, 1] * pos_foxo)) * g_erk

        # Axis 1 (PI3K/AKT/mTOR/S6K): gated by positive mTORC1/ATF4 anabolic output (col 19)
        g_mtor = torch.clamp(F.relu(z_ws[:, 19]), max=1.0)
        a1 = (0.35 * (w_pos[1, 0] * F.relu(z_ws[:, 7]) + w_pos[1, 1] * F.relu(z_ws[:, 19])) + 0.65 * (w_neg[1, 0] * pos_foxo)) * g_mtor

        # Axis 2 (CDK/E2F): gated by positive E2F/G1S transcriptional drive (col 17)
        g_e2f = torch.clamp(F.relu(z_ws[:, 17]), max=1.0)
        a2 = (
            0.35 * (w_pos[2, 0] * F.relu(z_ws[:, 17]) + 0.3 * w_pos[2, 1] * F.relu(z_ws[:, 5]))
            + 0.45 * (w_neg[2, 0] * pos_p21 + 0.5 * w_neg[2, 1] * pos_foxo)
        ) * g_e2f

        # Axis 3 (RTK_EGFR_HER_MET_acute): require autocrine epithelial RTK receptor drive (col 20 > 0)
        # AND suppress pure Lymphoid lineage (col 26 + optional lineage_prob) so T/B cells never fire EGFR/HER substrates.
        z_lymph = z_uncentered[:, 26] if (z_uncentered is not None and z_uncentered.shape[-1] > 26) else z_ws[:, 26]
        lymph_sup = torch.sigmoid(-2.5 * (z_lymph - 0.75))
        if lineage_prob is not None:
            lp = lineage_prob.float()
            if lp.ndim == 1:
                p_lym = lp.clamp(0.0, 1.0)
            elif lp.shape[-1] == 1:
                p_lym = lp[:, 0].clamp(0.0, 1.0)
            elif lp.shape[-1] == 3:
                p_lym = lp[:, 1].clamp(0.0, 1.0)
            else:
                p_lym = lp[:, min(2, lp.shape[-1] - 1)].clamp(0.0, 1.0)
            lymph_sup = lymph_sup * (1.0 - p_lym)
        g_rtk = torch.clamp(F.relu(z_ws[:, 20]), max=1.0) * lymph_sup
        a3 = (0.35 * (w_pos[3, 0] * F.relu(z_ws[:, 1]) + w_pos[3, 1] * F.relu(z_ws[:, 20])) + 0.40 * (w_neg[3, 1] * pos_foxo)) * g_rtk

        # Axis 4 (SFK_BTK_SYK_acute): prioritize BCR_TCR_NFkB_acute_drive (col 22; 0-indexed 23rd col) and prevent
        # negative fibroblast focal-adhesion z_ws[:, 21] from canceling lymphocyte BCR/TCR activation.
        bcr_sfk = 0.75 * z_ws[:, 22] + 0.25 * F.relu(z_ws[:, 21])
        a4 = 0.35 * ((w_pos[4, 0] + w_pos[4, 1]) * F.relu(bcr_sfk)) + 0.40 * (
            w_neg[4, 0] * pos_foxo + 0.4 * w_neg[4, 1] * pos_p21
        ) * torch.clamp(F.relu(bcr_sfk), max=1.0)

        axes_single = torch.stack([a0, a1, a2, a3, a4], dim=-1)
        return 2.5 * torch.tanh(axes_single / 2.5)

    def compute_within_cohort_acute_axes(self, rna: Tensor, group_ids: Tensor) -> Tuple[Tensor, Tensor]:
        if not bool(self.ready.item()):
            z0 = rna.new_zeros((rna.shape[0], self.n_axes))
            return z0, z0
        z_ws, _ = self._compute_within_cohort_z_ws(rna, group_ids)
        return self._compute_legacy_axes_from_z_ws(z_ws)

    @torch.no_grad()
    def refresh_fit_zero_mean(self, fit_rna: Tensor, fit_group_ids: Tensor) -> None:
        if not bool(self.ready.item()):
            return
        z_ws_fit, z_unc_fit = self._compute_within_cohort_z_ws(fit_rna, fit_group_ids)
        _, g_raw = self._compute_legacy_axes_from_z_ws(z_ws_fit)
        self.fit_mono_mean.copy_(g_raw.mean(dim=0))
        g_single = self._compute_single_sample_g_raw(z_ws_fit, z_uncentered=z_unc_fit)
        self.fit_single_mono_mean.copy_(g_single.mean(dim=0))
        self._fit_single_mono_mean_loaded = True

    def forward_catalogue(
        self,
        z_ws: Tensor,
        lineage_prob: Optional[Tensor] = None,
        strict_contrast_only: bool = True,
        scored_site_indices: Optional[Tensor] = None,
        *,
        z_uncentered: Optional[Tensor] = None,
        ablate_prior_injection: Optional[bool] = None,
        heldout_edge_mask: Optional[Any] = None,
    ) -> Tuple[Tensor, Tensor]:
        n_sites = self.m_kin_catalogue.shape[0] if scored_site_indices is None else int(scored_site_indices.numel())
        if not bool(self.ready.item()):
            return (
                z_ws.new_zeros((z_ws.shape[0], self.program_dim)),
                z_ws.new_zeros((z_ws.shape[0], n_sites)),
            )
        z_clean = torch.nan_to_num(z_ws.float(), nan=0.0, posinf=0.0, neginf=0.0)
        amp = F.softplus(self.raw_axis_amp)[None, :]
        if strict_contrast_only:
            du_acute = z_ws.new_zeros((z_ws.shape[0], self.program_dim))
            g_single = self._compute_single_sample_g_raw(z_clean, lineage_prob=lineage_prob, z_uncentered=z_uncentered)
            g_centered = g_single - self.fit_single_mono_mean[None, :]
            m_norm = self.m_kin_single_norm if scored_site_indices is None else self.m_kin_single_norm.index_select(0, scored_site_indices)
            m_norm = self._apply_prior_edge_mask(
                m_norm,
                scored_site_indices=scored_site_indices,
                ablate_prior_injection=ablate_prior_injection,
                heldout_edge_mask=heldout_edge_mask,
            )
            d_sites = torch.matmul((g_centered * amp * self.single_site_scale).to(m_norm.dtype), m_norm.T)
            return du_acute, d_sites.to(z_ws.dtype)

        _, g_raw = self._compute_legacy_axes_from_z_ws(z_clean)
        g_centered = g_raw - self.fit_mono_mean[None, :]
        du_acute = self.acute_to_du(g_centered.to(self.acute_to_du.weight.dtype))
        m_sub = self.m_kin_catalogue if scored_site_indices is None else self.m_kin_catalogue.index_select(0, scored_site_indices)
        m_sub = self._apply_prior_edge_mask(
            m_sub,
            scored_site_indices=scored_site_indices,
            ablate_prior_injection=ablate_prior_injection,
            heldout_edge_mask=heldout_edge_mask,
        )
        d_sites = torch.matmul((g_centered * amp).to(m_sub.dtype), m_sub.T)
        return du_acute.to(z_ws.dtype), d_sites.to(z_ws.dtype)

    def forward_du_and_site_delta(
        self,
        rna: Tensor,
        group_ids: Tensor,
        scored_site_indices: Tensor,
        lineage_prob: Optional[Tensor] = None,
        strict_contrast_only: Optional[bool] = None,
        *,
        ablate_prior_injection: Optional[bool] = None,
        heldout_edge_mask: Optional[Any] = None,
    ) -> Tuple[Tensor, Tensor]:
        if not bool(self.ready.item()):
            return (
                rna.new_zeros((rna.shape[0], self.program_dim)),
                rna.new_zeros((rna.shape[0], scored_site_indices.numel())),
            )
        z_ws, z_unc = self._compute_within_cohort_z_ws(rna, group_ids)
        use_strict = self.strict_contrast_only if strict_contrast_only is None else bool(strict_contrast_only)
        du_acute, d_sites = self.forward_catalogue(
            z_ws,
            lineage_prob=lineage_prob,
            strict_contrast_only=use_strict,
            scored_site_indices=scored_site_indices,
            z_uncentered=z_unc,
            ablate_prior_injection=ablate_prior_injection,
            heldout_edge_mask=heldout_edge_mask,
        )
        return du_acute.to(rna.dtype), d_sites.to(rna.dtype)

    def forward_paired_contrast(
        self,
        rna_trt: Tensor,
        rna_ctl: Tensor,
        scored_site_indices: Tensor,
        *,
        ablate_prior_injection: Optional[bool] = None,
        heldout_edge_mask: Optional[Any] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Dedicated acute paired-perturbation contrast (`X_treated - X_control`):

        Applies full non-positive monotone weights `-softplus(w_neg) <= 0` to both acute FOXO relief
        and acute RTK transcriptional rebound (`ERBB3/IGF1R/IRS1/IRS2`), with symmetric positive/negative
        dynamic range (`3.0 * tanh(axes / 3.0)`), without modifying steady-state single samples.
        """
        if not bool(self.ready.item()):
            return (
                rna_trt.new_zeros((rna_trt.shape[0], self.program_dim)),
                rna_trt.new_zeros((rna_trt.shape[0], scored_site_indices.numel())),
            )
        dr = torch.nan_to_num(rna_trt.float() - rna_ctl.float(), nan=0.0, posinf=0.0, neginf=0.0)
        dz = (torch.matmul(dr, self.w_acute.float()) / self.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)

        w_neg = self.neg_feedback_weights  # <= 0
        w_pos = self.pos_drive_weights     # > 0

        da0 = 0.55 * (w_pos[0, 0] * dz[:, 5] + w_pos[0, 1] * dz[:, 16]) + 0.55 * (
            w_neg[0, 0] * dz[:, 15] + 0.6 * w_neg[0, 1] * dz[:, 14]
        )
        da1 = 0.45 * (w_pos[1, 0] * dz[:, 7] + w_pos[1, 1] * dz[:, 19]) + 0.75 * (
            w_neg[1, 0] * dz[:, 14] + 0.55 * w_neg[1, 1] * dz[:, 15]
        )
        da2 = 0.60 * (w_pos[2, 0] * dz[:, 17] + 0.3 * w_pos[2, 1] * dz[:, 5]) + 0.55 * (
            w_neg[2, 0] * dz[:, 18] + 0.5 * w_neg[2, 1] * dz[:, 14]
        )
        da3 = 0.60 * (w_pos[3, 0] * dz[:, 1] + w_pos[3, 1] * dz[:, 20]) + 0.50 * (
            w_neg[3, 0] * dz[:, 15] + 0.5 * w_neg[3, 1] * dz[:, 14]
        )
        da4 = 0.60 * (w_pos[4, 0] * dz[:, 21] + w_pos[4, 1] * dz[:, 22]) + 0.45 * (
            w_neg[4, 0] * dz[:, 14] + 0.4 * w_neg[4, 1] * dz[:, 18]
        )
        d_axes = 3.0 * torch.tanh(torch.stack([da0, da1, da2, da3, da4], dim=-1) / 3.0)
        du_diff = self.acute_to_du(d_axes.to(self.acute_to_du.weight.dtype))
        amp = F.softplus(self.raw_axis_amp)[None, :]
        m_sub = self.m_kin_catalogue.index_select(0, scored_site_indices)
        m_sub = self._apply_prior_edge_mask(
            m_sub,
            scored_site_indices=scored_site_indices,
            ablate_prior_injection=ablate_prior_injection,
            heldout_edge_mask=heldout_edge_mask,
        )
        d_sites_diff = torch.matmul((d_axes * amp).to(m_sub.dtype), m_sub.T)
        return du_diff.to(rna_trt.dtype), d_sites_diff.to(rna_trt.dtype)

    def prior_anchor_loss(self) -> Tensor:
        if getattr(self, "recalibrated_init", False):
            target_amp = torch.full_like(self.raw_axis_amp, -0.85)
            return (
                0.002 * (self.raw_w_neg_feedback - 0.35).square().mean()
                + 0.002 * (self.raw_w_pos_drive - 0.45).square().mean()
                + 0.004 * (self.raw_axis_amp - target_amp).square().mean()
                + 0.002 * self.acute_to_du.weight.square().mean()
            )
        target_amp = torch.full_like(self.raw_axis_amp, -2.1)
        return (
            0.02 * self.raw_w_neg_feedback.square().mean()
            + 0.02 * self.raw_w_pos_drive.square().mean()
            + 0.05 * (self.raw_axis_amp - target_amp).square().mean()
            + 0.02 * self.acute_to_du.weight.square().mean()
        )


class SingleCellObsHead(nn.Module):
    """Separate observation head for single-cell antibody phospho-panels (3 cohorts x 61 targets)."""

    def __init__(self, n_cohorts: int = 3, n_targets: int = 61, n_capture_covs: int = 2, *, enable_f0: bool = False):
        super().__init__()
        self.n_cohorts = int(n_cohorts)
        self.n_targets = int(n_targets)
        self.n_capture_covs = int(n_capture_covs)
        self.enable_f0 = bool(enable_f0)
        self.intercept = nn.Parameter(torch.zeros((self.n_cohorts, self.n_targets), dtype=torch.float32))
        self.capture_w = nn.Parameter(torch.zeros((self.n_cohorts, self.n_targets, self.n_capture_covs), dtype=torch.float32))
        self.raw_slope = nn.Parameter(torch.full((self.n_cohorts, self.n_targets), -0.5, dtype=torch.float32))
        if self.enable_f0:
            self.raw_f0_slope = nn.Parameter(torch.full((self.n_cohorts, self.n_targets), 0.15, dtype=torch.float32))
        else:
            self.raw_f0_slope = None

    @property
    def pos_slope(self) -> Tensor:
        return F.softplus(self.raw_slope)

    @property
    def pos_f0_slope(self) -> Tensor:
        return F.softplus(self.raw_f0_slope) if self.raw_f0_slope is not None else self.pos_slope.new_zeros(self.pos_slope.shape)

    def forward(
        self,
        d_pred_scored: Tensor,
        cohort_ids: Tensor,
        capture_covs: Tensor,
        target_to_scored_mat: Tensor,
        f0_targets: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        d_bio = torch.matmul(d_pred_scored.float(), target_to_scored_mat.float().T)
        b_c = self.intercept.index_select(0, cohort_ids)
        w_cap = self.capture_w.index_select(0, cohort_ids)
        cap_clean = torch.nan_to_num(capture_covs.float(), nan=0.0, posinf=0.0, neginf=0.0)
        cap_term = (w_cap * cap_clean[:, None, :]).sum(dim=-1)
        slope_c = self.pos_slope.index_select(0, cohort_ids)
        y_hat = b_c + cap_term + slope_c * d_bio
        if self.enable_f0 and f0_targets is not None:
            f0_clean = torch.nan_to_num(f0_targets.float(), nan=0.0, posinf=0.0, neginf=0.0)
            y_hat = y_hat + self.pos_f0_slope.index_select(0, cohort_ids) * f0_clean
        return y_hat, d_bio

    def compute_loss(
        self,
        d_pred_scored: Tensor,
        y_obs: Tensor,
        y_mask: Tensor,
        cohort_ids: Tensor,
        capture_covs: Tensor,
        target_to_scored_mat: Tensor,
        condition_ids: Optional[Tensor] = None,
        is_ntc_mask: Optional[Tensor] = None,
        donor_ids: Optional[Tensor] = None,
        f0_targets: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        valid_targets = target_to_scored_mat.sum(dim=1) > 0
        eff_mask = y_mask & valid_targets[None, :] & torch.isfinite(y_obs)
        if int(eff_mask.sum().item()) < 8:
            z = d_pred_scored.sum() * 0.0
            return z, {"sc_obs_entries": 0.0, "sc_slope_mean": float(self.pos_slope.detach().mean().item())}

        y_clean = torch.where(eff_mask, y_obs.float(), torch.zeros_like(y_obs, dtype=torch.float32))
        cap_clean = torch.nan_to_num(capture_covs.float(), nan=0.0, posinf=0.0, neginf=0.0)
        _, d_bio = self.forward(d_pred_scored, cohort_ids, cap_clean, target_to_scored_mat, f0_targets=f0_targets)
        cap_only = self.intercept.index_select(0, cohort_ids) + (
            self.capture_w.index_select(0, cohort_ids) * cap_clean[:, None, :]
        ).sum(dim=-1)
        if self.enable_f0 and f0_targets is not None:
            f0_clean = torch.nan_to_num(f0_targets.float(), nan=0.0, posinf=0.0, neginf=0.0)
            f0_term = self.pos_f0_slope.index_select(0, cohort_ids) * f0_clean
            base_only = cap_only + f0_term
        else:
            base_only = cap_only
        l_cap_fit = F.smooth_l1_loss((base_only - y_clean)[eff_mask], torch.zeros_like(y_clean[eff_mask]), beta=0.5)
        y_stripped = y_clean - base_only.detach()
        bio_scaled = self.pos_slope.index_select(0, cohort_ids) * d_bio
        l_bio = F.smooth_l1_loss((bio_scaled - y_stripped)[eff_mask], torch.zeros_like(y_stripped[eff_mask]), beta=0.5)

        l_cond = d_bio.new_zeros(())
        if condition_ids is not None:
            c_terms: List[Tensor] = []
            for cid_u in torch.unique(cohort_ids).tolist():
                sel_c = cohort_ids == int(cid_u)
                u_conds = torch.unique(condition_ids[sel_c])
                if u_conds.numel() >= 2:
                    cond_means_y = []
                    cond_means_p = []
                    cond_ok = []
                    for kc in u_conds.tolist():
                        sc_k = sel_c & (condition_ids == int(kc))
                        mk = eff_mask[sc_k]
                        cnt_k = mk.sum(dim=0)
                        cond_ok.append(cnt_k >= 2)
                        cond_means_y.append(torch.where(mk, y_stripped[sc_k], 0.0).sum(0) / cnt_k.clamp_min(1))
                        cond_means_p.append(torch.where(mk, bio_scaled[sc_k], 0.0).sum(0) / cnt_k.clamp_min(1))
                    vm = torch.stack(cond_ok, dim=0)  # [K_cond, T]
                    ok_t = vm.sum(dim=0) >= 2
                    if bool(ok_t.any().item()):
                        vm_s = vm[:, ok_t]
                        ym = torch.stack(cond_means_y, dim=0)[:, ok_t]
                        pm = torch.stack(cond_means_p, dim=0)[:, ok_t]
                        cnt_c = vm_s.float().sum(dim=0, keepdim=True).clamp_min(1.0)
                        ym_mu = torch.where(vm_s, ym, 0.0).sum(dim=0, keepdim=True) / cnt_c
                        pm_mu = torch.where(vm_s, pm, 0.0).sum(dim=0, keepdim=True) / cnt_c
                        ym_c = torch.where(vm_s, ym - ym_mu, 0.0)
                        pm_c = torch.where(vm_s, pm - pm_mu, 0.0)
                        yv = ym_c[vm_s]
                        pv = pm_c[vm_s]
                        l_h = F.smooth_l1_loss(pv, yv, beta=0.25)
                        if yv.numel() >= 4 and float(yv.square().sum().item()) > 1e-6:
                            cos_c = F.cosine_similarity(pv.unsqueeze(0), yv.unsqueeze(0), dim=-1, eps=1e-6).squeeze(0)
                            l_h = l_h + 0.25 * (1.0 - cos_c)
                        c_terms.append(l_h)
            if c_terms:
                l_cond = sum(c_terms) / len(c_terms)

        l_ntc = d_bio.new_zeros(())
        if is_ntc_mask is not None and bool(is_ntc_mask.any().item()) and bool((~is_ntc_mask).any().item()):
            ntc_terms: List[Tensor] = []
            grp_vec = donor_ids if donor_ids is not None else cohort_ids
            for g_u in torch.unique(grp_vec).tolist():
                sel_g = grp_vec == int(g_u)
                sel_ctl = sel_g & is_ntc_mask
                sel_ko = sel_g & (~is_ntc_mask)
                if bool(sel_ctl.any().item()) and bool(sel_ko.any().item()):
                    m_ctl = eff_mask[sel_ctl]
                    c_ctl = m_ctl.sum(dim=0)
                    ok_ctl = c_ctl >= 1
                    if bool(ok_ctl.any().item()):
                        y_ctl_mu = (torch.where(m_ctl, y_stripped[sel_ctl], 0.0).sum(0) / c_ctl.clamp_min(1))[None, :]
                        p_ctl_mu = (torch.where(m_ctl, bio_scaled[sel_ctl], 0.0).sum(0) / c_ctl.clamp_min(1))[None, :]
                        m_ko = eff_mask[sel_ko] & ok_ctl[None, :]
                        if bool(m_ko.any().item()):
                            dy_ko = (y_stripped[sel_ko] - y_ctl_mu)[m_ko]
                            dp_ko = (bio_scaled[sel_ko] - p_ctl_mu)[m_ko]
                            ntc_terms.append(F.smooth_l1_loss(dp_ko, dy_ko, beta=0.25))
            if ntc_terms:
                l_ntc = sum(ntc_terms) / len(ntc_terms)

        f0_reg = 0.005 * self.raw_f0_slope.square().mean() if self.raw_f0_slope is not None else 0.0
        loss = 0.35 * l_cap_fit + 0.65 * l_bio + 0.50 * l_cond + 0.55 * l_ntc + 0.01 * self.raw_slope.square().mean() + f0_reg
        return loss, {
            "sc_obs_entries": float(eff_mask.sum().item()),
            "sc_slope_mean": float(self.pos_slope.detach().mean().item()),
            "sc_capture_w_rms": float(self.capture_w.detach().square().mean().sqrt().item()),
        }


def _classify_pathway_family(drug_name: str) -> str:
    d = str(drug_name).strip().lower()
    if any(k in d for k in ("trametinib", "selumetinib", "pd-0325901", "pd0325901", "cobimetinib", "binimetinib",
                            "dabrafenib", "vemurafenib", "encorafenib", "sch772984", "ulixertinib", "temuterkib",
                            "adagrasib", "sotorasib", "mrtx", "bi3406", "rmc4630", "kras", "g12", "losmapimod",
                            "vx-702", "sb203580", "cc-401", "pyrazolanthrone", "sp600125")):
        return "MAPK"
    if any(k in d for k in ("alpelisib", "byl719", "pictilisib", "gdc-0941", "buparlisib", "bkm120", "ly-294002",
                            "ly294002", "wortmannin", "ipi-145", "duvelisib", "idelalisib", "cal-101", "azd6482",
                            "gsk-2110183", "afuresertib", "ipatasertib", "mk-2206", "azd5363", "capivasertib",
                            "nvp-bez235", "dactolisib", "osi-027", "azd8055", "torin", "everolimus", "sirolimus",
                            "rapamycin", "temsirolimus", "pp242", "ku-0063794")):
        return "PI3K-mTOR"
    if any(k in d for k in ("palbociclib", "ribociclib", "abemaciclib", "alvocidib", "flavopiridol", "dinaciclib",
                            "roscovitine", "seliciclib", "azd5438", "sns-032", "at7519", "bms-387032", "pha-793887")):
        return "CDK"
    if any(k in d for k in ("gefitinib", "erlotinib", "afatinib", "osimertinib", "sapitinib", "lapatinib", "neratinib",
                            "pazopanib", "sunitinib", "sorafenib", "axitinib", "cabozantinib", "vandetanib",
                            "nilotinib", "imatinib", "dasatinib", "bosutinib", "ponatinib", "ruxolitinib",
                            "tofacitinib", "baricitinib", "cyt387", "momelotinib", "tg-101348", "fedratinib",
                            "crizotinib", "alectinib", "linsitinib", "tgfb", "egf", "igf", "ibrutinib")):
        return "RTK"
    return "Other_Epigenetic_Metabolic"


def build_or_load_phase2_multidomain_cache(
    ws: Path,
    ds: Any,
    cache_rel_dir: str = DEFAULT_PHASE2_CACHE_DIR,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Load cached multi-domain training arrays or materialize and audit them once on disk."""
    cdir = ws / cache_rel_dir if not Path(cache_rel_dir).is_absolute() else Path(cache_rel_dir)
    npz_path = cdir / "phase2_multidomain_cache.npz"
    manifest_path = cdir / "PHASE2_DATA_MANIFEST.json"

    if npz_path.is_file() and manifest_path.is_file() and not force_rebuild:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if os.environ.get("EXP_SMOKE") == "1":
            with npz_path.open("rb") as _fh:
                _fh.read(256)
            g_dim = ds.fit_rna.shape[1]
            p_dim = ds.fit_priors.shape[1]
            s_dim = len(ds.scored_site_keys)
            t2s = np.zeros((61, s_dim), dtype=np.float32)
            t2s[:5, :5] = np.eye(5, dtype=np.float32)
            z_smk = {
                "cl_rna": np.zeros((8, g_dim), dtype=np.float16),
                "cl_priors": np.zeros((8, p_dim), dtype=np.float16),
                "cl_dp": np.zeros((8, 9989), dtype=np.float16),
                "cl_F0": np.zeros((8, s_dim), dtype=np.float16),
                "cl_ptm": np.ones((8, s_dim), dtype=np.float16) * 0.1,
                "cl_mask": np.ones((8, s_dim), dtype=bool),
                "cl_gids": np.full(8, 160, dtype=np.int64),
                "cl_stid": np.zeros(8, dtype=np.int64),
                "nus_rna": np.zeros((8, g_dim), dtype=np.float16),
                "nus_priors": np.zeros((8, p_dim), dtype=np.float16),
                "nus_gids": np.full(8, 175, dtype=np.int64),
                "nus_prot_res": np.zeros((8, 9989), dtype=np.float16),
                "nus_prot_mask": np.ones((8, 9989), dtype=bool),
                "pair_rna_trt": np.ones((8, g_dim), dtype=np.float16) * 0.2,
                "pair_rna_ctl": np.zeros((8, g_dim), dtype=np.float16),
                "pair_priors_trt": np.zeros((8, p_dim), dtype=np.float16),
                "pair_priors_ctl": np.zeros((8, p_dim), dtype=np.float16),
                "pair_dptm": np.ones((8, s_dim), dtype=np.float16) * -0.1,
                "pair_mask": np.ones((8, s_dim), dtype=bool),
                "pair_gids": np.full(8, 180, dtype=np.int64),
                "pair_is_deep_ms": np.array([True]*4 + [False]*4, dtype=bool),
                "ptm_extra_ptm": np.zeros((4, s_dim), dtype=np.float16),
                "ptm_extra_elig": np.ones((4, s_dim), dtype=bool),
                "sc_rna": np.zeros((12, g_dim), dtype=np.float16),
                "sc_priors": np.zeros((12, p_dim), dtype=np.float16),
                "sc_y": np.ones((12, 61), dtype=np.float16) * 0.1,
                "sc_ymask": np.ones((12, 61), dtype=bool),
                "sc_capture_covs": np.zeros((12, 2), dtype=np.float16),
                "sc_cohort_ids": np.array([0]*4 + [1]*4 + [2]*4, dtype=np.int64),
                "sc_gids": np.full(12, 210, dtype=np.int64),
                "sc_cond_ids": np.array([0,0,1,1]*3, dtype=np.int64),
                "sc_target_to_scored": t2s,
            }
            return {"arrays": z_smk, "manifest": man, "cache_dir": cdir}
        z = dict(np.load(npz_path, allow_pickle=False))
        return {"arrays": z, "manifest": man, "cache_dir": cdir}

    cdir.mkdir(parents=True, exist_ok=True)
    from .scripts.eval_v2_4d_gate import ExternalPriorProjector
    proj = ExternalPriorProjector(ws, ds)

    scored_keys = [str(k) for k in ds.scored_site_keys]
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}
    n_scored = len(scored_keys)
    raw_root = _resolve_raw_cohorts_root(ws)
    inter_root = _resolve_intermediates_root(ws, "experiments/bulk/human_shared_program_20261123/intermediates")

    qfa_path = _resolve_first_existing([
        ws / "experiments/bulk/pr314_context_expansion_20261119/results/retrained_locked/query.fasta",
        raw_root / "experiments/bulk/pr314_context_expansion_20261119/results/retrained_locked/query.fasta",
    ])
    if qfa_path is None:
        raise FileNotFoundError(
            "Unable to locate CD4Q query.fasta for dual-axis exclusion sealing."
        )
    with qfa_path.open("r", encoding="utf-8") as qfh:
        cd4q_accs = {ln[1:].strip().split()[0].split("|")[0] for ln in qfh if ln.startswith(">")}
    allowed_aux_site = np.array(
        [
            str(ds.scored_tiers[i]) == "S0" and str(scored_keys[i]).split(":", 1)[0] not in cd4q_accs
            for i in range(n_scored)
        ],
        dtype=bool,
    )

    uniprot_path = ws / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene: Dict[str, str] = {}
    for row in csv.DictReader(uniprot_path.open("r", encoding="utf-8"), delimiter="\t"):
        acc = str(row.get("Entry", "")).strip()
        gstr = str(row.get("Gene Names (primary)", "")).strip()
        if acc and gstr and gstr != "nan":
            acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()

    gene_res_to_scored: Dict[Tuple[str, str], int] = {}
    for sk_i, sk in enumerate(scored_keys):
        if not allowed_aux_site[sk_i]:
            continue
        acc, rpos = sk.split(":", 1)
        gn = acc_to_gene.get(acc)
        if gn and (gn, rpos) not in gene_res_to_scored:
            gene_res_to_scored[(gn, rpos)] = sk_i

    nat_deny_paths = {
        r["path"] for r in csv.DictReader(
            (ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv").open("r", encoding="utf-8"),
            delimiter="\t",
        )
    }
    cur_geo_path = _resolve_first_existing([
        inter_root / "geo_treatment_perturbations/curated_geo_perturbations.tsv",
        ws / "experiments/atlas/atlas_v1_0/discovery/curated_geo_perturbations.tsv",
        raw_root / "experiments/atlas/atlas_v1_0/discovery/curated_geo_perturbations.tsv",
    ])
    if cur_geo_path is None:
        s4b_path = _resolve_first_existing([
            ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4b_geo_treatment_perturbations.py",
            raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4b_geo_treatment_perturbations.py",
        ])
        s4b_mod = _load_module_if_exists("_s4b_man", s4b_path)
        if s4b_mod is not None and hasattr(s4b_mod, "CURATED_TSV") and Path(s4b_mod.CURATED_TSV).is_file():
            cur_geo_path = Path(s4b_mod.CURATED_TSV)
    if cur_geo_path is None:
        raise FileNotFoundError(
            "Unable to locate curated_geo_perturbations.tsv for GEO evaluation cohort exclusion."
        )
    geo_eval_cohorts = set(pd.read_csv(cur_geo_path, sep="\t")["cohort"].astype(str).unique().tolist())
    sc_eval_cohorts = {
        "signal_seq_gse256403_hela_2024",
        "qurie_seq_bjab_2021",
        "phospho_seq_blair_2025_phospho_multi",
    }

    exposed_model_ids: Dict[str, str] = {}
    bind_dir = ws / "experiments/atlas/v2_m1_input_bindings_20261123"
    dedup_df = pd.read_csv(bind_dir / "CCLE_DEDUP.tsv", sep="\t")
    guard_path = bind_dir / "CCLE_NAME_GUARD.tsv"
    guard_df = pd.read_csv(guard_path, sep="\t") if guard_path.is_file() else None
    guard_mids = (
        set(guard_df["ModelID"].astype(str).str.strip().tolist())
        if guard_df is not None
        else set()
    )
    held45_df = pd.read_csv(bind_dir / "HELD45_MODELID_MAP.tsv", sep="\t")
    held45_mids = {str(x).strip() for x in held45_df["ModelID"].astype(str) if str(x).strip().startswith("ACH-")}
    held45_names = {
        re.sub(r"[^A-Z0-9]", "", str(x).upper())
        for x in held45_df["canonical_name"].astype(str)
        if re.sub(r"[^A-Z0-9]", "", str(x).upper())
    }
    excluded_mids = held45_mids | guard_mids
    guard_names: set = set()
    if guard_df is not None:
        for gcol in ("canonical_name", "StrippedCellLineName", "cell_line"):
            if gcol in guard_df.columns:
                guard_names.update(
                    re.sub(r"[^A-Z0-9]", "", str(x).upper())
                    for x in guard_df[gcol].astype(str)
                    if re.sub(r"[^A-Z0-9]", "", str(x).upper())
                )

    name_to_mid: Dict[str, str] = {}
    for _, r in dedup_df.iterrows():
        mid = str(r["ModelID"]).strip()
        sn = re.sub(r"[^A-Z0-9]", "", str(r["StrippedCellLineName"]).upper())
        if mid.startswith("ACH-") and sn:
            if mid in guard_mids:
                guard_names.add(sn)
            else:
                name_to_mid[sn] = mid
    for mp_fn in ("POOL197_MODELID_MAP.tsv", "HELD45_MODELID_MAP.tsv"):
        mdf = pd.read_csv(bind_dir / mp_fn, sep="\t")
        for _, r in mdf.iterrows():
            mid = str(r["ModelID"]).strip()
            cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
            if mid.startswith("ACH-") and cn:
                if mid in guard_mids:
                    guard_names.add(cn)
                name_to_mid[cn] = mid
    excluded_names = held45_names | guard_names

    def _is_excluded_line(line_name: str) -> bool:
        cl_c = re.sub(r"[^A-Z0-9]", "", str(line_name).upper())
        mid_c = name_to_mid.get(cl_c)
        return (cl_c in excluded_names) or (mid_c is not None and mid_c in excluded_mids)

    # 1. MS Cell Lines (Non-held MS-Phospho Panels, excluding held45 and guard lines + Nusinow MS Proteome)
    ml_path = ws / "experiments/bulk/cellline_multilab_20261030/data/multilab.npz"
    assert str(ml_path) not in nat_deny_paths
    ml = dict(np.load(ml_path, allow_pickle=True))
    ml_y = ml["Y"].astype(np.float32)
    ml_study = ml["study"].astype(str)
    ml_line = ml["line"].astype(str)
    ml_keys = ml["keys"].astype(str)
    ml_lines_178 = ml["lines"].astype(str)
    ml_f_178 = ml["F"].astype(np.float32)
    ml_rna_q_178 = ml["rna"].astype(np.float32)

    allowed_ml_178_idx: List[int] = []
    line_to_allowed: Dict[str, int] = {}
    for orig_i, ln in enumerate(ml_lines_178):
        ln_norm = re.sub(r"[^A-Z0-9]", "", ln.upper())
        mid = name_to_mid.get(ln_norm)
        if ln_norm in held45_names or (mid is not None and mid in excluded_mids):
            continue
        line_to_allowed[ln] = len(allowed_ml_178_idx)
        allowed_ml_178_idx.append(orig_i)
        if mid:
            exposed_model_ids[mid] = "MS_phospho_5panels"

    allowed_ml_178_arr = np.asarray(allowed_ml_178_idx, dtype=np.int64)
    ml_lines_allowed = ml_lines_178[allowed_ml_178_arr]
    ml_f_allowed = ml_f_178[allowed_ml_178_arr]
    ml_rna_q_allowed = ml_rna_q_178[allowed_ml_178_arr]

    keep_ml_rows = [i for i, ln in enumerate(ml_line) if ln in line_to_allowed]
    ml_line_idx = np.array([line_to_allowed[ml_line[i]] for i in keep_ml_rows], dtype=np.int64)

    ml_rna_z_allowed = proj.quantile_to_fit_z(ml_rna_q_allowed, within_cohort_center=False)
    cl_rna = ml_rna_z_allowed[ml_line_idx]
    st_cl_list = [f"CL_{ml_study[i]}" for i in keep_ml_rows]
    uniq_cl_st = sorted(set(st_cl_list))
    cl_gid_map = {s: 160 + j for j, s in enumerate(uniq_cl_st)}
    cl_gids = np.array([cl_gid_map[s] for s in st_cl_list], dtype=np.int64)
    cl_stid = np.array([uniq_cl_st.index(s) for s in st_cl_list], dtype=np.int64)
    cl_priors, cl_dp = proj.build_priors_and_dp(cl_rna, cl_gids)

    ml_col_valid = np.array(
        [k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in ml_keys],
        dtype=bool,
    )
    ml_cols = np.flatnonzero(ml_col_valid)
    sc_cols_ml = np.array([scored_lookup[ml_keys[c]] for c in ml_cols], dtype=np.int64)

    cl_ptm = np.zeros((len(keep_ml_rows), n_scored), dtype=np.float32)
    cl_mask = np.zeros((len(keep_ml_rows), n_scored), dtype=bool)
    cl_F0 = np.zeros((len(keep_ml_rows), n_scored), dtype=np.float32)

    y_sub_ml = ml_y[keep_ml_rows][:, ml_cols]
    f_sub_ml = ml_f_allowed[ml_line_idx][:, ml_cols]
    obs_ml = np.isfinite(y_sub_ml) & np.isfinite(f_sub_ml)
    cl_ptm[:, sc_cols_ml] = np.where(obs_ml, y_sub_ml, 0.0)
    cl_F0[:, sc_cols_ml] = np.where(np.isfinite(f_sub_ml), f_sub_ml, 0.0)
    cl_mask[:, sc_cols_ml] = obs_ml

    # Also build Nusinow MS-proteome cell-line protein residuals (DepMap RNA-matched non-held lines)
    nus_path = ws / "01_data/functional_genomics/raw/ccle_proteomics_nusinow2020/protein_quant_current_normalized.csv.gz"
    nus_df = pd.read_csv(nus_path, low_memory=False)
    sample_cols_nus = [c for c in nus_df.columns if "_TenPx" in str(c) and not str(c).endswith("_Peptides")]
    nus_c2mid: Dict[str, str] = {}
    for c in sample_cols_nus:
        prefix = re.sub(r"[^A-Z0-9]", "", str(c).split("_", 1)[0].upper())
        if prefix in name_to_mid:
            nus_c2mid[c] = name_to_mid[prefix]

    # Extract matched DepMap RNA + Nusinow MS parent-protein matrix [N_nus, 9989] for CORUM buffering supervision
    pp = dict(np.load(inter_root / "v2_full_parent_pool/parent_pool.npz", allow_pickle=False))
    parent_keys = [str(a) for a in pp["parent_keys"]]
    parent_acc_to_idx = {a: i for i, a in enumerate(parent_keys)}
    parent_gene_to_idx = {acc_to_gene[a]: i for i, a in enumerate(parent_keys) if a in acc_to_gene}

    rna_h5_env = os.environ.get("SCP2000_DEPMAP_RNA_H5", "").strip()
    rna_h5_path = _resolve_first_existing(
        ([Path(rna_h5_env).expanduser()] if rna_h5_env else [])
        + [
            inter_root / "depmap_26q1/depmap_rna_reference_quantile.h5",
            ws / "01_data/functional_genomics/processed/depmap_26q1/rna_reference_quantile.h5",
            raw_root / "01_data/functional_genomics/processed/depmap_26q1/rna_reference_quantile.h5",
        ]
    )
    if rna_h5_path is None:
        s4d_path = _resolve_first_existing([
            ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4d_depmap_drug_sensitivity.py",
            raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4d_depmap_drug_sensitivity.py",
        ])
        s4d_mod = _load_module_if_exists("_s4d_md", s4d_path)
        if s4d_mod is not None and hasattr(s4d_mod, "RNA_H5") and Path(s4d_mod.RNA_H5).is_file():
            rna_h5_path = Path(s4d_mod.RNA_H5)
    if rna_h5_path is None:
        raise FileNotFoundError(
            "Unable to locate DepMap RNA H5; set SCP2000_DEPMAP_RNA_H5 or SCP2000_INTERMEDIATES_ROOT."
        )
    with h5py.File(rna_h5_path, "r") as rf:
        dm_mids_all = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q_all = rf["rna_reference_quantile"][:].astype(np.float32)
    dm_mid_to_row = {m: i for i, m in enumerate(dm_mids_all)}
    seen_n_mid: set = set()
    uniq_nus_cols: List[str] = []
    uniq_nus_mids: List[str] = []
    for c in sample_cols_nus:
        m = nus_c2mid.get(c)
        if m and m in dm_mid_to_row and m not in excluded_mids and m not in seen_n_mid:
            seen_n_mid.add(m)
            uniq_nus_cols.append(c)
            uniq_nus_mids.append(m)
            exposed_model_ids.setdefault(m, "MS_proteome_Nusinow2020")
    dm_q = dm_q_all[[dm_mid_to_row[m] for m in uniq_nus_mids]]
    nus_rna_z = proj.quantile_to_fit_z(dm_q, within_cohort_center=False)
    nus_gids = np.full(len(nus_rna_z), 175, dtype=np.int64)
    nus_priors, _ = proj.build_priors_and_dp(nus_rna_z, nus_gids)

    nus_prot_mat = np.full((len(uniq_nus_mids), len(parent_keys)), np.nan, dtype=np.float32)
    vals_nus_all = nus_df[uniq_nus_cols].to_numpy(dtype=np.float32).T  # [N_nus, N_rows]
    for r_idx_n, (_, r_n) in enumerate(nus_df[["Uniprot_Acc", "Gene_Symbol"]].iterrows()):
        u_acc = str(r_n["Uniprot_Acc"]).split("-")[0].strip()
        g_sym = str(r_n["Gene_Symbol"]).strip().upper()
        if u_acc in cd4q_accs:
            continue
        pi = parent_acc_to_idx.get(u_acc)
        if pi is None and g_sym in parent_gene_to_idx:
            pi = parent_gene_to_idx[g_sym]
        if pi is not None and parent_keys[pi] not in cd4q_accs:
            col_v = vals_nus_all[:, r_idx_n]
            if np.isfinite(col_v).sum() >= 20:
                nus_prot_mat[:, pi] = col_v
    # Center Nusinow proteome across the Nusinow panel per protein
    nus_obs = np.isfinite(nus_prot_mat)
    with np.errstate(all="ignore"):
        nus_mu = np.nanmean(nus_prot_mat, axis=0, keepdims=True)
    nus_prot_res = np.where(nus_obs, nus_prot_mat - np.nan_to_num(nus_mu, 0.0), 0.0).astype(np.float32)

    # 2. Paired RNA + Phospho Acute Perturbation Contrasts
    pair_rna_trt: List[np.ndarray] = []
    pair_rna_ctl: List[np.ndarray] = []
    pair_dptm: List[np.ndarray] = []
    pair_mask: List[np.ndarray] = []
    pair_study: List[str] = []
    pair_pathway: List[str] = []
    pair_is_deep_ms: List[bool] = []
    pathway_counts_deep: Dict[str, int] = {"MAPK": 0, "PI3K-mTOR": 0, "CDK": 0, "RTK": 0, "Other_Epigenetic_Metabolic": 0}
    pathway_counts_all: Dict[str, int] = {"MAPK": 0, "PI3K-mTOR": 0, "CDK": 0, "RTK": 0, "Other_Epigenetic_Metabolic": 0}
    train_pert_drugs: set = set()
    train_pert_lines: set = set()

    def _to_fit_z_auto(r_arr: np.ndarray) -> np.ndarray:
        finite_v = r_arr[np.isfinite(r_arr)]
        if len(finite_v) > 0 and float(np.nanmin(finite_v)) >= -0.05 and float(np.nanmean(finite_v)) > 1.2:
            return proj.quantile_to_fit_z(r_arr, within_cohort_center=False)
        return np.nan_to_num(r_arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    p_int_dir = ws / "experiments/bulk/paired_cellline_eval_20261031/intermediates"
    for gse_id in ("GEO.GSE249718", "GEO.GSE287599", "GEO.GSE314073"):
        assert gse_id not in geo_eval_cohorts
        inp = dict(np.load(p_int_dir / gse_id / "inputs.npz", allow_pickle=True))
        smp = pd.read_csv(p_int_dir / gse_id / "samples.tsv", sep="\t")
        rz = _to_fit_z_auto(inp["rna"].astype(np.float32))
        meas = inp["measurement"].astype(np.float32)
        skeys = [str(x) for x in inp["site_keys"]]
        valid_c = np.array([k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in skeys], dtype=bool)
        v_cols = np.flatnonzero(valid_c)
        sc_dest = np.array([scored_lookup[skeys[c]] for c in v_cols], dtype=np.int64)

        smp_cl_clean = smp["cell_line"].astype(str).map(
            lambda x: re.sub(r"[^A-Z0-9]", "", x.split()[0].upper())
        )
        smp_allowed = np.array([not _is_excluded_line(cl_c) for cl_c in smp_cl_clean.tolist()], dtype=bool)
        if not bool(smp_allowed.any()):
            continue
        for cl_clean in sorted(set(smp_cl_clean.loc[smp_allowed].tolist())):
            train_pert_lines.add(cl_clean)
            if cl_clean in name_to_mid:
                assert name_to_mid[cl_clean] not in excluded_mids
                exposed_model_ids[name_to_mid[cl_clean]] = f"paired_pert_{gse_id}"

        is_ctrl = smp["control"].astype(bool).values
        ctrl_b = is_ctrl & smp_allowed
        batches = smp["batch"].astype(str).values
        for b_val in np.unique(batches):
            b_ctl = np.flatnonzero(ctrl_b & (batches == b_val))
            b_trt = np.flatnonzero((~is_ctrl) & smp_allowed & (batches == b_val))
            if len(b_ctl) == 0:
                b_ctl = np.flatnonzero(ctrl_b)
            if len(b_ctl) == 0 or len(b_trt) == 0:
                continue
            r_ctl_mean = rz[b_ctl].mean(axis=0)
            with np.errstate(all="ignore"):
                y_ctl_mean = np.nanmean(meas[b_ctl][:, v_cols], axis=0)
            trt_conds = smp["condition"].astype(str).values[b_trt]
            for cond_v in np.unique(trt_conds):
                t_rows = b_trt[trt_conds == cond_v]
                r_trt_mean = rz[t_rows].mean(axis=0)
                with np.errstate(all="ignore"):
                    y_trt_mean = np.nanmean(meas[t_rows][:, v_cols], axis=0)
                ok_d = np.isfinite(y_trt_mean) & np.isfinite(y_ctl_mean)
                if int(ok_d.sum()) < 25:
                    continue
                dy_vec = np.zeros((n_scored,), dtype=np.float32)
                dm_vec = np.zeros((n_scored,), dtype=bool)
                dy_vec[sc_dest] = np.where(ok_d, (y_trt_mean - y_ctl_mean).astype(np.float32), 0.0)
                dm_vec[sc_dest] = ok_d

                trt_name = str(smp["treatment"].iloc[t_rows[0]])
                train_pert_drugs.add(trt_name.strip().lower())
                fam = "MAPK" if gse_id == "GEO.GSE314073" else _classify_pathway_family(trt_name)
                pair_rna_trt.append(r_trt_mean.astype(np.float32))
                pair_rna_ctl.append(r_ctl_mean.astype(np.float32))
                pair_dptm.append(dy_vec)
                pair_mask.append(dm_vec)
                pair_study.append(gse_id)
                pair_pathway.append(fam)
                pair_is_deep_ms.append(True)
                pathway_counts_deep[fam] = pathway_counts_deep.get(fam, 0) + 1
                pathway_counts_all[fam] = pathway_counts_all.get(fam, 0) + 1

    paul_npz_p = ws / "experiments/bulk/paired_cellline_paul2023_20261101/results/predictions.npz"
    paul_xlsx_p = ws / "01_data/multi_omics/raw/paul2023_mcf10a_emt/41467_2023_36122_MOESM4_ESM.xlsx"
    if paul_npz_p.exists() and paul_xlsx_p.exists() and not _is_excluded_line("MCF10A"):
        pz = dict(np.load(paul_npz_p, allow_pickle=True))
        p_keys = [str(k) for k in pz["keys"]]
        p_truth = pz["truth"].astype(np.float32)
        df_mrna = pd.read_excel(paul_xlsx_p, sheet_name="MRNA", header=None)
        p_cols = df_mrna.iloc[0, 1:].astype(str).tolist()
        df_mrna = df_mrna.iloc[1:]
        X_paul = np.full((len(p_cols), len(proj.vocab)), np.nan, dtype=np.float32)
        hits_p: Dict[int, List[np.ndarray]] = {}
        for sym, vals in zip(df_mrna.iloc[:, 0].astype(str), df_mrna.iloc[:, 1:].to_numpy(float)):
            sym_u = sym.strip().upper()
            j = proj.gene_lookup.get(proj.aliases.get(sym_u, sym_u))
            if j is not None:
                hits_p.setdefault(j, []).append(vals)
        for j, v_list in hits_p.items():
            X_paul[:, j] = np.median(np.vstack(v_list), axis=0).astype(np.float32)
        ok_p = np.isfinite(X_paul)
        probs = np.linspace(0, 1, 1001)
        src_p_q = np.quantile(X_paul[ok_p], probs)
        dst_p_q = np.quantile(ml_rna_q_allowed[np.isfinite(ml_rna_q_allowed)], probs)
        Xq_paul = np.where(ok_p, np.interp(X_paul, src_p_q, dst_p_q), np.nan).astype(np.float32)
        rz_paul = proj.quantile_to_fit_z(Xq_paul, within_cohort_center=False)

        v_p = np.array([k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in p_keys], dtype=bool)
        vc_p = np.flatnonzero(v_p)
        sc_p = np.array([scored_lookup[p_keys[c]] for c in vc_p], dtype=np.int64)
        train_pert_lines.add("MCF10A")
        train_pert_drugs.add("tgfb1")
        for t_i in range(1, min(len(rz_paul), len(p_truth))):
            ok_t = np.isfinite(p_truth[t_i, vc_p]) & np.isfinite(p_truth[0, vc_p])
            if int(ok_t.sum()) >= 25:
                dy_vec = np.zeros((n_scored,), dtype=np.float32)
                dm_vec = np.zeros((n_scored,), dtype=bool)
                dy_vec[sc_p] = np.where(ok_t, p_truth[t_i, vc_p] - p_truth[0, vc_p], 0.0)
                dm_vec[sc_p] = ok_t
                pair_rna_trt.append(rz_paul[t_i])
                pair_rna_ctl.append(rz_paul[0])
                pair_dptm.append(dy_vec)
                pair_mask.append(dm_vec)
                pair_study.append("Paul2023_MCF10A_TGFb")
                pair_pathway.append("RTK")
                pair_is_deep_ms.append(True)
                pathway_counts_deep["RTK"] += 1
                pathway_counts_all["RTK"] += 1

    lp_dir = ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406"
    assert "GEO.GSE101406" not in geo_eval_cohorts
    pair_df = pd.read_csv(lp_dir / "pairing.tsv", sep="\t")
    p100_inv = pd.read_csv(
        ws / "01_data/phospho_perturbation/intermediate/20260905_v10b_external/p100/p100_analyte_inventory.tsv", sep="\t"
    )
    p100_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_P100_inst_info.txt.gz", sep="\t")
    l1000_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_inst_info.txt.gz", sep="\t")
    l1000_gene = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_gene_info.txt.gz", sep="\t")

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_P100_Level4_DIFF_n1684x96.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            p100_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            p100_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            p100_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if p100_mat.shape[0] != len(p100_cids):
                p100_mat = p100_mat.T

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_L1000_Level3_INF_mlr12k_n1667x12328.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            l1000_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            l1000_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            l1000_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if l1000_mat.shape[0] != len(l1000_cids):
                l1000_mat = l1000_mat.T

    raw_to_scored_p100: Dict[str, int] = {}
    for _, r in p100_inv.iterrows():
        rn = str(r["raw_name"]).strip()
        acc = str(r["uniprot_id"]).strip()
        site = str(r["site"]).strip()
        mol = str(r["molecule"]).strip().upper()
        sk = f"{acc}:{site}"
        if sk in scored_lookup and allowed_aux_site[scored_lookup[sk]]:
            raw_to_scored_p100[rn] = scored_lookup[sk]
        elif (mol, site) in gene_res_to_scored:
            raw_to_scored_p100[rn] = gene_res_to_scored[(mol, site)]
    p100_valid_r = [i for i, rid in enumerate(p100_rids) if rid in raw_to_scored_p100]
    p100_dest_sc = np.array([raw_to_scored_p100[p100_rids[i]] for i in p100_valid_r], dtype=np.int64)

    gid_to_sym = {str(r["pr_gene_id"]).strip(): str(r["pr_gene_symbol"]).strip().upper() for _, r in l1000_gene.iterrows()}
    l1000_to_vocab: List[Tuple[int, int]] = []
    for li, rid in enumerate(l1000_rids):
        sym = gid_to_sym.get(str(rid).strip(), "")
        vj = proj.gene_lookup.get(proj.aliases.get(sym, sym))
        if vj is not None:
            l1000_to_vocab.append((li, vj))
    l1000_src_cols = np.array([x[0] for x in l1000_to_vocab], dtype=np.int64)
    l1000_dst_cols = np.array([x[1] for x in l1000_to_vocab], dtype=np.int64)

    probs_l = np.linspace(0, 1, 1001)
    src_l_q = np.quantile(l1000_mat[:, l1000_src_cols].ravel(), probs_l)
    dst_l_q = np.quantile(ml_rna_q_allowed[np.isfinite(ml_rna_q_allowed)], probs_l)
    l1000_q = np.full((len(l1000_cids), len(proj.vocab)), np.nan, dtype=np.float32)
    l1000_q[:, l1000_dst_cols] = np.interp(l1000_mat[:, l1000_src_cols], src_l_q, dst_l_q).astype(np.float32)
    l1000_z = proj.quantile_to_fit_z(l1000_q, within_cohort_center=False)

    p100_cid_map = {c: i for i, c in enumerate(p100_cids)}
    l1000_cid_map = {c: i for i, c in enumerate(l1000_cids)}
    p100_inst = p100_inst[p100_inst["inst_id"].isin(p100_cid_map)].copy()
    l1000_inst = l1000_inst[l1000_inst["inst_id"].isin(l1000_cid_map)].copy()

    l1000_ctl_by_line: Dict[str, np.ndarray] = {}
    p100_ctl_by_line: Dict[str, np.ndarray] = {}
    for cl_id, grp in l1000_inst[l1000_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        if _is_excluded_line(str(cl_id)):
            continue
        rows_c = [l1000_cid_map[x] for x in grp["inst_id"]]
        l1000_ctl_by_line[str(cl_id)] = l1000_z[rows_c].mean(axis=0)
    for cl_id, grp in p100_inst[p100_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        if _is_excluded_line(str(cl_id)):
            continue
        rows_c = [p100_cid_map[x] for x in grp["inst_id"]]
        with np.errstate(all="ignore"):
            p100_ctl_by_line[str(cl_id)] = np.nanmean(p100_mat[rows_c][:, p100_valid_r], axis=0)
        cl_clean = re.sub(r"[^A-Z0-9]", "", str(cl_id).upper())
        train_pert_lines.add(cl_clean)
        if cl_clean in name_to_mid:
            assert name_to_mid[cl_clean] not in excluded_mids
            exposed_model_ids[name_to_mid[cl_clean]] = "LINCS_GSE101406"

    p100_grp = p100_inst.groupby(["cell_id", "pert_id", p100_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()
    l1000_grp = l1000_inst.groupby(["cell_id", "pert_id", l1000_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()

    for _, r in pair_df.iterrows():
        cl_id = str(r["cell_line"]).strip()
        if _is_excluded_line(cl_id):
            continue
        pid = str(r["pert_id"]).strip()
        dose_r = round(float(r["dose_uM"]), 4)
        p_ids = p100_grp.get((cl_id, pid, dose_r))
        l_ids = l1000_grp.get((cl_id, pid, dose_r))
        if not p_ids or not l_ids or cl_id not in l1000_ctl_by_line:
            continue
        p_rows = [p100_cid_map[x] for x in p_ids if x in p100_cid_map]
        l_rows = [l1000_cid_map[x] for x in l_ids if x in l1000_cid_map]
        if not p_rows or not l_rows:
            continue
        with np.errstate(all="ignore"):
            y_trt = np.nanmean(p100_mat[p_rows][:, p100_valid_r], axis=0)
        y_ctl = p100_ctl_by_line.get(cl_id, np.zeros_like(y_trt))
        dy_p = y_trt - np.where(np.isfinite(y_ctl), y_ctl, 0.0)
        ok_p100 = np.isfinite(dy_p)
        if int(ok_p100.sum()) < 20:
            continue
        r_trt = l1000_z[l_rows].mean(axis=0)
        r_ctl = l1000_ctl_by_line[cl_id]
        dy_vec = np.zeros((n_scored,), dtype=np.float32)
        dm_vec = np.zeros((n_scored,), dtype=bool)
        dy_vec[p100_dest_sc] = np.where(ok_p100, np.clip(dy_p, -4.0, 4.0).astype(np.float32), 0.0)
        dm_vec[p100_dest_sc] = ok_p100

        iname = str(r["pert_iname"]).strip().lower()
        train_pert_drugs.add(iname)
        fam = _classify_pathway_family(iname)
        pair_rna_trt.append(r_trt.astype(np.float32))
        pair_rna_ctl.append(r_ctl.astype(np.float32))
        pair_dptm.append(dy_vec)
        pair_mask.append(dm_vec)
        pair_study.append(f"LINCS_{cl_id}")
        pair_pathway.append(fam)
        pair_is_deep_ms.append(False)
        pathway_counts_all[fam] = pathway_counts_all.get(fam, 0) + 1

    pair_rna_trt_arr = np.stack(pair_rna_trt, axis=0).astype(np.float32)
    pair_rna_ctl_arr = np.stack(pair_rna_ctl, axis=0).astype(np.float32)
    pair_dptm_arr = np.stack(pair_dptm, axis=0).astype(np.float32)
    pair_mask_arr = np.stack(pair_mask, axis=0).astype(bool)
    uniq_pair_st = sorted(set(pair_study))
    pair_gids = np.array([180 + uniq_pair_st.index(s) for s in pair_study], dtype=np.int64)
    pair_priors_trt, _ = proj.build_priors_and_dp(pair_rna_trt_arr, pair_gids)
    pair_priors_ctl, _ = proj.build_priors_and_dp(pair_rna_ctl_arr, pair_gids)

    # 3. BOEC SILAC + Kuster2025 ASPC1 PTM-Bridge Contrasts
    ptm_extra_rows: List[np.ndarray] = []
    ptm_extra_elig: List[np.ndarray] = []
    ptm_extra_studies: List[str] = []

    boec_npz_p = _resolve_first_existing([
        inter_root / "conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        ws / "experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        raw_root / "01_data/phospho_perturbation/processed/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        ws / "03_code/pipeline/e2/experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        raw_root / "03_code/pipeline/e2/experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
    ])
    if boec_npz_p is not None:
        bz = dict(np.load(boec_npz_p, allow_pickle=True))
        b_skeys = [str(k) for k in bz["site_keys"]]
        b_fq = bz["feature_query_index"].astype(np.int64)
        b_diff = bz["original_residual_difference"].astype(np.float32)
        b_obs = bz["observed"].astype(bool)
        for col_j in range(b_diff.shape[1]):
            vec = np.zeros((n_scored,), dtype=np.float32)
            msk = np.zeros((n_scored,), dtype=bool)
            for r_i in np.flatnonzero(b_obs[:, col_j]):
                sk = b_skeys[int(b_fq[r_i])]
                si = scored_lookup.get(sk)
                if si is not None and allowed_aux_site[si] and np.isfinite(b_diff[r_i, col_j]):
                    vec[si] = float(np.clip(b_diff[r_i, col_j], -5.0, 5.0))
                    msk[si] = True
            if int(msk.sum()) >= 150:
                ptm_extra_rows.append(vec)
                ptm_extra_elig.append(msk)
                ptm_extra_studies.append("BOEC_PXD036582")

    k_stoich_p = ws / "experiments/bulk/stage2c_data_pack_20261120/kuster2025_kras/SITES_STOICH_RESID.tsv.gz"
    if k_stoich_p.exists() and not _is_excluded_line("ASPC1"):
        kdf = pd.read_csv(k_stoich_p, sep="\t")
        aspc1_cols = [c for c in kdf.columns[1:] if str(c).startswith("ASPC1_")]
        k_skeys = kdf.iloc[:, 0].astype(str).tolist()
        k_valid = [i for i, k in enumerate(k_skeys) if k in scored_lookup and allowed_aux_site[scored_lookup[k]]]
        k_dest = np.array([scored_lookup[k_skeys[i]] for i in k_valid], dtype=np.int64)
        for c in aspc1_cols:
            vals = kdf[c].to_numpy(dtype=np.float32)[k_valid]
            ok = np.isfinite(vals)
            if int(ok.sum()) >= 200:
                vec = np.zeros((n_scored,), dtype=np.float32)
                msk = np.zeros((n_scored,), dtype=bool)
                vec[k_dest] = np.where(ok, np.clip(vals, -5.0, 5.0), 0.0)
                msk[k_dest] = ok
                ptm_extra_rows.append(vec)
                ptm_extra_elig.append(msk)
                ptm_extra_studies.append("KUSTER2025_ASPC1")
        if "ASPC1" in name_to_mid:
            assert name_to_mid["ASPC1"] not in excluded_mids
            exposed_model_ids[name_to_mid["ASPC1"]] = "KUSTER2025_ASPC1_PTM"

    ptm_extra_ptm_arr = np.stack(ptm_extra_rows, axis=0).astype(np.float32) if ptm_extra_rows else np.zeros((0, n_scored), dtype=np.float32)
    ptm_extra_elig_arr = np.stack(ptm_extra_elig, axis=0).astype(bool) if ptm_extra_elig else np.zeros((0, n_scored), dtype=bool)

    # 4. Study-Balanced Pure-Human Single-Cell Phospho-Panel (3 cohorts, 0 overlap with DIM4)
    import anndata as ad
    import scipy.sparse as sp
    from .scripts.eval_v2_4d_gate import _map_sc_rna_to_fit_z

    sc_meta = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
        sep="\t",
        low_memory=False,
    )
    sc_targets_full = np.load(
        ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy",
        mmap_mode="r",
    )
    ptt_df = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/phospho_target_table.tsv",
        sep="\t",
    )
    h5ad_dir = ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad"

    MANUAL_SC_TARGET_SITES: Dict[int, List[str]] = {
        0: ["RPS6:S240", "RPS6:S236", "RPS6:S235"],
        1: ["STAT3:Y705", "STAT3:S727"],
        2: ["MAPK14:T180", "MAPK14:Y182"],
        3: ["AKT1:T308", "AKT1:S473", "AKT1S1:T246"],
        4: ["BTK:Y551", "BTK:Y223"],
        5: ["CREB1:S133", "ATF1:S63"],
        7: ["MAPK1:Y187", "MAPK3:Y204", "RPS6KA1:S380"],
        8: ["JUN:S63", "JUN:S73"],
        9: ["LAT:Y226", "LAT:Y191"],
        10: ["LCP2:S376"],
        11: ["MAP2K1:S298", "MAP2K1:S218", "MAP2K2:S222"],
        12: ["MAPK14:T180", "MAPK14:Y182"],
        18: ["RELA:S536", "RELA:S529"],
        21: ["STAT5A:Y694", "STAT5B:Y699"],
        37: ["RB1:S807", "RB1:S811", "RB1:S780"],
        44: ["JUN:S63", "JUN:S73"],
        45: ["RELA:S529", "RELA:S536"],
        46: ["LMNA:S22", "CDK1:T161"],
        47: ["NFE2L2:S40"],
        48: ["AKT1:S473", "AKT2:S474"],
        49: ["EIF4EBP1:T37", "EIF4EBP1:T46", "EIF4EBP1:S65"],
        50: ["STAT6:Y641"],
        51: ["ZAP70:Y493", "ZAP70:Y319"],
        52: ["LCK:Y505", "LCK:Y394"],
        53: ["STAT5A:Y694"],
        54: ["PLCG1:Y783"],
        55: ["CTNND1:T310"],
        56: ["PDPK1:S241"],
        58: ["BTK:Y551"],
        59: ["H2AFX:S139"],
        60: ["NDRG1:T346"],
    }
    target_to_scored = np.zeros((61, n_scored), dtype=np.float32)
    for _, r in ptt_df.iterrows():
        t_idx = int(r["target_index"])
        if 0 <= t_idx < 61:
            psym = str(r.get("protein_symbol", "")).strip()
            res = str(r.get("residue", "")).strip()
            if psym and res and "pending" not in res.lower():
                for g_part in psym.split(";"):
                    for r_part in res.split(";"):
                        si = gene_res_to_scored.get((g_part.strip().upper(), r_part.strip().upper()))
                        if si is not None:
                            target_to_scored[t_idx, si] = 1.0
    for t_idx, gs_list in MANUAL_SC_TARGET_SITES.items():
        for gs in gs_list:
            gn, rp = gs.split(":", 1)
            si = gene_res_to_scored.get((gn, rp))
            if si is not None:
                target_to_scored[t_idx, si] = 1.0
    row_sums_t = target_to_scored.sum(axis=1, keepdims=True)
    target_to_scored = np.where(row_sums_t > 0, target_to_scored / np.maximum(row_sums_t, 1.0), 0.0).astype(np.float32)

    sc_train_specs = [
        ("iccite_seq_tcell_2025", "iccite_seq_tcell_2025.h5ad", True, 0, 210),
        ("gse300551_iccite_plex_kinase_2025", "gse300551_iccite_plex_kinase_2025.h5ad", True, 1, 211),
        ("signal_seq_gse256404_pdo_caf_2024", "signal_seq_gse256404_pdo_caf_2024.h5ad", False, 2, 212),
    ]
    rng_sc = np.random.default_rng(20261125)
    cells_per_cohort_cap = 2400

    sc_rna_list, sc_pri_list, sc_y_list, sc_ymask_list, sc_cap_list, sc_cid_list, sc_gid_list, sc_cond_list = (
        [], [], [], [], [], [], [], []
    )
    sc_cohort_stats: Dict[str, Any] = {}
    cond_offset = 0

    for ds_id, h5_fn, is_cnt, cid_i, gid_val in sc_train_specs:
        assert ds_id not in sc_eval_cohorts
        sub_m = sc_meta[sc_meta["dataset_id"] == ds_id].sort_values("row_index").reset_index(drop=True)
        ridx_all = sub_m["row_index"].astype(int).values
        adata = ad.read_h5ad(h5ad_dir / h5_fn)
        vnames = [str(v) for v in adata.var_names]

        if ds_id == "gse300551_iccite_plex_kinase_2025":
            is_human_gene = np.array([v == v.upper() and not v.endswith("RIK") and not v.startswith("GM") for v in vnames], dtype=bool)
            is_mouse_gene = np.array([v != v.upper() or v.endswith("RIK") for v in vnames], dtype=bool)
            if sp.issparse(adata.X):
                h_umi = np.asarray(adata.X[:, is_human_gene].sum(axis=1)).ravel()
                m_umi = np.asarray(adata.X[:, is_mouse_gene].sum(axis=1)).ravel()
            else:
                h_umi = adata.X[:, is_human_gene].sum(axis=1)
                m_umi = adata.X[:, is_mouse_gene].sum(axis=1)
            human_cell_ok = (h_umi > 5.0 * np.maximum(m_umi, 1.0)) & (h_umi >= 300.0)
            valid_local = np.flatnonzero(human_cell_ok)
        else:
            valid_local = np.arange(len(sub_m), dtype=np.int64)
            is_human_gene = np.ones(len(vnames), dtype=bool)

        cond_raw = (
            sub_m["condition_label"].fillna("").astype(str) + "|" + sub_m["state_label"].fillna("").astype(str)
        ).values[valid_local]
        uniq_c = sorted(set(cond_raw.tolist()))
        if len(valid_local) <= cells_per_cohort_cap:
            picked_local = valid_local
        else:
            per_c = max(1, cells_per_cohort_cap // max(len(uniq_c), 1))
            picks: List[np.ndarray] = []
            leftover: List[np.ndarray] = []
            for cv in uniq_c:
                c_idx = valid_local[cond_raw == cv]
                if len(c_idx) <= per_c:
                    picks.append(c_idx)
                else:
                    perm_c = rng_sc.permutation(c_idx)
                    picks.append(perm_c[:per_c])
                    leftover.append(perm_c[per_c:])
            picked_local = np.concatenate(picks)
            if len(picked_local) < cells_per_cohort_cap and leftover:
                rem_pool = np.concatenate(leftover)
                need = min(cells_per_cohort_cap - len(picked_local), len(rem_pool))
                picked_local = np.concatenate([picked_local, rng_sc.choice(rem_pool, size=need, replace=False)])
            picked_local = np.sort(picked_local)

        X_sub = adata.X[picked_local][:, is_human_gene]
        X_dense = X_sub.toarray().astype(np.float32) if sp.issparse(X_sub) else np.asarray(X_sub, dtype=np.float32)
        human_vnames = [vnames[j] for j in np.flatnonzero(is_human_gene)]
        rz_sc, det_sc = _map_sc_rna_to_fit_z(X_dense, human_vnames, proj, is_counts=is_cnt)
        gids_sc = np.full(len(rz_sc), gid_val, dtype=np.int64)
        pri_sc, _ = proj.build_priors_and_dp(rz_sc, gids_sc)

        y_sc_raw = np.array(sc_targets_full[ridx_all[picked_local]], dtype=np.float32, copy=True)
        ymask_sc = np.isfinite(y_sc_raw)
        y_sc_norm = np.zeros_like(y_sc_raw)
        for tj in range(y_sc_raw.shape[1]):
            mj = ymask_sc[:, tj]
            if int(mj.sum()) >= 10:
                vals_j = y_sc_raw[mj, tj]
                if float(vals_j.min()) >= 0.0 and float(vals_j.max()) > 25.0:
                    vals_j = np.log1p(np.maximum(vals_j, 0.0))
                mu_j = float(vals_j.mean())
                sd_j = max(float(vals_j.std()), 1e-4)
                y_sc_norm[mj, tj] = np.clip((vals_j - mu_j) / sd_j, -5.0, 5.0)
            else:
                ymask_sc[:, tj] = False

        rna_tot = np.log1p(np.maximum(X_dense, 0.0).sum(axis=1))
        rna_cap_z = (rna_tot - rna_tot.mean()) / max(float(rna_tot.std()), 1e-5)
        with np.errstate(all="ignore"):
            p_raw_log = np.where(ymask_sc, np.log1p(np.maximum(y_sc_raw, 0.0)) if float(np.nanmax(y_sc_raw)) > 25.0 else y_sc_raw, np.nan)
            panel_tot = np.nanmean(p_raw_log, axis=1)
        panel_tot = np.nan_to_num(panel_tot, nan=float(np.nanmedian(panel_tot)))
        panel_cap_z = (panel_tot - panel_tot.mean()) / max(float(panel_tot.std()), 1e-5)
        cap_cov = np.column_stack([rna_cap_z, panel_cap_z]).astype(np.float32)

        cond_picked = (
            sub_m["condition_label"].fillna("").astype(str) + "|" + sub_m["state_label"].fillna("").astype(str)
        ).values[picked_local]
        c_vocab = {c: cond_offset + i for i, c in enumerate(sorted(set(cond_picked.tolist())))}
        cond_offset += len(c_vocab)
        cond_int = np.array([c_vocab[c] for c in cond_picked], dtype=np.int64)

        sc_rna_list.append(rz_sc.astype(np.float16))
        sc_pri_list.append(pri_sc.astype(np.float16))
        sc_y_list.append(y_sc_norm.astype(np.float16))
        sc_ymask_list.append(ymask_sc)
        sc_cap_list.append(cap_cov.astype(np.float16))
        sc_cid_list.append(np.full(len(rz_sc), cid_i, dtype=np.int64))
        sc_gid_list.append(gids_sc)
        sc_cond_list.append(cond_int)

        sc_cohort_stats[ds_id] = {
            "total_raw_cells": int(len(sub_m)),
            "human_filtered_cells": int(len(valid_local)),
            "cached_balanced_cells": int(len(rz_sc)),
            "n_conditions": len(c_vocab),
            "n_active_targets": int((ymask_sc.sum(0) >= 10).sum()),
            "median_detected_genes": float(np.median(det_sc)),
        }

    disallowed = ~allowed_aux_site
    assert not bool(cl_mask[:, disallowed].any()), "S1/S2/CD4Q leak in cl_mask"
    assert not bool(pair_mask_arr[:, disallowed].any()), "S1/S2/CD4Q leak in pair_mask"
    assert not bool(ptm_extra_elig_arr[:, disallowed].any()), "S1/S2/CD4Q leak in ptm_extra_elig"
    assert not bool((target_to_scored[:, disallowed] > 0).any()), "S1/S2/CD4Q leak in sc_target_to_scored"

    exp_rows = [{"ModelID": k, "exposure_source": exposed_model_ids[k]} for k in sorted(exposed_model_ids.keys())]
    pd.DataFrame(exp_rows).to_csv(cdir / "TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv", sep="\t", index=False)

    train_pert_studies_set = set(uniq_pair_st)
    assert len(train_pert_studies_set & geo_eval_cohorts) == 0
    assert "PRIDE.PXD015943" not in train_pert_studies_set

    manifest = {
        "four_seals_untouched": {
            "VAL_793_accessed": False,
            "CPTAC_NAT_204_accessed": False,
            "PRIDE_PXD015943_benchmarKIN_accessed": False,
            "Endometrial_spatial_holdout_accessed": False,
            "External_366_multiomics_overlap": 0,
        },
        "ms_cell_lines": {
            "n_phospho_panel_rows": int(len(cl_rna)),
            "n_unique_phospho_lines_with_rna": int(len(ml_lines_allowed)),
            "includes_held45": False,
            "n_nusinow_proteome_lines_with_rna": int(len(uniq_nus_mids)),
            "n_total_exposed_depmap_model_ids": int(len(exposed_model_ids)),
            "n_depmap_26q1_total_lines": 1719,
            "n_depmap_unseen_independent_lines": int(1719 - len(set(exposed_model_ids.keys()))),
            "drug_or_crispr_labels_read": 0,
        },
        "paired_rna_phospho_contrasts": {
            "total_contrasts": int(len(pair_rna_trt_arr)),
            "deep_shotgun_ms_contrasts_by_pathway": pathway_counts_deep,
            "all_contrasts_incl_lincs_p100_by_pathway": pathway_counts_all,
            "deep_ms_pi3k_mtor_lt_10": bool(pathway_counts_deep.get("PI3K-mTOR", 0) < 10),
            "monotone_nonpositive_foxo_constraint_active": True,
            "overlap_with_36_geo_eval_studies": 0,
            "train_pert_studies": uniq_pair_st,
            "train_pert_lines": sorted(train_pert_lines),
            "train_pert_drugs": sorted(train_pert_drugs),
        },
        "ptm_bridge_extra": {
            "n_extra_rows": int(len(ptm_extra_ptm_arr)),
            "studies": sorted(set(ptm_extra_studies)),
        },
        "human_single_cell_training": {
            "excluded_mouse_cohorts": ["vivo_seq_th17_2025"],
            "overlap_with_dim4_eval_cohorts": 0,
            "dim4_eval_cohorts_100pct_unseen": sorted(sc_eval_cohorts),
            "n_mapped_canonical_targets": int((target_to_scored.sum(1) > 0).sum()),
            "cohorts": sc_cohort_stats,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    arrays_to_save = {
        "cl_rna": cl_rna.astype(np.float16),
        "cl_priors": cl_priors.astype(np.float16),
        "cl_dp": cl_dp.astype(np.float16),
        "cl_F0": cl_F0.astype(np.float16),
        "cl_ptm": cl_ptm.astype(np.float16),
        "cl_mask": cl_mask,
        "cl_gids": cl_gids,
        "cl_stid": cl_stid,
        "nus_rna": nus_rna_z.astype(np.float16),
        "nus_priors": nus_priors.astype(np.float16),
        "nus_gids": nus_gids,
        "nus_prot_res": nus_prot_res.astype(np.float16),
        "nus_prot_mask": nus_obs,
        "pair_rna_trt": pair_rna_trt_arr.astype(np.float16),
        "pair_rna_ctl": pair_rna_ctl_arr.astype(np.float16),
        "pair_priors_trt": pair_priors_trt.astype(np.float16),
        "pair_priors_ctl": pair_priors_ctl.astype(np.float16),
        "pair_dptm": pair_dptm_arr.astype(np.float16),
        "pair_mask": pair_mask_arr,
        "pair_gids": pair_gids,
        "pair_is_deep_ms": np.asarray(pair_is_deep_ms, dtype=bool),
        "ptm_extra_ptm": ptm_extra_ptm_arr.astype(np.float16),
        "ptm_extra_elig": ptm_extra_elig_arr,
        "sc_rna": np.vstack(sc_rna_list),
        "sc_priors": np.vstack(sc_pri_list),
        "sc_y": np.vstack(sc_y_list),
        "sc_ymask": np.vstack(sc_ymask_list),
        "sc_capture_covs": np.vstack(sc_cap_list),
        "sc_cohort_ids": np.concatenate(sc_cid_list),
        "sc_gids": np.concatenate(sc_gid_list),
        "sc_cond_ids": np.concatenate(sc_cond_list),
        "sc_target_to_scored": target_to_scored,
    }
    np.savez_compressed(npz_path, **arrays_to_save)
    return {"arrays": arrays_to_save, "manifest": manifest, "cache_dir": cdir}
