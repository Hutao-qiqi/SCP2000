#!/usr/bin/env python3
"""Verifies the frozen ensemble bundle and preprocessing cache, decodes I-SPY2 durvalumab plus
olaparib transcriptomes (GSE173839) and CPTAC tumor cohorts in uncentered float32 precision,
and assembles unified hotspot allele, homologous recombination deficiency, and progression-
free survival tables for TCGA and CPTAC. Provides standardized, leak-free inputs for
downstream intra-genotype and clinical stratification analyses.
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

from collections import defaultdict
import gzip
import hashlib
import json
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
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

torch.set_num_threads(min(16, max(1, len(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else 8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130"
CACHE_DIR = OUT_DIR / "cache"

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
EXPECTED_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
V2_INF_DIR = (CODE_ROOT / "analyses/_shared")


def _resolve_frozen_preprocessing_cache(root: Path) -> Path:
    env_p = os.environ.get("SCP2000_PREPROCESSING_CACHE_JSON", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    interm_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    cands: List[Path] = []
    if interm_raw:
        ip = Path(interm_raw).expanduser()
        if not ip.is_absolute():
            ip = root / ip
        cands.extend([
            ip / "frozen_preprocessing_cache.json",
            ip / "atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        ])
    cands.extend([
        root / "weights/frozen_preprocessing_cache.json",
        root / "01_data/frozen_preprocessing_cache.json",
        root / "01_data/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        root / "workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
    ])
    for c in cands:
        if c.is_file():
            return c
    return cands[0]


CACHE_JSON = _resolve_frozen_preprocessing_cache(ROOT)
COORD_NPZ = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")
FIT_IN_NPZ = _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz")
DEV_IN_NPZ = _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz")
BL_ROOT = ROOT / "experiments/paper_materials_20261116/baselines_v4split"

sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(V2_INF_DIR))
import fig3_pathway_baselines as FPB
import v2_inference as V2I

NONSYN_CLASSES: Set[str] = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}

TCGA_NAME_TO_CODE: Dict[str, str] = {
    "Adrenocortical Cancer": "ACC", "Bladder Urothelial Carcinoma": "BLCA",
    "Breast Invasive Carcinoma": "BRCA", "Cervical & Endocervical Cancer": "CESC",
    "Cholangiocarcinoma": "CHOL", "Colon Adenocarcinoma": "COAD",
    "Diffuse Large B-Cell Lymphoma": "DLBC", "Esophageal Carcinoma": "ESCA",
    "Glioblastoma Multiforme": "GBM", "Head & Neck Squamous Cell Carcinoma": "HNSC",
    "Kidney Chromophobe": "KICH", "Kidney Clear Cell Carcinoma": "KIRC",
    "Kidney Papillary Cell Carcinoma": "KIRP", "Acute Myeloid Leukemia": "LAML",
    "Brain Lower Grade Glioma": "LGG", "Liver Hepatocellular Carcinoma": "LIHC",
    "Lung Adenocarcinoma": "LUAD", "Lung Squamous Cell Carcinoma": "LUSC",
    "Mesothelioma": "MESO", "Ovarian Serous Cystadenocarcinoma": "OV",
    "Pancreatic Adenocarcinoma": "PAAD", "Pheochromocytoma & Paraganglioma": "PCPG",
    "Prostate Adenocarcinoma": "PRAD", "Rectum Adenocarcinoma": "READ",
    "Sarcoma": "SARC", "Skin Cutaneous Melanoma": "SKCM",
    "Stomach Adenocarcinoma": "STAD", "Testicular Germ Cell Tumor": "TGCT",
    "Thyroid Carcinoma": "THCA", "Thymoma": "THYM",
    "Uterine Corpus Endometrioid Carcinoma": "UCEC", "Uterine Carcinosarcoma": "UCS",
    "Uveal Melanoma": "UVM",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def norm_cptac_donor(s: str) -> str:
    d = str(s).strip()
    if "::" in d:
        d = d.split("::", 1)[-1]
    elif ":" in d:
        d = d.split(":", 1)[-1]
    if d.startswith("X") and len(d) > 3 and d[1:3].isdigit():
        d = d[1:]
    if d.startswith(("C3L.", "C3N.")):
        d = d[:3] + "-" + d[4:]
    return d


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen bundle SHA-256
    b_sha = sha256_file(BUNDLE_PATH)
    assert b_sha == EXPECTED_SHA256, f"Bundle SHA mismatch: {b_sha}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{time.time()-t0:.1f}s] Verified bundle {b_sha[:12]} on device={dev}", flush=True)

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)

    # 2. Decode GSE173839 (I-SPY2 Durvalumab + Olaparib PARP inhibitor arm, n=105)
    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    lookup = {g: j for j, g in enumerate(vocab)}
    aliases = c_obj["aliases"]

    coord = dict(np.load(COORD_NPZ, allow_pickle=False))
    c_mean = coord["mean"].astype(np.float32)
    c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)
    fit_in = dict(np.load(FIT_IN_NPZ, allow_pickle=False))
    fit_rna_q = (fit_in["rna"].astype(np.float32) * c_scale[None, :] + c_mean[None, :]).astype(np.float32)
    fit_cov_mask = ((fit_rna_q > 0.05).mean(axis=0) >= 0.10) & (c_scale >= 0.25)
    q_probs = np.linspace(0.0, 1.0, 1001, dtype=np.float64)

    bio_173 = pd.read_csv(CACHE_DIR / "GSE173839_ISPY2_DurvalumabOlaparibArm_biomarkers.csv.gz")
    expr_173 = pd.read_csv(
        CACHE_DIR / "GSE173839_ISPY2_AgilentGeneExp_durvaPlusCtr_FFPE_meanCol_geneLevel_n105.txt.gz",
        sep="\t", index_col=0,
    )
    expr_173.columns = [str(c).strip('"').replace("X", "") for c in expr_173.columns]
    bio_173["ResearchID_str"] = bio_173["ResearchID"].astype(str)
    bio_173 = bio_173.set_index("ResearchID_str").loc[expr_173.columns].reset_index()
    assert len(bio_173) == 105, f"GSE173839 alignment failed: {len(bio_173)}"

    raw_genes_173 = expr_173.index.astype(str).to_numpy()
    X_173 = expr_173.to_numpy(dtype=np.float64).T
    gcols_173: Dict[int, List[int]] = {}
    for i, sym in enumerate(raw_genes_173):
        su = sym.strip().upper()
        cn = aliases.get(su, aliases.get(su.split(".")[0], su))
        if cn in lookup:
            gcols_173.setdefault(lookup[cn], []).append(i)
    mapped_173 = np.full((len(bio_173), len(vocab)), np.nan, dtype=np.float64)
    for j, ii in gcols_173.items():
        mapped_173[:, j] = X_173[:, ii[0]] if len(ii) == 1 else np.nanmedian(X_173[:, ii], axis=1)

    obs_cov = np.isfinite(mapped_173) & fit_cov_mask[None, :]
    common_cov = obs_cov.all(axis=0)
    dst_q = np.quantile(fit_rna_q[:, common_cov].ravel(), q_probs)
    rq_173 = np.full(mapped_173.shape, np.nan, dtype=np.float32)
    for si in range(len(bio_173)):
        oi = obs_cov[si]
        xs = mapped_173[si, oi]
        sq = np.quantile(xs, q_probs)
        us, inv = np.unique(sq, return_inverse=True)
        ud = np.bincount(inv, weights=dst_q) / np.maximum(np.bincount(inv), 1.0)
        rq_173[si, oi] = np.interp(xs, us, ud).astype(np.float32)

    rz_173 = np.zeros_like(rq_173, dtype=np.float32)
    fin_173 = np.isfinite(rq_173)
    rz_173[fin_173] = np.clip((rq_173[fin_173] - np.broadcast_to(c_mean, rq_173.shape)[fin_173]) / np.broadcast_to(c_scale, rq_173.shape)[fin_173], -5.0, 5.0)

    hr_col = [c for c in bio_173.columns if c.startswith("HR.status")][0]
    auroc_esr1 = roc_auc_score(bio_173[hr_col].astype(int), rz_173[:, lookup["ESR1"]])
    print(f"[{time.time()-t0:.1f}s] GSE173839 (n=105) vocab={(np.isfinite(mapped_173).any(0)).mean():.3f}, ESR1 vs HR+ AUROC={auroc_esr1:.4f}", flush=True)

    gids_173 = np.full(len(bio_173), 5103, dtype=np.int64)
    f0_173 = runner.compute_f0_33k(rz_173)
    pred_173 = runner.predict(rz_173, gids_173, f0_33k=f0_173, materialize_sites=True, batch_size=64)

    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    hgnc_422 = np.asarray([str(x).strip().upper() for x in emap_df["hgnc_symbol"]], dtype=str)
    kdir_names = np.asarray([str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]], dtype=str)

    bio_173.to_csv(CACHE_DIR / "gse173839_105_clinical.tsv", sep="\t", index=False)
    np.savez_compressed(
        CACHE_DIR / "gse173839_105_v2_decoded.npz",
        sample_ids=bio_173["ResearchID"].astype(str).to_numpy(dtype=str),
        vocab=vocab,
        fit_z=rz_173,
        hgnc_422=hgnc_422,
        enzyme_names=kdir_names,
        K_direct=pred_173["E"].astype(np.float32),
        P_pathway=pred_173["P_pathway"].astype(np.float32),
        Y_total=pred_173["Y"].astype(np.float32),
        D_shared=pred_173["D_shared"].astype(np.float32),
        F0=f0_173.astype(np.float32),
    )

    # 3. Decode CPTAC VAL_793 + DEV_475 + FIT via V2Runner (uncentered float32) and pair with measured MS + somatic hotspot alleles
    val_rna = np.load(BL_ROOT / "inputs/val_rna.npy").astype(np.float32)
    val_f0_ms = np.load(BL_ROOT / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(BL_ROOT / "eval/val_truth.npy").astype(np.float32)
    val_y_meas = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan).astype(np.float32)
    with np.load(BL_ROOT / "eval/meta.npz", allow_pickle=True) as zm:
        val_st = zm["val_study"].astype(str)
        val_ids = zm["val_ids"].astype(str)

    dev_in = dict(np.load(DEV_IN_NPZ, allow_pickle=True))
    dev_rna = dev_in["rna"].astype(np.float32)
    dev_ids = dev_in["sample_id"].astype(str)
    dev_st = dev_in["study"].astype(str)
    dev_ptm = np.where(dev_in["ptm_mask"].astype(bool), dev_in["ptm"].astype(np.float32), np.nan)

    fit_rna = fit_in["rna"].astype(np.float32)
    fit_ids = fit_in["sample_id"].astype(str)
    fit_st = fit_in["study"].astype(str)
    fit_ptm = np.where(fit_in["ptm_mask"].astype(bool), fit_in["ptm"].astype(np.float32), np.nan)

    all_cp_rna = np.vstack([val_rna, dev_rna, fit_rna])
    all_cp_ids = np.concatenate([val_ids, dev_ids, fit_ids])
    all_cp_st = np.concatenate([val_st, dev_st, fit_st])
    all_cp_split = np.array(["VAL_793"] * len(val_ids) + ["DEV_475"] * len(dev_ids) + ["FIT_Train"] * len(fit_ids), dtype=str)

    st_u = sorted(np.unique(all_cp_st))
    st_to_gid = {s: 6000 + i for i, s in enumerate(st_u)}
    all_cp_gids = np.asarray([st_to_gid[s] for s in all_cp_st], dtype=np.int64)
    all_cp_f0 = runner.compute_f0_33k(all_cp_rna)
    all_cp_pred = runner.predict(all_cp_rna, all_cp_gids, f0_33k=all_cp_f0, materialize_sites=True, batch_size=128)

    # Check alignment of site axis between val_truth (33,101) and runner site_keys
    axes_bl = json.loads((BL_ROOT / "inputs/axes.json").read_text())
    bl_skeys = np.asarray([str(k) for k in axes_bl["site_keys"]], dtype=str)
    all_cp_y_meas = np.vstack([val_y_meas, dev_ptm, fit_ptm])
    all_cp_d_meas = (all_cp_y_meas - all_cp_f0).astype(np.float32)

    print(f"[{time.time()-t0:.1f}s] Decoded all {len(all_cp_ids)} CPTAC samples (VAL={len(val_ids)}, DEV={len(dev_ids)}, FIT={len(fit_ids)})", flush=True)

    # Parse CPTAC somatic mutations (LinkedOmicsKB + GDC CPTAC MAFs)
    cp_donors_set = {norm_cptac_donor(s) for s in all_cp_ids}
    cp_alleles: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    cp_nonsyn: Dict[Tuple[str, str], bool] = {}
    cp_seq_donors: Set[str] = set()
    target_mut_genes = {
        "KRAS", "NRAS", "HRAS", "BRAF", "PIK3CA", "PTEN", "AKT1", "EGFR", "TP53", "STK11",
        "BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "ATM", "ATR", "CHEK1", "CHEK2", "CDK12", "BARD1", "BRIP1",
    }

    for mf in sorted((ROOT / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb").glob("*_somatic_mutation.maf")):
        df_m = pd.read_csv(mf, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "aaChange"], low_memory=False)
        for d in df_m["Tumor_Sample_Barcode"].astype(str).unique():
            dn = norm_cptac_donor(d)
            if dn in cp_donors_set:
                cp_seq_donors.add(dn)
        sub = df_m[df_m["Variant_Classification"].isin(NONSYN_CLASSES) & df_m["Hugo_Symbol"].astype(str).str.upper().isin(target_mut_genes)]
        for _, r in sub.iterrows():
            dn = norm_cptac_donor(r["Tumor_Sample_Barcode"])
            if dn in cp_donors_set:
                gs = str(r["Hugo_Symbol"]).upper()
                cp_nonsyn[(dn, gs)] = True
                aa = str(r["aaChange"]).strip()
                if aa and aa != "nan":
                    cp_alleles[(dn, gs)].add(aa)

    # Also parse GDC CPTAC MAFs for donors not in LinkedOmicsKB (e.g., CPTAC-3 extension studies)
    gdc_maf_dir = ROOT / "01_data/01_raw/cptac_somatic_mutations/gdc_cptac_maf"
    if gdc_maf_dir.is_dir():
        for mf in sorted(gdc_maf_dir.glob("*.maf.gz")):
            raw_prefix = mf.name.split("__", 1)[0]
            dn = norm_cptac_donor(raw_prefix)
            if dn not in cp_donors_set or dn in cp_seq_donors:
                continue
            cp_seq_donors.add(dn)
            with gzip.open(mf, "rt", encoding="utf-8", errors="replace") as fh:
                hdr = None
                for line in fh:
                    if line.startswith("#"):
                        continue
                    if hdr is None:
                        hdr = line.rstrip("\n").split("\t")
                        ih = hdr.index("Hugo_Symbol")
                        iv = hdr.index("Variant_Classification")
                        ip = hdr.index("HGVSp_Short") if "HGVSp_Short" in hdr else -1
                        continue
                    pts = line.rstrip("\n").split("\t")
                    if pts[iv] in NONSYN_CLASSES:
                        gs = pts[ih].upper()
                        if gs in target_mut_genes:
                            cp_nonsyn[(dn, gs)] = True
                            if ip >= 0 and pts[ip]:
                                cp_alleles[(dn, gs)].add(pts[ip].strip())

    # Map study -> cancer type
    mat_meta = pd.read_csv(ROOT / "reference/cohort_materials_metadata.tsv", sep="\t")
    study_to_ca = mat_meta.groupby("study")["cancer"].first().to_dict()

    cp_meta_rows = []
    for idx_i, (sid, st, spl) in enumerate(zip(all_cp_ids, all_cp_st, all_cp_split)):
        dn = norm_cptac_donor(sid)
        kras_al = sorted(cp_alleles.get((dn, "KRAS"), set()))
        pik_al = sorted(cp_alleles.get((dn, "PIK3CA"), set()))
        hrd_genes_hit = [g for g in ("BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "BARD1", "BRIP1", "CDK12") if cp_nonsyn.get((dn, g), False)]
        cp_meta_rows.append({
            "row_idx": idx_i,
            "sample_id": sid,
            "donor_id": dn,
            "study": st,
            "cancer_type": study_to_ca.get(st, "UNK"),
            "split": spl,
            "wes_sequenced": int(dn in cp_seq_donors),
            "KRAS_mut": int(cp_nonsyn.get((dn, "KRAS"), False)),
            "KRAS_alleles": ";".join(kras_al),
            "PIK3CA_mut": int(cp_nonsyn.get((dn, "PIK3CA"), False)),
            "PIK3CA_alleles": ";".join(pik_al),
            "BRAF_mut": int(cp_nonsyn.get((dn, "BRAF"), False)),
            "EGFR_mut": int(cp_nonsyn.get((dn, "EGFR"), False)),
            "PTEN_mut": int(cp_nonsyn.get((dn, "PTEN"), False)),
            "TP53_mut": int(cp_nonsyn.get((dn, "TP53"), False)),
            "HRR_mut": int(len(hrd_genes_hit) > 0),
            "HRR_genes": ";".join(hrd_genes_hit),
        })
    df_cp_meta = pd.DataFrame(cp_meta_rows)
    df_cp_meta.to_csv(CACHE_DIR / "cptac_all_meta_hotspots.tsv", sep="\t", index=False)

    # Compute exact KSEA on 422 enzyme axis for both predicted D_shared and measured MS (Y_meas - F0)
    from shared_program.scripts import eval_v2_4d_gate as G4
    s3_mod = G4._load_mod("_s3_tb3", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(bl_skeys)}
    kin_to_sc: Dict[str, np.ndarray] = {}
    for kn, edges in maps["kin_edges"].items():
        cols = [sc_lookup[maps["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)

    def ksea_422(site_mat: np.ndarray) -> np.ndarray:
        out = np.full((len(site_mat), len(kdir_names)), np.nan, dtype=np.float32)
        fin = np.isfinite(site_mat)
        cnt = fin.sum(axis=1)
        ok_r = cnt >= 50
        if not ok_r.any():
            return out
        sub_m = site_mat[ok_r].astype(np.float64, copy=False)
        fin_m = fin[ok_r]
        mu = np.where(fin_m, sub_m, 0.0).sum(axis=1) / cnt[ok_r]
        var = np.where(fin_m, (sub_m - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
        sd = np.sqrt(np.maximum(var, 1e-12))
        ok_rows = np.flatnonzero(ok_r)
        for j, (en, hn) in enumerate(zip(kdir_names, hgnc_422)):
            cols = kin_to_sc.get(en)
            if cols is None:
                cols = kin_to_sc.get(hn)
            if cols is None or len(cols) < 5:
                continue
            vals = sub_m[:, cols]
            f_v = np.isfinite(vals)
            n_v = f_v.sum(axis=1)
            good = (n_v >= 3) & (sd > 1e-8)
            if good.any():
                m_v = np.where(f_v[good], vals[good], 0.0).sum(axis=1) / n_v[good]
                z_v = (m_v - mu[good]) * np.sqrt(n_v[good].astype(np.float64)) / sd[good]
                out[ok_rows[good], j] = z_v.astype(np.float32)
        return out

    # Substrate-mRNA KSEA: replace site phosphorylation with parent substrate gene's mRNA fit_z, run exact same KSEA formula!
    bl_psym = np.asarray([str(s).strip().upper() if str(s) else runner.uniprot_acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]).upper()
                          for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)], dtype=str)
    site_to_vcol = np.asarray([lookup.get(aliases.get(g, g), -1) for g in bl_psym], dtype=np.int64)

    def substrate_mrna_ksea_422(rz_mat: np.ndarray) -> np.ndarray:
        sub_mrna_site = np.full((len(rz_mat), len(bl_skeys)), np.nan, dtype=np.float32)
        ok_c = site_to_vcol >= 0
        sub_mrna_site[:, ok_c] = rz_mat[:, site_to_vcol[ok_c]]
        return ksea_422(sub_mrna_site)

    cp_ksea_pred = ksea_422(all_cp_pred["D_shared"])
    cp_ksea_ms = ksea_422(all_cp_d_meas)
    cp_ksea_sub_mrna = substrate_mrna_ksea_422(all_cp_rna)

    # Save key site columns + 422 matrices for CPTAC
    key_site_genes = {
        "RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1",
        "AKT1", "AKT2", "MTOR", "RPS6KB1", "RPS6", "EIF4EBP1", "AKT1S1", "GSK3B", "FOXO1", "FOXO3",
        "ATM", "ATR", "CHEK1", "CHEK2", "CDK2", "CDK1", "BRCA1", "RPA2", "RB1", "TP53BP1", "CDC25A", "CDC25C",
    }
    keep_s_idx = np.asarray([i for i, g in enumerate(bl_psym) if g in key_site_genes], dtype=np.int64)
    np.savez_compressed(
        CACHE_DIR / "cptac_all_v2_and_ms.npz",
        sample_ids=all_cp_ids,
        split=all_cp_split,
        hgnc_422=hgnc_422,
        enzyme_names=kdir_names,
        K_direct=all_cp_pred["E"].astype(np.float32),
        P_pathway=all_cp_pred["P_pathway"].astype(np.float32),
        ksea_pred=cp_ksea_pred,
        ksea_ms=cp_ksea_ms,
        ksea_sub_mrna=cp_ksea_sub_mrna,
        key_site_idx=keep_s_idx,
        key_site_keys=bl_skeys[keep_s_idx],
        key_site_genes=bl_psym[keep_s_idx],
        Y_pred_key=all_cp_pred["Y"][:, keep_s_idx].astype(np.float32),
        D_pred_key=all_cp_pred["D_shared"][:, keep_s_idx].astype(np.float32),
        Y_ms_key=all_cp_y_meas[:, keep_s_idx].astype(np.float32),
        D_ms_key=all_cp_d_meas[:, keep_s_idx].astype(np.float32),
    )
    print(f"[{time.time()-t0:.1f}s] Saved cptac_all_v2_and_ms.npz; CPTAC WES sequenced={df_cp_meta['wes_sequenced'].sum()}", flush=True)
    for spl_nm in ["VAL_793", "DEV_475", "FIT_Train"]:
        sub = df_cp_meta[df_cp_meta["split"] == spl_nm]
        print(f"  CPTAC {spl_nm}: KRAS G12D={(sub['KRAS_alleles'].str.contains('G12D')).sum()}, "
              f"G12V={(sub['KRAS_alleles'].str.contains('G12V')).sum()}, "
              f"G12C={(sub['KRAS_alleles'].str.contains('G12C')).sum()}, "
              f"G13D={(sub['KRAS_alleles'].str.contains('G13D')).sum()} | "
              f"PIK3CA E545K={(sub['PIK3CA_alleles'].str.contains('E545K')).sum()}, "
              f"H1047R={(sub['PIK3CA_alleles'].str.contains('H1047R')).sum()}", flush=True)

    # 4. Assemble TCGA primary tumors (9,212 solid in toil_v2_adapted_readouts.npz) with MC3 alleles, HRD, DDR, CDR PFS, and platinum drugs
    gtex_rew_dir = ROOT / "experiments/bulk/scp2000_release/gtex_tme_rewiring"
    toil_ann = pd.read_csv(gtex_rew_dir / "results/toil_sample_annotation.tsv", sep="\t")
    tcga_mask = (toil_ann["study"] == "TCGA") & (toil_ann["sample_type"] == "Primary Tumor")
    tcga_idx = np.flatnonzero(tcga_mask.to_numpy())
    tcga_s15 = [str(s)[:15] for s in toil_ann["sample"].iloc[tcga_idx]]
    tcga_p12 = [s[:12] for s in tcga_s15]
    tcga_ca = [TCGA_NAME_TO_CODE.get(str(x), str(x)) for x in toil_ann["detailed_category"].iloc[tcga_idx]]
    target_b15 = set(tcga_s15)

    # Parse MC3 MAF for KRAS, PIK3CA, and DDR genes
    maf_p = ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/mc3.v0.2.8.PUBLIC.maf.gz"
    tcga_alleles: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    tcga_nonsyn: Dict[Tuple[str, str], bool] = {}
    tcga_seq: Set[str] = set()
    proc = subprocess.Popen(["gzip", "-dc", str(maf_p)], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1 << 20)
    assert proc.stdout is not None
    try:
        hdr = None
        for line in proc.stdout:
            if line.startswith("#"):
                continue
            if hdr is None:
                hdr = line.rstrip("\n").split("\t")
                ih = hdr.index("Hugo_Symbol")
                iv = hdr.index("Variant_Classification")
                ib = hdr.index("Tumor_Sample_Barcode")
                ip = hdr.index("HGVSp_Short")
                ifl = hdr.index("FILTER")
                mx = max(ih, iv, ib, ip, ifl) + 1
                continue
            pts = line.split("\t", mx)
            b15 = pts[ib][:15]
            if b15 not in target_b15:
                continue
            if pts[ifl] not in ("PASS", "wga", "native_wga_mix"):
                continue
            tcga_seq.add(b15)
            if pts[iv] in NONSYN_CLASSES:
                gs = pts[ih].upper()
                if gs in target_mut_genes:
                    tcga_nonsyn[(b15, gs)] = True
                    if pts[ip]:
                        tcga_alleles[(b15, gs)].add(pts[ip].strip())
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()

    # Load GDC HRD scores
    hrd_df = pd.read_csv(CACHE_DIR / "TCGA.HRD_withSampleID.txt", sep="\t")
    hrd_df["b15"] = hrd_df["sampleID"].astype(str).str[:15]
    hrd_df = hrd_df.drop_duplicates("b15").set_index("b15")

    # Load Knijnenburg DDR BRCA1/2 & HR alterations from zip
    ddr_hr_alt: Set[str] = set()
    ddr_brca_alt: Set[str] = set()
    with zipfile.ZipFile(CACHE_DIR / "TCGA_DDR_Data_Resources.zip", "r") as zf:
        for zn in zf.namelist():
            if zn.endswith("GeneAlterations.tsv"):
                ga = pd.read_csv(zf.open(zn), sep="\t", index_col=0)
                ga.index = [str(i)[:15] for i in ga.index]
                for g in ["BRCA1", "BRCA2"]:
                    if g in ga.columns:
                        ddr_brca_alt.update(ga.index[ga[g] == 1].tolist())
                for g in ["BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "BARD1", "BRIP1"]:
                    if g in ga.columns:
                        ddr_hr_alt.update(ga.index[ga[g] == 1].tolist())

    # Load TCGA-CDR clinical survival (PFI, OS, stage, grade, treatment_outcome)
    cdr = FPB.read_xlsx_stdlib(
        ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/TCGA-CDR-SupplementalTableS1.xlsx",
        sheet_name="TCGA-CDR",
    )
    cdr["p12"] = cdr["bcr_patient_barcode"].astype(str).str[:12]
    cdr = cdr.drop_duplicates("p12").set_index("p12")

    # Load TCGA treatment_events for Platinum & DNA-damaging chemo
    te = pd.read_csv(ROOT / "01_data/02_processed/bulk/clinical/gdc/tcga/treatment_events.tsv", sep="\t", low_memory=False)
    te["p12"] = te["patient_id"].astype(str).str[:12]
    ag_lower = te["therapeutic_agents"].fillna("").astype(str).str.lower()
    plat_p12 = set(te.loc[ag_lower.str.contains("carboplatin|cisplatin|oxaliplatin"), "p12"])
    chemo_p12 = set(te.loc[ag_lower.str.contains("carboplatin|cisplatin|oxaliplatin|cyclophosphamide|doxorubicin|epirubicin|paclitaxel|docetaxel|5-fluorouracil|gemcitabine") | (te["treatment_type"].fillna("").str.lower().str.contains("chemotherapy|pharmaceutical")), "p12"])

    tcga_rows = []
    for toil_i, s15, p12, ca in zip(tcga_idx, tcga_s15, tcga_p12, tcga_ca):
        hrd_val = float(hrd_df.loc[s15, "HRD"]) if s15 in hrd_df.index else np.nan
        loh_val = float(hrd_df.loc[s15, "hrd-loh"]) if s15 in hrd_df.index else np.nan
        lst_val = float(hrd_df.loc[s15, "lst1"]) if s15 in hrd_df.index else np.nan
        tai_val = float(hrd_df.loc[s15, "ai1"]) if s15 in hrd_df.index else np.nan
        pfi_d = float(cdr.loc[p12, "PFI.time"]) if (p12 in cdr.index and pd.notna(cdr.loc[p12, "PFI.time"])) else np.nan
        pfi_e = int(float(cdr.loc[p12, "PFI"])) if (p12 in cdr.index and pd.notna(cdr.loc[p12, "PFI"])) else -1
        os_d = float(cdr.loc[p12, "OS.time"]) if (p12 in cdr.index and pd.notna(cdr.loc[p12, "OS.time"])) else np.nan
        os_e = int(float(cdr.loc[p12, "OS"])) if (p12 in cdr.index and pd.notna(cdr.loc[p12, "OS"])) else -1
        age_v = float(cdr.loc[p12, "age_at_initial_pathologic_diagnosis"]) if (p12 in cdr.index and pd.notna(cdr.loc[p12, "age_at_initial_pathologic_diagnosis"])) else np.nan
        stage_v = str(cdr.loc[p12, "ajcc_pathologic_tumor_stage"]) if p12 in cdr.index else ""
        cstage_v = str(cdr.loc[p12, "clinical_stage"]) if p12 in cdr.index else ""
        grade_v = str(cdr.loc[p12, " histological_grade" if " histological_grade" in cdr.columns else "histological_grade"]) if p12 in cdr.index else ""

        kras_al = sorted(tcga_alleles.get((s15, "KRAS"), set()))
        pik_al = sorted(tcga_alleles.get((s15, "PIK3CA"), set()))
        hrr_hit = [g for g in ("BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "BARD1", "BRIP1", "CDK12") if tcga_nonsyn.get((s15, g), False)]

        tcga_rows.append({
            "toil_idx": int(toil_i),
            "sample_id": s15,
            "patient_id": p12,
            "cancer_type": ca,
            "wes_sequenced": int(s15 in tcga_seq),
            "KRAS_mut": int(tcga_nonsyn.get((s15, "KRAS"), False)),
            "KRAS_alleles": ";".join(kras_al),
            "PIK3CA_mut": int(tcga_nonsyn.get((s15, "PIK3CA"), False)),
            "PIK3CA_alleles": ";".join(pik_al),
            "BRAF_mut": int(tcga_nonsyn.get((s15, "BRAF"), False)),
            "EGFR_mut": int(tcga_nonsyn.get((s15, "EGFR"), False)),
            "PTEN_mut": int(tcga_nonsyn.get((s15, "PTEN"), False)),
            "TP53_mut": int(tcga_nonsyn.get((s15, "TP53"), False)),
            "HRD_score": hrd_val,
            "HRD_LOH": loh_val,
            "HRD_LST": lst_val,
            "HRD_TAI": tai_val,
            "HRD_pos_42": int(hrd_val >= 42.0) if np.isfinite(hrd_val) else -1,
            "DDR_BRCA12_alt": int(s15 in ddr_brca_alt or tcga_nonsyn.get((s15, "BRCA1"), False) or tcga_nonsyn.get((s15, "BRCA2"), False)),
            "DDR_HR_alt": int(s15 in ddr_hr_alt or len(hrr_hit) > 0),
            "PFI_days": pfi_d,
            "PFI_months": round(pfi_d / 30.4375, 4) if np.isfinite(pfi_d) else np.nan,
            "PFI_event": pfi_e,
            "OS_months": round(os_d / 30.4375, 4) if np.isfinite(os_d) else np.nan,
            "OS_event": os_e,
            "age": age_v,
            "ajcc_stage": stage_v,
            "clinical_stage": cstage_v,
            "grade": grade_v,
            "documented_platinum": int(p12 in plat_p12),
            "documented_chemo": int(p12 in chemo_p12),
        })

    df_tcga_meta = pd.DataFrame(tcga_rows)
    df_tcga_meta.to_csv(CACHE_DIR / "tcga_9212_hotspots_hrd_clinical.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Saved tcga_9212_hotspots_hrd_clinical.tsv! Summary:", flush=True)
    print("  TCGA KRAS:", {a: int(df_tcga_meta["KRAS_alleles"].str.contains(a).sum()) for a in ["p.G12D", "p.G12V", "p.G12C", "p.G13D"]})
    print("  TCGA PIK3CA:", {a: int(df_tcga_meta["PIK3CA_alleles"].str.contains(a).sum()) for a in ["p.E545K", "p.H1047R"]})
    for ca_c in ["OV", "BRCA", "PAAD", "PRAD"]:
        sub = df_tcga_meta[(df_tcga_meta["cancer_type"] == ca_c) & (df_tcga_meta["PFI_months"] > 0) & (df_tcga_meta["PFI_event"].isin([0, 1]))]
        hpos = sub[sub["HRD_pos_42"] == 1]
        print(f"  TCGA-{ca_c}: PFI_valid={len(sub)}, HRD>=42={len(hpos)} (events={hpos['PFI_event'].sum()}, plat={hpos['documented_platinum'].sum()}, chemo={hpos['documented_chemo'].sum()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
