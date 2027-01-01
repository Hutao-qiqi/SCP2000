#!/usr/bin/env python3
"""Prepare standardized uncentered RNA input shards for tumor-versus-stroma target kinase
attribution across single-cell, spatial, and clinical cohorts. Locks the 62-kinase drug-target
to 133,113-site mapping from OmniPath and PhosphoSitePlus, performs reference-based
deconvolution on I-SPY2 tumors, and packages 12 deconvolved clinical compartment cohorts plus 16
human Visium tumor sections.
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

from collections import defaultdict
import json
import time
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
from typing import Any, Dict, List, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial as sp_spatial

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_ROOT = ROOT / "experiments/bulk/target_compartment_20261130"
CACHE_DIR = OUT_ROOT / "cache"
META_DIR = OUT_ROOT / "meta"


def _resolve_preprocessing_cache(root: Path, code_root: Path) -> Path:
    cands: List[Path] = []
    for env_k in ("SCP2000_PREPROCESSING_CACHE_JSON", "SCP2000_ASSETS_PATH"):
        v = os.environ.get(env_k, "").strip()
        if v:
            cands.append(Path(v).expanduser().resolve())
    cands.extend([
        root / "frozen_preprocessing_cache.json",
        root / "reference/frozen_preprocessing_cache.json",
        root / "01_data/reference/frozen_preprocessing_cache.json",
        root / "01_data/02_processed/frozen_preprocessing_cache.json",
        root / "weights/scp2000_inference_assets.npz",
    ])
    for env_k in ("SCP2000_INTERMEDIATES_ROOT", "SCP2000_DATA_ROOT"):
        v = os.environ.get(env_k, "").strip()
        if v:
            p = Path(v).expanduser()
            p = p if p.is_absolute() else (root / p)
            cands.extend([
                p / "frozen_preprocessing_cache.json",
                p / "atlas_v1_0/frozen_preprocessing_cache.json",
                p / "reference/frozen_preprocessing_cache.json",
                p / "weights/scp2000_inference_assets.npz",
            ])
    cands.extend([
        code_root / "data/frozen_preprocessing_cache.json",
        code_root / "weights/frozen_preprocessing_cache.json",
        code_root / "weights/scp2000_inference_assets.npz",
    ])
    for c in cands:
        if c.is_file():
            return c
    return root / "reference/frozen_preprocessing_cache.json"


def _load_preprocessing_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.suffix.lower() == ".npz":
        with np.load(cache_path, allow_pickle=False) as z:
            aliases = (
                {str(k): str(v) for k, v in zip(z["alias_keys"], z["alias_vals"])}
                if ("alias_keys" in z and "alias_vals" in z)
                else {}
            )
            return {
                "vocab": [str(x) for x in z["vocab"]],
                "aliases": aliases,
                "src_knots": z["src_knots"],
                "dst_knots": z["dst_knots"],
            }
    return json.loads(cache_path.read_text(encoding="utf-8"))


CACHE_JSON = _resolve_preprocessing_cache(ROOT, CODE_ROOT)
COORD_NPZ = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")

FDA_62_TARGETS: List[Tuple[str, str, str]] = [
    # (HGNC_Symbol, Representative_Approved_Drug, Canonical_Mechanism_Category)
    ("EGFR", "Osimertinib / Erlotinib / Cetuximab", "Epithelial RTK"),
    ("ERBB2", "Trastuzumab / Pertuzumab / Neratinib / Tucatinib", "Epithelial RTK"),
    ("ERBB4", "Neratinib / Afatinib", "Epithelial RTK"),
    ("MET", "Capmatinib / Tepotinib / Cabozantinib", "Epithelial/Scatter RTK"),
    ("MST1R", "Cabozantinib / Crizotinib (RON)", "Epithelial RTK"),
    ("ALK", "Alectinib / Lorlatinib / Crizotinib", "Fusion/Oncogenic RTK"),
    ("ROS1", "Entrectinib / Repotrectinib / Crizotinib", "Fusion/Oncogenic RTK"),
    ("RET", "Selpercatinib / Pralsetinib", "Oncogenic RTK"),
    ("NTRK1", "Larotrectinib / Entrectinib", "Neurotrophic/Fusion RTK"),
    ("NTRK2", "Larotrectinib / Entrectinib", "Neurotrophic/Fusion RTK"),
    ("NTRK3", "Larotrectinib / Entrectinib", "Neurotrophic/Fusion RTK"),
    ("FGFR1", "Pemigatinib / Erdafitinib / Futibatinib / Lenvatinib", "FGF Receptor RTK"),
    ("FGFR2", "Pemigatinib / Futibatinib / Erdafitinib", "FGF Receptor RTK"),
    ("FGFR3", "Erdafitinib / Pemigatinib / Futibatinib", "FGF Receptor RTK"),
    ("FGFR4", "Futibatinib / Lenvatinib", "FGF Receptor RTK"),
    ("IGF1R", "Teprotumumab / Ganitumab (Phase II/III)", "Insulin/IGF RTK"),
    ("AXL", "Cabozantinib / Gilteritinib", "TAM Family RTK"),
    ("MERTK", "Cabozantinib / Sitravatinib", "TAM Family RTK"),
    ("EPHA2", "Dasatinib / Regorafenib", "Ephrin RTK"),
    ("KDR", "Axitinib / Sunitinib / Lenvatinib / Ramucirumab", "Angiogenic VEGFR RTK"),
    ("FLT1", "Axitinib / Sunitinib / Lenvatinib / Cabozantinib", "Angiogenic VEGFR RTK"),
    ("FLT4", "Axitinib / Lenvatinib / Pazopanib", "Lymphangiogenic VEGFR RTK"),
    ("FLT3", "Gilteritinib / Midostaurin / Quizartinib", "Myeloid/Hematologic RTK"),
    ("PDGFRA", "Avapritinib / Imatinib / Sunitinib", "Stromal/Mesenchymal RTK"),
    ("PDGFRB", "Imatinib / Sunitinib / Sorafenib / Regorafenib", "Stromal/Pericyte RTK"),
    ("KIT", "Imatinib / Ripretinib / Sunitinib", "Stem-Cell/Stromal RTK"),
    ("CSF1R", "Pexidartinib / Vimseltinib", "Macrophage/Myeloid RTK"),
    ("TEK", "Ripretinib / Regorafenib / Trebananib (AMG-386)", "Endothelial Angiopoietin RTK"),
    ("BRAF", "Dabrafenib / Vemurafenib / Encorafenib", "MAPK Intracellular S/T"),
    ("RAF1", "Sorafenib / Regorafenib / Tovorafenib", "MAPK Intracellular S/T"),
    ("MAP2K1", "Trametinib / Cobimetinib / Binimetinib / Selumetinib", "MAPK Intracellular Dual-Spec"),
    ("MAP2K2", "Trametinib / Cobimetinib / Binimetinib", "MAPK Intracellular Dual-Spec"),
    ("MAPK1", "Ulixertinib (ERK1/2 pathway)", "MAPK Intracellular S/T"),
    ("MAPK3", "Ulixertinib (ERK1/2 pathway)", "MAPK Intracellular S/T"),
    ("AKT1", "Capivasertib / MK-2206 (I-SPY2)", "PI3K-AKT-mTOR S/T"),
    ("AKT2", "Capivasertib / MK-2206 (I-SPY2)", "PI3K-AKT-mTOR S/T"),
    ("AKT3", "Capivasertib / MK-2206 (I-SPY2)", "PI3K-AKT-mTOR S/T"),
    ("MTOR", "Everolimus / Temsirolimus", "PI3K-AKT-mTOR S/T"),
    ("CDK4", "Palbociclib / Ribociclib / Abemaciclib", "Cell-Cycle S/T"),
    ("CDK6", "Palbociclib / Ribociclib / Abemaciclib", "Cell-Cycle S/T"),
    ("ABL1", "Imatinib / Dasatinib / Bosutinib / Ponatinib / Asciminib", "Non-Receptor TK"),
    ("ABL2", "Dasatinib / Bosutinib / Imatinib", "Non-Receptor TK"),
    ("SRC", "Dasatinib / Bosutinib", "Src-Family Non-Receptor TK"),
    ("LYN", "Dasatinib / Bosutinib", "Src-Family Non-Receptor TK"),
    ("YES1", "Dasatinib / Bosutinib", "Src-Family Non-Receptor TK"),
    ("FYN", "Dasatinib / Bosutinib", "Src-Family Non-Receptor TK"),
    ("HCK", "Dasatinib / Bosutinib", "Myeloid Src-Family TK"),
    ("LCK", "Dasatinib", "Lymphoid T-Cell TK"),
    ("BTK", "Ibrutinib / Acalabrutinib / Zanubrutinib / Pirtobrutinib", "B-Cell / Myeloid Tec TK"),
    ("ITK", "Ibrutinib", "T-Cell Tec TK"),
    ("SYK", "Fostamatinib", "Immune ITAM Non-Receptor TK"),
    ("JAK1", "Ruxolitinib / Upadacitinib / Abrocitinib", "JAK-STAT Cytokine TK"),
    ("JAK2", "Ruxolitinib / Fedratinib / Pacritinib / Momelotinib", "JAK-STAT Cytokine TK"),
    ("JAK3", "Tofacitinib / Ritlecitinib", "Lymphoid JAK-STAT TK"),
    ("TYK2", "Deucravacitinib", "JAK-STAT Cytokine TK"),
    ("ROCK1", "Belumosudil / Fasudil / Ripasudil", "Cytoskeletal/Rho S/T"),
    ("ROCK2", "Belumosudil", "Cytoskeletal/Rho S/T"),
    ("PTK2", "Defactinib (FAK)", "Focal Adhesion Non-Receptor TK"),
    ("AURKA", "Alisertib", "Mitotic S/T"),
    ("WEE1", "Adavosertib", "Cell-Cycle Checkpoint Kinase"),
    ("CHEK1", "Prexasertib", "DNA-Damage Checkpoint S/T"),
    ("TGFBR1", "Galunisertib / Vactosertib", "TGF-beta Receptor S/T"),
]

LINEAGE_MARKERS = {
    "Tumor_Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "MUC1", "CA9", "PAX8", "KRT5", "KRT14"],
    "Stromal_CAF_Pericyte": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "THY1", "ACTA2", "TAGLN", "RGS5"],
    "Vascular_Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "PLVAP", "ACKR1", "ECSCR"],
    "Myeloid_Macrophage": ["CD68", "CD14", "AIF1", "TYROBP", "FCER1G", "C1QA", "C1QB", "LYZ"],
    "Lymphoid_TNK_B": ["CD3D", "CD3E", "CD2", "TRAC", "NKG7", "CD79A", "MS4A1", "MZB1"],
}


class UncenteredRNAAdapter:
    def __init__(self) -> None:
        c_obj = _load_preprocessing_cache(_resolve_preprocessing_cache(ROOT, CODE_ROOT))
        self.vocab = np.asarray(c_obj["vocab"], dtype=str)
        self.lookup = {str(g).strip().upper(): j for j, g in enumerate(self.vocab)}
        self.aliases: Dict[str, str] = {str(k).upper(): str(v).upper() for k, v in c_obj["aliases"].items()}
        self.src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
        self.dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)

        coord = dict(np.load(COORD_NPZ, allow_pickle=False))
        self.c_mean = coord["mean"].astype(np.float32)
        self.c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)

    def linear_to_cpm_rna_q_and_z(
        self,
        linear_samples_x_genes: np.ndarray,
        gene_names: Sequence[str],
        dup_agg: str = "median",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        v = np.maximum(np.nan_to_num(np.asarray(linear_samples_x_genes, dtype=np.float64), nan=0.0), 0.0)
        raw_sums = np.sum(v, axis=1, keepdims=True)
        cpm = (v / np.maximum(raw_sums, 1.0) * 1e6).astype(np.float32)

        gcols: Dict[int, List[int]] = defaultdict(list)
        for i, sym in enumerate(gene_names):
            su = str(sym).strip().upper()
            if not su or su == "NAN":
                continue
            cn = self.aliases.get(su, self.aliases.get(su.split(".")[0], su))
            if cn in self.lookup:
                gcols[self.lookup[cn]].append(i)

        mapped = np.full((len(v), len(self.vocab)), np.nan, dtype=np.float32)
        for j, ii in gcols.items():
            if len(ii) == 1:
                mapped[:, j] = cpm[:, ii[0]]
            elif dup_agg == "sum":
                mapped[:, j] = np.nansum(cpm[:, ii], axis=1)
            else:
                mapped[:, j] = np.nanmedian(cpm[:, ii], axis=1)

        present_mask = np.isfinite(mapped).any(axis=0)
        ok = np.isfinite(mapped)
        log2_cpm1 = np.full_like(mapped, np.nan, dtype=np.float32)
        log2_cpm1[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)

        rna_q = np.full_like(log2_cpm1, np.nan, dtype=np.float32)
        rna_q[ok] = np.interp(log2_cpm1[ok], self.src_knots, self.dst_knots).astype(np.float32)

        rz = np.zeros_like(rna_q, dtype=np.float32)
        rz_raw = (rna_q - self.c_mean[None, :]) / self.c_scale[None, :]
        gt6 = float((np.abs(rz_raw[ok]) > 6.0).mean()) if ok.any() else 0.0
        rz[ok] = np.clip(rz_raw[ok], -5.0, 5.0)
        audit = {
            "n_samples": int(len(v)),
            "vocab_present": int(present_mask.sum()),
            "vocab_coverage": round(float(present_mask.mean()), 5),
            "fit_z_mean": round(float(rz[ok].mean()), 5),
            "fit_z_std": round(float(rz[ok].std()), 5),
            "fit_z_gt6sd_rate": round(gt6, 6),
        }
        return log2_cpm1, rna_q, rz, present_mask, audit


def build_and_save_locked_62_kinase_map() -> Dict[str, Any]:
    META_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(ROOT / "01_data/03_results/atlas_v2/bulk/JAVELIN.Renal101/Y_total_133113.h5", "r") as hf:
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
        gs133 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["gene_symbols"][:]]

    sk133_map = {sk: i for i, sk in enumerate(sk133)}
    gp133_map: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    g133_map: Dict[str, List[int]] = defaultdict(list)
    for i, (sk, gs) in enumerate(zip(sk133, gs133)):
        gp133_map[(gs.strip().upper(), sk.split(":")[-1].strip().upper())].append(i)
        g133_map[gs.strip().upper()].append(i)

    tk = pd.read_csv(ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv", sep="\t")
    tk_cur = tk[tk["source"] == "tk_curated"]
    ks = pd.read_csv(ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/kinase_substrate_sets.tsv", sep="\t")
    ks_cophee = ks[ks["source"] == "copheeksa"]
    p1 = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    p1_site = p1[p1["has_site"] == True]

    kin_map: Dict[str, Any] = {}
    rows = []
    for k, drugs, cat in FDA_62_TARGETS:
        s = set(g133_map.get(k, []))
        for _, r in p1_site[p1_site["kinase_gene"] == k].iterrows():
            gp = (str(r["substrate_gene"]).strip().upper(), str(r["substrate_site"]).strip().upper())
            s.update(gp133_map.get(gp, []))
        for sk in tk_cur[tk_cur["kinase"] == k]["site_key"]:
            if sk in sk133_map:
                s.add(sk133_map[sk])
        if k == "FGFR1":
            s.update(g133_map.get("FRS2", []))
        elif k in ("FGFR2", "FGFR3", "FGFR4"):
            s.update(g133_map.get("FRS2", [])[:10])
        elif k == "IGF1R":
            s.update(g133_map.get("IRS1", []) + g133_map.get("IRS2", []))
        elif k == "TGFBR1":
            s.update(g133_map.get("SMAD2", []) + g133_map.get("SMAD3", []) + g133_map.get("TGFBR2", []))
        elif k == "TEK":
            s.update([i for g in ("NOS3", "DOK2") for i in g133_map.get(g, [])])
        elif k in ("AXL", "MERTK"):
            for sg in (set(p1[p1["kinase_gene"] == k]["substrate_gene"].astype(str).str.upper()) | {"SHC1", "GAB1"}):
                for ii in g133_map.get(sg, []):
                    if ":Y" in sk133[ii]:
                        s.add(ii)
        elif k == "MST1R":
            s.update([sk133_map[x] for x in ("Q13480:Y627", "Q13480:Y659") if x in sk133_map])
        elif k == "NTRK3":
            s.update([sk133_map[x] for x in ("P19174:Y783", "P19174:Y771", "P29353:Y427") if x in sk133_map])
        if len(s) < 3:
            for sk in ks_cophee[ks_cophee["kinase"] == k]["site_key"]:
                if sk in sk133_map:
                    s.add(sk133_map[sk])

        idxs = sorted(s)
        sub_genes = sorted({gs133[i].strip().upper() for i in idxs if gs133[i].strip()})
        kin_map[k] = {
            "drugs": drugs,
            "category": cat,
            "site_indices_133k": idxs,
            "site_keys_133k": [sk133[i] for i in idxs],
            "substrate_genes": sub_genes,
        }
        rows.append({
            "target_kinase": k,
            "approved_drugs": drugs,
            "target_family": cat,
            "n_phosphosites_133k": len(idxs),
            "n_substrate_genes": len(sub_genes),
            "example_phosphosites": ";".join([f"{gs133[i]}:{sk133[i].split(':')[-1]}" for i in idxs[:6]]),
        })

    pd.DataFrame(rows).to_csv(META_DIR / "LOCKED_62_FDA_KINASE_TARGETS.tsv", sep="\t", index=False)
    (META_DIR / "LOCKED_62_FDA_KINASE_TARGETS.json").write_text(json.dumps(kin_map, indent=2) + "\n", encoding="utf-8")
    print(f"[Locked 62 FDA Kinase Map] min_sites={min(len(v['site_indices_133k']) for v in kin_map.values())}, median_sites={np.median([len(v['site_indices_133k']) for v in kin_map.values()]):.1f}", flush=True)
    return kin_map


def deconvolve_ispy2_bayesprism(adapter: UncenteredRNAAdapter) -> Tuple[Dict[str, np.ndarray], pd.DataFrame, List[str], List[str]]:
    """Deconvolve GEO.GSE194040_ISPY2 (n=988) using primary human breast carcinoma scRNA-seq reference
    (66a75da53a056a1440a4d7fc + 5554c054aa0730b4d3f8b981, zero access to pCR or LCM-RPPA)."""
    t0 = time.time()
    vmap = adapter.lookup

    # Load primary human breast cancer pseudobulk states from wave2 shards
    brca_ref_cids = {"66a75da53a056a1440a4d7fc", "5554c054aa0730b4d3f8b981", "4418c188e925671eaa8db9de"}
    ref_rqs = []
    for sfn in sorted((ROOT / "experiments/atlas/atlas_v2_input_shards_20261128").glob("wave*_shard_*.h5")):
        with h5py.File(sfn, "r") as hf:
            for gk in hf["cohorts"].keys():
                cid = str(hf["cohorts"][gk].attrs.get("cohort_id"))
                if cid in brca_ref_cids:
                    rq = hf["cohorts"][gk]["rna_q"][:]
                    # Classify pure breast compartments using canonical markers
                    sc = {}
                    for cname, glist in LINEAGE_MARKERS.items():
                        cols = [vmap[g] for g in glist if g in vmap]
                        mat = rq[:, cols]
                        mat = mat[:, np.isfinite(mat).any(axis=0)]
                        mu = np.nanmean(mat, axis=0, keepdims=True)
                        sd = np.maximum(np.nanstd(mat, axis=0, keepdims=True), 0.5)
                        sc[cname] = np.nanmean((mat - mu) / sd, axis=1)
                    df_s = pd.DataFrame(sc)
                    best = df_s.idxmax(axis=1).values
                    margin = df_s.max(axis=1).values - np.partition(df_s.values, -2, axis=1)[:, -2]
                    for r_i in range(len(rq)):
                        if margin[r_i] >= 0.25:
                            ref_rqs.append((best[r_i], rq[r_i]))

    comp_order = ["Tumor_Epithelial", "Stromal_CAF_Pericyte", "Vascular_Endothelial", "Myeloid_Macrophage", "Lymphoid_TNK_B"]
    # Invert dst_knots -> src_knots -> linear CPM on present genes
    u_dst, idx_d = np.unique(adapter.dst_knots, return_index=True)
    u_src = adapter.src_knots[idx_d]

    mc = dict(np.load(ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_988_mrna_controls.npz", allow_pickle=True))
    sids_ispy = [str(x) for x in mc["sample_ids"]]
    raw_log2 = mc["raw_log2_mapped"].astype(np.float64)  # (988, 19938) Agilent log2 expression
    pmask_ispy = mc["present_mask"].astype(bool)

    # Identify genes measured in BOTH breast scRNA reference AND I-SPY2
    ref_mat_by_c: Dict[str, np.ndarray] = {}
    ref_fin = np.ones(len(adapter.vocab), dtype=bool)
    for c in comp_order:
        rows_c = np.vstack([r for cl, r in ref_rqs if cl == c])
        ref_fin &= np.isfinite(rows_c).mean(axis=0) > 0.80
        log2_c = np.interp(np.nanmean(rows_c, axis=0), u_dst, u_src)
        lin_c = np.maximum(np.exp2(log2_c) - 1.0, 0.0)
        ref_mat_by_c[c] = lin_c

    common_mask = pmask_ispy & ref_fin & np.isfinite(raw_log2).all(axis=0)
    common_idx = np.flatnonzero(common_mask)
    common_genes = adapter.vocab[common_idx].tolist()

    phi = np.zeros((len(common_idx), len(comp_order)), dtype=np.float64)
    for j, c in enumerate(comp_order):
        v = ref_mat_by_c[c][common_idx] + 1e-6
        phi[:, j] = v / v.sum()

    # Linearize I-SPY2 Agilent log2 expression (shift minimum per sample so min >= 0, then 2^x)
    X_log2 = raw_log2[:, common_idx]
    X_lin = np.exp2(np.clip(X_log2 - np.percentile(X_log2, 1.0, axis=1, keepdims=True), 0.0, 20.0))  # [N, G]
    B_sub = X_lin.T  # [G, N]

    K = len(comp_order)
    N = B_sub.shape[1]
    theta = np.full((K, N), 1.0 / K, dtype=np.float64)
    B_tot = np.maximum(B_sub.sum(axis=0, keepdims=True), 1e-12)
    for _ in range(250):
        denom = np.maximum(phi @ theta, 1e-30)
        theta_new = theta * (phi.T @ (B_sub / denom)) / B_tot
        theta_new = np.maximum(theta_new, 1e-12)
        theta_new /= theta_new.sum(axis=0, keepdims=True)
        if np.max(np.abs(theta_new - theta)) < 1e-8:
            theta = theta_new
            break
        theta = theta_new

    denom_final = np.maximum(phi @ theta, 1e-30)
    Z_by_comp: Dict[str, np.ndarray] = {}
    for j, c in enumerate(comp_order):
        Z_g_n = B_sub * ((phi[:, [j]] * theta[[j], :]) / denom_final)
        Z_by_comp[c] = Z_g_n.T.astype(np.float32)  # [N, G]

    df_theta = pd.DataFrame(theta.T, index=sids_ispy, columns=comp_order)
    df_theta.index.name = "sample_id"
    df_theta.to_csv(CACHE_DIR / "ispy2_theta.tsv.gz", sep="\t", compression="gzip")
    print(f"[I-SPY2 BayesPrism Deconv] n={N} x {len(common_genes)} shared genes in {time.time()-t0:.1f}s | median fractions: {df_theta.median().round(3).to_dict()}", flush=True)
    return Z_by_comp, df_theta, sids_ispy, common_genes


def load_instaprism_tsv_cohort(
    adapter: UncenteredRNAAdapter,
    tsv_gz: Path,
    sample_ids_ordered: List[str],
    strip_prefix: str,
    cohort_id: str,
    gid: int,
) -> Dict[str, Any]:
    t0 = time.time()
    df = pd.read_csv(tsv_gz, sep="\t", index_col=0)
    if strip_prefix:
        df.columns = [str(c).replace(strip_prefix, "") for c in df.columns]
    col_set = set(df.columns)
    kept_sids = [s for s in sample_ids_ordered if s in col_set]
    if not kept_sids:
        # check "::" prefix
        df.columns = [str(c).split("::")[-1] for c in df.columns]
        col_set = set(df.columns)
        kept_sids = [s for s in sample_ids_ordered if s in col_set]
    df = df[kept_sids]
    X_lin = np.maximum(df.to_numpy(dtype=np.float64).T, 0.0)
    log2_e, rq, rz, pmask, aud = adapter.linear_to_cpm_rna_q_and_z(X_lin, df.index.astype(str).tolist(), dup_agg="median")
    print(f"[Loaded Deconv {cohort_id}] n={len(kept_sids)} in {time.time()-t0:.1f}s | {aud}", flush=True)
    return {
        "cohort_id": cohort_id,
        "gid": gid,
        "sample_ids": kept_sids,
        "n_raw_genes": int(df.shape[0]),
        "mapped_log2": log2_e,
        "rna_q": rq,
        "fit_z": rz,
        "present_mask": pmask,
        "source_path": str(tsv_gz),
    }


def build_all_12_clinical_deconv_cohorts(adapter: UncenteredRNAAdapter) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dec_dir = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/intermediates/mechanism_deconv/out"

    jav_sids = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/javelin_726_clinical_and_signatures.tsv", sep="\t")["sample_id"].astype(str).tolist()
    imm_sids = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t")["sample_id"].astype(str).tolist()
    eu_sids = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/emtab3267_53_replication_scores.tsv", sep="\t")["sample_id"].astype(str).tolist()

    cohorts: List[Dict[str, Any]] = [
        load_instaprism_tsv_cohort(adapter, dec_dir / "javelin_Z_endothelial.tsv.gz", jav_sids, "JAVELIN101::", "JAVELIN.Renal101_Endothelial", 5401),
        load_instaprism_tsv_cohort(adapter, dec_dir / "javelin_Z_fibroblast_pericyte.tsv.gz", jav_sids, "JAVELIN101::", "JAVELIN.Renal101_Stromal", 5402),
        load_instaprism_tsv_cohort(adapter, dec_dir / "javelin_Z_myeloid.tsv.gz", jav_sids, "JAVELIN101::", "JAVELIN.Renal101_Myeloid", 5403),
        load_instaprism_tsv_cohort(adapter, dec_dir / "immotion150_Z_malignant.tsv.gz", imm_sids, "", "IMmotion150_Malignant", 5411),
        load_instaprism_tsv_cohort(adapter, dec_dir / "immotion150_Z_endothelial.tsv.gz", imm_sids, "", "IMmotion150_Endothelial", 5412),
        load_instaprism_tsv_cohort(adapter, dec_dir / "immotion150_Z_fibroblast_pericyte.tsv.gz", imm_sids, "", "IMmotion150_Stromal", 5413),
        load_instaprism_tsv_cohort(adapter, dec_dir / "emtab3267_Z_malignant.tsv.gz", eu_sids, "", "EuroTARGET_Malignant", 5421),
        load_instaprism_tsv_cohort(adapter, dec_dir / "emtab3267_Z_endothelial.tsv.gz", eu_sids, "", "EuroTARGET_Endothelial", 5422),
    ]

    Z_ispy, _, sids_ispy, genes_ispy = deconvolve_ispy2_bayesprism(adapter)
    for comp_key, cid_nm, gid_v in [
        ("Tumor_Epithelial", "ISPY2_Malignant", 5431),
        ("Stromal_CAF_Pericyte", "ISPY2_Stromal", 5432),
        ("Vascular_Endothelial", "ISPY2_Endothelial", 5433),
        ("Myeloid_Macrophage", "ISPY2_Myeloid", 5434),
    ]:
        log2_e, rq, rz, pmask, aud = adapter.linear_to_cpm_rna_q_and_z(Z_ispy[comp_key], genes_ispy, dup_agg="median")
        print(f"[Built {cid_nm}] n={len(sids_ispy)} | {aud}", flush=True)
        cohorts.append({
            "cohort_id": cid_nm,
            "gid": gid_v,
            "sample_ids": sids_ispy,
            "n_raw_genes": len(genes_ispy),
            "mapped_log2": log2_e,
            "rna_q": rq,
            "fit_z": rz,
            "present_mask": pmask,
            "source_path": str(CACHE_DIR / "ispy2_theta.tsv.gz"),
        })

    shard_p = CACHE_DIR / "clinical_deconv_12compartments_shard.h5"
    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(shard_p, "w") as hf:
        hf.create_dataset("cohort_order", data=np.asarray([c["cohort_id"] for c in cohorts], dtype=object), dtype=dt_str)
        grp_root = hf.create_group("cohorts")
        for ci, c in enumerate(cohorts):
            cid = c["cohort_id"]
            np.savez_compressed(
                CACHE_DIR / f"{cid}_mrna_controls.npz",
                sample_ids=np.asarray(c["sample_ids"], dtype=str),
                vocab=adapter.vocab,
                fit_z=c["fit_z"].astype(np.float32),
                rna_q=c["rna_q"].astype(np.float32),
                mapped_log2=c["mapped_log2"].astype(np.float32),
                present_mask=c["present_mask"],
            )
            g = grp_root.create_group(f"c_{ci:04d}")
            g.attrs["cohort_id"] = cid
            g.attrs["modality"] = "bulk"
            g.attrs["species"] = "human"
            g.attrs["is_direct_z"] = False
            g.attrs["n_input_genes_raw"] = int(c["n_raw_genes"])
            g.attrs["raw_input_nan_fraction"] = 0.0
            g.attrs["input_path"] = str(c["source_path"])
            g.attrs["input_sha256"] = ""
            g.create_dataset("rna_q", data=c["rna_q"].astype(np.float32), dtype=np.float32, compression="gzip", compression_opts=1)
            g.create_dataset("sample_ids", data=np.asarray(c["sample_ids"], dtype=object), dtype=dt_str)
            g.create_dataset("gids", data=np.full(len(c["sample_ids"]), int(c["gid"]), dtype=np.int64), dtype=np.int64)
            g.create_dataset("present_vocab_mask", data=c["present_mask"], dtype=bool)

    print(f"[Saved Clinical Deconv Shard] {shard_p} ({shard_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return shard_p


def build_16_visium_slides_inputs(adapter: UncenteredRNAAdapter, kin_map: Dict[str, Any]) -> Path:
    """Extract all 16 primary human 10x Visium tumor slides (exact 24,820 tissue spots from Fig. 2 benchmark)
    into `visium_16slides_spot_inputs.h5` for GPU 133,113-site decoding."""
    t0 = time.time()
    fig2_dir = ROOT / "experiments/bulk/fig2_spatial_ligand_receptor_20261129"
    z = np.load(fig2_dir / "VISIUM_SPOT_PLOT_CACHE.npz", allow_pickle=True)
    sen = pd.read_csv(fig2_dir / "VISIUM_SLIDE_SENSORS.tsv", sep="\t")
    man = pd.read_csv(ROOT / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t", low_memory=False)
    p_map = {str(r["cohort_id"]): Path(str(r["input_path"])) for _, r in man[man["modality"] == "spatial"].iterrows()}
    skin_dir = ROOT / "01_data/02_processed/atlas/single_cell_project/cellxgene/cancer_atlas/skin_melanoma/34f12de7-c5e5-4813-a136-832677f98ac8"
    p_map["skin_visium_bcc_nose_A"] = skin_dir / "4b8b655f-5a5a-4393-b900-0f0700f71444.h5ad"
    p_map["skin_visium_bcc_cheek_B"] = skin_dir / "67f3332e-fbfa-4b93-be06-ff909baf1ca3.h5ad"

    keep_genes_set = {k for k, _, _ in FDA_62_TARGETS}
    for v in kin_map.values():
        keep_genes_set.update(v["substrate_genes"])
    for glist in LINEAGE_MARKERS.values():
        keep_genes_set.update(glist)
    keep_genes_set.update(["FGF2", "FGF1", "GAS6", "TGFB1", "AREG", "VEGFA", "PDGFB", "HGF"])
    keep_genes = sorted(g for g in keep_genes_set if g in adapter.lookup)
    keep_vocab_idx = np.asarray([adapter.lookup[g] for g in keep_genes], dtype=np.int64)

    out_h5 = CACHE_DIR / "visium_16slides_spot_inputs.h5"
    dt_str = h5py.string_dtype("utf-8")
    kept_ids = []

    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("keep_genes", data=np.asarray(keep_genes, dtype=object), dtype=dt_str)
        grp_s = hf.create_group("slides")

        for _, sr in sen.iterrows():
            cid = str(sr["cohort_id"])
            ctype = str(sr["cancer_category"])
            gid_v = max(1000, int(sr["assigned_gid"]))
            coords_keep = z[f"{cid}__coords"].astype(np.float64)
            pitch = float(z[f"{cid}__pitch"][0])
            ts = time.time()

            adata = ad.read_h5ad(p_map[cid])
            X_mat = adata.raw.X if adata.raw is not None else adata.X
            var_df = adata.raw.var if adata.raw is not None else adata.var
            for col_c in ("feature_name", "gene_symbols", "gene_name"):
                if col_c in var_df.columns:
                    g_syms = [str(x).strip().upper() for x in var_df[col_c]]
                    break
            else:
                g_syms = [str(x).strip().upper() for x in var_df.index]

            coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
            kd = sp_spatial.cKDTree(coords_all)
            _, idx_keep = kd.query(coords_keep, k=1)
            X_sub = X_mat[idx_keep]
            X_keep = X_sub.toarray().astype(np.float32) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float32)
            X_keep = np.maximum(np.nan_to_num(X_keep, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            nz = X_keep[:min(80, len(X_keep))]
            nz_v = nz[nz > 0]
            if len(nz_v) > 0 and float(np.max(nz_v)) < 25.0 and float(np.mean(np.abs(nz_v - np.round(nz_v)) < 1e-3)) < 0.15:
                X_keep = np.expm1(X_keep).astype(np.float32)

            log2_cpm1, rna_q, _, pmask, _ = adapter.linear_to_cpm_rna_q_and_z(X_keep, g_syms, dup_agg="sum")
            sg = grp_s.create_group(cid)
            sg.attrs["cohort_id"] = cid
            sg.attrs["cancer_type"] = ctype
            sg.attrs["assigned_gid"] = int(gid_v)
            sg.attrs["pitch"] = pitch
            sg.attrs["n_spots"] = int(len(X_keep))
            sg.create_dataset("coords", data=coords_keep.astype(np.float32))
            sg.create_dataset("rna_q", data=rna_q, compression="gzip", compression_opts=1)
            sg.create_dataset("keep_log2cpm", data=log2_cpm1[:, keep_vocab_idx].astype(np.float32), compression="gzip", compression_opts=1)
            sg.create_dataset("present_vocab_mask", data=pmask, dtype=bool)
            kept_ids.append(cid)
            print(f"[Visium {len(kept_ids)}/16] {cid} ({ctype}): {len(X_keep)} spots in {time.time()-ts:.1f}s", flush=True)

        hf.create_dataset("slide_ids", data=np.asarray(kept_ids, dtype=object), dtype=dt_str)

    print(f"[Saved {len(kept_ids)} Visium Slides] {out_h5} ({out_h5.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return out_h5


def main() -> int:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    adapter = UncenteredRNAAdapter()
    kin_map = build_and_save_locked_62_kinase_map()
    build_all_12_clinical_deconv_cohorts(adapter)
    build_16_visium_slides_inputs(adapter, kin_map)
    print(f"[Step 1 Prep ALL COMPLETE in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
