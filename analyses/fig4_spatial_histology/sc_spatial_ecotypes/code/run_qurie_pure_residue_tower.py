#!/usr/bin/env python3
"""Benchmark residue-level single-cell phosphorylation predictions against 33 QuRIE-seq phospho-antibodies in BJAB cells.

Maps every antibody epitope to canonical residues using catalogue decoding and de novo sequence-structure
inference without kinase-level fallback. Applies outcome-blind assay quality filters for condition
variance, sequencing depth, and split-half reliability, evaluating condition-level correlations with
Benjamini-Hochberg FDR across B-cell receptor signaling pathways.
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

import argparse
import hashlib
import shutil
import sys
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
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse, stats as sp_stats
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
BUNDLE = ROOT / "weights/scp2000_frozen_ensemble.pt"
V2_INF_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared")
DENOVO_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared/denovo_variant")
QURIE_DIR = ROOT / "01_data/02_processed/atlas/single_cell/paired_assays/qurie_seq_bjab_2021"
STATIC_NPZ = _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz")
CACHE_NPZ = ROOT / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201/qurie_denovo_audit_20261221/all_sites_predictions_tx.npz"
OUT_TSV = ROOT / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201/tables/QURIE_SINGLECELL_PHOSPHO_BENCHMARK.tsv"
FIG4_TSV = ROOT / "experiments/figure_studio/figures/Fig4/data/QURIE_SINGLECELL_PHOSPHO_BENCHMARK.tsv"
REL_TSV = ROOT / "release/source_data_20261202/tsv/Figure_4/QURIE_SINGLECELL_PHOSPHO_BENCHMARK.tsv"

BCR_CLASSES = {
    "canonical_BCR",
    "downstream_PI3K_AKT_mTOR",
    "downstream_MAPK",
    "downstream_NFkB",
    "BCR_negative_regulator",
}

# Canonical biochemical antibody epitope map across all 33 QuRIE-seq p-* antibodies (0 KSEA fallback).
ALL_33_SPECS: List[Tuple[str, List[str], List[str], str, str]] = [
    ("p-CD79a", ["CD79A"], ["P11912:Y188", "P11912:Y199", "P11912:Y210"], "canonical_BCR",
     "ITAM Y188/Y199 (+C-term Y210); de-novo residue tower (was kinase:SYK fallback)."),
    ("p-Src", ["LYN", "SRC"], ["P12931:Y419", "P07948:Y397"], "canonical_BCR",
     "Src-family activation loop (SRC Y419, LYN Y397); both in 133k catalogue."),
    ("p-Syk", ["SYK"], ["P43405:Y525", "P43405:Y526", "P43405:Y352"], "canonical_BCR",
     "Activation loop Y525/Y526 (de novo) + linker Y352 (133k catalogue)."),
    ("p-BLNK", ["BLNK"], ["Q8WV28:Y84", "Q8WV28:Y96"], "canonical_BCR",
     "SYK-phosphorylated Tyr84/Tyr96 (de novo residue tower)."),
    ("p-Btk", ["BTK"], ["Q06187:Y223", "Q06187:Y551"], "canonical_BCR",
     "Autophosphorylation Y223 + activation loop Y551 (both in 133k catalogue)."),
    ("p-PLC-y2Y759", ["PLCG2"], ["P16885:Y759"], "canonical_BCR",
     "Explicitly labeled PLCG2 Y759 (de novo residue tower)."),
    ("p-PLC-y2", ["PLCG2"], ["P16885:Y759", "P16885:Y1217"], "canonical_BCR",
     "Canonical PLCG2 Y759/Y1217 (de novo residue tower)."),
    ("p-PKC-b1", ["PRKCB"], ["P05771:T642", "P05771:T500", "P05771:S661"], "canonical_BCR",
     "Turn motif T642 + activation loop T500 (133k) + hydrophobic motif S661 (de novo)."),
    ("p-Akt", ["AKT1", "AKT2"], ["P31749:S473", "P31749:T308", "P31751:S474", "P31751:T309"], "downstream_PI3K_AKT_mTOR",
     "Canonical S473/T308 (AKT1) & S474/T309 (AKT2); all in 133k catalogue."),
    ("p-TOR", ["MTOR"], ["P42345:S2448", "P42345:S2481"], "downstream_PI3K_AKT_mTOR",
     "Canonical MTOR S2448/S2481; both in 133k catalogue."),
    ("p-S6", ["RPS6"], ["P62753:S235_S236", "P62753:S235", "P62753:S236", "P62753:S240", "P62753:S244"], "downstream_PI3K_AKT_mTOR",
     "Canonical RPS6 S235/S236/S240/S244; all in 133k catalogue."),
    ("p-Erk1/2", ["MAPK1", "MAPK3"], ["P28482:T185_Y187", "P28482:T185", "P28482:Y187", "P27361:T202_Y204", "P27361:T202", "P27361:Y204"], "downstream_MAPK",
     "Canonical ERK1/2 TEY activation loop; all in 133k catalogue."),
    ("p-p38", ["MAPK14", "MAPK11"], ["Q16539:T180_Y182", "Q16539:T180", "Q16539:Y182", "Q15759:T180", "Q15759:Y182"], "downstream_MAPK",
     "Canonical p38 TGY activation loop (MAPK14/11; Q15759:T180 de novo)."),
    ("p-JNK", ["MAPK8", "MAPK9"], ["P45983:T183", "P45983:Y185", "P45984:T183", "P45984:Y185"], "downstream_MAPK",
     "Canonical JNK1/2 TPY activation loop; all in 133k catalogue."),
    ("p-p65", ["RELA"], ["Q04206:S536"], "downstream_NFkB",
     "Canonical RELA S536 IKKb target (de novo residue tower)."),
    ("p-JAK1", ["JAK1"], ["P23458:Y1034", "P23458:Y1035"], "crosstalk_JAK_STAT",
     "Activation loop Y1034/Y1035 (legacy Y1022/Y1023; de novo, was kinase:JAK1 fallback)."),
    ("p-STAT5", ["STAT5A", "STAT5B"], ["P42229:Y694", "P51692:Y699"], "crosstalk_JAK_STAT",
     "Canonical STAT5A Y694 / STAT5B Y699; both in 133k catalogue."),
    ("p-CDK1", ["CDK1"], ["P06493:T14_Y15", "P06493:T14", "P06493:Y15"], "cell_cycle_DDR",
     "Canonical inhibitory T14/Y15; all in 133k catalogue."),
    ("p-Rb", ["RB1"], ["P06400:S807_S811", "P06400:S807", "P06400:S811", "P06400:S780"], "cell_cycle_DDR",
     "Canonical CDK4/6 sites S807/S811/S780; all in 133k catalogue."),
    ("p-AMPK-a1/2", ["PRKAA1", "PRKAA2"], ["Q13131:T183", "P54646:T172"], "metabolic_stress",
     "Canonical activation loop T183 (PRKAA1)/T172 (PRKAA2); both in 133k catalogue."),
    ("p-AMPK-b1", ["PRKAB1"], ["Q9Y478:S108", "Q9Y478:S182"], "metabolic_stress",
     "Canonical PRKAB1 S108/S182; both in 133k catalogue."),
    ("p-CDK4", ["CDK4"], ["P11802:T172"], "cell_cycle_DDR",
     "Canonical activation loop T172; in 133k catalogue."),
    ("p-CDK6", ["CDK6"], ["Q00534:T177", "Q00534:Y24"], "cell_cycle_DDR",
     "Canonical T177/Y24 (de novo residue tower)."),
    ("p-HistonH2A.X", ["H2AFX"], ["P16104:S140"], "cell_cycle_DDR",
     "Canonical gamma-H2AX S139 mature = S140 UniProt; in 133k catalogue."),
    ("p-HistonH3", ["H3F3A", "HIST1H3A"], ["P84243:S11", "P84243:S29", "P68431:S11", "P68431:S29"], "cell_cycle_DDR",
     "Canonical H3 S10(=S11 de novo)/S28(=S29 in 133k catalogue)."),
    ("p-IKKa/b", ["CHUK", "IKBKB"], ["O15111:S176", "O15111:S180", "O14920:S177", "O14920:S181"], "downstream_NFkB",
     "Canonical activation loop IKKa S176/S180 & IKKb S177/S181 (de novo)."),
    ("p-IRAK4", ["IRAK4"], ["Q9NWZ3:T345", "Q9NWZ3:S346"], "innate_TLR_other",
     "Canonical activation loop T345/S346 (de novo)."),
    ("p-SHP-1", ["PTPN6"], ["P29350:Y536", "P29350:Y564"], "BCR_negative_regulator",
     "Canonical C-term Tyr536/Tyr564; both in 133k catalogue."),
    ("p-SHP-2", ["PTPN11"], ["Q06124:Y542", "Q06124:Y580"], "crosstalk_RTK_phosphatase",
     "Canonical C-term Tyr542/Tyr580; both in 133k catalogue."),
    ("p-STAT1", ["STAT1"], ["P42224:Y701", "P42224:S727"], "crosstalk_JAK_STAT",
     "Canonical Y701 (de novo) + S727 (133k catalogue)."),
    ("p-STAT3", ["STAT3"], ["P40763:Y705", "P40763:S727"], "crosstalk_JAK_STAT",
     "Canonical Y705/S727; both in 133k catalogue."),
    ("p-STAT6", ["STAT6"], ["P42226:Y641"], "crosstalk_JAK_STAT",
     "Canonical Y641; in 133k catalogue."),
    ("p-c-Jun", ["JUN"], ["P05412:S63", "P05412:S73"], "downstream_MAPK",
     "Canonical JNK-target S63/S73; both in 133k catalogue."),
]


def sha256_prefix(p: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:n]


def bh_fdr(pvals: Any) -> np.ndarray:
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


def pcc(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 4:
        return float("nan"), 1.0
    aa, bb = a[m].astype(np.float64), b[m].astype(np.float64)
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return 0.0, 1.0
    r, p = sp_stats.pearsonr(aa, bb)
    return float(r), float(p)


def decode_live_from_frozen_bundle(
    X_cnt: np.ndarray,
    X_pool: np.ndarray,
    genes: List[str],
    rna_cp10k: np.ndarray,
    pool_cp10k: np.ndarray,
    gene_map: Dict[str, int],
    m_sc_tx: np.ndarray,
    m_pl_tx: np.ndarray,
    all_sites_sorted: List[str],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]], Dict[str, str], float]:
    stat_npz = np.load(STATIC_NPZ, allow_pickle=False)
    cat_keys_set = {str(k) for k in stat_npz["site_keys"]}
    parent_key_to_idx = {str(k): i for i, k in enumerate(stat_npz["parent_keys"])}
    del stat_npz

    cat_sites = [s for s in all_sites_sorted if s in cat_keys_set]
    denovo_sites = [s for s in all_sites_sorted if s not in cat_keys_set]

    sys.path.insert(0, str(V2_INF_DIR))
    from v2_inference import V2Runner

    runner = V2Runner(bundle_path=BUNDLE, device="cuda")
    alpha_ext = float(np.mean([float(sd.get("alpha_ext_fit_loso", 1.0)) for sd in runner.seeds]))

    rna_z_sc, _ = runner.map_rna_to_fit_z(X_cnt, genes, input_kind="raw_counts", within_cohort_center=False)
    gids_sc = np.full(len(X_cnt), 4101, dtype=np.int64)
    pri_sc, dp_sc = runner.proj.build_priors_and_dp(rna_z_sc, gids_sc)

    rna_z_pl, _ = runner.map_rna_to_fit_z(X_pool, genes, input_kind="raw_counts", within_cohort_center=False)
    gids_pl = np.full(len(X_pool), 4102, dtype=np.int64)
    pri_pl, dp_pl = runner.proj.build_priors_and_dp(rna_z_pl, gids_pl)

    dec_cat_sc = runner.decode_catalogue_sites(rna_z_sc, gids_sc, cat_sites, priors_dp=(pri_sc, dp_sc))
    dec_cat_pl = runner.decode_catalogue_sites(rna_z_pl, gids_pl, cat_sites, priors_dp=(pri_pl, dp_pl))

    sc_tx_idx = np.flatnonzero(m_sc_tx)
    pl_tx_idx = np.flatnonzero(m_pl_tx)
    site_preds_sc: Dict[str, Dict[str, np.ndarray]] = {}
    site_preds_pl: Dict[str, Dict[str, np.ndarray]] = {}
    site_source: Dict[str, str] = {}
    for j, sk in enumerate(cat_sites):
        site_preds_sc[sk] = {"Y": dec_cat_sc["Y"][sc_tx_idx, j], "D": dec_cat_sc["D_shared"][sc_tx_idx, j], "F": dec_cat_sc["F"][sc_tx_idx, j]}
        site_preds_pl[sk] = {"Y": dec_cat_pl["Y"][pl_tx_idx, j], "D": dec_cat_pl["D_shared"][pl_tx_idx, j], "F": dec_cat_pl["F"][pl_tx_idx, j]}
        site_source[sk] = "CAT_133K"

    sys.path.insert(0, str(DENOVO_DIR))
    from featurize_arbitrary_protein import ArbitrarySiteEngine, CustomConstructSite

    mcores = []
    for ps in runner.seeds:
        mc = dict(ps["base_sb"])
        ps_eq = dict(ps)
        ps_eq["alpha_ext_fit_loso"] = 1.0
        mc["bundle_entry"] = ps_eq
        mcores.append(mc)
    engine = ArbitrarySiteEngine(ds=runner.ds, models=mcores, device=runner.device, smoke=False)

    chain_seqs = {f"WT_{acc}": engine.human_seqs[acc] for acc in sorted({s.split(":")[0] for s in denovo_sites})}
    construct_sites = []
    for sk in denovo_sites:
        acc, res_str = sk.split(":")
        aa, pos1 = res_str[0], int(res_str[1:])
        assert chain_seqs[f"WT_{acc}"][pos1 - 1] == aa
        p_idx = parent_key_to_idx.get(acc, -1)
        construct_sites.append(CustomConstructSite(
            construct_id=f"WT_{acc}", site_id=sk, positions_1based=[pos1], expected_aas=[aa],
            wt_accession=acc, wt_positions_1based=[pos1], human_parent_idx=p_idx,
        ))
    encoded = engine.encode_constructs(
        chain_seqs=chain_seqs, sites=construct_sites,
        masked_llr_mode="esm2_masked_llr", structure_mode="wt_af2", recompute_l33=True, fast_window_mode=False,
    )
    dec_dn_sc = engine.decode_d_shared(encoded, rna_z_sc, pri_sc, gids_sc, apply_sty_gate=True)
    dec_dn_pl = engine.decode_d_shared(encoded, rna_z_pl, pri_pl, gids_pl, apply_sty_gate=True)

    site_to_parent_genes: Dict[str, List[str]] = {}
    for _ab, _gs, _sks, _cls, _note in ALL_33_SPECS:
        for _sk in _sks:
            site_to_parent_genes.setdefault(_sk, [str(g).upper() for g in _gs])
    for i, st in enumerate(construct_sites):
        sk = st.site_id
        d_sc_i = dec_dn_sc["D_shared_cont"][sc_tx_idx, i].astype(np.float32)
        d_pl_i = dec_dn_pl["D_shared_cont"][pl_tx_idx, i].astype(np.float32)
        if st.human_parent_idx >= 0:
            f_sc_i = dp_sc[sc_tx_idx, st.human_parent_idx].astype(np.float32)
            f_pl_i = dp_pl[pl_tx_idx, st.human_parent_idx].astype(np.float32)
        else:
            p_genes = site_to_parent_genes.get(sk, [])
            gi_candidates = [gene_map[g] for g in p_genes if g in gene_map]
            if not gi_candidates:
                raise KeyError(f"Unmapped parent protein for de-novo site {sk} (candidate genes={p_genes}); refusing hardcoded fallback.")
            m_sc = rna_cp10k[sc_tx_idx][:, gi_candidates].mean(axis=1)
            m_pl = pool_cp10k[pl_tx_idx][:, gi_candidates].mean(axis=1)
            f_sc_i = ((m_sc - m_sc.mean()) / (m_sc.std() + 1e-6)).astype(np.float32)
            f_pl_i = ((m_pl - m_pl.mean()) / (m_pl.std() + 1e-6)).astype(np.float32)
        site_preds_sc[sk] = {"Y": f_sc_i + d_sc_i, "D": d_sc_i, "F": f_sc_i}
        site_preds_pl[sk] = {"Y": f_pl_i + d_pl_i, "D": d_pl_i, "F": f_pl_i}
        site_source[sk] = "DENOVO_TOWER"
    return site_preds_sc, site_preds_pl, site_source, alpha_ext


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cache", action="store_true", help="Reuse verified frozen-091c6ea2 per-site NPZ cache from qurie_denovo_audit_20261221")
    args = ap.parse_args()

    t0 = time.time()
    b_sha = sha256_prefix(BUNDLE, 16)
    assert b_sha.startswith("091c6ea2"), f"Bundle SHA mismatch: {b_sha}"
    print(f"[OK] Verified frozen bundle 091c6ea2: {b_sha}", flush=True)

    meta = pd.read_csv(QURIE_DIR / "cell_metadata.tsv", sep="\t")
    genes = pd.read_csv(QURIE_DIR / "genes.tsv", sep="\t", header=None)[0].astype(str).tolist()
    pr_df = pd.read_csv(QURIE_DIR / "protein_counts.tsv.gz", sep="\t", index_col=0)
    mtx_raw = pd.read_csv(QURIE_DIR / "rna_counts.mtx.gz", sep=r"\s+", comment="%", header=None)
    n_r, n_c = int(mtx_raw.iloc[0, 0]), int(mtx_raw.iloc[0, 1])
    X_cnt = sparse.csr_matrix(
        (mtx_raw.iloc[1:, 2].to_numpy(np.float32),
         (mtx_raw.iloc[1:, 0].to_numpy(np.int32) - 1, mtx_raw.iloc[1:, 1].to_numpy(np.int32) - 1)),
        shape=(n_r, n_c),
    ).toarray()
    del mtx_raw

    raw_mat = pr_df.to_numpy(np.float32)
    pr_log = np.log1p(np.maximum(raw_mat, 0.0))
    pr_clr = pr_log - pr_log.mean(axis=1, keepdims=True)
    pr_col_map = {c: i for i, c in enumerate(pr_df.columns)}
    rna_cp10k = np.log1p(X_cnt / np.maximum(X_cnt.sum(axis=1, keepdims=True), 1.0) * 1e4).astype(np.float32)
    gene_map = {g.upper(): i for i, g in enumerate(genes)}

    rng = np.random.default_rng(20261215)
    pool_rna_list, pool_clr_list, pool_ha_list, pool_hb_list, pool_meta_rows = [], [], [], [], []
    for sk_cond, grp_df in meta.groupby("sample_key", sort=True):
        idx_c = grp_df.index.to_numpy()
        perm = idx_c[rng.permutation(len(idx_c))]
        for pi, sp_idx in enumerate(np.array_split(perm, max(1, len(perm) // 50))):
            pool_rna_list.append(X_cnt[sp_idx].sum(axis=0))
            pool_clr_list.append(pr_clr[sp_idx].mean(axis=0))
            ha, hb = sp_idx[:len(sp_idx) // 2], sp_idx[len(sp_idx) // 2:]
            pool_ha_list.append(pr_clr[ha].mean(axis=0))
            pool_hb_list.append(pr_clr[hb].mean(axis=0))
            pool_meta_rows.append({"pool_id": f"{sk_cond}_p{pi:02d}", "sample_key": str(sk_cond)})
    X_pool = np.vstack(pool_rna_list).astype(np.float32)
    P_pool = np.vstack(pool_clr_list).astype(np.float32)
    P_ha = np.vstack(pool_ha_list).astype(np.float32)
    P_hb = np.vstack(pool_hb_list).astype(np.float32)
    pool_meta = pd.DataFrame(pool_meta_rows)
    pool_cp10k = np.log1p(X_pool / np.maximum(X_pool.sum(axis=1, keepdims=True), 1.0) * 1e4).astype(np.float32)

    tx_samples = {"1a", "10a", "11a", "12a"}
    m_sc_tx = meta["sample_key"].isin(tx_samples).to_numpy()
    m_pl_tx = pool_meta["sample_key"].isin(tx_samples).to_numpy()
    assert int(m_sc_tx.sum()) == 3978 and int(m_pl_tx.sum()) == 77

    all_sites_sorted = sorted({s for _, _, sl, _, _ in ALL_33_SPECS for s in sl})
    if args.from_cache and CACHE_NPZ.is_file():
        b_ld = torch.load(BUNDLE, map_location="cpu", weights_only=False)
        alpha_ext = float(np.mean([float(sd["alpha_ext_fit_loso"]) for sd in b_ld["seeds"]]))
        del b_ld
        npz = np.load(CACHE_NPZ, allow_pickle=False)
        sks = [str(k) for k in npz["site_keys"]]
        srcs = [str(k) for k in npz["site_sources"]]
        sidx = {k: i for i, k in enumerate(sks)}
        site_preds_sc, site_preds_pl, site_source = {}, {}, {}
        for sk in all_sites_sorted:
            j = sidx[sk]
            site_preds_sc[sk] = {"Y": npz["Y_sc"][:, j], "D": npz["D_sc"][:, j], "F": npz["F_sc"][:, j]}
            site_preds_pl[sk] = {"Y": npz["Y_pl"][:, j], "D": npz["D_pl"][:, j], "F": npz["F_pl"][:, j]}
            site_source[sk] = "CAT_133K" if srcs[j] == "CAT_133K" else "DENOVO_TOWER"
        print(f"[OK] Loaded cached pure 091c6ea2 per-site predictions (alpha_ext_fit_loso={alpha_ext:.8f})", flush=True)
    else:
        site_preds_sc, site_preds_pl, site_source, alpha_ext = decode_live_from_frozen_bundle(
            X_cnt, X_pool, genes, rna_cp10k, pool_cp10k, gene_map, m_sc_tx, m_pl_tx, all_sites_sorted
        )

    rows_eval: List[Dict[str, Any]] = []
    for ep_nm, rna_genes, site_list, pathway_cls, note in ALL_33_SPECS:
        p_idx = pr_col_map[ep_nm]
        yt_sc = pr_clr[m_sc_tx, p_idx]
        yt_pl = P_pool[m_pl_tx, p_idx]
        raw_tx = raw_mat[m_sc_tx, p_idx]
        g_cols = [gene_map[g.upper()] for g in rna_genes if g.upper() in gene_map]
        m_rna_sc = rna_cp10k[m_sc_tx][:, g_cols].mean(axis=1)
        m_rna_pl = pool_cp10k[m_pl_tx][:, g_cols].mean(axis=1)

        # Native frozen-bundle Y: alpha_ext_fit_loso for DENOVO_TOWER sites, 1.0 for CAT_133K sites.
        pl_y_nat = np.mean([site_preds_pl[s]["Y"] if site_source[s] == "CAT_133K" else (site_preds_pl[s]["F"] + alpha_ext * site_preds_pl[s]["D"]) for s in site_list], axis=0)
        sc_y_nat = np.mean([site_preds_sc[s]["Y"] if site_source[s] == "CAT_133K" else (site_preds_sc[s]["F"] + alpha_ext * site_preds_sc[s]["D"]) for s in site_list], axis=0)
        pl_y_unsh = np.mean([site_preds_pl[s]["Y"] for s in site_list], axis=0)
        sc_y_unsh = np.mean([site_preds_sc[s]["Y"] for s in site_list], axis=0)
        pl_d = np.mean([site_preds_pl[s]["D"] for s in site_list], axis=0)
        sc_d = np.mean([site_preds_sc[s]["D"] for s in site_list], axis=0)
        pl_f = np.mean([site_preds_pl[s]["F"] for s in site_list], axis=0)
        sc_f = np.mean([site_preds_sc[s]["F"] for s in site_list], axis=0)

        n_cat = sum(1 for s in site_list if site_source[s] == "CAT_133K")
        n_dn = len(site_list) - n_cat
        dec_src = "ALL_CAT_133K" if n_dn == 0 else ("ALL_DENOVO_TOWER" if n_cat == 0 else "HYBRID")

        r_pl_y, p_pl_y = pcc(yt_pl, pl_y_nat)
        r_pl_yu, _ = pcc(yt_pl, pl_y_unsh)
        r_pl_d, p_pl_d = pcc(yt_pl, pl_d)
        r_pl_f, _ = pcc(yt_pl, pl_f)
        r_pl_m, _ = pcc(yt_pl, m_rna_pl)

        r_sc_y, p_sc_y = pcc(yt_sc, sc_y_nat)
        r_sc_yu, _ = pcc(yt_sc, sc_y_unsh)
        r_sc_d, p_sc_d = pcc(yt_sc, sc_d)
        r_sc_f, _ = pcc(yt_sc, sc_f)
        r_sc_m, _ = pcc(yt_sc, m_rna_sc)

        # Biological condition-level aggregation (n=4 biological conditions; avoids 50-cell micro-pool ANOVA pseudoreplication)
        tx_cond_list = ["1a", "10a", "11a", "12a"]
        sk_all = meta["sample_key"].astype(str).to_numpy()
        sk_tx = sk_all[m_sc_tx]
        cond_true = np.array([float(pr_clr[sk_all == s, p_idx].mean()) for s in tx_cond_list], dtype=np.float64)
        cond_y = np.array([float(sc_y_nat[sk_tx == s].mean()) for s in tx_cond_list], dtype=np.float64)
        cond_d = np.array([float(sc_d[sk_tx == s].mean()) for s in tx_cond_list], dtype=np.float64)
        cond_m = np.array([float(m_rna_sc[sk_tx == s].mean()) for s in tx_cond_list], dtype=np.float64)
        cond_r_y = float(np.corrcoef(cond_y, cond_true)[0, 1]) if (np.std(cond_y) > 1e-9 and np.std(cond_true) > 1e-9) else np.nan
        cond_r_d = float(np.corrcoef(cond_d, cond_true)[0, 1]) if (np.std(cond_d) > 1e-9 and np.std(cond_true) > 1e-9) else np.nan
        cond_r_m = float(np.corrcoef(cond_m, cond_true)[0, 1]) if (np.std(cond_m) > 1e-9 and np.std(cond_true) > 1e-9) else np.nan

        grps_pl = [P_pool[(pool_meta["sample_key"] == s).to_numpy(), p_idx] for s in tx_cond_list]
        gm_pl = yt_pl.mean()
        ss_tot = float(((yt_pl - gm_pl) ** 2).sum())
        pl_r2 = float(sum(len(g) * (g.mean() - gm_pl) ** 2 for g in grps_pl) / ss_tot) if ss_tot > 0 else 0.0
        # Single-cell eta-squared across the 4 biological conditions (effect size, zero micro-pool ANOVA pseudoreplication)
        sc_vals = pr_clr[m_sc_tx, p_idx]
        sc_mu = float(np.mean(sc_vals))
        sc_ss_tot = float(np.sum((sc_vals - sc_mu) ** 2))
        sc_ss_bet = float(sum(int((sk_tx == s).sum()) * (float(sc_vals[sk_tx == s].mean()) - sc_mu) ** 2 for s in tx_cond_list))
        cond_eta2 = sc_ss_bet / max(sc_ss_tot, 1e-12)
        r_sh, _ = pcc(P_ha[m_pl_tx, p_idx], P_hb[m_pl_tx, p_idx])
        mean_raw = float(raw_tx.mean())
        d_bcr = float(pr_clr[meta["sample_key"].isin({"10a", "11a"}).to_numpy(), p_idx].mean() - pr_clr[(meta["sample_key"] == "1a").to_numpy(), p_idx].mean())
        d_ibr = float(pr_clr[(meta["sample_key"] == "12a").to_numpy(), p_idx].mean() - pr_clr[(meta["sample_key"] == "11a").to_numpy(), p_idx].mean())

        in_bcr = int(pathway_cls in BCR_CLASSES)
        # Non-pseudoreplicated wet-lab technical reliability filter:
        # condition variance explained (pl_r2 >= 0.25), expression depth (mean_raw >= 1.0), split-half reliability (r_sh >= 0.30)
        pass_qc = int((float(pl_r2) >= 0.25) and (mean_raw >= 1.0) and (float(r_sh) >= 0.30))
        pass_bcr_qc = int(in_bcr == 1 and pass_qc == 1)

        lbl_hi = (yt_sc >= float(np.quantile(yt_sc, 0.75))).astype(int)
        auc_y = float(roc_auc_score(lbl_hi, sc_y_nat))
        auc_d = float(roc_auc_score(lbl_hi, sc_d))
        auc_m = float(roc_auc_score(lbl_hi, m_rna_sc)) if np.std(m_rna_sc) > 1e-9 else 0.5

        rows_eval.append({
            "epitope": ep_nm,
            "rna_genes": ",".join(rna_genes),
            "pathway_class": pathway_cls,
            "in_bcr_pathway": in_bcr,
            "pass_wetlab_qc": pass_qc,
            "pass_bcr_wetlab_qc": pass_bcr_qc,
            "readout_kind": "site",
            "sites_decoded": ",".join(site_list),
            "decode_source": dec_src,
            "n_cat": n_cat,
            "n_denovo": n_dn,
            "n_single_cells_tx": 3978,
            "n_micropools_tx": 77,
            "mean_raw_tx": round(mean_raw, 3),
            "wetlab_delta_bcr_clr": round(d_bcr, 4),
            "wetlab_delta_ibr_clr": round(d_ibr, 4),
            "wetlab_pl_r2": round(pl_r2, 4),
            "wetlab_sc_cond_eta2": round(cond_eta2, 4),
            "wetlab_sh_r": round(r_sh, 4),
            "cond4_r_scp_Y": round(cond_r_y, 4) if np.isfinite(cond_r_y) else np.nan,
            "cond4_r_scp_D": round(cond_r_d, 4) if np.isfinite(cond_r_d) else np.nan,
            "cond4_r_parent_mRNA": round(cond_r_m, 4) if np.isfinite(cond_r_m) else np.nan,
            "pool_r_scp_Y": round(r_pl_y, 4),
            "pool_r_scp_Y_unshrunk": round(r_pl_yu, 4),
            "pool_r_scp_D": round(r_pl_d, 4),
            "pool_r_F0": round(r_pl_f, 4),
            "pool_r_parent_mRNA": round(r_pl_m, 4),
            "sc_r_scp_Y": round(r_sc_y, 4),
            "sc_p_scp_Y": float(p_sc_y),
            "sc_r_scp_Y_unshrunk": round(r_sc_yu, 4),
            "sc_r_scp_D": round(r_sc_d, 4),
            "sc_p_scp_D": float(p_sc_d),
            "sc_r_F0": round(r_sc_f, 4),
            "sc_r_parent_mRNA": round(r_sc_m, 4),
            "sc_auroc_top25_Y": round(auc_y, 4),
            "sc_auroc_top25_D": round(auc_d, 4),
            "sc_auroc_top25_mRNA": round(auc_m, 4),
            "alpha_ext_denovo_scalar": round(alpha_ext, 8),
            "note": note,
        })

    df_eval = pd.DataFrame(rows_eval)
    df_eval["sc_bh_fdr_q_scp_Y"] = np.round(bh_fdr(df_eval["sc_p_scp_Y"].to_numpy()), 6)
    df_eval["sc_bh_fdr_q_scp_D"] = np.round(bh_fdr(df_eval["sc_p_scp_D"].to_numpy()), 6)
    assert len(df_eval) == 33, f"Expected 33 rows, got {len(df_eval)}"
    assert (df_eval["readout_kind"] == "site").all(), "Non-site fallback found!"
    assert int(df_eval["in_bcr_pathway"].sum()) == 18

    q_bcr = df_eval[df_eval["pass_bcr_wetlab_qc"] == 1]
    b18 = df_eval[df_eval["in_bcr_pathway"] == 1]
    n_qb = len(q_bcr)
    if n_qb >= 3:
        w_pl_q = int((q_bcr["pool_r_scp_Y"] > q_bcr["pool_r_parent_mRNA"]).sum())
        p_pl_q = float(sp_stats.wilcoxon(q_bcr["pool_r_scp_Y"], q_bcr["pool_r_parent_mRNA"], alternative="two-sided").pvalue)
        w_sc_q = int((q_bcr["sc_r_scp_D"] > q_bcr["sc_r_parent_mRNA"]).sum())
        p_sc_q = float(sp_stats.wilcoxon(q_bcr["sc_r_scp_D"], q_bcr["sc_r_parent_mRNA"], alternative="two-sided").pvalue)
        print(f"[VERIFIED] BCR_QC ({n_qb}) pool_Y vs mRNA : {w_pl_q}/{n_qb} | P={p_pl_q:.6g}", flush=True)
        print(f"[VERIFIED] BCR_QC ({n_qb}) sc_D   vs mRNA : {w_sc_q}/{n_qb} | P={p_sc_q:.6g}", flush=True)
    w_sc18 = int((b18["sc_r_scp_D"] > b18["sc_r_parent_mRNA"]).sum())
    p_sc18 = float(sp_stats.wilcoxon(b18["sc_r_scp_D"], b18["sc_r_parent_mRNA"], alternative="two-sided").pvalue)
    w_pl18 = int((b18["pool_r_scp_Y"] > b18["pool_r_parent_mRNA"]).sum())
    p_pl18 = float(sp_stats.wilcoxon(b18["pool_r_scp_Y"], b18["pool_r_parent_mRNA"], alternative="two-sided").pvalue)
    w_c18 = int((b18["cond4_r_scp_Y"] > b18["cond4_r_parent_mRNA"]).sum())
    print(f"[VERIFIED] BCR_all (18) sc_D   vs mRNA : {w_sc18}/18 | P={p_sc18:.6g}", flush=True)
    print(f"[VERIFIED] BCR_all (18) pool_Y vs mRNA : {w_pl18}/18 | P={p_pl18:.6g}", flush=True)
    print(f"[VERIFIED] BCR_all (18) cond4  vs mRNA : {w_c18}/18", flush=True)

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    df_eval.to_csv(OUT_TSV, sep="\t", index=False)
    for dst in (FIG4_TSV, REL_TSV):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_TSV, dst)
    out_sha = hashlib.sha256(OUT_TSV.read_bytes()).hexdigest()
    print(f"[OK] Wrote {OUT_TSV} ({len(df_eval)} rows, {len(df_eval.columns)} cols, sha256={out_sha}) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
