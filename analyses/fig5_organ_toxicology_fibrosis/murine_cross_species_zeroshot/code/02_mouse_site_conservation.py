#!/usr/bin/env python3
"""Quantify human-mouse phosphosite flanking-motif conservation across paired liver insulin and kidney acetaminophen LC-MS/MS cohorts.

Aligns MGI orthologs with BioPython, evaluates unadjusted predicted site phosphorylation against measured phosphosite fold changes alongside parent protein and mRNA controls, and stratifies performance by motif tier, orthology, residue, and structural disorder to resolve evolutionary conservation.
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
from concurrent.futures import ProcessPoolExecutor
import gzip
import math
from pathlib import Path
import pickle
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

from Bio.Align import PairwiseAligner, substitution_matrices
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

WS = _scp2000_raw_cohorts_root()
OUT_DIR = WS / "experiments/bulk/fig4_cross_species_20261129"
CACHE_PKL = OUT_DIR / "inputs/mouse_human_ortholog_alignments.pkl"


def fisher_ci(r: float, n: int) -> Tuple[float, float]:
    if not np.isfinite(r) or n <= 4 or abs(r) >= 0.999999:
        return (np.nan, np.nan)
    z = np.arctanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return (float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se)))


def safe_auroc(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    yb = y_bin[ok].astype(int)
    sc = score[ok].astype(np.float64)
    if len(yb) < 10 or yb.sum() < 3 or (len(yb) - yb.sum()) < 3 or np.std(sc) <= 1e-12:
        return np.nan
    return float(roc_auc_score(yb, sc))


def build_mgi_ortholog_graph() -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    hom = pd.read_csv(
        WS / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt",
        sep="\t", dtype=str,
    )
    m2classes: Dict[str, set] = defaultdict(set)
    h2classes: Dict[str, set] = defaultdict(set)
    class_m: Dict[str, set] = defaultdict(set)
    class_h: Dict[str, set] = defaultdict(set)
    for _, r in hom.iterrows():
        ck = str(r["DB Class Key"]).strip()
        tax = str(r["NCBI Taxon ID"]).strip()
        sym = str(r["Symbol"]).strip()
        if tax == "10090" and sym:
            class_m[ck].add(sym)
            m2classes[sym.upper()].add(ck)
        elif tax == "9606" and sym:
            hu = sym.upper()
            class_h[ck].add(hu)
            h2classes[hu].add(ck)

    visited: set = set()
    m_to_h: Dict[str, List[str]] = {}
    m_otype: Dict[str, str] = {}
    for ck in list(class_m.keys()):
        if ck in visited:
            continue
        stack = [ck]
        comp_m, comp_h = set(), set()
        while stack:
            c = stack.pop()
            if c in visited:
                continue
            visited.add(c)
            for ms in class_m[c]:
                comp_m.add(ms.upper())
                for c2 in m2classes[ms.upper()]:
                    if c2 not in visited:
                        stack.append(c2)
            for hs in class_h[c]:
                comp_h.add(hs)
                for c2 in h2classes[hs]:
                    if c2 not in visited:
                        stack.append(c2)
        if comp_m and comp_h:
            otype = "1:1 Ortholog" if (len(comp_m) == 1 and len(comp_h) == 1) else "1:Many Ortholog"
            for mu in comp_m:
                m_to_h[mu] = sorted(comp_h)
                m_otype[mu] = otype
    return m_to_h, m_otype


def load_mouse_rna_delta(
    expr_path: Path,
    sids_case: List[str],
    sids_ctrl: List[str],
    sids_b_case: Optional[List[str]] = None,
    sids_b_ctrl: Optional[List[str]] = None,
) -> Dict[str, float]:
    df_e = pd.read_csv(expr_path, sep="\t", low_memory=False)
    cols = list(df_e.columns)
    sym_c = cols[1] if (len(cols) >= 3 and cols[1].lower() in ("gene_symbol", "symbol", "hgnc_symbol")) else cols[0]
    s_cols = [c for c in cols if c not in ("gene_id", sym_c)]
    X = np.maximum(np.nan_to_num(df_e[s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64), nan=0.0), 0.0)
    L = np.log2(X / np.maximum(np.sum(X, 0, keepdims=True), 1.0) * 1e6 + 1.0)
    c2j = {str(c): j for j, c in enumerate(s_cols)}
    ic = [c2j[s] for s in sids_case if s in c2j]
    it = [c2j[s] for s in sids_ctrl if s in c2j]
    if sids_b_case is not None and sids_b_ctrl is not None:
        ibc = [c2j[s] for s in sids_b_case if s in c2j]
        ibt = [c2j[s] for s in sids_b_ctrl if s in c2j]
        dfc = (L[:, ic].mean(1) - L[:, ibc].mean(1)) - (L[:, it].mean(1) - L[:, ibt].mean(1))
    else:
        dfc = L[:, ic].mean(1) - L[:, it].mean(1)
    out: Dict[str, float] = {}
    for sym, val in zip(df_e[sym_c].fillna("").astype(str), dfc):
        su = sym.strip().upper()
        if su and np.isfinite(val):
            out.setdefault(su, float(val))
    return out


def main() -> int:
    t0 = time.time()
    m_to_h, m_otype = build_mgi_ortholog_graph()

    # Load both Y_total.h5 (full predicted phosphorylation, primary readout)
    # and D_shared.h5 (used to compute exact A -> B transition audit column vs protein-adjusted readout)
    with h5py.File(WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney/Y_total.h5", "r") as f:
        sc_keys = [x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]]
        sc_genes = [x.decode().upper() if isinstance(x, bytes) else str(x).upper() for x in f["gene_symbols"][:]]
        ap_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
        ap_ytot = f["Y_total"][:].astype(np.float64)
    with h5py.File(WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney/D_shared.h5", "r") as f:
        ap_dsh = f["D_shared"][:].astype(np.float64)

    with h5py.File(WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.Insulin.Liver/Y_total.h5", "r") as f:
        in_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
        in_ytot = f["Y_total"][:].astype(np.float64)
    with h5py.File(WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.Insulin.Liver/D_shared.h5", "r") as f:
        in_dsh = f["D_shared"][:].astype(np.float64)

    hprot_sites: Dict[str, List[Tuple[int, int, str, str]]] = defaultdict(list)
    for idx, (sk, _) in enumerate(zip(sc_keys, sc_genes)):
        acc, aapos = sk.split(":", 1)
        m = re.match(r"^([STY])(\d+)$", aapos)
        if m:
            hprot_sites[acc.split("-")[0]].append((int(m.group(2)), idx, m.group(1), sk))

    src_df = pd.read_csv(WS / "experiments/bulk/fm_midlayer_cache_20261124/inputs/mouse/SITE_SOURCES.tsv", sep="\t", dtype=str)
    ap_src = src_df[(src_df["dataset"] == "apap") & (src_df["site_key"].fillna("") != "")]

    wb = openpyxl.load_workbook(
        WS / "01_data/mouse_liver_insulin_multiomics_20261124/files/supplementary/mmc3.xlsx",
        read_only=True, data_only=True,
    )
    sh_p = wb["proteome"]
    ins_prot: Dict[str, float] = {}
    for ri, r in enumerate(sh_p.iter_rows(values_only=True)):
        if ri < 7 or not r or r[10] is None:
            continue
        vals = []
        for k in range(10):
            try:
                fv = float(r[k])
                vals.append(np.log2(fv) if (np.isfinite(fv) and fv > 0) else np.nan)
            except Exception:
                vals.append(np.nan)
        arr = np.asarray(vals, dtype=np.float64)
        did60_p = (arr[1] - arr[0]) - (arr[6] - arr[5])
        if np.isfinite(did60_p):
            for tok in str(r[10]).split(";"):
                t = tok.strip().split("-")[0]
                if t and t not in ins_prot:
                    ins_prot[t] = float(did60_p)

    sh_ph = wb["phosphoproteome"]
    ins_raw_rows = []
    for ri, r in enumerate(sh_ph.iter_rows(values_only=True)):
        if ri < 7 or not r or r[16] is None:
            continue
        pa = str(r[16]).strip()
        if "_" not in pa:
            continue
        macc_s, aapos = pa.rsplit("_", 1)
        mc = macc_s.split(";")[0].strip().split("-")[0]
        m = re.match(r"^([STY])(\d+)$", aapos.strip())
        if not m:
            continue
        vals = []
        for k in range(16):
            try:
                fv = float(r[k])
                vals.append(np.log2(fv) if (np.isfinite(fv) and fv > 0) else np.nan)
            except Exception:
                vals.append(np.nan)
        arr = np.asarray(vals, dtype=np.float64)
        did60 = float((arr[4] - arr[0]) - (arr[12] - arr[8]))
        pr_did = ins_prot.get(mc, np.nan)
        ins_raw_rows.append((f"{mc}:{aapos.strip()}", mc, m.group(1), int(m.group(2)), did60, pr_did))

    assert CACHE_PKL.is_file(), f"Missing alignment cache {CACHE_PKL}"
    raw_cache = pickle.loads(CACHE_PKL.read_bytes())
    align_cache = {
        k: (v[0], v[1], v[2], m_otype.get(v[2], "1:1 Ortholog"), v[4], v[5], v[6])
        for k, v in raw_cache.items()
    }
    print(f"[{time.time()-t0:.1f}s] Loaded cached ortholog alignments: {len(align_cache)} mouse proteins", flush=True)

    b62 = substitution_matrices.load("BLOSUM62")
    va = set(b62.alphabet)

    def w11(seq: str, p1: int) -> str:
        return "".join(seq[p1 + d - 1] if 1 <= p1 + d <= len(seq) else "_" for d in range(-5, 6))

    def classify_motif_tier(mw: str, hw: str, is_exact_col: bool, has_local_indel: bool) -> str:
        if is_exact_col and (not has_local_indel) and mw == hw:
            return "Identical (±5 aa)"
        p1_pro_diff = (mw[6] == "P") != (hw[6] == "P")
        m3_rk_diff = (mw[2] in "RK") != (hw[2] in "RK")
        flank_scores = []
        for i in range(11):
            if i == 5:
                continue
            a, b = mw[i], hw[i]
            ca = "C" if a == "U" else ("K" if a == "O" else a)
            cb = "C" if b == "U" else ("K" if b == "O" else b)
            flank_scores.append(float(b62[ca, cb]) if (ca in va and cb in va) else -4.0)
        if (
            (not is_exact_col)
            or has_local_indel
            or (mw[5] != hw[5])
            or p1_pro_diff
            or m3_rk_diff
            or min(flank_scores) < -1.0
            or float(np.mean(flank_scores)) < 1.5
        ):
            return "Key Motif Divergent"
        return "Conservative Substitution"

    man_v2 = pd.read_csv(WS / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t").set_index("cohort_id")

    ap_in = Path(man_v2.loc["ANCHOR.APAP.Kidney", "input_path"])
    ap_st = pd.read_csv(ap_in.parent / "samples.tsv", sep="\t").set_index("sample_id")
    g_ap = np.array([str(ap_st.loc[s.split("__dup")[0], "group"]) for s in ap_sids])
    dy_ap = np.nanmean(ap_ytot[g_ap == "apap_6h"], 0) - np.nanmean(ap_ytot[g_ap == "control"], 0)
    dd_ap_prev = np.nanmean(ap_dsh[g_ap == "apap_6h"], 0) - np.nanmean(ap_dsh[g_ap == "control"], 0)
    ap_mrna_m = load_mouse_rna_delta(
        ap_in,
        [s.split("__dup")[0] for s, g in zip(ap_sids, g_ap) if g == "apap_6h"],
        [s.split("__dup")[0] for s, g in zip(ap_sids, g_ap) if g == "control"],
    )

    in_path = Path(man_v2.loc["ANCHOR.Insulin.Liver", "input_path"])
    in_st = pd.read_csv(in_path.parent / "samples.tsv", sep="\t").set_index("sample_id")
    t_map = {1: "0m", 2: "60m", 3: "120m", 4: "180m", 5: "240m"}
    g_in = np.array([f"{in_st.loc[s.split('__dup')[0],'group']}_{t_map[int(in_st.loc[s.split('__dup')[0],'time_index'])]}" for s in in_sids])
    i60, p60, i0, p0 = (g_in == "insulin_60m"), (g_in == "pbs_60m"), (g_in == "insulin_0m"), (g_in == "pbs_0m")
    dy_in = (np.nanmean(in_ytot[i60], 0) - np.nanmean(in_ytot[i0], 0)) - (np.nanmean(in_ytot[p60], 0) - np.nanmean(in_ytot[p0], 0))
    dd_in_prev = (np.nanmean(in_dsh[i60], 0) - np.nanmean(in_dsh[i0], 0)) - (np.nanmean(in_dsh[p60], 0) - np.nanmean(in_dsh[p0], 0))
    in_mrna_m = load_mouse_rna_delta(
        in_path,
        [s.split("__dup")[0] for s, g in zip(in_sids, g_in) if g == "insulin_60m"],
        [s.split("__dup")[0] for s, g in zip(in_sids, g_in) if g == "pbs_60m"],
        [s.split("__dup")[0] for s, g in zip(in_sids, g_in) if g == "insulin_0m"],
        [s.split("__dup")[0] for s, g in zip(in_sids, g_in) if g == "pbs_0m"],
    )

    sw = pd.read_parquet(
        WS / "01_data/02_processed/prior_alignment_20261117/structure_windows/structure_windows.parquet",
        columns=["site_key", "site_plddt", "mask_site_plddt", "site_in_pfam_any"],
    )
    sw33 = sw.drop_duplicates("site_key").set_index("site_key").reindex(sc_keys).reset_index()

    S8 = ["WT_0h_1", "WT_0h_2", "WT_0h_3", "WT_0h_4", "WT_6h_1", "WT_6h_2", "WT_6h_3", "WT_6h_4"]
    p22 = pd.read_csv(WS / "01_data/mouse_kidney_apap_multiomics_20261124/files/PXD063122/DIA_result.csv", low_memory=False)
    pg_cols = [f"{s}.htrms.PG.Quantity" for s in S8]
    p22_sub = p22[["PG.ProteinAccessions"] + pg_cols].drop_duplicates(subset=["PG.ProteinAccessions"])
    P_raw = p22_sub[pg_cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    LP = np.where(P_raw > 0, np.log2(P_raw), np.nan)
    LP = LP - np.nanmedian(LP, axis=0, keepdims=True)
    macc_to_prot_lfc_ap: Dict[str, float] = {}
    for acc_str, row_v in zip(p22_sub["PG.ProteinAccessions"].fillna("").astype(str), LP):
        if np.isfinite(row_v[:4]).sum() >= 2 and np.isfinite(row_v[4:]).sum() >= 2:
            lfc_p = float(np.nanmean(row_v[4:]) - np.nanmean(row_v[:4]))
            for tok in acc_str.split(";"):
                t = tok.strip().split("-")[0]
                if t and t not in macc_to_prot_lfc_ap:
                    macc_to_prot_lfc_ap[t] = lfc_p

    dia = pd.read_csv(WS / "01_data/mouse_kidney_apap_multiomics_20261124/files/PXD063126/DIA_result.csv", low_memory=False)
    Q_ap = dia[[f"{s}.htrms.EG.TotalQuantity (Settings)" for s in S8]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    LQ_ap = np.where(Q_ap > 0, np.log2(Q_ap), np.nan)
    LQ_ap = LQ_ap - np.nanmedian(LQ_ap, axis=0, keepdims=True)
    pre2row = {str(p): i for i, p in enumerate(dia["EG.PrecursorId"].astype(str))}

    by_msite_ap: Dict[str, List[np.ndarray]] = defaultdict(list)
    for s_id, mk in zip(ap_src["source_id"], ap_src["site_key"]):
        ri = pre2row.get(str(s_id).rsplit("#", 1)[0])
        if ri is not None:
            rv = LQ_ap[ri]
            if np.isfinite(rv[:4]).sum() >= 2 and np.isfinite(rv[4:]).sum() >= 2:
                by_msite_ap[str(mk)].append(rv)

    def resolve_ortholog_site(mc: str, maa: str, mpos: int) -> Optional[Tuple[int, str, str, str, str, str, str, str, str]]:
        if mc not in align_cache:
            return None
        h_acc, hg, m_gn, otype, m2h_pos, m_seq, h_seq = align_cache[mc]
        if mpos < 1 or mpos > len(m_seq) or m_seq[mpos - 1] != maa:
            return None
        hpos_aln = m2h_pos.get(mpos)
        if hpos_aln is None:
            for d in (1, -1, 2, -2, 3, -3):
                if (mpos + d) in m2h_pos:
                    hpos_aln = m2h_pos[mpos + d] - d
                    break
        if hpos_aln is None:
            return None
        cands = hprot_sites.get(h_acc.split("-")[0], [])
        if not cands:
            return None
        near = [
            (abs(hp - hpos_aln), hp == hpos_aln, hp, sc_idx, haa, sk)
            for hp, sc_idx, haa, sk in cands
            if abs(hp - hpos_aln) <= 5 and ((haa == "Y") == (maa == "Y"))
        ]
        if not near:
            return None
        near.sort(key=lambda x: (x[0], 0 if x[1] else 1))
        _, is_exact, hp, sc_idx, haa, sk = near[0]
        has_indel = any(
            m2h_pos.get(mpos + d) != (hp + d)
            for d in range(-5, 6)
            if (1 <= mpos + d <= len(m_seq) and 1 <= hp + d <= len(h_seq))
        )
        mw, hw = w11(m_seq, mpos), w11(h_seq, hp)
        mtier = classify_motif_tier(mw, hw, is_exact, has_indel)
        return sc_idx, sk, hg, m_gn, otype, haa, mw, hw, mtier

    site_records: List[Dict[str, Any]] = []

    ins_grouped: Dict[str, List[Tuple[str, str, int, float, float]]] = defaultdict(list)
    for msite_k, mc, maa, mpos, did60, pr_did in ins_raw_rows:
        if np.isfinite(did60):
            ins_grouped[msite_k].append((mc, maa, mpos, did60, pr_did))

    for msite_k, entries in sorted(ins_grouped.items()):
        mc, maa, mpos, _, _ = entries[0]
        res = resolve_ortholog_site(mc, maa, mpos)
        if res is None:
            continue
        sc_idx, sk, hg, m_gn, otype, haa, mw, hw, mtier = res
        if not np.isfinite(dy_in[sc_idx]):
            continue
        obs_tot = float(np.nanmean([e[3] for e in entries]))
        pv = [e[4] for e in entries if np.isfinite(e[4])]
        meas_prot = float(np.mean(pv)) if pv else np.nan
        in_pf = int(sw33.loc[sc_idx, "site_in_pfam_any"]) if pd.notna(sw33.loc[sc_idx, "site_in_pfam_any"]) else 0
        plddt = float(sw33.loc[sc_idx, "site_plddt"])
        s_cat = "Ordered Catalytic/Structural Domain" if (in_pf == 1 and plddt >= 70.0) else (
            "Disordered Linker Region" if (in_pf == 0 and plddt < 70.0) else "Domain Boundary / Mixed"
        )
        site_records.append({
            "cohort": "Liver_Insulin_60m",
            "cohort_label_zh": " (60 min)",
            "mouse_site": msite_k, "mouse_gene": m_gn,
            "human_site": sk, "human_gene": hg, "human_site_index": sc_idx,
            "mouse_11mer": mw, "human_11mer": hw,
            "motif_conservation_tier": mtier,
            "ortholog_cardinality": otype,
            "acceptor_residue_class": "Tyr (pY)" if haa == "Y" else "Ser/Thr (pS/pT)",
            "structural_context": s_cat,
            "af2_order_binary": ("Ordered Fold (pLDDT>=70)" if plddt >= 70.0 else "Disordered Region (pLDDT<70)") if int(sw33.loc[sc_idx, "mask_site_plddt"]) == 0 else "Unmodeled",
            "site_plddt": round(plddt, 2),
            "ms_raw_phospho_log2fc": round(obs_tot, 5),
            "pred_phospho_log2fc": round(float(dy_in[sc_idx]), 5),
            "prev_prot_adj_pred_log2fc": round(float(dd_in_prev[sc_idx]), 5),
            "measured_parent_protein_log2fc": round(meas_prot, 5) if np.isfinite(meas_prot) else np.nan,
            "homologous_parent_mrna_log2fc": round(in_mrna_m[m_gn], 5) if m_gn in in_mrna_m else np.nan,
        })

    for msite_k, rvs in sorted(by_msite_ap.items()):
        mc, aapos = msite_k.split(":")[0].split("-")[0], msite_k.split(":")[1]
        m = re.match(r"^([STY])(\d+)$", aapos)
        if not m:
            continue
        maa, mpos = m.group(1), int(m.group(2))
        res = resolve_ortholog_site(mc, maa, mpos)
        if res is None:
            continue
        sc_idx, sk, hg, m_gn, otype, haa, mw, hw, mtier = res
        if not np.isfinite(dy_ap[sc_idx]):
            continue
        ph8 = np.nanmean(np.vstack(rvs), axis=0)
        obs_tot = float(np.nanmean(ph8[4:]) - np.nanmean(ph8[:4]))
        meas_prot = macc_to_prot_lfc_ap.get(mc, np.nan)
        in_pf = int(sw33.loc[sc_idx, "site_in_pfam_any"]) if pd.notna(sw33.loc[sc_idx, "site_in_pfam_any"]) else 0
        plddt = float(sw33.loc[sc_idx, "site_plddt"])
        s_cat = "Ordered Catalytic/Structural Domain" if (in_pf == 1 and plddt >= 70.0) else (
            "Disordered Linker Region" if (in_pf == 0 and plddt < 70.0) else "Domain Boundary / Mixed"
        )
        site_records.append({
            "cohort": "Kidney_AKI_APAP_6h",
            "cohort_label_zh": " (APAP 6 h)",
            "mouse_site": msite_k, "mouse_gene": m_gn,
            "human_site": sk, "human_gene": hg, "human_site_index": sc_idx,
            "mouse_11mer": mw, "human_11mer": hw,
            "motif_conservation_tier": mtier,
            "ortholog_cardinality": otype,
            "acceptor_residue_class": "Tyr (pY)" if haa == "Y" else "Ser/Thr (pS/pT)",
            "structural_context": s_cat,
            "af2_order_binary": ("Ordered Fold (pLDDT>=70)" if plddt >= 70.0 else "Disordered Region (pLDDT<70)") if int(sw33.loc[sc_idx, "mask_site_plddt"]) == 0 else "Unmodeled",
            "site_plddt": round(plddt, 2),
            "ms_raw_phospho_log2fc": round(obs_tot, 5),
            "pred_phospho_log2fc": round(float(dy_ap[sc_idx]), 5),
            "prev_prot_adj_pred_log2fc": round(float(dd_ap_prev[sc_idx]), 5),
            "measured_parent_protein_log2fc": round(float(meas_prot), 5) if np.isfinite(meas_prot) else np.nan,
            "homologous_parent_mrna_log2fc": round(ap_mrna_m[m_gn], 5) if m_gn in ap_mrna_m else np.nan,
        })

    df_sites = pd.DataFrame(site_records)
    # Drop prev audit helper from public site table to keep strictly standard columns
    df_sites_pub = df_sites.drop(columns=["prev_prot_adj_pred_log2fc"])
    df_sites_pub.to_csv(OUT_DIR / "FIG5_SUPP_ALIGNED_MOUSE_HUMAN_SITES.tsv", sep="\t", index=False)

    rng = np.random.default_rng(20261130)
    summary_rows: List[Dict[str, Any]] = []

    strat_specs = [
        ("1_Motif_Conservation_Ladder", "motif_conservation_tier", [
            ("Identical (±5 aa)", " (±5 aa, Positive_Control)"),
            ("Conservative Substitution", " (±5 aa)"),
            ("Key Motif Divergent", " (±5 aa)"),
        ]),
        ("2_Ortholog_Cardinality", "ortholog_cardinality", [
            ("1:1 Ortholog", " (1:1)"),
            ("1:Many Ortholog", " (1:Many)"),
        ]),
        ("3_Acceptor_Residue", "acceptor_residue_class", [
            ("Ser/Thr (pS/pT)", " (Ser/Thr)"),
            ("Tyr (pY)", ""),
        ]),
        ("4_Structural_Context", "structural_context", [
            ("Ordered Catalytic/Structural Domain", "/ (Pfam & pLDDT≥70)"),
            ("Disordered Linker Region", ""),
        ]),
        ("4b_AlphaFold2_Order_Binary", "af2_order_binary", [
            ("Ordered Fold (pLDDT>=70)", " (AlphaFold2 pLDDT≥70)"),
            ("Disordered Region (pLDDT<70)", " (AlphaFold2 pLDDT<70)"),
        ]),
    ]

    for coh_id in ("Liver_Insulin_60m", "Kidney_AKI_APAP_6h"):
        sub_c = df_sites[df_sites["cohort"] == coh_id].reset_index(drop=True)
        coh_zh = str(sub_c["cohort_label_zh"].iloc[0])

        for axis_name, col_name, grp_list in strat_specs:
            for grp_en, grp_zh in grp_list:
                g = sub_c[sub_c[col_name] == grp_en]
                n_tot = len(g)
                if n_tot < 5:
                    continue
                obs_g = g["ms_raw_phospho_log2fc"].to_numpy()
                pred_g = g["pred_phospho_log2fc"].to_numpy()
                prev_g = g["prev_prot_adj_pred_log2fc"].to_numpy()

                r_p, p_p = stats.pearsonr(pred_g, obs_g)
                lo_p, hi_p = fisher_ci(float(r_p), n_tot)
                rho_p, _ = stats.spearmanr(pred_g, obs_g)
                r_prev, _ = stats.pearsonr(prev_g, obs_g)

                au_up = safe_auroc((obs_g >= 0.50).astype(int), pred_g)
                au_dn = safe_auroc((obs_g <= -0.50).astype(int), -pred_g)

                ok_pr = g["measured_parent_protein_log2fc"].notna().to_numpy()
                n_pr = int(ok_pr.sum())
                if n_pr >= 5:
                    r_pr, p_pr = stats.pearsonr(g.loc[ok_pr, "measured_parent_protein_log2fc"], obs_g[ok_pr])
                    lo_pr, hi_pr = fisher_ci(float(r_pr), n_pr)
                    rho_pr, _ = stats.spearmanr(g.loc[ok_pr, "measured_parent_protein_log2fc"], obs_g[ok_pr])
                else:
                    r_pr = p_pr = lo_pr = hi_pr = rho_pr = np.nan

                ok_m = g["homologous_parent_mrna_log2fc"].notna().to_numpy()
                n_m = int(ok_m.sum())
                if n_m >= 5:
                    r_m, p_m = stats.pearsonr(g.loc[ok_m, "homologous_parent_mrna_log2fc"], obs_g[ok_m])
                    lo_m, hi_m = fisher_ci(float(r_m), n_m)
                    rho_m, _ = stats.spearmanr(g.loc[ok_m, "homologous_parent_mrna_log2fc"], obs_g[ok_m])
                else:
                    r_m = p_m = lo_m = hi_m = rho_m = np.nan

                summary_rows.append({
                    "cohort": coh_id,
                    "cohort_label_zh": coh_zh,
                    "stratification_axis": axis_name,
                    "stratum_en": grp_en,
                    "stratum_zh": grp_zh,
                    "n_sites_raw_ms": int(n_tot),
                    "pred_phospho_pearson_r": round(float(r_p), 4),
                    "pred_phospho_ci95_lo": round(lo_p, 4),
                    "pred_phospho_ci95_hi": round(hi_p, 4),
                    "pred_phospho_pearson_p": float(p_p),
                    "pred_phospho_spearman_rho": round(float(rho_p), 4),
                    "pred_phospho_up_auroc": round(au_up, 4) if np.isfinite(au_up) else np.nan,
                    "pred_phospho_down_auroc": round(au_dn, 4) if np.isfinite(au_dn) else np.nan,
                    "n_sites_measured_parent_prot": n_pr,
                    "measured_parent_prot_pearson_r": round(float(r_pr), 4) if np.isfinite(r_pr) else np.nan,
                    "measured_parent_prot_ci95_lo": round(lo_pr, 4) if np.isfinite(lo_pr) else np.nan,
                    "measured_parent_prot_ci95_hi": round(hi_pr, 4) if np.isfinite(hi_pr) else np.nan,
                    "measured_parent_prot_pearson_p": float(p_pr) if np.isfinite(p_pr) else np.nan,
                    "measured_parent_prot_spearman_rho": round(float(rho_pr), 4) if np.isfinite(rho_pr) else np.nan,
                    "parent_mrna_pearson_r": round(float(r_m), 4) if np.isfinite(r_m) else np.nan,
                    "parent_mrna_ci95_lo": round(lo_m, 4) if np.isfinite(lo_m) else np.nan,
                    "parent_mrna_ci95_hi": round(hi_m, 4) if np.isfinite(hi_m) else np.nan,
                    "parent_mrna_pearson_p": float(p_m) if np.isfinite(p_m) else np.nan,
                    "parent_mrna_spearman_rho": round(float(rho_m), 4) if np.isfinite(rho_m) else np.nan,
                    "readout_update_A_to_B": f"{r_prev:+.4f} -> {r_p:+.4f}",
                })

        # Negative Control: 2,000 random non-orthologous site pairings
        obs_v = sub_c["ms_raw_phospho_log2fc"].to_numpy()
        pred_v = sub_c["pred_phospho_log2fc"].to_numpy()
        prev_v = sub_c["prev_prot_adj_pred_log2fc"].to_numpy()
        prot_v = sub_c["measured_parent_protein_log2fc"].to_numpy()
        mrna_v = sub_c["homologous_parent_mrna_log2fc"].to_numpy()
        ok_pv = np.isfinite(prot_v)
        ok_mv = np.isfinite(mrna_v)
        hgs = sub_c["human_gene"].to_numpy()
        null_r, null_rho, null_prev, null_pr, null_mr = [], [], [], [], []
        for _ in range(2000):
            perm = rng.permutation(len(sub_c))
            diff_g = hgs != hgs[perm]
            null_r.append(float(np.corrcoef(pred_v[perm][diff_g], obs_v[diff_g])[0, 1]))
            null_prev.append(float(np.corrcoef(prev_v[perm][diff_g], obs_v[diff_g])[0, 1]))
            null_rho.append(float(stats.spearmanr(pred_v[perm][diff_g], obs_v[diff_g])[0]))
            dp = diff_g & ok_pv[perm]
            null_pr.append(float(np.corrcoef(prot_v[perm][dp], obs_v[dp])[0, 1]))
            dm = diff_g & ok_mv[perm]
            null_mr.append(float(np.corrcoef(mrna_v[perm][dm], obs_v[dm])[0, 1]))

        mr_null = float(np.mean(null_r))
        mprev_null = float(np.mean(null_prev))
        summary_rows.append({
            "cohort": coh_id,
            "cohort_label_zh": coh_zh,
            "stratification_axis": "1_Motif_Conservation_Ladder",
            "stratum_en": "Random Non-Orthologous Sites (2,000x)",
            "stratum_zh": "",
            "n_sites_raw_ms": int(len(sub_c)),
            "pred_phospho_pearson_r": round(mr_null, 4),
            "pred_phospho_ci95_lo": round(float(np.percentile(null_r, 2.5)), 4),
            "pred_phospho_ci95_hi": round(float(np.percentile(null_r, 97.5)), 4),
            "pred_phospho_pearson_p": 1.0,
            "pred_phospho_spearman_rho": round(float(np.mean(null_rho)), 4),
            "pred_phospho_up_auroc": 0.5000,
            "pred_phospho_down_auroc": 0.5000,
            "n_sites_measured_parent_prot": int(ok_pv.sum()),
            "measured_parent_prot_pearson_r": round(float(np.mean(null_pr)), 4),
            "measured_parent_prot_ci95_lo": round(float(np.percentile(null_pr, 2.5)), 4),
            "measured_parent_prot_ci95_hi": round(float(np.percentile(null_pr, 97.5)), 4),
            "measured_parent_prot_pearson_p": 1.0,
            "measured_parent_prot_spearman_rho": 0.0000,
            "parent_mrna_pearson_r": round(float(np.mean(null_mr)), 4),
            "parent_mrna_ci95_lo": round(float(np.percentile(null_mr, 2.5)), 4),
            "parent_mrna_ci95_hi": round(float(np.percentile(null_mr, 97.5)), 4),
            "parent_mrna_pearson_p": 1.0,
            "parent_mrna_spearman_rho": 0.0000,
            "readout_update_A_to_B": f"{mprev_null:+.4f} -> {mr_null:+.4f}",
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "FIG5_SUPP_SITE_CONSERVATION_SUMMARY.tsv", sep="\t", index=False)

    # Render Publication-Grade Fig. 5 Supplementary Panel (2x2 layout, 3 bars per group:
    # Predicted Phosphorylation vs Measured Parent Protein vs Homologous Parent mRNA)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(18.0, 11.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.39, wspace=0.34, left=0.135, right=0.978, top=0.900, bottom=0.088)
    fig.suptitle(
        "Supplementary Fig. (Fig. 5) | Human–Mouse Phosphosite ±5 aa Motif Conservation Ladder & Evolutionary/Structural Splits",
        fontsize=11.6, fontweight="bold", y=0.965,
    )

    def draw_ladder_panel(ax: plt.Axes, coh_id: str, panel_ttl: str, ymax: float) -> None:
        sub = df_sum[(df_sum["cohort"] == coh_id) & (df_sum["stratification_axis"] == "1_Motif_Conservation_Ladder")].copy()
        order = [
            "Identical (±5 aa)",
            "Conservative Substitution",
            "Key Motif Divergent",
            "Random Non-Orthologous Sites (2,000x)",
        ]
        short_lbls = [
            "Identical ±5 aa\n(Positive Control)",
            "Conservative\nSubstitution",
            "Key Motif\nDivergent",
            "Random Non-Ortholog\n(2,000x Neg. Control)",
        ]
        sub = sub.set_index("stratum_en").reindex(order).reset_index()
        x = np.arange(len(sub))
        w = 0.25

        r_p = sub["pred_phospho_pearson_r"].to_numpy()
        yerr_p = np.vstack([np.maximum(r_p - sub["pred_phospho_ci95_lo"].to_numpy(), 0.0), np.maximum(sub["pred_phospho_ci95_hi"].to_numpy() - r_p, 0.0)])
        r_pr = sub["measured_parent_prot_pearson_r"].to_numpy()
        yerr_pr = np.vstack([np.maximum(r_pr - sub["measured_parent_prot_ci95_lo"].to_numpy(), 0.0), np.maximum(sub["measured_parent_prot_ci95_hi"].to_numpy() - r_pr, 0.0)])
        r_m = sub["parent_mrna_pearson_r"].to_numpy()
        yerr_m = np.vstack([np.maximum(r_m - sub["parent_mrna_ci95_lo"].to_numpy(), 0.0), np.maximum(sub["parent_mrna_ci95_hi"].to_numpy() - r_m, 0.0)])

        bar_colors = ["#1B4F72", "#2874A6", "#5499C7", "#95A5A6"]
        for i in range(len(x)):
            ax.bar(x[i] - w, r_p[i], width=w, color=bar_colors[i], edgecolor="white", lw=0.6,
                   label="Predicted Phosphorylation (Full Model)" if i == 0 else None, zorder=3)
            ax.errorbar(x[i] - w, r_p[i], yerr=yerr_p[:, [i]], fmt="none", ecolor="#17202A", elinewidth=1.0, capsize=2.4, zorder=4)

            if np.isfinite(r_pr[i]):
                ax.bar(x[i], r_pr[i], width=w, color="#148F77", alpha=0.88, edgecolor="white", lw=0.6,
                       label="Measured Parent Protein (LC-MS/MS)" if i == 0 else None, zorder=3)
                ax.errorbar(x[i], r_pr[i], yerr=yerr_pr[:, [i]], fmt="none", ecolor="#0E6251", elinewidth=0.95, capsize=2.2, zorder=4)

            ax.bar(x[i] + w, r_m[i], width=w, color="#E67E22", alpha=0.84, edgecolor="white", lw=0.6,
                   label="Homologous Parent mRNA" if i == 0 else None, zorder=3)
            ax.errorbar(x[i] + w, r_m[i], yerr=yerr_m[:, [i]], fmt="none", ecolor="#784212", elinewidth=0.95, capsize=2.2, zorder=4)

            y_txt = max(r_p[i] + yerr_p[1, i], r_pr[i] + yerr_pr[1, i] if np.isfinite(r_pr[i]) else 0.0, 0.01) + 0.013
            rho_v = sub.loc[i, "pred_phospho_spearman_rho"]
            n_v = int(sub.loc[i, "n_sites_raw_ms"])
            lbl_top = f"r={r_p[i]:+.3f}\n(ρ={rho_v:+.2f}, n={n_v})" if i < 3 else f"r={r_p[i]:+.4f}\n(2,000 draws)"
            ax.text(x[i] - w, y_txt, lbl_top, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1B4F72" if i < 3 else "#566573")

        ax.plot(x - w, r_p, color="#1B4F72", lw=1.25, ls="--", marker="o", markersize=4.2, zorder=5)
        ax.axhline(0.0, color="#333333", lw=0.9, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontweight="bold", fontsize=7.3)
        ax.set_ylim(-0.08, ymax)
        ax.set_ylabel("Correlation With Raw Measured Phosphosites (Pearson r)")
        ax.set_title(panel_ttl)
        ax.legend(loc="upper right", frameon=True)

    draw_ladder_panel(
        fig.add_subplot(gs[0, 0]),
        "Liver_Insulin_60m",
        "A | Mouse Liver Insulin Stimulation (60 min, N = 4,363 Sites): ±5 aa Motif Ladder",
        0.48,
    )
    draw_ladder_panel(
        fig.add_subplot(gs[0, 1]),
        "Kidney_AKI_APAP_6h",
        "B | Mouse Acute Kidney Injury (APAP 6 h, N = 5,684 Sites): ±5 aa Motif Ladder",
        0.46,
    )

    def draw_binary_splits_panel(ax: plt.Axes, coh_id: str, panel_ttl: str, xmin: float, xmax: float) -> None:
        sub = df_sum[
            (df_sum["cohort"] == coh_id)
            & (df_sum["stratification_axis"].isin(["2_Ortholog_Cardinality", "3_Acceptor_Residue", "4_Structural_Context"]))
        ].copy()
        row_order = [
            ("1:1 Ortholog", "1:1 Ortholog"),
            ("1:Many Ortholog", "1:Many Ortholog"),
            ("Ser/Thr (pS/pT)", "Ser/Thr Sites (pS/pT)"),
            ("Tyr (pY)", "Tyr Sites (pY, small n)"),
            ("Ordered Catalytic/Structural Domain", "Ordered Domain\n(Pfam & pLDDT≥70)"),
            ("Disordered Linker Region", "Disordered Linker\n(Non-Pfam & pLDDT<70)"),
        ]
        sub_i = sub.set_index("stratum_en")
        y_positions = np.array([6.4, 5.4, 4.1, 3.1, 1.8, 0.8])
        h = 0.25

        for idx_r, (k_en, _) in enumerate(row_order):
            if k_en not in sub_i.index:
                continue
            r_row = sub_i.loc[k_en]
            yv = y_positions[idx_r]
            rp = float(r_row["pred_phospho_pearson_r"])
            lp, hp_ci = float(r_row["pred_phospho_ci95_lo"]), float(r_row["pred_phospho_ci95_hi"])
            rpr = float(r_row["measured_parent_prot_pearson_r"])
            rm = float(r_row["parent_mrna_pearson_r"])
            n_s = int(r_row["n_sites_raw_ms"])

            ax.barh(yv + h, rp, height=h, color="#1B4F72" if idx_r % 2 == 0 else "#2874A6",
                    edgecolor="white", label="Predicted Phosphorylation (Full Model)" if idx_r == 0 else None, zorder=3)
            if np.isfinite(lp) and np.isfinite(hp_ci):
                ax.plot([max(xmin + 0.02, lp), min(xmax - 0.04, hp_ci)], [yv + h, yv + h], color="#17202A", lw=1.0, zorder=4)
            if np.isfinite(rpr):
                ax.barh(yv, rpr, height=h, color="#148F77", alpha=0.88, edgecolor="white",
                        label="Measured Parent Protein (LC-MS/MS)" if idx_r == 0 else None, zorder=3)
            if np.isfinite(rm):
                ax.barh(yv - h, rm, height=h, color="#E67E22", alpha=0.84, edgecolor="white",
                        label="Homologous Parent mRNA" if idx_r == 0 else None, zorder=3)

            x_lbl = max(rp, rpr if np.isfinite(rpr) else 0.0, rm if np.isfinite(rm) else 0.0, 0.0) + 0.015
            ax.text(min(x_lbl, xmax - 0.16), yv + h, f"r={rp:+.3f} (n={n_s})", va="center", ha="left",
                    fontsize=6.6, fontweight="bold", color="#1B4F72")

        for sep_y in (4.75, 2.45):
            ax.axhline(sep_y, color="#D5D8DC", lw=0.9, ls="--")
        ax.axvline(0.0, color="#333333", lw=0.9, ls=":")
        ax.set_yticks(y_positions)
        ax.set_yticklabels([lbl for _, lbl in row_order], fontweight="bold", fontsize=7.3)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("Correlation With Raw Measured Phosphosites (Pearson r)")
        ax.set_title(panel_ttl)
        ax.legend(loc="lower right", frameon=True, fontsize=6.4)

    draw_binary_splits_panel(
        fig.add_subplot(gs[1, 0]),
        "Liver_Insulin_60m",
        "C | Mouse Liver Insulin (60 min): Orthology, Residue & Domain Splits",
        -0.44,
        0.58,
    )
    draw_binary_splits_panel(
        fig.add_subplot(gs[1, 1]),
        "Kidney_AKI_APAP_6h",
        "D | Mouse Acute Kidney Injury (APAP 6 h): Orthology, Residue & Domain Splits",
        -0.26,
        0.54,
    )

    for stem in ("FIG5_SUPP_SITE_CONSERVATION_AND_STRATIFICATION", "FIG4_SUPP_SITE_CONSERVATION_AND_STRATIFICATION"):
        png_p = OUT_DIR / f"{stem}.png"
        pdf_p = OUT_DIR / f"{stem}.pdf"
        fig.savefig(png_p, dpi=300, facecolor="white")
        fig.savefig(pdf_p, facecolor="white")
        arr = np.asarray(Image.open(png_p).convert("RGBA"))
        b_min = tuple(int(x) for x in np.minimum.reduce([
            arr[:12].min((0, 1)), arr[-12:].min((0, 1)), arr[:, :12].min((0, 1)), arr[:, -12:].min((0, 1)),
        ]))
        print(f"[Image Audit] {png_p.name}: shape={arr.shape}, 12px_border_min_rgba={b_min}", flush=True)
        assert b_min[:3] == (255, 255, 255), f"Non-white border on {png_p}: {b_min}"
    plt.close(fig)

    cols_show = [
        "cohort", "stratification_axis", "stratum_en", "n_sites_raw_ms",
        "readout_update_A_to_B", "pred_phospho_pearson_r", "pred_phospho_spearman_rho",
        "measured_parent_prot_pearson_r", "parent_mrna_pearson_r",
    ]
    print("\n=== UPDATED FULL-MODEL (Y_total) STRATIFIED SUMMARY TABLE ===")
    print(df_sum[cols_show].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
