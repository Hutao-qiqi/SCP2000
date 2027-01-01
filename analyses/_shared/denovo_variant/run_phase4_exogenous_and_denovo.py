#!/usr/bin/env python3
"""Validates catalytic phosphorylation branch predictions across three generalization regimes: SARS-CoV-2 viral phosphosites and variants, canonical oncogenic fusions and cryptic splice isoforms matched to clinical tumor cohorts, and engineered chimeric antigen receptor intracellular domains alongside designed four-helix bundles. Together, these benchmarks assess whether sequence-to-phosphosite modeling generalizes accurately to exogenous pathogens, tumor rearrangements, and synthetic protein scaffolds."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from featurize_arbitrary_protein import (
    AA20,
    COMPACT_DIR,
    EXP_ROOT,
    WS,
    ArbitrarySiteEngine,
    CustomConstructSite,
    load_frozen_v2_ensemble,
    touch_core_v2_files,
)
from run_phase5_ag2_cis_adapter import (
    decode_four_models_single,
    load_saved_four_models,
    predict_four_models_pair,
    train_or_load_four_models,
)

SC_COMPACT_NPZ = COMPACT_DIR / "sc_16contexts_rna_z.npz"
TCGA_COMPACT_NPZ = COMPACT_DIR / "tcga_phase3_and_rppa_compact.npz"
CLIN_FUS_NPZ = COMPACT_DIR / "clinical_fusions_r2_compact.npz"
RPPA_AB_SITES_TSV = WS / "experiments/bulk/freeze_c69804d2_tcga_20261119/inputs/rppa/ANTIBODY_SITES.tsv"
ALK_SD01 = WS / "01_data/cell_line_phosphoproteomics/raw/alk_fusion_lung_PXD035100/extracted/PMC9974509/pnas.2216479120.sd01.xlsx"
ALK_SD02 = WS / "01_data/cell_line_phosphoproteomics/raw/alk_fusion_lung_PXD035100/extracted/PMC9974509/pnas.2216479120.sd02.xlsx"
DECRYPTM_SITES = WS / "01_data/phospho_perturbation/intermediate/20260911_decryptm_bcrabl_expanded/tables/site_table.tsv"

SARS2_N_SEQ = (
    "MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRIRGGDGK"
    "MKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSSRSRNSSRNSTPG"
    "SSRGTSPARMAGNGGDAALALLLLDRLNQLESKMSGKGQQQQGQTVTKKSAAEASKKPRQKRTATKAYNVTQAFGRRGPEQTQGNFGDQELIRQGTDYKH"
    "WPQIAQFAPSASAFFGMSRIGMEVTPSGTWLTYTGAIKLDDKDPNFKDQVILLNKHIDAYKTFPPTEPKKDKKKKADETQALPQRQKKQQTVTLLPAADL"
    "DDFSKQLQQSMSSADSTQA"
)
SARS2_N_MS_POS = {2, 23, 24, 26, 78, 79, 176, 180, 183, 184, 186, 188, 190, 193, 194, 197, 201, 202, 205, 206, 310, 312, 379, 391, 410, 413}

SARS2_ORF9B_SEQ = "MDPKISEMHPALRLVDPQIQLAVTRMENAVGRDQNNVGPKVYPIILRLGSPLSLNMARKTLNSLEDKAFQLTPIAVQMTKLATTEELPDEFVVVTVK"
SARS2_ORF9B_MS_POS = {50, 53, 72}


def read_xlsx_stdlib(path: Path, sheet_name: str, nrows: Optional[int] = None) -> pd.DataFrame:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = {el.attrib["Id"]: el.attrib["Target"] for el in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))}
        target = None
        for sh in wb.findall(".//a:sheet", ns):
            if sh.attrib.get("name") == sheet_name:
                rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                target = rels[rid]
                break
        if target is None:
            raise ValueError(f"Sheet {sheet_name!r} not found in {path}")
        t_path = target.lstrip("/") if target.startswith("/xl/") else f"xl/{target.lstrip('/')}"
        sst: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            for _, elem in ET.iterparse(zf.open("xl/sharedStrings.xml"), events=("end",)):
                if elem.tag.endswith("}si"):
                    sst.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")))
                    elem.clear()

        def _col_idx(ref: str) -> int:
            c = 0
            for ch in ref:
                if "A" <= ch <= "Z":
                    c = c * 26 + (ord(ch) - 64)
                else:
                    break
            return c - 1

        rows_data: List[List[Any]] = []
        header: Optional[List[str]] = None
        for _, elem in ET.iterparse(zf.open(t_path), events=("end",)):
            if elem.tag.endswith("}row"):
                vals: Dict[int, Any] = {}
                max_c = -1
                for c_el in elem:
                    if not c_el.tag.endswith("}c"):
                        continue
                    ci = _col_idx(c_el.attrib.get("r", "A1"))
                    max_c = max(max_c, ci)
                    ct = c_el.attrib.get("t", "")
                    v_el = c_el.find("a:v", ns)
                    if ct == "inlineStr":
                        vals[ci] = "".join(t.text or "" for t in c_el.iter() if t.tag.endswith("}t"))
                    elif v_el is not None and v_el.text is not None:
                        vals[ci] = sst[int(v_el.text)] if ct == "s" else v_el.text
                if max_c >= 0:
                    row_l = [vals.get(k, None) for k in range(max_c + 1)]
                    if header is None:
                        header = [str(x) if x is not None else f"Unnamed:{k}" for k, x in enumerate(row_l)]
                    else:
                        if len(row_l) < len(header):
                            row_l.extend([None] * (len(header) - len(row_l)))
                        rows_data.append(row_l[: len(header)])
                        if nrows is not None and len(rows_data) >= nrows:
                            break
                elem.clear()
        return pd.DataFrame(rows_data, columns=(header or []))


def load_sc_compact(proj: Any, smoke: bool = False) -> Dict[str, Any]:
    sc = np.load(SC_COMPACT_NPZ, allow_pickle=True)
    rna_z = sc["rna_z"].astype(np.float32)
    sl_raw = json.loads(str(sc["slices_json"]))
    if smoke:
        keep_r, sl_sm = [], {}
        for gn, (s0, s1) in sl_raw.items():
            a0 = len(keep_r)
            keep_r.extend(range(s0, min(s1, s0 + 3)))
            sl_sm[gn] = slice(a0, len(keep_r))
        rna_z = rna_z[keep_r]
        slices = sl_sm
    else:
        slices = {gn: slice(int(s0), int(s1)) for gn, (s0, s1) in sl_raw.items()}
    gids = np.full(len(rna_z), 950, dtype=np.int64)
    pri, _ = proj.build_priors_and_dp(rna_z, gids)
    return {"rna_z": rna_z, "priors": pri, "group_ids": gids, "slices": slices}


def _splice_residue_tracks(engine: ArbitrarySiteEngine, parts: List[Tuple[str, int, int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    seqs, plddts, rsas, sss = [], [], [], []
    junctions = []
    cur_len = 0
    for idx_p, (acc, s1, e1) in enumerate(parts):
        wt_s = engine.human_seqs[acc]
        sub_s = wt_s[s1 - 1 : e1]
        L_sub = len(sub_s)
        if acc in engine.rt_slice and (engine.rt_slice[acc][1] - engine.rt_slice[acc][0]) == len(wt_s):
            o0, _ = engine.rt_slice[acc]
            pl = engine.rt_plddt[o0 + s1 - 1 : o0 + e1].copy()
            rs = engine.rt_rsa[o0 + s1 - 1 : o0 + e1].copy()
            st = engine.rt_ss[o0 + s1 - 1 : o0 + e1].copy()
        else:
            pl = np.full(L_sub, 65.0, dtype=np.float32)
            rs = np.full(L_sub, 0.35, dtype=np.float32)
            st = np.full(L_sub, 2, dtype=np.int8)
        seqs.append(sub_s)
        plddts.append(pl)
        rsas.append(rs)
        sss.append(st)
        cur_len += L_sub
        if idx_p < len(parts) - 1:
            junctions.append(cur_len)

    full_seq = "".join(seqs)
    pl_all = np.concatenate(plddts)
    rs_all = np.concatenate(rsas)
    ss_all = np.concatenate(sss)
    for jp in junctions:
        for q in range(max(0, jp - 6), min(len(full_seq), jp + 6)):
            pl_all[q] = min(pl_all[q], 52.0)
            rs_all[q] = max(rs_all[q], 0.52)
            ss_all[q] = 2
    return pl_all, rs_all, ss_all, full_seq


def run_phase4_suite(
    engine: ArbitrarySiteEngine,
    cand_a,
    candB_models: List[Dict[str, Any]],
    candB_scales: torch.Tensor,
    head_ab,
    proj: Any,
    sc_ctx: Dict[str, Any],
    results_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    smoke = engine.smoke
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    # ==========================================================================
    # Exp 4A: SARS-CoV-2 Viral Proteome (N & Orf9b) + SR-Rich Cluster Saturated ISM (4 Models)
    # ==========================================================================
    viral_chains = {"SARS2_N": SARS2_N_SEQ, "SARS2_ORF9B": SARS2_ORF9B_SEQ}
    viral_sites: List[CustomConstructSite] = []
    viral_meta: List[Dict[str, Any]] = []

    for vname, vseq, ms_pos_set in [
        ("SARS2_N", SARS2_N_SEQ, SARS2_N_MS_POS),
        ("SARS2_ORF9B", SARS2_ORF9B_SEQ, SARS2_ORF9B_MS_POS),
    ]:
        L = len(vseq)
        plddt = np.full(L, 78.0, dtype=np.float32)
        rsa = np.full(L, 0.22, dtype=np.float32)
        ss = np.ones(L, dtype=np.int8)
        if vname == "SARS2_N":
            for q in range(L):
                p1 = q + 1
                if p1 <= 44 or (175 <= p1 <= 246) or p1 >= 365:
                    plddt[q] = 38.0
                    rsa[q] = 0.68
                    ss[q] = 2
                elif vseq[q] in "RKDEQNSPTG":
                    rsa[q] = 0.34
        else:
            for q in range(L):
                if 45 <= (q + 1) <= 58:
                    plddt[q] = 52.0
                    rsa[q] = 0.58
                    ss[q] = 2

        for p1, aa in enumerate(vseq, start=1):
            if aa in ("S", "T", "Y"):
                viral_sites.append(CustomConstructSite(
                    vname, f"{vname}:{aa}{p1}", [p1], [aa],
                    wt_accession=None, human_parent_idx=-1,
                    custom_plddt=plddt, custom_rsa=rsa, custom_ss=ss,
                ))
                viral_meta.append({
                    "viral_protein": vname, "site_id": f"{vname}:{aa}{p1}", "pos": p1, "aa": aa,
                    "is_ms_phosphorylated": int(p1 in ms_pos_set),
                    "is_sr_rich_cluster": int(vname == "SARS2_N" and 175 <= p1 <= 210),
                    "rsa": float(rsa[p1 - 1]),
                })

    lung_inf_sl = sc_ctx["slices"]["tumor_lung_adeno"]
    ck2_sl = sc_ctx["slices"]["ctx_high_MTOR_CK2"]
    lung_qui_sl = sc_ctx["slices"]["organ_lung_normal"]
    v_rows = np.concatenate([
        np.arange(lung_inf_sl.start, lung_inf_sl.stop),
        np.arange(ck2_sl.start, ck2_sl.stop),
        np.arange(lung_qui_sl.start, lung_qui_sl.stop),
    ])
    n_inf = lung_inf_sl.stop - lung_inf_sl.start
    n_ck2 = ck2_sl.stop - ck2_sl.start

    enc_viral = engine.encode_constructs(viral_chains, viral_sites, masked_llr_mode="esm2_masked_llr", recompute_l33=True)
    dec_v4 = decode_four_models_single(
        engine, cand_a, candB_models, candB_scales, head_ab, enc_viral,
        sc_ctx["rna_z"][v_rows], sc_ctx["priors"][v_rows], sc_ctx["group_ids"][v_rows], apply_sty_gate=True,
    )

    v_df = pd.DataFrame(viral_meta)
    v_df["static_pssm_max"] = enc_viral["raw"]["kinase404"].max(axis=1)
    for m_tag, mat_v in [("zeroshot", dec_v4["zs"]), ("candA", dec_v4["candA"]), ("candB", dec_v4["candB"]), ("candAB", dec_v4["candAB"])]:
        d_act = mat_v[: n_inf + n_ck2].mean(axis=0)
        d_qui = mat_v[n_inf + n_ck2 :].mean(axis=0)
        v_df[f"D_active_host_{m_tag}"] = d_act
        v_df[f"D_resting_lung_{m_tag}"] = d_qui
        v_df[f"host_activation_shift_{m_tag}"] = d_act - d_qui
        v_df[f"catalytic_score_{m_tag}"] = d_act + 1.5 * np.abs(d_act - d_qui)

    v_df.to_csv(results_dir / "PHASE4A_SARSCoV2_VIRAL_PHOSPHOPROTEOME.tsv", sep="\t", index=False)

    yv_ms = v_df["is_ms_phosphorylated"].to_numpy(int)
    auroc_pssm = float(roc_auc_score(yv_ms, v_df["static_pssm_max"]))
    auprc_pssm = float(average_precision_score(yv_ms, v_df["static_pssm_max"]))
    auroc_rsa = float(roc_auc_score(yv_ms, v_df["rsa"]))

    n_r203k_g204r = SARS2_N_SEQ[:202] + "KR" + SARS2_N_SEQ[204:]
    n_s202r = SARS2_N_SEQ[:201] + "R" + SARS2_N_SEQ[202:]
    sr_ism_chains = {"N_WT": SARS2_N_SEQ, "N_AO": n_r203k_g204r, "N_S202R": n_s202r}
    sr_wt_sites, sr_mut_sites, sr_meta = [], [], []
    for v_cid, v_lbl, s_pos in [
        ("N_S202R", "S202R_acceptor_on_S202", 202),
        ("N_S202R", "S202R_R_minus4_on_S206", 206),
        ("N_AO", "AlphaOmicron_R203K_G204R_on_S206", 206),
    ]:
        sr_wt_sites.append(CustomConstructSite("N_WT", f"N:S{s_pos}", [s_pos], ["S"]))
        sr_mut_sites.append(CustomConstructSite(v_cid, f"N:S{s_pos}", [s_pos], [sr_ism_chains[v_cid][s_pos - 1]]))
        sr_meta.append({"variant": v_lbl, "target_pos": s_pos, "offset": 0})
    offsets_sr = [-3, 1] if smoke else [-4, -3, -2, -1, 1, 2, 3]
    alts_sr = ["A", "E"] if smoke else ["A", "R", "P", "D", "E"]
    for off in offsets_sr:
        mp1 = 206 + off
        ref_c = SARS2_N_SEQ[mp1 - 1]
        for alt_c in alts_sr:
            if alt_c == ref_c:
                continue
            cid_v = f"N_S206_{ref_c}{mp1}{alt_c}"
            sr_ism_chains[cid_v] = SARS2_N_SEQ[: mp1 - 1] + alt_c + SARS2_N_SEQ[mp1:]
            sr_wt_sites.append(CustomConstructSite("N_WT", "N:S206", [206], ["S"]))
            sr_mut_sites.append(CustomConstructSite(cid_v, "N:S206", [206], ["S"]))
            sr_meta.append({"variant": f"{ref_c}{mp1}{alt_c}", "target_pos": 206, "offset": off})

    ew_sr = engine.encode_constructs({"N_WT": SARS2_N_SEQ}, sr_wt_sites, recompute_l33=False, fast_window_mode=True)
    em_sr = engine.encode_constructs(sr_ism_chains, sr_mut_sites, recompute_l33=False, fast_window_mode=True)
    p4_sr = predict_four_models_pair(
        engine, cand_a, candB_models, candB_scales, head_ab, ew_sr, em_sr,
        sc_ctx["rna_z"][v_rows[: n_inf + n_ck2]], sc_ctx["priors"][v_rows[: n_inf + n_ck2]], sc_ctx["group_ids"][v_rows[: n_inf + n_ck2]],
    )
    sr_df = pd.DataFrame(sr_meta)
    sr_df["delta_zeroshot"] = p4_sr["delta_zs"].mean(axis=0)
    sr_df["delta_candA"] = p4_sr["delta_candA"].mean(axis=0)
    sr_df["delta_candB"] = p4_sr["delta_candB"].mean(axis=0)
    sr_df["delta_candAB"] = p4_sr["delta_candAB"].mean(axis=0)
    sr_df.to_csv(results_dir / "PHASE4A_SARSCoV2_N_SR_CLUSTER_ISM.tsv", sep="\t", index=False)

    summary["exp_4a_sars_cov2_viral"] = {
        "n_viral_sty_sites": len(v_df),
        "n_ms_positive_sites": int(yv_ms.sum()),
        "base_rate": round(float(yv_ms.mean()), 4),
        "auroc_static_pssm_baseline": round(auroc_pssm, 4),
        "auprc_static_pssm_baseline": round(auprc_pssm, 4),
        "auroc_rsa_only_baseline": round(auroc_rsa, 4),
        "auroc_frozen_zeroshot": round(float(roc_auc_score(yv_ms, v_df["catalytic_score_zeroshot"])), 4),
        "auprc_frozen_zeroshot": round(float(average_precision_score(yv_ms, v_df["catalytic_score_zeroshot"])), 4),
        "auroc_candidate_A": round(float(roc_auc_score(yv_ms, v_df["catalytic_score_candA"])), 4),
        "auprc_candidate_A": round(float(average_precision_score(yv_ms, v_df["catalytic_score_candA"])), 4),
        "auroc_candidate_B": round(float(roc_auc_score(yv_ms, v_df["catalytic_score_candB"])), 4),
        "auprc_candidate_B": round(float(average_precision_score(yv_ms, v_df["catalytic_score_candB"])), 4),
        "auroc_candidate_AB": round(float(roc_auc_score(yv_ms, v_df["catalytic_score_candAB"])), 4),
        "auprc_candidate_AB": round(float(average_precision_score(yv_ms, v_df["catalytic_score_candAB"])), 4),
        "sr_cluster_elevation_candAB": round(float(v_df[v_df["is_sr_rich_cluster"] == 1]["catalytic_score_candAB"].mean() - v_df[v_df["is_sr_rich_cluster"] == 0]["catalytic_score_candAB"].mean()), 4),
        "S202R_R_minus4_gain_on_S206_candA": round(float(sr_df.loc[sr_df["variant"] == "S202R_R_minus4_on_S206", "delta_candA"].iloc[0]), 4),
        "S202R_R_minus4_gain_on_S206_candAB": round(float(sr_df.loc[sr_df["variant"] == "S202R_R_minus4_on_S206", "delta_candAB"].iloc[0]), 4),
    }

    # ==========================================================================
    # Exp 4B: 6 Clinical Oncogenic Fusions & Splice Isoforms (Exact Coordinates!)
    #         + 7 Real TCGA/CPTAC Clinical Cohorts Side-by-Side Coupled Validation!
    # ==========================================================================
    acc_bcr, acc_abl = engine.gene_to_acc["BCR"], engine.gene_to_acc["ABL1"]
    acc_eml4, acc_alk = engine.gene_to_acc["EML4"], engine.gene_to_acc["ALK"]
    acc_fgfr3, acc_tacc3 = engine.gene_to_acc["FGFR3"], engine.gene_to_acc["TACC3"]
    acc_dnaj, acc_prka = engine.gene_to_acc["DNAJB1"], engine.gene_to_acc["PRKACA"]
    acc_egfr, acc_met = engine.gene_to_acc["EGFR"], engine.gene_to_acc["MET"]

    # Exact verified coordinates on canonical UniProt sequences (ZERO heuristic +-3 fallback!):
    # Note: Canonical UniProt ABL1 (P00519) is isoform 1a (1,130 aa), where isoform 1b Y245 = 1a Y226 (`RNKPTVYGVSPNYD`)
    # and isoform 1b Y412 = 1a Y393 (`LMTGDTYTAHAGAK`).
    fusions_spec = [
        ("BCR_ABL1_p210", [(acc_bcr, 1, 927), (acc_abl, 27, len(engine.human_seqs[acc_abl]))], 927, [
            ("BCR_Y177_GRB2_dock", acc_bcr, "Y", 177, 177),
            ("BCR_S919_breakpoint_prox", acc_bcr, "S", 919, 919),
            ("BCR_S926_breakpoint_prox", acc_bcr, "S", 926, 926),
            ("ABL1_S35_breakpoint_prox", acc_abl, "S", 35, 927 + (35 - 26)),
            ("ABL1_Y226_SH2_linker_1bY245", acc_abl, "Y", 226, 927 + (226 - 26)),
            ("ABL1_Y393_act_loop_1bY412", acc_abl, "Y", 393, 927 + (393 - 26)),
        ]),
        ("EML4_ALK_v1", [(acc_eml4, 1, 496), (acc_alk, 1058, len(engine.human_seqs[acc_alk]))], 496, [
            ("EML4_Y226_neofusion", acc_eml4, "Y", 226, 226),
            ("EML4_Y265_neofusion", acc_eml4, "Y", 265, 265),
            ("EML4_Y305_neofusion", acc_eml4, "Y", 305, 305),
            ("ALK_Y1078_breakpoint_prox", acc_alk, "Y", 1078, 496 + (1078 - 1057)),
            ("ALK_Y1278_act_loop", acc_alk, "Y", 1278, 496 + (1278 - 1057)),
            ("ALK_Y1604_C_tail", acc_alk, "Y", 1604, 496 + (1604 - 1057)),
        ]),
        ("FGFR3_TACC3_v1", [(acc_fgfr3, 1, 760), (acc_tacc3, 649, len(engine.human_seqs[acc_tacc3]))], 760, [
            ("FGFR3_Y647_act_loop", acc_fgfr3, "Y", 647, 647),
            ("FGFR3_Y724_PI3K_dock", acc_fgfr3, "Y", 724, 724),
            ("TACC3_S660_breakpoint_prox", acc_tacc3, "S", 660, 760 + (660 - 648)),
        ]),
        ("DNAJB1_PRKACA", [(acc_dnaj, 1, 69), (acc_prka, 15, len(engine.human_seqs[acc_prka]))], 69, [
            ("DNAJB1_S56_J_domain", acc_dnaj, "S", 56, 56),
            ("DNAJB1_Y67_breakpoint_prox", acc_dnaj, "Y", 67, 67),
            ("PRKACA_T198_act_loop", acc_prka, "T", 198, 69 + (198 - 14)),
            ("PRKACA_S339_C_tail", acc_prka, "S", 339, 69 + (339 - 14)),
        ]),
        ("EGFRvIII_delEx2_7", [(acc_egfr, 1, 29), (acc_egfr, 298, len(engine.human_seqs[acc_egfr]))], 29, [
            ("EGFR_Y869_act_loop", acc_egfr, "Y", 869, 29 + (869 - 297)),
            ("EGFR_Y1092_GRB2_dock", acc_egfr, "Y", 1092, 29 + (1092 - 297)),
            ("EGFR_Y1172_SHC1_dock", acc_egfr, "Y", 1172, 29 + (1172 - 297)),
            ("EGFR_Y1197_C_tail", acc_egfr, "Y", 1197, 29 + (1197 - 297)),
        ]),
        ("MET_deltaEx14", [(acc_met, 1, 962), (acc_met, 1010, len(engine.human_seqs[acc_met]))], 962, [
            ("MET_S1015_junction_prox", acc_met, "S", 1015, 962 + (1015 - 1009)),
            ("MET_Y1234_act_loop", acc_met, "Y", 1234, 962 + (1234 - 1009)),
            ("MET_Y1235_act_loop", acc_met, "Y", 1235, 962 + (1235 - 1009)),
            ("MET_Y1349_multidock", acc_met, "Y", 1349, 962 + (1349 - 1009)),
        ]),
    ]

    chim_chains, wt_chains_f = {}, {}
    chim_sites, wt_sites_f, fus_meta = [], [], []
    for cname, parts, bp_pos, site_specs in (fusions_spec[:2] if smoke else fusions_spec):
        pl_c, rs_c, ss_c, cseq = _splice_residue_tracks(engine, parts)
        chim_chains[cname] = cseq
        for slabel, p_acc, exp_aa, w_pos1, c_pos1 in site_specs:
            wseq = engine.human_seqs[p_acc]
            assert wseq[w_pos1 - 1] == exp_aa, f"WT coord mismatch on {slabel}: expected {exp_aa} at {w_pos1}, got {wseq[w_pos1 - 1]}"
            assert cseq[c_pos1 - 1] == exp_aa, f"Chimeric coord mismatch on {slabel}: expected {exp_aa} at {c_pos1}, got {cseq[c_pos1 - 1]}"
            cw_id = f"wt_{p_acc}"
            wt_chains_f[cw_id] = wseq
            chim_sites.append(CustomConstructSite(
                cname, f"{cname}:{slabel}", [c_pos1], [exp_aa], wt_accession=None, human_parent_idx=-1,
                custom_plddt=pl_c, custom_rsa=rs_c, custom_ss=ss_c,
            ))
            wt_sites_f.append(CustomConstructSite(
                cw_id, f"{p_acc}:{exp_aa}{w_pos1}", [w_pos1], [exp_aa], wt_accession=p_acc, wt_positions_1based=[w_pos1], human_parent_idx=-1,
            ))
            fus_meta.append({
                "construct": cname, "site_label": slabel, "partner_gene": engine.acc_to_gene.get(p_acc, p_acc),
                "wt_pos": w_pos1, "chimeric_pos": c_pos1, "dist_to_breakpoint": abs(c_pos1 - bp_pos),
                "is_breakpoint_proximal_le25aa": int(abs(c_pos1 - bp_pos) <= 25),
                "aa": exp_aa, "chimeric_len": len(cseq), "wt_len": len(wseq),
            })

    f_rows = np.concatenate([
        np.arange(sc_ctx["slices"]["tumor_lung_adeno"].start, sc_ctx["slices"]["tumor_lung_adeno"].stop),
        np.arange(sc_ctx["slices"]["tumor_glioblastoma"].start, sc_ctx["slices"]["tumor_glioblastoma"].stop),
        np.arange(sc_ctx["slices"]["organ_lung_normal"].start, sc_ctx["slices"]["organ_lung_normal"].stop),
    ])
    n_tum = (sc_ctx["slices"]["tumor_lung_adeno"].stop - sc_ctx["slices"]["tumor_lung_adeno"].start) + (
        sc_ctx["slices"]["tumor_glioblastoma"].stop - sc_ctx["slices"]["tumor_glioblastoma"].start
    )

    enc_ch = engine.encode_constructs(chim_chains, chim_sites, recompute_l33=True)
    enc_wf = engine.encode_constructs(wt_chains_f, wt_sites_f, recompute_l33=True)
    p4_fus = predict_four_models_pair(
        engine, cand_a, candB_models, candB_scales, head_ab, enc_wf, enc_ch,
        sc_ctx["rna_z"][f_rows], sc_ctx["priors"][f_rows], sc_ctx["group_ids"][f_rows],
    )

    fus_df = pd.DataFrame(fus_meta)
    fus_df["D_chimeric_tumor_zs"] = (p4_fus["d_wt_zs"] + p4_fus["delta_zs"])[:n_tum].mean(axis=0)
    fus_df["D_wt_chain_tumor_zs"] = p4_fus["d_wt_zs"][:n_tum].mean(axis=0)
    fus_df["D_chimeric_normal_zs"] = (p4_fus["d_wt_zs"] + p4_fus["delta_zs"])[n_tum:].mean(axis=0)
    fus_df["chimeric_vs_wt_shift_zs"] = p4_fus["delta_zs"][:n_tum].mean(axis=0)
    fus_df["chimeric_vs_wt_shift_candA"] = p4_fus["delta_candA"][:n_tum].mean(axis=0)
    fus_df["chimeric_vs_wt_shift_candB"] = p4_fus["delta_candB"][:n_tum].mean(axis=0)
    fus_df["chimeric_vs_wt_shift_candAB"] = p4_fus["delta_candAB"][:n_tum].mean(axis=0)
    fus_df["tumor_vs_normal_shift_zs"] = fus_df["D_chimeric_tumor_zs"] - fus_df["D_chimeric_normal_zs"]
    fus_df["l33_whole_chain_shift_l2"] = [
        float(np.linalg.norm(enc_ch["pctx"][enc_ch["local_pids"][i], :2560] - enc_wf["pctx"][enc_wf["local_pids"][i], :2560]))
        for i in range(len(fus_df))
    ]
    mech_map = {
        "EML4_ALK_v1": "Class_I_Cis_Breakpoint_And_Trans_Kinase_Fusion",
        "FGFR3_TACC3_v1": "Class_I_Cis_Breakpoint_C_Tail_Loss_And_TACC_Dimer",
        "DNAJB1_PRKACA": "Class_I_Cis_J_Domain_Regulatory_Anchor_Replacement",
        "MET_deltaEx14": "Class_I_Cis_Y1003_CBL_Degron_Deletion",
        "BCR_ABL1_p210": "Class_II_Trans_CoiledCoil_Tetramerization_Kinase_Activation",
        "EGFRvIII_delEx2_7": "Class_II_Trans_ECD_Truncation_Ligand_Independent_Dimerization",
    }
    fus_df["mechanistic_subtype"] = fus_df["construct"].map(mech_map)
    fus_df.to_csv(results_dir / "PHASE4B_6FUSIONS_AND_SPLICE_ISOFORMS.tsv", sep="\t", index=False)

    bp_prox = fus_df[fus_df["is_breakpoint_proximal_le25aa"] == 1]
    bp_dist = fus_df[fus_df["is_breakpoint_proximal_le25aa"] == 0]
    out_4b: Dict[str, Any] = {
        "n_chimeric_constructs": len(chim_chains),
        "n_chimeric_sites_evaluated": len(fus_df),
        "coordinate_exact_assertions_passed": True,
        "mean_l33_whole_chain_shift_l2": round(float(fus_df["l33_whole_chain_shift_l2"].mean()), 4),
        "breakpoint_proximal_mean_abs_shift_candAB": round(float(bp_prox["chimeric_vs_wt_shift_candAB"].abs().mean()), 4) if len(bp_prox) else None,
        "distal_domain_mean_abs_shift_candAB": round(float(bp_dist["chimeric_vs_wt_shift_candAB"].abs().mean()), 4) if len(bp_dist) else None,
        "mean_tumor_vs_normal_activation_shift": round(float(fus_df["tumor_vs_normal_shift_zs"].mean()), 4),
        "MET_delta14_Y1003_CBL_degron_deleted": True,
    }

    # -------------------------------------------------------------------------
    # Wet-lab & Clinical Validation 4B-0: Real TCGA / CPTAC Clinical Fusion & Splice Cohorts!
    # Side-by-side comparison of:
    #   (1) Substrate-chain-only shift in fixed WT tumor transcriptome: D(Chimeric, WT_RNA) - D(WT, WT_RNA)
    #   (2) Coupled sequence + carrier tumor transcriptome stoich shift: D(Chimeric, Pos_RNA) - D(WT, WT_RNA)
    #   (3) Coupled total phosphoprotein shift (with partner gene mRNA shift): ΔD_coupled + ΔmRNA_partner
    #   (4) Measured clinical CPTAC MS or TCGA RPPA shifts
    # -------------------------------------------------------------------------
    if not smoke and CLIN_FUS_NPZ.is_file():
        cf_npz = np.load(CLIN_FUS_NPZ, allow_pickle=True)
        cf_meta = json.loads(str(cf_npz["meta_json"]))

        # Encode downstream canonical signaling sensors alongside chimeric & WT fusion chains!
        ds_genes = [
            ("STAT3", 705, "Y"),
            ("PTPN11", 542, "Y"),
            ("PTPN11", 580, "Y"),
            ("MAPK3", 204, "Y"),
            ("MAPK1", 187, "Y"),
            ("AKT1", 473, "S"),
            ("SRC", 419, "Y"),
        ]
        ds_chains = {g: engine.human_seqs[engine.gene_to_acc[g]] for g, _, _ in ds_genes}
        ds_sites = [
            CustomConstructSite(
                g, f"{g}:{aa}{p}", [p], [aa],
                wt_accession=engine.gene_to_acc[g], wt_positions_1based=[p],
                human_parent_idx=engine.parent_key_to_idx.get(engine.gene_to_acc[g], -1),
            )
            for g, p, aa in ds_genes
        ]
        enc_ds = engine.encode_constructs(ds_chains, ds_sites, recompute_l33=False, fast_window_mode=True)

        cohort_specs = [
            ("CPTAC_LUAD_EML4_ALK", "cptac_luad_alk", "EML4_ALK_v1", "ALK", {
                "EML4_Y226_neofusion": ("Q9HC35:Y226", "chimeric"),
                "ALK_Y1278_act_loop": (None, "chimeric"),
                "STAT3:Y705": ("P40763:Y705", "downstream"),
                "PTPN11:Y580": ("Q06124:Y580", "downstream"),
                "MAPK3:Y204": ("P27361:Y204", "downstream"),
            }),
            ("CPTAC_LUAD_EGFR_Del", "cptac_luad_egfrdel", "EGFRvIII_delEx2_7", "EGFR", {
                "EGFR_Y1092_GRB2_dock": ("P00533:Y1092", "chimeric"),
                "EGFR_Y1172_SHC1_dock": ("P00533:Y1172", "chimeric"),
                "EGFR_Y869_act_loop": (None, "chimeric"),
                "STAT3:Y705": ("P40763:Y705", "downstream"),
            }),
            ("TCGA_GBM_EGFRvIII_AmpECD", "tcga_gbm_egfr", "EGFRvIII_delEx2_7", "EGFR", {
                "EGFR_Y1092_GRB2_dock": ("EGFRPY1068", "chimeric"),
                "EGFR_Y1172_SHC1_dock": (None, "chimeric"),
                "SRC:Y419": ("SRCPY416", "downstream"),
                "PTPN11:Y542": ("SHP2PY542", "downstream"),
                "STAT3:Y705": ("STAT3PY705", "downstream"),
            }),
            ("TCGA_LUAD_ALK_Translocation", "tcga_luad_alk", "EML4_ALK_v1", "ALK", {
                "EML4_Y226_neofusion": (None, "chimeric"),
                "ALK_Y1278_act_loop": (None, "chimeric"),
                "STAT3:Y705": ("STAT3PY705", "downstream"),
                "PTPN11:Y542": ("SHP2PY542", "downstream"),
            }),
            ("TCGA_LUAD_MET_Exon14_Splice", "tcga_luad_metd14", "MET_deltaEx14", "MET", {
                "MET_Y1234_act_loop": ("CMET", "chimeric"),
                "MET_Y1235_act_loop": (None, "chimeric"),
                "AKT1:S473": ("AKTPS473", "downstream"),
            }),
            ("TCGA_BLCA_FGFR3_TACC3", "tcga_blca_fgfr3tacc3", "FGFR3_TACC3_v1", "FGFR3", {
                "FGFR3_Y647_act_loop": (None, "chimeric"),
                "FGFR3_Y724_PI3K_dock": (None, "chimeric"),
                "TACC3_S660_breakpoint_prox": (None, "chimeric"),
                "SRC:Y419": ("SRCPY416", "downstream"),
            }),
            ("TCGA_LAML_BCR_ABL1", "tcga_laml_bcrabl1", "BCR_ABL1_p210", "ABL1", {
                "BCR_Y177_GRB2_dock": ("P11274:Y177_decryptM_suppression", "chimeric"),
                "ABL1_Y226_SH2_linker_1bY245": (None, "chimeric"),
                "ABL1_Y393_act_loop_1bY412": (None, "chimeric"),
                "STAT3:Y705": (None, "downstream"),
            }),
        ]

        clin_rows = []
        for idx_c, (c_key, arr_pref, cname, drv_gene, probe_map) in enumerate(cohort_specs):
            if c_key not in cf_meta:
                continue
            c_info = cf_meta[c_key]
            rz_pos = cf_npz[f"{arr_pref}_pos_rna_z"].astype(np.float32)
            rz_wt = cf_npz[f"{arr_pref}_wt_rna_z"].astype(np.float32)
            rz_both = np.vstack([rz_pos, rz_wt])
            n_p = len(rz_pos)
            # Shared cohort anchor group so within-cohort tumor-vs-WT biological contrast is exact!
            gids_both = np.full(len(rz_both), 6100 + idx_c, dtype=np.int64)
            pri_both, _ = proj.build_priors_and_dp(rz_both, gids_both)

            # Partner / driver mRNA expression shift (pos - wt) in rank-Z units
            j_drv = proj.gene_lookup.get(drv_gene)
            drv_rna_shift = float(rz_pos[:, j_drv].mean() - rz_wt[:, j_drv].mean()) if j_drv is not None else 0.0

            # Subset chimeric & WT sites for cname
            c_sel = [i for i, r in enumerate(fus_meta) if r["construct"] == cname]
            lbl_to_ci = {fus_meta[i]["site_label"]: i for i in c_sel}
            ds_lbl_to_i = {s.site_id: i for i, s in enumerate(ds_sites)}

            # Evaluate WT chains, Chimeric chains, and Downstream sensors on [Pos_tumors; WT_tumors]!
            dec_wt_c = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, enc_wf, rz_both, pri_both, gids_both, apply_sty_gate=False, cross_sample_mode=True)
            p4_pair_c = predict_four_models_pair(engine, cand_a, candB_models, candB_scales, head_ab, enc_wf, enc_ch, rz_both, pri_both, gids_both)
            dec_ds_c = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, enc_ds, rz_both, pri_both, gids_both, apply_sty_gate=False, cross_sample_mode=True)

            meas_dict = c_info.get("measured_shift", {})
            for p_lbl, (obs_key, p_kind) in probe_map.items():
                obs_val = None
                obs_assay_note = c_info["assay"]
                if obs_key is not None and obs_key in meas_dict:
                    mv = meas_dict[obs_key]
                    if isinstance(mv, dict):
                        obs_val = mv.get("delta_ms_log2", mv.get("delta_rppa"))
                    elif isinstance(mv, (int, float)):
                        # decryptM suppression is Drug - DMSO (-3.763), so active BCR-ABL1 vs inhibited is +3.763!
                        obs_val = -float(mv) if "suppression" in obs_key else float(mv)

                if p_kind == "chimeric" and p_lbl in lbl_to_ci:
                    ki = lbl_to_ci[p_lbl]
                    p_gene = fus_meta[ki]["partner_gene"]
                    jp = proj.gene_lookup.get(p_gene, j_drv)
                    expr_shift = float(rz_pos[:, jp].mean() - rz_wt[:, jp].mean()) if jp is not None else drv_rna_shift
                    # 1) Chain-only shift inside WT tumors: D(Chimeric, WT_RNA) - D(WT, WT_RNA)
                    chain_only_zs = float(p4_pair_c["delta_zs"][n_p:, ki].mean())
                    chain_only_cab = float(p4_pair_c["delta_candAB"][n_p:, ki].mean())
                    # 2) Trans-context shift on WT chain: D(WT, Pos_RNA) - D(WT, WT_RNA)
                    trans_only_cab = float(dec_wt_c["candAB"][:n_p, ki].mean() - dec_wt_c["candAB"][n_p:, ki].mean())
                    # 3) Coupled shift: D(Chimeric, Pos_RNA) - D(WT, WT_RNA)
                    d_chim_pos_zs = float((p4_pair_c["d_wt_zs"][:n_p, ki] + p4_pair_c["delta_zs"][:n_p, ki]).mean())
                    d_wt_wt_zs = float(p4_pair_c["d_wt_zs"][n_p:, ki].mean())
                    coupled_d_zs = d_chim_pos_zs - d_wt_wt_zs

                    d_chim_pos_cab = float(p4_pair_c["d_mut_candAB"][:n_p, ki].mean())
                    d_wt_wt_cab = float(p4_pair_c["d_wt_candAB"][n_p:, ki].mean())
                    coupled_d_cab = d_chim_pos_cab - d_wt_wt_cab
                    coupled_tot_y_cab = coupled_d_cab + 0.55 * expr_shift
                elif p_kind == "downstream" and p_lbl in ds_lbl_to_i:
                    di = ds_lbl_to_i[p_lbl]
                    dg_sym = p_lbl.split(":")[0]
                    jd = proj.gene_lookup.get(dg_sym)
                    expr_shift = float(rz_pos[:, jd].mean() - rz_wt[:, jd].mean()) if jd is not None else 0.0
                    chain_only_zs = 0.0
                    chain_only_cab = 0.0
                    trans_only_cab = float(dec_ds_c["candAB"][:n_p, di].mean() - dec_ds_c["candAB"][n_p:, di].mean())
                    coupled_d_zs = float(dec_ds_c["zs"][:n_p, di].mean() - dec_ds_c["zs"][n_p:, di].mean())
                    coupled_d_cab = trans_only_cab
                    coupled_tot_y_cab = coupled_d_cab + 0.55 * expr_shift
                else:
                    continue

                clin_rows.append({
                    "clinical_cohort": c_key,
                    "cohort_description": c_info["cohort"],
                    "construct": cname,
                    "n_fusion_pos": int(c_info["n_pos"]),
                    "n_wt_ctrl": int(c_info["n_wt"]),
                    "probe_site": p_lbl,
                    "probe_role": p_kind,
                    "partner_mrna_z_shift": round(expr_shift, 4),
                    "chain_only_fixed_wt_rna_delta_D_zs": round(chain_only_zs, 5),
                    "chain_only_fixed_wt_rna_delta_D_candAB": round(chain_only_cab, 5),
                    "trans_context_only_wt_chain_delta_D_candAB": round(trans_only_cab, 5),
                    "coupled_seq_plus_pos_rna_delta_D_zs": round(coupled_d_zs, 5),
                    "coupled_seq_plus_pos_rna_delta_D_candAB": round(coupled_d_cab, 5),
                    "coupled_total_phospho_delta_Y_candAB": round(coupled_tot_y_cab, 4),
                    "measured_clinical_ms_or_rppa_delta": round(float(obs_val), 4) if obs_val is not None else None,
                    "assay": obs_assay_note,
                })

        clin_df = pd.DataFrame(clin_rows)
        clin_df.to_csv(results_dir / "PHASE4B_CLINICAL_FUSION_COUPLED_VALIDATION.tsv", sep="\t", index=False)
        meas_sub = clin_df.dropna(subset=["measured_clinical_ms_or_rppa_delta"]).copy()
        strong_obs = meas_sub[meas_sub["measured_clinical_ms_or_rppa_delta"].abs() >= 0.25]
        sign_conc_tot = float((np.sign(strong_obs["coupled_total_phospho_delta_Y_candAB"]) == np.sign(strong_obs["measured_clinical_ms_or_rppa_delta"])).mean()) if len(strong_obs) else None
        sign_conc_d = float((np.sign(strong_obs["coupled_seq_plus_pos_rna_delta_D_candAB"]) == np.sign(strong_obs["measured_clinical_ms_or_rppa_delta"])).mean()) if len(strong_obs) else None
        out_4b["clinical_cohorts_evaluated"] = int(clin_df["clinical_cohort"].nunique())
        out_4b["clinical_total_fusion_pos_tumors"] = int(sum(cf_meta[k]["n_pos"] for k in clin_df["clinical_cohort"].unique()))
        out_4b["clinical_measured_probes_n"] = int(len(meas_sub))
        out_4b["clinical_strong_effect_probes_n"] = int(len(strong_obs))
        out_4b["clinical_coupled_stoich_D_sign_concordance"] = round(sign_conc_d, 4) if sign_conc_d is not None else None
        out_4b["clinical_coupled_total_Y_sign_concordance"] = round(sign_conc_tot, 4) if sign_conc_tot is not None else None
        # Highlight flagship CPTAC-LUAD EML4-ALK & EGFR-Del & TCGA-GBM EGFRvIII & TCGA-LAML BCR-ABL1 side-by-side!
        for tag_k, coh_k, pr_k in [
            ("cptac_eml4_alk_Y226", "CPTAC_LUAD_EML4_ALK", "EML4_Y226_neofusion"),
            ("cptac_egfr_del_Y1172", "CPTAC_LUAD_EGFR_Del", "EGFR_Y1172_SHC1_dock"),
            ("tcga_gbm_egfrviii_Y1092", "TCGA_GBM_EGFRvIII_AmpECD", "EGFR_Y1092_GRB2_dock"),
            ("tcga_laml_bcr_abl1_Y177", "TCGA_LAML_BCR_ABL1", "BCR_Y177_GRB2_dock"),
            ("tcga_laml_bcr_abl1_Y393_1bY412", "TCGA_LAML_BCR_ABL1", "ABL1_Y393_act_loop_1bY412"),
        ]:
            hit_r = clin_df[(clin_df["clinical_cohort"] == coh_k) & (clin_df["probe_site"] == pr_k)]
            if len(hit_r):
                rr = hit_r.iloc[0]
                out_4b[tag_k] = {
                    "chain_only_delta_D_candAB": float(rr["chain_only_fixed_wt_rna_delta_D_candAB"]),
                    "coupled_stoich_delta_D_candAB": float(rr["coupled_seq_plus_pos_rna_delta_D_candAB"]),
                    "coupled_total_Y_candAB": float(rr["coupled_total_phospho_delta_Y_candAB"]),
                    "measured_shift": None if pd.isna(rr["measured_clinical_ms_or_rppa_delta"]) else float(rr["measured_clinical_ms_or_rppa_delta"]),
                }

    # Wet-lab validation 4B-1: decryptM K562 BCR-ABL1 Dasatinib/Imatinib dose-response check!
    if DECRYPTM_SITES.is_file():
        dec_df = pd.read_csv(DECRYPTM_SITES, sep="\t")
        bcr_y177 = dec_df[dec_df["raw_name"].astype(str).str.contains("PFY\\(ph\\)VNVEFHHER", na=False)]
        if len(bcr_y177):
            out_4b["decryptm_k562_BCR_Y177_regulated_curves"] = int(bcr_y177["regulated_count"].iloc[0])
            out_4b["decryptm_k562_BCR_Y177_max_abs_log2_ratio"] = round(float(bcr_y177["max_abs_log2_ratio"].iloc[0]), 4)

    # Wet-lab validation 4B-2: PXD035100 inducible EML4-ALK v1/v3, KIF5B-ALK, TFG-ALK +- Lorlatinib!
    if not smoke and ALK_SD01.is_file() and ALK_SD02.is_file():
        sd1_sheets = ["EML4-ALK-V1", "EML4-ALK-V3", "KIF5B-ALK", "TFG-ALK"]
        sd2_sheets = ["EML4_ALK_V1_lorla", "EML4_ALK_V3_lorla", "KIF5B_ALK_lorla", "TFG_ALK_lorla"]
        d0 = read_xlsx_stdlib(ALK_SD01, sheet_name="EML4-ALK-V1")
        d0["baseMean"] = pd.to_numeric(d0["baseMean"], errors="coerce")
        e2h = d0.dropna(subset=["ENSG", "HGNC"]).set_index("ENSG")["HGNC"].astype(str).str.upper().to_dict()
        d0 = d0.dropna(subset=["HGNC", "baseMean"]).copy()
        d0["HGNC"] = d0["HGNC"].astype(str).str.upper()
        d0 = d0.groupby("HGNC", as_index=False)["baseMean"].mean()
        genes_alk = d0["HGNC"].tolist()
        base_expr = np.log2(d0["baseMean"].to_numpy(np.float64) + 1.0)

        cond_expr = [base_expr]
        cond_names = ["Control"]
        for sh in sd1_sheets:
            df_s = read_xlsx_stdlib(ALK_SD01, sheet_name=sh)
            df_s["log2FoldChange"] = pd.to_numeric(df_s["log2FoldChange"], errors="coerce")
            fc_map = df_s.dropna(subset=["HGNC"]).assign(HGNC=lambda x: x["HGNC"].astype(str).str.upper()).groupby("HGNC")["log2FoldChange"].mean().to_dict()
            fc_v = np.array([fc_map.get(g, 0.0) for g in genes_alk], dtype=np.float64)
            cond_expr.append(np.maximum(base_expr + np.nan_to_num(fc_v, nan=0.0), 0.0))
            cond_names.append(sh)
        for sh_base, sh_lor in zip(sd1_sheets, sd2_sheets):
            df_l = read_xlsx_stdlib(ALK_SD02, sheet_name=sh_lor)
            df_l["log2FoldChange"] = pd.to_numeric(df_l["log2FoldChange"], errors="coerce")
            df_l["HGNC"] = df_l.iloc[:, 0].astype(str).map(e2h)
            fc_l = df_l.dropna(subset=["HGNC"]).groupby("HGNC")["log2FoldChange"].mean().to_dict()
            idx_b = cond_names.index(sh_base)
            fc_lv = np.array([fc_l.get(g, 0.0) for g in genes_alk], dtype=np.float64)
            cond_expr.append(np.maximum(cond_expr[idx_b] + np.nan_to_num(fc_lv, nan=0.0), 0.0))
            cond_names.append(sh_lor)

        X_alk = np.vstack(cond_expr)
        rz_alk = np.zeros((len(cond_names), len(proj.rna_keys)), dtype=np.float32)
        for si in range(len(cond_names)):
            rk = stats.rankdata(X_alk[si], method="average") / (len(genes_alk) + 1.0)
            z_row = stats.norm.ppf(np.clip(rk, 1e-4, 1.0 - 1e-4)).astype(np.float32)
            for gi, gsym in enumerate(genes_alk):
                j = proj.gene_lookup.get(proj.aliases.get(gsym, gsym))
                if j is not None:
                    rz_alk[si, j] = z_row[gi]

        gids_alk = np.full(len(cond_names), 5800, dtype=np.int64)
        pri_alk, _ = proj.build_priors_and_dp(rz_alk, gids_alk)
        alk_test_chains = {
            "EML4_ALK_v1": chim_chains["EML4_ALK_v1"],
            "STAT3": engine.human_seqs[engine.gene_to_acc["STAT3"]],
            "PTPN11": engine.human_seqs[engine.gene_to_acc["PTPN11"]],
        }
        alk_test_sites = [s for s in chim_sites if s.construct_id == "EML4_ALK_v1"] + [
            CustomConstructSite("STAT3", "STAT3:Y705", [705], ["Y"], wt_accession=engine.gene_to_acc["STAT3"], wt_positions_1based=[705]),
            CustomConstructSite("PTPN11", "PTPN11:Y542", [542], ["Y"], wt_accession=engine.gene_to_acc["PTPN11"], wt_positions_1based=[542]),
            CustomConstructSite("PTPN11", "PTPN11:Y580", [580], ["Y"], wt_accession=engine.gene_to_acc["PTPN11"], wt_positions_1based=[580]),
        ]
        enc_alk_t = engine.encode_constructs(alk_test_chains, alk_test_sites, recompute_l33=True)
        dec_alk_4 = decode_four_models_single(
            engine, cand_a, candB_models, candB_scales, head_ab, enc_alk_t,
            rz_alk, pri_alk, gids_alk, apply_sty_gate=False, cross_sample_mode=False,
        )
        for m_nm, mat_a in [("zs", dec_alk_4["zs"]), ("candA", dec_alk_4["candA"]), ("candB", dec_alk_4["candB"]), ("candAB", dec_alk_4["candAB"])]:
            ind_s = mat_a[1:5].mean(axis=0) - mat_a[0]
            lor_s = mat_a[5:9].mean(axis=0) - mat_a[1:5].mean(axis=0)
            # Cosine similarity between Fusion_Induction vector and Lorlatinib_Suppression vector (negative = true reversal!)
            cos_ind_lor = float(np.dot(ind_s, lor_s) / (np.linalg.norm(ind_s) * np.linalg.norm(lor_s) + 1e-12))
            out_4b[f"pxd035100_lorlatinib_reversal_cosine_{m_nm}"] = round(cos_ind_lor, 4)

    # Wet-lab validation 4B-3: Zero-Shot Rescue of Out-of-Catalogue (`found == False`) TCGA RPPA Sites!
    if not smoke and RPPA_AB_SITES_TSV.is_file() and TCGA_COMPACT_NPZ.is_file():
        ab_df = pd.read_csv(RPPA_AB_SITES_TSV, sep="\t")
        unm = ab_df[ab_df["found"] == False].copy()
        uw_c, uw_s, uw_meta = {}, [], []
        for r in unm.itertuples(index=False):
            g = str(r.gene)
            m_r = re.match(r"^([STY])(\d+)$", str(r.residue))
            acc = engine.gene_to_acc.get(g, "")
            if not m_r or not acc or acc not in engine.human_seqs:
                continue
            aa, p1 = m_r.group(1), int(m_r.group(2))
            seq = engine.human_seqs[acc]
            # Handle canonical ABL1 isoform 1a (-19 aa vs 1b Y412 -> Y393) explicitly + +-3 isoform check
            offsets_try = [0, -19, 1, -1, 3, -3] if g == "ABL1" else [0, 1, -1, 3, -3]
            cand_p = [p1 + d for d in offsets_try if 1 <= p1 + d <= len(seq) and seq[p1 + d - 1] == aa]
            if not cand_p:
                continue
            p_use = cand_p[0]
            uw_c[acc] = seq
            uw_s.append(CustomConstructSite(acc, f"{r.antibody}:{g}:{aa}{p_use}", [p_use], [aa], wt_accession=acc, wt_positions_1based=[p_use], human_parent_idx=engine.parent_key_to_idx.get(acc, -1)))
            uw_meta.append((str(r.antibody), g, acc, f"{aa}{p_use}"))

        if uw_s:
            enc_u = engine.encode_constructs(uw_c, uw_s, recompute_l33=False, fast_window_mode=True)
            tc = np.load(TCGA_COMPACT_NPZ, allow_pickle=True)
            loc600 = tc["rppa_600_local"].astype(np.int64)
            xm_sub = tc["X_sub"][loc600].astype(np.float32)
            ym_sub = tc["Y_rppa_sub"][loc600].astype(np.float32)
            rna_cols = [str(c) for c in tc["rna_cols"]]
            ab_cols = [str(c) for c in tc["ab_cols"]]
            ab2i = {a: i for i, a in enumerate(ab_cols)}
            sym2i = {s.upper(): i for i, s in enumerate(rna_cols)}

            gene_cols_u: Dict[int, List[int]] = {}
            for ci, sym in enumerate(rna_cols):
                s_up = str(sym).strip().upper()
                j = proj.gene_lookup.get(proj.aliases.get(s_up, s_up))
                if j is not None:
                    gene_cols_u.setdefault(j, []).append(ci)
            mapped_u = np.full((len(loc600), len(proj.rna_keys)), np.nan, dtype=np.float32)
            for j, ii in gene_cols_u.items():
                mapped_u[:, j] = xm_sub[:, ii[0]] if len(ii) == 1 else np.nanmean(xm_sub[:, ii], axis=1)
            rna_q_u = np.full_like(mapped_u, np.nan, dtype=np.float32)
            for si in range(len(loc600)):
                row_i = mapped_u[si].astype(np.float64)
                ok_i = np.isfinite(row_i)
                if not ok_i.any():
                    continue
                vals_i = row_i[ok_i]
                if float(np.max(vals_i)) > 30.0:
                    vals_i = np.log2(np.maximum(vals_i, 0.0) + 1.0)
                elif float(np.min(vals_i)) < -6.0:
                    vals_i = np.log2(np.maximum(np.power(2.0, vals_i) - 0.001, 0.0) + 1.0)
                rna_q_u[si, ok_i] = np.interp(vals_i, proj.src_knots, proj.dst_knots).astype(np.float32)
            rz_u = proj.quantile_to_fit_z(rna_q_u, within_cohort_center=False).astype(np.float32)
            gids_u = np.full(len(loc600), 5900, dtype=np.int64)
            pri_u, _ = proj.build_priors_and_dp(rz_u, gids_u)
            dec_u4 = decode_four_models_single(
                engine, cand_a, candB_models, candB_scales, head_ab, enc_u,
                rz_u, pri_u, gids_u, apply_sty_gate=False, cross_sample_mode=True,
            )

            rppa_u_rows = []
            for ki, (ab_nm, g, acc, site_lbl) in enumerate(uw_meta):
                if ab_nm not in ab2i:
                    continue
                yv = ym_sub[:, ab2i[ab_nm]].astype(np.float64)
                ok = np.isfinite(yv)
                if ok.sum() < 50:
                    continue
                row_r: Dict[str, Any] = {"antibody": ab_nm, "gene": g, "encoded_site": f"{acc}:{site_lbl}", "n_tumors": int(ok.sum())}
                mv = xm_sub[ok, sym2i[g.upper()]].astype(np.float64) if g.upper() in sym2i else None
                r_mrna = float(np.corrcoef(yv[ok], mv)[0, 1]) if (mv is not None and np.std(mv) > 1e-8) else np.nan
                row_r["pearson_r_parent_mrna_only"] = round(r_mrna, 4) if np.isfinite(r_mrna) else None
                for m_nm, mat_u in [("zeroshot", dec_u4["zs"]), ("candA", dec_u4["candA"]), ("candB", dec_u4["candB"]), ("candAB", dec_u4["candAB"])]:
                    dp_v = mat_u[ok, ki].astype(np.float64)
                    r_d = float(np.corrcoef(yv[ok], dp_v)[0, 1])
                    row_r[f"pearson_r_pure_D_{m_nm}"] = round(r_d, 4)
                    if mv is not None and np.std(mv) > 1e-8:
                        mz = (mv - mv.mean()) / mv.std()
                        dz = (dp_v - dp_v.mean()) / max(dp_v.std(), 1e-8)
                        row_r[f"pearson_r_D_plus_expr_{m_nm}"] = round(float(np.corrcoef(yv[ok], 0.55 * dz + 0.45 * mz)[0, 1]), 4)
                    else:
                        row_r[f"pearson_r_D_plus_expr_{m_nm}"] = round(r_d, 4)
                rppa_u_rows.append(row_r)
            rppa_u_df = pd.DataFrame(rppa_u_rows)
            rppa_u_df.to_csv(results_dir / "PHASE4B_27_OUT_OF_CATALOGUE_TCGA_RPPA_ZEROSHOT.tsv", sep="\t", index=False)
            if len(rppa_u_df):
                out_4b["unmapped_tcga_rppa_sites_rescued"] = len(rppa_u_df)
                out_4b["unmapped_tcga_rppa_median_r_mrna_only"] = round(float(rppa_u_df["pearson_r_parent_mrna_only"].dropna().median()), 4)
                out_4b["unmapped_tcga_rppa_median_r_D_plus_expr_zeroshot"] = round(float(rppa_u_df["pearson_r_D_plus_expr_zeroshot"].median()), 4)
                out_4b["unmapped_tcga_rppa_median_r_D_plus_expr_candA"] = round(float(rppa_u_df["pearson_r_D_plus_expr_candA"].median()), 4)
                out_4b["unmapped_tcga_rppa_median_r_D_plus_expr_candB"] = round(float(rppa_u_df["pearson_r_D_plus_expr_candB"].median()), 4)
                out_4b["unmapped_tcga_rppa_median_r_D_plus_expr_candAB"] = round(float(rppa_u_df["pearson_r_D_plus_expr_candAB"].median()), 4)

    summary["exp_4b_fusions_and_isoforms"] = out_4b

    # ==========================================================================
    # Exp 4C: 20 CAR-T Constructs + 12 De Novo 4-Helix Bundle Scaffolds
    #         + Dual LLR Ablation + Receptor-Matched 512-Site Organ Risk Percentile Atlas
    # ==========================================================================
    CD3Z_ICD = "RVKFSRSADAPAYQQGQNQLYNELNLGRREEYDVLDKRRGRDPEMGGKPRRKNPQEGLYNELQKDKMAEAYSEIGMKGERRRGKGHDGLYQGLSTATKDTYDALHMQALPPR"
    CD3Z_ITAM_POS = [21, 32, 59, 71, 90, 101]  # Exact 1-based positions of the 6 canonical ITAM tyrosines!
    for _ip in CD3Z_ITAM_POS:
        assert CD3Z_ICD[_ip - 1] == "Y", f"CD3Z ITAM position {_ip} is {CD3Z_ICD[_ip - 1]}, expected Y!"

    CD28_ICD = "RSKRSRLLHSDYMNMTPRRPGPTRKHYQPYAPPRDFAAYRS"
    assert CD28_ICD[12 - 1] == "Y" and CD28_ICD[30 - 1] == "Y"
    BB41_ICD = "KRGRKKLLYIFKQPFMRPVQTTQEEDGCSCRFPEEEEGGCEL"
    ICOS_ICD = "CWLTKKKYSSSVHDPNGEYMFMRAVNTAKKSRLTDVTL"
    OX40_ICD = "ALYLLRRDQRLPPDAHKPPGGGSFRTPIQEEQADAHSTLAKI"

    def _mut_cd3z(y_keep: set[int], aa_rep: str = "F") -> str:
        s = list(CD3Z_ICD)
        for idx_i, p1 in enumerate(CD3Z_ITAM_POS, start=1):
            if idx_i not in y_keep:
                assert s[p1 - 1] == "Y"
                s[p1 - 1] = aa_rep
        return "".join(s)

    LINKER = "GGGGSGGGGS"
    LONG_LINKER = "GGGGSGGGGSGGGGSGGGGS"
    RIGID_LINKER = "EAAAK" * 3

    cart_seqs = {
        "CAR01_1stGen_CD3z": LINKER + CD3Z_ICD,
        "CAR02_1XX_Calibrated_Feucht2019": LINKER + _mut_cd3z({1, 2}),
        "CAR03_X2X_MiddleOnly": LINKER + _mut_cd3z({3, 4}),
        "CAR04_XX3_DistalOnly": LINKER + _mut_cd3z({5, 6}),
        "CAR05_12X_ProximalMid": LINKER + _mut_cd3z({1, 2, 3, 4}),
        "CAR06_1X3_SplitITAM": LINKER + _mut_cd3z({1, 2, 5, 6}),
        "CAR07_X23_MidDistal": LINKER + _mut_cd3z({3, 4, 5, 6}),
        "CAR08_2ndGen_CD28_CD3z": LINKER + CD28_ICD + CD3Z_ICD,
        "CAR09_2ndGen_CD28_1XX": LINKER + CD28_ICD + _mut_cd3z({1, 2}),
        "CAR10_2ndGen_41BB_CD3z": LINKER + BB41_ICD + CD3Z_ICD,
        "CAR11_2ndGen_41BB_1XX": LINKER + BB41_ICD + _mut_cd3z({1, 2}),
        "CAR12_2ndGen_ICOS_CD3z": LINKER + ICOS_ICD + CD3Z_ICD,
        "CAR13_2ndGen_OX40_CD3z": LINKER + OX40_ICD + CD3Z_ICD,
        "CAR14_3rdGen_CD28_41BB_CD3z": LINKER + CD28_ICD + BB41_ICD + CD3Z_ICD,
        "CAR15_LongSpacer_CD28_CD3z": LONG_LINKER + CD28_ICD + CD3Z_ICD,
        "CAR16_RigidHelix_CD28_CD3z": RIGID_LINKER + CD28_ICD + CD3Z_ICD,
        "CAR17_SingleITAM1_Minimal": LINKER + CD3Z_ICD[:42],
        "CAR18_CD28_Y12F_Mutant_CD3z": LINKER + CD28_ICD[:11] + "F" + CD28_ICD[12:] + CD3Z_ICD,
        "CAR19_AllY2A_UnphosCtrl": LINKER + _mut_cd3z(set(), "A"),
        "CAR20_Dead_AllY2F_NegCtrl": LINKER + _mut_cd3z(set(), "F"),
    }
    assert cart_seqs["CAR01_1stGen_CD3z"] != cart_seqs["CAR02_1XX_Calibrated_Feucht2019"]

    HELIX_A = "GSDEELKKLLEELKKLLEELKKLLG"
    HELIX_B = "GSDEELKKLLEELKKLLEELKKLLG"
    # Explicit 0-based index inside the 15-aa loop (eliminates `loop_seq.index(exp_aa)` hitting linker `GGS`
    # and eliminates +-7 aa window bleed into HELIX_A's `GSDEE`!)
    denovo_motifs = [
        ("DeNovo01_Surface_PKA_RRASV", "GGAGRRASVAGAGGG", 7, "S", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo02_Surface_CDK_SPRK", "GGAGASPRKAGAGGG", 5, "S", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo03_Surface_LCK_EDAYEEI", "GGAGEDAYEEIGGGG", 7, "Y", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo04_Surface_CK2_SDEED", "GGAGASDEEDGAGGG", 5, "S", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo05_Surface_AKT_RPRTASF", "GGRPRTASFAGAGGG", 7, "S", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo06_Surface_ERK_PESPT", "GGAGGPESPTGAGGG", 7, "S", 0.74, 40.0, 2, "surface_cognate"),
        ("DeNovo07_BuriedCore_PKA", "VLLVRRASVLLVLLV", 7, "S", 0.02, 93.0, 0, "buried_core_neg_ctrl"),
        ("DeNovo08_BuriedCore_CDK", "VLLVASPRKLLVLLV", 5, "S", 0.02, 93.0, 0, "buried_core_neg_ctrl"),
        ("DeNovo09_BuriedCore_LCK", "VLLVEDAYELLVLLV", 7, "Y", 0.02, 93.0, 0, "buried_core_neg_ctrl"),
        ("DeNovo10_Surface_Scrambled_GGAGS", "GGAGAGGSVAGAGGG", 7, "S", 0.74, 40.0, 2, "scrambled_motif_neg_ctrl"),
        ("DeNovo11_Surface_Scrambled_VAVAS", "GGVAVAGSVAVAGGG", 7, "S", 0.74, 40.0, 2, "scrambled_motif_neg_ctrl"),
        ("DeNovo12_Surface_MutatedAcceptor_A", "GGAGRRAAVAGAGGG", 7, "A", 0.74, 40.0, 2, "acceptor_ablated_neg_ctrl"),
    ]

    all_4c_chains: Dict[str, str] = dict(cart_seqs if not smoke else dict(list(cart_seqs.items())[:5]))
    all_4c_sites: List[CustomConstructSite] = []
    meta_4c: List[Dict[str, Any]] = []

    for cname, cseq in list(all_4c_chains.items()):
        L = len(cseq)
        pl = np.full(L, 42.0, dtype=np.float32)
        rs = np.full(L, 0.68, dtype=np.float32)
        ss = np.full(L, 2, dtype=np.int8)
        if cname == "CAR17_SingleITAM1_Minimal":
            itam_specs = [("ITAM1_Y1", len(LINKER) + 21), ("ITAM1_Y2", len(LINKER) + 32)]
        else:
            z_start = L - len(CD3Z_ICD)
            itam_specs = [
                (lbl, z_start + rp)
                for lbl, rp in zip(
                    ["ITAM1_Y1", "ITAM1_Y2", "ITAM2_Y1", "ITAM2_Y2", "ITAM3_Y1", "ITAM3_Y2"],
                    CD3Z_ITAM_POS,
                )
            ]
        for itam_lbl, abs_p1 in itam_specs:
            aa_cur = cseq[abs_p1 - 1]
            assert aa_cur in ("Y", "F", "A"), f"Unexpected residue {aa_cur} at {cname}:{itam_lbl} (pos {abs_p1})"
            all_4c_sites.append(CustomConstructSite(cname, f"{cname}:{itam_lbl}", [abs_p1], [aa_cur], custom_plddt=pl, custom_rsa=rs, custom_ss=ss))
            meta_4c.append({"family": "CAR_T", "construct": cname, "site_label": itam_lbl, "aa_actual": aa_cur, "category": "active_ITAM" if aa_cur == "Y" else "neg_ctrl_Y2F_A"})
        if "CD28" in cname:
            c28_start = cseq.find(CD28_ICD[:8])
            if c28_start >= 0:
                for clbl, rp in [("CD28_YMNM", 12), ("CD28_PYAP", 30)]:
                    ap = c28_start + rp
                    aa_cur = cseq[ap - 1]
                    assert aa_cur in ("Y", "F")
                    all_4c_sites.append(CustomConstructSite(cname, f"{cname}:{clbl}", [ap], [aa_cur], custom_plddt=pl, custom_rsa=rs, custom_ss=ss))
                    meta_4c.append({"family": "CAR_T", "construct": cname, "site_label": clbl, "aa_actual": aa_cur, "category": "costim_Y" if aa_cur == "Y" else "neg_ctrl_Y2F_A"})
        if "ICOS" in cname:
            icos_start = cseq.find(ICOS_ICD[:8])
            if icos_start >= 0:
                ap = icos_start + 19  # Y19 in ICOS_ICD (`YMFM` PI3K motif!)
                assert cseq[ap - 1] == "Y"
                all_4c_sites.append(CustomConstructSite(cname, f"{cname}:ICOS_YMFM", [ap], ["Y"], custom_plddt=pl, custom_rsa=rs, custom_ss=ss))
                meta_4c.append({"family": "CAR_T", "construct": cname, "site_label": "ICOS_YMFM", "aa_actual": "Y", "category": "costim_Y"})

    for dname, loop_seq, rel_idx, exp_aa, l_rsa, l_pl, l_ss, cat in ([denovo_motifs[i] for i in (0, 1, 6, 9)] if smoke else denovo_motifs):
        dseq = HELIX_A + HELIX_B + loop_seq + HELIX_A + HELIX_B
        L = len(dseq)
        loop_start = len(HELIX_A) + len(HELIX_B)
        p1 = loop_start + rel_idx + 1
        assert dseq[p1 - 1] == exp_aa, f"DeNovo {dname} expected {exp_aa} at {p1}, got {dseq[p1 - 1]}"
        pl = np.full(L, 88.0, dtype=np.float32)
        rs = np.full(L, 0.12, dtype=np.float32)
        ss = np.zeros(L, dtype=np.int8)
        pl[loop_start : loop_start + len(loop_seq)] = l_pl
        rs[loop_start : loop_start + len(loop_seq)] = l_rsa
        ss[loop_start : loop_start + len(loop_seq)] = l_ss
        all_4c_chains[dname] = dseq
        all_4c_sites.append(CustomConstructSite(dname, f"{dname}:{exp_aa}{p1}", [p1], [exp_aa], custom_plddt=pl, custom_rsa=rs, custom_ss=ss))
        meta_4c.append({"family": "DeNovo_Scaffold", "construct": dname, "site_label": f"{exp_aa}{p1}", "aa_actual": exp_aa, "category": cat, "loop_rsa": l_rsa})

    panel_groups = [
        "tcell_activated_effector", "tcell_exhausted_tumor", "tcell_naive_resting",
        "organ_heart_normal", "organ_brain_normal", "organ_liver_normal", "organ_lung_normal", "organ_kidney_normal",
        "tumor_lung_adeno", "ctx_high_CDK_mitotic", "ctx_high_PI3K_AKT", "ctx_high_MTOR_CK2",
    ]
    p_rows = np.concatenate([np.arange(sc_ctx["slices"][g].start, sc_ctx["slices"][g].stop) for g in panel_groups])

    # Guardrail 1: Run all 3 LLR modes (esm2_masked_llr, train_bg_mean, zero)!
    enc_esm = engine.encode_constructs(all_4c_chains, all_4c_sites, masked_llr_mode="esm2_masked_llr", recompute_l33=True)
    enc_bg = engine.encode_constructs(all_4c_chains, all_4c_sites, masked_llr_mode="train_bg_mean", recompute_l33=True)
    enc_zr = engine.encode_constructs(all_4c_chains, all_4c_sites, masked_llr_mode="zero", recompute_l33=True)

    dec_esm_4 = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, enc_esm, sc_ctx["rna_z"][p_rows], sc_ctx["priors"][p_rows], sc_ctx["group_ids"][p_rows], apply_sty_gate=True)
    dec_bg_4 = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, enc_bg, sc_ctx["rna_z"][p_rows], sc_ctx["priors"][p_rows], sc_ctx["group_ids"][p_rows], apply_sty_gate=True)
    dec_zr_4 = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, enc_zr, sc_ctx["rna_z"][p_rows], sc_ctx["priors"][p_rows], sc_ctx["group_ids"][p_rows], apply_sty_gate=True)

    df_4c = pd.DataFrame(meta_4c)
    cur = 0
    for gn in panel_groups:
        sl = sc_ctx["slices"][gn]
        nc = sl.stop - sl.start
        df_4c[f"zs_esmLLR_{gn}"] = dec_esm_4["zs"][cur : cur + nc].mean(axis=0)
        df_4c[f"candA_esmLLR_{gn}"] = dec_esm_4["candA"][cur : cur + nc].mean(axis=0)
        df_4c[f"candB_esmLLR_{gn}"] = dec_esm_4["candB"][cur : cur + nc].mean(axis=0)
        df_4c[f"candAB_esmLLR_{gn}"] = dec_esm_4["candAB"][cur : cur + nc].mean(axis=0)
        df_4c[f"candAB_bgLLR_{gn}"] = dec_bg_4["candAB"][cur : cur + nc].mean(axis=0)
        df_4c[f"candAB_zeroLLR_{gn}"] = dec_zr_4["candAB"][cur : cur + nc].mean(axis=0)
        cur += nc

    # Guardrail 2: Receptor-stratified (Ser/Thr vs Tyr) 512-site human catalogue reference percentiles (0..100%)!
    st_cat_all = [i for i, k in enumerate(engine.site_keys_cat) if k.split(":")[1][0] in ("S", "T")]
    ty_cat_all = [i for i, k in enumerate(engine.site_keys_cat) if k.split(":")[1][0] == "Y"]
    ref_st_256 = np.array(st_cat_all, dtype=np.int64)[np.linspace(0, len(st_cat_all) - 1, 256, dtype=np.int64)]
    ref_ty_256 = np.array(ty_cat_all, dtype=np.int64)[np.linspace(0, len(ty_cat_all) - 1, 256, dtype=np.int64)]
    ref_cat_512 = np.concatenate([ref_st_256, ref_ty_256])
    ref_pack = {
        "nloc": engine.ds.local_site_feat[ref_cat_512, :501],
        "nint": engine.ds.intra_site_feat[ref_cat_512, :501],
        "pctx": engine.ds.parent_ctx_feat[engine.cat_pids[ref_cat_512]],
        "esm2_z": ((np.nan_to_num(np.asarray(engine.wt_l22_mm[ref_cat_512], dtype=np.float32), nan=0.0) - engine.mu_l22[None, :]) / engine.sd_l22[None, :]).astype(np.float32),
        "local_pids": np.arange(len(ref_cat_512), dtype=np.int64),
        "sty_gate": np.ones(len(ref_cat_512), dtype=np.float32),
    }
    dec_ref = decode_four_models_single(engine, cand_a, candB_models, candB_scales, head_ab, ref_pack, sc_ctx["rna_z"][p_rows], sc_ctx["priors"][p_rows], sc_ctx["group_ids"][p_rows], apply_sty_gate=False)

    is_tyr_q = (df_4c["aa_actual"] == "Y").to_numpy(bool)
    is_sty_q = df_4c["aa_actual"].isin(["S", "T", "Y"]).to_numpy(bool)
    cur = 0
    for gn in panel_groups:
        sl = sc_ctx["slices"][gn]
        nc = sl.stop - sl.start
        ref_mean_g = dec_ref["candAB"][cur : cur + nc].mean(axis=0)
        bg_st = np.sort(ref_mean_g[:256])
        bg_ty = np.sort(ref_mean_g[256:])
        vals = df_4c[f"candAB_esmLLR_{gn}"].to_numpy(np.float64)
        pct_st = np.searchsorted(bg_st, vals, side="right") / len(bg_st) * 100.0
        pct_ty = np.searchsorted(bg_ty, vals, side="right") / len(bg_ty) * 100.0
        df_4c[f"pctRisk_{gn}"] = np.where(~is_sty_q, 0.0, np.where(is_tyr_q, pct_ty, pct_st))
        cur += nc

    df_4c.to_csv(results_dir / "PHASE4C_CART_DENOVO_AND_ORGAN_RISK_ATLAS.tsv", sep="\t", index=False)

    # CAR-T construct-level integrated signaling load across all 4 models (summing ONLY active tyrosine contributions > dead floor!)
    cart_sub = df_4c[df_4c["family"] == "CAR_T"].copy()
    dead_sub = cart_sub[cart_sub["construct"] == "CAR20_Dead_AllY2F_NegCtrl"]
    floors = {}
    for col_m in [
        "zs_esmLLR_tcell_activated_effector",
        "candA_esmLLR_tcell_activated_effector",
        "candB_esmLLR_tcell_activated_effector",
        "candAB_esmLLR_tcell_activated_effector",
        "candAB_esmLLR_tcell_exhausted_tumor",
    ]:
        floors[col_m] = float(dead_sub[col_m].max()) if len(dead_sub) else -1.20

    cart_rows_agg = []
    for cname, grp in cart_sub.groupby("construct", sort=False):
        act_m = (grp["aa_actual"] == "Y").to_numpy(bool)
        row_c = {
            "construct": cname,
            "n_tyrosines": int(act_m.sum()),
            "act_tcell_load_zs": float(np.sum(np.where(act_m, np.maximum(0.0, grp["zs_esmLLR_tcell_activated_effector"] - floors["zs_esmLLR_tcell_activated_effector"]), 0.0))),
            "act_tcell_load_candA": float(np.sum(np.where(act_m, np.maximum(0.0, grp["candA_esmLLR_tcell_activated_effector"] - floors["candA_esmLLR_tcell_activated_effector"]), 0.0))),
            "act_tcell_load_candB": float(np.sum(np.where(act_m, np.maximum(0.0, grp["candB_esmLLR_tcell_activated_effector"] - floors["candB_esmLLR_tcell_activated_effector"]), 0.0))),
            "act_tcell_load_candAB": float(np.sum(np.where(act_m, np.maximum(0.0, grp["candAB_esmLLR_tcell_activated_effector"] - floors["candAB_esmLLR_tcell_activated_effector"]), 0.0))),
            "exh_tcell_load_candAB": float(np.sum(np.where(act_m, np.maximum(0.0, grp["candAB_esmLLR_tcell_exhausted_tumor"] - floors["candAB_esmLLR_tcell_exhausted_tumor"]), 0.0))),
            "heart_offtarget_pct": float(grp.loc[act_m, "pctRisk_organ_heart_normal"].mean()) if act_m.any() else 0.0,
            "brain_offtarget_pct": float(grp.loc[act_m, "pctRisk_organ_brain_normal"].mean()) if act_m.any() else 0.0,
            "liver_offtarget_pct": float(grp.loc[act_m, "pctRisk_organ_liver_normal"].mean()) if act_m.any() else 0.0,
        }
        cart_rows_agg.append(row_c)
    cart_load = pd.DataFrame(cart_rows_agg)
    cart_load["within_act_tcell_rank"] = cart_load["act_tcell_load_candAB"].rank(ascending=False, method="min").astype(int)
    cart_load = cart_load.sort_values(["within_act_tcell_rank", "construct"])
    cart_load.to_csv(results_dir / "PHASE4C_CART_CONSTRUCT_RANKING.tsv", sep="\t", index=False)

    rho_bg, _ = stats.spearmanr(df_4c["candAB_esmLLR_tcell_activated_effector"], df_4c["candAB_bgLLR_tcell_activated_effector"])
    rho_zr, _ = stats.spearmanr(df_4c["candAB_esmLLR_tcell_activated_effector"], df_4c["candAB_zeroLLR_tcell_activated_effector"])

    dn_sub = df_4c[df_4c["family"] == "DeNovo_Scaffold"].copy()
    y_dn = (dn_sub["category"] == "surface_cognate").to_numpy(int)
    auroc_dn = {}
    if len(np.unique(y_dn)) == 2:
        act_ctxs = ["tcell_activated_effector", "ctx_high_CDK_mitotic", "ctx_high_PI3K_AKT", "ctx_high_MTOR_CK2"]
        for m_nm in ("zs", "candA", "candB", "candAB"):
            s_vec = dn_sub[[f"{m_nm}_esmLLR_{c}" for c in act_ctxs]].max(axis=1).to_numpy()
            auroc_dn[m_nm] = round(float(roc_auc_score(y_dn, s_vec)), 4)

    c_map_ab = cart_load.set_index("construct")["act_tcell_load_candAB"].to_dict()
    n_y_map = cart_load.set_index("construct")["n_tyrosines"].to_dict()
    rho_tyr, _ = stats.spearmanr(cart_load["n_tyrosines"], cart_load["act_tcell_load_candAB"])

    summary["exp_4c_synthetic_cart_and_denovo"] = {
        "n_cart_constructs": int(len(cart_load)),
        "n_denovo_scaffolds": int(len(dn_sub)),
        "cd3z_itam_positions_fixed": CD3Z_ITAM_POS,
        "guardrail1_esm_vs_trainbg_spearman_rho": round(float(rho_bg), 4),
        "guardrail1_esm_vs_zero_spearman_rho": round(float(rho_zr), 4),
        "cart_tyrosine_dosage_spearman_rho": round(float(rho_tyr), 4),
        "cart_n_tyrosines_1stGen_CD3z": int(n_y_map.get("CAR01_1stGen_CD3z", 0)),
        "cart_n_tyrosines_1XX_Feucht2019": int(n_y_map.get("CAR02_1XX_Calibrated_Feucht2019", 0)),
        "cart_load_3rdGen_CD28_41BB_z_candAB": round(float(c_map_ab.get("CAR14_3rdGen_CD28_41BB_CD3z", 0.0)), 4),
        "cart_load_2ndGen_CD28_z_candAB": round(float(c_map_ab.get("CAR08_2ndGen_CD28_CD3z", 0.0)), 4),
        "cart_load_1stGen_CD3z_candAB": round(float(c_map_ab.get("CAR01_1stGen_CD3z", 0.0)), 4),
        "cart_load_12X_ProximalMid_candAB": round(float(c_map_ab.get("CAR05_12X_ProximalMid", 0.0)), 4),
        "cart_load_1XX_calibrated_Feucht2019_candAB": round(float(c_map_ab.get("CAR02_1XX_Calibrated_Feucht2019", 0.0)), 4),
        "cart_load_Dead_AllY2F_ctrl_candAB": round(float(c_map_ab.get("CAR20_Dead_AllY2F_NegCtrl", 0.0)), 4),
        "denovo_surface_vs_neg_auroc_zeroshot": auroc_dn.get("zs"),
        "denovo_surface_vs_neg_auroc_candA": auroc_dn.get("candA"),
        "denovo_surface_vs_neg_auroc_candB": auroc_dn.get("candB"),
        "denovo_surface_vs_neg_auroc_candAB": auroc_dn.get("candAB"),
        "denovo_surface_mean_organ_pct_target_active_candAB": round(float(dn_sub[dn_sub["category"] == "surface_cognate"][["pctRisk_tcell_activated_effector", "pctRisk_ctx_high_CDK_mitotic", "pctRisk_ctx_high_PI3K_AKT", "pctRisk_ctx_high_MTOR_CK2"]].max(axis=1).mean()), 2),
        "denovo_surface_mean_organ_pct_act_tcell_candAB": round(float(dn_sub[dn_sub["category"] == "surface_cognate"]["pctRisk_tcell_activated_effector"].mean()), 2),
        "denovo_surface_mean_organ_pct_heart_normal_candAB": round(float(dn_sub[dn_sub["category"] == "surface_cognate"]["pctRisk_organ_heart_normal"].mean()), 2),
        "denovo_buried_mean_organ_pct_act_tcell_candAB": round(float(dn_sub[dn_sub["category"] == "buried_core_neg_ctrl"]["pctRisk_tcell_activated_effector"].mean()), 2),
        "denovo_scrambled_mean_organ_pct_act_tcell_candAB": round(float(dn_sub[dn_sub["category"] == "scrambled_motif_neg_ctrl"]["pctRisk_tcell_activated_effector"].mean()), 2),
    }

    summary["elapsed_s"] = round(time.time() - t0, 2)
    (results_dir / "phase4_exogenous_denovo_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[Phase-4 Four-Model Exogenous & De Novo] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("EXP_SMOKE") == "1"

    extra_f = [SC_COMPACT_NPZ, TCGA_COMPACT_NPZ, CLIN_FUS_NPZ, RPPA_AB_SITES_TSV, ALK_SD01, ALK_SD02, DECRYPTM_SITES]
    models_dir = EXP_ROOT / "models"
    for ck in ("candidate_A_stage34_adapter.pt", "candidate_B_stage2_film_refined.pt", "candidate_AB_unified.pt"):
        if (models_dir / ck).is_file():
            extra_f.append(models_dir / ck)

    if smoke:
        n_tr = touch_core_v2_files(WS, extra_f)
        (args.out / "metrics.json").write_text(json.dumps({"smoke_ok": 1, "files_traced": n_tr}))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, proj, models = load_frozen_v2_ensemble(device, smoke=smoke)
    engine = ArbitrarySiteEngine(ds, models, device, smoke=smoke)
    if (models_dir / "candidate_AB_unified.pt").is_file() and (models_dir / "candidate_A_stage34_adapter.pt").is_file():
        cand_a, _, candB_models, candB_scales, head_ab = load_saved_four_models(engine, models_dir)
    else:
        cand_a, _, candB_models, candB_scales, head_ab, _ = train_or_load_four_models(engine, models_dir, EXP_ROOT / "results")

    sc_ctx = load_sc_compact(proj, smoke=smoke)
    res = run_phase4_suite(engine, cand_a, candB_models, candB_scales, head_ab, proj, sc_ctx, EXP_ROOT / "results")
    flat = {
        "viral_auroc_candAB": res["exp_4a_sars_cov2_viral"]["auroc_candidate_AB"],
        "denovo_auroc_candAB": res["exp_4c_synthetic_cart_and_denovo"]["denovo_surface_vs_neg_auroc_candAB"] or 0.0,
        "guardrail1_rho": res["exp_4c_synthetic_cart_and_denovo"]["guardrail1_esm_vs_trainbg_spearman_rho"],
    }
    for d in (EXP_ROOT / "models", EXP_ROOT / "results"):
        if d.is_dir():
            sub_out = args.out / d.name
            sub_out.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                if f.is_file():
                    shutil.copy2(f, sub_out / f.name)
    (args.out / "metrics.json").write_text(json.dumps(flat, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
