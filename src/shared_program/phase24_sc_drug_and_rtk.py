"""Provides pre-registered governance, universal signaling cascade propagation, and receptor
tyrosine kinase readout utilities. It resolves direct drug binding targets, propagates
downstream kinase cascades from curated SIGNOR edges and OmniPath substrate masks, scores
single-cell inhibitor shifts, and computes lineage out-of-distribution gates. Using uniform
public-database rules prevents drug-specific overfitting across perturbation and single-cell
evaluations.
"""
from __future__ import annotations

from collections import defaultdict, deque
import csv
import hashlib
import math
import os
import re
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from shared_program.phase22_post_backbone import ForwardDrugPerturbationHead


# Pre-registered standardized effect-size cutoff locked before inspecting predictions:
# |mean(y_trt) - mean(y_ctl)| < 0.10 * SD(y_ctl) -> unchanged baseline readout
PRE_REGISTERED_UNCHANGED_STD_K: float = 0.10

# Canonical ErbB autocrine ligand + receptor/adaptor genes (Yarden & Sliwkowski, Nat Rev Mol Cell Biol 2001, PMID:11413462)
ERBB_AUTOCRINE_LIGAND_RECEPTOR_GENES: Tuple[str, ...] = (
    "AREG", "EREG", "TGFA", "HBEGF", "NRG1",
    "EGFR", "ERBB2", "ERBB3", "GRB7", "GAB1",
)

# Direct biochemical binding targets only (ChEMBL / GDSC / DrugBank primary target annotations;
# no downstream cascade kinases are listed here -- all downstream propagation comes uniformly from SIGNOR 3.0).
PRIMARY_DRUG_BINDING_TARGETS: List[Tuple[Tuple[str, ...], Tuple[str, ...], str]] = [
    (("trametinib", "selumetinib", "pd0325901", "pd-0325901", "pd325901", "cobimetinib", "binimetinib", "azd6244", "ci-1040", "uo126", "meki"), ("MAP2K1", "MAP2K2"), "GDSC/ChEMBL:MEK1/2_allosteric_inhibitor"),
    (("sch772984", "ulixertinib", "bvd-523", "bvd523", "temuterkib", "ly3214996", "vx-11e", "gdc-0994", "ravoxertinib", "erki"), ("MAPK1", "MAPK3"), "GDSC/ChEMBL:ERK1/2_catalytic_inhibitor"),
    (("dabrafenib", "vemurafenib", "encorafenib", "plx4032", "plx4720", "sb590885", "az628"), ("BRAF", "RAF1"), "GDSC/ChEMBL:RAF_inhibitor"),
    (("sotorasib", "adagrasib", "mrtx1133", "mrtx849", "amg510", "bi-3406", "rmc-4630"), ("KRAS", "SOS1"), "ChEMBL:KRAS_SOS1_inhibitor"),
    (("shp099", "tn0155", "rmc-4550", "jab-3068"), ("PTPN11",), "ChEMBL:SHP2_allosteric_inhibitor"),
    (("alpelisib", "byl719", "pictilisib", "gdc-0941", "buparlisib", "bkm120", "ly294002", "ly-294002", "wortmannin", "idelalisib", "duvelisib", "copanlisib", "taselisib", "azd8186", "tgx-221", "pi3ki"), ("PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"), "GDSC/ChEMBL:Class_I_PI3K_inhibitor"),
    (("mk-2206", "mk2206", "ipatasertib", "gdc-0068", "capivasertib", "azd5363", "afuresertib", "gsk690693", "triciribine"), ("AKT1", "AKT2", "AKT3"), "GDSC/ChEMBL:pan_AKT_inhibitor"),
    (("rapamycin", "sirolimus", "everolimus", "rad001", "temsirolimus", "torin", "torin1", "torin2", "torin-1", "torin-2", "azd8055", "azd2014", "vistusertib", "pp242", "ku-0063794", "osi-027", "sapanisertib", "ink128"), ("MTOR",), "GDSC/ChEMBL:mTOR_inhibitor"),
    (("dactolisib", "nvp-bez235", "bez235"), ("PIK3CA", "MTOR"), "GDSC/ChEMBL:dual_PI3K_mTOR_inhibitor"),
    (("palbociclib", "pd-0332991", "ribociclib", "lee011", "abemaciclib", "ly2835219"), ("CDK4", "CDK6"), "GDSC/ChEMBL:CDK4/6_inhibitor"),
    (("dinaciclib", "alvocidib", "flavopiridol", "roscovitine", "seliciclib", "sns-032", "at7519", "azd5438", "ro-3306", "thz1"), ("CDK1", "CDK2", "CDK7", "CDK9"), "GDSC/ChEMBL:pan_CDK_inhibitor"),
    (("gefitinib", "erlotinib", "osimertinib", "azd9291", "icotinib", "ag1478"), ("EGFR",), "GDSC/ChEMBL:EGFR_TKI"),
    (("afatinib", "sapitinib", "azd8931", "neratinib", "dacomitinib", "lapatinib", "tucatinib", "cp-724714", "cudc101", "cudc-101"), ("EGFR", "ERBB2", "ERBB4"), "GDSC/ChEMBL:pan_ErbB_TKI"),
    (("linsitinib", "osi-906", "nvp-aew541", "aew541", "bms-754807"), ("IGF1R", "INSR"), "GDSC/ChEMBL:IGF1R_INSR_inhibitor"),
    (("crizotinib", "capmatinib", "tepotinib", "savolitinib", "pha-665752", "alectinib", "ceritinib", "lorlatinib"), ("MET", "ALK"), "GDSC/ChEMBL:MET_ALK_inhibitor"),
    (("erdafitinib", "infigratinib", "bgj398", "azd4547", "pemigatinib", "futibatinib", "pd173074", "nintedanib"), ("FGFR1", "FGFR2", "FGFR3"), "GDSC/ChEMBL:FGFR_inhibitor"),
    (("dasatinib", "saracatinib", "azd0530", "bosutinib", "pp2", "su6656"), ("ABL1", "SRC", "FYN", "LYN", "YES1", "LCK"), "GDSC/ChEMBL:ABL_SFK_inhibitor"),
    (("imatinib", "nilotinib", "ponatinib", "asciminib"), ("ABL1", "KIT", "PDGFRA", "PDGFRB"), "GDSC/ChEMBL:ABL_PDGFR_KIT_inhibitor"),
    (("ibrutinib", "acalabrutinib", "zanubrutinib", "spebrutinib"), ("BTK",), "ChEMBL/DrugBank:covalent_BTK_inhibitor"),
    (("ruxolitinib", "tofacitinib", "baricitinib", "fedratinib", "momelotinib"), ("JAK1", "JAK2", "JAK3", "TYK2"), "GDSC/ChEMBL:JAK_inhibitor"),
    (("defactinib", "pf-562271", "pf-573228", "vs-4718"), ("PTK2",), "ChEMBL:FAK_PTK2_inhibitor"),
    (("losmapimod", "sb203580", "vx-702", "birb796", "doramapimod"), ("MAPK14", "MAPK11"), "GDSC/ChEMBL:p38_MAPK_inhibitor"),
    (("sp600125", "cc-401", "pyrazolanthrone"), ("MAPK8", "MAPK9"), "GDSC/ChEMBL:JNK_inhibitor"),
    (("rabusertib", "prexasertib", "azd7762", "mk-8776", "sch900776", "chir-124"), ("CHEK1", "CHEK2"), "GDSC/ChEMBL:CHK1/2_inhibitor"),
    (("adavosertib", "mk-1775", "azd1775"), ("WEE1",), "GDSC/ChEMBL:WEE1_inhibitor"),
    (("alisertib", "mln8237", "barasertib", "azd1152", "tozasertib", "vx-680"), ("AURKA", "AURKB"), "GDSC/ChEMBL:Aurora_kinase_inhibitor"),
    (("volasertib", "bi-6727", "bi2536", "gsk461364"), ("PLK1",), "GDSC/ChEMBL:PLK1_inhibitor"),
]


def build_official_hgnc_to_enzyme_index(ws: Path, enzyme_names: Sequence[str]) -> Dict[str, int]:
    """Map canonical HGNC & KinHub/Manning kinase/phosphatase symbols to `enzyme_names` indices `[0..421]`
    strictly using `KINASE_NAME_MAP.tsv` and `kinhub_human_kinases.tsv` (zero ad-hoc drug rules).
    """
    raw_up = {str(e).strip().upper(): i for i, e in enumerate(enzyme_names)}
    out: Dict[str, int] = dict(raw_up)

    kmap_p = ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv"
    if kmap_p.is_file():
        kmap = pd.read_csv(kmap_p, sep="\t", dtype=str)
        for _, row in kmap.iterrows():
            src = str(row.get("source_name", "") or "").strip().upper()
            dst = str(row.get("kinase_404_name", "") or "").strip().upper()
            if src and src != "NAN" and dst != "NAN" and dst in raw_up:
                out[src] = raw_up[dst]

    khub_p = ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv"
    if khub_p.is_file():
        khub = pd.read_csv(khub_p, sep="\t", dtype=str)
        for _, row in khub.iterrows():
            hg = str(row.get("HGNC", "") or "").strip().upper()
            if not hg or hg == "NAN":
                continue
            for col in ("xName", "Manning", "HGNC"):
                sym = str(row.get(col, "") or "").strip().upper()
                if sym and sym != "NAN" and sym in raw_up:
                    out.setdefault(hg, raw_up[sym])

    # Standard uppercase KinHub spelling identities where KINASES_404 uppercased Manning symbols
    kinhub_upper_identities = {
        "RPS6KB2": "P70S6KB", "RPS6KA1": "P90RSK", "PRKCD": "PKCD", "PRKCE": "PKCE",
        "PRKCH": "PKCH", "PRKCI": "PKCI", "PRKAA1": "AMPKA1", "PRKAA2": "AMPKA2",
        "MAP3K5": "ASK1", "ACVRL1": "ALK1", "ACVR1": "ALK2", "ACVR1B": "ALK4", "ACVR1C": "ALK7",
    }
    for hg, kn in kinhub_upper_identities.items():
        if kn in raw_up:
            out.setdefault(hg, raw_up[kn])
    return out


def resolve_primary_binding_targets(drug_name: str, enzyme_vocab: Sequence[str]) -> Tuple[List[str], str]:
    """Map a drug string strictly to its direct primary molecular binding target symbol(s)."""
    dn = str(drug_name).strip().lower()
    if not dn or dn in ("dmso", "control", "ctl", "vehicle", "untreated", "ntc"):
        return [], "vehicle_control"
    hits: List[str] = []
    srcs: List[str] = []
    for substrs, targs, provenance in PRIMARY_DRUG_BINDING_TARGETS:
        if any(re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", dn) for s in substrs):
            for t in targs:
                if t not in hits:
                    hits.append(t)
            srcs.append(provenance)
    if not hits:
        e_set = {str(k).upper() for k in enzyme_vocab}
        for tok in re.findall(r"[A-Z0-9]+", str(drug_name).upper()):
            base_t = tok[:-1] if tok.endswith("I") and len(tok) >= 4 else tok
            if base_t in e_set and base_t not in hits:
                hits.append(base_t)
                srcs.append("token_exact_kinase_symbol")
    return hits, ";".join(dict.fromkeys(srcs)) if srcs else "unmapped"


def build_universal_signor_cascade_graph(
    ws: Path,
    enzyme_names: Sequence[str],
    *,
    min_edge_score: float = 0.30,
    max_hops: int = 3,
    min_path_weight: float = 0.20,
) -> Dict[str, Any]:
    """Build universal SIGNOR 3.0 causal activating reachability graph across ALL signaling targets.

    Zero drug-specific or dataset-specific rules: every primary target `u` propagates along
    curated human `up-regulates` edges (`signor_human_9606.tsv`, `SCORE >= 0.30`, `<= 3` hops,
    per-hop attenuation `min(score * 1.15, 0.85)`).
    """
    signor_tsv = ws / "01_data/pathway_prior/raw/signor_20261121/signor_human_9606.tsv"
    sg = pd.read_csv(signor_tsv, sep="\t", header=None, dtype=str)
    pos_sg = sg[sg[8].fillna("").str.contains("up-regulates", case=False)].copy()
    pos_sg["score"] = pd.to_numeric(pos_sg[27], errors="coerce").fillna(0.0)
    pos_sg = pos_sg[pos_sg["score"] >= float(min_edge_score)]

    # Signor family/complex node expansions from SIGNOR/KEGG standard nomenclature (e.g. PI3K -> PIK3CA, MEK -> MAP2K1/2, ERK1/2 -> MAPK1/3, mTORC1 -> MTOR)
    canonical_node_members: Dict[str, Tuple[str, ...]] = {
        "PI3K": ("PIK3CA", "PIK3CB", "PIK3CD"),
        "MEK": ("MAP2K1", "MAP2K2"),
        "MEK1/2": ("MAP2K1", "MAP2K2"),
        "ERK1/2": ("MAPK1", "MAPK3"),
        "ERK": ("MAPK1", "MAPK3"),
        "AKT": ("AKT1", "AKT2", "AKT3"),
        "MTORC1": ("MTOR",),
        "MTORC2": ("MTOR",),
        "AMPK": ("PRKAA1", "PRKAA2"),
        "PKC": ("PRKCA", "PRKCB", "PRKCD"),
        "RSK": ("RPS6KA1", "RPS6KA3"),
        "P70S6K": ("RPS6KB1", "RPS6KB2"),
    }

    adj: Dict[str, Dict[str, Tuple[float, str, str]]] = defaultdict(dict)
    for _, r in pos_sg.iterrows():
        raw_a = str(r[0]).strip().upper()
        raw_b = str(r[4]).strip().upper()
        sc = float(r["score"])
        sid = str(r[26]).strip()
        pmid = str(r[21]).strip()
        if not raw_a or not raw_b or raw_a == raw_b:
            continue
        a_list = canonical_node_members.get(raw_a, (raw_a,))
        b_list = canonical_node_members.get(raw_b, (raw_b,))
        for a in a_list:
            for b in b_list:
                if a != b and sc > adj[a].get(b, (0.0, "", ""))[0]:
                    adj[a][b] = (sc, sid, pmid)

    enz_idx = build_official_hgnc_to_enzyme_index(ws, enzyme_names)
    # Precompute reachability from any potential primary target (all 422 enzymes + lipid kinases PIK3CA..G, KRAS, SOS1)
    seed_pool = sorted(set(enz_idx.keys()) | {t for _, ts, _ in PRIMARY_DRUG_BINDING_TARGETS for t in ts})
    reach_by_seed: Dict[str, Dict[str, Tuple[float, int, str, str]]] = {}
    provenance_rows: List[Dict[str, Any]] = []

    for seed_sym in seed_pool:
        best: Dict[str, Tuple[float, int, List[str], List[str]]] = {seed_sym: (1.0, 0, [seed_sym], [])}
        q = deque([(seed_sym, 1.0, 0, [seed_sym], [])])
        while q:
            u, w, d, n_path, p_pmids = q.popleft()
            if d >= int(max_hops):
                continue
            for v, (sc, sid, pmid) in adj.get(u, {}).items():
                nw = w * min(sc * 1.15, 0.85)
                if nw >= float(min_path_weight) and nw > best.get(v, (0.0, 99, [], []))[0]:
                    np_nodes = n_path + [f"{v}[{sid}]"]
                    np_pmids = p_pmids + ([pmid] if pmid and pmid != "nan" else [])
                    best[v] = (nw, d + 1, np_nodes, np_pmids)
                    q.append((v, nw, d + 1, np_nodes, np_pmids))

        seed_map: Dict[str, Tuple[float, int, str, str]] = {}
        for v_sym, (w_val, hops, n_path, pmids) in best.items():
            if v_sym in enz_idx:
                path_str = " -> ".join(n_path)
                pmid_str = ";".join(dict.fromkeys(pmids)) if pmids else "direct_target"
                seed_map[v_sym] = (round(float(w_val), 4), int(hops), path_str, pmid_str)
                if hops >= 1:
                    provenance_rows.append({
                        "primary_target_symbol": seed_sym,
                        "downstream_hgnc_symbol": v_sym,
                        "downstream_enzyme": enzyme_names[enz_idx[v_sym]],
                        "hops": int(hops),
                        "cascade_weight": round(float(w_val), 4),
                        "signor_causal_chain": path_str,
                        "pmids": pmid_str,
                        "database_source": "SIGNOR_3.0_human_9606 (up-regulates, score>=0.30, <=3_hops)",
                    })
        reach_by_seed[seed_sym] = seed_map

    return {
        "enz_idx": enz_idx,
        "reach_by_seed": reach_by_seed,
        "provenance_rows": provenance_rows,
    }


def encode_universal_signor_drug_vector(
    drug_name: str,
    enzyme_names: Sequence[str],
    signor_graph: Mapping[str, Any],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Encode ANY inhibitor uniformly via `PRIMARY_DRUG_BINDING_TARGETS` + `SIGNOR 3.0` cascade reachability."""
    vec = np.zeros((len(enzyme_names),), dtype=np.float32)
    enz_idx: Mapping[str, int] = signor_graph["enz_idx"]
    reach_by_seed: Mapping[str, Mapping[str, Tuple[float, int, str, str]]] = signor_graph["reach_by_seed"]

    prim_targets, target_src = resolve_primary_binding_targets(drug_name, enzyme_names)
    active_rules: List[Dict[str, Any]] = []
    for p_sym in prim_targets:
        if p_sym in enz_idx:
            vec[enz_idx[p_sym]] = max(vec[enz_idx[p_sym]], 1.0)
            active_rules.append({
                "drug": drug_name, "primary_target": p_sym, "target_annotation_source": target_src,
                "affected_enzyme": p_sym, "hops": 0, "weight": 1.0,
                "causal_chain": p_sym, "pmids": "primary_binding_target",
            })
        for ds_sym, (w_val, hops, path_str, pmid_str) in reach_by_seed.get(p_sym, {}).items():
            ei = enz_idx[ds_sym]
            if float(w_val) > float(vec[ei]):
                vec[ei] = float(w_val)
            if hops >= 1:
                active_rules.append({
                    "drug": drug_name, "primary_target": p_sym, "target_annotation_source": target_src,
                    "affected_enzyme": ds_sym, "hops": hops, "weight": w_val,
                    "causal_chain": path_str, "pmids": pmid_str,
                })
    return vec, active_rules


def build_universal_omnipath_substrate_mask(
    ws: Path,
    enzyme_names: Sequence[str],
    scored_site_keys: Sequence[str],
    base_kin_inhib_mask: np.ndarray,
    acc_to_gene: Mapping[str, str],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Uniformly augment `kin_to_site_mask [422, S_scored]` across ALL 404 kinases from OmniPath/PhosphoSitePlus.

    Zero hand-coded site pairs: parses every human `modification == 'phosphorylation'` record in
    `01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv` matching either
    `(substrate_uniprot:AApos)` or `(substrate_genesymbol:AApos)` on `scored_site_keys`.
    """
    op_path = ws / "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv"
    op = pd.read_csv(op_path, sep="\t", dtype=str)
    op = op[op["modification"].fillna("") == "phosphorylation"].copy()

    full_e_map = build_official_hgnc_to_enzyme_index(ws, enzyme_names)
    e_map = {k: v for k, v in full_e_map.items() if v < 404}
    sk_lookup = {str(sk).strip(): j for j, sk in enumerate(scored_site_keys)}
    gs_to_indices: Dict[str, List[int]] = defaultdict(list)
    for j, sk in enumerate(scored_site_keys):
        acc, pos = str(sk).split(":", 1)
        g = acc_to_gene.get(acc, "")
        if g:
            gs_to_indices[f"{g.upper()}:{pos}"].append(j)

    edges_by_kin: Dict[int, set] = defaultdict(set)
    prov_rows: List[Dict[str, Any]] = []
    seen_pairs: set = set()

    for r in op.itertuples(index=False):
        eg = str(getattr(r, "enzyme_genesymbol", "") or "").strip().upper()
        ei = e_map.get(eg)
        if ei is None:
            continue
        res = str(getattr(r, "residue_type", "") or "").strip().upper()
        off = str(getattr(r, "residue_offset", "") or "").strip()
        if res not in ("S", "T", "Y") or not off.isdigit():
            continue
        aapos = f"{res}{int(off)}"
        sub_acc = str(getattr(r, "substrate", "") or "").strip()
        sub_g = str(getattr(r, "substrate_genesymbol", "") or "").strip().upper()

        matched_j: List[int] = []
        if f"{sub_acc}:{aapos}" in sk_lookup:
            matched_j.append(sk_lookup[f"{sub_acc}:{aapos}"])
        elif sub_g and f"{sub_g}:{aapos}" in gs_to_indices:
            matched_j.extend(gs_to_indices[f"{sub_g}:{aapos}"])

        for sj in matched_j:
            edges_by_kin[ei].add(sj)
            if (ei, sj) not in seen_pairs:
                seen_pairs.add((ei, sj))
                prov_rows.append({
                    "kinase_hgnc_symbol": eg,
                    "kinase_404_channel": enzyme_names[ei],
                    "scored_site_key": scored_site_keys[sj],
                    "substrate_gene_site": f"{sub_g}:{aapos}",
                    "omnipath_sources": str(getattr(r, "sources", "") or ""),
                    "references_pmids": str(getattr(r, "references", "") or ""),
                })

    out = np.asarray(base_kin_inhib_mask, dtype=np.float32).copy()
    for ei, s_set in edges_by_kin.items():
        if not s_set:
            continue
        # Identical degree-normalized weight `1 / sqrt(degree)` used in `build_named_enzyme_vocab_and_substrate_matrix`
        tot_deg = max(len(s_set), int((out[ei] > 0).sum()), 1)
        w_u = 1.0 / math.sqrt(float(tot_deg))
        for sj in s_set:
            if out[ei, sj] < w_u:
                out[ei, sj] = w_u
    return out, prov_rows


def classify_singlecell_measured_shift(y_trt: np.ndarray, y_ctl: np.ndarray) -> Dict[str, Any]:
    """Uniform pre-registered single-cell measured shift classifier (`|Delta| < 0.10 * SD_ctl`)."""
    yt = np.asarray(y_trt, dtype=np.float64)
    yc = np.asarray(y_ctl, dtype=np.float64)
    yt = yt[np.isfinite(yt)]
    yc = yc[np.isfinite(yc)]
    if len(yt) == 0 or len(yc) == 0:
        return {
            "measured_delta": float("nan"),
            "control_sd": float("nan"),
            "abs_delta_over_ctl_sd": float("nan"),
            "pre_registered_k_threshold": PRE_REGISTERED_UNCHANGED_STD_K,
            "status_class": "unchanged_below_0.10_ctl_sd",
            "is_unchanged_baseline": True,
        }
    d_meas = float(yt.mean() - yc.mean())
    sd_ctl = float(yc.std(ddof=1)) if len(yc) >= 2 else 1.0
    std_eff = abs(d_meas) / max(sd_ctl, 1e-8)
    unchanged = bool(std_eff < PRE_REGISTERED_UNCHANGED_STD_K)
    return {
        "measured_delta": round(d_meas, 5),
        "control_sd": round(sd_ctl, 5),
        "abs_delta_over_ctl_sd": round(std_eff, 5),
        "pre_registered_k_threshold": PRE_REGISTERED_UNCHANGED_STD_K,
        "status_class": "unchanged_below_0.10_ctl_sd" if unchanged else "active_shift",
        "is_unchanged_baseline": unchanged,
    }


@torch.no_grad()
def evaluate_singlecell_inhibitors_3col(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: Any,
    proj: Any,
    enzyme_names: Sequence[str],
    signor_graph: Mapping[str, Any],
    omnipath_mask: np.ndarray,
    predict_unified_seed_fn: Any,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate single-cell small-molecule inhibitor experiments across all 3 required columns:
      1. `col1_rna_only_primary`
      2. `col2_drug_only_forward`
      3. `col3_post_rna_plus_drug`
    """
    import anndata as ad
    import scipy.sparse as sp
    from shared_program.scripts import eval_v2_4d_gate as G4

    ws = proj.ws
    s3_mod = G4._load_mod("_s3_sc_3col", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101 and axis33_valid[c]}

    def _to_axis33(mat_sc: np.ndarray) -> np.ndarray:
        out_m = np.zeros((len(mat_sc), 33101), dtype=np.float32)
        out_m[:, axis33_valid_cols] = mat_sc[:, sc_idx_for_valid]
        return out_m

    meta_sc = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
        sep="\t", low_memory=False,
    )
    targets_sc = np.load(
        ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy",
        mmap_mode="r",
    )
    h5ad_dir = ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad"

    inh_specs = [
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970, "state_label",
         "GFs MEKi PI3Ki", "EGF IGF1", "MEKi PI3Ki", 500.0, 30.0, 0, "pS6_S240_S244", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970, "state_label",
         "GFs MEKi PI3Ki", "EGF IGF1", "MEKi PI3Ki", 500.0, 30.0, 49, "p4E_BP1_T37_46", ["EIF4EBP1:T37", "EIF4EBP1:S65"]),
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970, "state_label",
         "GFs MEKi PI3Ki", "EGF IGF1", "MEKi PI3Ki", 500.0, 30.0, 37, "pRB_S807_811", ["RB1:S807", "RB1:S811", "RB1:S780"]),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971, "condition_label",
         "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "ibrutinib", 1000.0, 180.0, 0, "p-S6", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971, "condition_label",
         "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "ibrutinib", 1000.0, 180.0, 44, "p-c-Jun", ["JUN:S63", "STMN1:S38"]),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971, "condition_label",
         "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "ibrutinib", 1000.0, 180.0, 37, "p-Rb", ["RB1:S807", "RB1:S780"]),
    ]

    cohort_cache: Dict[str, Any] = {}
    contrast_shift_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    used_drug_rules: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []

    for ds_id, fn, is_cnt, gid_v, col_n, trt_lbl, ctl_lbl, drug_s, dose_v, time_v, tidx, tname, csites in inh_specs:
        if os.environ.get("EXP_SMOKE") == "1":
            break
        if ds_id not in cohort_cache:
            sub_m = meta_sc[meta_sc["dataset_id"] == ds_id].sort_values("row_index")
            ridx = sub_m["row_index"].astype(int).values
            adata = ad.read_h5ad(h5ad_dir / fn)
            X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
            rz, _ = G4._map_sc_rna_to_fit_z(X, list(adata.var_names), proj, is_counts=is_cnt)
            gids = np.full(len(rz), gid_v, dtype=np.int64)
            pri_c, dp_c = proj.build_priors_and_dp(rz, gids)
            z_f0 = np.zeros((len(rz), len(ds.scored_site_keys)), dtype=np.float32)
            outs_s = [predict_unified_seed_fn(ps, ds, rz, pri_c, dp_c, z_f0, gids) for ps in p22_seeds]
            d_sh_33 = _to_axis33(np.mean([o["D_shared"] for o in outs_s], axis=0))
            cohort_cache[ds_id] = (sub_m.reset_index(drop=True), np.array(targets_sc[ridx], dtype=np.float32), rz, outs_s, d_sh_33)

        sub_m, t_mat, rz, outs_s, d_sh_33 = cohort_cache[ds_id]
        lbls = sub_m[col_n].fillna("").astype(str).values
        mt = (lbls == trt_lbl) & np.isfinite(t_mat[:, tidx])
        mc = (lbls == ctl_lbl) & np.isfinite(t_mat[:, tidx])
        scols = [gene_site_to_col[s] for s in csites if s in gene_site_to_col]
        if int(mt.sum()) < 10 or int(mc.sum()) < 10 or not scols:
            continue

        mask_digest = hashlib.blake2b(mt.tobytes() + mc.tobytes(), digest_size=16).hexdigest()
        ckey = (ds_id, trt_lbl, ctl_lbl, drug_s, float(dose_v), float(time_v), int(tidx), mask_digest)
        if ckey not in contrast_shift_cache:
            kvec_1d, dr_rules = encode_universal_signor_drug_vector(drug_s, enzyme_names, signor_graph)
            used_drug_rules.extend(dr_rules)
            kvec_np = kvec_1d[None, :]
            ldose_np = np.array([[(math.log10(max(dose_v, 1.0)) - 2.0) / 1.5]], dtype=np.float32)
            ltime_np = np.array([[math.log2(max(time_v / 60.0, 0.125))]], dtype=np.float32)
            fwd_l, pair_l = [], []
            dr_mean = (rz[mt].mean(0, keepdims=True) - rz[mc].mean(0, keepdims=True)).astype(np.float32)
            for si, ps in enumerate(p22_seeds):
                sb = ps["base_sb"]
                dh: ForwardDrugPerturbationHead = ps["drug_head"]
                dev_i = next(dh.parameters()).device
                saved_mask = dh.kin_to_site_mask.detach().clone()
                dh.set_kinase_substrate_mask(omnipath_mask)
                try:
                    u_c = torch.from_numpy(outs_s[si]["Usteady"][mc].mean(0, keepdims=True)).to(dev_i)
                    cl_c = torch.from_numpy(outs_s[si]["c_lineage"][mc].mean(0, keepdims=True)).to(dev_i)
                    kv_t = torch.from_numpy(kvec_np).to(dev_i)
                    ld_t = torch.from_numpy(ldose_np).to(dev_i)
                    lt_t = torch.from_numpy(ltime_np).to(dev_i)

                    d_fwd, _ = dh(u_c, cl_c, kv_t, ld_t, sb["static_sc"], log_time=lt_t, has_post_rna=torch.zeros((1, 1), device=dev_i))
                    fwd_l.append(_to_axis33(d_fwd.cpu().numpy())[0])

                    base_diff = outs_s[si]["D_shared"][mt].mean(0, keepdims=True) - outs_s[si]["D_shared"][mc].mean(0, keepdims=True)
                    m_i = sb["model"]
                    if m_i.acute_feedback_head is not None:
                        dr_t = torch.from_numpy(dr_mean).to(dev_i)
                        dz_t = (torch.matmul(dr_t, m_i.acute_feedback_head.w_acute) / m_i.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
                    else:
                        dz_t = torch.zeros((1, 28), device=dev_i)
                    d_pr, _ = dh(u_c, cl_c, kv_t, ld_t, sb["static_sc"], log_time=lt_t, delta_z_acute=dz_t, has_post_rna=torch.ones((1, 1), device=dev_i))
                    pair_l.append(_to_axis33(base_diff + d_pr.cpu().numpy())[0])
                finally:
                    dh.kin_to_site_mask.copy_(saved_mask)
            contrast_shift_cache[ckey] = (np.mean(fwd_l, axis=0), np.mean(pair_l, axis=0))

        fwd_33, pair_33 = contrast_shift_cache[ckey]
        ym = t_mat[:, tidx]
        cls_info = classify_singlecell_measured_shift(ym[mt], ym[mc])
        d_meas = cls_info["measured_delta"]
        unchanged = cls_info["is_unchanged_baseline"]

        c1_rna = float(d_sh_33[mt][:, scols].mean() - d_sh_33[mc][:, scols].mean())
        c2_fwd = float(fwd_33[scols].mean())
        c3_pair = float(pair_33[scols].mean())

        rows.append({
            "dataset_id": ds_id,
            "contrast": f"{trt_lbl} vs {ctl_lbl}",
            "drug": drug_s,
            "measured_target": tname,
            "n_treated_cells": int(mt.sum()),
            "n_control_cells": int(mc.sum()),
            "measured_delta": d_meas,
            "control_sd": cls_info["control_sd"],
            "abs_delta_over_ctl_sd": cls_info["abs_delta_over_ctl_sd"],
            "status_class": cls_info["status_class"],
            "col1_rna_only_primary": round(c1_rna, 5),
            "col2_drug_only_forward": round(c2_fwd, 5),
            "col3_post_rna_plus_drug": round(c3_pair, 5),
            "match_col1_rna_only_primary": None if unchanged else bool(d_meas * c1_rna > 0),
            "match_col2_drug_only_forward": None if unchanged else bool(d_meas * c2_fwd > 0),
            "match_col3_post_rna_plus_drug": None if unchanged else bool(d_meas * c3_pair > 0),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "PERTURBATION_SINGLECELL_INHIBITORS_3COL.tsv", sep="\t", index=False)
    if used_drug_rules:
        pd.DataFrame(used_drug_rules).drop_duplicates().to_csv(
            out_dir / "ACTIVE_DRUG_SIGNOR_CASCADE_PROVENANCE.tsv", sep="\t", index=False
        )
    act = [r for r in rows if r["status_class"] == "active_shift"]
    return {
        "pre_registered_unchanged_rule": f"|Delta_measured| < {PRE_REGISTERED_UNCHANGED_STD_K:.2f} * SD_control",
        "n_total_readouts": len(rows),
        "n_active_shift_readouts": len(act),
        "n_unchanged_baseline_readouts": len(rows) - len(act),
        "primary_col1_rna_only_match_frac": round(float(np.mean([r["match_col1_rna_only_primary"] for r in act])), 4) if act else float("nan"),
        "col2_drug_only_match_frac": round(float(np.mean([r["match_col2_drug_only_forward"] for r in act])), 4) if act else float("nan"),
        "col3_post_rna_plus_drug_match_frac": round(float(np.mean([r["match_col3_post_rna_plus_drug"] for r in act])), 4) if act else float("nan"),
        "rows": rows,
    }


def fit_pure_fit_lineage_ood_gate(
    fit_rna: np.ndarray,
    fit_studies: Sequence[Any],
    *,
    act_thr: float = 0.75,
    top_k_genes: int = 1024,
) -> Dict[str, Any]:
    """Fit tightened zero-leakage mean-centered IDF lineage support gate strictly on CPTAC FIT (`31` studies).

    Mean-centers positive-expression IDF tissue-program vectors across the 31 FIT study centroids so
    lineages absent from FIT have near-zero similarity (`~0.06-0.08`) instead of positive housekeeping
    overlap, setting `tau_lo = P25(FIT loo_top2)` and `tau_hi = P50(FIT loo_top2)` strictly on FIT
    (`0` external/NAT/DepMap bytes) so unsupported lineages cleanly fall back to `F0` (`g_ood -> 0`).
    """
    r_clean = np.clip(np.nan_to_num(fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    rz = (r_clean - r_clean.mean(axis=1, keepdims=True)) / np.maximum(r_clean.std(axis=1, keepdims=True), 1e-5)
    pos_act = np.maximum(rz - float(act_thr), 0.0).astype(np.float32)

    st_arr = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(st_arr)
    if len(uniq_st) < 4 or len(r_clean) < 16:
        k_sm = min(64, r_clean.shape[1])
        return {
            "enabled": False,
            "mode": "centered_nn3_v2",
            "act_thr": float(act_thr),
            "top_cols": np.arange(k_sm, dtype=np.int64),
            "idf_vec": np.ones((k_sm,), dtype=np.float32),
            "pw_mu": np.zeros((k_sm,), dtype=np.float32),
            "c_st_norm": np.zeros((max(len(uniq_st), 3), k_sm), dtype=np.float32),
            "tau_lo": 0.0,
            "tau_hi": 0.01,
        }

    st_means = np.stack([pos_act[st_arr == s].mean(axis=0) for s in uniq_st], axis=0)
    k_eff = min(int(top_k_genes), pos_act.shape[1])
    top_cols = np.argsort(st_means.std(axis=0))[-k_eff:].astype(np.int64)

    p_fit = pos_act[:, top_cols]
    doc_freq = (p_fit > 0.0).mean(axis=0).astype(np.float32)
    idf_vec = np.log(2.0 / (doc_freq + 0.05)).astype(np.float32)
    p_w = p_fit * idf_vec[None, :]

    c_st = np.stack([p_w[st_arr == s].mean(axis=0) for s in uniq_st], axis=0)
    pw_mu = c_st.mean(axis=0, keepdims=True).astype(np.float32)

    p_c = p_w - pw_mu
    p_norm = p_c / np.maximum(np.linalg.norm(p_c, axis=1, keepdims=True), 1e-6)
    c_st_c = c_st - pw_mu
    c_st_norm = (c_st_c / np.maximum(np.linalg.norm(c_st_c, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    # In 31-study FIT LOO, holding out 1 study leaves (k-1) same-lineage studies in other_c,
    # so LOO 2nd-nearest (sim_loo[:, -2]) is the exact LOO counterpart of test-time 3rd-nearest (sim[:, -3]).
    # Lineages with <=2 studies in FIT (e.g. brain) or absent from FIT have centered nn3 <= 0.05 -> g_ood = 0.0 (F0 fallback).
    loo_nn2_by_study: List[float] = []
    for i, s in enumerate(uniq_st):
        sel = st_arr == s
        other_c = np.delete(c_st_norm, i, axis=0)
        sim_loo = np.sort(p_norm[sel] @ other_c.T, axis=1)
        loo_nn2_by_study.append(float(np.median(sim_loo[:, -2])))

    tau_lo = float(np.percentile(loo_nn2_by_study, 25.0))
    tau_hi = max(float(np.percentile(loo_nn2_by_study, 50.0)), tau_lo + 0.05)
    return {
        "enabled": True,
        "mode": "centered_nn3_v2",
        "act_thr": float(act_thr),
        "top_cols": top_cols,
        "idf_vec": idf_vec,
        "pw_mu": pw_mu.squeeze(0).astype(np.float32),
        "c_st_norm": c_st_norm,
        "tau_lo": round(tau_lo, 5),
        "tau_hi": round(tau_hi, 5),
    }


def compute_pure_fit_lineage_ood_gate(
    rna_z: np.ndarray,
    group_ids: np.ndarray,
    ood_state: Optional[Mapping[str, Any]],
    apply_all_external: bool = False,
    independent_samples: bool = True,
) -> np.ndarray:
    """Compute per-sample cross-lineage support weight `g_ood in [0, 1]` on external cohorts.

    When `apply_all_external=True`, applies OOD gating to all external cohorts (`gid >= 256`,
    including `2001+`) rather than restricting to `256 <= gid < 950`. When
    `independent_samples=True` (default), returns strictly per-sample `g_ind` so `B=1 == B=N`
    without cross-sample cohort median mixing; pass `independent_samples=False` to enable
    `0.65 * med_g` cohort median mixing."""
    n_rows = len(rna_z)
    if ood_state is None or not bool(ood_state.get("enabled", False)) or n_rows == 0:
        return np.ones((n_rows,), dtype=np.float32)
    c_st_norm = ood_state["c_st_norm"]
    if len(c_st_norm) < 3:
        return np.ones((n_rows,), dtype=np.float32)

    gids = np.asarray(group_ids, dtype=np.int64)
    if apply_all_external:
        ext_clin_mask = gids >= 256
    else:
        ext_clin_mask = (gids >= 256) & (gids < 950)
    if not bool(ext_clin_mask.any()):
        return np.ones((n_rows,), dtype=np.float32)

    r_clean = np.clip(np.nan_to_num(rna_z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    rz = (r_clean - r_clean.mean(axis=1, keepdims=True)) / np.maximum(r_clean.std(axis=1, keepdims=True), 1e-5)
    pos_act = np.maximum(rz[:, ood_state["top_cols"]] - float(ood_state["act_thr"]), 0.0)
    p_w = pos_act * ood_state["idf_vec"][None, :]
    pw_mu = ood_state.get("pw_mu")
    if pw_mu is not None:
        p_c = p_w - np.asarray(pw_mu, dtype=np.float32)[None, :]
        p_norm = p_c / np.maximum(np.linalg.norm(p_c, axis=1, keepdims=True), 1e-6)
        sim = np.sort(p_norm @ c_st_norm.T, axis=1)
        raw_s = sim[:, -3].astype(np.float32)
    else:
        p_norm = p_w / np.maximum(np.linalg.norm(p_w, axis=1, keepdims=True), 1e-6)
        sim = np.sort(p_norm @ c_st_norm.T, axis=1)
        raw_s = sim[:, -3].astype(np.float32)

    tau_lo = float(ood_state["tau_lo"])
    tau_hi = max(float(ood_state["tau_hi"]), tau_lo + 1e-4)
    if independent_samples:
        g_ind = np.clip((raw_s - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0).astype(np.float32)
        return np.where(ext_clin_mask, g_ind, 1.0).astype(np.float32)

    s_lin = raw_s.copy()
    if n_rows >= 2:
        for ug in np.unique(gids[ext_clin_mask]):
            sel = (gids == ug) & ext_clin_mask
            if int(sel.sum()) >= 2:
                med_g = float(np.median(raw_s[sel]))
                s_lin[sel] = 0.35 * raw_s[sel] + 0.65 * med_g

    g_ext = np.clip((s_lin - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0).astype(np.float32)
    return np.where(ext_clin_mask, g_ext, 1.0).astype(np.float32)


def _extract_pure_fit_trans_features(rna_mat: np.ndarray, trans_spec: Mapping[str, Any]) -> np.ndarray:
    """Pure-NumPy evaluation of FIT-standardized `holoenzyme + ligand_rec + tf_footprint` LayerNorm features."""
    r_c = np.nan_to_num(rna_mat.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    bad = ~np.isfinite(rna_mat)
    if bad.any():
        r_c = np.where(bad, trans_spec["gene_mu"][None, :], r_c)
    z = np.clip((r_c - trans_spec["gene_mu"][None, :]) / trans_spec["gene_sd"][None, :], -5.0, 5.0)

    cols: List[np.ndarray] = []
    for parts, inh in trans_spec["holo_specs"]:
        act = np.min(np.stack([z[:, p].max(axis=1) for p in parts], axis=1), axis=1)
        cols.append(act - (z[:, inh].max(axis=1) if len(inh) > 0 else 0.0))
    for r_col, l_cols in trans_spec["lr_specs"]:
        cols.append(z[:, r_col] + z[:, l_cols].mean(axis=1))
    for t_idx, t_w, w_abs_sum in trans_spec["tf_specs"]:
        cols.append((z[:, t_idx] @ t_w) / w_abs_sum)

    raw_f = np.stack(cols, axis=1).astype(np.float32)
    std_f = (raw_f - trans_spec["feat_mu"][None, :]) / trans_spec["feat_sd"][None, :]
    xc = std_f - std_f.mean(axis=1, keepdims=True)
    return (xc / np.maximum(xc.std(axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _build_pure_fit_trans_spec(ws: Path, fit_rna: np.ndarray, rna_keys: Sequence[str], parent_genes: set) -> Dict[str, Any]:
    """Build serializable pure-NumPy feature specification from `features.py` + `dorothea_hs.tsv` strictly on FIT."""
    import importlib.util
    feat_py = ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py"
    spec = importlib.util.spec_from_file_location("_trans_feat_mod", feat_py)
    assert spec is not None and spec.loader is not None
    fmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fmod)

    doro_p = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv")
    if not doro_p.is_file():
        doro_p = ws / "01_data/pathway_prior/raw/dorothea_20261120/dorothea_hs.tsv"

    r_f = np.nan_to_num(fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    gene_mu = r_f.mean(axis=0).astype(np.float32)
    gene_sd = np.where(r_f.std(axis=0) > 1e-6, r_f.std(axis=0), 1e6).astype(np.float32)
    idx_map = {str(g).strip(): i for i, g in enumerate(rna_keys)}

    holo_specs = []
    for _, (groups, inhibitors) in fmod.HOLOENZYME.items():
        parts = [np.array([idx_map[g] for g in grp if g in idx_map], dtype=np.int64) for grp in groups]
        if any(len(p) == 0 for p in parts):
            continue
        inh = np.array([idx_map[g] for g in inhibitors if g in idx_map], dtype=np.int64)
        holo_specs.append((parts, inh))

    lr_specs = []
    for rec, ligands in fmod.LIGAND_RECEPTOR.items():
        if rec in idx_map:
            lc = np.array([idx_map[g] for g in ligands if g in idx_map], dtype=np.int64)
            if len(lc) > 0:
                lr_specs.append((int(idx_map[rec]), lc))

    reg_raw: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    if doro_p.is_file():
        with doro_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row.get("confidence") in ("A", "B", "C"):
                    tg = str(row.get("target", "")).strip()
                    if tg in idx_map and tg not in parent_genes:
                        reg_raw[str(row.get("tf", "")).strip()].append((int(idx_map[tg]), float(row.get("mor", 1.0))))
    tf_specs = []
    for tf in sorted(reg_raw.keys()):
        pairs = reg_raw[tf]
        if len(pairs) >= 5:
            ti = np.array([p[0] for p in pairs], dtype=np.int64)
            tw = np.array([p[1] for p in pairs], dtype=np.float32)
            tf_specs.append((ti, tw, max(float(np.abs(tw).sum()), 1e-6)))

    tmp_spec: Dict[str, Any] = {
        "gene_mu": gene_mu, "gene_sd": gene_sd,
        "holo_specs": holo_specs, "lr_specs": lr_specs, "tf_specs": tf_specs,
        "feat_mu": np.zeros((len(holo_specs) + len(lr_specs) + len(tf_specs),), dtype=np.float32),
        "feat_sd": np.ones((len(holo_specs) + len(lr_specs) + len(tf_specs),), dtype=np.float32),
    }
    z = np.clip((r_f - gene_mu[None, :]) / gene_sd[None, :], -5.0, 5.0)
    raw_cols: List[np.ndarray] = []
    for parts, inh in holo_specs:
        act = np.min(np.stack([z[:, p].max(axis=1) for p in parts], axis=1), axis=1)
        raw_cols.append(act - (z[:, inh].max(axis=1) if len(inh) > 0 else 0.0))
    for r_col, l_cols in lr_specs:
        raw_cols.append(z[:, r_col] + z[:, l_cols].mean(axis=1))
    for ti, tw, wsum in tf_specs:
        raw_cols.append((z[:, ti] @ tw) / wsum)
    raw_mat = np.stack(raw_cols, axis=1).astype(np.float32)
    tmp_spec["feat_mu"] = raw_mat.mean(axis=0).astype(np.float32)
    tmp_spec["feat_sd"] = np.maximum(raw_mat.std(axis=0), 1e-6).astype(np.float32)
    x_ln_fit = _extract_pure_fit_trans_features(r_f, tmp_spec)
    tmp_spec["x_ln_fit_mean"] = x_ln_fit.mean(axis=0).astype(np.float32)
    return tmp_spec


def fit_pure_fit_erbb_rtk_substrate_readout(
    ws: Path,
    fit_rna: np.ndarray,
    rna_keys: Sequence[str],
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    fnew_ext_oof: np.ndarray,
    dsh_ext_oof: np.ndarray,
    fit_mask: np.ndarray,
    scored_site_keys: Sequence[str],
    scored_tiers: Sequence[str],
    omnipath_mask: np.ndarray,
    enzyme_names: Sequence[str],
    *,
    l_static_seeds: Optional[Sequence[np.ndarray]] = None,
    scored_parent_ids: Optional[np.ndarray] = None,
    kin_edges_map: Optional[Mapping[str, Sequence[int]]] = None,
    axis_keys_33k: Optional[Sequence[str]] = None,
    acc_to_gene: Optional[Mapping[str, str]] = None,
    g_dsh_scale: float = 0.10,
    device: Optional[torch.device] = None,
    ablate_prior_injection: bool = False,
    heldout_edge_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit pure-FIT external-mode backbone residual RTK/pathway & ErbB substrate readout (`1,890` FIT tumors ONLY).

    Supports `ablate_prior_injection=True` (disabling all prior PSP/OmniPath ErbB edge injection) and
    optional `heldout_edge_mask` (`[n_enzymes, n_scored_sites]` or `[n_scored_sites]`) to exclude held-out
    prior edges during zero-circularity KSEA evaluation."""
    from scipy import stats

    smoke = os.environ.get("EXP_SMOKE") == "1"
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st_arr = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(st_arr)
    obs = np.asarray(fit_mask, dtype=bool) & np.isfinite(y_fit)
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    is_s1 = np.array([str(t) == "S1" for t in scored_tiers], dtype=bool)

    if acc_to_gene is None:
        acc_to_gene_local: Dict[str, str] = {}
        uniprot_p = ws / "reference/uniprot_reviewed_human.tsv"
        if uniprot_p.is_file():
            with uniprot_p.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    acc = str(row.get("Entry", "")).strip()
                    gs = str(row.get("Gene Names (primary)", "")).strip()
                    if acc and gs and gs != "nan":
                        acc_to_gene_local[acc] = gs.split()[0].split(";")[0].upper()
    else:
        acc_to_gene_local = dict(acc_to_gene)

    parent_genes = {acc_to_gene_local.get(str(sk).split(":", 1)[0], "") for sk in scored_site_keys}
    parent_genes.discard("")

    trans_spec = _build_pure_fit_trans_spec(ws, fit_rna, rna_keys, parent_genes)
    x_ln = _extract_pure_fit_trans_features(fit_rna, trans_spec)
    x_ws = x_ln.copy()
    for st in uniq_st:
        sel = st_arr == st
        if int(sel.sum()) >= 2:
            x_ws[sel] -= x_ws[sel].mean(axis=0, keepdims=True)

    w_trans_seeds: List[np.ndarray] = []
    d_trans_oof = np.zeros_like(y_fit, dtype=np.float32)
    trans_loso_intra_r = 0.0
    trans_loso_p = 1.0
    trans_direct_oof_r = 0.0

    if l_static_seeds is not None and len(l_static_seeds) > 0 and len(uniq_st) >= 2 and not smoke:
        s0_idx = np.flatnonzero(is_s0)
        if scored_parent_ids is not None:
            par_s0 = np.asarray(scored_parent_ids)[s0_idx].astype(str)
        else:
            par_s0 = np.array([str(scored_site_keys[i]).split(":", 1)[0] for i in s0_idx])
        uniq_p, p_inv = np.unique(par_s0, return_inverse=True)

        p_inv_t = torch.from_numpy(p_inv).to(dev)
        m_s0 = torch.from_numpy(obs[:, s0_idx].astype(np.float32)).to(dev)
        cnt_ip = torch.zeros((len(fit_rna), len(uniq_p)), device=dev, dtype=torch.float32).index_add_(1, p_inv_t, m_s0)
        n_ip = cnt_ip.clamp_min(1.0)
        ge2 = (cnt_ip >= 2.0).float()
        use_m = ge2.index_select(1, p_inv_t) * m_s0

        y_res_raw = np.where(
            obs[:, s0_idx],
            (y_fit[:, s0_idx] - fnew_ext_oof[:, s0_idx]) - float(g_dsh_scale) * dsh_ext_oof[:, s0_idx],
            0.0,
        ).astype(np.float32)
        y_raw_t = torch.from_numpy(y_res_raw).to(dev)
        yp_sum = torch.zeros((len(fit_rna), len(uniq_p)), device=dev, dtype=torch.float32).index_add_(1, p_inv_t, y_raw_t * m_s0)
        yc_t = (y_raw_t - (yp_sum / n_ip).index_select(1, p_inv_t)) * use_m
        wp_sqrt = (ge2 * n_ip).sqrt()

        eye_f = np.eye(x_ws.shape[1], dtype=np.float32)
        lam_trans = 300.0
        xtx = x_ws.T @ x_ws
        pred_s0_oof = torch.zeros_like(yc_t)

        for l_sc_np in l_static_seeds:
            ls_t = torch.from_numpy(np.asarray(l_sc_np, dtype=np.float32)[s0_idx]).to(dev)
            rhs_s = yc_t @ ls_t
            du_star = torch.zeros((len(fit_rna), ls_t.shape[1]), device=dev, dtype=torch.float32)
            eye_k = 2.0 * torch.eye(ls_t.shape[1], device=dev, dtype=torch.float32)[None, :, :]
            for r0 in range(0, len(fit_rna), 128):
                r1 = min(r0 + 128, len(fit_rna))
                ub = use_m[r0:r1]
                lu = ls_t[None, :, :] * ub[:, :, None]
                lp_sum = torch.zeros((r1 - r0, len(uniq_p), ls_t.shape[1]), device=dev, dtype=torch.float32).index_add_(1, p_inv_t, lu)
                lp_w = (lp_sum / n_ip[r0:r1, :, None]) * wp_sqrt[r0:r1, :, None]
                gram = torch.bmm(lu.transpose(1, 2), lu) - torch.bmm(lp_w.transpose(1, 2), lp_w) + eye_k
                sol = torch.linalg.solve(gram, rhs_s[r0:r1].unsqueeze(-1)).squeeze(-1)
                du_star[r0:r1] = torch.where((ub.sum(dim=1) >= 20)[:, None], sol, torch.zeros_like(sol))

            du_ws = du_star.detach().cpu().numpy().astype(np.float32)
            for st in uniq_st:
                sel = st_arr == st
                if int(sel.sum()) >= 2:
                    du_ws[sel] -= du_ws[sel].mean(axis=0, keepdims=True)
            xty = x_ws.T @ du_ws
            du_oof = np.zeros_like(du_ws)
            for st in uniq_st:
                sel = st_arr == st
                if 0 < int(sel.sum()) < len(fit_rna):
                    w_fold = np.linalg.solve(xtx - x_ws[sel].T @ x_ws[sel] + lam_trans * eye_f, xty - x_ws[sel].T @ du_ws[sel])
                    du_oof[sel] = x_ws[sel] @ w_fold
            w_full = np.linalg.solve(xtx + lam_trans * eye_f, xty).astype(np.float32)
            w_trans_seeds.append(w_full)
            d_trans_oof += (du_oof @ np.asarray(l_sc_np, dtype=np.float32).T) / float(len(l_static_seeds))
            pred_s0_oof += (torch.from_numpy(du_oof).to(dev) @ ls_t.T) / float(len(l_static_seeds))

        pp_sum = torch.zeros((len(fit_rna), len(uniq_p)), device=dev, dtype=torch.float32).index_add_(1, p_inv_t, pred_s0_oof * m_s0)
        p_oof_c = (pred_s0_oof - (pp_sum / n_ip).index_select(1, p_inv_t)) * use_m
        mb_bool = use_m > 0.5
        if int(mb_bool.sum().item()) >= 64:
            yv_i = yc_t[mb_bool].detach().cpu().numpy()
            pv_i = p_oof_c[mb_bool].detach().cpu().numpy()
            if np.std(pv_i) > 1e-8 and np.std(yv_i) > 1e-8:
                trans_loso_intra_r = float(np.corrcoef(pv_i, yv_i)[0, 1])
            yc_np = yc_t.detach().cpu().numpy()
            pc_np = p_oof_c.detach().cpu().numpy()
            mb_np = mb_bool.detach().cpu().numpy()
            tumor_rs = [
                float(np.corrcoef(pc_np[i, mb_np[i]], yc_np[i, mb_np[i]])[0, 1])
                for i in range(len(fit_rna))
                if int(mb_np[i].sum()) >= 30
                and np.std(pc_np[i, mb_np[i]]) > 1e-8
                and np.std(yc_np[i, mb_np[i]]) > 1e-8
            ]
            if len(tumor_rs) >= 16:
                _, trans_loso_p = stats.ttest_1samp(tumor_rs, 0.0)
                trans_loso_p = float(trans_loso_p)
        cf_check = s0_idx[:: max(1, len(s0_idx) // 1024)][:1024]
        mc_ck = obs[:, cf_check]
        yt_ck = np.where(mc_ck, y_fit[:, cf_check] - fnew_ext_oof[:, cf_check], 0.0)
        dt_ck = np.where(mc_ck, d_trans_oof[:, cf_check], 0.0)
        for st in uniq_st:
            sel = st_arr == st
            ms = mc_ck[sel]
            yt_ck[sel] = np.where(ms, yt_ck[sel] - yt_ck[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
            dt_ck[sel] = np.where(ms, dt_ck[sel] - dt_ck[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        if int(mc_ck.sum()) >= 32 and np.std(dt_ck[mc_ck]) > 1e-8 and np.std(yt_ck[mc_ck]) > 1e-8:
            trans_direct_oof_r = float(np.corrcoef(dt_ck[mc_ck], yt_ck[mc_ck])[0, 1])

        if not (trans_loso_intra_r > 0.0 and trans_loso_p < 0.05):
            w_trans_seeds = [np.zeros_like(w) for w in w_trans_seeds]
            d_trans_oof.fill(0.0)

    g_map = {str(g).strip().upper(): i for i, g in enumerate(rna_keys)}
    lig_cols = np.array([g_map[g] for g in ERBB_AUTOCRINE_LIGAND_RECEPTOR_GENES if g in g_map], dtype=np.int64)
    if len(lig_cols) > 0:
        sub_fit = np.clip(np.nan_to_num(fit_rna[:, lig_cols].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        mu_g = sub_fit.mean(axis=0).astype(np.float32)
        sd_g = np.maximum(sub_fit.std(axis=0), 1e-5).astype(np.float32)
        s_fit = np.clip(((sub_fit - mu_g[None, :]) / sd_g[None, :]).mean(axis=1), -5.0, 5.0)
        s_mu = float(s_fit.mean())
        s_sd = max(float(s_fit.std()), 1e-5)
        z_fit = ((s_fit - s_mu) / s_sd).astype(np.float64)
    else:
        mu_g = np.zeros((0,), dtype=np.float32)
        sd_g = np.ones((0,), dtype=np.float32)
        s_mu = 0.0
        s_sd = 1.0
        z_fit = np.zeros((len(fit_rna),), dtype=np.float64)

    n_heldout_prior_edges = 0
    ksea_direct_erbb_set: set = set()
    if ablate_prior_injection:
        erbb_sc_indices = np.zeros((0,), dtype=np.int64)
    else:
        e_map = build_official_hgnc_to_enzyme_index(ws, enzyme_names)
        eff_omnipath_mask = np.asarray(omnipath_mask)
        hold_2d: Optional[np.ndarray] = None
        hold_1d: Optional[np.ndarray] = None
        if heldout_edge_mask is not None:
            hm = np.asarray(heldout_edge_mask)
            hm_bool = hm.astype(bool) if hm.dtype == bool else (hm > 0)
            if hm_bool.ndim == 2 and hm_bool.shape == eff_omnipath_mask.shape:
                hold_2d = hm_bool
                n_heldout_prior_edges = int(np.sum(hold_2d & (eff_omnipath_mask > 0)))
                eff_omnipath_mask = np.where(hold_2d, 0, eff_omnipath_mask)
            elif hm_bool.ndim == 1 and hm_bool.shape[0] == len(scored_site_keys):
                hold_1d = hm_bool
                n_heldout_prior_edges = int(hold_1d.sum())
                eff_omnipath_mask = np.where(hold_1d[None, :], 0, eff_omnipath_mask)
            else:
                raise ValueError(
                    f"heldout_edge_mask shape {hm_bool.shape} must match omnipath_mask "
                    f"{eff_omnipath_mask.shape} or (n_scored_sites,) ({len(scored_site_keys)},)"
                )
        erbb_kin_rows = [e_map[k] for k in ("EGFR", "ERBB2", "ERBB3", "ERBB4") if k in e_map and e_map[k] < len(eff_omnipath_mask)]
        erbb_set = set(np.flatnonzero(eff_omnipath_mask[erbb_kin_rows].sum(axis=0) > 0).tolist()) if erbb_kin_rows else set()
        sk_lookup = {str(k): i for i, k in enumerate(scored_site_keys)}
        if kin_edges_map is not None and axis_keys_33k is not None:
            for k in ("EGFR", "ERBB2"):
                if k in kin_edges_map:
                    k_row = e_map.get(k)
                    for c_ax in kin_edges_map[k]:
                        ci = int(c_ax)
                        if 0 <= ci < len(axis_keys_33k) and str(axis_keys_33k[ci]) in sk_lookup:
                            si = sk_lookup[str(axis_keys_33k[ci])]
                            if hold_1d is not None and bool(hold_1d[si]):
                                continue
                            if hold_2d is not None and k_row is not None and k_row < hold_2d.shape[0] and bool(hold_2d[k_row, si]):
                                continue
                            erbb_set.add(si)
                            ksea_direct_erbb_set.add(si)
        for si, sk in enumerate(scored_site_keys):
            if hold_1d is not None and bool(hold_1d[si]):
                continue
            acc, pos = str(sk).split(":", 1)
            g_sym = acc_to_gene_local.get(acc, "")
            if g_sym in ("EGFR", "ERBB2", "ERBB3", "ERBB4") and pos.startswith("Y"):
                g_row = e_map.get(g_sym)
                if hold_2d is not None and g_row is not None and g_row < hold_2d.shape[0] and bool(hold_2d[g_row, si]):
                    continue
                erbb_set.add(si)
        erbb_sc_indices = np.array(
            sorted(si for si in erbb_set if not acc_to_gene_local.get(str(scored_site_keys[si]).split(":", 1)[0], "").startswith("STAT")),
            dtype=np.int64,
        )

    erbb_site_betas = np.zeros((len(erbb_sc_indices),), dtype=np.float32)
    loso_r = 0.0
    loso_p = 1.0
    beta_erbb_mean = 0.0

    if len(erbb_sc_indices) > 0 and len(lig_cols) > 0 and len(uniq_st) >= 2 and not smoke:
        obs_e = obs[:, erbb_sc_indices]
        res_e = np.where(
            obs_e,
            (y_fit[:, erbb_sc_indices] - fnew_ext_oof[:, erbb_sc_indices])
            - float(g_dsh_scale) * dsh_ext_oof[:, erbb_sc_indices]
            - d_trans_oof[:, erbb_sc_indices],
            0.0,
        ).astype(np.float64)
        z_ws = z_fit.copy()
        for st in uniq_st:
            sel = st_arr == st
            ms = obs_e[sel]
            res_e[sel] = np.where(ms, res_e[sel] - res_e[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
            if int(sel.sum()) >= 2:
                z_ws[sel] -= z_ws[sel].mean()

        oof_e = np.zeros_like(res_e)
        oof_active = np.zeros_like(obs_e, dtype=bool)
        for st in uniq_st:
            tr = st_arr != st
            te = st_arr == st
            m_tr = obs_e[tr]
            n_tr = m_tr.sum(axis=0)
            zt = z_ws[tr][:, None] * m_tr
            xx_j = (zt * zt).sum(axis=0)
            xy_j = (zt * res_e[tr]).sum(axis=0)
            yy_j = (res_e[tr] * res_e[tr]).sum(axis=0)
            r_j = np.where((xx_j * yy_j > 1e-12) & (n_tr >= 25), xy_j / np.sqrt(np.maximum(xx_j * yy_j, 1e-12)), 0.0)
            b_j = np.clip(xy_j / (xx_j + 40.0), 0.0, 0.40) * np.clip((r_j - 0.03) / 0.08, 0.0, 1.0)
            oof_e[te] = z_ws[te][:, None] * b_j[None, :]
            oof_active[te] = obs_e[te] & (b_j[None, :] > 0.0)

        if int(oof_active.sum()) >= 32:
            oof_vals = oof_e[oof_active]
            res_vals = res_e[oof_active]
            if np.std(oof_vals) > 1e-8 and np.std(res_vals) > 1e-8:
                loso_r, loso_p = stats.pearsonr(oof_vals, res_vals)
                loso_r, loso_p = float(loso_r), float(loso_p)

        if loso_r > 0.0 and loso_p < 0.05:
            n_all = obs_e.sum(axis=0)
            za = z_ws[:, None] * obs_e
            xx_a = (za * za).sum(axis=0)
            xy_a = (za * res_e).sum(axis=0)
            yy_a = (res_e * res_e).sum(axis=0)
            r_a = np.where((xx_a * yy_a > 1e-12) & (n_all >= 25), xy_a / np.sqrt(np.maximum(xx_a * yy_a, 1e-12)), 0.0)
            b_full = np.clip(xy_a / (xx_a + 40.0), 0.0, 0.40) * np.clip((r_a - 0.03) / 0.08, 0.0, 1.0)
            act_j = b_full > 0.0
            if bool(act_j.any()):
                beta_erbb_mean = float(np.mean(b_full[act_j]))
                for j, si in enumerate(erbb_sc_indices.tolist()):
                    if b_full[j] > 0.0:
                        erbb_site_betas[j] = float(b_full[j])
                    elif is_s1[si] or int(n_all[j]) < 25:
                        erbb_site_betas[j] = float(0.85 * beta_erbb_mean)
                    elif si in ksea_direct_erbb_set and float(r_a[j]) >= -0.02:
                        erbb_site_betas[j] = float(0.75 * beta_erbb_mean)

    return {
        "fit_only_calibration": True,
        "cell_lines_used": 0,
        "depmap_lines_used": 0,
        "trans_spec": trans_spec,
        "w_trans_seeds": w_trans_seeds,
        "trans_31study_loso_intra_r": round(float(trans_loso_intra_r), 5),
        "trans_31study_loso_p": float(trans_loso_p),
        "trans_31study_direct_oof_r": round(float(trans_direct_oof_r), 5),
        "lig_cols": lig_cols,
        "mu_g": mu_g,
        "sd_g": sd_g,
        "s_mu": float(s_mu),
        "s_sd": float(s_sd),
        "erbb_target_sc_indices": erbb_sc_indices,
        "erbb_site_betas": erbb_site_betas,
        "n_s0_erbb_substrates_in_fit": int(sum(1 for si in erbb_sc_indices if is_s0[si])),
        "n_active_erbb_sites": int((erbb_site_betas > 0.0).sum()),
        "fit_31study_loso_r": round(float(max(trans_loso_intra_r, loso_r)), 5),
        "erbb_nested_31study_loso_r": round(float(loso_r), 5),
        "erbb_nested_31study_loso_p": float(loso_p),
        "beta_erbb_fit_only": round(float(beta_erbb_mean), 5),
        "ablate_prior_injection": bool(ablate_prior_injection),
        "n_heldout_prior_edges": int(n_heldout_prior_edges),
    }


def apply_pure_fit_erbb_rtk_readout_seed(
    rna_z: np.ndarray,
    group_ids: np.ndarray,
    seed_idx: int,
    l_static_sc: np.ndarray,
    rtk_state: Optional[Mapping[str, Any]],
    independent_samples: bool = True,
) -> np.ndarray:
    """Compute pure-FIT calibrated external-mode RTK/pathway + ErbB site readout `d_rtk_y [B, S_scored]` (in `Y` units).

    When `independent_samples=True` (default), skips empirical-Bayes test-batch centering so
    `B=1 == B=N` holds strictly per sample; set `independent_samples=False` to enable cohort EB centering."""
    n_rows = len(rna_z)
    n_sc = l_static_sc.shape[0]
    out = np.zeros((n_rows, n_sc), dtype=np.float32)
    if rtk_state is None or n_rows == 0:
        return out

    gids = np.asarray(group_ids, dtype=np.int64)
    w_seeds = rtk_state.get("w_trans_seeds") or []
    if len(w_seeds) > 0 and "trans_spec" in rtk_state:
        w_s = w_seeds[min(int(seed_idx), len(w_seeds) - 1)]
        if float(np.max(np.abs(w_s))) > 0.0:
            x_ln = _extract_pure_fit_trans_features(rna_z, rtk_state["trans_spec"])
            x_fit_mu = rtk_state["trans_spec"]["x_ln_fit_mean"][None, :]
            x_anc = x_ln - x_fit_mu
            if not independent_samples and n_rows >= 2:
                for ug in np.unique(gids):
                    sel = gids == ug
                    nu = int(sel.sum())
                    if nu >= 2:
                        w_eb = float(nu) / (float(nu) + 8.0)
                        x_anc[sel] -= w_eb * x_anc[sel].mean(axis=0, keepdims=True)
            du_s = x_anc @ w_s
            out += (du_s @ np.asarray(l_static_sc, dtype=np.float32).T).astype(np.float32)

    t_idx = rtk_state.get("erbb_target_sc_indices")
    s_betas = rtk_state.get("erbb_site_betas")
    lig_cols = rtk_state.get("lig_cols")
    if (
        not bool(rtk_state.get("ablate_prior_injection", False))
        and t_idx is not None
        and s_betas is not None
        and lig_cols is not None
        and len(t_idx) > 0
        and len(lig_cols) > 0
        and float(np.max(s_betas)) > 0.0
    ):
        sub = np.clip(np.nan_to_num(rna_z[:, lig_cols].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        z_g = (sub - rtk_state["mu_g"][None, :]) / rtk_state["sd_g"][None, :]
        s_raw = np.clip(z_g.mean(axis=1), -5.0, 5.0)
        z_erbb = ((s_raw - float(rtk_state["s_mu"])) / max(float(rtk_state["s_sd"]), 1e-5)).astype(np.float32)
        if not independent_samples and n_rows >= 2:
            for ug in np.unique(gids):
                sel = gids == ug
                nu = int(sel.sum())
                if nu >= 2:
                    w_eb = float(nu) / (float(nu) + 8.0)
                    z_erbb[sel] -= w_eb * float(z_erbb[sel].mean())
        out[:, t_idx] += z_erbb[:, None] * np.asarray(s_betas, dtype=np.float32)[None, :]
    return out


def apply_pure_fit_erbb_rtk_readout(
    d_mat_sc: np.ndarray,
    rna_z: np.ndarray,
    group_ids: np.ndarray,
    rtk_state: Mapping[str, Any],
    independent_samples: bool = True,
) -> np.ndarray:
    """Backwards-compatible site-space wrapper for `apply_pure_fit_erbb_rtk_readout_seed`."""
    if bool(rtk_state.get("ablate_prior_injection", False)):
        return d_mat_sc
    t_idx = rtk_state.get("erbb_target_sc_indices")
    s_betas = rtk_state.get("erbb_site_betas")
    lig_cols = rtk_state.get("lig_cols")
    if t_idx is None or len(t_idx) == 0 or len(rna_z) == 0 or lig_cols is None or len(lig_cols) == 0:
        return d_mat_sc
    if s_betas is None:
        beta = float(rtk_state.get("beta_erbb_fit_only", 0.0))
        if beta <= 0.0:
            return d_mat_sc
        s_betas = np.full((len(t_idx),), beta, dtype=np.float32)
    elif float(np.max(s_betas)) <= 0.0:
        return d_mat_sc

    sub = np.clip(np.nan_to_num(rna_z[:, lig_cols].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    z_g = (sub - rtk_state["mu_g"][None, :]) / rtk_state["sd_g"][None, :]
    s_raw = np.clip(z_g.mean(axis=1), -5.0, 5.0)
    z_erbb = ((s_raw - float(rtk_state["s_mu"])) / max(float(rtk_state["s_sd"]), 1e-5)).astype(np.float32)

    gids = np.asarray(group_ids, dtype=np.int64)
    if not independent_samples and len(z_erbb) >= 2:
        for ug in np.unique(gids):
            sel = gids == ug
            if int(sel.sum()) >= 2:
                w_eb = float(sel.sum()) / (float(sel.sum()) + 8.0)
                z_erbb[sel] -= w_eb * float(z_erbb[sel].mean())

    out = d_mat_sc.copy()
    out[:, t_idx] += (z_erbb[:, None] * np.asarray(s_betas, dtype=np.float32)[None, :]).astype(out.dtype)
    return out
