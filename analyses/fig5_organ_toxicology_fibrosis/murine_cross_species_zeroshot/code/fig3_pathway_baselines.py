#!/usr/bin/env python3
"""Provide a standard-library Excel reader and vectorized NumPy implementations of PROGENy and single-sample GSEA pathway activity baselines.

Maps kinase symbols to canonical signaling pathways and Hallmark, KEGG, or Reactome gene sets using only standard numerical libraries to enable reproducible, dependency-light benchmarking against predicted phosphorylation and kinase activity readouts.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy import stats


def read_xlsx_stdlib(xlsx_path: Path, sheet_name: str = "summary", fallback_tsv: Optional[Path] = None) -> pd.DataFrame:
    """Read an .xlsx worksheet using only Python's standard library (zipfile + xml.etree.ElementTree)."""
    if not xlsx_path.is_file() and fallback_tsv is not None and fallback_tsv.is_file():
        return pd.read_csv(fallback_tsv, sep="\t", low_memory=False)
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {r.attrib["Id"]: r.attrib["Target"].lstrip("/") for r in rels}
        target_xml = None
        for sh in wb.iter(f"{ns_main}sheet"):
            if sh.attrib.get("name") == sheet_name:
                rid = sh.attrib.get(f"{ns_rel}id")
                t = rid_to_target[rid]
                target_xml = t if t.startswith("xl/") else f"xl/{t}"
                break
        if target_xml is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {xlsx_path}")

        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall(f"{ns_main}si"):
                parts = [t_el.text or "" for t_el in si.iter(f"{ns_main}t")]
                shared_strings.append("".join(parts))

        def _col_to_idx(cell_ref: str) -> int:
            idx = 0
            for ch in cell_ref:
                if ch.isalpha():
                    idx = idx * 26 + (ord(ch.upper()) - 64)
                else:
                    break
            return idx - 1

        ws_xml = ET.fromstring(zf.read(target_xml))
        rows_parsed: List[Dict[int, Any]] = []
        max_col = 0
        for row_el in ws_xml.iter(f"{ns_main}row"):
            row_dict: Dict[int, Any] = {}
            for c_el in row_el.findall(f"{ns_main}c"):
                cref = c_el.attrib.get("r", "A1")
                c_idx = _col_to_idx(cref)
                max_col = max(max_col, c_idx + 1)
                ctype = c_el.attrib.get("t", "")
                v_el = c_el.find(f"{ns_main}v")
                if ctype == "inlineStr":
                    is_el = c_el.find(f"{ns_main}is")
                    val: Any = "".join((t.text or "") for t in is_el.iter(f"{ns_main}t")) if is_el is not None else np.nan
                elif v_el is None or v_el.text is None:
                    val = np.nan
                elif ctype == "s":
                    s_val = shared_strings[int(v_el.text)]
                    val = np.nan if s_val in ("", "NA", "N/A", "nan", "NaN") else s_val
                elif ctype == "b":
                    val = bool(int(v_el.text))
                elif ctype == "e":
                    val = np.nan
                else:
                    txt = v_el.text
                    try:
                        fval = float(txt)
                        val = int(fval) if fval.is_integer() and "." not in txt and "e" not in txt.lower() else fval
                    except ValueError:
                        val = txt
                row_dict[c_idx] = val
            rows_parsed.append(row_dict)

        if not rows_parsed:
            return pd.DataFrame()
        headers = [str(rows_parsed[0].get(j, f"col_{j}")) for j in range(max_col)]
        data = [[r.get(j, np.nan) for j in range(max_col)] for r in rows_parsed[1:]]
        return pd.DataFrame(data, columns=headers)


KINASE_TO_PROGENY_PATHWAY: Dict[str, str] = {
    "EGFR": "EGFR", "ERBB2": "EGFR", "ERBB3": "EGFR", "ERBB4": "EGFR", "PTK2": "EGFR", "SRC": "EGFR",
    "MAP2K1": "MAPK", "MAP2K2": "MAPK", "MAPK1": "MAPK", "MAPK3": "MAPK",
    "BRAF": "MAPK", "RAF1": "MAPK", "ARAF": "MAPK", "RPS6KA1": "MAPK", "RPS6KA2": "MAPK", "RPS6KA3": "MAPK",
    "MAPK8": "MAPK", "MAPK9": "MAPK", "MAPK10": "MAPK", "MAPK14": "MAPK", "MAP3K1": "MAPK",
    "PIK3CA": "PI3K", "PIK3CB": "PI3K", "PIK3CD": "PI3K", "PIK3CG": "PI3K",
    "AKT1": "PI3K", "AKT2": "PI3K", "AKT3": "PI3K", "MTOR": "PI3K", "PDPK1": "PI3K", "RPS6KB1": "PI3K", "RPS6KB2": "PI3K",
    "JAK1": "JAK-STAT", "JAK2": "JAK-STAT", "JAK3": "JAK-STAT", "TYK2": "JAK-STAT",
    "IKBKB": "NFkB", "CHUK": "NFkB", "IKBKE": "NFkB", "TBK1": "NFkB", "MAP3K7": "NFkB", "RIPK1": "TNFa",
    "TGFBR1": "TGFb", "TGFBR2": "TGFb", "ACVR1": "TGFb", "ACVR1B": "TGFb", "ACVR2A": "TGFb", "ACVR2B": "TGFb", "BMPR1A": "TGFb", "BMPR1B": "TGFb", "BMPR2": "TGFb",
    "KDR": "VEGF", "FLT1": "VEGF", "FLT4": "VEGF",
    "GSK3A": "WNT", "GSK3B": "WNT", "CSNK1A1": "WNT", "CSNK1D": "WNT", "CSNK1E": "WNT",
    "ATM": "p53", "ATR": "p53", "CHEK1": "p53", "CHEK2": "p53", "WEE1": "p53",
}


def prepare_gene_expression_matrix(rz_mat: np.ndarray, rna_keys: Sequence[str]) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    gene_cols: Dict[str, List[int]] = defaultdict(list)
    for j, rk in enumerate(rna_keys):
        sym = str(rk).split("|")[0].strip().upper()
        if sym:
            gene_cols[sym].append(j)
    uniq_genes = sorted(gene_cols.keys())
    mat_g = np.empty((len(rz_mat), len(uniq_genes)), dtype=np.float32)
    for idx_g, g in enumerate(uniq_genes):
        cols = gene_cols[g]
        if len(cols) == 1:
            mat_g[:, idx_g] = np.nan_to_num(rz_mat[:, cols[0]], nan=0.0)
        else:
            mat_g[:, idx_g] = np.nan_to_num(np.nanmean(rz_mat[:, cols], axis=1), nan=0.0)
    return mat_g, uniq_genes, {g: i for i, g in enumerate(uniq_genes)}


def compute_progeny_numpy(mat_g: np.ndarray, g_idx: Mapping[str, int], progeny_tsv: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Exact pure-NumPy PROGENy MLM (top-500 per pathway) and ULM (full network) t-statistic matrices."""
    prog = pd.read_csv(progeny_tsv, sep="\t")
    prog["target"] = prog["target"].astype(str).str.upper()
    prog = prog.drop_duplicates(subset=["source", "target"])
    srcs = sorted(prog["source"].unique().tolist())

    net_top500 = (
        prog.assign(abs_w=prog["weight"].abs())
        .sort_values(["source", "padj", "abs_w"], ascending=[True, True, False])
        .groupby("source", as_index=False)
        .head(500)
    )
    G = mat_g.shape[1]
    W_mlm = np.zeros((G, len(srcs)), dtype=np.float64)
    W_ulm = np.zeros((G, len(srcs)), dtype=np.float64)
    for j, s in enumerate(srcs):
        for _, r in net_top500[net_top500["source"] == s].iterrows():
            if r["target"] in g_idx:
                W_mlm[g_idx[r["target"]], j] = float(r["weight"])
        for _, r in prog[prog["source"] == s].iterrows():
            if r["target"] in g_idx:
                W_ulm[g_idx[r["target"]], j] = float(r["weight"])

    X = mat_g.astype(np.float64, copy=False)
    # MLM (exact OLS with intercept across all G genes)
    D = np.column_stack([np.ones(G, dtype=np.float64), W_mlm])
    pinv = np.linalg.pinv(D)
    coef = X @ pinv.T
    resid = X - coef @ D.T
    dof = max(G - D.shape[1], 1)
    mse = np.sum(resid ** 2, axis=1, keepdims=True) / dof
    cov_diag = np.diag(np.linalg.inv(D.T @ D))[None, :]
    t_mlm = (coef / np.sqrt(np.maximum(mse * cov_diag, 1e-18)))[:, 1:].astype(np.float32)

    # ULM (exact univariate OLS t-statistic per pathway across all G genes)
    Xc = X - X.mean(axis=1, keepdims=True)
    Wc = W_ulm - W_ulm.mean(axis=0, keepdims=True)
    x_norm = np.sqrt(np.maximum(np.sum(Xc ** 2, axis=1, keepdims=True), 1e-18))
    w_norm = np.sqrt(np.maximum(np.sum(Wc ** 2, axis=0, keepdims=True), 1e-18))
    r_ulm = np.clip((Xc @ Wc) / (x_norm * w_norm), -0.999999, 0.999999)
    t_ulm = (r_ulm * math.sqrt(max(G - 2, 1)) / np.sqrt(1.0 - r_ulm ** 2)).astype(np.float32)
    return t_mlm, t_ulm, srcs


def build_ssgsea_kinase_mappings(
    ref_dir: Path,
    raw_hgnc_422: Sequence[str],
    g_idx: Mapping[str, int],
) -> Dict[str, Dict[str, Any]]:
    """Map the 422 HGNC kinases/phosphatases to MSigDB Hallmark, KEGG signaling, and Reactome signaling gene sets."""
    out: Dict[str, Dict[str, Any]] = {}
    kegg_exclude_re = re.compile(
        r"infection|leishmaniasis|toxoplasmosis|tuberculosis|malaria|amoebiasis|chagas|hepatitis|influenza|measles|herpes|"
        r"papillomavirus|coronavirus|hiv|cardiomyopathy|alzheimer|parkinson|huntington|prion|amyotrophic|pathways in cancer|"
        r"proteoglycans in cancer|microRNAs in cancer|chemical carcinogenesis|viral carcinogenesis|transcriptional misregulation",
        re.IGNORECASE,
    )
    for lib_name, json_fn, min_sz, max_sz, filt_fn in [
        ("Hallmark", "MSigDB_Hallmark_2020.json", 10, 500, lambda k: True),
        ("KEGG", "KEGG_2021_Human.json", 10, 350, lambda k: not bool(kegg_exclude_re.search(k))),
        ("Reactome", "Reactome_2022.json", 10, 250, lambda k: True),
    ]:
        raw_lib = json.loads((ref_dir / json_fn).read_text(encoding="utf-8"))
        valid_sets: Dict[str, List[int]] = {}
        set_gene_syms: Dict[str, set] = {}
        for gs_name, genes in raw_lib.items():
            if not filt_fn(gs_name):
                continue
            syms = {str(g).strip().upper() for g in genes if str(g).strip()}
            idxs = sorted({g_idx[g] for g in syms if g in g_idx})
            if min_sz <= len(idxs) <= max_sz:
                valid_sets[gs_name] = idxs
                set_gene_syms[gs_name] = syms

        # Map each 422 enzyme to the most specific (smallest) gene set containing that enzyme's HGNC symbol
        kin_to_set: Dict[int, str] = {}
        needed_sets: set = set()
        for k_i, hk in enumerate(raw_hgnc_422):
            cands = [(len(valid_sets[gn]), gn) for gn, syms in set_gene_syms.items() if hk in syms]
            if cands:
                cands.sort(key=lambda x: (x[0], x[1]))
                chosen = cands[0][1]
                kin_to_set[k_i] = chosen
                needed_sets.add(chosen)

        set_list = sorted(needed_sets)
        set_pos = {s: j for j, s in enumerate(set_list)}
        G = len(g_idx)
        ind_mat = np.zeros((G, len(set_list)), dtype=np.float64)
        m_vec = np.zeros(len(set_list), dtype=np.float64)
        for j, s in enumerate(set_list):
            cols = valid_sets[s]
            ind_mat[cols, j] = 1.0
            m_vec[j] = float(len(cols))

        out[lib_name] = {
            "set_list": set_list,
            "set_pos": set_pos,
            "kin_to_set": kin_to_set,
            "ind_mat": ind_mat,
            "m_vec": m_vec,
            "n_covered_422": len(kin_to_set),
        }
    return out


def compute_ssgsea_422_matrices(
    mat_g: np.ndarray,
    ssgsea_maps: Mapping[str, Mapping[str, Any]],
    n_enzymes: int = 422,
    alpha: float = 0.25,
    chunk_size: int = 1024,
) -> Dict[str, np.ndarray]:
    """Exact Barbie et al. (2009) ssGSEA projected onto the 422-enzyme axis for Hallmark, KEGG, and Reactome."""
    N, G = mat_g.shape
    results: Dict[str, np.ndarray] = {
        lib: np.full((N, n_enzymes), np.nan, dtype=np.float32) for lib in ssgsea_maps
    }
    rank_desc = np.arange(G, 0, -1, dtype=np.float64)
    w_desc = rank_desc ** alpha
    wr_desc = w_desc * rank_desc
    tot_rank_sum = G * (G + 1.0) / 2.0

    for r0 in range(0, N, chunk_size):
        r1 = min(r0 + chunk_size, N)
        sub_x = mat_g[r0:r1]
        order = np.argsort(-sub_x, axis=1, kind="mergesort")
        ranks_c = np.empty((r1 - r0, G), dtype=np.float64)
        w_c = np.empty((r1 - r0, G), dtype=np.float64)
        wr_c = np.empty((r1 - r0, G), dtype=np.float64)
        rows_ar = np.arange(r1 - r0)[:, None]
        ranks_c[rows_ar, order] = rank_desc[None, :]
        w_c[rows_ar, order] = w_desc[None, :]
        wr_c[rows_ar, order] = wr_desc[None, :]

        for lib, info in ssgsea_maps.items():
            ind = info["ind_mat"]
            if ind.shape[1] == 0:
                continue
            m_vec = info["m_vec"][None, :]
            sum_w = w_c @ ind
            sum_wr = wr_c @ ind
            sum_r = ranks_c @ ind
            es_sets = (sum_wr / np.maximum(sum_w, 1e-18)) - ((tot_rank_sum - sum_r) / np.maximum(G - m_vec, 1.0))
            set_pos = info["set_pos"]
            for k_i, s_name in info["kin_to_set"].items():
                results[lib][r0:r1, k_i] = es_sets[:, set_pos[s_name]].astype(np.float32)
    return results
