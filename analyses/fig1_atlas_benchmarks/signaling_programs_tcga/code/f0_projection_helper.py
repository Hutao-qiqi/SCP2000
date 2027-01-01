"""Construct substrate-level and self-protein projection matrices mapping scored phosphosites onto the 422 enzyme channels.

Combines kinase-substrate site unions with prior gene-level relationships, falling back cleanly when direct site counts are sparse. Provides matched substrate abundance baselines used to separate catalytic signaling activity from underlying protein expression variation."""
from collections import defaultdict
import numpy as np
import pandas as pd

def build_f0_projection_matrices_local(emap: pd.DataFrame, site_keys: np.ndarray, gene_symbols: np.ndarray, data_dir):
    sk_to_idx = {str(k): i for i, k in enumerate(site_keys)}
    gene_to_idxs = defaultdict(list)
    for i, g in enumerate(gene_symbols):
        if g:
            gene_to_idxs[str(g).strip().upper()].append(i)
    ksea1 = pd.read_csv(data_dir / "kinase_substrate_sets.tsv", sep="\t")
    ksea1 = ksea1[ksea1["source"] == "union"]
    ksea2 = pd.read_csv(data_dir / "tk_substrate_sets.tsv", sep="\t")
    ksea2 = ksea2[ksea2["source"] == "tk_union"]
    kin_site_idxs = defaultdict(set)
    for df_k in (ksea1, ksea2):
        for r in df_k.itertuples(index=False):
            sk = str(r.site_key)
            if sk in sk_to_idx:
                kin_site_idxs[str(r.kinase).strip().upper()].add(sk_to_idx[sk])
    prior_v1 = pd.read_csv(data_dir / "kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    kin_sub_genes = defaultdict(set)
    for r in prior_v1.itertuples(index=False):
        kg = str(r.kinase_gene).strip().upper()
        sg = str(r.substrate_gene).strip().upper()
        if sg in gene_to_idxs:
            kin_sub_genes[kg].add(sg)
    n_sites = len(site_keys)
    P_sub = np.zeros((n_sites, 422), dtype=np.float32)
    P_self = np.zeros((n_sites, 422), dtype=np.float32)
    for j, r in enumerate(emap.itertuples(index=False)):
        e_nm = str(r.enzyme_name).strip().upper()
        h_nm = str(r.hgnc_symbol).strip().upper()
        self_cols = gene_to_idxs.get(h_nm, [])
        if self_cols:
            P_self[self_cols, j] = 1.0 / float(len(self_cols))
        s_cols = sorted(kin_site_idxs.get(e_nm, set()) | kin_site_idxs.get(h_nm, set()))
        if len(s_cols) >= 3:
            P_sub[s_cols, j] = 1.0 / float(len(s_cols))
        else:
            sg_cols = sorted({idx for sg in (kin_sub_genes.get(h_nm, set()) | kin_sub_genes.get(e_nm, set())) for idx in gene_to_idxs.get(sg, [])})
            if sg_cols:
                P_sub[sg_cols, j] = 1.0 / float(len(sg_cols))
            elif self_cols:
                P_sub[self_cols, j] = 1.0 / float(len(self_cols))
    return P_sub, P_self, {}
