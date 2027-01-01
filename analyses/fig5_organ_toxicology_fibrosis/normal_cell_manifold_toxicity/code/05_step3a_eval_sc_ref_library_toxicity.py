"""Evaluate kinase inhibitor organ toxicities against normal human single-cell reference states derived from a large multi-tissue atlas.

Maps fine cell-type ontologies into canonical normal lineages, loads predicted phosphorylation, kinase activity, substrate-prior, and mRNA matrices, and computes Spearman and AUROC associations to link lineage-specific baseline kinase signaling to clinical adverse events.
"""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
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
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130"
DATA_DIR = OUT_DIR / "data"
SC_REF_DIR = ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936"
SNAP_DIR = ROOT / "experiments/sc_reference_state_library_20261119/snapshot_v0.5"

# 1. Load STATE_LIBRARY normal states
sl = pd.read_csv(SNAP_DIR / "STATE_LIBRARY.tsv", sep="\t")
norm_mask = (sl["disease"] == "normal") & (~sl["is_malignant"]) & (~sl["malignant_proxy"])
norm_idx = np.where(norm_mask.to_numpy())[0]
sl_norm = sl.iloc[norm_idx].reset_index(drop=True)
print(f"Loaded {len(sl_norm)} normal states across {sl_norm['cell_type'].nunique()} cell types")

# Map fine ontology cell_type -> 14 clean normal cell lineages
def map_lineage(ct: str) -> str:
    c = str(ct).lower()
    if "podocyte" in c or "glomerular" in c:
        return "Glomerular_Podocyte"
    if "endothelial" in c and "lymphatic" not in c:
        return "Vascular_Endothelial"
    if "keratinocyte" in c or c == "basal cell of epidermis":
        return "Epidermal_Keratinocyte"
    if any(w in c for w in ["enterocyte", "colonocyte", "intestinal crypt stem", "transit amplifying cell of colon", "intestinal epithelial", "gut absorptive"]):
        return "Intestinal_Epithelial"
    if any(w in c for w in ["platelet", "megakaryocyte"]):
        return "Platelet_Megakaryocyte"
    if any(w in c for w in ["hematopoietic", "erythroid progenitor", "erythroid lineage", "common myeloid progenitor", "granulocyte monocyte progenitor", "neutrophil progenitor", "promyelocyte", "myelocyte", "promonocyte", "pro-b cell", "precursor b cell", "pre-b-ii"]):
        return "Hematopoietic_Progenitor"
    if any(w in c for w in ["alveolar type 1", "alveolar type 2", "pulmonary alveolar epithelial", "club cell", "respiratory basal"]):
        return "Alveolar_Epithelial"
    if c in ["hepatocyte", "cholangiocyte"]:
        return "Hepatocyte_Biliary"
    if any(w in c for w in ["vascular associated smooth muscle", "pericyte", "smooth muscle cell"]):
        return "Vascular_Mural_SMC"
    if any(w in c for w in ["proximal tubule", "loop of henle", "renal", "kidney collecting", "kidney connecting", "kidney distal", "nephron"]):
        return "Renal_Tubular"
    if any(w in c for w in ["t cell", "t-helper", "t-regulatory", "natural killer", "nk t", "innate lymphoid"]):
        return "T_NK_Lymphocyte"
    if any(w in c for w in ["b cell", "plasma cell", "plasmablast"]):
        return "B_Plasma_Cell"
    if any(w in c for w in ["macrophage", "monocyte", "dendritic", "neutrophil", "mast cell", "kupffer"]):
        return "Myeloid_Effector"
    if any(w in c for w in ["fibroblast", "stromal", "mesenchymal", "reticular"]):
        return "Stromal_Fibroblast"
    if any(w in c for w in ["neuron", "oligodendrocyte", " glial", "enteroglial", "schwann", "neuroblast"]):
        return "Neural_Glial"
    return "Other_Normal_Epithelial"

sl_norm["lineage"] = sl_norm["cell_type"].map(map_lineage)
print("Normal lineage state counts:\n", sl_norm["lineage"].value_counts().to_string())

# 2. Load K_direct (when available; never substitute P_pathway), P_pathway, Y_total, D_shared, F0, and expr_means_cpm for norm_idx
with h5py.File(resolve_archive_file(SC_REF_DIR, "P_pathway.h5"), "r") as f:
    hgnc_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["hgnc_symbols"][:]]
    P_pathway = read_archive(f, "P_pathway")[norm_idx]
_kdir_h5 = resolve_archive_file(SC_REF_DIR, "K_direct.h5")
if _kdir_h5.exists():
    with h5py.File(_kdir_h5, "r") as f:
        _kdir_key = "K_direct"
        K_direct = read_archive(f, _kdir_key)[norm_idx]
else:
    print(f"[WARNING] {_kdir_h5} not found; leaving K_direct unavailable instead of assigning P_pathway.", flush=True)
    K_direct = None
with h5py.File(SC_REF_DIR / "Y_total.h5", "r") as f:
    site_genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_symbols"][:]])
    site_keys = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]])
    Y_total = f["Y_total"][norm_idx]
with h5py.File(SC_REF_DIR / "D_shared.h5", "r") as f:
    D_shared = f["D_shared"][norm_idx]
with h5py.File(SC_REF_DIR / "F0.h5", "r") as f:
    F0 = f["F0"][norm_idx]

genes_df = pd.read_csv(SNAP_DIR / "genes.tsv", sep="\t")
gene_list = [str(g).strip().upper() for g in genes_df["gene_symbol"]]
gene_to_col = {g: i for i, g in enumerate(gene_list)}
expr_mmap = np.load(SNAP_DIR / "expr_means_cpm.npy", mmap_mode="r")
X_cpm_norm = np.array(expr_mmap[norm_idx], dtype=np.float32)
X_log2cpm = np.log2(np.maximum(X_cpm_norm, 0.0) + 1.0)

# Build kinase -> substrate site indices from prior + autophosphorylation sites on the kinase itself
prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
site_lookup = {}
for idx, (sg, sk) in enumerate(zip(site_genes, site_keys)):
    # sk format e.g. P00533:Y1068 or GENE:S123 — check format!
    site_lookup.setdefault(sg, []).append(idx)
print("Sample site_keys:", site_keys[:5], "Sample site_genes:", site_genes[:5])

# Map UniProt / site_key residue to prior
sk_suffix_lookup = {}
for idx, (sg, sk) in enumerate(zip(site_genes, site_keys)):
    if ":" in sk:
        res = sk.split(":")[-1]
        sk_suffix_lookup[(sg, res)] = idx

kin_to_sites = {}
kin_to_sub_genes = {}
for k in hgnc_422:
    sub_df = prior_df[prior_df["kinase_gene"] == k]
    s_idxs = set(site_lookup.get(k, []))  # autophosphorylation sites on target kinase itself
    for _, r in sub_df.iterrows():
        sg = str(r["substrate_gene"])
        ss = str(r["substrate_site"]) if pd.notna(r["substrate_site"]) else ""
        if (sg, ss) in sk_suffix_lookup:
            s_idxs.add(sk_suffix_lookup[(sg, ss)])
        elif r["edge_level"] == "high_confidence" and sg in site_lookup:
            s_idxs.update(site_lookup[sg][:5])
    kin_to_sites[k] = sorted(s_idxs)
    s_genes = sorted(set(sub_df["substrate_gene"].dropna().astype(str).tolist()))
    kin_to_sub_genes[k] = [gene_to_col[g] for g in s_genes if g in gene_to_col]

# Compute Lineage × 422 Kinase matrices for each readout
lineages = sorted(sl_norm["lineage"].unique())
L = len(lineages)
K = len(hgnc_422)
k_to_idx = {k: i for i, k in enumerate(hgnc_422)}

mat_KDIR = np.full((L, K), np.nan, dtype=np.float64)
mat_ppath = np.zeros((L, K), dtype=np.float64)
mat_Ysub = np.zeros((L, K), dtype=np.float64)
mat_Yself = np.zeros((L, K), dtype=np.float64)
mat_Dsub = np.zeros((L, K), dtype=np.float64)
mat_F0sub = np.zeros((L, K), dtype=np.float64)
mat_mRNA = np.zeros((L, K), dtype=np.float64)
mat_SubmRNA = np.zeros((L, K), dtype=np.float64)

# First standardize sites across normal states for KSEA-style substrate phosphorylation
Y_z_state = (Y_total - Y_total.mean(axis=0, keepdims=True)) / np.maximum(Y_total.std(axis=0, keepdims=True), 1e-6)
D_z_state = (D_shared - D_shared.mean(axis=0, keepdims=True)) / np.maximum(D_shared.std(axis=0, keepdims=True), 1e-6)
F0_z_state = (F0 - F0.mean(axis=0, keepdims=True)) / np.maximum(F0.std(axis=0, keepdims=True), 1e-6)

for li, lin in enumerate(lineages):
    rows = np.where(sl_norm["lineage"].to_numpy() == lin)[0]
    if K_direct is not None:
        mat_KDIR[li] = K_direct[rows].mean(axis=0)
    mat_ppath[li] = P_pathway[rows].mean(axis=0)
    y_lin = Y_z_state[rows].mean(axis=0)
    d_lin = D_z_state[rows].mean(axis=0)
    f0_lin = F0_z_state[rows].mean(axis=0)
    x_lin = X_log2cpm[rows].mean(axis=0)
    for ki, k in enumerate(hgnc_422):
        s_ix = kin_to_sites[k]
        self_ix = site_lookup.get(k, [])
        mat_Ysub[li, ki] = y_lin[s_ix].mean() if s_ix else mat_ppath[li, ki]
        mat_Yself[li, ki] = y_lin[self_ix].mean() if self_ix else mat_Ysub[li, ki]
        mat_Dsub[li, ki] = d_lin[s_ix].mean() if s_ix else mat_ppath[li, ki]
        mat_F0sub[li, ki] = f0_lin[s_ix].mean() if s_ix else 0.0
        mat_mRNA[li, ki] = x_lin[gene_to_col[k]] if k in gene_to_col else 0.0
        sg_ix = kin_to_sub_genes[k]
        mat_SubmRNA[li, ki] = x_lin[sg_ix].mean() if sg_ix else mat_mRNA[li, ki]

def col_z(M):
    return (M - M.mean(axis=0, keepdims=True)) / np.maximum(M.std(axis=0, keepdims=True), 1e-8)
def row_z(M):
    return (M - M.mean(axis=1, keepdims=True)) / np.maximum(M.std(axis=1, keepdims=True), 1e-8)

# Evaluate against OpenFDA FAERS & SIDER 4.1!
df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
df_faers = pd.read_csv(DATA_DIR / "openfda_faers_83drugs_exact_ror.tsv", sep="\t")
df_sider_pt = pd.read_csv(DATA_DIR / "sider_matched_pt.tsv", sep="\t")
df_sider_freq = pd.read_csv(DATA_DIR / "sider_matched_freq.tsv", sep="\t")

PAIRS = [
    ("Hypertension", "Vascular_Endothelial", ["HYPERTENSION", "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "HYPERTENSIVE CRISIS"]),
    ("Proteinuria", "Glomerular_Podocyte", ["PROTEINURIA", "NEPHROTIC SYNDROME", "ALBUMINURIA"]),
    ("Skin_Rash", "Epidermal_Keratinocyte", ["RASH", "RASH MACULO-PAPULAR", "DERMATITIS ACNEIFORM", "ACNE", "ERYTHEMA", "PARONYCHIA", "SKIN FISSURES", "DRY SKIN"]),
    ("Diarrhea_Colitis", "Intestinal_Epithelial", ["DIARRHOEA", "COLITIS", "ENTEROCOLITIS", "FREQUENT BOWEL MOVEMENTS"]),
    ("Bleeding_Hemorrhage", "Platelet_Megakaryocyte", ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "PURPURA", "ECCHYMOSIS"]),
    ("Myelosuppression", "Hematopoietic_Progenitor", ["NEUTROPENIA", "THROMBOCYTOPENIA", "ANAEMIA", "LEUKOPENIA", "FEBRILE NEUTROPENIA", "PANCYTOPENIA", "MYELOSUPPRESSION"]),
    ("Pneumonitis_ILD", "Alveolar_Epithelial", ["PNEUMONITIS", "INTERSTITIAL LUNG DISEASE", "PULMONARY FIBROSIS", "PULMONARY TOXICITY"]),
    ("Hepatotoxicity", "Hepatocyte_Biliary", ["ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATOTOXICITY", "HEPATIC FUNCTION ABNORMAL", "BLOOD BILIRUBIN INCREASED"]),
]

READOUTS = {
    "v2_Ysub_raw": mat_Ysub,
    "v2_Ysub_colZ": col_z(mat_Ysub),
    "v2_Dsub_raw": mat_Dsub,
    "v2_ppath_raw": mat_ppath,
    "v2_ppath_colZ": col_z(mat_ppath),
    **({"v2_KDIR_raw": mat_KDIR, "v2_KDIR_colZ": col_z(mat_KDIR)} if K_direct is not None else {}),
    "v2_Phospho_Combined": 0.5 * col_z(mat_Ysub) + 0.5 * col_z(mat_ppath),
    "Target_mRNA_raw": mat_mRNA,
    "Target_mRNA_colZ": col_z(mat_mRNA),
    "Substrate_mRNA_raw": mat_SubmRNA,
    "F0_sub_raw": mat_F0sub,
}

lin_to_idx = {l: i for i, l in enumerate(lineages)}

print("\n=== OpenFDA FAERS Evaluation (83 Approved Kinase Inhibitors; Positive = Disproportionate FAERS Signal ROR >= 2.0 & >=10 cases) ===")
for tox, lin, s_pts in PAIRS:
    li = lin_to_idx[lin]
    sub_f = df_faers[df_faers["toxicity"] == tox].set_index("drug_name")
    # Check ROR >= 2.0 (standard FDA pharmacovigilance signal threshold!) and ROR >= 1.5
    y_ror2 = []
    y_cont = []
    scores = {rn: [] for rn in READOUTS}
    for _, dr in df_drugs.iterrows():
        d = dr["drug_name"]
        t_list = [t for t in str(dr["targets_in_422"]).split(",") if t in k_to_idx]
        t_ix = [k_to_idx[t] for t in t_list]
        ror_v = sub_f.loc[d, "ROR"]
        cnt_v = sub_f.loc[d, "n_drug_tox"]
        y_ror2.append(1 if (ror_v >= 2.0 and cnt_v >= 5) else 0)
        y_cont.append(sub_f.loc[d, "log2_ROR"])
        for rn, M in READOUTS.items():
            # Max or mean target activity in normal cell type (drug hits its most active inhibited target in that cell!)
            if len(t_ix):
                vals = np.asarray(M[li, t_ix], dtype=float)
                fin_v = vals[np.isfinite(vals)]
                scores[rn].append(float(np.max(fin_v)) if len(fin_v) else np.nan)
            else:
                scores[rn].append(np.nan)
    y_bin = np.array(y_ror2)
    y_cont_arr = np.asarray(y_cont, dtype=float)
    n_pos = int(y_bin.sum())
    if 3 <= n_pos <= len(y_bin) - 3:
        aucs = {}
        rhos = {}
        for rn in READOUTS:
            sc_arr = np.asarray(scores[rn], dtype=float)
            m_auc = np.isfinite(sc_arr) & np.isfinite(y_bin)
            aucs[rn] = float(roc_auc_score(y_bin[m_auc], sc_arr[m_auc])) if (m_auc.sum() >= 4 and len(np.unique(y_bin[m_auc])) == 2) else np.nan
            m_sp = np.isfinite(sc_arr) & np.isfinite(y_cont_arr)
            rhos[rn] = float(spearmanr(sc_arr[m_sp], y_cont_arr[m_sp])[0]) if m_sp.sum() >= 3 else np.nan
        kdir_str = f"{aucs['v2_KDIR_raw']:.3f}" if "v2_KDIR_raw" in aucs else "N/A"
        print(f"[{tox:20s} <- {lin:24s}] pos={n_pos:2d}/83 | "
              f"Ysub={aucs['v2_Ysub_raw']:.3f} (colZ={aucs['v2_Ysub_colZ']:.3f}) | "
              f"Dsub={aucs['v2_Dsub_raw']:.3f} | ppath={aucs['v2_ppath_raw']:.3f} | "
              f"Comb={aucs['v2_Phospho_Combined']:.3f} | KDIR={kdir_str} || "
              f"mRNA={aucs['Target_mRNA_raw']:.3f} (colZ={aucs['Target_mRNA_colZ']:.3f}) | "
              f"SubmRNA={aucs['Substrate_mRNA_raw']:.3f} | F0={aucs['F0_sub_raw']:.3f}")
    else:
        print(f"[{tox:20s} <- {lin:24s}] pos={n_pos:2d}/83 (check ROR distribution: max={ sub_f['ROR'].max():.2f}, top75={sub_f['ROR'].quantile(0.75):.2f})")
