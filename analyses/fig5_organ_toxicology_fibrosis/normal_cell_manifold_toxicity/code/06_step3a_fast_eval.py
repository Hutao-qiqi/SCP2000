"""Cache normal single-cell lineage signaling matrices and accelerate evaluation of kinase inhibitor organ toxicities across human tissues.

Performs vectorized full-slab HDF5 loading and optional NPZ caching across normal reference states, aggregates predicted phosphorylation, kinase activity, and mRNA readouts by cell lineage, and quantifies correlations and AUROC against clinical toxicity profiles.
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130"
DATA_DIR = OUT_DIR / "data"
SC_REF_DIR = ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936"
SNAP_DIR = ROOT / "experiments/sc_reference_state_library_20261119/snapshot_v0.5"

sl = pd.read_csv(SNAP_DIR / "STATE_LIBRARY.tsv", sep="\t")
norm_mask = ((sl["disease"] == "normal") & (~sl["is_malignant"]) & (~sl["malignant_proxy"])).to_numpy()
sl_norm = sl.loc[norm_mask].reset_index(drop=True)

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
lineages = sorted(sl_norm["lineage"].unique())

cache_npz = DATA_DIR / "sc_ref_5686_normal_matrices.npz"
if cache_npz.exists():
    z = np.load(cache_npz, allow_pickle=True)
    hgnc_422 = list(z["hgnc_422"])
    kdir_names = list(read_archive(z, "kdir_names"))
    mat_KDIR = read_archive(z, "mat_KDIR")
    mat_ppath = read_archive(z, "mat_ppath")
    mat_Ysub = z["mat_Ysub"]
    mat_Yself = z["mat_Yself"]
    mat_Dsub = z["mat_Dsub"]
    mat_F0sub = z["mat_F0sub"]
    mat_mRNA = z["mat_mRNA"]
    mat_SubmRNA = z["mat_SubmRNA"]
else:
    # Fast full-slab read [:] then boolean mask!
    with h5py.File(resolve_archive_file(SC_REF_DIR, "P_pathway.h5"), "r") as f:
        hgnc_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["hgnc_symbols"][:]]
        kdir_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["enzyme_names" if "enzyme_names" in f else "enzyme_422_names"][:]]
        P_pathway = np.nan_to_num(read_archive(f, "P_pathway")[:][norm_mask], nan=0.0)
    _kdir_h5 = resolve_archive_file(SC_REF_DIR, "K_direct.h5")
    if _kdir_h5.exists():
        with h5py.File(_kdir_h5, "r") as f:
            _kdir_key = "K_direct"
            if "enzyme_names" in f or "enzyme_422_names" in f:
                kdir_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["enzyme_names" if "enzyme_names" in f else "enzyme_422_names"][:]]
            K_direct = np.nan_to_num(read_archive(f, _kdir_key)[:][norm_mask], nan=0.0)
    else:
        print(f"[WARNING] {_kdir_h5} not found; leaving K_direct unavailable instead of assigning P_pathway.", flush=True)
        K_direct = None
    with h5py.File(SC_REF_DIR / "Y_total.h5", "r") as f:
        site_genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_symbols"][:]])
        site_keys = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]])
        Y_total = np.nan_to_num(f["Y_total"][:][norm_mask], nan=0.0)
    with h5py.File(SC_REF_DIR / "D_shared.h5", "r") as f:
        D_shared = np.nan_to_num(f["D_shared"][:][norm_mask], nan=0.0)
    with h5py.File(SC_REF_DIR / "F0.h5", "r") as f:
        F0 = np.nan_to_num(f["F0"][:][norm_mask], nan=0.0)

    genes_df = pd.read_csv(SNAP_DIR / "genes.tsv", sep="\t")
    gene_list = [str(g).strip().upper() for g in genes_df["gene_symbol"]]
    gene_to_col = {g: i for i, g in enumerate(gene_list)}
    expr_mmap = np.load(SNAP_DIR / "expr_means_cpm.npy", mmap_mode="r")
    X_cpm_norm = np.array(expr_mmap[norm_mask], dtype=np.float32)
    X_log2cpm = np.log2(np.maximum(np.nan_to_num(X_cpm_norm, nan=0.0), 0.0) + 1.0)

    prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    site_lookup = {}
    sk_suffix_lookup = {}
    for idx, (sg, sk) in enumerate(zip(site_genes, site_keys)):
        site_lookup.setdefault(sg, []).append(idx)
        if ":" in sk:
            sk_suffix_lookup[(sg, sk.split(":")[-1])] = idx

    kin_to_sites = {}
    kin_to_sub_genes = {}
    for k in hgnc_422:
        sub_df = prior_df[prior_df["kinase_gene"] == k]
        s_idxs = set(site_lookup.get(k, []))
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

    Y_z_state = (Y_total - Y_total.mean(axis=0, keepdims=True)) / np.maximum(Y_total.std(axis=0, keepdims=True), 1e-6)
    D_z_state = (D_shared - D_shared.mean(axis=0, keepdims=True)) / np.maximum(D_shared.std(axis=0, keepdims=True), 1e-6)
    F0_z_state = (F0 - F0.mean(axis=0, keepdims=True)) / np.maximum(F0.std(axis=0, keepdims=True), 1e-6)

    L, K = len(lineages), len(hgnc_422)
    mat_KDIR = np.full((L, K), np.nan, dtype=np.float64)
    mat_ppath = np.zeros((L, K), dtype=np.float64)
    mat_Ysub = np.zeros((L, K), dtype=np.float64)
    mat_Yself = np.zeros((L, K), dtype=np.float64)
    mat_Dsub = np.zeros((L, K), dtype=np.float64)
    mat_F0sub = np.zeros((L, K), dtype=np.float64)
    mat_mRNA = np.zeros((L, K), dtype=np.float64)
    mat_SubmRNA = np.zeros((L, K), dtype=np.float64)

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

    np.savez_compressed(
        cache_npz, lineages=np.array(lineages), hgnc_422=np.array(hgnc_422), kdir_names=np.array(kdir_names),
        mat_KDIR=mat_KDIR, mat_ppath=mat_ppath, mat_Ysub=mat_Ysub, mat_Yself=mat_Yself,
        mat_Dsub=mat_Dsub, mat_F0sub=mat_F0sub, mat_mRNA=mat_mRNA, mat_SubmRNA=mat_SubmRNA,
    )

# Map both hgnc_422 and kdir_names to index!
k_to_idx = {}
for i, (h, e) in enumerate(zip(hgnc_422, kdir_names)):
    k_to_idx[h] = i
    k_to_idx[e] = i

df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
for _, dr in df_drugs.iterrows():
    t_list = [t for t in str(dr["all_targets"]).split(",") if t in k_to_idx]
    if not t_list:
        print("EMPTY TARGETS:", dr["drug_name"], dr["all_targets"])

def col_z(M):
    return (M - M.mean(axis=0, keepdims=True)) / np.maximum(M.std(axis=0, keepdims=True), 1e-8)

READOUTS = {
    "v2_Ysub_colZ": col_z(mat_Ysub),
    "v2_Yself_colZ": col_z(mat_Yself),
    "v2_Dsub_colZ": col_z(mat_Dsub),
    "v2_ppath_colZ": col_z(mat_ppath),
    **({"v2_KDIR_colZ": col_z(mat_KDIR)} if (np.isfinite(mat_KDIR).any() and not np.allclose(mat_KDIR, mat_ppath, equal_nan=True)) else {}),
    "v2_Phospho_Comb": 0.5 * col_z(mat_Ysub) + 0.5 * col_z(mat_Dsub),
    "Target_mRNA_raw": mat_mRNA,
    "Target_mRNA_colZ": col_z(mat_mRNA),
    "Sub_mRNA_colZ": col_z(mat_SubmRNA),
    "F0_sub_colZ": col_z(mat_F0sub),
}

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

lin_to_idx = {l: i for i, l in enumerate(lineages)}

print("\n=== 1. OpenFDA FAERS AUROC (83 Approved Kinase Inhibitors; Signal: ROR >= 2.0 & >=5 cases, or Top Quartile ROR when ROR>=2 has <5 drugs) ===")
for agg_mode in ["mean", "max"]:
    print(f"\n--- Target Aggregation: {agg_mode.upper()} ---")
    for tox, lin, s_pts in PAIRS:
        li = lin_to_idx[lin]
        sub_f = df_faers[df_faers["toxicity"] == tox].set_index("drug_name")
        y_ror2 = []
        y_q75 = []
        q75_thr = sub_f["ROR"].quantile(0.75)
        y_cont = []
        scores = {rn: [] for rn in READOUTS}
        for _, dr in df_drugs.iterrows():
            d = dr["drug_name"]
            t_ix = [k_to_idx[t] for t in str(dr["all_targets"]).split(",") if t in k_to_idx]
            ror_v = float(sub_f.loc[d, "ROR"])
            cnt_v = int(sub_f.loc[d, "n_drug_tox"])
            y_ror2.append(1 if (ror_v >= 2.0 and cnt_v >= 5) else 0)
            y_q75.append(1 if ror_v >= q75_thr else 0)
            y_cont.append(float(sub_f.loc[d, "log2_ROR"]))
            for rn, M in READOUTS.items():
                vals = M[li, t_ix] if len(t_ix) else np.array([np.nan])
                fin_v = vals[np.isfinite(vals)]
                if len(fin_v) == 0:
                    scores[rn].append(np.nan)
                else:
                    scores[rn].append(float(np.mean(fin_v) if agg_mode == "mean" else np.max(fin_v)))
        yb = np.array(y_ror2)
        lbl_mode = "ROR>=2"
        if yb.sum() < 5 or yb.sum() > len(yb) - 5:
            yb = np.array(y_q75)
            lbl_mode = f"Top25%(ROR>={q75_thr:.2f})"
        y_cont_arr = np.asarray(y_cont, dtype=float)
        aucs = {}
        rhos = {}
        n_drugs_valid = {}
        for rn in READOUTS:
            sc_arr = np.asarray(scores[rn], dtype=float)
            m_auc = np.isfinite(sc_arr) & np.isfinite(yb)
            n_drugs_valid[rn] = int(m_auc.sum())
            aucs[rn] = float(roc_auc_score(yb[m_auc], sc_arr[m_auc])) if (m_auc.sum() >= 4 and len(np.unique(yb[m_auc])) == 2) else np.nan
            m_sp = np.isfinite(sc_arr) & np.isfinite(y_cont_arr)
            rhos[rn] = float(spearmanr(sc_arr[m_sp], y_cont_arr[m_sp])[0]) if m_sp.sum() >= 3 else np.nan
        kdirz_str = f"{aucs['v2_KDIR_colZ']:.3f}" if "v2_KDIR_colZ" in aucs else "N/A"
        print(f"[{tox:19s}<-{lin:23s}] {lbl_mode:18s} pos={yb.sum():2d}/83 | "
              f"YsubZ={aucs['v2_Ysub_colZ']:.3f} DsubZ={aucs['v2_Dsub_colZ']:.3f} EtransZ={aucs['v2_ppath_colZ']:.3f} KDIRZ={kdirz_str} || "
              f"mRNA_raw={aucs['Target_mRNA_raw']:.3f} mRNA_Z={aucs['Target_mRNA_colZ']:.3f} SubRNA_Z={aucs['Sub_mRNA_colZ']:.3f} | "
              f"rho(YsubZ)={rhos['v2_Ysub_colZ']:+.2f} vs mRNA_raw={rhos['Target_mRNA_raw']:+.2f}")

print("\n=== 2. SIDER 4.1 Drug-Label Incidence Evaluation (25 SIDER-Indexed Approved Kinase Inhibitors) ===")
sider_drugs = sorted(df_sider_pt["drug_name"].unique())
for tox, lin, s_pts in PAIRS:
    li = lin_to_idx[lin]
    # Check max label frequency in SIDER meddra_freq (or binary presence in meddra_all_se)
    freqs = []
    pres = []
    scores = {rn: [] for rn in READOUTS}
    for d in sider_drugs:
        dr = df_drugs[df_drugs["drug_name"] == d].iloc[0]
        t_ix = [k_to_idx[t] for t in str(dr["all_targets"]).split(",") if t in k_to_idx]
        sub_pt = df_sider_pt[(df_sider_pt["drug_name"] == d) & (df_sider_pt["pt_upper"].isin(s_pts))]
        sub_fr = df_sider_freq[(df_sider_freq["drug_name"] == d) & (df_sider_freq["pt_upper"].isin(s_pts))]
        pres.append(1 if len(sub_pt) > 0 else 0)
        fv = sub_fr["freq_val"].dropna().max() if len(sub_fr["freq_val"].dropna()) > 0 else (0.01 if len(sub_pt) > 0 else 0.0)
        freqs.append(fv)
        for rn, M in READOUTS.items():
            vals = M[li, t_ix] if len(t_ix) else np.array([np.nan])
            fin_v = vals[np.isfinite(vals)]
            scores[rn].append(float(np.mean(fin_v)) if len(fin_v) else np.nan)
    freqs = np.asarray(freqs, dtype=float)
    # High-incidence FDA label side effect (>=10% common/very common or top-tertile when ubiquitous on oncology labels)
    yb = (freqs >= 0.10).astype(int)
    lbl_s = "Freq>=10%"
    if yb.sum() < 4 or yb.sum() > len(yb) - 4:
        yb = (freqs > np.median(freqs)).astype(int)
        lbl_s = f">Med({np.median(freqs)*100:.1f}%)"
    if 3 <= yb.sum() <= len(yb) - 3:
        aucs = {}
        rhos = {}
        for rn in READOUTS:
            sc_arr = np.asarray(scores[rn], dtype=float)
            m_auc = np.isfinite(sc_arr) & np.isfinite(yb)
            aucs[rn] = float(roc_auc_score(yb[m_auc], sc_arr[m_auc])) if (m_auc.sum() >= 4 and len(np.unique(yb[m_auc])) == 2) else np.nan
            m_sp = np.isfinite(sc_arr) & np.isfinite(freqs)
            rhos[rn] = float(spearmanr(sc_arr[m_sp], freqs[m_sp])[0]) if m_sp.sum() >= 3 else np.nan
        print(f"SIDER [{tox:19s}<-{lin:23s}] {lbl_s:13s} pos={yb.sum():2d}/25 | "
              f"YsubZ={aucs['v2_Ysub_colZ']:.3f} DsubZ={aucs['v2_Dsub_colZ']:.3f} EtransZ={aucs['v2_ppath_colZ']:.3f} || "
              f"mRNA_raw={aucs['Target_mRNA_raw']:.3f} mRNA_Z={aucs['Target_mRNA_colZ']:.3f} SubRNA_Z={aucs['Sub_mRNA_colZ']:.3f} | "
              f"rho(YsubZ)={rhos['v2_Ysub_colZ']:+.2f} vs mRNA_raw={rhos['Target_mRNA_raw']:+.2f}")
