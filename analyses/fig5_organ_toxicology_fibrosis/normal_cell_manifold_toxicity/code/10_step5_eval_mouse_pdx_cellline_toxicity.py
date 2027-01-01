"""Evaluates cross-species and preclinical replication of kinase inhibitor toxicity across
mouse normal organs and in vivo perturbations, patient-derived xenograft body-weight
toxicity and therapeutic windows, human cell-line DepMap and GDSC killing screens, and Tahoe
and sci-Plex perturbation datasets. Exports summary tables with Benjamini-Hochberg false
discovery correction linking preclinical models to human side effects.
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
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon, fisher_exact
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130")))
DATA_DIR = (Path(os.environ["REPRO_DATA_DIR"]) if "REPRO_DATA_DIR" in os.environ and (Path(os.environ["REPRO_DATA_DIR"]) / "fda_kinase_inhibitors_raw_check.tsv").exists() else ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130/data")
TAB_DIR = OUT_DIR / "tables"

df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
drug_list = df_drugs["drug_name"].tolist()
df_faers = pd.read_csv(DATA_DIR / "openfda_faers_83drugs_exact_ror.tsv", sep="\t")
z_hpa = np.load(DATA_DIR / "hpa155_normal_sc_v2_decoded.npz", allow_pickle=True)
hpa_cts = [str(x) for x in z_hpa["cell_types"]]
hpa_c2i = {c: i for i, c in enumerate(hpa_cts)}

with h5py.File(resolve_archive_file(ROOT / "01_data/03_results/atlas_v2/mouse/TMS.Skin", "P_pathway.h5"), "r") as f:
    hgnc_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["hgnc_symbols"][:]]
    kdir_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["enzyme_names" if "enzyme_names" in f else "enzyme_422_names"][:]]
k2i = {h: i for i, h in enumerate(hgnc_422)}
for i, e in enumerate(kdir_names):
    k2i[e] = i
drug_t_indices = [sorted({k2i[t.strip()] for t in str(dr["all_targets"]).split(",") if t.strip() in k2i}) for _, dr in df_drugs.iterrows()]


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving NaN positions."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ord = pv[order] * (float(m) / ranks)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = q_ord
    q[ok] = q_valid
    return q


def _load_mgi_mouse_to_human(root_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Load strict MGI 1:1 mouse-to-human ortholog table (HOM_MouseHumanSequence.rpt)."""
    hom_p = root_dir / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt"
    exact_m: dict[str, str] = {}
    cf_m: dict[str, str] = {}
    if hom_p.is_file():
        hom_df = pd.read_csv(hom_p, sep="\t", dtype=str)
        for _, grp in hom_df.groupby("DB Class Key"):
            mo = grp[grp["NCBI Taxon ID"] == "10090"]
            hu = grp[grp["NCBI Taxon ID"] == "9606"]
            if len(mo) == 1 and len(hu) == 1:
                ms = str(mo["Symbol"].iloc[0]).strip()
                hs = str(hu["Symbol"].iloc[0]).strip().upper()
                if ms and hs:
                    exact_m[ms] = hs
                    cf_m.setdefault(ms.casefold(), hs)
    return exact_m, cf_m


MGI_M2H_EXACT, MGI_M2H_CF = _load_mgi_mouse_to_human(ROOT)


def _map_mouse_gene_to_human(sym: str) -> str:
    s = str(sym).strip()
    if not s:
        return ""
    if s in MGI_M2H_EXACT:
        return MGI_M2H_EXACT[s]
    if s.casefold() in MGI_M2H_CF:
        return MGI_M2H_CF[s.casefold()]
    return ""


def _agg_t(vec: np.ndarray, t_ix: list[int], mode: str = "mean") -> float:
    if not t_ix:
        return float("nan")
    return float(np.mean(vec[t_ix])) if mode == "mean" else float(np.max(vec[t_ix]))


def _safe_roc(y: np.ndarray, s) -> float:
    sa = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(sa) & np.isfinite(y)
    if int(ok.sum()) < 4 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], sa[ok]))


def _safe_mwu_gt(y: np.ndarray, s) -> float:
    sa = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(sa) & np.isfinite(y)
    pos = sa[ok & (y == 1)]
    neg = sa[ok & (y == 0)]
    if len(pos) < 2 or len(neg) < 2:
        return float("nan")
    return float(mannwhitneyu(pos, neg, alternative="greater")[1])

# ==============================================================================
# LAYER 1A: NORMAL MOUSE ORGANS (TMS + ENCODE) -> HUMAN FDA SIDE EFFECTS
# ==============================================================================
print("=================================================================")
print("LAYER 1A: NORMAL MOUSE ORGANS (TMS + ENCODE) -> HUMAN SIDE EFFECTS")
print("=================================================================")

m_man = pd.read_csv(ROOT / "01_data/mouse_bulk_rna_atlas_20261125/MOUSE_ATLAS_MANIFEST.tsv", sep="\t").set_index("cohort_id")

def load_mouse_cohort(cid):
    ep = resolve_archive_file(ROOT / f"01_data/03_results/atlas_v2/mouse/{cid}", "P_pathway.h5")
    with h5py.File(ep, "r") as f:
        et = np.nanmean(read_archive(f, "P_pathway")[:], axis=0)
    expr_p = m_man.loc[cid, "expression_path"]
    df_e = pd.read_csv(expr_p, sep="\t", index_col=0)
    X = np.maximum(df_e.to_numpy(dtype=np.float64), 0.0)
    X_cpm = X / np.maximum(X.sum(axis=0, keepdims=True), 1e-12) * 1e6
    g_mean_log2 = np.log2(X_cpm + 1.0).mean(axis=1)
    g_h_map: dict[str, float] = {}
    for g, val in zip(df_e.index, g_mean_log2):
        hs = _map_mouse_gene_to_human(str(g))
        if hs:
            g_h_map[hs] = float(val)
    mr = np.array([g_h_map.get(k, 0.0) for k in hgnc_422], dtype=np.float64)
    return et, mr

MOUSE_ORGAN_PAIRS = [
    ("Hypertension", "Hypertension", "Mouse Heart & Microvasculature", "Mouse heart and microvasculature-rich tissue", ["TMS.Heart", "ENCODE.heart"]),
    ("Skin_Rash", "Skin_Rash", "Mouse Whole Skin", "Mouse full-thickness skin tissue", ["TMS.Skin"]),
    ("Diarrhea_Colitis", "Diarrhea_Colitis", "Mouse Small Intestine & Gut", "Mouse small intestine and gut tissue", ["TMS.Small_Intestine", "ENCODE.intestine", "ENCODE.small_intestine"]),
    ("Bleeding_Hemorrhage", "Bleeding_Hemorrhage", "Mouse Spleen & Bone Marrow", "Mouse spleen and bone marrow hematopoietic tissue", ["TMS.Spleen", "TMS.Marrow", "ENCODE.spleen"]),
    ("Myelosuppression", "Myelosuppression", "Mouse Bone Marrow & WBC", "Mouse bone marrow and peripheral leukocytes", ["TMS.Marrow", "TMS.WBC"]),
    ("Pneumonitis_ILD", "", "Mouse Lung", "Mouse normal lung tissue", ["TMS.Lung", "ENCODE.lung"]),
    ("Hepatotoxicity", "Hepatotoxicity", "Mouse Liver", "Mouse normal liver", ["TMS.Liver", "ENCODE.liver"]),
]

mouse_cache = {}
for _, _, _, _, cids in MOUSE_ORGAN_PAIRS:
    for c in cids:
        if c not in mouse_cache:
            mouse_cache[c] = load_mouse_cohort(c)

mouse_organ_rows = []
for tox_en, tox_zh, m_en, m_zh, cids in MOUSE_ORGAN_PAIRS:
    et_v = np.mean([mouse_cache[c][0] for c in cids], axis=0)
    mr_v = np.mean([mouse_cache[c][1] for c in cids], axis=0)

    sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
    yb = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in drug_list])

    s_et_mean = np.array([_agg_t(et_v, t_ix, "mean") for t_ix in drug_t_indices], dtype=np.float64)
    s_et_max = np.array([_agg_t(et_v, t_ix, "max") for t_ix in drug_t_indices], dtype=np.float64)
    s_mr_mean = np.array([_agg_t(mr_v, t_ix, "mean") for t_ix in drug_t_indices], dtype=np.float64)
    s_mr_max = np.array([_agg_t(mr_v, t_ix, "max") for t_ix in drug_t_indices], dtype=np.float64)
    ok_m = np.isfinite(s_et_mean) & np.isfinite(yb)

    auc_et = _safe_roc(yb, s_et_mean)
    auc_et_x = _safe_roc(yb, s_et_max)
    auc_mr = _safe_roc(yb, s_mr_mean)
    auc_mr_x = _safe_roc(yb, s_mr_max)
    p_mwu = _safe_mwu_gt(yb, s_et_max)

    mouse_organ_rows.append({
        "section": "Normal_Mouse_Organs_to_Human_FAERS",
        "toxicity_en": tox_en, "toxicity_zh": tox_zh,
        "mouse_source_en": m_en, "mouse_source_zh": m_zh,
        "cohorts": ";".join(cids),
        "n_drugs": int(ok_m.sum()), "n_pos": int(yb[ok_m].sum()),
        "v2_Signal_MeanTarget_AUROC": round(auc_et, 4),
        "v2_Signal_MaxTarget_AUROC": round(auc_et_x, 4),
        "Mouse_mRNA_MeanTarget_AUROC": round(auc_mr, 4),
        "Mouse_mRNA_MaxTarget_AUROC": round(auc_mr_x, 4),
        "Gain_MaxTarget_vs_mRNA": round(auc_et_x - auc_mr_x, 4),
        "MWU_p_MaxTarget": p_mwu,
    })
    print(f"Mouse [{tox_zh:8s} <- {m_zh:14s}]: v2={auc_et:.3f} (MaxTarget={auc_et_x:.3f}) vs Mouse_mRNA={auc_mr:.3f} (MaxTarget={auc_mr_x:.3f}) | p={p_mwu:.4g}")

df_mouse_org = pd.DataFrame(mouse_organ_rows)
print(f"--> Mouse 7-Organ Mean: v2={df_mouse_org['v2_Signal_MeanTarget_AUROC'].mean():.4f} (MaxTarget={df_mouse_org['v2_Signal_MaxTarget_AUROC'].mean():.4f}) vs Mouse mRNA={df_mouse_org['Mouse_mRNA_MeanTarget_AUROC'].mean():.4f}")

# ==============================================================================
# LAYER 1B: IN-VIVO MOUSE TKI & GENETIC ORGAN TOXICITY PERTURBATION COHORTS
# ==============================================================================
print("\n=================================================================")
print("LAYER 1B: IN-VIVO MOUSE DRUG & KNOCKOUT ORGAN INJURY COHORTS")
print("=================================================================")
zs_dir = ROOT / "01_data/mouse_bulk_rna_atlas_20261125/zero_shot_20261129"

MOUSE_PERT_CASES = [
    ("GEO.GSE98973.Heart.TKI_panel", "Control", "Erlotinib", "Cardiac safety control: erlotinib-treated mouse heart", "Cardiac-sparing EGFR TKI control (Mouse Heart)", ["EGFR"], ["AKT1", "MAPK1", "CDK4"]),
    ("GEO.GSE98973.Heart.TKI_panel", "Control", "Sorafenib", "Cardiotoxicity: sorafenib-treated mouse heart", "Cardiotoxic Sorafenib (Mouse Heart)", ["KDR", "BRAF", "RAF1", "PDGFRB"], ["AKT1", "MAPK1", "CDK2"]),
    ("GEO.GSE98973.Heart.TKI_panel", "Control", "Sunitinib", "Cardiotoxicity: sunitinib-treated mouse heart", "Cardiotoxic Sunitinib (Mouse Heart)", ["KDR", "PDGFRB", "KIT", "FLT1"], ["CDK2", "CDK4", "GSK3B"]),
    ("GEO.GSE328472.Heart.osimertinib", "Vehicle", "Osimertinib", "Heart failure toxicity: osimertinib-treated mouse heart", "Osimertinib heart-failure model (Mouse Heart)", ["EGFR", "ERBB2"], ["CDK4", "MAPK1", "MAPK8"]),
    ("GEO.GSE327921.Heart.sorafenib_plx3397", "ctrl", "sorafenib", "Cardiotoxicity independent replication: sorafenib-treated mouse heart", "Sorafenib cardiotoxicity replication (Mouse Heart)", ["KDR", "BRAF", "RAF1"], ["GSK3B", "CDK2", "MAPK14"]),
    ("GEO.GSE333536.Heart.trametinib", "Vehicle", "Trametinib", "Cardiomyopathy toxicity: trametinib-treated mouse heart", "Trametinib cardiomyopathy model (Mouse Heart)", ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], ["GSK3B", "PRKAA2", "CDK2"]),
    ("GEO.GSE314320.Skin.Egfr_cKO", "WT", "Egfr_cKO", "Skin rash genetic model: mouse epidermis-specific Egfr knockout", "Epidermal Egfr knockout skin-rash model (Mouse Skin)", ["EGFR"], ["MAPK3", "MAPK1", "RAF1"]),
]

mouse_pert_rows = []
for cid, ctrl_g, trt_g, zh_label, en_label, t_kins, down_kins in MOUSE_PERT_CASES:
    with h5py.File(resolve_archive_file(ROOT / f"01_data/03_results/atlas_v2/mouse/{cid}", "P_pathway.h5"), "r") as f:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
        et = read_archive(f, "P_pathway")[:]
    s_df = pd.read_csv(zs_dir / cid / "samples.tsv", sep="\t").set_index("sample_id")
    df_e = pd.read_csv(zs_dir / cid / "expression.tsv.gz", sep="\t", index_col=0)
    X = np.maximum(df_e.to_numpy(dtype=np.float64), 0.0)
    X_cpm = X / np.maximum(X.sum(axis=0, keepdims=True), 1e-12) * 1e6
    X_log2 = np.log2(X_cpm + 1.0)
    g2r = {}
    for i, g in enumerate(df_e.index):
        hs = _map_mouse_gene_to_human(str(g))
        if hs and hs not in g2r:
            g2r[hs] = i
    c2i = {c: i for i, c in enumerate(df_e.columns)}

    ix_c = [i for i, s in enumerate(sids) if s in s_df.index and s_df.loc[s, "group"] == ctrl_g]
    ix_t = [i for i, s in enumerate(sids) if s in s_df.index and s_df.loc[s, "group"] == trt_g]
    ec_ix = [c2i[sids[i]] for i in ix_c]
    et_ix = [c2i[sids[i]] for i in ix_t]

    t_kix = [k2i[k] for k in t_kins if k in k2i]
    d_kix = [k2i[k] for k in down_kins if k in k2i]
    t_gix = [g2r[k] for k in t_kins if k in g2r]
    d_gix = [g2r[k] for k in down_kins if k in g2r]

    dv2_target = float(et[ix_t][:, t_kix].mean() - et[ix_c][:, t_kix].mean())
    dv2_down = float(et[ix_t][:, d_kix].mean() - et[ix_c][:, d_kix].mean())
    dmr_target = float(X_log2[t_gix][:, et_ix].mean() - X_log2[t_gix][:, ec_ix].mean())
    dmr_down = float(X_log2[d_gix][:, et_ix].mean() - X_log2[d_gix][:, ec_ix].mean())

    diff_all = et[ix_t].mean(axis=0) - et[ix_c].mean(axis=0)
    top3_dn = "; ".join([f"{hgnc_422[j]}({diff_all[j]:+.3f})" for j in np.argsort(diff_all)[:3]])
    mouse_pert_rows.append({
        "cohort_id": cid, "treatment": trt_g, "control": ctrl_g,
        "n_treated": len(ix_t), "n_control": len(ix_c),
        "label_zh": zh_label, "label_en": en_label,
        "drug_targets": ",".join(t_kins),
        "downstream_survival_kinases": ",".join(down_kins),
        "delta_v2_target_signal": round(dv2_target, 4),
        "delta_mRNA_target_log2CPM": round(dmr_target, 4),
        "delta_v2_survival_kinases": round(dv2_down, 4),
        "delta_mRNA_survival_log2CPM": round(dmr_down, 4),
        "top3_suppressed_kinases_in_organ": top3_dn,
    })
    print(f"  {zh_label}: Target v2={dv2_target:+.3f} (mRNA={dmr_target:+.3f}) | Survival({','.join(down_kins)}) v2={dv2_down:+.3f} (mRNA={dmr_down:+.3f}) | Top3DN: {top3_dn}")

df_mouse_pert = pd.DataFrame(mouse_pert_rows)
df_mouse_org["MWU_q_BH_MaxTarget"] = bh_fdr(df_mouse_org["MWU_p_MaxTarget"])
df_mouse_org.to_csv(TAB_DIR / "TABLE6A_MOUSE_NORMAL_ORGANS_TO_HUMAN_SIDE_EFFECTS.tsv", sep="\t", index=False)
df_mouse_pert.to_csv(TAB_DIR / "TABLE6B_MOUSE_INVIVO_TKI_ORGAN_TOXICITY_PERTURBATIONS.tsv", sep="\t", index=False)

# ==============================================================================
# LAYER 2: PDX IN-VIVO HOST BODY-WEIGHT TOXICITY, SPECIES TRAP & THERAPEUTIC WINDOW
# ==============================================================================
print("\n=================================================================")
print("LAYER 2: PDX IN-VIVO BODY-WEIGHT TOXICITY & THERAPEUTIC WINDOW")
print("=================================================================")

em = pd.read_csv(ROOT / "01_data/pdx_public_20261031/zenodo_xeva_pdxe/tsv/Xeva_PDXE_tsv/experiment_measurements.tsv", sep="\t")
mod = pd.read_csv(ROOT / "01_data/pdx_public_20261031/zenodo_xeva_pdxe/tsv/Xeva_PDXE_tsv/model.tsv", sep="\t")
smod = pd.read_csv(ROOT / "01_data/pdx_public_20261031/zenodo_xeva_pdxe/tsv/Xeva_PDXE_tsv/sensitivity_model.tsv", sep="\t")

em_valid = em[em["body.weight"].notna() & (em["body.weight"] > 5)].sort_values(["model.id", "time"])
em_21 = em_valid[em_valid["time"] <= 21]
bw0 = em_valid.groupby("model.id")["body.weight"].first()
bw_min21 = em_21.groupby("model.id")["body.weight"].min()
bw_pct21 = ((bw_min21 / bw0) - 1.0) * 100.0

df_bw = pd.DataFrame({"bw0": bw0, "bw_min21": bw_min21, "bw_min_pct21": bw_pct21}).reset_index()
df_bw = df_bw.merge(mod[["model.id", "patient.id", "drug", "tissue"]], on="model.id", how="left")
df_bw = df_bw.merge(smod[["model.id", "mRECIST", "best.average.response"]], on="model.id", how="left")
ctrl_bw = df_bw[df_bw["drug"] == "untreated"].groupby("patient.id")["bw_min_pct21"].mean().rename("ctrl_bw_pct21")
df_bw = df_bw.merge(ctrl_bw, on="patient.id", how="left")
df_bw["net_bw_loss_pct"] = -(df_bw["bw_min_pct21"] - df_bw["ctrl_bw_pct21"])

PDXE_KINASE_REGIMENS = [
    ("erlotinib", "small_molecule", ["EGFR"]),
    ("LFW527 + everolimus", "small_molecule", ["IGF1R", "INSR", "MTOR", "RPS6KB1"]),
    ("BYL719 + LEE011", "small_molecule", ["AKT1", "AKT2", "MTOR", "CDK4", "CDK6"]),
    ("BYL719 + LGH447", "small_molecule", ["AKT1", "AKT2", "MTOR", "PIM1", "PIM2", "PIM3"]),
    ("LEE011 + everolimus", "small_molecule", ["CDK4", "CDK6", "MTOR", "RPS6KB1"]),
    ("BYL719 + binimetinib", "small_molecule", ["AKT1", "AKT2", "MTOR", "MAP2K1", "MAP2K2"]),
    ("BYL719 + encorafenib", "small_molecule", ["AKT1", "AKT2", "MTOR", "BRAF", "RAF1"]),
    ("LFW527 + binimetinib", "small_molecule", ["IGF1R", "INSR", "MAP2K1", "MAP2K2"]),
    ("LLM871", "small_molecule", ["FGFR2", "FGFR4"]),
    ("BYL719", "small_molecule", ["AKT1", "AKT2", "MTOR"]),
    ("BKM120", "small_molecule", ["AKT1", "AKT2", "AKT3", "MTOR"]),
    ("BKM120 + binimetinib", "small_molecule", ["AKT1", "AKT2", "MTOR", "MAP2K1", "MAP2K2"]),
    ("BKM120 + encorafenib", "small_molecule", ["AKT1", "AKT2", "MTOR", "BRAF", "RAF1"]),
    ("CLR457", "small_molecule", ["AKT1", "AKT2", "AKT3", "MTOR"]),
    ("BGJ398", "small_molecule", ["FGFR1", "FGFR2", "FGFR3"]),
    ("LEE011", "small_molecule", ["CDK4", "CDK6"]),
    ("LEE011 + binimetinib", "small_molecule", ["CDK4", "CDK6", "MAP2K1", "MAP2K2"]),
    ("LEE011 + encorafenib", "small_molecule", ["CDK4", "CDK6", "BRAF", "RAF1"]),
    ("binimetinib", "small_molecule", ["MAP2K1", "MAP2K2"]),
    ("binimetinib-3.5mpk", "small_molecule", ["MAP2K1", "MAP2K2"]),
    ("trametinib", "small_molecule", ["MAP2K1", "MAP2K2"]),
    ("encorafenib", "small_molecule", ["BRAF", "RAF1"]),
    ("encorafenib + binimetinib", "small_molecule", ["BRAF", "RAF1", "MAP2K1", "MAP2K2"]),
    ("everolimus", "small_molecule", ["MTOR", "RPS6KB1"]),
    ("INC280", "small_molecule", ["MET"]),
    ("INC424", "small_molecule", ["JAK1", "JAK2"]),
    ("INC424 + binimetinib", "small_molecule", ["JAK1", "JAK2", "MAP2K1", "MAP2K2"]),
    ("LDK378", "small_molecule", ["ALK", "IGF1R", "INSR", "ROS1"]),
    ("LGH447", "small_molecule", ["PIM1", "PIM2", "PIM3"]),
    ("LKA136", "small_molecule", ["NTRK1", "NTRK2", "NTRK3"]),
    ("CKX620", "small_molecule", ["MAP2K1", "MAP2K2"]),
    ("cetuximab", "human_mAb", ["EGFR"]),
    ("trastuzumab", "human_mAb", ["ERBB2"]),
    ("figitumumab", "human_mAb", ["IGF1R"]),
    ("LJM716", "human_mAb", ["ERBB2", "EGFR"]),
]

host_cids = ["TMS.Small_Intestine", "TMS.Skin", "TMS.Marrow", "TMS.Liver"]
mouse_host_v2 = np.mean([mouse_cache[c][0] for c in host_cids], axis=0)
mouse_host_mrna = np.mean([mouse_cache[c][1] for c in host_cids], axis=0)
human_gi_skin_marrow_ix = [hpa_c2i[c] for c in ["enterocytes", "colonocytes", "basal keratinocytes", "suprabasal keratinocytes", "hematopoietic stem cells", "erythrocyte progenitors", "neutrophil progenitors", "hepatocytes"]]
human_host_v2 = read_archive(z_hpa, "P_pathway")[human_gi_skin_marrow_ix].mean(axis=0)

pdx_rows = []
reg2targets = {}
for reg_name, mod_type, targets in PDXE_KINASE_REGIMENS:
    sub = df_bw[df_bw["drug"] == reg_name]
    if len(sub) < 10:
        continue
    t_ix = [k2i[t] for t in targets if t in k2i]
    reg2targets[reg_name] = (mod_type, t_ix)
    v2_min = mouse_host_v2.min()
    h_v2_min = human_host_v2.min()
    _is_pi3k_proxy = any(tok in reg_name for tok in ("BYL719", "BKM120", "CLR457"))
    _proxy_ks = [t for t in targets if _is_pi3k_proxy and t in ("AKT1", "AKT2", "AKT3", "MTOR")]
    _direct_ks = [t for t in targets if t not in _proxy_ks]
    pdx_rows.append({
        "regimen": reg_name,
        "modality": mod_type,
        "targets": ",".join(_direct_ks) if _direct_ks else ("PI3K_lipid_kinase" if _is_pi3k_proxy else ",".join(targets)),
        "readout_kinases_in_422": ",".join(targets),
        "is_non_protein_lipid_kinase_proxy": _is_pi3k_proxy,
        "downstream_proxy_targets": ",".join(_proxy_ks),
        "n_readout_targets": len(t_ix),
        "n_pdx_mice": len(sub),
        "median_net_bw_loss_pct": round(float(sub["net_bw_loss_pct"].dropna().median()), 3),
        "median_raw_bw_chg_pct": round(float(sub["bw_min_pct21"].median()), 3),
        "frac_severe_bw_loss_10pct": round(float((sub["bw_min_pct21"] <= -10.0).mean()), 4),
        "orr_cr_pr_pct": round(float(sub["mRECIST"].isin(["CR", "PR"]).mean() * 100.0), 2),
        "mouse_host_v2_mean": round(float(np.mean(mouse_host_v2[t_ix])), 4),
        "mouse_host_v2_max": round(float(np.max(mouse_host_v2[t_ix])), 4),
        "mouse_host_v2_sum": round(float(np.sum(mouse_host_v2[t_ix] - v2_min)), 4),
        "mouse_host_mRNA_mean": round(float(np.mean(mouse_host_mrna[t_ix])), 4),
        "mouse_host_mRNA_max": round(float(np.max(mouse_host_mrna[t_ix])), 4),
        "mouse_host_mRNA_sum": round(float(np.sum(mouse_host_mrna[t_ix])), 4),
        "human_singlecell_host_v2_mean": round(float(np.mean(human_host_v2[t_ix])), 4),
        "human_singlecell_host_v2_max": round(float(np.max(human_host_v2[t_ix])), 4),
    })

df_pdx_tox = pd.DataFrame(pdx_rows)
df_pdx_tox.to_csv(TAB_DIR / "TABLE7A_PDX_INVIVO_REGIMEN_BODYWEIGHT_TOXICITY.tsv", sep="\t", index=False)

sm_pdx = df_pdx_tox[df_pdx_tox["modality"] == "small_molecule"].reset_index(drop=True)
y_pdx_tox = (sm_pdx["median_net_bw_loss_pct"] >= 2.5).astype(int).to_numpy()
auc_pdx_v2 = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_v2_mean"])
auc_pdx_v2_max = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_v2_max"])
auc_pdx_v2_sum = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_v2_sum"])
auc_pdx_mr = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_mRNA_mean"])
auc_pdx_mr_max = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_mRNA_max"])
auc_pdx_mr_sum = roc_auc_score(y_pdx_tox, sm_pdx["mouse_host_mRNA_sum"])
rho_pdx_v2, p_rho_v2 = spearmanr(sm_pdx["mouse_host_v2_mean"], sm_pdx["frac_severe_bw_loss_10pct"])
rho_pdx_v2_max, p_rho_v2_max = spearmanr(sm_pdx["mouse_host_v2_max"], sm_pdx["frac_severe_bw_loss_10pct"])
rho_pdx_v2_sum, p_rho_v2_sum = spearmanr(sm_pdx["mouse_host_v2_sum"], sm_pdx["frac_severe_bw_loss_10pct"])
rho_pdx_mr, p_rho_mr = spearmanr(sm_pdx["mouse_host_mRNA_mean"], sm_pdx["frac_severe_bw_loss_10pct"])
pdx_agg_rows = []
for _agg_nm, _sc_col, _au, _rh, _pr in [
    ("v2_per_target_mean", "mouse_host_v2_mean", auc_pdx_v2, rho_pdx_v2, p_rho_v2),
    ("v2_max_target", "mouse_host_v2_max", auc_pdx_v2_max, rho_pdx_v2_max, p_rho_v2_max),
    ("v2_sum_target_load", "mouse_host_v2_sum", auc_pdx_v2_sum, rho_pdx_v2_sum, p_rho_v2_sum),
    ("mRNA_per_target_mean", "mouse_host_mRNA_mean", auc_pdx_mr, rho_pdx_mr, p_rho_mr),
    ("mRNA_max_target", "mouse_host_mRNA_max", auc_pdx_mr_max, float(spearmanr(sm_pdx["mouse_host_mRNA_max"], sm_pdx["frac_severe_bw_loss_10pct"])[0]), float(spearmanr(sm_pdx["mouse_host_mRNA_max"], sm_pdx["frac_severe_bw_loss_10pct"])[1])),
    ("mRNA_sum_target_load", "mouse_host_mRNA_sum", auc_pdx_mr_sum, float(spearmanr(sm_pdx["mouse_host_mRNA_sum"], sm_pdx["frac_severe_bw_loss_10pct"])[0]), float(spearmanr(sm_pdx["mouse_host_mRNA_sum"], sm_pdx["frac_severe_bw_loss_10pct"])[1])),
]:
    pdx_agg_rows.append({
        "aggregation": _agg_nm,
        "n_small_molecule_regimens": len(sm_pdx),
        "AUROC_net_bw_loss_ge_2p5pct": round(float(_au), 4),
        "MWU_p": _safe_mwu_gt(y_pdx_tox, sm_pdx[_sc_col]),
        "Spearman_rho_severe_10pct_loss": round(float(_rh), 4),
        "Spearman_p": float(_pr),
    })
df_pdx_agg = pd.DataFrame(pdx_agg_rows)
df_pdx_agg["MWU_q_BH"] = bh_fdr(df_pdx_agg["MWU_p"])
df_pdx_agg["Spearman_q_BH"] = bh_fdr(df_pdx_agg["Spearman_p"])
df_pdx_agg.to_csv(TAB_DIR / "TABLE7A_PDX_AGGREGATION_SUMMARY_BH_FDR.tsv", sep="\t", index=False)
print(f"PDX 31 Small-Molecule Regimens (n={sm_pdx['n_pdx_mice'].sum()} mice): v2 mean AUROC={auc_pdx_v2:.4f} (max={auc_pdx_v2_max:.4f}, sum={auc_pdx_v2_sum:.4f}) vs Mouse mRNA mean AUROC={auc_pdx_mr:.4f}")
print(f"  Spearman rho with >=10% severe weight-loss rate: v2 mean={rho_pdx_v2:+.4f} (p={p_rho_v2:.4g}), max={rho_pdx_v2_max:+.4f}, sum={rho_pdx_v2_sum:+.4f} vs Mouse mRNA={rho_pdx_mr:+.4f}")

# PDX Individual Mouse-Level Therapeutic Window (Tumor Efficacy + Host Safety)
with h5py.File(resolve_archive_file(ROOT / "01_data/03_results/atlas_v2/bulk/PDX.Novartis_PDXE_Gao2015", "P_pathway.h5"), "r") as f:
    pdx_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
    pdx_et = read_archive(f, "P_pathway")[:]
sid2row = {s: i for i, s in enumerate(pdx_sids)}
df_pdx_tpm = pd.read_csv(ROOT / "01_data/02_processed/bulk/PDX.Novartis_PDXE_Gao2015/expression_TPM.tsv.gz", sep="\t", index_col=0)
X_pdx_log2 = np.log2(np.maximum(df_pdx_tpm.to_numpy(dtype=np.float64), 0.0) + 1.0)
pdx_g2r = {str(g).strip().upper(): i for i, g in enumerate(df_pdx_tpm.index)}
pdx_c2i = {str(c).strip(): i for i, c in enumerate(df_pdx_tpm.columns)}

# Standardize tumor kinases across the 399 PDX tumors so different pathways are on a fair scale
pdx_et_z = (pdx_et - pdx_et.mean(axis=0, keepdims=True)) / (pdx_et.std(axis=0, keepdims=True) + 1e-8)
mr_422_mat = np.zeros((len(pdx_sids), 422), dtype=np.float64)
for ki, ksym in enumerate(hgnc_422):
    if ksym in pdx_g2r:
        gi = pdx_g2r[ksym]
        for si, sname in enumerate(pdx_sids):
            if sname in pdx_c2i:
                mr_422_mat[si, ki] = X_pdx_log2[gi, pdx_c2i[sname]]
pdx_mr_z = (mr_422_mat - mr_422_mat.mean(axis=0, keepdims=True)) / (mr_422_mat.std(axis=0, keepdims=True) + 1e-8)
host_v2_z = (mouse_host_v2 - mouse_host_v2.mean()) / (mouse_host_v2.std() + 1e-8)
host_mr_z = (mouse_host_mrna - mouse_host_mrna.mean()) / (mouse_host_mrna.std() + 1e-8)

tw_rows = []
for _, r in df_bw.iterrows():
    pid, dname = r["patient.id"], r["drug"]
    if pid not in sid2row or dname not in reg2targets:
        continue
    mod_type, t_ix = reg2targets[dname]
    if mod_type != "small_molecule" or pd.isna(r["mRECIST"]) or pd.isna(r["bw_min_pct21"]):
        continue
    si = sid2row[pid]
    tum_v2 = float(np.mean(pdx_et_z[si, t_ix]))
    tum_mr = float(np.mean(pdx_mr_z[si, t_ix]))
    hst_v2 = float(np.mean(host_v2_z[t_ix]))
    hst_mr = float(np.mean(host_mr_z[t_ix]))
    tw_rows.append({
        "model_id": r["model.id"], "patient_id": pid, "tissue": r["tissue"], "drug": dname,
        "mRECIST": r["mRECIST"], "best_avg_resp": r["best.average.response"],
        "bw_min_pct21": r["bw_min_pct21"], "net_bw_loss_pct": r["net_bw_loss_pct"],
        "is_effective_and_safe": int((r["mRECIST"] in ["CR", "PR"]) and (r["bw_min_pct21"] > -10.0)),
        "is_toxic_failure": int((r["mRECIST"] == "PD") and (r["bw_min_pct21"] <= -10.0)),
        "v2_therapeutic_window": tum_v2 - hst_v2,
        "mRNA_therapeutic_window": tum_mr - hst_mr,
        "tumor_v2_z": tum_v2, "host_v2_z": hst_v2,
        "tumor_mRNA_z": tum_mr, "host_mRNA_z": hst_mr,
    })
df_tw = pd.DataFrame(tw_rows)
df_tw.to_csv(TAB_DIR / "TABLE7B_PDX_INDIVIDUAL_THERAPEUTIC_WINDOW.tsv", sep="\t", index=False)

# Compare Effective & Safe (CR/PR & <10% loss) vs Toxic Failure (PD & >=10% loss) and overall Effective & Safe!
sub_ext = df_tw[(df_tw["is_effective_and_safe"] == 1) | (df_tw["is_toxic_failure"] == 1)]
auc_tw_ext_v2 = roc_auc_score(sub_ext["is_effective_and_safe"], sub_ext["v2_therapeutic_window"])
auc_tw_ext_mr = roc_auc_score(sub_ext["is_effective_and_safe"], sub_ext["mRNA_therapeutic_window"])
auc_tw_all_v2 = roc_auc_score(df_tw["is_effective_and_safe"], df_tw["v2_therapeutic_window"])
auc_tw_all_mr = roc_auc_score(df_tw["is_effective_and_safe"], df_tw["mRNA_therapeutic_window"])

q_hi = df_tw[df_tw["v2_therapeutic_window"] >= df_tw["v2_therapeutic_window"].quantile(0.75)]
q_lo = df_tw[df_tw["v2_therapeutic_window"] <= df_tw["v2_therapeutic_window"].quantile(0.25)]
print(f"PDX Individual Trials (n={len(df_tw)} small-molecule mouse trials across {df_tw['patient_id'].nunique()} patient tumors):")
print(f"  Effective & Safe (CR/PR & <10% weight loss, n={df_tw['is_effective_and_safe'].sum()}) vs All: v2 Window AUROC={auc_tw_all_v2:.4f} vs mRNA Window AUROC={auc_tw_all_mr:.4f}")
print(f"  Effective & Safe (n={sub_ext['is_effective_and_safe'].sum()}) vs Toxic Failure (PD & >=10% weight loss, n={sub_ext['is_toxic_failure'].sum()}): v2 Window AUROC={auc_tw_ext_v2:.4f} vs mRNA Window AUROC={auc_tw_ext_mr:.4f}")
print(f"  Top-25% v2 Window vs Bottom-25% v2 Window: Safe-ORR={q_hi['is_effective_and_safe'].mean()*100:.1f}% vs {q_lo['is_effective_and_safe'].mean()*100:.1f}% | SevereWeightLoss={((q_hi['bw_min_pct21']<=-10).mean()*100):.1f}% vs {((q_lo['bw_min_pct21']<=-10).mean()*100):.1f}%")

# ==============================================================================
# LAYER 3: CELL LINES (DepMap26Q1 Lineages + GDSC/CTRP Killing + Tahoe/sci-Plex Perturbation)
# ==============================================================================
print("\n=================================================================")
print("LAYER 3: CELL LINES (DepMap26Q1, GDSC/CTRP Killing & Tahoe/sci-Plex Perturbation)")
print("=================================================================")

with h5py.File(ROOT / "01_data/03_results/atlas/bulk/depmap_26q1_frozen_v1/rna_reference_quantile.h5", "r") as f:
    dm_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_id"][:]]
    dm_rna = f["rna_reference_quantile"][:]
dm_sid2i = {s: i for i, s in enumerate(dm_sids)}

with h5py.File(ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5", "r") as f:
    rna_vocab_19938 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["axes/rna_vocab_19938"][:]]
    t_names = [(x.decode() if isinstance(x, bytes) else str(x)).strip() for x in f["tahoe_379_drugs/drug_name"][:]]
    t_dE = read_archive(f, "tahoe_379_drugs/delta_P_pathway")[:]
    t_dK = f["tahoe_379_drugs/delta_KSEA_422"][:]
    t_dR = f["tahoe_379_drugs/delta_rna_fit_z_19938"][:]
    s_names = [(x.decode() if isinstance(x, bytes) else str(x)).strip() for x in f["sciplex3_188_drugs_k562/product_name"][:]]
    s_dE = read_archive(f, "sciplex3_188_drugs_k562/delta_P_pathway")[:]
    s_dK = f["sciplex3_188_drugs_k562/delta_KSEA_422"][:]
    s_dR = f["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:]
rv2i = {g: i for i, g in enumerate(rna_vocab_19938)}

gdsc2 = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/GDSC2AUCMatrix.csv", index_col=0)
gdsc1 = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/GDSC1AUCMatrix.csv", index_col=0)
ctrp = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/CTRPAUCMatrix.csv", index_col=0)
pcomp = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/PortalCompounds.csv")
model_meta = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/Model.csv").set_index("ModelID")

drug2killing = {}
for d in drug_list:
    du = d.upper()
    m = pcomp[pcomp["CompoundName"].astype(str).str.upper().eq(du) |
              pcomp["Synonyms"].astype(str).str.upper().apply(lambda s: du in [x.strip() for x in s.split(";")])]
    cids = m["CompoundID"].tolist()
    for mat in [gdsc2, gdsc1, ctrp]:
        hit = [c for c in cids if c in mat.columns]
        if hit:
            drug2killing[d] = (1.0 - mat[hit].mean(axis=1)).dropna()
            break

CELLLINE_PAIRS = [
    ("Hypertension", "Hypertension", "DepMap26Q1.Soft_Tissue", "Soft-tissue tumor cell lines (lacking normal vascular endothelium)", ["Soft Tissue"]),
    ("Skin_Rash", "Skin_Rash", "DepMap26Q1.Head_and_Neck", "Squamous epithelial and keratinocyte cell lines", ["Head and Neck", "Skin"]),
    ("Diarrhea_Colitis", "Diarrhea_Colitis", "DepMap26Q1.Bowel", "Intestinal epithelial cell lines", ["Bowel"]),
    ("Bleeding_Hemorrhage", "Bleeding_Hemorrhage", "DepMap26Q1.Myeloid", "Myeloid and megakaryocytic cell lines", ["Myeloid"]),
    ("Myelosuppression", "Myelosuppression", "DepMap26Q1.Myeloid", "Myeloid hematopoietic cell lines", ["Myeloid"]),
    ("Pneumonitis_ILD", "", "DepMap26Q1.Lung", "Lung epithelial cell lines", ["Lung"]),
    ("Hepatotoxicity", "Hepatotoxicity", "DepMap26Q1.Liver", "Hepatocyte cell lines", ["Liver"]),
]

cl_rows = []
for tox_en, tox_zh, dm_dir, dm_zh, lin_vals in CELLLINE_PAIRS:
    with h5py.File(resolve_archive_file(ROOT / f"01_data/03_results/atlas_v2/bulk/{dm_dir}", "P_pathway.h5"), "r") as f:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
        et_cl = np.nanmean(read_archive(f, "P_pathway")[:], axis=0)
    r_ix = [dm_sid2i[s.split("|")[0]] for s in sids if s.split("|")[0] in dm_sid2i]
    mr_vec_19k = np.where(np.all(np.isnan(dm_rna[r_ix]), axis=0), 0.0, np.nan_to_num(dm_rna[r_ix], nan=0.0).mean(axis=0))
    mr_cl = np.array([mr_vec_19k[rv2i[k]] if k in rv2i else 0.0 for k in hgnc_422])

    sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
    yb = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in drug_list])

    s_v2 = [_agg_t(et_cl, t_ix, "mean") for t_ix in drug_t_indices]
    s_v2x = [_agg_t(et_cl, t_ix, "max") for t_ix in drug_t_indices]
    s_mr = [_agg_t(mr_cl, t_ix, "mean") for t_ix in drug_t_indices]
    s_mr_x = [_agg_t(mr_cl, t_ix, "max") for t_ix in drug_t_indices]

    # Wet-lab GDSC/CTRP selective killing on matched subset
    lin_ach = set(model_meta[model_meta["OncotreeLineage"].isin(lin_vals)].index)
    yk, sk = [], []
    for d, vec in drug2killing.items():
        in_ix = [a for a in vec.index if a in lin_ach]
        out_ix = [a for a in vec.index if a not in lin_ach]
        if len(in_ix) >= 3:
            yk.append(1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0)
            sk.append(float(vec.loc[in_ix].mean() - vec.loc[out_ix].mean()))
    auc_kill = roc_auc_score(yk, sk) if len(set(yk)) > 1 else np.nan

    cl_rows.append({
        "toxicity_en": tox_en, "toxicity_zh": tox_zh,
        "cellline_cohort": dm_dir, "cellline_lineage_zh": dm_zh,
        "n_cell_lines": len(r_ix),
        "CellLine_v2_MeanTarget_AUROC": round(_safe_roc(yb, s_v2), 4),
        "CellLine_v2_MaxTarget_AUROC": round(_safe_roc(yb, s_v2x), 4),
        "CellLine_mRNA_MeanTarget_AUROC": round(_safe_roc(yb, s_mr), 4),
        "CellLine_mRNA_MaxTarget_AUROC": round(_safe_roc(yb, s_mr_x), 4),
        "WetLab_GDSC_CTRP_SelectiveKilling_AUROC": round(auc_kill, 4) if not np.isnan(auc_kill) else np.nan,
        "n_drugs_wetlab_killing": len(yk),
    })

df_cl = pd.DataFrame(cl_rows)
df_cl.to_csv(TAB_DIR / "TABLE8A_CELLLINE_DEPMAP_AND_GDSC_KILLING_TOXICITY.tsv", sep="\t", index=False)
print(df_cl.to_string(index=False))
print("6-Lineage Epithelial/Myeloid Mean (excl. endothelial-absent Soft_Tissue):",
      "v2=", round(df_cl.iloc[1:]["CellLine_v2_MeanTarget_AUROC"].mean(), 4),
      "MaxTarget=", round(df_cl.iloc[1:]["CellLine_v2_MaxTarget_AUROC"].mean(), 4),
      "vs mRNA=", round(df_cl.iloc[1:]["CellLine_mRNA_MeanTarget_AUROC"].mean(), 4),
      "vs mRNA MaxTarget=", round(df_cl.iloc[1:]["CellLine_mRNA_MaxTarget_AUROC"].mean(), 4),
      "vs WetLab Killing=", round(df_cl.iloc[1:]["WetLab_GDSC_CTRP_SelectiveKilling_AUROC"].mean(), 4))

# Zero-Target-Annotation Tahoe-100M / sci-Plex3 Live-Cell Perturbation Table
ck2rv = [rv2i.get(k, -1) for k in hgnc_422]
pert_matched = []
for idx_d, d in enumerate(drug_list):
    dl = d.lower()
    ti = [i for i, n in enumerate(t_names) if n.lower() == dl or n.lower().startswith(dl + " ") or n.lower() == f"(s)-{dl}"]
    si = [i for i, n in enumerate(s_names) if n.lower() == dl or n.lower().startswith(dl + " ") or f"-{dl}" in n.lower()]
    if ti:
        de, dk, dr_19k, src = np.mean(t_dE[ti], axis=0), np.mean(t_dK[ti], axis=0), np.mean(t_dR[ti], axis=0), "Tahoe-100M"
    elif si:
        de, dk, dr_19k, src = np.mean(s_dE[si], axis=0), np.mean(s_dK[si], axis=0), np.mean(s_dR[si], axis=0), "sci-Plex3"
    else:
        continue
    dr_422 = np.array([dr_19k[ix] if ix >= 0 else 0.0 for ix in ck2rv])
    t_ix = drug_t_indices[idx_d]
    z_e = -(de - de.mean()) / (de.std() + 1e-8)
    z_r = -(dr_422 - dr_422.mean()) / (dr_422.std() + 1e-8)
    v2_sup_z = round(float(np.nanmax(z_e[t_ix])), 4) if (len(t_ix) and np.isfinite(z_e[t_ix]).any()) else np.nan
    mr_drop_z = round(float(np.nanmax(z_r[t_ix])), 4) if (len(t_ix) and np.isfinite(z_r[t_ix]).any()) else np.nan
    pert_matched.append({
        "drug_name": d, "source": src,
        "targets": df_drugs.loc[idx_d, "all_targets"],
        "on_target_v2_suppression_Z": v2_sup_z,
        "on_target_mRNA_drop_Z": mr_drop_z,
        "top5_suppressed_kinases_v2": ",".join([hgnc_422[j] for j in np.argsort(dk)[:5]]),
        "_dk": dk, "_dr": dr_422,
    })

hpa_g2i = {str(g): i for i, g in enumerate(z_hpa["gene_names"])}
X_hpa_log2 = np.log2(np.maximum(z_hpa["X_cpm"], 0.0) + 1.0)
mRNA_hpa_422 = np.array([[X_hpa_log2[ci, hpa_g2i[k]] if k in hpa_g2i else 0.0 for k in hgnc_422] for ci in range(len(hpa_cts))])
E_hpa_422 = read_archive(z_hpa, "P_pathway")

HPA_PAIRS = [
    ("Hypertension", "Hypertension", ["vascular endothelial cells"]),
    ("Skin_Rash", "Skin_Rash", ["basal keratinocytes", "suprabasal keratinocytes"]),
    ("Diarrhea_Colitis", "Diarrhea_Colitis", ["enterocytes", "colonocytes", "enteric stem cells", "enteric transient amplifying cells"]),
    ("Bleeding_Hemorrhage", "Bleeding_Hemorrhage", ["platelets", "megakaryocytes", "megakaryocyte progenitors", "megakaryocyte-erythroid progenitors"]),
    ("Myelosuppression", "Myelosuppression", ["hematopoietic stem cells", "erythrocyte progenitors", "neutrophil progenitors", "monocyte progenitors"]),
    ("Pneumonitis_ILD", "", ["alveolar cells type 1", "alveolar cells type 2", "transitional alveolar cells"]),
    ("Hepatotoxicity", "Hepatotoxicity", ["hepatocytes", "cholangiocytes"]),
]

pert_tox_rows = []
for tox_en, tox_zh, clist in HPA_PAIRS:
    c_ix = [hpa_c2i[c] for c in clist]
    cell_v2 = E_hpa_422[c_ix].mean(axis=0)
    cell_mr = mRNA_hpa_422[c_ix].mean(axis=0)
    sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
    yb, sk5, sr5 = [], [], []
    for row in pert_matched:
        d = row["drug_name"]
        yb.append(1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0)
        sk5.append(float(np.mean(cell_v2[np.argsort(row["_dk"])[:5]])))
        sr5.append(float(np.mean(cell_mr[np.argsort(row["_dr"])[:5]])))
    pert_tox_rows.append({
        "toxicity_en": tox_en, "toxicity_zh": tox_zh,
        "n_perturbed_drugs": len(yb), "n_pos": int(sum(yb)),
        "ZeroAnnotation_LiveCell_v2_AUROC": round(roc_auc_score(yb, sk5), 4),
        "ZeroAnnotation_LiveCell_mRNA_AUROC": round(roc_auc_score(yb, sr5), 4),
    })

df_pert_drugs = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in pert_matched])
df_pert_tox = pd.DataFrame(pert_tox_rows)
df_pert_drugs.to_csv(TAB_DIR / "TABLE8B_TAHOE_SCIPLEX_48DRUGS_ONTARGET_SUPPRESSION.tsv", sep="\t", index=False)
df_pert_tox.to_csv(TAB_DIR / "TABLE8C_ZERO_ANNOTATION_PERTURBATION_SIDE_EFFECTS.tsv", sep="\t", index=False)

# ==============================================================================
# UNIFIED SUMMARY TABLE ACROSS ALL 4 BIOLOGICAL SYSTEMS
# ==============================================================================
df_t1 = pd.read_csv(TAB_DIR / "TABLE1_NORMAL_SC_TOXICITY_BENCHMARK.tsv", sep="\t")
df_hpa_base = df_t1[(df_t1["database"] == "FDA_FAERS_83Drugs") & (df_t1["atlas"] == "HPA_Normal_SC_155")].reset_index(drop=True)

_cl_idx = df_cl.set_index("toxicity_en") if "toxicity_en" in df_cl.columns else df_cl
_mo_idx = df_mouse_org.set_index("toxicity_en") if "toxicity_en" in df_mouse_org.columns else df_mouse_org
summary_ladder = [
    {"model_system_zh": "1. ", "model_system_en": "Human Normal Single-Cell Atlas (155 cell types)",
     "endpoint_zh": "FDA FAERS 7 organ-system toxicities (83 drugs)", "v2_primary_metric": round(df_hpa_base["v2_AUROC"].mean(), 4),
     "v2_max_target": round(df_hpa_base["v2_MaxTarget_AUROC"].mean(), 4), "mRNA_control": round(df_hpa_base["Target_mRNA_AUROC"].mean(), 4),
     "key_strength_and_blindspot_zh": f"mean v2={df_hpa_base['v2_AUROC'].mean():.3f} (max={df_hpa_base['v2_MaxTarget_AUROC'].mean():.3f}) vs mRNA={df_hpa_base['Target_mRNA_AUROC'].mean():.3f}"},
    {"model_system_zh": "2. PDX ", "model_system_en": "PDX In-Vivo Drug Trials (31 small-molecule regimens + 4 mAbs)",
     "endpoint_zh": "Host body-weight loss & mAb species control", "v2_primary_metric": round(auc_pdx_v2, 4),
     "v2_max_target": round(auc_pdx_v2_max, 4), "v2_sum_target": round(auc_pdx_v2_sum, 4), "mRNA_control": round(auc_pdx_mr, 4),
     "key_strength_and_blindspot_zh": f"PDX mean={auc_pdx_v2:.3f}, max={auc_pdx_v2_max:.3f}, sum={auc_pdx_v2_sum:.3f} vs mRNA={auc_pdx_mr:.3f}; rho_mean={rho_pdx_v2:+.3f} (p={p_rho_v2:.3g})"},
    {"model_system_zh": "3. ", "model_system_en": "Human Cell Lines & Live-Cell Perturbation (DepMap / GDSC / Tahoe-100M)",
     "endpoint_zh": "6 non-vascular toxicities & perturbation suppression", "v2_primary_metric": round(df_cl.iloc[1:]["CellLine_v2_MeanTarget_AUROC"].mean(), 4),
     "v2_max_target": round(df_cl.iloc[1:]["CellLine_v2_MaxTarget_AUROC"].mean(), 4), "mRNA_control": round(df_cl.iloc[1:]["CellLine_mRNA_MeanTarget_AUROC"].mean(), 4),
     "key_strength_and_blindspot_zh": f"non-vasc mean={df_cl.iloc[1:]['CellLine_v2_MeanTarget_AUROC'].mean():.3f} (max={df_cl.iloc[1:]['CellLine_v2_MaxTarget_AUROC'].mean():.3f}) vs mRNA={df_cl.iloc[1:]['CellLine_mRNA_MeanTarget_AUROC'].mean():.3f}" + (f"; HTN={float(_cl_idx.loc['Hypertension', 'CellLine_v2_MaxTarget_AUROC']):.3f}" if "Hypertension" in _cl_idx.index else "")},
    {"model_system_zh": "4. ", "model_system_en": "Mouse Normal Bulk Organs & In-Vivo TKI Organs",
     "endpoint_zh": "Human FAERS toxicity conservation", "v2_primary_metric": round(df_mouse_org["v2_Signal_MeanTarget_AUROC"].mean(), 4),
     "v2_max_target": round(df_mouse_org["v2_Signal_MaxTarget_AUROC"].mean(), 4), "mRNA_control": round(df_mouse_org["Mouse_mRNA_MeanTarget_AUROC"].mean(), 4),
     "key_strength_and_blindspot_zh": f"mean v2={df_mouse_org['v2_Signal_MeanTarget_AUROC'].mean():.3f} (max={df_mouse_org['v2_Signal_MaxTarget_AUROC'].mean():.3f}) vs mRNA={df_mouse_org['Mouse_mRNA_MeanTarget_AUROC'].mean():.3f}" + (f"; HTN={float(_mo_idx.loc['Hypertension', 'v2_Signal_MeanTarget_AUROC']):.3f}/{float(_mo_idx.loc['Hypertension', 'v2_Signal_MaxTarget_AUROC']):.3f}" if "Hypertension" in _mo_idx.index else "")},
]
pd.DataFrame(summary_ladder).to_csv(TAB_DIR / "TABLE9_PRECLINICAL_TO_CLINICAL_LADDER_SUMMARY.tsv", sep="\t", index=False)
print("\nSaved TABLE6A, TABLE6B, TABLE7A, TABLE7B, TABLE8A, TABLE8B, TABLE8C, TABLE9 successfully!")
