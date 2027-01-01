"""Generates the main publication figure linking normal human cell-type kinase activity
profiles from the Human Protein Atlas and toxicity benchmark tables to clinical trial
efficacy and adverse-event outcomes, including I-SPY2, ICON7, and single-regimen survival
tables. Renders vector PDF and raster PNG outputs to visualize therapeutic window trade-offs
between tumor response and organ toxicity.
"""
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
import os, io, re, base64
from scipy.stats import wilcoxon
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import font_manager
from PIL import Image

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130")))
DATA_DIR = (Path(os.environ["REPRO_DATA_DIR"]) if "REPRO_DATA_DIR" in os.environ and (Path(os.environ["REPRO_DATA_DIR"]) / "fda_kinase_inhibitors_raw_check.tsv").exists() else ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130/data")
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

CELL_ROWS = [
    ("Vascular_Endothelial\nVascular Endothelium", ["vascular endothelial cells"]),
    ("Epidermal_Keratinocyte\nEpidermal Keratinocyte", ["basal keratinocytes", "suprabasal keratinocytes"]),
    ("Intestinal_Epithelial\nIntestinal Epithelium", ["enterocytes", "colonocytes", "enteric stem cells", "enteric transient amplifying cells"]),
    ("Platelet_Megakaryocyte\nPlatelet / Megakaryocyte", ["platelets", "megakaryocytes", "megakaryocyte progenitors", "megakaryocyte-erythroid progenitors"]),
    ("Hematopoietic_Progenitor\nMarrow Progenitor", ["hematopoietic stem cells", "erythrocyte progenitors", "neutrophil progenitors", "monocyte progenitors", "megakaryocyte-erythroid progenitors"]),
    ("Alveolar_Epithelial\nAlveolar Epithelium", ["alveolar cells type 1", "alveolar cells type 2", "transitional alveolar cells"]),
    ("Hepatocyte_Biliary\nHepatocyte / Biliary", ["hepatocytes", "cholangiocytes"]),
]

DRUG_CLASS_COLS = [
    ("VEGFR TKI\n(Angiogenic)", ["VEGFR_TKI", "BCR_ABL_VEGFR_TKI"]),
    ("EGFR/HER2 TKI\n(ErbB family)", ["EGFR_HER_TKI"]),
    ("BTK TKI\n(B-cell / Platelet)", ["BTK_TKI"]),
    ("FLT3/CSF1R TKI\n(Myeloid)", ["FLT3_CSF1R"]),
    ("JAK/SYK/ROCK\n(Immune)", ["JAK_SYK_ROCK"]),
    ("ABL/KIT/SRC\n(Multi-TK)", ["ABL_KIT_PDGFR_TKI"]),
    ("ALK/MET/RET\n(Oncogenic RTK)", ["ALK_MET_RET_NTRK_TKI"]),
    ("CDK4/6\n(Cell cycle)", ["CDK4_6"]),
    ("BRAF/MEK\n(MAPK)", ["MAPK_BRAF_MEK"]),
    ("PI3K/AKT/mTOR\n(Metabolic)", ["PI3K_AKT_MTOR"]),
]

_MODULES_DIR = Path(__file__).resolve().parents[3]


def _first_existing(candidates: list[Path]) -> Path | None:
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_first_float(text: str, pattern: str) -> float:
    m = re.search(pattern, str(text), flags=re.I)
    return float(m.group(1)) if m else np.nan


def _load_dynamic_clinical_efficacy() -> list[tuple[str, float, float, str, str, str | None]]:
    """Load Panel D clinical trial efficacy metrics strictly from upstream TSVs (zero hardcoded AUROC/HR literals)."""
    t5_p = TAB_DIR / "TABLE5_CLINICAL_TRIAL_EFFICACY_AND_TOXICITY_BRIDGE.tsv"
    df_t5 = pd.read_csv(t5_p, sep="\t") if t5_p.is_file() else pd.DataFrame()

    # Upstream module TSVs (checked in sibling analyses/modules outputs and ROOT/experiments/bulk)
    ispy_p = _first_existing([
        _MODULES_DIR / "fig6_clinical_trials/ispy2_ccle_drug_allocation/output/tables/TABLE1A_ISPY2_ALL_DRUG_ARMS_AUROC_AND_PCR.tsv",
        ROOT / "experiments/bulk/ispy2_drug_allocation_20261129/tables/TABLE1A_ISPY2_ALL_DRUG_ARMS_AUROC_AND_PCR.tsv",
    ])
    df_ispy = pd.read_csv(ispy_p, sep="\t") if ispy_p else pd.DataFrame()

    gan_p = _first_existing([
        _MODULES_DIR / "fig7_target_discordance/breast_igf1r_estrogen/output/tables/TABLE_L3_ISPY2_GANITUMAB_CLINICAL_AND_RPPA.tsv",
        ROOT / "experiments/bulk/breast_igf1r_estrogen_decoupling_20261130/tables/TABLE_L3_ISPY2_GANITUMAB_CLINICAL_AND_RPPA.tsv",
    ])
    df_gan = pd.read_csv(gan_p, sep="\t") if gan_p else pd.DataFrame()

    rcc_p = _first_existing([
        _MODULES_DIR / "fig6_clinical_trials/rct_trial_replication/output/tables/TABLE2_SINGLE_REGIMEN_SURVIVAL_ALL_COHORTS.tsv",
        ROOT / "experiments/bulk/clinical_trial_replication_20261129/tables/TABLE2_SINGLE_REGIMEN_SURVIVAL_ALL_COHORTS.tsv",
    ])
    df_rcc = pd.read_csv(rcc_p, sep="\t") if rcc_p else pd.DataFrame()

    icon_p = _first_existing([
        _MODULES_DIR / "fig6_clinical_trials/rct_trial_replication/output/tables/TABLE5A_ICON7_OVARIAN_BEVACIZUMAB_REPLICATION.tsv",
        ROOT / "experiments/bulk/clinical_trial_replication_20261129/tables/TABLE5A_ICON7_OVARIAN_BEVACIZUMAB_REPLICATION.tsv",
    ])
    df_icon = pd.read_csv(icon_p, sep="\t") if icon_p else pd.DataFrame()

    def _from_t5(substr: str) -> tuple[float, float, str]:
        if df_t5.empty or "trial_cohort" not in df_t5.columns:
            return np.nan, np.nan, ""
        sub = df_t5[df_t5["trial_cohort"].astype(str).str.contains(substr, case=False, na=False)]
        if sub.empty:
            return np.nan, np.nan, ""
        row = sub.iloc[0]
        v2_s = float(row["efficacy_v2_score"]) if "efficacy_v2_score" in sub.columns and pd.notna(row["efficacy_v2_score"]) else np.nan
        mr_s = float(row["efficacy_mrna_score"]) if "efficacy_mrna_score" in sub.columns and pd.notna(row["efficacy_mrna_score"]) else np.nan
        if not np.isfinite(v2_s) and "efficacy_v2_metric" in sub.columns:
            v2_s = _parse_first_float(row["efficacy_v2_metric"], r"(?:AUROC|C-index)\s*=\s*([0-9.]+)")
        if not np.isfinite(mr_s) and "efficacy_mrna_metric" in sub.columns:
            mr_s = _parse_first_float(row["efficacy_mrna_metric"], r"(?:AUROC|C-index)\s*=\s*([0-9.]+)")
        note_s = str(row["efficacy_note"]) if "efficacy_note" in sub.columns and pd.notna(row["efficacy_note"]) else ""
        return v2_s, mr_s, note_s

    def _from_ispy(arm_key: str) -> tuple[float, float, str]:
        if df_ispy.empty:
            return np.nan, np.nan, ""
        arm_col = next((c for c in df_ispy.columns if "arm" in c.lower() or "drug" in c.lower()), None)
        if not arm_col:
            return np.nan, np.nan, ""
        sub = df_ispy[df_ispy[arm_col].astype(str).str.contains(arm_key, case=False, na=False)]
        if sub.empty:
            return np.nan, np.nan, ""
        r0 = sub.iloc[0]
        v2_col = next((c for c in sub.columns if ("v2" in c.lower() or "pred" in c.lower()) and "auroc" in c.lower()), None)
        mr_col = next((c for c in sub.columns if "mrna" in c.lower() and "auroc" in c.lower()), None)
        v2_v = float(r0[v2_col]) if v2_col and pd.notna(r0[v2_col]) else np.nan
        mr_v = float(r0[mr_col]) if mr_col and pd.notna(r0[mr_col]) else np.nan
        note_s = f"AUROC {v2_v:.2f} vs {mr_v:.2f}" if (np.isfinite(v2_v) and np.isfinite(mr_v)) else ""
        return v2_v, mr_v, note_s

    def _from_rcc(arm_key: str) -> tuple[float, float, str]:
        if df_rcc.empty:
            return np.nan, np.nan, ""
        c_col = next((c for c in df_rcc.columns if "cohort" in c.lower() or "arm" in c.lower() or "regimen" in c.lower()), None)
        m_col = next((c for c in df_rcc.columns if "score" in c.lower() or "method" in c.lower() or "biomarker" in c.lower()), None)
        val_col = next((c for c in df_rcc.columns if "c_index" in c.lower() or "cindex" in c.lower() or "auroc" in c.lower()), None)
        if not (c_col and m_col and val_col):
            return np.nan, np.nan, ""
        sub = df_rcc[df_rcc[c_col].astype(str).str.contains(arm_key, case=False, na=False)]
        if sub.empty:
            return np.nan, np.nan, ""
        v2_r = sub[sub[m_col].astype(str).str.contains("Pred|v2|Phospho|VEGFR_Pred", case=False, na=False)]
        mr_r = sub[sub[m_col].astype(str).str.contains("mRNA|Angio", case=False, na=False)]
        v2_v = float(v2_r[val_col].iloc[0]) if not v2_r.empty and pd.notna(v2_r[val_col].iloc[0]) else np.nan
        mr_v = float(mr_r[val_col].iloc[0]) if not mr_r.empty and pd.notna(mr_r[val_col].iloc[0]) else np.nan
        hr_col = next((c for c in sub.columns if c.lower() in ("hr", "hr_per_sd", "cox_hr")), None)
        hr_s = f"HR={float(v2_r[hr_col].iloc[0]):.2f}" if (hr_col and not v2_r.empty and pd.notna(v2_r[hr_col].iloc[0])) else ""
        return v2_v, mr_v, hr_s

    def _from_icon7() -> tuple[float, float, str]:
        if df_icon.empty:
            return np.nan, np.nan, ""
        m_col = next((c for c in df_icon.columns if "score" in c.lower() or "method" in c.lower() or "biomarker" in c.lower()), None)
        val_col = next((c for c in df_icon.columns if "c_index" in c.lower() or "cindex" in c.lower() or "auroc" in c.lower()), None)
        if not (m_col and val_col):
            return np.nan, np.nan, ""
        v2_r = df_icon[df_icon[m_col].astype(str).str.contains("Pred|v2|Phospho", case=False, na=False)]
        mr_r = df_icon[df_icon[m_col].astype(str).str.contains("mRNA|Angio", case=False, na=False)]
        v2_v = float(v2_r[val_col].iloc[0]) if not v2_r.empty and pd.notna(v2_r[val_col].iloc[0]) else np.nan
        mr_v = float(mr_r[val_col].iloc[0]) if not mr_r.empty and pd.notna(mr_r[val_col].iloc[0]) else np.nan
        return v2_v, mr_v, f"C-index {v2_v:.2f} vs {mr_v:.2f}" if (np.isfinite(v2_v) and np.isfinite(mr_v)) else ""

    def _from_gan() -> tuple[float, float, str]:
        if df_gan.empty:
            return np.nan, np.nan, ""
        m_col = next((c for c in df_gan.columns if "method" in c.lower() or "feature" in c.lower() or "readout" in c.lower() or "score" in c.lower()), None)
        val_col = next((c for c in df_gan.columns if "auroc" in c.lower()), None)
        if not (m_col and val_col):
            return np.nan, np.nan, ""
        v2_r = df_gan[df_gan[m_col].astype(str).str.contains("v2|Predicted|Phospho", case=False, na=False)]
        mr_r = df_gan[df_gan[m_col].astype(str).str.contains("mRNA", case=False, na=False)]
        v2_v = float(v2_r[val_col].iloc[0]) if not v2_r.empty and pd.notna(v2_r[val_col].iloc[0]) else np.nan
        mr_v = float(mr_r[val_col].iloc[0]) if not mr_r.empty and pd.notna(mr_r[val_col].iloc[0]) else np.nan
        return v2_v, mr_v, f"AUROC {v2_v:.2f} vs {mr_v:.2f}" if (np.isfinite(v2_v) and np.isfinite(mr_v)) else ""

    specs_def = [
        ("JAVELIN\nAvelumab + Axitinib", "JAVELIN.*Axitinib|JAVELIN Renal", lambda: _from_rcc("Axitinib"), "Axitinib", None),
        ("JAVELIN\nSunitinib", "JAVELIN.*Sunitinib", lambda: _from_rcc("Sunitinib"), "Sunitinib", None),
        ("ICON7\nBevacizumab", "ICON7", _from_icon7, "Bevacizumab", None),
        ("I-SPY2\nNeratinib (HER2/EGFR)", "Neratinib", lambda: _from_ispy("Neratinib"), "Neratinib", None),
        ("I-SPY2\nMK-2206 (AKT)", "MK-2206", lambda: _from_ispy("MK2206|MK-2206"), "MK-2206", "Capivasertib"),
        ("I-SPY2\nGanitumab (IGF1R)", "Ganitumab", _from_gan, "Ganitumab", None),
    ]
    out_specs = []
    for lbl, t5_key, upstream_fn, drug_nm, proxy_nm in specs_def:
        v2_v, mr_v, note_s = upstream_fn()
        t5_v2, t5_mr, t5_note = _from_t5(t5_key)
        if not np.isfinite(v2_v):
            v2_v = t5_v2
        if not np.isfinite(mr_v):
            mr_v = t5_mr
        if not note_s:
            note_s = t5_note
        if not note_s:
            if np.isfinite(v2_v) and np.isfinite(mr_v):
                note_s = f"{v2_v:.3f} vs {mr_v:.3f}"
            else:
                note_s = "N/A (upstream TSV absent)"
        out_specs.append((lbl, v2_v, mr_v, note_s, drug_nm, proxy_nm))
    return out_specs


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    df_t1 = pd.read_csv(TAB_DIR / "TABLE1_NORMAL_SC_TOXICITY_BENCHMARK.tsv", sep="\t")
    df_t2_hpa = pd.read_csv(TAB_DIR / "TABLE2B_CROSS_ORGAN_SPECIFICITY_MATRIX_HPA155.tsv", sep="\t", index_col=0)
    df_t3 = pd.read_csv(TAB_DIR / "TABLE3_83_APPROVED_KINASE_DRUGS_NORMAL_CELL_PROFILES.tsv", sep="\t")

    # Z-score each of the 422 kinases across ALL 155 normal human cell types in HPA!
    z_hpa = np.load(DATA_DIR / "hpa155_normal_sc_v2_decoded.npz", allow_pickle=True)
    hpa_cts = [str(x) for x in z_hpa["cell_types"]]
    hgnc_422 = [str(x) for x in z_hpa["hgnc_422"]]
    hpa_c2i = {c: i for i, c in enumerate(hpa_cts)}
    k2i = {k: i for i, k in enumerate(hgnc_422)}

    E_all155 = z_hpa["P_pathway"].astype(np.float64)

    M_7x422 = np.zeros((len(CELL_ROWS), len(hgnc_422)))
    for ri, (_, clist) in enumerate(CELL_ROWS):
        c_ix = [hpa_c2i[c] for c in clist]
        M_7x422[ri] = E_all155[c_ix].mean(axis=0)

    # Score all 83 drugs per cell type (exact same formula as Panel B!), then z-score across the 83 drugs within each normal cell row
    drug_mat_7x83 = np.full((len(CELL_ROWS), len(df_t3)), np.nan, dtype=np.float64)
    for dj, dr in df_t3.iterrows():
        t_ix = sorted({k2i[t.strip()] for t in str(dr["primary_kinase_targets"]).split(",") if t.strip() in k2i})
        if t_ix:
            drug_mat_7x83[:, dj] = np.mean(M_7x422[:, t_ix], axis=1)
    _mu_r = np.nanmean(drug_mat_7x83, axis=1, keepdims=True)
    _sd_r = np.maximum(np.nanstd(drug_mat_7x83, axis=1, keepdims=True), 1e-8)
    drug_mat_7x83_z = (drug_mat_7x83 - _mu_r) / _sd_r

    heat_A = np.zeros((len(CELL_ROWS), len(DRUG_CLASS_COLS)))
    for cj, (_, dclasses) in enumerate(DRUG_CLASS_COLS):
        d_idx = np.where(df_t3["drug_class"].isin(dclasses).to_numpy())[0]
        heat_A[:, cj] = np.nanmean(drug_mat_7x83_z[:, d_idx], axis=1)

    fig = plt.figure(figsize=(21.0, 14.2), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.02, 1.12],
        width_ratios=[1.02, 1.18],
        hspace=0.38, wspace=0.32,
        left=0.09, right=0.97, top=0.905, bottom=0.065
    )

    fig.suptitle(
        "Normal Cell-Type Kinase Signaling Explains Organ Toxicities of 83 Approved Kinase Inhibitors and Couples Efficacy With Safety",
        fontsize=14.5, fontweight="bold", y=0.972, color="#111827"
    )

    # ==============================================================================
    # PANEL A: Clean Normal Cell-Type x Drug Class Heatmap (Zero Right-Axis Collision)
    # ==============================================================================
    axA = fig.add_subplot(gs[0, 0])
    imA = axA.imshow(heat_A, cmap="RdBu_r", vmin=-1.6, vmax=1.8, aspect="auto")
    axA.set_yticks(range(len(CELL_ROWS)))
    axA.set_yticklabels([r[0] for r in CELL_ROWS], fontsize=9.3, fontweight="medium", color="#1F2937")
    axA.set_xticks(range(len(DRUG_CLASS_COLS)))
    axA.set_xticklabels([c[0] for c in DRUG_CLASS_COLS], fontsize=8.1, rotation=30, ha="right", color="#1F2937")

    for ri in range(heat_A.shape[0]):
        for cj in range(heat_A.shape[1]):
            val = heat_A[ri, cj]
            if abs(val) >= 0.70:
                txt_col = "white" if (val >= 1.35 or val <= -1.05) else "#111827"
                axA.text(cj, ri, f"{val:+.1f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)

    cbarA = fig.colorbar(imA, ax=axA, orientation="horizontal", fraction=0.046, pad=0.23, aspect=32)
    cbarA.set_label("Target kinase activity z-score across 83 drugs", fontsize=8.5)
    cbarA.ax.tick_params(labelsize=8)
    axA.set_title("A  Normal Cell-Type Signaling Profile Across 83 Kinase Inhibitors", loc="left", fontsize=11.4, fontweight="bold", pad=10, color="#111827")

    # ==============================================================================
    # PANEL B: Side-Effect Prediction AUROC (Spacious X-Limit & Top Legend, Zero Overlap)
    # ==============================================================================
    axB = fig.add_subplot(gs[0, 1])
    sub_hpa = df_t1[(df_t1["database"] == "FDA_FAERS_83Drugs") & (df_t1["atlas"] == "HPA_Normal_SC_155")].copy()
    order_tox = ["Hypertension", "Skin_Rash", "Diarrhea_Colitis", "Bleeding_Hemorrhage", "Myelosuppression", "Pneumonitis_ILD", "Hepatotoxicity"]
    sub_hpa = sub_hpa.set_index("toxicity_en").loc[order_tox].reset_index()

    y_pos = np.arange(len(sub_hpa))[::-1]
    bar_h = 0.20

    axB.barh(y_pos + 1.5 * bar_h, sub_hpa["v2_AUROC"], height=bar_h, color="#B91C1C", edgecolor="none", label="SCP2000 kinase activity")
    axB.barh(y_pos + 0.5 * bar_h, sub_hpa["Target_mRNA_AUROC"], height=bar_h, color="#3B82F6", edgecolor="none", label="Target mRNA")
    axB.barh(y_pos - 0.5 * bar_h, sub_hpa["Transcriptome_Baseline_AUROC"], height=bar_h, color="#94A3B8", edgecolor="none", label="Transcriptome baseline")
    axB.barh(y_pos - 1.5 * bar_h, sub_hpa["OffTarget_Cell_Mean_AUROC"], height=bar_h, color="#E2E8F0", edgecolor="#64748B", linewidth=0.6, label="Negative control: off-target cells")

    axB.axvline(0.50, color="#374151", linestyle="--", linewidth=1.1, zorder=1)
    axB.text(0.505, len(sub_hpa) - 0.40, "Random / 1,000 permutations = 0.500", fontsize=8.0, color="#374151", va="bottom")

    sider_notes = {
        "Hypertension": "",
        "Skin_Rash": "",
        "Diarrhea_Colitis": "",
        "Bleeding_Hemorrhage": "",
        "Myelosuppression": "",
    }
    for idx, row in sub_hpa.iterrows():
        yp = y_pos[idx]
        v2v = row["v2_AUROC"]
        mrv = row["Target_mRNA_AUROC"]
        extra = sider_notes.get(row["toxicity_en"], "")
        axB.text(v2v + 0.008, yp + 1.5 * bar_h, f"{v2v:.3f}{extra}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#991B1B")
        axB.text(mrv + 0.008, yp + 0.5 * bar_h, f"{mrv:.3f}", va="center", ha="left", fontsize=7.8, color="#1D4ED8")

    labels_B = [
        f"{r['normal_cell_en']} -> {r['toxicity_en']}\n(Positive: {int(r['n_positive'])}/{int(r['n_drugs'])})"
        for _, r in sub_hpa.iterrows()
    ]
    axB.set_yticks(y_pos)
    axB.set_yticklabels(labels_B, fontsize=9.1, fontweight="medium", color="#1F2937")
    axB.set_xlim(0.22, 1.12)
    axB.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    axB.set_xlabel("Toxicity Prediction AUROC (FDA FAERS)", fontsize=9.1, fontweight="bold")
    axB.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1")
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    _b_wins = int((sub_hpa["v2_AUROC"] > sub_hpa["Target_mRNA_AUROC"]).sum())
    _b_tot = len(sub_hpa)
    try:
        _b_wilc_p = float(wilcoxon(sub_hpa["v2_AUROC"].to_numpy(float), sub_hpa["Target_mRNA_AUROC"].to_numpy(float), alternative="greater").pvalue)
    except Exception:
        _b_wilc_p = float("nan")
    _b_p_str = f"p = {_b_wilc_p:.4f}" if np.isfinite(_b_wilc_p) else "p = N/A"
    axB.set_title(f"B  Seven Organ Toxicities: SCP2000 vs Target mRNA ({_b_wins}/{_b_tot}, {_b_p_str})", loc="left", fontsize=11.4, fontweight="bold", pad=10, color="#111827")

    # ==============================================================================
    # PANEL C: Clean 7x7 Organ-Cell Specificity Matrix + Negative Control Callout Note
    # ==============================================================================
    axC = fig.add_subplot(gs[1, 0])
    matC = df_t2_hpa.loc[
        ["Vascular_Endothelial", "Epidermal_Keratinocyte", "Intestinal_Epithelial",
         "Platelet_Megakaryocyte", "Hematopoietic_Progenitor", "Alveolar_Epithelial", "Hepatocyte_Biliary"],
        order_tox
    ].to_numpy()

    imC = axC.imshow(matC, cmap="YlOrRd", vmin=0.32, vmax=0.80, aspect="auto")
    short_cells = [
        "Vascular_Endothelial", "Epidermal_Keratinocyte", "Intestinal_Epithelial",
        "Platelet_Megakaryocyte", "Hematopoietic_Progenitor", "Alveolar_Epithelial", "Hepatocyte_Biliary"
    ]
    short_toxs = ["Hypertension", "Skin_Rash", "Diarrhea_Colitis", "Bleeding_Hemorrhage", "Myelosuppression", "Pneumonitis_ILD", "Hepatotoxicity"]
    axC.set_yticks(range(7))
    axC.set_yticklabels(short_cells, fontsize=9.2, fontweight="medium", color="#1F2937")
    axC.set_xticks(range(7))
    axC.set_xticklabels(short_toxs, fontsize=9.0, rotation=25, ha="right", fontweight="medium", color="#1F2937")

    for i in range(7):
        for j in range(7):
            v = matC[i, j]
            is_diag = (i == j)
            col = "white" if v >= 0.67 else ("#7F1D1D" if is_diag else "#374151")
            fw = "bold" if is_diag else "normal"
            axC.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.6, fontweight=fw, color=col)
            if is_diag:
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111827", linewidth=2.2)
                axC.add_patch(rect)

    cbarC = fig.colorbar(imC, ax=axC, orientation="horizontal", fraction=0.046, pad=0.22, aspect=32)
    _diag_mean_C = float(np.nanmean(np.diag(matC)))
    _off_mean_C = float(np.nanmean(matC[~np.eye(matC.shape[0], dtype=bool)]))
    cbarC.set_label(f"Matched-pair mean AUROC {_diag_mean_C:.3f} vs off-diagonal {_off_mean_C:.3f}", fontsize=8.0)
    cbarC.ax.tick_params(labelsize=8)
    axC.set_title("C  7x7 Cell-Type-to-Organ-Toxicity Specificity Matrix", loc="left", fontsize=11.4, fontweight="bold", pad=10, color="#111827")

    # ==============================================================================
    # PANEL D: Clinical Bridge (Independent Y-Axes so Drug Names Show Crisp!)
    # ==============================================================================
    gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.02, 1.22], wspace=0.08)
    axD_left = fig.add_subplot(gsD[0, 0])
    axD_right = fig.add_subplot(gsD[0, 1])  # NO sharey -> preserves axD_left drug labels 100%!

    tox_cols_D = ["Hypertension", "Skin_Rash", "Diarrhea_Colitis", "Myelosuppression"]
    def _lookup_faers_rors(drug_name: str, proxy_name: str | None = None) -> tuple[list[float], str]:
        """Dynamically read FAERS ROR values from TABLE3; return NaN (never hardcoded values) when absent."""
        lookup_names = [(drug_name, "")]
        if proxy_name:
            lookup_names.append((proxy_name, f" ({proxy_name} proxy)"))
        for nm, tag in lookup_names:
            sub = df_t3[df_t3["drug_name"] == nm]
            if len(sub):
                row = sub.iloc[0]
                vals = [
                    float(row[f"FAERS_ROR_{tc}"]) if f"FAERS_ROR_{tc}" in sub.columns and pd.notna(row[f"FAERS_ROR_{tc}"]) else np.nan
                    for tc in tox_cols_D
                ]
                if any(np.isfinite(vals)):
                    return vals, tag
        return [np.nan] * len(tox_cols_D), " (N/A in source table)"

    def _format_ror_note(rors: list[float], tag: str) -> str:
        if not any(np.isfinite(v) for v in rors):
            return "N/A (not in 83-TKI\nFAERS source table)"
        hits = [f"{tc} ({rv:.1f}x)" for tc, rv in zip(tox_cols_D, rors) if np.isfinite(rv) and rv >= 2.0]
        if hits:
            body = ",\n".join(hits[:2])
            return f"{body}{tag}"
        return f"All ROR < 2.0x{tag}"

    _CLIN_SPECS = _load_dynamic_clinical_efficacy()
    CLIN_DRUGS = []
    for _lbl, _v2, _mr, _note, _drug, _proxy in _CLIN_SPECS:
        _rors, _tag = _lookup_faers_rors(_drug, _proxy)
        CLIN_DRUGS.append((_lbl, _v2, _mr, _note, _rors, _format_ror_note(_rors, _tag)))

    yD = np.arange(len(CLIN_DRUGS))[::-1]
    hD = 0.32
    v2_eff = [x[1] if np.isfinite(x[1]) else 0.0 for x in CLIN_DRUGS]
    mr_eff = [x[2] if np.isfinite(x[2]) else 0.0 for x in CLIN_DRUGS]

    axD_left.barh(yD + hD/2, v2_eff, height=hD, color="#0F766E", label="SCP2000")
    axD_left.barh(yD - hD/2, mr_eff, height=hD, color="#94A3B8", label="Target mRNA")
    axD_left.axvline(0.50, color="#475569", linestyle="--", linewidth=1.0)

    for idx, item in enumerate(CLIN_DRUGS):
        yp = yD[idx]
        _x_txt = (item[1] + 0.012) if np.isfinite(item[1]) else 0.52
        axD_left.text(_x_txt, yp, item[3], va="center", ha="left", fontsize=7.6, fontweight="bold", color="#115E59")

    axD_left.set_ylim(-0.65, len(CLIN_DRUGS) - 0.35)
    axD_left.set_yticks(yD)
    axD_left.set_yticklabels([x[0] for x in CLIN_DRUGS], fontsize=8.8, fontweight="bold", color="#111827")
    axD_left.set_xlim(0.25, 1.24)
    axD_left.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axD_left.set_xlabel("[Efficacy] Clinical Trial Prediction (AUROC / C-index)", fontsize=8.7, fontweight="bold", color="#0F766E")
    axD_left.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")
    axD_left.spines["top"].set_visible(False)
    axD_left.spines["right"].set_visible(False)

    for idx, item in enumerate(CLIN_DRUGS):
        yp = yD[idx]
        rors = item[4]
        has_any = any(np.isfinite(v) for v in rors)
        for cj, rv in enumerate(rors):
            if not np.isfinite(rv):
                axD_right.scatter(cj, yp, s=180, color="#F8FAFC", edgecolors="#94A3B8", linewidths=1.0, linestyles="--", zorder=3)
                axD_right.text(cj, yp, "N/A", ha="center", va="center", fontsize=7.2, color="#64748B", zorder=4)
                continue
            lv = np.clip(np.log2(max(rv, 0.5)), 0.0, 4.2) / 4.2
            col = plt.cm.Reds(0.14 + 0.80 * lv) if rv >= 1.8 else "#F1F5F9"
            edge = "#991B1B" if rv >= 2.0 else "#CBD5E1"
            sz = 280 + 220 * lv if rv >= 1.8 else 180
            axD_right.scatter(cj, yp, s=sz, color=col, edgecolors=edge, linewidths=1.4, zorder=3)
            tcol = "white" if rv >= 5.5 else ("#7F1D1D" if rv >= 2.0 else "#64748B")
            lbl_r = f"{rv:.1f}x" if rv < 10 else f"{rv:.0f}x"
            axD_right.text(cj, yp, lbl_r, ha="center", va="center", fontsize=7.7, fontweight="bold" if rv >= 2.0 else "normal", color=tcol, zorder=4)
        axD_right.text(3.55, yp, item[5], va="center", ha="left", fontsize=7.5, fontweight="bold" if has_any else "normal", color="#991B1B" if has_any else "#64748B")

    axD_right.set_xlim(-0.55, 6.15)
    axD_right.set_ylim(-0.65, len(CLIN_DRUGS) - 0.35)
    axD_right.set_xticks([0, 1, 2, 3])
    axD_right.set_xticklabels(tox_cols_D, fontsize=8.2, fontweight="bold", color="#1F2937")
    axD_right.set_yticks([])
    axD_right.set_xlabel("[Safety] FDA FAERS Reporting Odds Ratio (ROR)", fontsize=8.7, fontweight="bold", color="#991B1B")
    axD_right.spines["top"].set_visible(False)
    axD_right.spines["right"].set_visible(False)
    axD_right.spines["left"].set_visible(False)
    axD_right.grid(axis="x", linestyle=":", alpha=0.4)

    axD_left.set_title("D  Coupling Clinical Efficacy With Organ Safety Profiles", loc="left", fontsize=11.3, fontweight="bold", pad=10, color="#111827")

    out_pdf = FIG_DIR / "FIG_MAIN_KINASE_TOXICITY_CELLTYPE_AND_CLINICAL.pdf"
    out_png = FIG_DIR / "FIG_MAIN_KINASE_TOXICITY_CELLTYPE_AND_CLINICAL.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)

    # Save <32KB top & bottom preview b64 files for visual audit, then clean up later
    im = Image.open(out_png).convert("RGB")
    w, h = im.size
    for tag, box in [("top2", (0, 0, w, int(h * 0.51))), ("bot2", (0, int(h * 0.49), w, h))]:
        crop_s = im.crop(box).resize((900, int(900 * (box[3]-box[1]) / w)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop_s.save(buf, format="JPEG", quality=28)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        open(FIG_DIR / f"_prev_{tag}.b64", "w").write(b64)
        print(tag, "b64 len=", len(b64))


if __name__ == "__main__":
    main()
