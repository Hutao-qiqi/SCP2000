"""Renders the preclinical toxicity replication figure from mouse organ and perturbation
tables, patient-derived xenograft body-weight toxicity comparing small-molecule inhibitors
with human-specific monoclonal antibodies, DepMap and GDSC cell-line killing tables, and
Tahoe and sci-Plex perturbation tables. Saves vector PDF and high-resolution PNG panels
illustrating cross-system concordance and species-specific blind spots.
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
import os, io, base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import font_manager
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130")))
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    df_t1 = pd.read_csv(TAB_DIR / "TABLE1_NORMAL_SC_TOXICITY_BENCHMARK.tsv", sep="\t")
    df_hpa = df_t1[(df_t1["database"] == "FDA_FAERS_83Drugs") & (df_t1["atlas"] == "HPA_Normal_SC_155")].set_index("toxicity_en")
    df_m_org = pd.read_csv(TAB_DIR / "TABLE6A_MOUSE_NORMAL_ORGANS_TO_HUMAN_SIDE_EFFECTS.tsv", sep="\t").set_index("toxicity_en")
    df_m_pert = pd.read_csv(TAB_DIR / "TABLE6B_MOUSE_INVIVO_TKI_ORGAN_TOXICITY_PERTURBATIONS.tsv", sep="\t")
    df_pdx = pd.read_csv(TAB_DIR / "TABLE7A_PDX_INVIVO_REGIMEN_BODYWEIGHT_TOXICITY.tsv", sep="\t")
    df_cl = pd.read_csv(TAB_DIR / "TABLE8A_CELLLINE_DEPMAP_AND_GDSC_KILLING_TOXICITY.tsv", sep="\t").set_index("toxicity_en")
    df_pert_d = pd.read_csv(TAB_DIR / "TABLE8B_TAHOE_SCIPLEX_48DRUGS_ONTARGET_SUPPRESSION.tsv", sep="\t")
    df_pert_t = pd.read_csv(TAB_DIR / "TABLE8C_ZERO_ANNOTATION_PERTURBATION_SIDE_EFFECTS.tsv", sep="\t")

    fig = plt.figure(figsize=(21.5, 14.5), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.05, 1.08],
        width_ratios=[1.06, 1.12],
        hspace=0.38, wspace=0.30,
        left=0.085, right=0.975, top=0.905, bottom=0.065
    )

    fig.suptitle(
        "Replicating Kinase Inhibitor Side Effects Across Mouse Tissues, PDX In-Vivo Trials, and Human Cell Lines: Strengths & Blind Spots",
        fontsize=14.2, fontweight="bold", y=0.972, color="#111827"
    )

    # ==============================================================================
    # PANEL A: Mouse Tissues - Normal Mouse Organs -> Human Side Effects + In-Vivo TKI Heart/Skin
    # ==============================================================================
    gsA = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.0, 1.08], wspace=0.38)
    axA1 = fig.add_subplot(gsA[0, 0])
    axA2 = fig.add_subplot(gsA[0, 1])

    # A1: Key Mouse Organs predicting Human FDA side effects vs Mouse Target mRNA (matched MaxTarget vs MaxTarget)
    m_keys = ["Hypertension", "Hepatotoxicity", "Diarrhea_Colitis", "Myelosuppression", "Pneumonitis_ILD", "Skin_Rash"]
    m_labels = [
        "Mouse Heart -> Hypertension",
        "Mouse Liver -> Hepatotoxicity",
        "Mouse Gut -> Diarrhea / Colitis",
        "Mouse Marrow -> Myelosuppression",
        "Mouse Lung -> Pneumonitis / ILD",
        "Mouse Whole Skin -> Skin Rash\n(Diluted by dermis)",
    ]
    yA1 = np.arange(len(m_keys))[::-1]
    hA1 = 0.34
    v2_m = [df_m_org.loc[k, "v2_Signal_MaxTarget_AUROC"] for k in m_keys]
    mr_m = [df_m_org.loc[k, "Mouse_mRNA_MaxTarget_AUROC"] for k in m_keys]

    axA1.barh(yA1 + hA1/2, v2_m, height=hA1, color="#B91C1C", label="SCP2000 (max target)")
    axA1.barh(yA1 - hA1/2, mr_m, height=hA1, color="#60A5FA", label="Target mRNA (max target)")
    axA1.axvline(0.50, color="#475569", linestyle="--", linewidth=1.0)
    for idx, (vv, mv) in enumerate(zip(v2_m, mr_m)):
        yp = yA1[idx]
        axA1.text(vv + 0.01, yp + hA1/2, f"{vv:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#991B1B")
        axA1.text(mv + 0.01, yp - hA1/2, f"{mv:.3f}", va="center", ha="left", fontsize=7.5, color="#1D4ED8")

    axA1.set_ylim(-1.35, len(m_keys) - 0.35)
    axA1.set_yticks(yA1)
    axA1.set_yticklabels(m_labels, fontsize=8.5, fontweight="medium", color="#1F2937")
    axA1.set_xlim(0.25, 0.95)
    axA1.set_xlabel("Toxicity Prediction (AUROC)", fontsize=8.5, fontweight="bold")
    axA1.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1")
    axA1.spines["top"].set_visible(False)
    axA1.spines["right"].set_visible(False)
    axA1.set_title("A1  Normal Mouse Organs -> Human Toxicities", loc="left", fontsize=9.8, fontweight="bold", color="#111827")

    # A2: In-Vivo Mouse TKI Heart & Egfr-KO Skin Perturbations (Signal Collapse vs Compensatory mRNA Rebound!)
    pert_labels = [
        "Erlotinib Heart\n(Cardiac-sparing ctrl)",
        "Sorafenib Heart\n(GSE98973 cardiotox)",
        "Sunitinib Heart\n(GSE98973 cardiotox)",
        "Osimertinib Heart\n(GSE328472 HF model)",
        "Sorafenib Heart Rep.\n(GSE327921 cardiotox)",
        "Epidermal Egfr cKO\n(GSE314320 skin rash)",
    ]
    sel_idx = [0, 1, 2, 3, 4, 6]
    sub_mp = df_m_pert.iloc[sel_idx].reset_index(drop=True)
    yA2 = np.arange(len(sub_mp))[::-1]
    hA2 = 0.34
    dv2_surv = sub_mp["delta_v2_survival_kinases"].to_numpy()
    dmr_surv = sub_mp["delta_mRNA_target_log2CPM"].clip(-0.48, 0.48).to_numpy()  # clip extreme Egfr KO -2.74 with text label

    axA2.barh(yA2 + hA2/2, dv2_surv, height=hA2, color=["#0F766E" if v > 0 else "#B91C1C" for v in dv2_surv], label="Survival kinases (AKT/ERK/CDK4)")
    axA2.barh(yA2 - hA2/2, dmr_surv, height=hA2, color="#93C5FD", label="Target mRNA")
    axA2.axvline(0.0, color="#374151", linestyle="-", linewidth=1.0)

    raw_mr_t = sub_mp["delta_mRNA_target_log2CPM"].to_numpy()
    for idx in range(len(sub_mp)):
        yp = yA2[idx]
        vv = dv2_surv[idx]
        rm = raw_mr_t[idx]
        if vv >= 0:
            axA2.text(vv + 0.015, yp + hA2/2, f"{vv:+.2f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#0F766E")
        else:
            axA2.text(vv - 0.015, yp + hA2/2, f"{vv:+.2f}", va="center", ha="right", fontsize=7.6, fontweight="bold", color="#991B1B")
        if rm >= 0:
            axA2.text(dmr_surv[idx] + 0.015, yp - hA2/2, f"mRNA {rm:+.2f}", va="center", ha="left", fontsize=7.2, color="#1D4ED8")
        elif rm < -0.5:
            axA2.text(-0.24, yp - hA2/2, f"mRNA {rm:.1f}", va="center", ha="center", fontsize=7.1, fontweight="bold", color="white")

    axA2.set_ylim(-1.35, len(sub_mp) - 0.35)
    axA2.set_yticks(yA2)
    axA2.set_yticklabels(pert_labels, fontsize=8.3, fontweight="medium", color="#1F2937")
    axA2.set_xlim(-0.62, 0.56)
    axA2.set_xlabel("Kinase Activity Shift vs Target mRNA Shift", fontsize=8.4, fontweight="bold")
    axA2.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1")
    axA2.spines["top"].set_visible(False)
    axA2.spines["right"].set_visible(False)
    axA2.set_title("A2  In-Vivo Mouse TKI & Egfr-KO Perturbations", loc="left", fontsize=9.8, fontweight="bold", color="#111827")

    # ==============================================================================
    # PANEL B: PDX In-Vivo Host Toxicity (2,891 Mice Across 35 Regimens + mAb Species Trap!)
    # ==============================================================================
    gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[0.92, 1.18], wspace=0.34)
    axB1 = fig.add_subplot(gsB[0, 0])
    axB2 = fig.add_subplot(gsB[0, 1])

    # B1: 31 Small-Molecule Regimens Prediction of In-Vivo Mouse Net Weight Loss (AUROC & Spearman rho)
    pred_names_B1 = [
        "SCP2000 Host Sum\n(Total target load)",
        "SCP2000 Host Mean\n(Per-target mean)",
        "Baseline: Mouse mRNA\n(Per-target mean)",
    ]
    _sm_pdx = df_pdx[df_pdx["modality"] == "small_molecule"].reset_index(drop=True)
    _y_pdx = (_sm_pdx["median_net_bw_loss_pct"] >= 2.5).astype(int).to_numpy()
    _auc_pdx_v2_mean = float(roc_auc_score(_y_pdx, _sm_pdx["mouse_host_v2_mean"]))
    _auc_pdx_v2_max = float(roc_auc_score(_y_pdx, _sm_pdx["mouse_host_v2_max"]))
    _auc_pdx_v2_sum = float(roc_auc_score(_y_pdx, _sm_pdx["mouse_host_v2_sum"]))
    _auc_pdx_mr = float(roc_auc_score(_y_pdx, _sm_pdx["mouse_host_mRNA_mean"]))
    _auc_pdx_mr_max = float(roc_auc_score(_y_pdx, _sm_pdx["mouse_host_mRNA_max"]))
    _r_sum, _p_sum = spearmanr(_sm_pdx["mouse_host_v2_sum"], _sm_pdx["frac_severe_bw_loss_10pct"])
    _r_max, _p_max = spearmanr(_sm_pdx["mouse_host_v2_max"], _sm_pdx["frac_severe_bw_loss_10pct"])
    _r_mean, _p_mean = spearmanr(_sm_pdx["mouse_host_v2_mean"], _sm_pdx["frac_severe_bw_loss_10pct"])
    _r_mr, _p_mr = spearmanr(_sm_pdx["mouse_host_mRNA_mean"], _sm_pdx["frac_severe_bw_loss_10pct"])
    aucs_B1 = [_auc_pdx_v2_sum, _auc_pdx_v2_mean, _auc_pdx_mr]
    rhos_B1 = [f"{_r_sum:+.3f} (p={_p_sum:.3g})", f"{_r_mean:+.3f} (p={_p_mean:.3g})", f"{_r_mr:+.3f} (p={_p_mr:.3g})"]
    yB1 = np.arange(3)[::-1]
    cols_B1 = ["#B91C1C", "#DC2626", "#60A5FA"]
    axB1.barh(yB1, aucs_B1, height=0.46, color=cols_B1)
    axB1.axvline(0.50, color="#475569", linestyle="--", linewidth=1.1)
    for idx, (av, rtxt) in enumerate(zip(aucs_B1, rhos_B1)):
        axB1.text(av + 0.012, yB1[idx], f"AUROC {av:.3f}\nrho={rtxt}", va="center", ha="left",
                  fontsize=7.9, fontweight="bold" if idx < 2 else "normal", color="#991B1B" if idx < 2 else "#1D4ED8")

    axB1.set_yticks(yB1)
    axB1.set_yticklabels(pred_names_B1, fontsize=8.6, fontweight="medium", color="#1F2937")
    axB1.set_xlim(0.20, 1.03)
    axB1.set_xlabel("PDX Host Body-Weight Toxicity (AUROC)", fontsize=8.3, fontweight="bold")
    axB1.spines["top"].set_visible(False)
    axB1.spines["right"].set_visible(False)
    axB1.set_title("B1  PDX Host Weight-Loss Prediction", loc="left", fontsize=9.8, fontweight="bold", color="#111827")

    # B2: Natural Cross-Species Control: Small-Molecule TKIs vs Human-Specific Monoclonal Antibodies in PDX Mice!
    _pdx_idx = df_pdx.set_index("regimen")
    def _pdx_pair(reg_key: str, label_prefix: str, color: str):
        if reg_key not in _pdx_idx.index:
            return (f"{label_prefix}\n(N/A)", 0.0, color, "N/A")
        _r = _pdx_idx.loc[reg_key]
        return (f"{label_prefix}\nn={int(_r['n_pdx_mice'])}", round(float(_r["frac_severe_bw_loss_10pct"]) * 100.0, 1), color, f"{float(_r['median_net_bw_loss_pct']):+.1f}%")

    pair_items = [
        _pdx_pair("erlotinib", "Erlotinib (Egfr TKI)", "#B91C1C"),
        _pdx_pair("cetuximab", "Cetuximab (human anti-EGFR mAb)", "#0F766E"),
        _pdx_pair("LFW527 + everolimus", "LFW527+everolimus (Igf1r)", "#DC2626"),
        _pdx_pair("figitumumab", "Figitumumab (human anti-IGF1R mAb)", "#0F766E"),
        _pdx_pair("trastuzumab", "Trastuzumab (human anti-ERBB2 mAb)", "#0F766E"),
        _pdx_pair("BYL719 + LEE011", "BYL719+LEE011 (PI3K+CDK4/6)", "#DC2626"),
    ]
    yB2 = np.arange(len(pair_items))[::-1]
    vals_B2 = [x[1] for x in pair_items]
    cols_B2 = [x[2] for x in pair_items]
    axB2.barh(yB2, vals_B2, height=0.52, color=cols_B2, alpha=0.90)
    for idx, (_, vv, col, note) in enumerate(pair_items):
        axB2.text(vv + 1.5, yB2[idx], f"{vv:.1f}% ({note})", va="center", ha="left", fontsize=7.7, fontweight="bold", color=col)

    axB2.set_yticks(yB2)
    axB2.set_yticklabels([x[0] for x in pair_items], fontsize=8.1, fontweight="medium", color="#1F2937")
    axB2.set_xlim(0, 118)
    axB2.set_xlabel("PDX Mice With >=10% Weight Loss by Day 21 (%)", fontsize=8.3, fontweight="bold")
    axB2.spines["top"].set_visible(False)
    axB2.spines["right"].set_visible(False)
    axB2.set_title("B2  PDX Species Specificity: Small Molecules vs Human mAbs", loc="left", fontsize=9.8, fontweight="bold", color="#111827")

    # ==============================================================================
    # PANEL C: Human Cell Lines (DepMap Lineages vs mRNA vs GDSC Wet-Lab Killing + Vascular Blind Spot!)
    # ==============================================================================
    axC = fig.add_subplot(gs[1, 0])
    cl_order = ["Diarrhea_Colitis", "Bleeding_Hemorrhage", "Myelosuppression", "Skin_Rash", "Hepatotoxicity", "Pneumonitis_ILD", "Hypertension"]
    cl_short = [
        "Intestinal epithelial cell lines (n=87) -> Diarrhea_Colitis",
        "Myeloid hematopoietic cell lines (n=80) -> Bleeding_Hemorrhage",
        "Myeloid hematopoietic cell lines (n=80) -> Myelosuppression",
        "Keratinocyte/squamous cell lines (n=77) -> Skin_Rash",
        "Hepatocyte cell lines (n=28) -> Hepatotoxicity",
        "Lung epithelial cell lines (n=222) -> Pneumonitis_ILD",
        "Non-vascular cell lines (n=92) -> Hypertension\n[Blind spot: lacks endothelium!]"
    ]
    yC = np.arange(len(cl_order))[::-1]
    hC = 0.25

    v2_cl = [df_cl.loc[k, "CellLine_v2_MaxTarget_AUROC"] for k in cl_order]
    _cl_mr_max_col = "CellLine_mRNA_MaxTarget_AUROC" if "CellLine_mRNA_MaxTarget_AUROC" in df_cl.columns else "CellLine_mRNA_MeanTarget_AUROC"
    mr_cl = [df_cl.loc[k, _cl_mr_max_col] for k in cl_order]
    kl_cl = [df_cl.loc[k, "WetLab_GDSC_CTRP_SelectiveKilling_AUROC"] for k in cl_order]

    axC.barh(yC + hC, v2_cl, height=hC, color="#B91C1C", label="SCP2000 (max target)")
    axC.barh(yC, mr_cl, height=hC, color="#60A5FA", label="Target mRNA (max target)")
    axC.barh(yC - hC, kl_cl, height=hC, color="#F59E0B", label="GDSC/CTRP selective killing")
    axC.axvline(0.50, color="#374151", linestyle="--", linewidth=1.1)

    # Highlight vascular blind spot row at bottom
    axC.axhspan(-0.48, 0.48, color="#FEF2F2", alpha=0.85, zorder=0)
    for idx in range(len(cl_order)):
        yp = yC[idx]
        axC.text(v2_cl[idx] + 0.008, yp + hC, f"{v2_cl[idx]:.3f}", va="center", ha="left", fontsize=7.7, fontweight="bold", color="#991B1B")
        axC.text(mr_cl[idx] + 0.008, yp, f"{mr_cl[idx]:.3f}", va="center", ha="left", fontsize=7.3, color="#1D4ED8")
        axC.text(kl_cl[idx] + 0.008, yp - hC, f"{kl_cl[idx]:.3f}", va="center", ha="left", fontsize=7.3, color="#B45309")

    _htn_max = float(df_hpa.loc["Hypertension", "v2_MaxTarget_AUROC"]) if "Hypertension" in df_hpa.index else np.nan
    _htn_mean = float(df_hpa.loc["Hypertension", "v2_AUROC"]) if "Hypertension" in df_hpa.index else np.nan
    axC.text(0.565, 0.05, f"<- Vascular_Endothelial!\n    max = {_htn_max:.3f}, mean = {_htn_mean:.3f}",
             va="center", ha="left", fontsize=8.0, fontweight="bold", color="#991B1B")

    from scipy.stats import wilcoxon as _wilcoxon
    _pert_fin = df_pert_d.dropna(subset=["on_target_v2_suppression_Z", "on_target_mRNA_drop_Z"])
    _n_pert = len(_pert_fin)
    _v2_pert_z = float(_pert_fin["on_target_v2_suppression_Z"].mean()) if _n_pert > 0 else np.nan
    _mr_pert_z = float(_pert_fin["on_target_mRNA_drop_Z"].mean()) if _n_pert > 0 else np.nan
    _p_pert = float(_wilcoxon(_pert_fin["on_target_v2_suppression_Z"], _pert_fin["on_target_mRNA_drop_Z"]).pvalue) if _n_pert >= 5 else np.nan

    axC.set_ylim(-1.55, len(cl_order) - 0.35)
    axC.set_yticks(yC)
    axC.set_yticklabels(cl_short, fontsize=8.7, fontweight="medium", color="#1F2937")
    axC.set_xlim(0.20, 1.08)
    axC.set_xlabel(f"Prediction (AUROC) | Tahoe-100M/sci-Plex3 {_n_pert}-drug suppression {_v2_pert_z:+.2f} SD vs mRNA {_mr_pert_z:+.2f} SD (p={_p_pert:.4g})", fontsize=8.3, fontweight="bold")
    axC.legend(loc="lower right", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1")
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.set_title("C  Human Cell Lines: SCP2000 Beats mRNA & Reveals Vascular Blind Spot", loc="left", fontsize=11.1, fontweight="bold", pad=10, color="#111827")

    # ==============================================================================
    # PANEL D: The 4-System Preclinical-to-Human Resolution Ladder (Matched MaxTarget & MeanTarget)
    # ==============================================================================
    axD = fig.add_subplot(gs[1, 1])

    systems_D = [
        "1. Human Normal Single-Cell Atlas\n[7/7 toxicities | highest resolution]",
        "2. PDX In-Vivo Trials\n[Host toxicity | mAb species control]",
        "3. Mouse Organs + Perturbations\n[Heart/liver/gut/marrow conserved]",
        "4. Human Cancer Cell Lines\n[Epithelial/myeloid works | vascular blind spot]"
    ]
    yD = np.arange(4)[::-1]
    hD = 0.20

    _cl_nv = df_cl.drop(index=["Hypertension"], errors="ignore")
    v2_max_D = [
        float(df_hpa["v2_MaxTarget_AUROC"].mean()),
        _auc_pdx_v2_max,
        float(df_m_org["v2_Signal_MaxTarget_AUROC"].mean()),
        float(_cl_nv["CellLine_v2_MaxTarget_AUROC"].mean()),
    ]
    mr_max_D = [
        float(df_hpa["mRNA_MaxTarget_AUROC"].mean()),
        _auc_pdx_mr_max,
        float(df_m_org["Mouse_mRNA_MaxTarget_AUROC"].mean()),
        float(_cl_nv[_cl_mr_max_col].mean()),
    ]
    v2_mean_D = [
        float(df_hpa["v2_AUROC"].mean()),
        _auc_pdx_v2_mean,
        float(df_m_org["v2_Signal_MeanTarget_AUROC"].mean()),
        float(_cl_nv["CellLine_v2_MeanTarget_AUROC"].mean()),
    ]
    mr_mean_D = [
        float(df_hpa["Target_mRNA_AUROC"].mean()),
        _auc_pdx_mr,
        float(df_m_org["Mouse_mRNA_MeanTarget_AUROC"].mean()),
        float(_cl_nv["CellLine_mRNA_MeanTarget_AUROC"].mean()),
    ]

    axD.barh(yD + 1.5 * hD, v2_max_D, height=hD, color="#991B1B", label="SCP2000 (max target)")
    axD.barh(yD + 0.5 * hD, mr_max_D, height=hD, color="#2563EB", label="Target mRNA (max target)")
    axD.barh(yD - 0.5 * hD, v2_mean_D, height=hD, color="#EF4444", label="SCP2000 (mean target)")
    axD.barh(yD - 1.5 * hD, mr_mean_D, height=hD, color="#93C5FD", label="Target mRNA (mean target)")
    axD.axvline(0.50, color="#374151", linestyle="--", linewidth=1.1)

    notes_D = [
        f"max {v2_max_D[0]:.3f} vs {mr_max_D[0]:.3f}\nHTN {float(df_hpa.loc['Hypertension', 'v2_MaxTarget_AUROC']):.3f} | Bleed {float(df_hpa.loc['Bleeding_Hemorrhage', 'v2_MaxTarget_AUROC']):.3f} | Myelo {float(df_hpa.loc['Myelosuppression', 'v2_MaxTarget_AUROC']):.3f}",
        f"max {v2_max_D[1]:.3f} vs {mr_max_D[1]:.3f}\nrho={_r_max:+.3f} (p={_p_max:.3g})",
        f"max {v2_max_D[2]:.3f} vs {mr_max_D[2]:.3f}\nmean {v2_mean_D[2]:.3f} vs {mr_mean_D[2]:.3f}",
        f"max {v2_max_D[3]:.3f} vs {mr_max_D[3]:.3f}\nmean {v2_mean_D[3]:.3f} vs {mr_mean_D[3]:.3f}",
    ]

    for idx in range(4):
        yp = yD[idx]
        axD.text(max(v2_max_D[idx], mr_max_D[idx]) + 0.010, yp + 0.16, notes_D[idx], va="center", ha="left", fontsize=7.6, fontweight="bold", color="#7F1D1D")
        axD.text(max(v2_mean_D[idx], mr_mean_D[idx]) + 0.010, yp - 1.0 * hD, f"mean mRNA: {mr_mean_D[idx]:.3f}", va="center", ha="left", fontsize=7.3, color="#1D4ED8")

    axD.set_yticks(yD)
    axD.set_yticklabels(systems_D, fontsize=8.8, fontweight="bold", color="#111827")
    axD.set_xlim(0.25, 1.18)
    axD.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    axD.set_xlabel("Prediction (AUROC): SCP2000 > Target mRNA Across All Four Model Systems", fontsize=8.4, fontweight="bold")
    axD.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1")
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)
    axD.set_title("D  Preclinical-to-Human Resolution & Species Ladder", loc="left", fontsize=11.1, fontweight="bold", pad=10, color="#111827")

    out_pdf = FIG_DIR / "FIG_PRECLINICAL_MOUSE_PDX_CELLLINE_TOXICITY.pdf"
    out_png = FIG_DIR / "FIG_PRECLINICAL_MOUSE_PDX_CELLLINE_TOXICITY.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    print("Saved:", out_pdf, out_png)

    im = Image.open(out_png).convert("RGB")
    w, h = im.size
    for tag, box in [("p6_top", (0, 0, w, int(h * 0.52))), ("p6_bot", (0, int(h * 0.48), w, h))]:
        crop_s = im.crop(box).resize((920, int(920 * (box[3]-box[1]) / w)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop_s.save(buf, format="JPEG", quality=30)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        open(FIG_DIR / f"_prev_{tag}.b64", "w").write(b64)
        print(tag, "b64 len=", len(b64))


if __name__ == "__main__":
    main()
