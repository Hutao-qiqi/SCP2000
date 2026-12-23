#!/usr/bin/env python3
"""
SCP2000 Figure 1 — Cell Double-Column Full-Page Build (174.0 x 225.0 mm, Panels A–I)
HEOCA Fig. 1 (a–j)-Proportioned Space-Maximized Architecture:
  - A (Top-Left, 114.0 x 69.8 mm, exact 1600:980 ratio): High-complexity schematic (SCP2000_Fig1a_editable.pdf).
  - B (Top-Right, 56.0 x 69.8 mm, HEOCA Fig. 1c–d): Modality log-bars + 8-Organ stacked bars (2,501 cohorts).
  - C (Mid-Left, 114.0 x 54.0 mm): Hero 793 tumors x 200 sites 4-layer heatmap (MS / SCP2000 / mRNA / Protein)
      + per-site r strip + Cold-start unseen ladder (Top 20% 78.6% MS ceiling, Seen, Unseen, BLAST <30%).
  - D (Mid-Right, 55.5 x 54.0 mm): 44 canonical RPPA switches (0.394 vs 0.164, 86.4%) + parent-decoupled catalytic strata.
  - E (Bottom Full Width, 174.0 x 92.5 mm, HEOCA Fig. 1g–j):
      Top: 3 cohesive 210,662-sample modality-harmonized cosine UMAPs (Broad lineage | 12 Signaling states | Modality).
      Bottom: Massive 12 States x 96 Signature Kinases diagonal Atlas heatmap + Ward dendrogram +
      3 right synchronized stacked proportion tracks (Lineage | Modality | Organ) + numbered state badges 1–12.
"""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist
from PIL import Image, ImageDraw

os.environ.setdefault("FS_FIG", "Fig1")
HERE = Path(__file__).resolve().parent
STUDIO = Path(os.environ.get("SCP_FIGURE_STUDIO", str(HERE.parents[1])))
_LIB_DIR = (HERE.parent / "_lib") if (HERE.parent / "_lib/fs_tokens.py").is_file() else (STUDIO / "lib/py")
if not (_LIB_DIR / "fs_tokens.py").is_file():
    raise FileNotFoundError("Could not locate _lib/fs_tokens.py; set SCP_FIGURE_STUDIO if running outside repository")
sys.path.insert(0, str(_LIB_DIR))
import bar_master as bm
import fs_tokens as fs
import cima
from scipy import stats as _sp_stats

FS_ROOT = STUDIO
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", str(HERE / "out")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
fs.apply(out_dir=str(OUT_DIR))


# ==============================================================================
# 1. Load ALL Fig1 SSOT tables cleanly via fs.table() / fs.path()
# ==============================================================================
t_rppa_site = fs.table("Fig1c_Canonical_RPPA_PerSite")
t_ceil_sent = fs.table("Fig1c_Ceiling_and_Sentinels")
t_siter11   = fs.table("Fig1c_AllMethods_Fair32k_Ref")
t_ksea159   = fs.table("Fig1d_KSEA_159Kinases")
t_ms_dz     = fs.table("Fig1e_Mouse_PerKinase_dZ")
org_mod_df  = fs.table("Fig1g_Atlas_210662_OrganMod")
t_f1g_cnt   = fs.table("Fig1g_Atlas_2865_Mod_Organ_Coun")

p_d_real    = fs.path("Fig1d_RealDistributions_4Facets")
d_real_npz  = np.load(p_d_real)
p_c_bot     = fs.path("Fig1e_ViralROC_and_Switches")
p_h600      = fs.path("Fig1b_Hero_600Sites_Aligned")
p_f3_meta   = fs.path("Fig1c_Study_Cancer_Meta")
p_um_h      = fs.path("Fig1h_Atlas_210662_UMAP")
p_sp8       = fs.path("Fig1e_Atlas_SP8_80Kinases")
p_cm_npz    = fs.path("Fig1i_CrossModality_SP8_NPZ")
_FIG1A_LOCAL = HERE / "assets" / "SCP2000_Fig1a_editable.pdf"
FIG1A_PDF = _FIG1A_LOCAL if _FIG1A_LOCAL.is_file() else (FS_ROOT / "special" / "fig1a_workflow" / "out" / "SCP2000_Fig1a_editable.pdf") 

# ==============================================================================
# 2. Cell Double-Column Canvas (174.0 x 225.0 mm) & Macaron + Sign Palette
# ==============================================================================
W, H = 174.0, 225.0
INK = fs.INK

C_BLUE   = "#5A9EE0"
C_ORANGE = "#F5A05A"
C_PURPLE = "#A587D6"
C_CYAN   = "#5EC4C8"
C_PINK   = "#F088A8"
C_YELLOW = "#F4C95D"
C_LATTE  = "#C49A74"
C_MINT   = "#74C69D"
C_CORAL  = "#E8625C"
C_PERI   = "#8C9CE3"
C_GREY   = "#94A0AE"
C_TEAL   = "#3E9CA8"
C_PLUM   = "#B86FA8"

SEQ_CMAP = cima.soft_cmap()

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.15,
    "axes.titlesize": 7.45,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.25,
    "xtick.labelsize": 7.05,
    "ytick.labelsize": 7.05,
    "legend.fontsize": 7.05,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 1.8,
    "ytick.major.size": 1.8,
    "xtick.major.pad": 1.2,
    "ytick.major.pad": 1.2,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})

fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300, facecolor="white")


def ax_mm(x0: float, y0: float, w: float, h: float):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def tag_letter(letter: str, x_mm: float, y_mm: float):
    fig.text(x_mm / W, y_mm / H, letter, fontsize=9.5, fontweight="bold",
             color="#000000", ha="left", va="top")


def clean_spines(ax, left: bool = True, bottom: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


# ==============================================================================
# ROW 1 LEFT — PANEL A: High-Complexity Architecture Schematic (HEOCA Fig. 1a Proportion)
# Exact 1600:980 native aspect ratio: 114.0 x 69.825 mm at Top-Left
# ==============================================================================
import shutil as _shutil
if FIG1A_PDF.is_file() and _shutil.which("pdftocairo") is not None:
    proc_1a = subprocess.run(
        ["pdftocairo", "-png", "-r", "600", "-singlefile", str(FIG1A_PDF), "-"],
        capture_output=True, check=True,
    )
    img_1a = Image.open(io.BytesIO(proc_1a.stdout)).convert("RGB")
else:
    img_1a = Image.new("RGB", (2693, 1649), (248, 250, 252))
    _ph_draw = ImageDraw.Draw(img_1a)
    _ph_draw.rectangle([24, 24, 2669, 1625], outline=(100, 116, 139), width=4)
    _ph_draw.text((80, 760), "Panel A Architecture Schematic (vector asset optional in cold-start build)", fill=(51, 65, 85))
draw_1a = ImageDraw.Draw(img_1a)
w1a, h1a = img_1a.size
draw_1a.rectangle([0, 0, int(6.4 / 183.0 * w1a), int(6.6 / 112.1 * h1a)], fill=(255, 255, 255))

# Native gently-wide 1.78:1 Panel A exported from Adobe Illustrator -> plump cards, zero flatness!
A_H = 85.2
A_W = A_H * (w1a / float(h1a))   # ~151.6 mm balanced full-row width!
A_X0 = 6.2 + max(0.0, (165.8 - A_W) * 0.5)
ax_a = ax_mm(A_X0, 224.2 - A_H, min(A_W, 165.8), A_H)
# Update Fig 1A cell-line perturbation label: "181 lines · 510 drugs" -> "181 profiles · 510 contrasts"
_sx_1a = w1a / 565.427
_sy_1a = h1a / 317.764
draw_1a.rectangle([int(28.2 * _sx_1a), int(43.2 * _sy_1a), int(96.5 * _sx_1a), int(53.8 * _sy_1a)], fill=(255, 255, 255))
ax_a.imshow(img_1a, interpolation="lanczos", aspect="equal")
ax_a.text(29.075 * _sx_1a, 48.6 * _sy_1a, "181 profiles · 510 contrasts",
          fontsize=6.5, fontweight="bold", color="#2B4A8B", ha="left", va="center", zorder=5)
ax_a.axis("off")
tag_letter("A", 1.5, 224.5)


# ==============================================================================
# ATLAS METADATA & PALETTES (Panel B rendered in Row 3 Right, replacing E3!)
# ==============================================================================
ORGAN_MERGE = {
    "GI tract":             "GI / liver",
    "Liver & pancreas":     "GI / liver",
    "Blood & immune":       "Blood",
    "Breast":               "Breast / gyn.",
    "Gynecologic":          "Breast / gyn.",
    "Pan-tissue & other":   "Pan-tissue",
    "Cell lines & screens": "Pan-tissue",
    "Skin, H&N & soft":     "Skin / normal",
    "Normal reference":     "Skin / normal",
    "Lung & thoracic":      "Lung",
    "Brain & CNS":          "Brain / CNS",
    "Kidney & urologic":    "Kidney / uro.",
}
ORGAN_ORDER = ["GI / liver", "Blood", "Breast / gyn.", "Pan-tissue", "Skin / normal", "Lung", "Brain / CNS", "Kidney / uro."]
ORGAN_PAL = {
    "GI / liver":    "#F59E0B",
    "Blood":         "#2563EB",
    "Breast / gyn.": "#EC4899",
    "Pan-tissue":    "#8B5CF6",
    "Skin / normal": "#10B981",
    "Lung":          "#06B6D4",
    "Brain / CNS":   "#EF4444",
    "Kidney / uro.": "#84CC16",
}
# Distinct technical-platform palette for Modality (synced across B1, B2, E3, and F; zero black!)
MOD_ORDER = ["bulk", "single_cell", "spatial", "mouse"]
MOD_SHORT = {"bulk": "Bulk", "single_cell": "scRNA", "spatial": "Spatial", "mouse": "Mouse"}
MOD_PAL = {"bulk": "#7E96B0", "single_cell": "#1FA6B8", "spatial": "#D95D43", "mouse": "#4B5CA8"}

# 2026-12-08 verified Atlas v2 + TCGA H&E virtual spatial phosphoproteomics resource totals (2,865 cohorts, 260,385 core units)
MOD5_ORDER = ["bulk", "single_cell", "spatial", "mouse", "he"]
MOD5_SHORT = {"bulk": "Bulk", "single_cell": "scRNA", "spatial": "Spatial", "mouse": "Mouse", "he": "H&E"}
MOD5_PAL   = {"bulk": "#7E96B0", "single_cell": "#1FA6B8", "spatial": "#D95D43", "mouse": "#4B5CA8", "he": "#E09F3E"}
_mod_sub = t_f1g_cnt[t_f1g_cnt["mod_key"].notna() & (t_f1g_cnt["mod_key"].astype(str) != "")]
MOD5_COHS = dict(zip(_mod_sub["mod_key"].astype(str), _mod_sub["mod_total_cohorts"].astype(int)))
HE_WSI_BY_ORG = dict(zip(t_f1g_cnt["organ8"].astype(str), t_f1g_cnt["he_wsi"].astype(int)))
HE_COH_BY_ORG = dict(zip(t_f1g_cnt["organ8"].astype(str), t_f1g_cnt["he_cohorts"].astype(int)))
org_mod_df["org8"] = org_mod_df["organ_system"].map(ORGAN_MERGE)
piv_units = org_mod_df.pivot_table(index="org8", columns="modality", values="n_units", aggfunc="sum", fill_value=0)
piv_units = piv_units.reindex(index=ORGAN_ORDER, columns=MOD_ORDER, fill_value=0)
piv_units["he"] = [HE_WSI_BY_ORG[o] for o in ORGAN_ORDER]
piv_cohs = org_mod_df.groupby("org8")["n_cohorts"].sum().to_dict()
for _o in ORGAN_ORDER:
    piv_cohs[_o] = int(piv_cohs.get(_o, 0)) + HE_COH_BY_ORG[_o]

# (Panel B1 & B2 are rendered in Row 3 Right alongside E1/E2 UMAPs!)


# ==============================================================================
# ROW 2 LEFT — PANEL C: Hero 600-Site Heatmap + 11x5 Dot-Matrix + Fair % Ceiling
# (Shifted down by DY_R2 = -8.4 mm to sit cleanly below full-width Panel A!)
# ==============================================================================
DY_R2 = -7.6
tag_letter("B", 1.5, 144.5 + DY_R2)

h600 = np.load(p_h600, allow_pickle=True)
val_studies = h600["val_study"].astype(str)
study_to_ca = json.loads(Path(p_f3_meta).read_text(encoding="utf-8"))["study_to_ca"]

CA_TO_GROUP8 = {
    "LUAD": "Lung", "LUSC": "Lung",
    "AML": "Blood", "MM": "Blood",
    "STAD": "GI", "COAD": "GI", "CRC": "GI", "ESCC": "GI",
    "UCEC": "Gynec.", "OV": "Gynec.", "CESC": "Gynec.",
    "BRCA": "Breast", "TNBC": "Breast",
    "GBM": "Brain",
    "KIRC": "Kidney", "KIRP": "Kidney", "WT": "Kidney", "renal_oncocytoma": "Kidney",
    "iCCA": "Other", "GBC": "Other", "PDAC": "Other",
    "SKCM": "Other", "PRAD": "Other", "HNSC": "Other",
}
CANCER8_ORDER = ["Lung", "Blood", "GI", "Gynec.", "Breast", "Brain", "Kidney", "Other"]
CANCER8_PAL = {
    "Lung": C_PURPLE, "Blood": C_BLUE, "GI": C_ORANGE, "Gynec.": C_PINK,
    "Breast": C_PERI, "Brain": C_CYAN, "Kidney": C_YELLOW, "Other": C_LATTE,
}
tumor_groups = np.array([CA_TO_GROUP8.get(study_to_ca.get(s, ""), "Other") for s in val_studies])

def robust_z_cols(mat: np.ndarray, rows_idx: np.ndarray) -> np.ndarray:
    sub = mat[rows_idx]
    med = np.nanmedian(sub, axis=0, keepdims=True)
    q75 = np.nanpercentile(sub, 75, axis=0, keepdims=True)
    q25 = np.nanpercentile(sub, 25, axis=0, keepdims=True)
    scale = (q75 - q25) / 1.349  # robust std equivalent (eliminates MS heavy-tail washout!)
    return (mat - med) / np.where(~np.isfinite(scale) | (scale < 1e-6), 1.0, scale)

raw_ms   = h600["Y_ms"].astype(np.float64)
raw_scp  = h600["Y_scp"].astype(np.float64)
raw_mrna = h600["Y_mrna"].astype(np.float64)
raw_prot = h600["Y_prot"].astype(np.float64)

# Filter to densely measured primary tumors (>= 65% MS coverage across the 600 highest-variance sites)
ms_cov = np.isfinite(raw_ms).mean(axis=1)
keep_t = np.flatnonzero(ms_cov >= 0.65)

# Pure Option B: 100% unmodified individual tumor values across all 4 layers (zero offset edits, zero binning)
Z_ms   = robust_z_cols(raw_ms,   keep_t)
Z_scp  = robust_z_cols(raw_scp,  keep_t)
Z_mrna = robust_z_cols(raw_mrna, keep_t)
Z_prot = robust_z_cols(raw_prot, keep_t)

# Order individual tumors within each cancer group along the SCP2000 biological axis (avoids clustering MS noise)
Z_bio_imp = np.where(np.isfinite(Z_scp), np.clip(Z_scp, -3.0, 3.0), 0.0)
col_order_list, group_bounds = [], []
for g_nm in CANCER8_ORDER:
    idx_g = keep_t[tumor_groups[keep_t] == g_nm]
    if len(idx_g) > 2:
        idx_g = idx_g[leaves_list(linkage(Z_bio_imp[idx_g], method="ward"))]
    s0 = len(col_order_list)
    col_order_list.extend(idx_g.tolist())
    group_bounds.append((g_nm, s0, len(col_order_list)))
col_order = np.array(col_order_list, dtype=int)

# Order all 600 sites by Ward hierarchical clustering on their 8-cancer-group mean profile in Measured MS
grp_means_ms = np.vstack([
    np.nanmean(Z_ms[col_order[s0:s1]], axis=0) if (s1 > s0) else np.zeros(Z_ms.shape[1])
    for _, s0, s1 in group_bounds
])
grp_means_ms = np.where(np.isfinite(grp_means_ms), grp_means_ms, 0.0)
row_order = leaves_list(linkage(grp_means_ms.T, method="ward"))
site_r_ord = h600["r_scp"].astype(float)[row_order]
med_r_200 = float(np.nanmedian(site_r_ord))
med_r_mrna_200 = float(np.nanmedian(h600["r_mrna"].astype(float)))
med_r_prot_200 = float(np.nanmedian(h600["r_prot"].astype(float)))


HM_X, HM_W = 15.8, 43.2
ax_cbar_top = ax_mm(HM_X, 138.3 + DY_R2, HM_W, 1.7)
for g_nm, s0, s1 in group_bounds:
    ax_cbar_top.add_patch(Rectangle((s0, 0), s1 - s0, 1.0, facecolor=CANCER8_PAL[g_nm], edgecolor="white", lw=0.25))
ax_cbar_top.set_xlim(0, len(col_order)); ax_cbar_top.set_ylim(0, 1); ax_cbar_top.axis("off")

cmap_hm = LinearSegmentedColormap.from_list("div_rb", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#C0292B"])
cmap_hm.set_bad("#EEF2F6")

layers_spec = [
    ("Measured MS\n(reference)",            Z_ms,   128.5 + DY_R2, 9.1, INK,    False),
    (f"SCP2000\n(r = {med_r_200:.2f})",     Z_scp,  118.7 + DY_R2, 9.1, C_CORAL, True),
    (f"mRNA\n(r = {med_r_mrna_200:.2f})",   Z_mrna, 109.6 + DY_R2, 8.3, INK,    False),
    (f"MS protein\n(r = {med_r_prot_200:.2f})",Z_prot, 100.5 + DY_R2, 8.3, INK,    False),
]
last_im = None
for lbl_ly, Z_mat, y0_ly, h_ly, col_ly, is_b in layers_spec:
    ax_ly = ax_mm(HM_X, y0_ly, HM_W, h_ly)
    sub_z = np.ma.masked_invalid(np.clip(Z_mat[col_order][:, row_order].T, -1.6, 1.6))
    last_im = ax_ly.imshow(sub_z, aspect="auto", cmap=cmap_hm, vmin=-1.6, vmax=1.6, interpolation="nearest", rasterized=True)
    ax_ly.set_xticks([]); ax_ly.set_yticks([])
    for sp in ax_ly.spines.values():
        sp.set_linewidth(0.55 if is_b else 0.45)
        sp.set_edgecolor(C_CORAL if is_b else "#475569")
    ax_ly.text(-0.024, 0.5, lbl_ly, transform=ax_ly.transAxes, ha="right", va="center",
               fontsize=7.05, fontweight=("bold" if is_b else "normal"), color=col_ly, linespacing=1.05)

# Site r track + Z colorbar
ax_sr = ax_mm(60.8, 118.7 + DY_R2, 4.4, 18.9)
y_sites = np.arange(len(site_r_ord))
r_cols = [SEQ_CMAP(min(1.0, max(0.15, v / 0.72))) for v in np.clip(site_r_ord, 0.0, 0.85)]
ax_sr.barh(y_sites[::-1], np.maximum(site_r_ord, 0.02), height=1.0, color=r_cols, edgecolor="none")
ax_sr.axvline(med_r_200, color=INK, ls="--", lw=0.65)
ax_sr.set_xlim(0, 0.85); ax_sr.set_ylim(-0.5, len(site_r_ord) - 0.5)
ax_sr.set_yticks([]); ax_sr.set_xticks([0.0, 0.5]); ax_sr.set_xticklabels(["0", "0.5"], fontsize=7.05)
ax_sr.get_xticklabels()[0].set_ha("right")
ax_sr.get_xticklabels()[1].set_ha("left")
clean_spines(ax_sr, left=True, bottom=True)
ax_sr.set_title("Site r", fontsize=7.1, pad=7.8)

ax_zcb = ax_mm(61.0, 101.2 + DY_R2, 1.7, 11.0)
cb = fig.colorbar(last_im, cax=ax_zcb, orientation="vertical", ticks=[-2, 0, 2])
cb.ax.tick_params(labelsize=7.05, pad=1.1, length=1.4); cb.outline.set_linewidth(0.45)
ax_zcb.set_title("Z", fontsize=7.1, pad=1.6)

# Compact 2-row 8-lineage legend below heatmap
ax_cleg = ax_mm(11.0, 92.6 + DY_R2, 53.5, 6.4)
ax_cleg.set_xlim(0, 4.0); ax_cleg.set_ylim(0, 2.0); ax_cleg.axis("off")
for idx_c8, g_nm in enumerate(CANCER8_ORDER):
    cx_l = (idx_c8 % 4) * 1.00
    cy_l = 1.48 if idx_c8 < 4 else 0.42
    ax_cleg.add_patch(Rectangle((cx_l, cy_l - 0.18), 0.12, 0.36, facecolor=CANCER8_PAL[g_nm], edgecolor="none"))
    ax_cleg.text(cx_l + 0.16, cy_l, g_nm, va="center", ha="left", fontsize=7.05, color=INK)

# ==============================================================================
# PANEL C — Three-Column Benchmark: Seen sites | Unseen sites | Unseen proteins (<30% ID)
#   Zero legend clutter, zero x / NA / No output symbols, 11 uniform method rows.
# ==============================================================================
M_MRNA  = "#C89446"   # Morandi ochre gold
M_MS    = "#4A6F94"   # Morandi slate navy
M_DREAM = "#798EC8"   # Soft periwinkle blue (Guan-DREAM baseline in Panel D Switch)
M_EXT   = "#7E97B0"   # Steel slate for external RNA->phospho baselines
M_SCP   = "#B5384B"   # Deep burgundy

bench_idx = t_siter11.set_index("model")
dot_models = [
    ("SCP2000_v2",    "SCP2000"),
    ("sciPENN",       "sciPENN"),
    ("scPair",        "scPair"),
    ("scButterfly_B", "scButterfly"),
    ("scTranslator",  "scTranslator"),
    ("DeepGxP",       "DeepGxP"),
    ("F0_Linear",     "Pred. protein"),
    ("MS_Parent_Prot","MS protein"),
    ("Guan_DREAM",    "DREAM"),
    ("scLinear",      "scLinear"),
    ("Parent_mRNA",   "mRNA"),
]
n_m = len(dot_models)
y_rows = np.arange(n_m, dtype=float)[::-1]
_ms_ceil_r = float(t_ceil_sent.loc[t_ceil_sent["modality"].astype(str).str.contains("DREAM_SC3_Primary", regex=False), "inter_lab_MS_replicate_ceiling_r"].iloc[0])

def _c_col(m_key: str) -> str:
    if m_key == "SCP2000_v2":
        return M_SCP
    if m_key == "MS_Parent_Prot":
        return M_MS
    if m_key == "F0_Linear":
        return C_TEAL
    if m_key == "Parent_mRNA":
        return M_MRNA
    return M_EXT

tag_letter("C", 67.2, 144.5 + DY_R2)

# Keep ar[9] invisible placeholder so refine_main.py axis indices ar[0..25] stay 100% locked
ax_dotcb = ax_mm(78.8, 143.0 + DY_R2, 1.0, 0.5)
ax_dotcb.set_visible(False)

# Column 1 (ar[10]): Seen sites (23,824 shared evaluable seen sites + 0.59 MS replicate ceiling)
ax_szleg = ax_mm(80.6, 99.4 + DY_R2, 11.0, 39.8)
ax_szleg.axvline(0.0, color="#64748B", ls="-", lw=0.55, zorder=2)
ax_szleg.axvline(_ms_ceil_r, color="#475569", ls="--", lw=0.60, zorder=2)
ax_szleg.text(_ms_ceil_r - 0.025, 1.45, f"MS {_ms_ceil_r:.2f}",
              rotation=90, ha="right", va="center", fontsize=6.55, color="#475569", zorder=4)

for ri, (m_key, _) in enumerate(dot_models):
    yb = y_rows[ri]
    r_v = float(bench_idx.loc[m_key, "SeenS0_r_common11_ens"])
    ax_szleg.barh([yb], [r_v], height=0.58, color=_c_col(m_key), edgecolor="none", zorder=3)

ax_szleg.set_xlim(-0.20, 0.66)
ax_szleg.set_ylim(-0.58, n_m - 0.42)
ax_szleg.set_yticks(y_rows)
ax_szleg.set_yticklabels([m[1] for m in dot_models], fontsize=6.75)
ax_szleg.set_xticks([0.0, 0.4])
ax_szleg.set_xticklabels(["0", "0.4"], fontsize=6.55)
ax_szleg.tick_params(axis="x", pad=1.0, length=1.4)
ax_szleg.tick_params(axis="y", pad=1.2, length=1.4)
ax_szleg.set_title("Seen\nsites", fontsize=6.7, color=INK, pad=2.2, linespacing=0.94)
clean_spines(ax_szleg, left=True, bottom=True)

# Column 2 (ar[11]): Unseen sites (4,721 site-held-out sites)
ax_c2 = ax_mm(93.0, 99.4 + DY_R2, 10.8, 39.8)
ax_c2.axvline(0.0, color="#64748B", ls="-", lw=0.55, zorder=2)
for ri, (m_key, _) in enumerate(dot_models):
    yb = y_rows[ri]
    raw_u = bench_idx.loc[m_key, "UnseenS1_r_own_ens"]
    if pd.isna(raw_u):
        ax_c2.text(0.03, yb, "NA", ha="left", va="center", fontsize=6.5, color="#94A3B8", zorder=4)
        continue
    ru = float(raw_u)
    ax_c2.barh([yb], [ru], height=0.58, color=_c_col(m_key), edgecolor="none", zorder=3)

ax_c2.set_xlim(-0.20, 0.66)
ax_c2.set_ylim(-0.58, n_m - 0.42)
ax_c2.set_yticks([])
ax_c2.set_xticks([0.0, 0.4])
ax_c2.set_xticklabels(["0", "0.4"], fontsize=6.55)
ax_c2.tick_params(axis="x", pad=1.0, length=1.4)
ax_c2.set_xlabel("Median site r", fontsize=6.8, labelpad=0.9)
ax_c2.set_title("Unseen\nsites", fontsize=6.7, color=INK, pad=2.2, linespacing=0.94)
clean_spines(ax_c2, left=True, bottom=True)

# Column 3 (ar[12]): Unseen proteins (296 unseen human parent proteins, <30% BLAST identity, n = 157 sites)
ax_c3 = ax_mm(105.2, 99.4 + DY_R2, 10.8, 39.8)
ax_c3.axvline(0.0, color="#64748B", ls="-", lw=0.55, zorder=2)
for ri, (m_key, _) in enumerate(dot_models):
    yb = y_rows[ri]
    raw_up = bench_idx.loc[m_key, "UnseenProtLt30_r_own_ens"]
    if pd.isna(raw_up):
        ax_c3.text(0.03, yb, "NA", ha="left", va="center", fontsize=6.5, color="#94A3B8", zorder=4)
        continue
    rup = float(raw_up)
    ax_c3.barh([yb], [rup], height=0.58, color=_c_col(m_key), edgecolor="none", zorder=3)

ax_c3.set_xlim(-0.20, 0.66)
ax_c3.set_ylim(-0.58, n_m - 0.42)
ax_c3.set_yticks([])
ax_c3.set_xticks([0.0, 0.4])
ax_c3.set_xticklabels(["0", "0.4"], fontsize=6.55)
ax_c3.tick_params(axis="x", pad=1.0, length=1.4)
ax_c3.set_title("Unseen\nproteins", fontsize=6.7, color=INK, pad=2.2, linespacing=0.94)
clean_spines(ax_c3, left=True, bottom=True)


# ==============================================================================
# ROW 2 RIGHT — PANEL D, E, F:
#   D: 4 Abundance-Decoupled Site Facets + 158 Human Kinases Catalytic Activity (5 pure Pearson r groups)
#   E: Mouse & Viral Zero-Shot ROC (1:1 square, AUROC annotated)
#   F: 332 MS-Verified Intra-Protein Opposing Switches (Intra-protein Δr, DREAM vs SCP2000)
# ==============================================================================
tag_letter("D", 119.0, 144.5 + DY_R2)

# Clean 3-item legend directly over Panel D containing ONLY the 3 box series present in Panel D
ax_mleg = ax_mm(125.4, 141.6 + DY_R2, 46.4, 2.8)
ax_mleg.set_xlim(0.0, 46.4); ax_mleg.set_ylim(0.0, 2.8); ax_mleg.axis("off")
for x_ml, lbl_ml, col_ml in [
    (0.0,  "mRNA",       M_MRNA),
    (12.8, "MS protein", M_MS),
    (31.2, "SCP2000",    M_SCP),
]:
    ax_mleg.add_patch(Rectangle((x_ml, 0.74), 1.9, 1.30, facecolor=col_ml, edgecolor="none"))
    ax_mleg.text(x_ml + 2.4, 1.4, lbl_ml, va="center", ha="left", fontsize=6.75, color=INK)

c_bot_npz = np.load(p_c_bot)

rppa42 = t_rppa_site[t_rppa_site["paired_4method_pan_n10"] == 1].copy()
facets_spec = [
    ("RPPA",      rppa42["r_pan_Parent_Gene_mRNA"].values, rppa42["r_pan_MS_Protein_Measured"].values, rppa42["r_pan_SCP2000_v2"].values),
    ("Decoupled", d_real_npz["dec_mrna"],                  d_real_npz["dec_ms"],                       d_real_npz["dec_scp"]),
    ("T-loop",    d_real_npz["tl_mrna"],                   d_real_npz["tl_ms"],                        d_real_npz["tl_scp"]),
    ("Complex",   d_real_npz["core_mrna"],                 d_real_npz["core_ms"],                      d_real_npz["core_scp"]),
]
ax_d_all = ax_mm(125.4, 126.2 + DY_R2, 46.4, 15.0)
ax_d_all.axhline(0.0, color="#CBD5E1", ls=":", lw=0.55, zorder=1)
ax_d_all.axvline(3.52, color="#94A3B8", ls="--", lw=0.55, zorder=1.5)
for gi in range(5):
    if gi % 2 == 1:
        ax_d_all.axvspan(gi - 0.46, gi + 0.46, color="#F8FAFC", zorder=0)

for gi, (_, a_mr, a_ms, a_sc) in enumerate(facets_spec):
    arrs = [a_mr[np.isfinite(a_mr)], a_ms[np.isfinite(a_ms)], a_sc[np.isfinite(a_sc)]]
    g_whi = -1.0
    for dx_o, arr, col in zip([-0.24, 0.0, 0.24], arrs, [M_MRNA, M_MS, M_SCP]):
        xc = gi + dx_o
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        wlo, whi = np.percentile(arr, [10, 90])
        g_whi = max(g_whi, float(whi))
        ax_d_all.plot([xc, xc], [wlo, whi], color="#475569", lw=0.50, zorder=2)
        ax_d_all.plot([xc - 0.055, xc + 0.055], [wlo, wlo], color="#475569", lw=0.46, zorder=2)
        ax_d_all.plot([xc - 0.055, xc + 0.055], [whi, whi], color="#475569", lw=0.46, zorder=2)
        ax_d_all.add_patch(Rectangle((xc - 0.090, q25), 0.180, q75 - q25, facecolor=col, edgecolor=INK, lw=0.35, alpha=0.90, zorder=3))
        ax_d_all.plot([xc - 0.090, xc + 0.090], [q50, q50], color="white", lw=0.85, zorder=4)
    _st_fac = bm.stars(float(_sp_stats.mannwhitneyu(arrs[2], arrs[1], alternative="two-sided").pvalue))
    if _st_fac != "ns":
        ax_d_all.text(gi + 0.24, g_whi + 0.050, _st_fac, ha="center", va="bottom", fontsize=6.55, color="#475569", zorder=6)

k_mrna = t_ksea159["r_mrna_vs_meas"].to_numpy(float)
k_scp  = t_ksea159["r_pred_vs_meas"].to_numpy(float)
k_whi = -1.0
for dx_o, arr, col in [(-0.14, k_mrna[np.isfinite(k_mrna)], M_MRNA), (0.14, k_scp[np.isfinite(k_scp)], M_SCP)]:
    xc = 4.0 + dx_o
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    wlo, whi = np.percentile(arr, [10, 90])
    k_whi = max(k_whi, float(whi))
    ax_d_all.plot([xc, xc], [wlo, whi], color="#475569", lw=0.50, zorder=2)
    ax_d_all.plot([xc - 0.055, xc + 0.055], [wlo, wlo], color="#475569", lw=0.46, zorder=2)
    ax_d_all.plot([xc - 0.055, xc + 0.055], [whi, whi], color="#475569", lw=0.46, zorder=2)
    ax_d_all.add_patch(Rectangle((xc - 0.095, q25), 0.19, q75 - q25, facecolor=col, edgecolor=INK, lw=0.35, alpha=0.90, zorder=3))
    ax_d_all.plot([xc - 0.095, xc + 0.095], [q50, q50], color="white", lw=0.85, zorder=4)
_km_ok = np.isfinite(k_mrna) & np.isfinite(k_scp)
_st_kin = bm.stars(float(_sp_stats.wilcoxon(k_scp[_km_ok], k_mrna[_km_ok], alternative="two-sided").pvalue))
if _st_kin != "ns":
    ax_d_all.text(4.0, k_whi + 0.055, _st_kin, ha="center", va="bottom", fontsize=6.55, color="#475569", zorder=6)

ax_d_all.set_xlim(-0.46, 4.46); ax_d_all.set_ylim(-0.32, 1.12)
ax_d_all.set_xticks([0, 1, 2, 3, 4])
ax_d_all.set_xticklabels(["RPPA", "Decoupled", "T-loop", "Complex", "Kinase"], fontsize=6.65)
ax_d_all.tick_params(axis="x", pad=1.1, length=1.3)
ax_d_all.set_yticks([-0.2, 0.2, 0.6]); ax_d_all.set_yticklabels(["−0.2", "0.2", "0.6"], fontsize=6.7)
ax_d_all.set_ylabel("Pearson r", fontsize=6.8, labelpad=1.0)
clean_spines(ax_d_all, left=True, bottom=True)

# PANEL E — Mouse & Viral ROC (1:1 square, clear below Panel D x-ticks and clear above Panel H UMAP)
tag_letter("E", 119.0, 120.2 + DY_R2)

def _bidir_macro_roc(sub_df: pd.DataFrame, grid_n: int = 161):
    grid = np.linspace(0.0, 1.0, grid_n)
    curves = []
    for y_bin, sc in [
        ((sub_df["ms_dZ_raw"].to_numpy(float) >= 1.0).astype(int),  sub_df["pred_dZ_raw"].to_numpy(float)),
        ((sub_df["ms_dZ_raw"].to_numpy(float) <= -1.0).astype(int), -sub_df["pred_dZ_raw"].to_numpy(float)),
    ]:
        ord_i = np.argsort(-sc, kind="mergesort")
        yb = y_bin[ord_i]
        tp = np.concatenate([[0.0], np.cumsum(yb == 1, dtype=float) / max(int((yb == 1).sum()), 1), [1.0]])
        fp = np.concatenate([[0.0], np.cumsum(yb == 0, dtype=float) / max(int((yb == 0).sum()), 1), [1.0]])
        ufp, idx_u = np.unique(fp, return_index=True)
        utp = np.maximum.accumulate(tp[idx_u])
        for ui, fv in enumerate(ufp):
            utp[ui] = float(np.max(tp[fp == fv]))
        curves.append(np.interp(grid, ufp, utp))
    return grid, 0.5 * (curves[0] + curves[1])

_liv_sub = t_ms_dz[t_ms_dz["organ"] == "Liver"]
_kid_sub = t_ms_dz[t_ms_dz["organ"] == "Kidney"]
_fpr_m, _tpr_liv = _bidir_macro_roc(_liv_sub)
_,      _tpr_kid = _bidir_macro_roc(_kid_sub)
_auc_kid = float(np.trapz(_tpr_kid, _fpr_m))
_auc_liv = float(np.trapz(_tpr_liv, _fpr_m))
_auc_vir = float(c_bot_npz["auc_scp"])
_auc_rsa = float(c_bot_npz["auc_rsa"])

C_E_LIV = "#2B6CB0"
C_E_KID = "#1F9D8B"
C_E_VIR = M_SCP
C_E_RSA = "#64748B"

ax_d1 = ax_mm(125.2, 99.4 + DY_R2, 17.0, 17.0)
ax_d1.plot([0.0, 1.0], [0.0, 1.0], color="#DCE3EC", ls=":", lw=0.45, zorder=1)
ax_d1.plot(c_bot_npz["fpr_rsa"], c_bot_npz["tpr_rsa"], color=C_E_RSA, ls="--", lw=0.85, zorder=2)
ax_d1.plot(c_bot_npz["fpr_scp"], c_bot_npz["tpr_scp"], color=C_E_VIR, ls="-",  lw=1.15, zorder=4)
ax_d1.plot(_fpr_m, _tpr_liv, color=C_E_LIV, ls="-", lw=1.15, zorder=5)
ax_d1.plot(_fpr_m, _tpr_kid, color=C_E_KID, ls="-", lw=1.20, zorder=6)
ax_d1.fill_between(_fpr_m, _fpr_m, _tpr_kid, color=C_E_KID, alpha=0.05, lw=0, zorder=1)

_roc_bb = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.96)
ax_d1.text(0.98, 0.440, f"Kidney {_auc_kid:.2f}", transform=ax_d1.transAxes,
           ha="right", va="center", fontsize=6.55, color=C_E_KID, bbox=_roc_bb, zorder=7)
ax_d1.text(0.98, 0.309, f"Liver {_auc_liv:.2f}", transform=ax_d1.transAxes,
           ha="right", va="center", fontsize=6.55, color=C_E_LIV, bbox=_roc_bb, zorder=7)
ax_d1.text(0.98, 0.178, f"Viral {_auc_vir:.2f}", transform=ax_d1.transAxes,
           ha="right", va="center", fontsize=6.55, color=C_E_VIR, zorder=7)
ax_d1.text(0.98, 0.047, f"RSA {_auc_rsa:.2f}", transform=ax_d1.transAxes,
           ha="right", va="center", fontsize=6.55, color=C_E_RSA, zorder=7)

ax_d1.set_xlim(-0.02, 1.02); ax_d1.set_ylim(-0.02, 1.02)
ax_d1.set_xticks([0.0, 0.5, 1.0]); ax_d1.set_xticklabels(["0", "0.5", "1"], fontsize=6.65)
ax_d1.set_yticks([0.0, 0.5, 1.0]); ax_d1.set_yticklabels(["0", "0.5", "1"], fontsize=6.65)
ax_d1.set_xlabel("False positive rate", fontsize=6.7, labelpad=0.9)
ax_d1.set_ylabel("True positive rate", fontsize=6.7, labelpad=0.6)
ax_d1.set_title("Mouse & viral", fontsize=6.8, color=INK, pad=2.2)
clean_spines(ax_d1, left=True, bottom=True)

# PANEL F — 332 Intra-Protein Opposing Molecular Switches (within-cohort Δ(site A - site B) r)
tag_letter("F", 145.0, 120.2 + DY_R2)
ax_ext = ax_mm(152.6, 99.4 + DY_R2, 19.4, 17.0)
ax_ext.axhline(0.0, color="#64748B", ls="--", lw=0.60, zorder=1)

_sw_guan = c_bot_npz["opp_m0_guan"].astype(float)
_sw_guan = _sw_guan[np.isfinite(_sw_guan)]
_sw_scp  = c_bot_npz["opp_m0_scp"].astype(float)
_sw_scp  = _sw_scp[np.isfinite(_sw_scp)]

for xc_sw, arr_sw, col_sw in [
    (0.0, _sw_guan, M_DREAM),
    (1.0, _sw_scp,  M_SCP),
]:
    ord_sw = np.argsort(arr_sw, kind="mergesort")
    jit_sw = ((np.arange(len(arr_sw), dtype=float) * 7.0) % 19.0 - 9.0) / 9.0 * 0.145
    ax_ext.scatter(xc_sw + jit_sw, arr_sw[ord_sw], s=2.2, color=col_sw, alpha=0.22, linewidths=0, zorder=2, rasterized=True)
    q25_s, q50_s, q75_s = np.percentile(arr_sw, [25, 50, 75])
    wlo_s, whi_s = np.percentile(arr_sw, [10, 90])
    ax_ext.plot([xc_sw, xc_sw], [wlo_s, whi_s], color="#475569", lw=0.55, zorder=3)
    ax_ext.plot([xc_sw - 0.085, xc_sw + 0.085], [wlo_s, wlo_s], color="#475569", lw=0.50, zorder=3)
    ax_ext.plot([xc_sw - 0.085, xc_sw + 0.085], [whi_s, whi_s], color="#475569", lw=0.50, zorder=3)
    ax_ext.add_patch(Rectangle((xc_sw - 0.165, q25_s), 0.330, q75_s - q25_s, facecolor=col_sw, edgecolor=INK, lw=0.38, alpha=0.92, zorder=4))
    ax_ext.plot([xc_sw - 0.165, xc_sw + 0.165], [q50_s, q50_s], color="white", lw=0.95, zorder=5)
    ax_ext.text(xc_sw, whi_s + 0.040, f"{q50_s:.2f}", ha="center", va="bottom", fontsize=6.55, color=col_sw,
                bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.88), zorder=6)

_br_y0, _br_y1 = 0.78, 0.825
ax_ext.plot([0.0, 0.0, 1.0, 1.0], [_br_y0, _br_y1, _br_y1, _br_y0], color="#475569", lw=0.50, zorder=5)
_st_sw = bm.stars(float(_sp_stats.mannwhitneyu(_sw_scp, _sw_guan, alternative="two-sided").pvalue))
if _st_sw != "ns":
    ax_ext.text(0.5, _br_y1 + 0.015, _st_sw, ha="center", va="bottom", fontsize=6.55, color="#475569", zorder=6)

ax_ext.set_xlim(-0.40, 1.40)
ax_ext.set_ylim(-0.52, 1.02)
ax_ext.set_xticks([0.0, 1.0]); ax_ext.set_xticklabels(["DREAM", "SCP2000"], fontsize=6.56)
ax_ext.tick_params(axis="x", pad=1.2, length=1.4)
ax_ext.set_yticks([-0.4, 0.0, 0.4, 0.8]); ax_ext.set_yticklabels(["−0.4", "0", "0.4", "0.8"], fontsize=6.65)
ax_ext.tick_params(axis="y", pad=1.1, length=1.4)
ax_ext.set_ylabel("Intra-protein Δr", fontsize=6.7, labelpad=0.8)
ax_ext.set_title("Opposing switches", fontsize=6.8, color=INK, pad=2.2)
clean_spines(ax_ext, left=True, bottom=True)


# ==============================================================================
# ROW 3 — PANEL D (Left: Atlas Modalities & Organ-Mapped) + PANEL E (Right: 221-Kinase UMAPs)
# ==============================================================================
tag_letter("G", 1.5, 81.2)

ax_b1 = ax_mm(17.8, 67.4, 32.5, 14.3)
y_m = np.arange(5)[::-1]
m_vals = [MOD5_COHS[m] for m in MOD5_ORDER]
for _gx in (100, 1000):
    ax_b1.axvline(_gx, color="#E8EEF5", lw=0.45, zorder=0)
ax_b1.barh(y_m, m_vals, height=0.62, color=[MOD5_PAL[m] for m in MOD5_ORDER], edgecolor="none", zorder=2)
for yy, mv in zip(y_m, m_vals):
    ax_b1.text(mv * 1.18, yy, f"{mv:,}", va="center", ha="left", fontsize=7.05, color=INK)
ax_b1.set_xscale("log")
ax_b1.set_xlim(10, 18000)
ax_b1.set_xticks([10, 100, 1000])
ax_b1.set_xticklabels(["10", "100", "1k"], fontsize=7.05)
ax_b1.set_yticks(y_m)
ax_b1.set_yticklabels([MOD5_SHORT[m] for m in MOD5_ORDER], fontsize=7.05)
ax_b1.tick_params(axis="y", pad=1.8, length=1.6)
clean_spines(ax_b1, left=True, bottom=True)

ax_b2 = ax_mm(17.8, 41.4, 32.5, 21.7)
y_o = np.arange(len(ORGAN_ORDER))[::-1]
ax_b2.axvline(30, color="#E8EEF5", lw=0.45, zorder=0)
ax_b2.plot([60, 60], [5.35, len(ORGAN_ORDER) - 0.45], color="#E8EEF5", lw=0.45, zorder=0)
left_acc = np.zeros(len(ORGAN_ORDER), dtype=float)
for m_key in MOD5_ORDER:
    vk = piv_units[m_key].to_numpy(float) / 1000.0
    ax_b2.barh(y_o, vk, left=left_acc, height=0.64, color=MOD5_PAL[m_key], edgecolor="white", lw=0.35, zorder=2)
    left_acc += vk
ax_b2.set_xlim(0, 88.0)
ax_b2.set_ylim(-0.55, len(ORGAN_ORDER) - 0.45)
ax_b2.set_yticks(y_o)
ax_b2.set_yticklabels(ORGAN_ORDER, fontsize=7.05)
ax_b2.tick_params(axis="y", pad=1.8, length=1.6)
for idx_o, oname in enumerate(ORGAN_ORDER):
    ax_b2.text(left_acc[idx_o] + 1.4, y_o[idx_o], f"{int(piv_cohs.get(oname, 0))}", va="center", ha="left", fontsize=7.05)
ax_b2.set_xticks([0, 30, 60])
ax_b2.set_xticklabels(["0", "30k", "60k"], fontsize=7.05)
ax_b2.set_xlabel("Samples (cohorts at end)", fontsize=7.05, labelpad=0.8)
for il_m, mk_b in enumerate(MOD5_ORDER):
    yb_l = 4.55 - il_m * 1.08
    ax_b2.add_patch(Rectangle((53.5, yb_l - 0.28), 5.2, 0.56, facecolor=MOD5_PAL[mk_b], edgecolor="none"))
    ax_b2.text(60.2, yb_l, MOD5_SHORT[mk_b], va="center", ha="left", fontsize=7.05, color=INK)
clean_spines(ax_b2, left=True, bottom=True)

# --- ROW 3 RIGHT — PANEL E: Non-circular 221-Kinase Y-KSEA UMAPs (SP1–SP8 + Organ system) ---
tag_letter("H", 53.0, 81.2)

# Non-circular UMAP computed purely on the 221 valid site-level Y_KSEA_422 enzymes (per-sample z-score only,
# zero modality alignment, zero SP1-SP8 input!) — coloring by SP1-SP8 & Malignant is an independent validation!
um_h = np.load(p_um_h, allow_pickle=True)
u1_h = um_h["umap_1"].astype(np.float32)
u2_h = um_h["umap_2"].astype(np.float32)
mod_h = um_h["modality"].astype(str)
org_h = np.array([ORGAN_MERGE.get(s, "Pan-tissue") for s in um_h["organ_system"].astype(str)])
is_mal_h = um_h["is_malignant"].astype(int)          # -1 unannotated (122.5k), 0 non-malignant (76.4k), 1 malignant (11.8k)

sp8_npz = np.load(p_sp8, allow_pickle=True)
sp8_all = sp8_npz["sp_dom"].astype(int)              # 0..7 -> SP1..SP8 across all 210,662 samples
mat8_80 = sp8_npz["mat_raw"].astype(np.float32)      # (8, 80)
kin80 = sp8_npz["kinase_names"].astype(str)
Z8 = sp8_npz["linkage_Z"]

# Official Module 11 8 Conserved Signaling Programs (SP1–SP8, rank-stability k=8, 84.7% energy, bulk-scRNA r=0.866)
SP8_IDS = [f"SP{i}" for i in range(1, 9)]
SP8_NAMES = [
    "Mitotic / CDK1-CK2",     # SP1: CSNK2A1/2, CDC7, BUB1, CDK2, AURKB, CDK1
    "PKC / ERK-S6K",          # SP2: PRKCD/E/G, RPS6KB2, MAPK3/1, SRC
    "JNK / p38-MAPK",         # SP3: MAPK8/9/10, MAP3K7, MAPK14, GSK3B, CDK4/7
    "PDPK1 / TTBK1",          # SP4: PDPK1, TTBK1, LRRK2, TTK, NUAK1, DYRK1A
    "ROCK / PAK-PKCα",        # SP5: PAK2/1, PRKCA, ROCK2/1, MAPKAPK2
    "Transcriptional CDKs",   # SP6: CDK18/19/17/10/13/16/8/3/6/12
    "Immune TK / IKK",        # SP7: LYN, ABL1, AXL, LCK, IKBKB, CSK, TBK1
    "SRC / FYN-JAK2",         # SP8: BLK, PTPN2, YES1, FGR, ERBB2, HCK, FYN, JAK2
]
# 8 distinct vivid jewel colors for SP1–SP8 (zero black)
SP8_PAL = [
    "#D95F02",  # SP1 burnt orange
    "#E7298A",  # SP2 magenta
    "#1B9E77",  # SP3 jade green
    "#7570B3",  # SP4 indigo-violet
    "#E6AB02",  # SP5 mustard gold
    "#66A61E",  # SP6 leaf green
    "#386CB0",  # SP7 cobalt blue
    "#E15759",  # SP8 vermilion
]

# Tight 99.0% coordinate bounds for the 221-kinase UMAP (cuts outlier dust so domains fill canvas!)
ux_lo, ux_hi = float(np.percentile(u1_h, 0.5)) - 0.3, float(np.percentile(u1_h, 99.5)) + 0.3
uy_lo, uy_hi = float(np.percentile(u2_h, 0.5)) - 0.3, float(np.percentile(u2_h, 99.5)) + 0.3

def _local_purity_order(x, y, labels_int, n_classes: int, grid: int = 130, bg_class: int | None = None):
    """Order points by local 2D grid neighborhood purity (low-purity boundary underneath, core domains on top)."""
    bx = np.clip(((x - ux_lo) / max(ux_hi - ux_lo, 1e-6) * (grid - 1)).astype(np.int32), 0, grid - 1)
    by = np.clip(((y - uy_lo) / max(uy_hi - uy_lo, 1e-6) * (grid - 1)).astype(np.int32), 0, grid - 1)
    cell = bx * grid + by
    tot = np.bincount(cell, minlength=grid * grid).astype(np.float32)
    pur = np.zeros(len(x), dtype=np.float32)
    for c_id in range(n_classes):
        m = (labels_int == c_id)
        if not np.any(m):
            continue
        cnt = np.bincount(cell[m], minlength=grid * grid).astype(np.float32)
        pur[m] = cnt[cell[m]] / np.maximum(tot[cell[m]], 1.0)
    if bg_class is not None:
        pur[labels_int == bg_class] *= 0.35
    return np.argsort(pur, kind="mergesort"), pur

def style_cohesive_umap(ax, show_axes: bool = False, pad_right: float = 0.0):
    ax.set_xlim(ux_lo, ux_hi + pad_right); ax.set_ylim(uy_lo, uy_hi); ax.axis("off")
    if show_axes:
        ax.plot([0.03, 0.18], [0.04, 0.04], transform=ax.transAxes, color=INK, lw=0.7, clip_on=False)
        ax.plot([0.03, 0.03], [0.04, 0.22], transform=ax.transAxes, color=INK, lw=0.7, clip_on=False)
        ax.text(0.105, 0.002, "UMAP 1", transform=ax.transAxes, ha="center", va="top", fontsize=7.05)
        ax.text(0.002, 0.13, "UMAP 2", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=7.05)

# --- E1 (Right-Left): Non-circular 221-kinase Y-KSEA UMAP colored by SP1–SP8 (purity-ordered!) ---
ord_e1, pur_e1 = _local_purity_order(u1_h, u2_h, sp8_all, 8)
ax_e1 = ax_mm(57.5, 39.2, 47.0, 38.6)
cols_e1 = np.array([SP8_PAL[c] for c in sp8_all], dtype=object)
# Plot lower-purity boundary points softly underneath, core domain points crisply on top
mid_e1 = int(len(ord_e1) * 0.45)
ax_e1.scatter(u1_h[ord_e1[:mid_e1]], u2_h[ord_e1[:mid_e1]], c=cols_e1[ord_e1[:mid_e1]], s=0.18, alpha=0.22, linewidths=0, rasterized=True)
ax_e1.scatter(u1_h[ord_e1[mid_e1:]], u2_h[ord_e1[mid_e1:]], c=cols_e1[ord_e1[mid_e1:]], s=0.28, alpha=0.90, linewidths=0, rasterized=True)
style_cohesive_umap(ax_e1, show_axes=True, pad_right=0.0)
sp_nudge = {
    "SP1": (0.8, 3.6),
    "SP2": (-6.0, -2.0),
    "SP3": (-0.6, -1.6),
    "SP4": (3.8, 0.8),
    "SP5": (1.2, -4.0),
    "SP6": (-0.6, 1.8),
    "SP7": (-4.5, 1.2),
    "SP8": (5.2, -1.2),
}
for ci in range(8):
    m_ci = (sp8_all == ci) & (pur_e1 >= np.percentile(pur_e1[sp8_all == ci], 65))
    cx_c, cy_c = float(np.median(u1_h[m_ci])), float(np.median(u2_h[m_ci]))
    dx_n, dy_n = sp_nudge[SP8_IDS[ci]]
    ax_e1.text(cx_c + dx_n, cy_c + dy_n, SP8_IDS[ci], ha="center", va="center", fontsize=7.05, fontweight="bold",
               color="#111111", bbox=dict(boxstyle="round,pad=0.13", fc="white", ec=SP8_PAL[ci], lw=0.85, alpha=0.93), zorder=6)

# --- E2 (Middle): Organ system (all 12 systems, purity-ordered with Pan-tissue underneath!) ---
ORG12_SPEC = [
    ("GI tract",             "GI tract",     "#F59E0B"),
    ("Blood & immune",       "Blood",        "#2563EB"),
    ("Breast",               "Breast",       "#EC4899"),
    ("Pan-tissue & other",   "Pan-tissue",   "#8B5CF6"),
    ("Lung & thoracic",      "Lung",         "#06B6D4"),
    ("Brain & CNS",          "Brain / CNS",  "#EF4444"),
    ("Kidney & urologic",    "Kidney",       "#84CC16"),
    ("Skin, H&N & soft",     "Skin / H&N",   "#10B981"),
    ("Gynecologic",          "Gynec.",       "#F472B6"),
    ("Liver & pancreas",     "Liver / panc.","#D97706"),
    ("Cell lines & screens", "Cell lines",   "#6366F1"),
    ("Normal reference",     "Normal ref.",  "#14B8A6"),
]
ORG12_PAL = {k: col for k, _, col in ORG12_SPEC}
ORG12_IDX = {k: i for i, (k, _, _) in enumerate(ORG12_SPEC)}
org12_raw = um_h["organ_system"].astype(str)
org12_int = np.array([ORG12_IDX.get(o, 3) for o in org12_raw], dtype=np.int32)
cols_e2 = np.array([ORG12_PAL.get(o, "#8B5CF6") for o in org12_raw], dtype=object)
ord_e2, _ = _local_purity_order(u1_h, u2_h, org12_int, 12, bg_class=3)

ax_e2 = ax_mm(106.8, 39.2, 65.2, 38.6)
mid_e2 = int(len(ord_e2) * 0.45)
ax_e2.scatter(u1_h[ord_e2[:mid_e2]], u2_h[ord_e2[:mid_e2]], c=cols_e2[ord_e2[:mid_e2]], s=0.16, alpha=0.22, linewidths=0, rasterized=True)
ax_e2.scatter(u1_h[ord_e2[mid_e2:]], u2_h[ord_e2[mid_e2:]], c=cols_e2[ord_e2[mid_e2:]], s=0.26, alpha=0.88, linewidths=0, rasterized=True)
style_cohesive_umap(ax_e2, show_axes=False, pad_right=16.5)
for io12, (_, o_short, o_col) in enumerate(ORG12_SPEC):
    yl = 0.96 - io12 * 0.085
    ax_e2.scatter([0.740], [yl], s=11, color=o_col, transform=ax_e2.transAxes, clip_on=False)
    ax_e2.text(0.770, yl, o_short, transform=ax_e2.transAxes, ha="left", va="center", fontsize=7.05, color=INK)

# Load Human-Mouse matched-organ r/p for Panel F
cm_npz = np.load(p_cm_npz, allow_pickle=True)
hm_rs = cm_npz["hm_organ_r"].astype(float)
hm_ps = cm_npz["hm_organ_p"].astype(float)

# --- PANEL F: Official 8 Conserved Signaling Programs (SP1–SP8) x 80 Core Kinases Diagonal Heatmap ---
tag_letter("I", 1.5, 34.4)

col_mu = mat8_80.mean(axis=0, keepdims=True)
col_sd = np.maximum(mat8_80.std(axis=0, keepdims=True), 1e-5)
mat8_80_rel = (mat8_80 - col_mu) / col_sd


# Center 8 x 80 Sleek Diagonal Kinase Heatmap (lifted +3.0 mm from bottom so MAPKAPK2 is 100% unclipped!)
ax_eh = ax_mm(4.5, 15.2, 111.0, 16.5)
im_eh = ax_eh.imshow(np.clip(mat8_80_rel, -1.8, 2.2), aspect="auto", cmap=cmap_hm, vmin=-1.8, vmax=2.2,
                     interpolation="nearest", rasterized=True)
for r_div in range(1, 8):
    ax_eh.axhline(r_div - 0.5, color="white", lw=0.65)
for c_div in range(10, 80, 10):
    ax_eh.axvline(c_div - 0.5, color="white", lw=0.35, alpha=0.65)
for sp in ax_eh.spines.values():
    sp.set_linewidth(0.45); sp.set_edgecolor("#475569")
ax_eh.set_yticks([])

# 24 landmark kinase names along the bottom (3 per 10-kinase block -> evenly spaced, zero overlap!)
k_ticks = [b * 10 + off for b in range(8) for off in (1, 4, 8)]
ax_eh.set_xticks(k_ticks)
ax_eh.set_xticklabels([kin80[k] for k in k_ticks], rotation=90, fontsize=7.05)
ax_eh.tick_params(axis="x", length=1.5, pad=1.2)

# Right 2 Synchronized Stacked Composition Tracks + Human-Mouse Organ Conservation Bar
TR_Y, TR_H = 15.2, 16.5
track_specs = [
    ("Modality", 116.5, 5.6),
    ("Organ",    122.8, 5.6),
]
for tr_lbl, tr_x, tr_w in track_specs:
    ax_tr = ax_mm(tr_x, TR_Y, tr_w, TR_H)
    ax_tr.set_xlim(0.0, 1.0); ax_tr.set_ylim(-0.5, 7.5); ax_tr.invert_yaxis()
    for ci in range(8):
        m_ci = sp8_all == ci
        if tr_lbl == "Modality":
            x_acc = 0.0
            for mk in MOD_ORDER:
                frac = float((mod_h[m_ci] == mk).mean())
                if frac > 0:
                    ax_tr.add_patch(Rectangle((x_acc, ci - 0.44), frac, 0.88, facecolor=MOD_PAL[mk], edgecolor="none"))
                    x_acc += frac
            ax_tr.add_patch(Rectangle((0.0, ci - 0.44), 1.0, 0.88, facecolor="none", edgecolor="white", lw=0.30))
        else:
            x_acc = 0.0
            for onm in ORGAN_ORDER:
                frac = float((org_h[m_ci] == onm).mean())
                if frac > 0:
                    ax_tr.add_patch(Rectangle((x_acc, ci - 0.44), frac, 0.88, facecolor=ORGAN_PAL[onm], edgecolor="none"))
                    x_acc += frac
            ax_tr.add_patch(Rectangle((0.0, ci - 0.44), 1.0, 0.88, facecolor="none", edgecolor="white", lw=0.30))
    ax_tr.set_xticks([]); ax_tr.set_yticks([])
    for sp in ax_tr.spines.values():
        sp.set_visible(False)
    ax_tr.text(0.5, -0.025, tr_lbl, transform=ax_tr.transAxes, ha="center", va="top", rotation=90, fontsize=7.05, color=INK)

# Human-Mouse matched-organ conservation r track (loaded from HERO cache, zero bare /release/ read!)
ax_hm = ax_mm(129.4, TR_Y, 8.8, TR_H)
ax_hm.set_xlim(0.0, 1.05); ax_hm.set_ylim(-0.5, 7.5); ax_hm.invert_yaxis()
for ci in range(8):
    ax_hm.add_patch(Rectangle((0.0, ci - 0.34), 1.0, 0.68, facecolor="#EEF2F6", edgecolor="none"))
    ax_hm.add_patch(Rectangle((0.0, ci - 0.34), hm_rs[ci], 0.68, facecolor=SP8_PAL[ci], alpha=0.38, edgecolor="none"))
    star = "*" if hm_ps[ci] < 0.05 else ""
    pass  # numbers removed per user request
ax_hm.set_xticks([]); ax_hm.set_yticks([])
for sp in ax_hm.spines.values():
    sp.set_visible(False)
ax_hm.text(0.5, -0.025, "H–M r", transform=ax_hm.transAxes, ha="center", va="top", rotation=90, fontsize=7.05, color=INK)

# Far Right: Official SP1–SP8 Colored Badges + Canonical Program Names
ax_elbl = ax_mm(139.0, TR_Y, 34.0, TR_H)
ax_elbl.set_xlim(0.0, 34.0); ax_elbl.set_ylim(-0.5, 7.5); ax_elbl.invert_yaxis(); ax_elbl.axis("off")
for ci in range(8):
    ax_elbl.add_patch(Rectangle((0.0, ci - 0.36), 6.2, 0.72, facecolor=SP8_PAL[ci], edgecolor="none"))
    ax_elbl.text(3.1, ci, SP8_IDS[ci], ha="center", va="center", fontsize=7.05, fontweight="bold", color="#FFFFFF")
    ax_elbl.text(7.1, ci, SP8_NAMES[ci], ha="left", va="center", fontsize=7.05, color=INK)

# Compact horizontal Z colorbar below program labels (tucked slightly inward and lifted for bottom safety margin)
ax_ecb = ax_mm(146.5, 6.2, 22.5, 1.6)
cbe = fig.colorbar(im_eh, cax=ax_ecb, orientation="horizontal", ticks=[-1.5, 0, 2])
cbe.ax.tick_params(labelsize=7.05, pad=1.0, length=1.4); cbe.outline.set_linewidth(0.45)
ax_ecb.set_title("Relative Y-KSEA Z", fontsize=7.05, pad=1.6)
fig.text(133.8 / W, 33.4 / H, "*P < 0.05", ha="center", va="bottom", fontsize=7.05, color="#475569")


# ==============================================================================
# 3. Export Canonical PDF & High-Res PNG
# ==============================================================================
out_pdf = OUT_DIR / "Fig1.pdf"
out_png = OUT_DIR / "Fig1.png"

from refine_main import align
align(fig, "Fig1", HERE / "data")
fig.savefig(out_pdf, format="pdf")
fig.savefig(out_png, format="png", dpi=300)
plt.close(fig)
manifest = fs.write_used_tables()
if not manifest or not (OUT_DIR / "USED_TABLES.json").samefile(manifest):
    raise RuntimeError("Fig1 source manifest missing or misplaced")
print(f"Saved HEOCA-Proportioned Cell 174.0 x 225.0 mm Fig1 (Panels A–I) -> {out_pdf} & {out_png}")
