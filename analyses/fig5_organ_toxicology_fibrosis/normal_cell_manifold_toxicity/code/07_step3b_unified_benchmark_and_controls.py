"""Benchmark normal-cell kinase activity predictions against OpenFDA FAERS organ-toxicity reporting odds ratios across FDA-approved kinase inhibitors.

Contrasts left-ventricular cardiomyopathy against hERG-mediated QT prolongation as an ion-channel negative control, computes mean and maximum target scores across cardiac and vascular single-cell lineages, and evaluates AUROC relative to mRNA baselines.
"""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
import os
# Retrospective organ-toxicity evaluation across 83 FDA-approved kinase inhibitors and FAERS pharmacovigilance reports (research use only).
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import os, json, time, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130"
DATA_DIR = OUT_DIR / "data"
TAB_DIR = OUT_DIR / "tables"
UA = "SCP2000-Research-Repro/2.0 (+https://scp2000.cloud)"

df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
drug_list = df_drugs["drug_name"].tolist()
df_faers = pd.read_csv(DATA_DIR / "openfda_faers_83drugs_exact_ror.tsv", sep="\t")

# Quick OpenFDA query for Pure LVEF Cardiomyopathy vs Pure QT Prolongation (ion-channel negative control!)
extra_cache = DATA_DIR / "openfda_lvef_vs_qt.tsv"
if not extra_cache.exists():
    def fda_get(search_expr, count_field=None, limit=1):
        params = {"search": search_expr, "limit": str(limit)}
        if count_field:
            params["count"] = count_field
        url = "https://api.fda.gov/drug/event.json?" + urllib.parse.urlencode(params)
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=20) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return {"meta": {"results": {"total": 0}}, "results": []}
                time.sleep(1.0)
            except Exception:
                time.sleep(1.0)
        return None

    N_GLOBAL = 21054159
    EXTRA_PTS = {
        "LVEF_Cardiomyopathy": ["EJECTION FRACTION DECREASED", "LEFT VENTRICULAR DYSFUNCTION", "CARDIOMYOPATHY", "CARDIOTOXICITY"],
        "QT_Prolongation_hERG": ["ELECTROCARDIOGRAM QT PROLONGED", "TORSADE DE POINTES"],
    }
    tot_map = df_faers.groupby("drug_name")["n_drug_total"].first().to_dict()
    bg_e = {}
    for k, pts in EXTRA_PTS.items():
        q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
        bg_e[k] = fda_get(q_pt)["meta"]["results"]["total"]
    chunks = [drug_list[i:i+21] for i in range(0, len(drug_list), 21)]
    cnt_e = {d: {k: 0 for k in EXTRA_PTS} for d in drug_list}
    for ch in chunks:
        q_d = "(" + " OR ".join([f'patient.drug.openfda.generic_name:"{d.upper()}"' for d in ch]) + ")"
        for k, pts in EXTRA_PTS.items():
            q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
            jx = fda_get(f"{q_d} AND {q_pt}", count_field="patient.drug.openfda.generic_name.exact", limit=500)
            if jx and "results" in jx:
                for it in jx["results"]:
                    term = it["term"].strip().upper()
                    for d in ch:
                        du = d.upper()
                        if term == du or term.startswith(du + " "):
                            cnt_e[d][k] += int(it["count"])
    for d in ["Mobocertinib", "Midostaurin", "Infigratinib", "Copanlisib"]:
        q_m = f'patient.drug.medicinalproduct:"{d.upper()}"'
        for k, pts in EXTRA_PTS.items():
            q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
            jx = fda_get(f"{q_m} AND {q_pt}")
            cnt_e[d][k] = max(cnt_e[d][k], jx["meta"]["results"]["total"] if jx and "meta" in jx else 0)
    erows = []
    for d in drug_list:
        nd = tot_map[d]
        for k in EXTRA_PTS:
            a = min(cnt_e[d][k], nd)
            b = max(nd - a, 0)
            c = max(bg_e[k] - a, 1)
            dd = max(N_GLOBAL - nd - c, 1)
            ror = ((a + 0.5) * (dd + 0.5)) / ((b + 0.5) * (c + 0.5))
            erows.append({"drug_name": d, "toxicity": k, "n_drug_total": nd, "n_drug_tox": a,
                          "prop_pct": round(100.0 * a / max(nd, 1), 4), "ROR": round(ror, 4),
                          "log2_ROR": round(np.log2(ror), 4), "PRR": round((a / max(nd, 1)) / (bg_e[k] / N_GLOBAL), 4)})
    pd.DataFrame(erows).to_csv(extra_cache, sep="\t", index=False)

df_extra = pd.read_csv(extra_cache, sep="\t")
df_faers_all = pd.concat([df_faers, df_extra], ignore_index=True)

# Load both Normal Single-Cell Atlases
z_sc = np.load(DATA_DIR / "sc_ref_5686_normal_matrices.npz", allow_pickle=True)
sc_lins = [str(x) for x in z_sc["lineages"]]
hgnc_422 = [str(x) for x in z_sc["hgnc_422"]]
kdir_names = [str(x) for x in read_archive(z_sc, "kdir_names")]

z_hpa = np.load(DATA_DIR / "hpa155_normal_sc_v2_decoded.npz", allow_pickle=True)
hpa_cts = [str(x) for x in z_hpa["cell_types"]]
hpa_genes = [str(x) for x in z_hpa["gene_names"]]
hpa_g2i = {g: i for i, g in enumerate(hpa_genes)}
X_hpa_log2 = np.log2(np.maximum(z_hpa["X_cpm"], 0.0) + 1.0)
prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")

mRNA_hpa = np.zeros_like(read_archive(z_hpa, "P_pathway"), dtype=np.float64)
SubRNA_hpa = np.zeros_like(read_archive(z_hpa, "P_pathway"), dtype=np.float64)
for ki, k in enumerate(hgnc_422):
    if k in hpa_g2i:
        mRNA_hpa[:, ki] = X_hpa_log2[:, hpa_g2i[k]]
    s_genes = [hpa_g2i[g] for g in set(prior_df[prior_df["kinase_gene"] == k]["substrate_gene"].dropna().astype(str)) if g in hpa_g2i]
    SubRNA_hpa[:, ki] = X_hpa_log2[:, s_genes].mean(axis=1) if s_genes else mRNA_hpa[:, ki]

k_to_idx = {h: i for i, h in enumerate(hgnc_422)}
for i, e in enumerate(kdir_names):
    k_to_idx[e] = i
sc_l2i = {l: i for i, l in enumerate(sc_lins)}
hpa_c2i = {c: i for i, c in enumerate(hpa_cts)}

# Check LVEF_Cardiomyopathy vs QT_Prolongation_hERG on HPA Cardiomyocytes & Vascular Mural
for tox in ["LVEF_Cardiomyopathy", "QT_Prolongation_hERG"]:
    sub_f = df_faers_all[df_faers_all["toxicity"] == tox].set_index("drug_name")
    yb = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in drug_list])
    for cname, clist in [("Cardiomyocyte", ["cardiomyocytes"]), ("Cardio_Vascular", ["cardiomyocytes", "vascular endothelial cells", "pericytes"])]:
        c_ix = [hpa_c2i[c] for c in clist]
        def _safe_agg(mat, t_ix, mode="mean"):
            if not t_ix:
                return np.nan
            v = np.nanmean(mat[c_ix][:, t_ix], axis=0)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                return np.nan
            return float(np.mean(v) if mode == "mean" else np.max(v))
        def _safe_auc(y_arr, s_list):
            s_arr = np.asarray(s_list, dtype=float)
            m = np.isfinite(s_arr) & np.isfinite(y_arr)
            if m.sum() < 4 or len(np.unique(y_arr[m])) < 2:
                return np.nan, int(m.sum())
            return float(roc_auc_score(y_arr[m], s_arr[m])), int(m.sum())
        t_ix_all = [[k_to_idx[t] for t in str(dr["all_targets"]).split(",") if t in k_to_idx] for _, dr in df_drugs.iterrows()]
        s_v2_m = [_safe_agg(read_archive(z_hpa, "P_pathway"), t_ix, "mean") for t_ix in t_ix_all]
        s_v2_x = [_safe_agg(read_archive(z_hpa, "P_pathway"), t_ix, "max") for t_ix in t_ix_all]
        s_mr_m = [_safe_agg(mRNA_hpa, t_ix, "mean") for t_ix in t_ix_all]
        auc_v2m, n_v2m = _safe_auc(yb, s_v2_m)
        auc_v2x, _ = _safe_auc(yb, s_v2_x)
        auc_mrm, _ = _safe_auc(yb, s_mr_m)
        print(f"Check [{tox:22s}<-{cname:16s}] pos={yb.sum():2d}/{len(yb)} (n_valid={n_v2m}) | v2_mean={auc_v2m:.3f} v2_max={auc_v2x:.3f} vs mRNA_mean={auc_mrm:.3f}")
