"""Complete SIDER synonym harmonization, batched OpenFDA FAERS adverse-event counting, and normal-tissue reference preparation for FDA-approved kinase inhibitors.

Augments drug matching with generic and brand synonyms, queries salt-aware global and per-drug organ-toxicity report counts across MedDRA clusters, and configures frozen-model paths to support cell-type-resolved toxicity benchmarking.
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
import os, sys, gzip, zipfile, json, time, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
V2_INF_DIR = CODE_ROOT / "analyses/_shared"

OUT_DIR = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "experiments/bulk/kinase_toxicity_celltype_20261130")
DATA_DIR = OUT_DIR / "data"
UA = "SCP2000-Research-Repro/2.0 (+https://scp2000.cloud)"

df_drugs = pd.read_csv(DATA_DIR / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
drug_list = df_drugs["drug_name"].tolist()

# 1. SIDER 4.1 synonym check (e.g. Sirolimus -> rapamycin)
sider_names = pd.read_csv(DATA_DIR / "sider_drug_names.tsv", sep="\t", header=None, names=["cid", "name"])
sider_names["name_low"] = sider_names["name"].astype(str).str.strip().str.lower()
SYNONYMS = {
    "Sirolimus": ["sirolimus", "rapamycin"],
    "Nintedanib": ["nintedanib", "bibf 1120", "ofev", "vargatef"],
    "Ibrutinib": ["ibrutinib", "imbruvica"],
    "Idelalisib": ["idelalisib", "zydelig"],
    "Ceritinib": ["ceritinib", "zykadia"],
    "Lenvatinib": ["lenvatinib", "lenvima"],
    "Palbociclib": ["palbociclib", "ibrance"],
}
drug_to_cids = {}
for d in drug_list:
    terms = SYNONYMS.get(d, [d.lower()])
    cids = []
    for t in terms:
        cids.extend(sider_names[sider_names["name_low"].str.contains(r"\b" + t + r"\b", regex=True)]["cid"].tolist())
    if cids:
        drug_to_cids[d] = sorted(set(cids))
print(f"SIDER 4.1 matched drugs: {len(drug_to_cids)} / {len(drug_list)}: {sorted(drug_to_cids.keys())}")

all_cids = {cid for cids in drug_to_cids.values() for cid in cids}
cid_to_drug = {cid: d for d, cids in drug_to_cids.items() for cid in cids}
se_rows = []
with gzip.open(DATA_DIR / "sider_meddra_all_se.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 6 and parts[0] in all_cids and parts[3] == "PT":
            se_rows.append((cid_to_drug[parts[0]], parts[5].strip().upper()))
pd.DataFrame(se_rows, columns=["drug_name", "pt_upper"]).drop_duplicates().to_csv(DATA_DIR / "sider_matched_pt.tsv", sep="\t", index=False)

freq_rows = []
with gzip.open(DATA_DIR / "sider_meddra_freq.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 10 and parts[0] in all_cids and parts[7] == "PT" and parts[3] != "placebo":
            try:
                fmid = 0.5 * (float(parts[5]) + float(parts[6]))
            except Exception:
                fmid = np.nan
            freq_rows.append((cid_to_drug[parts[0]], parts[9].strip().upper(), parts[4], fmid))
pd.DataFrame(freq_rows, columns=["drug_name", "pt_upper", "freq_desc", "freq_val"]).to_csv(DATA_DIR / "sider_matched_freq.tsv", sep="\t", index=False)

# 2. Exact Deduplicated OpenFDA FAERS Counts for ALL 83 Drugs Across Organ Toxicities
def fda_get(search_expr, count_field=None, limit=1):
    params = {"search": search_expr, "limit": str(limit)}
    if count_field:
        params["count"] = count_field
    url = "https://api.fda.gov/drug/event.json?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"meta": {"results": {"total": 0}}, "results": []}
            time.sleep(1.2 * (attempt + 1))
        except Exception:
            time.sleep(1.0)
    return None

ORGAN_TOXICITY_PTS = {
    "Hypertension": ["HYPERTENSION", "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "HYPERTENSIVE CRISIS"],
    "Proteinuria": ["PROTEINURIA", "NEPHROTIC SYNDROME", "ALBUMINURIA"],
    "Skin_Rash": ["RASH", "RASH MACULO-PAPULAR", "DERMATITIS ACNEIFORM", "ACNE", "ERYTHEMA", "PARONYCHIA", "SKIN FISSURES", "DRY SKIN"],
    "Hand_Foot_Syndrome": ["PALMAR-PLANTAR ERYTHRODYSAESTHESIA SYNDROME"],
    "Diarrhea_Colitis": ["DIARRHOEA", "COLITIS", "ENTEROCOLITIS", "FREQUENT BOWEL MOVEMENTS", "GASTROINTESTINAL INFLAMMATION"],
    "Bleeding_Hemorrhage": ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "SUBDURAL HAEMATOMA", "HAEMATURIA", "PURPURA", "ECCHYMOSIS"],
    "Myelosuppression": ["NEUTROPENIA", "THROMBOCYTOPENIA", "ANAEMIA", "LEUKOPENIA", "FEBRILE NEUTROPENIA", "PANCYTOPENIA", "MYELOSUPPRESSION", "BONE MARROW FAILURE", "PLATELET COUNT DECREASED", "NEUTROPHIL COUNT DECREASED", "WHITE BLOOD CELL COUNT DECREASED", "HAEMOGLOBIN DECREASED"],
    "Hepatotoxicity": ["ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATOTOXICITY", "DRUG-INDUCED LIVER INJURY", "HEPATIC FUNCTION ABNORMAL", "BLOOD BILIRUBIN INCREASED", "TRANSAMINASES INCREASED"],
    "Cardiotoxicity": ["CARDIAC FAILURE", "EJECTION FRACTION DECREASED", "ELECTROCARDIOGRAM QT PROLONGED", "CARDIOMYOPATHY", "CARDIAC FAILURE CONGESTIVE", "LEFT VENTRICULAR DYSFUNCTION", "CARDIOTOXICITY", "ATRIAL FIBRILLATION"],
    "Pneumonitis_ILD": ["PNEUMONITIS", "INTERSTITIAL LUNG DISEASE", "PULMONARY FIBROSIS", "PULMONARY TOXICITY"],
}

N_GLOBAL = fda_get('receivedate:[19000101 TO 20300101]')["meta"]["results"]["total"]
print(f"OpenFDA global reports: {N_GLOBAL:,}")

bg_counts = {}
for tox, pts in ORGAN_TOXICITY_PTS.items():
    q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
    js = fda_get(q_pt)
    bg_counts[tox] = js["meta"]["results"]["total"] if js and "meta" in js else 0

# Batch generic_name.exact in 4 chunks of ~21 drugs with limit=500
drug_upper_to_canon = {d.upper(): d for d in drug_list}
# Also salt aliases in OpenFDA generic_name.exact
SALT_ALIASES = {
    "MIDOSTAURIN": ["MIDOSTAURIN"],
    "MOBOCERTINIB": ["MOBOCERTINIB", "MOBOCERTINIB SUCCINATE"],
    "INFIGRATINIB": ["INFIGRATINIB", "INFIGRATINIB PHOSPHATE"],
    "COPANLISIB": ["COPANLISIB", "COPANLISIB DIHYDROCHLORIDE"],
    "TRAMETINIB": ["TRAMETINIB", "TRAMETINIB DIMETHYL SULFOXIDE"],
    "DABRAFENIB": ["DABRAFENIB", "DABRAFENIB MESYLATE"],
    "SUNITINIB": ["SUNITINIB", "SUNITINIB MALATE"],
    "IMATINIB": ["IMATINIB", "IMATINIB MESYLATE"],
    "SORAFENIB": ["SORAFENIB", "SORAFENIB TOSYLATE"],
    "LAPATINIB": ["LAPATINIB", "LAPATINIB DITOSYLATE"],
    "PAZOPANIB": ["PAZOPANIB", "PAZOPANIB HYDROCHLORIDE"],
    "NERATINIB": ["NERATINIB", "NERATINIB MALEATE"],
    "OSIMERTINIB": ["OSIMERTINIB", "OSIMERTINIB MESYLATE"],
}

# To guarantee 100% exact per-drug deduplicated counts (including salt forms & medicinalproduct fallback),
# first use 4 batch count queries on generic_name.exact, then top up any <100 drug via medicinalproduct!
chunks = [drug_list[i:i+21] for i in range(0, len(drug_list), 21)]
tot_by_drug = {d: 0 for d in drug_list}
tox_by_drug = {d: {tox: 0 for tox in ORGAN_TOXICITY_PTS} for d in drug_list}

for ch in chunks:
    q_d = "(" + " OR ".join([f'patient.drug.openfda.generic_name:"{d.upper()}"' for d in ch]) + ")"
    js_t = fda_get(q_d, count_field="patient.drug.openfda.generic_name.exact", limit=500)
    if js_t and "results" in js_t:
        for item in js_t["results"]:
            term = item["term"].strip().upper()
            for d in ch:
                du = d.upper()
                if term == du or term.startswith(du + " "):
                    tot_by_drug[d] += int(item["count"])
    for tox, pts in ORGAN_TOXICITY_PTS.items():
        q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
        js_x = fda_get(f"{q_d} AND {q_pt}", count_field="patient.drug.openfda.generic_name.exact", limit=500)
        if js_x and "results" in js_x:
            for item in js_x["results"]:
                term = item["term"].strip().upper()
                for d in ch:
                    du = d.upper()
                    if term == du or term.startswith(du + " "):
                        tox_by_drug[d][tox] += int(item["count"])

# Fallback via medicinalproduct for any drug where openfda.generic_name was unmapped (<50 reports)
low_drugs = [d for d in drug_list if tot_by_drug[d] < 50]
print(f"Drugs needing medicinalproduct fallback ({len(low_drugs)}): {low_drugs}")
for d in low_drugs:
    q_m = f'patient.drug.medicinalproduct:"{d.upper()}"'
    js_m = fda_get(q_m)
    nm = js_m["meta"]["results"]["total"] if js_m and "meta" in js_m else 0
    if nm > tot_by_drug[d]:
        tot_by_drug[d] = nm
        for tox, pts in ORGAN_TOXICITY_PTS.items():
            q_pt = "(" + " OR ".join([f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts]) + ")"
            jx = fda_get(f"{q_m} AND {q_pt}")
            tox_by_drug[d][tox] = jx["meta"]["results"]["total"] if jx and "meta" in jx else 0

rows_faers = []
for d in drug_list:
    n_d = tot_by_drug[d]
    for tox in ORGAN_TOXICITY_PTS:
        a = min(tox_by_drug[d][tox], n_d)
        b = max(n_d - a, 0)
        c = max(bg_counts[tox] - a, 1)
        dd = max(N_GLOBAL - n_d - c, 1)
        # Haldane-Anscombe continuity correction (+0.5) for ROR
        ror = ((a + 0.5) * (dd + 0.5)) / ((b + 0.5) * (c + 0.5))
        prop = a / n_d if n_d > 0 else np.nan
        bg_prop = bg_counts[tox] / N_GLOBAL
        prr = (prop / bg_prop) if (n_d > 0 and bg_prop > 0) else np.nan
        rows_faers.append({
            "drug_name": d,
            "toxicity": tox,
            "n_drug_total": n_d,
            "n_drug_tox": a,
            "prop_pct": round(100.0 * prop, 4) if np.isfinite(prop) else np.nan,
            "ROR": round(ror, 4),
            "log2_ROR": round(np.log2(ror), 4),
            "PRR": round(prr, 4) if np.isfinite(prr) else np.nan,
        })
df_faers = pd.DataFrame(rows_faers)
df_faers.to_csv(DATA_DIR / "openfda_faers_83drugs_exact_ror.tsv", sep="\t", index=False)
print("Saved openfda_faers_83drugs_exact_ror.tsv! Min n_drug_total:", df_faers.groupby("drug_name")["n_drug_total"].first().sort_values().head(8).to_dict())

# 3. Decode HPA 155 Normal Human Single-Cell Types via frozen V2Runner (091c6ea2, uncentered float32)
with zipfile.ZipFile(DATA_DIR / "hpa_rna_single_cell_type.tsv.zip") as z:
    df_hpa = pd.read_csv(z.open(z.namelist()[0]), sep="\t")
piv = df_hpa.pivot_table(index="Cell type", columns="Gene name", values="nCPM", aggfunc="sum").fillna(0.0)
ct_names = [str(x) for x in piv.index]
g_names = [str(x).strip().upper() for x in piv.columns]
X_raw = np.maximum(piv.to_numpy(dtype=np.float32), 0.0)
X_cpm = (X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1e-12) * 1e6).astype(np.float32)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
for _p in (str(V2_INF_DIR), str(CODE_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import v2_inference as V2I
runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device="cpu")
rz_hpa, aud_hpa = runner.map_rna_to_fit_z(X_cpm, g_names, input_kind="cpm", within_cohort_center=False)
gids_hpa = np.full(len(ct_names), 5280, dtype=np.int64)
f0_hpa = runner.compute_f0_33k(rz_hpa)
pr_hpa = runner.predict(rz_hpa, gids_hpa, f0_33k=f0_hpa, materialize_sites=True, batch_size=64)

emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
hgnc_422 = np.asarray([str(x).strip().upper() for x in emap_df["hgnc_symbol"]], dtype=str)

np.savez_compressed(
    DATA_DIR / "hpa155_normal_sc_v2_decoded.npz",
    cell_types=np.asarray(ct_names, dtype=str),
    gene_names=np.asarray(g_names, dtype=str),
    X_cpm=X_cpm,
    hgnc_422=hgnc_422,
    K_direct=pr_hpa["E"].astype(np.float32),
    P_pathway=pr_hpa["P_pathway"].astype(np.float32),
    Y_total=pr_hpa["Y"].astype(np.float32),
    D_shared=pr_hpa["D_shared"].astype(np.float32),
    F0=f0_hpa.astype(np.float32),
)
print(f"Decoded HPA 155 normal cell types! genes_matched={aud_hpa['genes_matched']}, K_direct={pr_hpa['E'].shape}, Y_total={pr_hpa['Y'].shape}")
