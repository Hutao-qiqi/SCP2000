"""Extract labeled adverse drug reactions from SIDER and query OpenFDA FAERS reports for curated FDA-approved kinase inhibitors.

Matches drug names to SIDER preferred-term side effects and non-placebo frequencies, and retrieves per-drug and global background report counts across organ-toxicity MedDRA clusters to build pharmacovigilance benchmarks for tissue-specific kinase toxicity modeling.
"""
import os, gzip, json, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "experiments/bulk/kinase_toxicity_celltype_20261130")
DATA_DIR = os.path.join(OUT_DIR, "data")
UA = "SCP2000-Research-Repro/2.0 (+https://scp2000.cloud)"

df_drugs = pd.read_csv(os.path.join(DATA_DIR, "fda_kinase_inhibitors_raw_check.tsv"), sep="\t")
drug_list = df_drugs["drug_name"].tolist()

# ---------------------------------------------------------
# 1. Parse SIDER 4.1
# ---------------------------------------------------------
sider_names = pd.read_csv(os.path.join(DATA_DIR, "sider_drug_names.tsv"), sep="\t", header=None, names=["cid", "name"])
sider_names["name_low"] = sider_names["name"].astype(str).str.strip().str.lower()

drug_to_cids = {}
for d in drug_list:
    dl = d.lower()
    m = sider_names[sider_names["name_low"] == dl]["cid"].tolist()
    if not m:
        m = sider_names[sider_names["name_low"].str.startswith(dl + " ")]["cid"].tolist()
    if m:
        drug_to_cids[d] = sorted(set(m))

print(f"SIDER 4.1 matched drugs: {len(drug_to_cids)} / {len(drug_list)}: {sorted(drug_to_cids.keys())}")

# Read SIDER meddra_all_se.tsv.gz and meddra_freq.tsv.gz for matched cids
all_cids = {cid for cids in drug_to_cids.values() for cid in cids}
cid_to_drug = {cid: d for d, cids in drug_to_cids.items() for cid in cids}

se_rows = []
with gzip.open(os.path.join(DATA_DIR, "sider_meddra_all_se.tsv.gz"), "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 6 and parts[0] in all_cids:
            # cols: stitch_flat, stitch_stereo, umls_label, meddra_type (LLT/PT), umls_meddra, se_name
            if parts[3] == "PT":
                se_rows.append((cid_to_drug[parts[0]], parts[5].strip().upper()))
df_sider_se = pd.DataFrame(se_rows, columns=["drug_name", "pt_upper"]).drop_duplicates()
print(f"SIDER PT drug-SE pairs: {len(df_sider_se)}")

freq_rows = []
with gzip.open(os.path.join(DATA_DIR, "sider_meddra_freq.tsv.gz"), "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        # cols: stitch_flat, stitch_stereo, umls_label, placebo, freq_desc, freq_lower, freq_upper, meddra_type, umls_meddra, se_name
        if len(parts) >= 10 and parts[0] in all_cids and parts[7] == "PT" and parts[3] != "placebo":
            try:
                fl = float(parts[5])
                fu = float(parts[6])
                fmid = 0.5 * (fl + fu)
            except Exception:
                fmid = np.nan
            freq_rows.append((cid_to_drug[parts[0]], parts[9].strip().upper(), parts[4], fmid))
df_sider_freq = pd.DataFrame(freq_rows, columns=["drug_name", "pt_upper", "freq_desc", "freq_val"])
df_sider_se.to_csv(os.path.join(DATA_DIR, "sider_matched_pt.tsv"), sep="\t", index=False)
df_sider_freq.to_csv(os.path.join(DATA_DIR, "sider_matched_freq.tsv"), sep="\t", index=False)
print(f"SIDER non-placebo frequency rows: {len(df_sider_freq)}")

# ---------------------------------------------------------
# 2. Query OpenFDA FAERS API for ALL 83 Kinase Inhibitors + Global Background
# ---------------------------------------------------------
def fda_get_json(url, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"meta": {"results": {"total": 0}}, "results": []}
            if e.code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if attempt == retries - 1:
                print(f"HTTP err {e.code} on {url}")
                return None
            time.sleep(0.8)
        except Exception as e:
            if attempt == retries - 1:
                print(f"Err {e} on {url}")
                return None
            time.sleep(0.8)
    return None

# Global total FAERS reports & top 1000 background PTs
global_total_js = fda_get_json("https://api.fda.gov/drug/event.json?limit=1")
N_GLOBAL = global_total_js["meta"]["results"]["total"]
print(f"OpenFDA global total reports: {N_GLOBAL:,}")

# Canonical Organ Toxicity MedDRA Preferred Terms (exact standard MedDRA PTs)
ORGAN_TOXICITY_PTS = {
    "Hypertension": ["HYPERTENSION", "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "HYPERTENSIVE CRISIS"],
    "Proteinuria_RenalGlomerular": ["PROTEINURIA", "NEPHROTIC SYNDROME", "ALBUMINURIA"],
    "Skin_Rash": ["RASH", "RASH MACULO-PAPULAR", "DERMATITIS ACNEIFORM", "ACNE", "ERYTHEMA", "PALMAR-PLANTAR ERYTHRODYSAESTHESIA SYNDROME", "PRURITUS", "DRY SKIN"],
    "Hand_Foot_Skin_Reaction": ["PALMAR-PLANTAR ERYTHRODYSAESTHESIA SYNDROME"],
    "Acneiform_Epidermal_Rash": ["DERMATITIS ACNEIFORM", "RASH", "RASH MACULO-PAPULAR", "ACNE", "PARONYCHIA", "SKIN FISSURES", "DRY SKIN"],
    "Diarrhea_Colitis": ["DIARRHOEA", "COLITIS", "ENTEROCOLITIS", "FREQUENT BOWEL MOVEMENTS", "GASTROINTESTINAL INFLAMMATION"],
    "Bleeding_Hemorrhage": ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "SUBDURAL HAEMATOMA", "HAEMATURIA"],
    "Pure_Bleeding_Hemorrhage": ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "SUBDURAL HAEMATOMA", "HAEMATURIA", "PURPURA", "ECCHYMOSIS"],
    "Myelosuppression_Cytopenia": ["NEUTROPENIA", "THROMBOCYTOPENIA", "ANAEMIA", "LEUKOPENIA", "FEBRILE NEUTROPENIA", "PANCYTOPENIA", "MYELOSUPPRESSION", "BONE MARROW FAILURE", "PLATELET COUNT DECREASED", "NEUTROPHIL COUNT DECREASED", "WHITE BLOOD CELL COUNT DECREASED", "HAEMOGLOBIN DECREASED"],
    "Hepatotoxicity": ["ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATOTOXICITY", "DRUG-INDUCED LIVER INJURY", "HEPATIC FUNCTION ABNORMAL", "BLOOD BILIRUBIN INCREASED", "TRANSAMINASES INCREASED", "LIVER DISORDER"],
    "Cardiotoxicity": ["CARDIAC FAILURE", "EJECTION FRACTION DECREASED", "ELECTROCARDIOGRAM QT PROLONGED", "CARDIOMYOPATHY", "CARDIAC FAILURE CONGESTIVE", "LEFT VENTRICULAR DYSFUNCTION", "CARDIOTOXICITY", "ATRIAL FIBRILLATION"],
    "Pneumonitis_ILD": ["PNEUMONITIS", "INTERSTITIAL LUNG DISEASE", "PULMONARY FIBROSIS", "PULMONARY TOXICITY", "ACUTE RESPIRATORY DISTRESS SYNDROME"],
}

# Fetch global background count for each toxicity PT cluster
bg_counts = {}
for tox, pts in ORGAN_TOXICITY_PTS.items():
    q = "+OR+".join([f'patient.reaction.reactionmeddrapt.exact:"{urllib.parse.quote(pt)}"' for pt in pts])
    js = fda_get_json(f"https://api.fda.gov/drug/event.json?search=({q})&limit=1")
    bg_counts[tox] = js["meta"]["results"]["total"] if js and "meta" in js else 0
    print(f"  Global FAERS [{tox:30s}]: {bg_counts[tox]:,}")

# Fetch per-drug total reports and top-1000 reaction PTs from OpenFDA
def fetch_one_drug(drug):
    du = drug.upper()
    # Try generic_name exact first, fallback to medicinalproduct if 0
    q_base = f'patient.drug.openfda.generic_name:"{urllib.parse.quote(du)}"'
    js_tot = fda_get_json(f"https://api.fda.gov/drug/event.json?search={q_base}&limit=1")
    n_tot = js_tot["meta"]["results"]["total"] if js_tot and "meta" in js_tot else 0
    if n_tot < 20:
        q_base = f'patient.drug.medicinalproduct:"{urllib.parse.quote(du)}"'
        js_tot = fda_get_json(f"https://api.fda.gov/drug/event.json?search={q_base}&limit=1")
        n_tot = js_tot["meta"]["results"]["total"] if js_tot and "meta" in js_tot else 0
    if n_tot == 0:
        return drug, 0, {}
    js_cnt = fda_get_json(f"https://api.fda.gov/drug/event.json?search={q_base}&count=patient.reaction.reactionmeddrapt.exact&limit=1000")
    pt_map = {}
    if js_cnt and "results" in js_cnt:
        for item in js_cnt["results"]:
            pt_map[item["term"].strip().upper()] = int(item["count"])
    return drug, n_tot, pt_map

faers_cache_path = os.path.join(DATA_DIR, "openfda_faers_83drugs.json")
if os.path.exists(faers_cache_path):
    faers_data = json.load(open(faers_cache_path))
    print(f"[cached] Loaded OpenFDA FAERS for {len(faers_data['drugs'])} drugs")
else:
    drugs_out = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_one_drug, d): d for d in drug_list}
        for fut in as_completed(futs):
            d, n_tot, pt_map = fut.result()
            drugs_out[d] = {"n_total": n_tot, "pt_counts": pt_map}
    faers_data = {"N_GLOBAL": N_GLOBAL, "bg_counts": bg_counts, "drugs": drugs_out}
    with open(faers_cache_path, "w") as fh:
        json.dump(faers_data, fh)

n_with_faers = sum(1 for d, v in faers_data["drugs"].items() if v["n_total"] >= 30)
print(f"OpenFDA FAERS drugs with >=30 reports: {n_with_faers} / {len(drug_list)}")
for d in drug_list:
    if faers_data["drugs"][d]["n_total"] < 30:
        print(f"  Low FAERS count: {d} -> {faers_data['drugs'][d]['n_total']}")
