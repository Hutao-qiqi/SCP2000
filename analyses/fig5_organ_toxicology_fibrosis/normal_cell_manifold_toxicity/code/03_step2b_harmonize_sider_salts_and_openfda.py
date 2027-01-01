"""Harmonize SIDER drug-name matching across salt forms using word-boundary regular expressions and verify batched OpenFDA generic-name queries.

Rebuilds SIDER preferred-term side-effect and frequency tables with expanded drug-salt coverage and tests deduplicated batch counting against the OpenFDA event endpoint to improve pharmacovigilance recall for kinase inhibitor toxicity evaluation.
"""
import os, gzip, json, time, urllib.request, urllib.parse
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "experiments/bulk/kinase_toxicity_celltype_20261130")
DATA_DIR = os.path.join(OUT_DIR, "data")
UA = "SCP2000-Research-Repro/2.0 (+https://scp2000.cloud)"

df_drugs = pd.read_csv(os.path.join(DATA_DIR, "fda_kinase_inhibitors_raw_check.tsv"), sep="\t")
drug_list = df_drugs["drug_name"].tolist()

# 1. Check SIDER drug names including salt forms / synonyms
sider_names = pd.read_csv(os.path.join(DATA_DIR, "sider_drug_names.tsv"), sep="\t", header=None, names=["cid", "name"])
sider_names["name_low"] = sider_names["name"].astype(str).str.strip().str.lower()

drug_to_cids = {}
for d in drug_list:
    dl = d.lower()
    m = sider_names[sider_names["name_low"].str.contains(r"\b" + dl + r"\b", regex=True)]["cid"].tolist()
    if m:
        drug_to_cids[d] = sorted(set(m))

print(f"SIDER 4.1 matched drugs (with salt regex): {len(drug_to_cids)} / {len(drug_list)}: {sorted(drug_to_cids.keys())}")
all_cids = {cid for cids in drug_to_cids.values() for cid in cids}
cid_to_drug = {cid: d for d, cids in drug_to_cids.items() for cid in cids}

se_rows = []
with gzip.open(os.path.join(DATA_DIR, "sider_meddra_all_se.tsv.gz"), "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 6 and parts[0] in all_cids and parts[3] == "PT":
            se_rows.append((cid_to_drug[parts[0]], parts[5].strip().upper()))
df_sider_se = pd.DataFrame(se_rows, columns=["drug_name", "pt_upper"]).drop_duplicates()

freq_rows = []
with gzip.open(os.path.join(DATA_DIR, "sider_meddra_freq.tsv.gz"), "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 10 and parts[0] in all_cids and parts[7] == "PT" and parts[3] != "placebo":
            try:
                fmid = 0.5 * (float(parts[5]) + float(parts[6]))
            except Exception:
                fmid = np.nan
            freq_rows.append((cid_to_drug[parts[0]], parts[9].strip().upper(), parts[4], fmid))
df_sider_freq = pd.DataFrame(freq_rows, columns=["drug_name", "pt_upper", "freq_desc", "freq_val"])
df_sider_se.to_csv(os.path.join(DATA_DIR, "sider_matched_pt.tsv"), sep="\t", index=False)
df_sider_freq.to_csv(os.path.join(DATA_DIR, "sider_matched_freq.tsv"), sep="\t", index=False)

# 2. Test why OpenFDA count failed earlier & run batch exact deduplicated OpenFDA counts!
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
            if e.code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            body = e.read().decode("utf-8", errors="replace")[:200]
            print(f"HTTP {e.code} on {url[:120]}: {body}")
            time.sleep(1.0)
        except Exception as e:
            print(f"Err {e}")
            time.sleep(1.0)
    return None

# Quick test on batch generic_name.exact count!
test_batch = drug_list[:20]
q_drugs = "(" + " OR ".join([f'patient.drug.openfda.generic_name.exact:"{d.upper()}"' for d in test_batch]) + ")"
res_tot = fda_get(q_drugs, count_field="patient.drug.openfda.generic_name.exact", limit=100)
print("Batch generic_name.exact test results count:", len(res_tot.get("results", [])) if res_tot else None)
if res_tot and "results" in res_tot:
    print("Top 5 batch counts:", res_tot["results"][:5])
