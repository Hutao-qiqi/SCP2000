"""Measured parent protein benchmark on the paired multi-omics cohorts (vm-d, 2026-11-25).

For every paired cohort with measured phosphosites AND a measured global proteome on the same samples, compare
against measured phosphorylation, per site (Pearson across samples, then median over sites) and per kinase (KSEA
scores, Pearson across samples, median over kinases):
  v1.0 full model, F (parent baseline), F+bypass, and the measured parent protein itself.
Then the measured stoichiometry residual R = phospho - parent protein (both per-site centred) is scored against the
RNA-predicted state term (v1.0 - F), v1.0, F, bypass and measured protein, with a control where the parent protein is
shuffled across samples within the slice (R_shuf = phospho - protein[perm], N_PERM permutations).

Site mapping and kinase sets: agy's functions (step3_paired_multiomics_anchor.py: build_site_and_kinase_maps,
map_native_phospho_features, ksea_scores), imported unchanged; data reading and sample pairing are written here.

Sealing (vm-a 20261125-024149 and -024825): samples are dropped by identity BEFORE any measured value is read.
  sealed = donors of axes.json val_ids (793 rows) + the 204 NAT204 cases; whole donors are dropped (tumour and
  normal).  Files on NAT204_DENYLIST are never opened (asserted).  Of the v4split truth files only
  inputs/fit_target.npy, inputs/dev_target.npy and eval/ext_truth.npy are opened, never eval/val_truth.npy.
  Native matrices are read with h5py by allowed row index only.
  Strata: FIT, DEV (axes.json fit_ids / dev_ids), Unseen_External_Study (axes.json ext_ids, or a study absent from
  the v2 split universe), Unseen_NAT_Normal_non204 (normal tissue of non-sealed donors).  Tumour samples of a split
  study that are neither FIT nor DEV are dropped.  Samples whose identity cannot be resolved go to a separate table
  and their measured values are not read.
The existing 03 summary tables are not read.
"""
from __future__ import annotations
import os

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

csv.field_size_limit(1 << 30)
WS = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP2000_DATA_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT")
PC = WS / "01_data/02_processed/bulk/multi_omics/paired_cohorts"
DB = WS / "01_data/03_results/atlas/database/atlas.sqlite"
AXES = WS / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json"
V4 = WS / "experiments/paper_materials_20261116/baselines_v4split"
V4_FILES = {"fit": V4 / "inputs/fit_target.npy", "dev": V4 / "inputs/dev_target.npy", "ext": V4 / "eval/ext_truth.npy"}
MATERIALS = WS / "experiments/bulk/twotower_v3_20261103/A_inputs/materials.tsv"
NAT = WS / "experiments/atlas/v2_nat204_freeze_20261123"
INDEX = WS / "experiments/bulk/atlas_discovery_20261125/01_index_and_overview/ATLAS_INDEX_FULL.tsv"
AGY = WS / "03_code/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py"
SEED = 682
MIN_SAMPLES, MIN_SITE_OBS, N_PERM = 8, 6, 5
STRATA = ("FIT", "DEV", "Unseen_External_Study", "Unseen_NAT_Normal_non204")

# cohort -> (study key for dedup, phospho truth, protein product).  Phospho truth is a native product, or
# "v4:<study>" (v4split fit/dev targets) or "v4ext:<study>" (v4split ext truth).  One entry per study x tissue.
COHORTS = {
    "Paired.uterus_dou2020.tumor": ("uterus_dou2020", "PDC000126", "PDC000125"),
    "Paired.uterus_dou2020.normal": ("uterus_dou2020", "PDC000126", "PDC000125"),
    "Paired.pancreas_cao2021.tumor": ("pancreas_cao2021", "PDC000271", "PDC000270"),
    "Paired.pancreas_cao2021.normal": ("pancreas_cao2021", "PDC000271", "PDC000270"),
    "Paired.throat_huang2021.tumor": ("throat_huang2021", "PDC000222", "PDC000221"),
    "Paired.throat_huang2021.normal": ("throat_huang2021", "PDC000222", "PDC000221"),
    "Paired.kidney_clark2019.tumor": ("kidney_clark2019", "PDC000128", "PDC000127"),
    "Paired.kidney_clark2019.normal": ("kidney_clark2019", "PDC000128", "PDC000127"),
    "Paired.ovary_mcdermott2020.tumor": ("ovary_mcdermott2020", "PDC000119", "PDC000118"),
    "Paired.lung_satpathy2021.tumor": ("lung_satpathy2021", "PDC000232", "PDC000234"),
    "Paired.lung_satpathy2021.normal": ("lung_satpathy2021", "PDC000232", "PDC000234"),
    "Paired.brain_wang2021.tumor": ("brain_wang2021", "PDC000205", "PDC000204"),
    "Paired.lung_gilette2020.tumor": ("lung_gilette2020", "PDC000149", "PDC000153"),
    "Paired.lung_gilette2020.normal": ("lung_gilette2020", "PDC000149", "PDC000153"),
    "Paired.colon_vasaikar2019.tumor": ("colon_vasaikar2019", "PDC000117", "PDC000116"),
    "Paired.breast_krug2020.tumor": ("breast_krug2020", "PDC000121", "PDC000120"),
    "Paired.PDC000554.tumor": ("PDC000554", "PDC000554", "PDC000554"),
    "Paired.PDC000554.unspecified": ("PDC000554", "PDC000554", "PDC000554"),
    "Paired.PDC000742.tumor": ("PDC000742", "PDC000742_tmt_phosphosite_abundance_imputed",
                               "PDC000742_tmt_protein_abundance_imputed"),
    "Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor":
        ("breast_apollo_2025", "breast_apollo_2025_rna_protein_phospho_raw_unimputed",
         "breast_apollo_2025_rna_protein_phospho_raw_unimputed"),
    "Paired.adult_aml_china_2025.tumor": ("adult_aml_china_2025", "adult_aml_china_2025", "adult_aml_china_2025"),
    "Paired.wilms_2025.tumor": ("wilms_2025", "wilms_2025", "wilms_2025"),
    "Paired.wilms_2025.normal": ("wilms_2025", "wilms_2025", "wilms_2025"),
    "Paired.multifocal_hcc_2025.tumor": ("multifocal_hcc_2025", "multifocal_hcc_2025", "multifocal_hcc_2025"),
    "Paired.multifocal_hcc_2025.normal": ("multifocal_hcc_2025", "multifocal_hcc_2025", "multifocal_hcc_2025"),
    "Paired.collecting_duct_2025_iprox_quantitative_reports": (
        "collecting_duct_2025", "collecting_duct_2025_iprox_quantitative_reports",
        "collecting_duct_2025_iprox_quantitative_reports"),
    "Paired.pediatric_brain_pilot.tumor": ("pediatric_brain_pilot", "pediatric_brain_pilot", "pediatric_brain_pilot"),
    "Paired.PDC000464.tumor": ("PDC000464", "v4:PDC000465", "PDC000464"),
    "Paired.PDC000489.tumor": ("PDC000489", "v4:PDC000490", "PDC000489"),
    "Paired.PDC000446.tumor": ("PDC000446", "v4:PDC000448", "PDC000446"),
    "Paired.PDC000439.tumor": ("PDC000439", "v4:PDC000441", "PDC000439"),
    "Paired.PDC000614.unspecified": ("PDC000614", "v4:PDC000615", "PDC000614"),
    "Paired.lung_soltis2022.tumor": ("lung_soltis2022", "v4ext:APOLLO_LUAD", "lung_soltis2022"),
}
CPTAC = re.compile(r"^(C3[LN]-\d{5}|X?\d\d[A-Z]{2}\d{3}|AP-[A-Z0-9]{4})$")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_agy():
    spec = importlib.util.spec_from_file_location("agy_step3", AGY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm_tissue(t: str) -> str:
    t = (t or "").lower()
    if "normal" in t or t in ("healthy", "nat"):
        return "normal"
    if "tumor" in t or "tumour" in t:
        return "tumor"
    return "other"


def canon(x: str) -> str:
    """CPTAC-2 ids appear both as 01BR001 and X01BR001 (R make.names); keep the bare form."""
    return x[1:] if re.match(r"^X\d\d[A-Z]{2}\d{3}$", x) else x


def loose(k: str) -> str:
    """Format-insensitive form of a donor key, used only as a second, conservative sealed check."""
    return re.sub(r"[^A-Z0-9]", "", canon(k.split(":")[-1].upper()))


def donor_key(family: str, donor: str) -> str:
    d = donor.strip().replace(".", "-")
    for p in ("donor:", "historical:"):
        if d.startswith(p):
            d = d[len(p):]
    tail = d.split(":")[-1]
    if CPTAC.match(tail):
        return canon(tail)
    if ":" in d:
        return d
    return f"{family}:{d}"


def read_manifest(product: str):
    rows = {}
    with open(PC / product / "tables/patient_sample_manifest.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = r.get("patient_id") or ""
            fam = pid.split(":")[0] if ":" in pid else product
            donor = r["donor_id"] or ""
            if not donor:
                base = r["sample_id"].split("::")[-1]
                donor = base if CPTAC.match(base) else ""
            rows[r["sample_id"]] = dict(donor=donor_key(fam, donor) if donor else "",
                                        tissue=norm_tissue(r["tissue_type"]), src=r.get("source_sample_id", ""))
    return rows


# ---------------------------------------------------------------- sealed and split identities
def split_identities(log, out):
    ax = json.load(open(AXES))
    mats = {r["material_id"]: r for r in csv.DictReader(open(MATERIALS), delimiter="\t")}
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    reg = {pid: key for pid, key in con.execute("select patient_id, authority_key from omics_patient")}
    uuid2case = {}
    for d in PC.iterdir():
        m = d / "tables/patient_sample_manifest.tsv"
        if not m.exists():
            continue
        with open(m) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                txt = (r.get("biospecimen_metadata", "") or "").replace('""', '"')
                for u, s in re.findall(r'"case_id": "([0-9a-f-]{36})", "case_submitter_id": "([^"]+)"', txt):
                    uuid2case[u] = s
    keys, unresolved, rowkey = {}, Counter(), {}
    for split in ("fit", "dev", "val", "ext"):
        s_out = set()
        for j, mid in enumerate(ax[f"{split}_ids"]):
            m = mats.get(mid)
            study = m["study"] if m else mid.split(":")[0]
            donor = m["donor_id"] if m else ""
            k = None
            if donor.startswith("registry:"):
                a = reg.get(donor.split(":", 1)[1])
                k = donor_key(a.split(":")[0], a) if a else None
            elif donor.startswith("case:PDC:"):
                k = uuid2case.get(donor.split(":")[-1])
            elif donor:
                k = donor_key(study, donor)
            elif split == "ext":
                k = donor_key(study, mid.split(":", 1)[1])
            if k is None:
                unresolved[(split, study)] += 1
            else:
                s_out.add(k)
                rowkey[(split, j)] = (study, k)
        keys[split] = s_out
    nat = {r["case"]: r["study"] for r in csv.DictReader(open(NAT / "NAT204_IDENTITY.tsv"), delimiter="\t")}
    # exclusion list: study + donor key + reason
    excl = sorted({(rowkey[("val", j)][0], rowkey[("val", j)][1], "VAL793") for j in range(len(ax["val_ids"]))
                   if ("val", j) in rowkey} | {(s, c, "NAT204") for c, s in nat.items()})
    p = out / "EXCLUSION_LIST.tsv"
    with open(p, "w") as f:
        f.write("study\tdonor_key\treason\n")
        for row in excl:
            f.write("\t".join(row) + "\n")
    log["exclusion_list"] = str(p)
    log["exclusion_list_sha256"] = sha256(p)
    log["exclusion_rows"] = len(excl)
    log["inputs_sha256"] = {str(x): sha256(x) for x in (AXES, NAT / "NAT204_IDENTITY.tsv", NAT / "NAT204_DENYLIST.tsv",
                                                        MATERIALS, AGY)}
    log["split_donor_keys"] = {k: len(v) for k, v in keys.items()}
    log["split_unresolved_rows"] = {f"{a}:{b}": n for (a, b), n in unresolved.items()}
    log["nat204_cases"] = len(nat)
    log["fit_dev_donors_also_sealed"] = len((keys["fit"] | keys["dev"]) & (keys["val"] | set(nat)))
    bad_val_studies = {b for (a, b), n in unresolved.items() if a == "val"}
    studies = {m["study"] for m in mats.values()}
    return keys, set(nat), studies, bad_val_studies, rowkey


# ---------------------------------------------------------------- matrices
def scale_of(product, modality):
    try:
        return json.load(open(PC / product / "reports/standardization_report.json"))["modalities"][modality]["scale"]
    except Exception:
        return ""


def to_log(v, scale):
    if ("log" not in scale.lower()) and np.nanmax(v) > 100:
        return np.log2(np.where(v > 0, v, np.nan))
    return v


def native_rows(product, modality, rows):
    """Values of the allowed sample rows only (h5py row selection), observed mask applied, in the order given."""
    p = PC / product / "matrices" / f"{product}.native.h5"
    rows = np.asarray(rows)
    uniq = np.unique(rows)
    with h5py.File(p, "r") as f:
        g = f[modality]
        v = g["value"][uniq, :]
        obs = g["observed"][uniq, :]
        tid = [x.decode() for x in g["target_id"][:]]
        fid = [x.decode() for x in g["feature_id"][:]]
    v = np.where(obs, v, np.nan)[np.searchsorted(uniq, rows)]
    return to_log(v, scale_of(product, modality)), tid, fid


def to_axis(values, f2col, n_axis):
    """Average features mapped to the same axis column; returns (samples x cols) and the col list."""
    groups = defaultdict(list)
    for fi, c in f2col.items():
        groups[c].append(fi)
    cols = sorted(groups)
    with np.errstate(all="ignore"):
        mat = np.column_stack([np.nanmean(values[:, groups[c]], 1) if len(groups[c]) > 1 else values[:, groups[c][0]]
                               for c in cols]) if cols else np.zeros((values.shape[0], 0))
    return mat, cols


# ---------------------------------------------------------------- statistics
def colcorr(a, b, min_obs=MIN_SITE_OBS):
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(0)
    with np.errstate(all="ignore"):
        a0, b0 = np.where(m, a, 0.0), np.where(m, b, 0.0)
        ma, mb = a0.sum(0) / n, b0.sum(0) / n
        da, db = np.where(m, a0 - ma, 0), np.where(m, b0 - mb, 0)
        vx, vy = (da ** 2).sum(0), (db ** 2).sum(0)
        r = (da * db).sum(0) / np.sqrt(vx * vy)
    r[(n < min_obs) | ~np.isfinite(r) | (vx < 1e-12) | (vy < 1e-12)] = np.nan
    return r


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def centre(x):
    with np.errstate(all="ignore"):
        return x - np.nanmean(x, 0)


def kin_r(agy, pred, truth, edges):
    """Median over kinases of Pearson(KSEA(pred), KSEA(truth)) across samples; both site-centred first."""
    kp, kt = agy.ksea_scores(centre(pred), edges), agy.ksea_scores(centre(truth), edges)
    common = sorted(set(kp) & set(kt))
    if not common:
        return float("nan"), 0
    A = np.column_stack([kp[k] for k in common])
    B = np.column_stack([kt[k] for k in common])
    r = colcorr(A, B)
    return med(r), int(np.isfinite(r).sum())


def evaluate(agy, P, PR, preds, cols, kin_edges, rng):
    """P, PR: samples x sites (measured phospho, measured parent protein); preds: name -> samples x sites."""
    m = np.isfinite(P) & np.isfinite(PR)
    for v in preds.values():
        m &= np.isfinite(v)
    keep = m.sum(0) >= MIN_SITE_OBS
    m = m[:, keep]
    Pm = np.where(m, P[:, keep], np.nan)
    PRm = np.where(m, PR[:, keep], np.nan)
    pv = {k: np.where(m, v[:, keep], np.nan) for k, v in preds.items()}
    kcols = np.asarray(cols)[keep]
    local = {c: j for j, c in enumerate(kcols)}
    edges = {k: np.array([local[c] for c in v if c in local], dtype=np.int32) for k, v in kin_edges.items()}
    edges = {k: v for k, v in edges.items() if len(v) >= 10}
    out = dict(n_sites=int(keep.sum()), n_kinases_ge10_substrates=len(edges))
    cands = dict(v1_0=pv["v1_0"], F=pv["F"], F_plus_bypass=pv["F"] + pv["bypass"], measured_protein=PRm)
    for k, v in cands.items():
        out[f"site_r_{k}"] = med(colcorr(v, Pm))
    for k, v in cands.items():
        out[f"kin_r_{k}"], out["n_kinases_scored"] = kin_r(agy, v, Pm, edges)
    cP, cPR = centre(Pm), centre(PRm)
    R = cP - cPR
    perms = [rng.permutation(Pm.shape[0]) for _ in range(N_PERM)]
    Rs = [cP - cPR[p] for p in perms]
    rpred = dict(state=pv["v1_0"] - pv["F"], v1_0=pv["v1_0"], F=pv["F"], bypass=pv["bypass"], measured_protein=PRm)
    for k, v in rpred.items():
        sh = lambda p: v[p] if k == "measured_protein" else v
        out[f"resid_site_r_{k}"] = med(colcorr(v, R))
        out[f"resid_shuf_site_r_{k}"] = float(np.nanmean([med(colcorr(sh(p), r)) for p, r in zip(perms, Rs)]))
        out[f"resid_kin_r_{k}"] = kin_r(agy, v, R, edges)[0]
        out[f"resid_shuf_kin_r_{k}"] = float(np.nanmean([kin_r(agy, sh(p), r, edges)[0] for p, r in zip(perms, Rs)]))
    return out


# ---------------------------------------------------------------- main
def resolve_pred(sids, alias, sub):
    resolved, unresolved = [], []
    for i, s in enumerate(sids):
        pref, base = s.split("::", 1) if "::" in s else ("", s)
        r = alias.get(s) or alias.get(base)
        tpref = {"healthy": "normal", "tumor": "tumor"}.get(pref)
        if r is None or not r.get("donor"):
            b = base.replace(".", "-")
            mm = re.match(r"^(C3[LN]-\d{5})", b)
            d = mm.group(1) if mm else (canon(b) if CPTAC.match(b) else None)
            r = dict(donor=d, tissue=tpref or norm_tissue(sub)) if d else None
        if r is None:
            unresolved.append((i, s))
            continue
        resolved.append((i, r["donor"], tpref or r["tissue"]))
    return resolved, unresolved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = {}
    deny = {r["path"] for r in csv.DictReader(open(NAT / "NAT204_DENYLIST.tsv"), delimiter="\t")}
    keys, nat, split_studies, bad_val_studies, rowkey = split_identities(log, a.out)
    sealed = keys["val"] | nat
    sealed_loose = {loose(k) for k in sealed}
    log["bad_val_studies"] = sorted(bad_val_studies)
    print(json.dumps(log), flush=True)
    agy = load_agy()
    maps = agy.build_site_and_kinase_maps()
    n_axis = len(maps["site_keys"])
    acc2gene = maps["acc2gene"]
    axis_gene = np.array([str(x) for x in maps["axes"]["parent_symbol"]], dtype=object)
    gene_of_col = {}
    for c, gname in zip(maps["axes"]["cols"], axis_gene):
        gene_of_col[int(c)] = gname
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    osi_map = defaultdict(list)
    for mid, fi, acc, res, pos in con.execute(
            "select matrix_id, feature_index, canonical_accession, residue, canonical_position from omics_site_identity "
            "where canonical_accession is not null and residue is not null and canonical_position is not null"):
        osi_map[mid].append((int(fi), f"{acc}:{res}{int(pos)}"))
    phos_mid = {pid: mid for mid, pid in con.execute(
        "select matrix_id, product_id from omics_matrix where assay_type='ms_phosphoproteome'")}
    idx = {r["cohort_id"]: r for r in csv.DictReader(open(INDEX), delimiter="\t")}
    ax = maps["axes"]
    v4cols = np.asarray(ax["cols"], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    counts, results, unmatched = [], [], []
    for cid, (study, phos, prot) in COHORTS.items():
        if a.only and cid not in a.only:
            continue
        h5 = idx[cid]["h5_path"]
        sub = cid.split(".")[-1] if cid.count(".") >= 2 else ""
        v4 = phos.split(":")[0] if phos.startswith("v4") else ""
        pst = phos.split(":", 1)[1] if v4 else phos
        protman = read_manifest(prot)
        phosman = None if v4 else read_manifest(phos)
        paths = [h5, str(PC / prot / "matrices" / f"{prot}.native.h5")] + \
                ([] if v4 else [str(PC / phos / "matrices" / f"{phos}.native.h5")])
        assert not (set(paths) & deny), paths
        with h5py.File(h5, "r") as f:
            sids = [x.decode() for x in f["sample_ids"][:]]
        alias = {}
        for man in [protman] + ([phosman] if phosman else []):
            for s, r in man.items():
                alias.setdefault(s, r)
                if r["src"]:
                    alias.setdefault(r["src"], r)
        resolved, unres = resolve_pred(sids, alias, sub)
        for i, s in unres:
            unmatched.append(dict(cohort_id=cid, sample_id=s, reason="prediction sample id not resolvable to a donor"))
        c = Counter(n_pred=len(sids), n_identity_resolved=len(resolved), unresolved_identity=len(unres))
        in_split = bool({study, pst, prot} & split_studies) and v4 != "v4ext"
        if {study, pst, prot} & bad_val_studies:
            c["study_dropped_unresolvable_val"] = len(resolved)
            counts.append(dict(cohort_id=cid, study=study, **c))
            continue
        kept = []
        for i, d, t in resolved:
            if d in sealed:
                c["dropped_sealed_val_or_nat204"] += 1
                continue
            if loose(d) in sealed_loose:
                c["dropped_sealed_loose_match"] += 1
                continue
            if t == "normal":
                st = "Unseen_NAT_Normal_non204"
            elif d in keys["fit"]:
                st = "FIT"
            elif d in keys["dev"]:
                st = "DEV"
            elif d in keys["ext"] or not in_split:
                st = "Unseen_External_Study"
            else:
                c["dropped_split_study_not_fit_dev"] += 1
                continue
            kept.append((i, d, "normal" if t == "normal" else "tumor", st))
        # truth rows by identity only
        if v4:
            rowmap = {}
            for split in (("ext",) if v4 == "v4ext" else ("fit", "dev")):
                for j in range(len(ax[f"{split}_ids"])):
                    s_k = rowkey.get((split, j))
                    if s_k and s_k[0] == pst:
                        rowmap.setdefault(s_k[1], (split, j))
        else:
            rowmap = defaultdict(list)
            with h5py.File(PC / phos / "matrices" / f"{phos}.native.h5", "r") as f:
                ps = [x.decode() for x in f["sample_id"][:]]
            for j, s in enumerate(ps):
                r = phosman.get(s)
                if r and r["donor"]:
                    rowmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
        with h5py.File(PC / prot / "matrices" / f"{prot}.native.h5", "r") as f:
            qs = [x.decode() for x in f["sample_id"][:]]
        protmap = defaultdict(list)
        for j, s in enumerate(qs):
            r = protman.get(s)
            if r and r["donor"]:
                protmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
        trip, seen = [], set()
        want = {"FIT": "fit", "DEV": "dev", "Unseen_External_Study": "ext"}
        for i, d, t, st in kept:
            pr = protmap.get((d, t))
            ph = (rowmap.get(d) if t == "tumor" else None) if v4 else rowmap.get((d, t))
            if not pr or not ph or (v4 and ph[0] != want.get(st)):
                c["no_matched_truth_row"] += 1
                unmatched.append(dict(cohort_id=cid, sample_id=sids[i], donor_key=d, stratum=st,
                                      reason="no measured phospho+protein row of the same donor and tissue"))
                continue
            if (d, st) in seen:
                c["duplicate_donor_dropped"] += 1
                continue
            seen.add((d, st))
            trip.append((i, d, st, ph, pr))
        for st in STRATA:
            c[f"n_{st}"] = sum(1 for x in trip if x[2] == st)
        counts.append(dict(cohort_id=cid, study=study, **c))
        print(cid, dict(c), flush=True)
        if not any(c[f"n_{st}"] >= MIN_SAMPLES for st in STRATA):
            continue
        # measured values, allowed rows only
        PRv, ptid, _ = native_rows(prot, "protein", [x[4][0] for x in trip])
        if not np.isfinite(PRv).any():
            counts[-1]["skipped"] = "standardised protein value layer is empty (source scale unresolved)"
            print("  skipped: empty protein value layer", flush=True)
            continue
        prot_by_gene = defaultdict(list)
        for j, gname in enumerate(ptid):
            if gname:
                prot_by_gene[gname].append(j)
        if v4:
            Pv = np.full((len(trip), len(v4cols)), np.nan)
            for split in ("fit", "dev", "ext"):
                sel = [(k, x[3][1]) for k, x in enumerate(trip) if x[3][0] == split]
                if sel:
                    arr = np.load(V4_FILES[split], mmap_mode="r")
                    for k, j in sel:
                        Pv[k] = arr[j]
            order = np.argsort(v4cols)
            Pv, cols = Pv[:, order], [int(x) for x in v4cols[order]]
        else:
            flat = sorted({j for x in trip for j in x[3]})
            V, tid, fid = native_rows(phos, "phosphosite", flat)
            pos = {j: n for n, j in enumerate(flat)}
            with np.errstate(all="ignore"):
                V = np.vstack([np.nanmean(V[[pos[j] for j in x[3]]], 0) for x in trip])
            f2col = agy.map_native_phospho_features(phos_mid.get(phos, ""), fid, tid, osi_map,
                                                   maps["key_to_col"], maps["gene_site_to_col"])
            Pv, cols = to_axis(V, f2col, n_axis)
        with h5py.File(h5, "r") as f:
            pk = {x.decode(): n for n, x in enumerate(f["site_keys"][:])}
            prow = np.asarray([x[0] for x in trip])
            u = np.unique(prow)
            back = np.searchsorted(u, prow)
            pred = {k: f[k][u, :][back] for k in ("v1_0", "F", "bypass")}
        sel, genes = [], []
        for n, ccol in enumerate(cols):
            sk = maps["site_keys"][ccol]
            gname = gene_of_col.get(ccol) or acc2gene.get(sk.split(":")[0], "")
            if sk in pk and gname in prot_by_gene:
                sel.append((n, pk[sk], ccol))
                genes.append(gname)
        if len(sel) < 100:
            counts[-1]["skipped"] = f"only {len(sel)} phosphosites map to the site axis with a measured parent protein"
            print("  skipped:", counts[-1]["skipped"], flush=True)
            continue
        P = Pv[:, [s[0] for s in sel]]
        with np.errstate(all="ignore"):
            PRsite = np.column_stack([np.nanmean(PRv[:, prot_by_gene[gname]], 1) for gname in genes])
        preds = {k: v[:, [s[1] for s in sel]].astype(float) for k, v in pred.items()}
        acols = [s[2] for s in sel]
        for st in STRATA:
            rr = [k for k, x in enumerate(trip) if x[2] == st]
            if len(rr) < MIN_SAMPLES:
                continue
            res = evaluate(agy, P[rr], PRsite[rr], {k: v[rr] for k, v in preds.items()}, acols, maps["kin_edges"], rng)
            results.append(dict(cohort_id=cid, study=study, stratum=st, n_samples=len(rr),
                                phospho_truth=phos, protein_truth=prot, **res))
            print("  ", st, len(rr), {k: round(v, 3) for k, v in res.items() if isinstance(v, float)}, flush=True)
    write_tsv(a.out / "per_slice.tsv", results)
    write_tsv(a.out / "sample_counts.tsv", counts)
    write_tsv(a.out / "unmatched_samples.tsv", unmatched)
    (a.out / "run_log.json").write_text(json.dumps(log, indent=1))


def write_tsv(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(p, "w") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
