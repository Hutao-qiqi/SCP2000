#!/usr/bin/env python3
"""Fetch public human solid-tumor 10x Visium expression and coordinate files from NCBI GEO.

Queries GEO FTP series file lists for selected cancer cohorts, filters HDF5 feature-barcode matrices
and tissue-position or spatial archive files, and downloads them concurrently with caching, retries,
and byte-size checks. Supplies reproducible raw spatial transcriptomics inputs for cross-tumor
phosphosignaling ecotype expansion analyses.
"""
import concurrent.futures as cf
import hashlib
import os
import time
import urllib.request
from pathlib import Path

OUT_ROOT = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "01_data/01_raw/spatial/geo_visium_expansion_20261207")

SERIES = [
    ("GSE203612", "PanCancer_SolidTumors_Barkley2022"),
    ("GSE343118", "Lung_Adenocarcinoma"),
    ("GSE308275", "Ovarian_Carcinoma"),
    ("GSE179572", "Colorectal_Liver_Metastasis"),
    ("GSE327312", "High_Grade_Serous_Ovarian_Carcinoma"),
    ("GSE354769", "Medulloblastoma"),
    ("GSE333985", "Perineural_Invasion_SolidTumor"),
]

opener = urllib.request.build_opener()  # uses env proxy standard HTTP(S)_PROXY


def fetch_filelist(gse: str):
    prefix = gse[:-3] + "nnn"
    fl_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/filelist.txt"
    with opener.open(fl_url, timeout=15) as r:
        lines = [l.strip().split("\t") for l in r.read().decode("utf-8", errors="ignore").splitlines() if l.startswith("File\t")]
    tasks = []
    for parts in lines:
        fn = parts[1]
        sz = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
        fn_l = fn.lower()
        is_h5 = fn_l.endswith(".h5") and ("matrix" in fn_l or "vis" in fn_l or "filtered" in fn_l or gse in ("GSE327312", "GSE354769", "GSE308275", "GSE343118", "GSE179572", "GSE333985"))
        is_pos = ("position" in fn_l and (fn_l.endswith(".csv.gz") or fn_l.endswith(".csv") or fn_l.endswith(".txt.gz"))) or fn_l.endswith("_spatial.tar.gz")
        if is_h5 or is_pos:
            gsm = fn.split("_")[0]
            if not gsm.startswith("GSM"):
                # Series-level supplementary file (e.g. GSE333985)
                url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/{fn}"
            else:
                gsm_pref = gsm[:-3] + "nnn"
                url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm_pref}/{gsm}/suppl/{fn}"
            tasks.append((gse, gsm, fn, sz, url))
    return tasks


def download_one(t):
    gse, gsm, fn, exp_sz, url = t
    dst = OUT_ROOT / gse / fn
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and (exp_sz == 0 or dst.stat().st_size == exp_sz) and dst.stat().st_size > 0:
        return (gse, fn, dst.stat().st_size, "cached")
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with opener.open(req, timeout=45) as r, tmp.open("wb") as out_f:
                while True:
                    blk = r.read(1 << 19)
                    if not blk:
                        break
                    out_f.write(blk)
            got = tmp.stat().st_size
            if exp_sz > 0 and got != exp_sz:
                raise RuntimeError(f"size mismatch {got} != {exp_sz}")
            os.replace(tmp, dst)
            return (gse, fn, got, "ok")
        except Exception as e:
            if attempt == 3:
                return (gse, fn, 0, f"ERR:{e}")
            time.sleep(1.5 * (attempt + 1))


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_tasks = []
    for gse, desc in SERIES:
        ts = fetch_filelist(gse)
        print(f"[{gse}] {desc}: queued {len(ts)} files ({sum(x[3] for x in ts)/1e6:.1f} MB)", flush=True)
        all_tasks.extend(ts)

    print(f"Total files to download: {len(all_tasks)} ({sum(x[3] for x in all_tasks)/1e6:.1f} MB)", flush=True)
    done = 0
    errs = []
    tot_bytes = 0
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(download_one, t) for t in all_tasks]
        for fu in cf.as_completed(futs):
            gse, fn, sz, st = fu.result()
            done += 1
            tot_bytes += sz
            if st.startswith("ERR"):
                errs.append((gse, fn, st))
                print(f"  [FAIL] {gse}/{fn}: {st}", flush=True)
            elif done % 20 == 0 or done == len(all_tasks):
                print(f"  Progress: {done}/{len(all_tasks)} files ({tot_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    print(f"FINISHED in {time.time()-t0:.1f}s: ok={len(all_tasks)-len(errs)}, errs={len(errs)}, total_mb={tot_bytes/1e6:.1f}", flush=True)
    if errs:
        for e in errs[:10]:
            print("  ERR:", e, flush=True)


if __name__ == "__main__":
    main()
