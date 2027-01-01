"""Executes each weight-mechanism analysis script in an isolated subprocess, collects unrounded cross-seed reproducibility correlations, held-out validation statistics, and enrichment metrics into a JSON payload, and atomically writes the master summary table. Isolating execution prevents cross-script state leakage and ensures reproducible aggregation of mechanistic evidence across protein complex buffering, attention, trans-regulation, and lineage conditioning."""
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
"""Run each original analysis in an isolated process and retain its unrounded statistics."""
import csv
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = _scp2000_raw_cohorts_root()
OUT = ROOT / "experiments/bulk/v2_weight_biology_discovery_20261201"
NAME = "MASTER_WEIGHT_MECHANISM_AND_DISCOVERY_SUMMARY.tsv"
COLUMNS = "pillar_id weight_module cross_seed_reproducibility validation_dataset key_effect_size p_value biological_mechanism".split()
STEPS = ("01", "02", "03", "04", "05", "05b", "06")


def metrics(step, x):
    import numpy as np
    from scipy.stats import pearsonr

    def corr(a):
        return [float(pearsonr(a[i], a[j])[0]) for i, j in [(0, 1), (0, 2), (1, 2)]]

    if step == "01":
        return dict(corum=corr(x["w_cor_s"][:, x["active_cor"]]))
    if step == "02":
        m = x["ms_mask"]
        fold = x["fold_attn"]
        contact = x["clean_dir"] & (x["seq_d"] >= 50) & (x["dir_3d"] < 6)
        def directional(mask):
            return [float(v) for v in fold[:, x["clean_dir"] & mask].mean(axis=1)]
        return dict(norm=float(x["i_norm_mean"][m].mean()/x["c_norm_mean"][m].mean()),
                    cosine=corr(x["seed_intra_cos"]), contact=float(fold[:, contact].mean()),
                    sty=directional(x["is_st_to_y"]), yst=directional(x["is_y_to_st_dir"]))
    if step == "03":
        df = x["df_enz"]
        return dict(trans=corr(x["seed_gene_trans_rms"]), enzymes=len(df),
                    rank=float(df["own_mrna_abs_rank_of_19938"].median()),
                    ratio=float(df["trans_over_own_ratio"].median()))
    if step == "04":
        null = x["null_gran_r"]
        if not np.isfinite(null).all():
            raise ValueError("Incomplete granule null")
        result = {k: float(x[k]) for k in ("r_wc_val", "p_wc_val", "obs_mean_gran_r",
                  "r_ic_ms", "p_ic_ms", "r_pp2a", "p_pp2a", "p_foxo_bal")}
        return dict(result, subunits=len(x["holo_slopes"]), granules=len(x["gran_rows"]),
                    exceed=int((null >= x["obs_mean_gran_r"]).sum()), draws=len(null),
                    pairs=len(x["p4_df"]), antag=int(x["neg_in_antag"])/len(x["antag_pred"]),
                    coop=int(x["neg_in_coop"])/len(x["coop_pred"]))
    if step == "05":
        return dict(delta=corr(x["dl_norms"]))
    if step == "05b":
        tf = x["is_tf_chrom"]
        return dict(film=corr(x["rel_film_s"]), top=float(tf[x["top1_mask"]].mean()),
                    base=float(tf.mean()), odds=float(x["or_1"]), fisher=float(x["p_1"]))
    if step == "06":
        return dict(dual=len(x["dual_genes"]), ny=float(np.mean(x["n_y_list"])),
                    nst=float(np.mean(x["n_st_list"])), close=float(x["c8"]["val793_ms_stoich_r"].mean()),
                    other=float(x["cfar"]["val793_ms_stoich_r"].mean()), p8=float(x["p_c8"]))
    raise ValueError(step)


def rows(m):
    def fmt(key):
        return " / ".join(f"{v:.3f}" for v in m[key])
    return [
        ("Pillar_1A_CORUM_Stoichiometry", "prot_post_head.w_corum", fmt("corum"),
         f"VAL 793, {m['subunits']} subunits", f"Spearman rho={m['r_wc_val']:+.4f}",
         f"{m['p_wc_val']:.2e}", "CORUM weight versus orphan minus holocomplex slope"),
        ("Pillar_1B_Neutrophil_Granule_TransProteostasis", "CXCR1/FCGR3B/CXCR2", "RNA control",
         f"VAL 793, {m['granules']} granule proteins", f"Mean residual r={m['obs_mean_gran_r']:+.4f}",
         f"{m['exceed']}/{m['draws']} null scores >= observed", "Neutrophil RNA signature versus protein residuals"),
        ("Pillar_2A_LongRange_3D_Attention", "site_tower.attention", "3 aligned seeds",
         "VAL 793, sequence distance >=25 aa", f"Attention at >=50 aa and <6 A: {m['contact']:.3f}x uniform. MS mean r at <8 A {m['close']:+.4f} vs unrecorded distance {m['other']:+.4f}",
         f"{m['p8']:.2e} (MS MWU)", "Intramolecular contacts and measured stoichiometry"),
        ("Pillar_2B_Directional_pSTY_Attention", "site_tower.attention H0-H3", "3 aligned seeds",
         f"VAL 793, {m['dual']} dual-modified proteins", f"Fold vs uniform ST->Y {fmt('sty')}, Y->ST {fmt('yst')}. Mean counts ST {m['nst']:.2f}, Y {m['ny']:.2f}",
         "Descriptive", "Attention by query and key residue"),
        ("Pillar_3_IntraProtein_Antagonistic_Switches", f"site_tower.intra_head ({m['norm']:.2f}x common norm)", fmt("cosine"),
         f"VAL 793, {m['pairs']} pairs", f"Pearson r={m['r_ic_ms']:+.4f}. Negative MS fraction at cosine <-0.5 vs >0.5: {m['antag']:.1%} vs {m['coop']:.1%}",
         f"{m['p_ic_ms']:.2e}", "Intraprotein cosine versus stoichiometry correlation"),
        ("Pillar_4_TransFootprint_and_PP2A_Dominance", "sample_encoder.pathway339", fmt("trans"),
         f"{m['enzymes']} enzymes and VAL 793", f"Median own rank {m['rank']:g}, median top trans/own {m['ratio']:.2f}x. PP2A suppression score r={m['r_pp2a']:+.4f}",
         f"{m['p_pp2a']:.2e} (PP2A Pearson), FOXO P={m['p_foxo_bal']:.2e}", "Trans drivers and Ser/Thr stoichiometry"),
        ("Pillar_5_Lineage_FiLM_Chromatin_Rewiring", "lineage_encoder FiLM", fmt("film"),
         "TF/chromatin annotation", f"Top 1% {m['top']:.1%} vs all {m['base']:.1%}, OR={m['odds']:.2f}. Delta norm r {fmt('delta')}",
         f"{m['fisher']:.2e} (Fisher)", "TF/chromatin enrichment by relative FiLM score")
    ]


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} [STEP DEST] (uses SCP2000_RAW_COHORTS_ROOT)")
        return
    if len(sys.argv) == 3:
        step, dest = sys.argv[1:]
        if step not in STEPS:
            raise ValueError(step)
        script, = HERE.glob(step + "_*.py")
        data = metrics(step, runpy.run_path(str(script), run_name="__main__"))
        Path(dest).write_text(json.dumps(data, allow_nan=False))
        return
    if len(sys.argv) != 1:
        raise SystemExit("Unexpected arguments")
    data = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for step in STEPS:
            dest = Path(tmp) / step
            subprocess.run([sys.executable, __file__, step, str(dest)], check=True)
            data.update(json.loads(dest.read_text()))
        target = Path(tmp) / NAME
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows(data))
        os.replace(target, OUT / NAME)


if __name__ == "__main__":
    main()
