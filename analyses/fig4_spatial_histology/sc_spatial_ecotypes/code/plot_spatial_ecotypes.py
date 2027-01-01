"""Plot a three-panel overview summarizing single-cell lineage contrasts, spatial ecotypes, and patient survival.

Reads summary TSV tables to compare predicted phosphosignaling against matched kinase mRNA using
single-cell AUROC, cross-cohort spatial ecotype Cohen's d separation and silhouette scores, and
mRNA-adjusted overall-survival hazard ratios. Exports synchronized PDF and PNG overview figures.
"""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = "FIG4_COHESION_SC_SPATIAL_PHOSPHO_ECOTYPES"


def plot(output):
    def read(pattern):
        hits = sorted((output / "tables").glob(pattern + "*.tsv"))
        if not hits:
            import os as _os_r
            for fb_d in [Path(__file__).resolve().parents[1] / "expected" / "tables", Path(_os_r.environ.get("REPRO_DATA_DIR", "")), Path(_os_r.environ.get("REPRO_DATA_DIR", "")).parent / "expected/tables"]:
                if fb_d.is_dir():
                    hits = sorted(fb_d.glob(pattern + "*.tsv"))
                    if hits:
                        break
        if not hits:
            raise FileNotFoundError(f"Missing table matching {pattern}*.tsv in {output / 'tables'}")
        return pd.read_csv(hits[0], sep="\t")

    sc = read("TABLE1_SC14936_")
    spatial = read("TABLE2_ATLAS_").sort_values("ecotype")
    sens = read("TABLE2B_SPATIAL_")
    overall, = sens.loc[sens.subset.str.startswith("All_")].to_dict("records")
    n, cohorts = int(overall["n_spatial_niches"]), int(overall["n_cohorts"])
    clinical = read("TABLE3_TCGA")
    os = clinical.loc[clinical.endpoint == "OS"].set_index("ecotype", verify_integrity=True)
    if len(sc) != 4 or len(spatial) != 4 or not spatial.ecotype.is_unique or set(os.index) != set(spatial.ecotype):
        raise ValueError("Incomplete or mismatched contrasts or ecotypes")
    os = os.loc[spatial.ecotype]
    patients, = os.n_patients.unique()
    if n != spatial.n_spatial_niches.sum() or not spatial.n_cohorts_present.between(1, cohorts).all():
        raise ValueError("Spatial cohort totals disagree")
    a = sc[["phospho_AUROC", "mRNA_AUROC"]].to_numpy(float)
    b = spatial[["phospho_separation_d", "mRNA_separation_d"]].to_numpy(float)
    c = os[["phospho_HR_adj_mRNA", "phospho_p_adj_mRNA"]].to_numpy(float)
    if not all(np.isfinite(x).all() for x in (a, b, c)) or np.any((a < 0) | (a > 1)) or np.any(c[:, 0] <= 0) or np.any((c[:, 1] < 0) | (c[:, 1] > 1)):
        raise ValueError("Invalid model metrics")
    labels = sc.functional_state_contrast.str.split(" (", regex=False).str[0]
    x = np.arange(4)
    teal, gray, ink = "#007976", "#9ca9bb", "#1a3146"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "text.color": ink, "axes.labelcolor": ink,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(17.6, 5.2), layout="constrained")
    fig.get_layout_engine().set(wspace=.065, h_pad=.16, w_pad=.18)
    left.set_title("A    Single-cell states\nLineage contrasts", loc="left", pad=18)
    left.axvline(.5, color="#c3cbd5", ls="--", lw=1)
    left.hlines(x, a[:, 0], a[:, 1], color=gray, lw=2)
    left.scatter(a[:, 0], x, color=teal, label="Predicted phospho", zorder=3)
    left.scatter(a[:, 1], x, color=gray, marker="s", label="Kinase mRNA", zorder=3)
    left.set(yticks=x, yticklabels=labels, xlabel="AUROC", xlim=(max(0, min(.4, a.min()-.04)), 1.02), ylim=(-.95,3.4))
    left.legend(loc="lower center", frameon=False, ncol=2, fontsize=8)
    mid.set_title(f"B    Spatial ecotypes\n{n:,} niches across {cohorts:,} cohorts", loc="left", pad=18)
    for j, (label, color, col) in enumerate([("Phospho", teal, "phospho_silhouette_4eco"), ("mRNA", gray, "mRNA_silhouette_4eco")]):
        sil, = spatial[col].unique()
        if not np.isfinite(sil):
            raise ValueError(col)
        bars = mid.bar(x + (j-.5)*.38, b[:, j], .37, color=color, label=f"{label} (silhouette {sil:.3f})")
        mid.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    mid.axhline(0, color=ink, lw=.6)
    mid.set(xticks=x, xticklabels=[f"{eco.split('_')[0]}\n{k}/{cohorts}" for eco,k in zip(spatial.ecotype, spatial.n_cohorts_present)],
            ylabel="Separation (Cohen’s d)", xlabel="Ecotype and cohort recurrence",
            ylim=(min(0,b.min()*1.25),max(.1,b.max()*1.36)))
    mid.legend(frameon=False, loc="upper left", fontsize=9)
    right.set_title(f"C    TCGA overall survival\n{patients:,} patients", loc="left", pad=18)
    right.axvline(1, color=gray, ls="--")
    right.hlines(x, 1, c[:, 0], color=teal, lw=2)
    right.scatter(c[:, 0], x, color=teal, zorder=3)
    span = max(.1, np.ptp(np.r_[1, c[:,0]]))
    for i, (hr, p) in enumerate(c):
        right.annotate(f"{hr:.2f}\nP = {p:.2g}", (hr,i), xytext=(8,0), textcoords="offset points", va="center", fontsize=9)
    right.set(yticks=x, yticklabels=[v.replace("_"," ") for v in os.index], ylim=(-.65,3.65),
              xlim=(min(1,c[:,0].min())-.12*span,max(1,c[:,0].max())+.45*span),
              xlabel="Hazard ratio adjusted for matched mRNA")
    for ax in (left, mid, right):
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is mid else "x", color="#edf0f4")
    dest = output / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        for ext in ("pdf", "png"):
            fig.savefig(Path(temp)/f"{NAME}.{ext}", dpi=180, bbox_inches="tight")
        for path in Path(temp).iterdir():
            path.replace(dest/path.name)
    plt.close(fig)


if __name__ == "__main__":
    import os as _os_e
    plot(Path(_os_e.environ.get("REPRO_OUT_DIR", str(Path(__file__).resolve().parents[1] / "output"))))
