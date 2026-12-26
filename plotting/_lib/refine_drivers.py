"""
Physical-unit layout and panel refinement module for Figure 3 driver analyses. Positions
all 33 axes in millimeters, redraws KRAS versus wild-type RAF1-BRAF CRISPR dependency
violins, refines BTRC docking legends, cleans volcano callouts, and plots paired I-SPY2
pathological complete response strata. Aligns structural, genetic, and clinical evidence
linking oncogenic signaling to therapeutic response.
"""
import numpy as np
from matplotlib.text import Annotation


def refine(fig, table_root):
    axes = fig.axes
    if len(axes) != 33:
        raise RuntimeError("Figure 3 chart sequence changed. Recheck field positions.")

    def box(i, l, t, r, b):
        axes[i].set_position([l/174, 1-b/225, (r-l)/174, (b-t)/225])

    def note(x, y, text, color="#223650", **kw):
        fig.text(x/174, 1-y/225, text, va="center", ha="center",
                 fontsize=6.6, color=color, **kw)

    def panel(letter, x, y):
        labels[letter].set_position((x/174, 1-y/225))

    labels = {t.get_text(): t for t in fig.texts}
    panel("A", 1.4, .8)
    panel("B", 99.0, .8)
    panel("C", 134.9, .8)
    panel("D", 1.4, 59.4)

    panel("E", 116, 59.4)
    for title in ("RAF1 CRISPR","CTNNB1 stabilization","Degron escape"):
        if title in labels:
            labels[title].remove()

    panel("F", 1.4, 114.5)
    panel("G", 88, 114.5)
    panel("H", 1.4, 169.65)
    panel("I", 68.0, 169.65)

    box(0, 15.8, 11.2, 47.5, 43.2)
    box(1, 15.8, 9.25, 47.5, 10.7)
    box(2, 48.8, 11.2, 59.1, 43.2)
    box(3, 5.4, 2.05, 39.8, 7.7)
    box(4, 39.8, 1.5, 62, 3.95)
    box(5, 41, 4.15, 60.5, 5.65)
    box(6, 72, 6.05, 97, 7.5)
    box(7, 72, 7.8, 97, 17.4)
    box(8, 72, 18.6, 97, 43.2)
    box(9, 63, 1.55, 97.5, 5.2)
    box(10, 107, 7.8, 131.7, 43.2)
    box(11, 144.2, 7.8, 172.5, 43.2)

    # 3C: vertical violin + IQR box plot (KRAS vs WT)
    import pandas as _pd3
    _df_3c = _pd3.read_csv(table_root / "B2_kras_raf1_ridgeline.tsv", sep="\t")
    _ax3c = axes[11]
    _ax3c.clear()
    _ax3c.axhline(0.0, color="#64748B", lw=0.65, ls="--", zorder=1)
    _grps_3c = [("WT", "#435873"), ("KRAS", "#047F71")]
    for _gi, (_gnm, _gcol) in enumerate(_grps_3c):
        _vals = _df_3c[_df_3c["row"] == _gnm]["value"].dropna().to_numpy(float)
        _vp = _ax3c.violinplot([_vals], positions=[_gi], widths=0.58, showmeans=False, showmedians=False, showextrema=False)
        for _body in _vp["bodies"]:
            _body.set_facecolor(_gcol)
            _body.set_edgecolor(_gcol)
            _body.set_alpha(0.42)
            _body.set_linewidth(0.75)
        _q1, _med, _q3 = np.percentile(_vals, [25, 50, 75])
        _ax3c.plot([_gi, _gi], [_q1, _q3], color=_gcol, lw=2.2, solid_capstyle="round", zorder=4)
        _ax3c.scatter([_gi], [_med], s=18, facecolor=_gcol, edgecolor="white", linewidths=0.6, zorder=5)
    _ax3c.set_xlim(-0.55, 1.55)
    _ax3c.set_ylim(-0.85, 0.95)
    _ax3c.set_yticks([-0.6, 0.0, 0.6])
    _ax3c.set_yticklabels(["−0.6", "0", "0.6"], fontsize=6.5, color="#223650")
    _ax3c.set_xticks([0, 1])
    _ax3c.set_xticklabels(["WT", "KRAS"], fontsize=6.5, fontweight="bold", color="#223650")
    _ax3c.get_xticklabels()[1].set_color("#047F71")
    _ax3c.set_ylabel("RAF1−BRAF CRISPR z", fontsize=6.5, color="#223650", labelpad=1.2)
    _v_wt = _df_3c[_df_3c["row"] == "WT"]["value"].dropna().to_numpy(float)
    _v_kr = _df_3c[_df_3c["row"] == "KRAS"]["value"].dropna().to_numpy(float)
    if len(_v_wt) > 1 and len(_v_kr) > 1:
        _sp = np.sqrt(((len(_v_wt) - 1) * np.var(_v_wt, ddof=1) + (len(_v_kr) - 1) * np.var(_v_kr, ddof=1)) / (len(_v_wt) + len(_v_kr) - 2))
        _d_val = (np.mean(_v_kr) - np.mean(_v_wt)) / _sp if _sp > 0 else np.nan
    else:
        _d_val = np.nan
    _d_lbl = f"d = {_d_val:.2f}".replace("-", "−") if np.isfinite(_d_val) else "d = n/a"
    _ax3c.text(0.96, 0.96, _d_lbl, transform=_ax3c.transAxes, ha="right", va="top", fontsize=6.5, color="#223650")
    _ax3c.spines["top"].set_visible(False)
    _ax3c.spines["right"].set_visible(False)
    _ax3c.spines["left"].set_visible(True)
    _ax3c.spines["left"].set_color("#475569")
    _ax3c.spines["bottom"].set_color("#475569")
    _ax3c.spines["left"].set_linewidth(0.6)
    _ax3c.spines["bottom"].set_linewidth(0.6)

    for idx in (28,):
        ax = axes[idx]
        colors = ("#175EA7", "#435873")
        names = [t.get_text() for t in ax.get_yticklabels()]
        ax.tick_params(axis="y", labelleft=False)
        for patch in ax.patches:
            patch.set_visible(False)
        for y, text, color in zip((.84, .445), names, colors):
            ax.text(.008, y, text, transform=ax.transAxes, ha="left", va="center",
                    color=color, fontsize=6.5, fontweight="normal")
        for artist in ax.collections:
            if hasattr(artist, "get_paths") and len(artist.get_paths()) and len(artist.get_paths()[0].vertices)>80:
                artist.set_alpha(.56)
        ax.spines["left"].set_visible(False)

    box(12, 5.8, 59.05, 65.5, 62.3)
    box(13, 26.2, 69.6, 113.7, 71.4)
    box(14, 26.2, 67.25, 113.7, 69.05)
    box(15, 26.2, 63.15, 113.7, 66.8)
    box(16, 26.2, 72.4, 113.7, 106.2)
    _d_map = {"β-cat. (SCP F0)": "Pred. β-cat.", "β-cat. (MS)": "MS β-cat.", "pS675 stoich. (D)": "Adj. pS675"}
    axes[16].set_yticks(axes[16].get_yticks(), [_d_map.get(t.get_text(), t.get_text()) for t in axes[16].get_yticklabels()])
    box(17, 22.75, 72.4, 25.65, 106.2)
    box(18, 116.3, 61.2, 172.6, 110.8)
    for p in axes[18].patches:
        if p.get_height()<.02:
            p.set_visible(False)
    if axes[18].child_axes:
        bars = axes[18].child_axes[-1]
        for text in axes[18].texts:
            if text.get_text() in ("BTRC docking", "−P", "-P", "+P"):
                text.set_visible(False)
        from matplotlib.patches import Patch
        bars.legend(
            handles=[
                Patch(facecolor="#1E5EA8", edgecolor="none", label="−P"),
                Patch(facecolor="#CC2947", edgecolor="none", label="+P"),
            ],
            loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, frameon=False,
            fontsize=6.5, handlelength=0.95, handleheight=0.75, handletextpad=0.35,
            columnspacing=0.9, borderaxespad=0.0,
        )
        bars.set_ylabel("BTRC ipTM", fontsize=6.5, labelpad=.1)
        for text in bars.texts:
            if text.get_text() in ("0.67", "0.88"):
                x, y = text.get_position()
                text.set_position((x, .95 if text.get_text()=="0.88" else .814))

    box(19, 9.4, 120.8, 38.3, 156.1)
    box(20, 59.6, 120.8, 75.6, 156.1)
    box(21, 76.85, 120.8, 86.5, 156.1)
    box(22, 43.4, 116.2, 57.9, 118.4)
    box(23, 60.5, 116.4, 84.3, 117.9)
    box(24, 89.9, 120.8, 125.0, 156.1)
    axes[25].set_visible(False)
    box(26, 136.8, 120.8, 172.5, 156.1)
    for i in (19, 26):
        for text in axes[i].texts:
            if isinstance(text, Annotation):
                text.set_bbox(None)
                text.set_fontstyle("normal")
                text.set_fontsize(6.55)

    for text in axes[19].texts:
        x, y = text.get_position()
        if text.get_text()=="STK11·ULK1":
            x, y = -1.36, 22.8
            text.set_ha("left")
            if text.arrow_patch is not None:
                text.arrow_patch.set_connectionstyle("arc3,rad=0.16")
        elif text.get_text()=="STK11·MARK1":
            x, y = -0.06, 19.2
            text.set_ha("right")
            if text.arrow_patch is not None:
                text.arrow_patch.set_connectionstyle("arc3,rad=-0.06")
        elif text.get_text()=="STK11·HIPK3":
            x, y = .66, 18.7
        elif text.get_text()=="TP53·SMG1":
            if text.arrow_patch is not None:
                text.arrow_patch.set_connectionstyle("arc3,rad=.19")
        text.set_position((x,y))
        text.set_fontsize(6.5)
        text.set_color("#164F90" if x<0 else "#A32C45")
        text.set_zorder(8 if text.get_text() in {"STK11·HIPK3","STK11·MARK1"} else 7)
    for text in axes[26].texts:
        positions = {"TP53·MAP3K11":(2.45,1.31), "BAP1·PASK":(-2.22,.61),
                     "CTNNB1·MYLK2":(2.43,-.34), "PBRM1·SIK3":(-2.23,1.31)}
        text.set_position(positions[text.get_text()])
    box(27, 9.55, 175.5, 37.8, 212)
    box(28, 40.4, 175.5, 63.85, 212)
    box(29, 73.55, 175.5, 89.4, 212)
    box(30, 108.2, 175.5, 128.55, 212)
    box(31, 136.0, 175.5, 172.5, 212)
    box(32, 132, 168.45, 172.5, 174.1)
    h = axes[27]
    h.set_xlim(-.18, .47)
    diag = [ln for ln in h.lines if ln.get_linestyle()==":"]
    for ln in diag:
        xx, yy = ln.get_data()
        if np.allclose(xx, yy):
            ln.set_data([-.05,.47],[-.05,.47])
    callouts = {"Selumetinib": (.453,.498),
                "Trametinib": (-.166,.412),
                "Quizartinib": (.45,.067)}
    for text in h.texts:
        text.set_position(callouts[text.get_text()])
        if text.get_text() in ("Quizartinib","Selumetinib"):
            text.set_ha("right")
        text.set_path_effects([])
    for i in (26,27,19):
        for ta in axes[i].texts:
            if isinstance(ta, Annotation):
                ta.set_bbox(dict(facecolor="white",edgecolor="none",pad=.1,alpha=1))
    ddr = axes[29]
    for tx in ddr.texts:
        if tx.get_text() in ("Low","High","DDR"):
            tx.set_visible(False)
    ddr.set_xticks(range(4),["Olaparib","Veliparib"]*2,rotation=90,fontsize=6.6)
    ddr.set_xlabel("")
    ddr.set_ylabel("pCR (%)")
    for x, name in ((.5,"All"),(2.5,"HRD+")):
        ddr.text(x,.943,name,transform=ddr.get_xaxis_transform(),
                 ha="center",va="center",fontsize=6.5,color="#223650")
    note(78.3,171.65,"High DDR",color="#BE2842",fontweight="bold")
    note(92.0,171.65,"Low DDR",color="#526485",fontweight="bold")
    forest = axes[30]
    forest.set_yticks(forest.get_yticks(), [t.get_text().replace("PARPi7 signature","PARPi7") for t in forest.get_yticklabels()])
    for i in (8, 10, 19, 26, 27, 29, 30, 31):
        axes[i].tick_params(labelsize=6.55, pad=1.0)
    # Compare response strata at each observed treatment, removing cross-arm horizontal lines while retaining endpoint markers.
    for ln in list(ddr.lines):
        ln.set_linestyle("none")
    import pandas as pd
    points=pd.read_csv(table_root/"G1_ispy2_pcr_rate_bars.tsv",sep="\t")
    response=points.pivot(index="x",columns="group",values="mean").reindex(points.x.unique())
    if not np.isfinite(response.to_numpy()).all():
        raise ValueError("Missing response stratum")
    ddr.vlines(np.arange(len(response)),response["Low DDR"],response["High DDR"],
               color="#D6E0ED",lw=2.5,zorder=0)
    ddr.set_xlim(-.43,3.43)
