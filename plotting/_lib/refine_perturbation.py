"""
Physical-unit layout and refinement module for Figure 2 perturbation panels. Fits 49
axes to exact millimeter bounds, aligns three-method benchmarking boxes in identical
physical units, computes cross-modal principal-axis cosine annotations, trims AlphaFold3
renders, and labels outlier kinase-inhibitor disagreements. Supports accurate comparison
of catalytic phosphorylation predictions against mass spectrometry and CRISPR
essentiality readouts.
"""
from pathlib import Path
from matplotlib.lines import Line2D
import numpy as np


def refine(fig, table_root):
    axes = fig.axes[:]
    if len(axes) != 49 or axes[18].get_ylabel() != "Kinase AUROC":
        raise ValueError("Fig2 requires the A-J perturbation master layout")

    def box(i, x, top, right, bottom):
        axes[i].set_position([x / 174, 1 - bottom / 225,
                              (right - x) / 174, (bottom - top) / 225])

    def move(i, dx=0, dy=0):
        a = axes[i]
        p = a.get_position()
        a.set_position([p.x0 + dx / 174, p.y0 - dy / 225, p.width, p.height])

    def shift(tx, x, y):
        tx.set_position((x / 174, 1 - y / 225))

    def compact(i):
        a = axes[i]
        a.tick_params(axis="both", pad=1)
        a.xaxis.labelpad = 1
        a.yaxis.labelpad = 1

    tags = {
        "A": (1.2, 0.8), "B": (53, 0.8),
        "C": (1.2, 29.2), "D": (56.8, 29.2),
        "E": (1.2, 62.6), "F": (130.8, 62.6),
        "G": (1.2, 91.2), "H": (1.2, 148.0),
        "I": (1.2, 180.5), "J": (83.0, 148.0),
    }
    for tx in fig.texts:
        if tx.get_text() in tags:
            shift(tx, *tags[tx.get_text()])

    # A and B share a baseline. Place the treatment identifiers directly below
    # each bar group and use the top margin for a single channel key.
    box(0, 8.9, 5, 50.7, 21.3)
    compact(0)
    axes[0].tick_params(axis="x", pad=.5)
    previous = axes[0].get_legend()
    axes[0].legend(handles=previous.legend_handles, labels=[t.get_text() for t in previous.texts],
                   loc="lower center", bbox_to_anchor=(.5,1.01), frameon=False, ncol=2,
                   borderaxespad=0., fontsize=6.55, handlelength=.95, columnspacing=.85,
                   handletextpad=.25)
    axes[0].set_ylabel("Substrate shift (Z)", fontsize=6.55)
    for i, x0, x1 in [(2,61.4,73.2), (4,74.2,86), (6,87,98.8),
                      (11,109.5,121.3), (13,122.3,134.1),
                      (15,135.1,146.9), (17,159.8,172.5)]:
        box(i, x0, 5, x1, 21.3)
        compact(i)
        box(i-1, x0, 21.65, x1, 24.45)
        for rect in axes[i-1].patches:
            rect.set_visible(False)
        for rect in axes[i].patches:
            cx = rect.get_x() + rect.get_width()/2
            wd = .73*(11.8/(x1-x0))
            rect.set_x(cx-wd/2)
            rect.set_width(wd)
            rect.set_linewidth(.33)
    for i, title in [(2,"log2 fold change"), (11,"Catalytic KSEA")]:
        axes[i].set_ylabel(title, fontsize=6.55)
    for i in (7,8,9):
        move(i, 4.6+(i-7)*1.7, -1.7)
    for tx in fig.texts:
        if tx.get_text() in ("EGFR/ERBB2","ERK1/2","RSK1"):
            x,y=tx.get_position()
            idx = ("EGFR/ERBB2","ERK1/2","RSK1").index(tx.get_text())
            shift(tx,x*174+4.6+idx*1.7,(1-y)*225-1.7)
    axes[17].set_yticks([-0.1, 0.0, 0.15]); axes[17].set_yticklabels(["−0.1", "0", "0.15"])
    axes[17].set_ylabel("Site shift", fontsize=6.55, labelpad=1.2)
    for x,txt in ((80.1,"MS · 0.5–2 h"), (128.2,"SCP2000 · 4 h"), (164.0,"SCP2000 · 24 h")):
        fig.text(x/174, 1-2.6/225,txt,va="center",ha="center",
                 fontsize=6.65,weight="bold",color="#26374F")

    # C and D. Preserve both PC density contours and the shared legend.
    box(18, 10.4, 32.3, 44.2, 55.5)
    box(19, 61.5, 32.3, 84.7, 55.5)
    box(20, 88.1, 32.3, 111.3, 55.5)
    box(21, 78.5, 55.9, 111.3, 59.0)
    box(22, 122.5, 32.3, 163.7, 55.5)
    axes[17].set_yticks([-.10,0.,.15],["−0.10","0.00","0.15"])
    compact(18)
    compact(22)
    for tx in axes[18].texts:
        if tx.get_text() == "PD325901":
            tx.set_text("PD0325901")
    for tx in list(fig.texts) + list(axes[19].texts) + list(axes[20].texts):
        if tx.get_text() == "Total phospho":
            tx.set_text("Total")
        elif tx.get_text() == "Catalytic phospho":
            tx.set_text("Adjusted")
    def _resolve_c1_file(fname):
        from pathlib import Path as _Path
        if table_root:
            tr = _Path(table_root)
            for cand in (tr / fname, tr / "data" / fname, tr.parent / "data" / fname):
                if cand.is_file():
                    return cand
        return None

    def _dynamic_abs_cos(df_c1, sp_name, meta_obj):
        entry = meta_obj.get("data/C1_crossmodal_contour.tsv", {}) if isinstance(meta_obj, dict) else {}
        cos_map = entry.get("abs_cos_theta", {}) if isinstance(entry, dict) else {}
        if sp_name in cos_map and np.isfinite(cos_map[sp_name]):
            return abs(float(cos_map[sp_name]))
        sub_sp = df_c1[df_c1["space"] == sp_name] if (df_c1 is not None and "space" in df_c1.columns) else df_c1
        if sub_sp is None or len(sub_sp) == 0:
            return None
        for col in ("abs_cos_theta", "cos_theta"):
            if col in sub_sp.columns and sub_sp[col].notna().any():
                return abs(float(sub_sp[col].dropna().iloc[0]))
        if {"group", "x", "y"}.issubset(sub_sp.columns):
            grps = list(dict.fromkeys(sub_sp["group"].dropna()))
            if len(grps) >= 2:
                vecs = []
                for g_nm in grps[:2]:
                    pts = sub_sp.loc[sub_sp["group"] == g_nm, ["x", "y"]].dropna().to_numpy(float)
                    if len(pts) < 3:
                        return None
                    _, eigvecs = np.linalg.eigh(np.cov(pts, rowvar=False))
                    vecs.append(eigvecs[:, -1])
                return float(abs(np.dot(vecs[0], vecs[1])))
        return None

    import json as _json_rp
    import pandas as _pd_rp
    _p_meta = _resolve_c1_file("PANEL_META.json")
    _meta_rp = _json_rp.loads(_p_meta.read_text(encoding="utf-8")) if _p_meta is not None else {}
    _p_c1 = _resolve_c1_file("C1_crossmodal_contour.tsv")
    _df_c1 = _pd_rp.read_csv(_p_c1, sep="\t") if _p_c1 is not None else None
    if _df_c1 is not None and "space" in _df_c1.columns:
        _spaces_c1 = list(dict.fromkeys(_df_c1["space"]))
        for _ax_idx, _sp_nm in zip((19, 20), _spaces_c1[:2]):
            _cv = _dynamic_abs_cos(_df_c1, _sp_nm, _meta_rp)
            if _cv is not None and np.isfinite(_cv):
                axes[_ax_idx].text(0.04, 0.96, f"|cos θ| = {_cv:.3f}", transform=axes[_ax_idx].transAxes,
                                   ha="left", va="top", fontsize=6.5, color="#26374F",
                                   bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.25), zorder=8)
    # 2C: remove thin leader lines connecting curve endpoints to Kinases/Catalytic/Total/mRNA
    from matplotlib.text import Annotation as _Ann2
    for _t22 in axes[22].texts:
        if isinstance(_t22, _Ann2) and _t22.arrow_patch is not None:
            _t22.arrow_patch.set_visible(False)
    for _ln22 in axes[22].lines:
        _xd = np.asarray(_ln22.get_xdata(), float)
        if len(_xd) == 2 and np.nanmin(_xd) >= 0.0 and _ln22.get_linewidth() <= 0.85:
            _ln22.set_visible(False)
    # E and F align to a common floor, including the shaded reference bands.
    box(23, 9.8, 66.4, 60.2, 85.0)
    box(24, 71.1, 66.4, 129.1, 85.0)
    box(25, 71.1, 62.25, 129.1, 65.45)
    box(26, 140.4, 66.4, 172.4, 85.0)
    axes[27].set_visible(False)
    for i in (23,24,26):
        compact(i)
    # Make the two three-method comparisons use identical physical units.
    # Each statistical box and its median remain centred on the data.
    from matplotlib.patches import Rectangle
    def boxes(i):
        return [p for p in axes[i].patches if isinstance(p,Rectangle)
                and p.get_zorder()==3]
    boxes_e, boxes_f = boxes(24), boxes(26)
    if len(boxes_e)!=6 or len(boxes_f)!=3:
        raise ValueError("Unexpected method grouping on Fig2 E/F")
    sx=lambda a:a.get_position().width*174 / np.ptp(a.get_xlim())
    pitch_mm=(boxes_e[1].get_center()[0]-boxes_e[0].get_center()[0])*sx(axes[24])
    half=(axes[26].get_position().width*174/pitch_mm)/2
    axes[26].set_xlim(1-half,1+half)
    for i, rects in ((24,boxes_e),(26,boxes_f)):
        for rect in rects:
            xmid=rect.get_center()[0]
            old_edge=np.array([rect.get_x(),rect.get_x()+rect.get_width()])
            width=5.1/sx(axes[i])
            for line in axes[i].lines:
                xx=np.asarray(line.get_xdata())
                if xx.shape==(2,) and np.allclose(xx,old_edge):
                    line.set_xdata([xmid-width/2,xmid+width/2])
            rect.set_x(xmid-width/2)
            rect.set_width(width)
    for p in axes[26].patches:
        if p.get_zorder()==0:p.set_visible(False)
    names=[t.get_text() for t in axes[26].get_xticklabels()]
    axes[26].set_xticks([])
    for x,name in zip((.168,.52,.841), names):
        axes[26].text(x,-.067,name,transform=axes[26].transAxes,fontsize=6.5,
                      color="#26374F",va="top",ha="center")
    if not np.isclose(pitch_mm,sx(axes[26])):
        raise ValueError("Method spacing differs in panels E and F")

    # G uses one shared colour scale for site responses and the complex matrix.
    for i in range(28,41):
        move(i, dy=-10.3)
    move(28, dx=3.2)
    box(33,18.2,113.8,78.4,140.1)
    box(34,14.7,113.8,17.6,140.1)
    box(35,82,113.8,100.7,140.1)
    for i in (29,30,31,32):
        p=axes[i].get_position()
        box(i,18.2,(1-p.y1)*225,78.4,(1-p.y0)*225)

    # H. Let the spectrum carry its own labels and use the full right half for
    # the drug-to-hub links. Do not change the plotted abscissae or values.
    compact(41)
    box(41, 10.3, 151.6, 34.5, 173.7)
    # 2H left: remove thin leader lines next to Kinases/Catalytic/Total/mRNA
    for _t41 in axes[41].texts:
        if isinstance(_t41, _Ann2) and _t41.arrow_patch is not None:
            _t41.arrow_patch.set_visible(False)
    for _ln41 in axes[41].lines:
        _xd41 = np.asarray(_ln41.get_xdata(), float)
        if len(_xd41) == 2 and np.nanmin(_xd41) >= 5.5 and _ln41.get_linewidth() <= 1.0:
            _ln41.set_visible(False)
    box(42, 42.0, 151.6, 80.3, 173.7)
    for txt in axes[42].texts:
        if txt.get_text()=="Chrom.":
            txt.set_text("Chromatin")
    # Preserve paired endpoints and give each category 4.85 mm of height.
    box(43,23.6,183.7,80.7,218.0)
    box(44,22.0,181.2,60.0,183.6)
    axes[43].xaxis.labelpad=1
    for tick in axes[43].yaxis.get_ticklabels():
        tick.set_fontsize(6.65)
    # J. Retain the AF3 renders and all quantitative labels, framed in an aligned 2x2 grid.
    from matplotlib.patches import FancyBboxPatch
    box(45,91.6,153.4,125.0,178.0)
    compact(45)
    box(46,129.0,148.6,172.7,184.8)
    box(47,83.4,186.7,127.1,223.8)
    box(48,129.0,186.7,172.7,223.8)
    for tx in list(axes[45].texts):
        if "AMPK1" in tx.get_text():
            tx.set_text(tx.get_text().replace("AMPK1", "AMPKα1"))
            tx.set_y(.898)
    for tx in list(axes[48].texts):
        if "AMPK1" in tx.get_text():
            tx.set_text(tx.get_text().replace("AMPK1", "AMPKα1"))
    axes[48].text(0.50, 0.785, "→", transform=axes[48].transAxes, ha="center", va="center",
                  fontsize=7.2, fontweight="bold", color="#26374F", zorder=6)
    axes[45].legend(handles=[
        Line2D([],[],ls="none",marker="o",markersize=3.8,color=color,label=word)
        for word,color in (("Dark","#D6453E"),("Known","#E08A2E"))],
        loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,frameon=False,fontsize=6.6,
        borderaxespad=0.,handletextpad=.2,columnspacing=.7,handlelength=1)
    for i in (46,47,48):
        a=axes[i]
        for bar in list(a.patches):
            bar.remove()
        a.add_patch(FancyBboxPatch(
            (0.0,0.0),1.0,1.0,boxstyle="round,pad=0.0,rounding_size=0.025",
            transform=a.transAxes,facecolor="none",edgecolor="#CBD5E1",
            linewidth=0.75,clip_on=False,zorder=10,
        ))
        for t in a.texts:
            if np.isclose(t.get_position()[1],.758):
                t.set_y(.785)
        for k,child in enumerate(a.child_axes):
            frame=child.images[0]
            if k<2:
                rgb=np.asarray(frame.get_array())
                yy,xx=np.where(rgb[...,:3].min(2)<210)
                if len(xx):
                    # Trim only the white canvas surrounding the molecular render.
                    h,w=rgb.shape[:2]
                    child.set_xlim(max(-.5,xx.min()-4),min(w-.5,xx.max()+4))
                    child.set_ylim(min(h-.5,yy.max()+4),max(-.5,yy.min()-4))
                child.set_axes_locator(None)
                pos=a.get_position()
                child.set_position([pos.x0+(.022+.50*k)*pos.width,
                                    pos.y0+.463*pos.height,
                                    .455*pos.width,.273*pos.height])
            if k==3:
                child.set_axes_locator(None)
                pos=a.get_position()
                child.set_position([pos.x0+.537*pos.width,pos.y0+.12*pos.height,
                                    .44*pos.width,.315*pos.height])


    # Restore the low-AUROC tail and show the largest disagreement each way.
    import pandas as pd
    table_root = Path(table_root)
    data=pd.read_csv(table_root/"D1_sciplex34_quadrant.tsv",sep="\t")
    _drug_tsv = table_root / "Fig2d_sciPlex3_188Drugs_PerDrug.tsv"
    if _drug_tsv.is_file():
        drug = pd.read_csv(_drug_tsv, sep="\t")
    else:
        import fs_tokens as fs
        drug = fs.table("Fig2d_sciPlex3_188Drugs_PerDrug")
    xx,yy="AUROC_RNACMap_K562Essential","AUROC_v2_33k_K562Essential"
    drug=drug[drug.eval_status.eq("EVALUATED_K562_ESSENTIAL_TARGET") & drug.is_kinase_target].dropna(subset=[xx,yy])
    if sorted(zip(drug[xx],drug[yy]))!=sorted(zip(data.x,data.y)):
        raise ValueError("Drug point identities do not match the scatter")
    e=axes[23]
    e.set(xlim=(0,1.04),ylim=(0,1.07))
    for line in e.lines:
        x,y=line.get_data()
        if len(x)==2 and np.allclose(x,y) and x[0]!=x[1]:
            line.set_data([0,1],[0,1])
    delta=drug[yy]-drug[xx]
    for ix,position,col in [(delta.idxmax(),(.14,.636),"#B62739"),(delta.idxmin(),(.75,.305),"#41556A")]:
        x,y=drug.loc[ix,[xx,yy]]
        name=drug.loc[ix,"product_name"].split(" (")[0]
        e.annotate(name,(x,y),xytext=position,color=col,fontsize=6.55,
                   ha='center',va='center',arrowprops=dict(arrowstyle="-",color=col,lw=.45,shrinkB=2.9))
    from matplotlib.collections import PathCollection
    dots=np.concatenate([c.get_offsets()[:,1] for c in axes[0].collections if isinstance(c,PathCollection)])
    axes[0].set_ylim(min(-4.6,dots.min()-.42),max(4.9,dots.max()+.42))
    axes[0].set_yticks([-4,-2,0,2,4])
    axes[24].set_ylim(-.045,1.065)
    axes[24].set_yticks([0,.5,1],["0","0.5","1"])
