"""
Master millimeter-coordinate layout coordinator for the seven main SCP2000 figures.
Assembles AlphaFold3 docking views, contact-annotated structural cards, and Xenium
whole-slide composites, harmonizes typography and spine weights, strips redundant header
fills, and dispatches each figure to its dedicated refinement module. Ensures faithful
physical scaling and consistent visual comparison across multi-modal proteogenomic
panels.
"""
import numpy as np
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image
import pandas as pd

INK = "#182941"
RED = "#D82D51"
BLUE = "#1563AF"
TEAL = "#008A83"
NAVY = "#09122A"


def rect(ax, x, y, w, h, c):
    ax.add_patch(Rectangle((x,y),w,h,transform=ax.transAxes,fc=c,ec="none",zorder=2))


def label(ax,x,y,s,c=INK,sz=6.7,bold=False,align="center"):
    return ax.text(x,y,s,transform=ax.transAxes,color=c,fontsize=sz,
        ha=align,va="center",fontweight="bold" if bold else "normal",zorder=12)


def region(ax, box, a, crop):
    h,w = a.shape[:2]
    x,y,r,b = crop
    sub = ax.inset_axes(box,zorder=4)
    sub.imshow(a[round(y*h):round(b*h),round(x*w):round(r*w)],aspect="equal" if ax.get_label()=="structure" else "auto",interpolation="lanczos")
    sub.set_axis_off()


def xenium(ax):
    from render_xenium import views
    data = views()
    ax.clear()
    ax.set_axis_off()
    ax.set_aspect("auto")
    for i, (image, region_name, color) in enumerate([
        ("he_crop", "box_he", "#0081BB"),
        ("comp_wsi", "box_wsi", "white"),
    ]):
        tile = ax.inset_axes([.005 + i * .5, .117, .49, .88])
        tile.set_xticks([])
        tile.set_yticks([])
        for spine in tile.spines.values():
            spine.set_visible(False)
        tile.imshow(data[image], interpolation="lanczos")
        x, y, w, h = data[region_name]
        tile.add_patch(Rectangle((x, y), w, h, ec=color, fc="none", lw=.72, ls="--"))


def docking(a, table_root):
    import json
    meta_path = table_root / "C1_af3_meta.json"
    if not meta_path.is_file():
        return
    af3_dir = Path(__file__).resolve().parents[2] / "special" / "fig3_unit" / "af3_renders"
    render_names = ("c1_wt_btrc_hc", "c2_d32y_btrc_hc", "c3_g34r_btrc_hc")
    if not all((af3_dir / (nm + ".png")).is_file() for nm in render_names):
        return
    meta=json.loads(meta_path.read_text())
    a.clear()
    a.set_axis_off()
    a.set_aspect("auto")
    for j,(name,title,color,foot) in enumerate([
        ("c1_wt_btrc_hc","WT",TEAL,"PAE "+meta["wt_pae"]+" Å"),
        ("c2_d32y_btrc_hc","D32Y",RED,"PAE "+meta["d32y_pae"]+" Å"),
        ("c3_g34r_btrc_hc","G34R",BLUE,"Motif lost")]):
        x=j/3
        label(a,x+1/6,.938,title,color,7.4,True)
        path=af3_dir/(name+".png")
        im=Image.open(path).convert("RGBA")
        bg=Image.new("RGBA",im.size,"white")
        bg.alpha_composite(im)
        rgb=np.array(bg.convert("RGB"))
        yk,xk=np.where(rgb.min(2)<238)
        tile=a.inset_axes([x+.003,.607,.325,.286])
        tile.imshow(rgb[yk.min():yk.max()+1,xk.min():xk.max()+1],interpolation="lanczos")
        tile.set_axis_off()
        label(a,x+1/6,.56,foot,INK,6.55)
    label(a,.01,.472,"BTRC docking",INK,7,True,"left")
    label(a,.70,.472,"−P",BLUE,7,True)
    label(a,.89,.472,"+P",RED,7,True)
    sub=a.inset_axes([.165,.07,.818,.336])
    sub.set_ylim(0,1.16)
    sub.set_xlim(-.58,2.58)
    sub.set_yticks([0,.5,1])
    sub.set_xticks([0,1,2],["WT","D32Y","G34R"])
    sub.tick_params(labelsize=6.5,pad=1,length=1.5)
    sub.set_ylabel("ipTM",fontsize=6.5,labelpad=.4)
    sub.spines[["right","top"]].set_visible(False)
    sub.axhline(.75,color=TEAL,lw=.58,ls="--")
    for j,key in enumerate(("wt","d32y","g34r")):
        for off,k,col in ((-.176,"unp",BLUE),(.176,"iptm",RED)):
            if key=="g34r" and k=="iptm":
                sub.text(j+off,.4,"×",ha="center",va="center",color=RED,fontsize=10)
                continue
            v=float(meta[key+"_"+k])
            sub.bar(j+off,v,color=col,width=.30)
            sub.text(j+off,v+.035,f"{v:.2f}",ha="center",fontsize=6.5,color=INK)


def structure(a, table_root, j):
    import json,hashlib
    tsv_path=table_root/"Fig2h_AF3_24Complexes_5Seed.tsv"
    labels_path=Path(__file__).with_name("structure_labels.json")
    if not a.images or not tsv_path.is_file() or not labels_path.is_file():
        return
    cards=json.loads(labels_path.read_text(encoding="utf8")).get("cards",[])
    if j>=len(cards):
        return
    card=cards[j]
    art=table_root.parents[2]/"special/unit2_assets/out"/card["art"]
    if not art.is_file():
        return
    data=pd.read_csv(tsv_path, sep="\t")
    if hashlib.sha256(art.read_bytes()).hexdigest()!=card["sha256"]:
        raise ValueError(f"Structure annotation source changed: {art.name}")
    drug,dist=card["context"],card["contact"]
    row=data.set_index("case_id",verify_integrity=True).loc[card["case_id"]]
    if row.display_name.split()[-1].rstrip("*")!=dist.split("–")[0]:
        raise ValueError("Contact label does not match the site")
    source=np.asarray(a.images[0].get_array())
    a.clear()
    a.set_axis_off()
    a.set_aspect("auto")
    a.set_label("structure")
    label(a,.5,.951,row.display_name+" · "+row.partner,INK,6.85,True)
    label(a,.5,.855,drug,TEAL if j==2 else RED,6.5)
    fields=[("WT",row.iptm_wt_mean,row.pae_wt_mean,BLUE),("+P",row.iptm_ptm_mean,row.pae_ptm_mean,RED)]
    if j==2:fields.reverse()
    for k,(tag,val,pae,c) in enumerate(fields):
        label(a,.247+.503*k,.758,tag+f" {val:.2f}",c,6.55,True)
    top=.24 if j==0 else .174
    bottom=.574 if j==0 else .56
    for k in range(2):
        region(a,[.025+.5*k,.46,.45,.244],source,(.012+.52*k,top,.453+.52*k,bottom))
    region(a,[.018,.132,.422,.239],source,(.02,.663 if j==0 else .625,.436,.923))
    region(a,[.678,.132,.29,.26],source,(.76 if j==0 else .746,.622 if j==0 else .59,.984,.925))
    label(a,.24,.411,"PAE (Å)",INK,6.5)
    label(a,.24,.059,f"{fields[0][2]:.1f} / {fields[1][2]:.1f}",TEAL,6.55,True)
    label(a,.726,.059,dist,INK,6.5)


def align(fig,F,table_root):
    ar=fig.axes[:]
    def pos(i,x=None,y=None,r=None,b=None):
        axis=ar[i]
        old=axis.get_position()
        if x is None:x=old.x0*174
        if r is None:r=old.x1*174
        if y is None:y=(1-old.y1)*225
        if b is None:b=(1-old.y0)*225
        axis.set_position([x/174,1-b/225,(r-x)/174,(b-y)/225])
    def row(indices,y,b):
        for i in indices:pos(i,y=y,b=b)
    for a in ar:
        for txt in list(a.texts)+[a.xaxis.label,a.yaxis.label]:
            if txt.get_fontsize()<6.5:txt.set_fontsize(6.56)
        for spine in a.spines.values():
            if spine.get_visible() and spine.get_linewidth()>.25:
                spine.set_linewidth(.48)
    if F=="Fig1":
        for i in [1,2,3,4,5]:pos(i,x=16.55,r=59.2)
        for i in range(1,7):
            a=ar[i].get_position()
            pos(i, y=89.0 + (225*(1-a.y1)-92.6)*43.1/39.5, b=89.0 + (225*(1-a.y0)-92.6)*43.1/39.5)
        pos(7,x=61.0,y=120.4,r=62.7,b=132.1)
        pos(10,x=80.4,y=93.6,r=91.2,b=133.4)
        pos(11,x=93.0,y=93.6,r=103.6,b=133.4)
        pos(12,x=105.4,y=93.6,r=116.0,b=133.4)
        pos(14,x=125.4,y=91.6,r=171.8,b=106.2)
        pos(15,125.2,116.4,142.2,133.4)
        pos(16,152.6,116.4,172.0,133.4)
        for text in ar[15].texts:
            text.set_fontsize(6.55)
        for i in [19,20]:
            pos(i,y=145.0,b=185.6)
        for i in [21,22,23,24,25]:pos(i,y=191.5,b=209.6)
        return
    if F=="Fig2":
        row([0,2,4,6,11,13,15,17],9.5,22.3)
        row([1,3,5,10,12,14,16],4.2,8.7)
        row([18,22],41,59.4)
        row([23,24,26],73.0,93.9)
        ar[24].tick_params(axis="x",labelrotation=0)
        pos(18,x=13.8,r=42.8,b=57.6)
        pos(21,y=34.7,b=37.8)
        pos(19,70.6,40.2,88.2,57.8)
        pos(20,94.1,40.2,111.7,57.8)
        pos(22,x=134.4,r=158.5,b=57.6)
        row([38,40],106.4,147.9)
        pos(41,x=13.2,r=30.0)
        pos(43,x=22.0)
        pos(45,y=164.5,b=186.5)
        for j,i in enumerate([46,47,48]):
            structure(ar[i],table_root,j)
        pos(46,124.5,162.2,172.5,192.8)
    if F=="Fig3":
        docking(ar[18],table_root)
        row([0,2],12.9,44.0)
        pos(1,y=10.8,b=12.25)
        row([8],19.9,44)
        pos(10,x=110.9,y=9.8,r=132.6,b=44)
        pos(11,x=145.7,y=9.8,r=171.2,b=44)
        row([19,20,21,26],126.5,157.4)
        pos(24,y=126.5,b=157.4)
        row([27,28,30],179.6,214)
        pos(31,142.2,184.0,172.2,214)
        pos(29,x=70.8,r=80.3,y=180.1,b=205.4)
        for tx in ar[29].texts:
            tx.set_text(tx.get_text().replace("High DDR","High").replace("Low DDR","Low"))
            tx.set_position((tx.get_position()[0]+.26,tx.get_position()[1]))
        label(ar[29],.5,1.105,"DDR",INK,6.55,True)
        for i in (0,20):
            for col in ar[i].collections:
                if hasattr(col,"get_sizes") and len(col.get_sizes()):
                    col.set_sizes(col.get_sizes()*.81)
    # Fig6 plate alignment and 12-month KM landmarks handled in refine_trials.refine
    if F=="Fig7":
        xenium(ar[20])
        ar[21].set_visible(False)
        for tx in ar[8].texts:
            if tx.get_text()=="ccRCC H&E":
                tx.set_text("H&E")

    if F == "Fig2":
        from refine_perturbation import refine
        refine(fig, table_root)
    if F == "Fig3":
        from refine_drivers import refine
        refine(fig, table_root)
    if F == "Fig4":
        from refine_spatial import refine
        refine(fig, table_root)
    if F == "Fig5":
        from refine_toxicity import refine
        refine(fig, table_root)
    if F == "Fig6":
        from refine_trials import refine
        refine(fig, table_root)
    if F == "Fig7":
        from refine_vascular import refine
        refine(fig, table_root)
    _strip_grey_headers(fig, F)


def _strip_grey_headers(fig, F):
    from matplotlib.colors import to_hex
    GREY_HDRS = {
        "#f2f2f2", "#eef2f7", "#f1f5f9", "#e2e8f0", "#f8fafc", "#e8edf3",
        "#eae4f5", "#e3ecf7", "#fce7e4", "#fdeedb", "#e2f2ef",
        "#fad4d1", "#e2d9f3", "#fde2c4", "#d3eef0", "#edf2f7", "#eceff4",
    }
    h_fig_mm = fig.get_figheight() * 25.4
    for ax in fig.axes:
        ax_h_mm = ax.get_position().height * h_fig_mm
        if ax_h_mm > 9.0:
            continue
        if not ax.axison:
            for p in list(ax.patches):
                if isinstance(p, Rectangle):
                    try:
                        fc = to_hex(p.get_facecolor()).lower()
                    except Exception:
                        continue
                    if fc in GREY_HDRS:
                        p.set_facecolor("none")
                        p.set_edgecolor("none")
    if F == "Fig2":
        for ax in fig.axes:
            for tx in ax.texts:
                if tx.get_text().strip() == "AF3 docking":
                    tx.set_visible(False)
        for tx in fig.texts:
            if tx.get_text().strip() == "AF3 docking":
                tx.set_visible(False)
    if F == "Fig6":
        rep = {
            "Low pur.": "Low\npurity",
            "High pur.": "High\npurity",
            "Prot.": "Protein",
            "Phos.": "Phospho",
            "Suppress.": "Suppressive",
        }
        for ax in fig.axes:
            for tx in ax.texts:
                t = tx.get_text().strip()
                if t in rep:
                    tx.set_text(rep[t])

    if F == "FigS22":
        # S22F two-tier Skin MS / Biopsy RNA banner on rightmost F_virtual_cell grouped bar
        from matplotlib.patches import Rectangle as _Rect22
        _W22, _H22 = 174.0, 225.0
        _vc_axes = [a for a in fig.axes if a.get_position().x0 * _W22 > 113.0 and (1.0 - a.get_position().y1) * _H22 > 152.0]
        _f_axes = sorted([a for a in _vc_axes if a.get_position().height * _H22 > 15.0], key=lambda a: a.get_position().x0)
        if len(_f_axes) == 4:
            _x0 = _f_axes[0].get_position().x0 * _W22
            _x3_end = _f_axes[3].get_position().x1 * _W22
            _y0 = _f_axes[0].get_position().y0
            _h0 = _f_axes[0].get_position().height
            _tot_w = _x3_end - _x0
            _gap_in = 0.9
            _gap_grp = 2.8
            _fw = (_tot_w - 2 * _gap_in - _gap_grp) / 4.0
            _xs = [_x0, _x0 + _fw + _gap_in, _x0 + 2 * (_fw + _gap_in), _x0 + 3 * _fw + 2 * _gap_in + _gap_grp]
            _lbls = ["STATE", "Tx1-70M", "Tx1-1.3B", "STATE"]
            for _a_other in _vc_axes:
                if _a_other not in _f_axes and _a_other.get_position().y0 >= _y0 + _h0 - 0.01:
                    _a_other.set_visible(False)
            for _k, (_fa, _xk, _lk) in enumerate(zip(_f_axes, _xs, _lbls)):
                _fa.set_position([_xk / _W22, _y0, _fw / _W22, _h0])
                _fa.set_title(_lk, fontsize=6.5, fontweight="normal", color="#000000", pad=2.4)
            _ban_y1 = _y0 + _h0 + 4.4 / _H22
            _ban_h = 3.6 / _H22
            _ax_b1 = fig.add_axes([_xs[0] / _W22, _ban_y1, (_xs[2] + _fw - _xs[0]) / _W22, _ban_h])
            _ax_b1.add_patch(_Rect22((0, 0), 1, 1, facecolor="#E4EDF7", edgecolor="none"))
            _ax_b1.text(0.5, 0.5, "Skin MS", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1E293B")
            _ax_b1.set_xlim(0, 1); _ax_b1.set_ylim(0, 1); _ax_b1.axis("off")
            _ax_b2 = fig.add_axes([_xs[3] / _W22, _ban_y1, _fw / _W22, _ban_h])
            _ax_b2.add_patch(_Rect22((0, 0), 1, 1, facecolor="#F9E8D8", edgecolor="none"))
            _ax_b2.text(0.5, 0.5, "Biopsy RNA", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1E293B")
            _ax_b2.set_xlim(0, 1); _ax_b2.set_ylim(0, 1); _ax_b2.axis("off")
            for _tx in list(fig.texts):
                _txp = _tx.get_position()
                if _txp[0] * _W22 > 113.0 and (1.0 - _txp[1]) * _H22 > 152.0 and _tx.get_text().strip() in ("STATE", "Tx1-70M", "Tx1-1.3B", "TEN"):
                    _tx.set_visible(False)
