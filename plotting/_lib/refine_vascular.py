"""
Layout and statistical contrast refinement module for the ten-panel Figure 7 FLT4
vascular plate. Renders log-scale hazard-ratio forest plots, endothelial cell-type
paired effect bars, Visium biopsy flip comparisons, calibrated Xenium vessel and
lymphatic channel views, and checksum-verified within-slide spatial rank strips.
Distinguishes angiogenic tip-cell receptor phosphorylation from bulk transcript
abundance across renal tumors.
"""
import os
from pathlib import Path
from plate_geometry import box, text, tags, tidy, INK, GREY
import fs_tokens as fs
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter


def intervals(ax, df, bounds, ticks, caption):
    ax.clear()
    ax.set_axis_on()
    ax.set_aspect("auto")
    ax.set_xscale("log")
    ax.set_xlim(*bounds)
    ax.set_ylim(len(df)-.46,-.54)
    ax.axvline(1.,color="#8194A9",lw=.75,ls="--",zorder=0)
    labels=[]
    names={"RNA-Hi / Pho-Lo":"RNA high / phospho low",
           "RNA-Lo / Pho-Hi":"RNA low / phospho high",
           "Discordant int.":"Discordant interaction",
           "CheckMate025 ctrl":"CheckMate control",
           "3 Sun. (+3 VEGFR)":"Sunitinib (+3 VEGFR)"}
    for k,z in enumerate(df.itertuples()):
        labels.append(names.get(z.item,z.item.replace("Sun. 2-Rec: ","Sunitinib ")))
        if not bounds[0] <= z.lo <= z.hr <= z.hi <= bounds[1]:
            raise ValueError(f"Invalid interval: {z.item}")
        ax.plot([z.lo,z.hi],[k,k],color=z.color,lw=1.25,solid_capstyle="round")
        ax.plot([z.hr],[k],marker="D" if z.pool else "o",ms=4.9,color=z.color,mec="white",mew=.45)
    ax.set_yticks(range(len(labels)),labels)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.minorticks_off()
    tidy(ax)
    ax.tick_params(axis="y",length=0,pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(caption,fontsize=6.7)


def channel_key(fig,x,y,key,c):
    fig.add_artist(Line2D([x/174], [1-y/225],marker="s",color=c,ms=3.95,mew=0,transform=fig.transFigure))
    text(fig,x+1.6,y,key,sz=6.55)


def scale(ax,length,full,label):
    w=length/full
    if not 0<w<.6:raise ValueError("Unexpected image calibration")
    ax.plot([.05,.05+w],[.064,.064],lw=1.6,color="white",transform=ax.transAxes,
            solid_capstyle="butt",clip_on=True)
    ax.text(.05,.103,label,color="white",fontsize=6.6,ha="left",va="bottom",
            weight="bold",transform=ax.transAxes)


def _resolve_tsv(table_root, name: str, *, prefer_figure: str | None = None) -> Path:
    """Resolve a vascular-plate TSV from table_root, PANELS.tsv registry, or curated_panels/."""
    fname = name if name.endswith(".tsv") else f"{name}.tsv"
    stem = Path(fname).stem
    if table_root:
        tr = Path(table_root)
        for cand in (tr / fname, tr / "data" / fname, tr.parent / "data" / fname):
            if cand.is_file():
                return cand
    fig_hint = prefer_figure or os.environ.get("FS_FIG", "").strip() or "Fig7"
    try:
        reg, panels_path = fs._load_panels_registry(prefer_figure=fig_hint)
        row = reg.get(stem)
        if row and row.get("status") == "active":
            resolved = fs._resolve_registered_data_file(
                row["current_file"],
                panels_path,
                figure=row.get("figure", ""),
                data_filename=row.get("data_filename", ""),
                panel_id=stem,
            )
            if resolved.is_file():
                return resolved
    except Exception:
        pass
    resolved_fb = fs._resolve_registered_data_file(
        fname, fs._resolve_panels_tsv(), figure=fig_hint, data_filename=fname, panel_id=stem
    )
    if resolved_fb.is_file():
        return resolved_fb
    return (Path(table_root) / fname) if table_root else Path(fname)


def refine(fig, table_root):
    from render_xenium import views
    a=fig.axes
    tags(fig,dict(A=(1.3,1),B=(1.3,36.3),C=(28,36.3),D=(97.2,36.3),E=(1.3,91.4),
            F=(1.3,139.1),G=(44.9,139.1),H=(128.8,139.4),I=(1.3,182.5),J=(88.5,182.5)))
    def read(s):
        return pd.read_csv(_resolve_tsv(table_root, s), sep="\t")
    specs=[
        (0,"E_quad",(.22,4.98),[.25,.5,1,2,4],"HR (95% CI)",(33.2,1.5,85.1,28.9)),
        (1,"E_rct",(.41,5.4),[.5,1,2,4],"HR (95% CI)",(117.6,1.5,172.2,28.9)),
        (25,"G_kirc_cox",(.34,3.),[.5,1,2],"Adjusted OS HR (95% CI)",(30.4,183.6,85.1,217.5)),
        (26,"G_pantcga_forest",(.36,1.6),[.4,.6,1,1.5],"Stratified OS HR (95% CI)",(115.1,183.6,172.2,217.5))]
    for idx,n,lim,ticks,cap,coords in specs:
        intervals(a[idx],read(n),lim,ticks,cap)
        box(a[idx],*coords)
    for k in (2,4,5,6,7,9,11,12,13,14,15,16,17,19):a[k].set_visible(False)
    z=read("B_sc145_ec")
    b=a[3]
    b.clear()
    box(b,9.4,38.4,26.6,83.9)
    b.axhline(0,lw=.6,color=GREY)
    b.bar(range(len(z)),z.value,width=.59,color=z.color)
    b.set_xticks(range(3),["RNA","p-Y","6-site"],rotation=0)
    b.set_ylabel("Paired d (BEC−LEC)",fontsize=6.8)
    b.set_ylim(-2.22,.96)
    b.set_yticks([-2,-1,0,.5])
    tidy(b)
    b.yaxis.label.set_fontsize(6.8)
    box(a[8],29.4,36.2,96.5,63.1)
    for tx in a[8].texts:
        if tx.get_text()=="ccRCC H&E":tx.set_text("H&E")
    c=a[10]
    c.clear()
    box(c,36.6,67.2,61.2,83.9)
    df=read("F_visium_flip")
    for j,(group,sub) in enumerate(df.groupby("method",sort=False)):
        c.bar(np.arange(3)+(j-.5)*.356,sub.value,width=.336,color=sub.color)
    c.axhline(0,lw=.5,color=GREY)
    details=read("Fig7f_FLT4_Visium_5Slides")
    if len(details)!=5 or not details.slide_id.is_unique:
        raise ValueError("Check the paired Visium biopsy panel")
    for j,field in enumerate(("flt4_rna","pvegfr3_y1230_31","pvegfr3_6")):
        raw=details[[field+"_lec_z",field+"_tip_z"]].to_numpy()
        if not np.allclose(raw.mean(0),df.value.to_numpy().reshape(3,2)[j]):
            raise ValueError("Mismatched Visium source and bars")
        for offset,pair in zip(np.linspace(-.09,.09,len(raw)),raw):
            x=j+offset+np.array([-.178,.178])
            c.plot(x,pair,lw=.40,color=INK,alpha=.62,zorder=3)
            c.scatter(x,pair,s=5.2,facecolor="white",edgecolor=INK,lw=.38,zorder=4)
    c.set_ylim(-.38,1.02)
    c.set_xticks([0,1,2],["RNA","p-Y","6-site"])
    c.set_yticks([0,.5,1])
    c.set_ylabel("Signal (z)")
    tidy(c)
    channel_key(fig,37.8,64.75,"LEC","#1F9D8B")
    channel_key(fig,50.1,64.75,"Tip-EC","#D6453E")
    d=a[18]
    box(d,71.6,67.2,94.8,83.9)
    d.set(ylim=(-.39,.45),yticks=[-.3,0,.3])
    d.set_ylabel("p-VEGFR3 (z)")
    d.set_xlabel("Tip-EC bin (FLT4 UMI = 0)")
    tidy(d)
    for j,(key,col,ls) in enumerate([("p-Y","#D6453E","-"),("6-site","#2B6CB0","--")]):
        x=70.3+j*11.2
        fig.add_artist(Line2D([x/174,(x+3.2)/174],[1-64.75/225]*2,ls=ls,color=col,lw=1.1,transform=fig.transFigure))
        text(fig,x+3.9,64.75,key,sz=6.5)
    m=views()
    box(a[20],97.2,39.8,172.8,88.3)
    for tx in a[20].texts:tx.set_visible(False)
    text(fig,102.0,38.1,"H&E",bold=True)
    text(fig,137.6,38.1,"Xenium · ccRCC",bold=True)
    channel_key(fig,99.2,85.3,"CD31","#EF2539")
    channel_key(fig,113.4,85.3,"p-VEGFR3","#05B96E")
    channel_key(fig,134.8,85.3,"Overlap","#E3AF14")
    channel_key(fig,152.4,85.3,"Lymphatic","#B839BB")
    scale(a[20].child_axes[1],2000,m["wsi_um"],"2 mm")
    a[21].set_visible(False)
    for k in range(4):
        x=1.3+k*43.17
        tile=fig.add_axes([x/174,1-136.9/225,41.8/174,41.8/225])
        tile.set(xticks=[],yticks=[])
        for spine in tile.spines.values():spine.set_visible(False)
        if k==0:
            text(fig,x+21,93,"H&E · ROI",bold=True,ha="center")
            tile.imshow(m["he_roi"],interpolation="lanczos")
            continue
        if k==1:
            channel_key(fig,x+8,93,"CD31 (kNN)","#EF2539")
            signal=m["cd31_display"]
            order=np.argsort(signal)
            cols=np.stack([.07+signal*.93,.15*(1-signal),.49*(1-signal)],axis=1)
            rx,ry,rw,rh=m["roi_x"],m["roi_y"],m["roi_w"],m["roi_h"]
        elif k==2:
            channel_key(fig,x+3,93,"p-VEGFR3","#04A76C")
            channel_key(fig,x+22,93,"Lymphatic","#BC39AD")
            order,cols,signal=m["channels"][0]
            rx,ry,rw,rh=m["roi_x"],m["roi_y"],m["roi_w"],m["roi_h"]
        else:
            text(fig,x+21,93,"Merged channels",bold=True,ha="center")
            order,cols,signal=m["channels"][1]
            rx,ry,rw,rh=m["roi2_x"],m["roi2_y"],m["roi2_w"],m["roi2_h"]
        tile.set_facecolor("#030610")
        tile.set_xlim(0,rw)
        tile.set_ylim(rh,0)
        tile.set_aspect("equal")
        tile.scatter(rx[order],ry[order],c=cols[order],
                     s=.55+.39*signal[order],lw=0,alpha=.95,rasterized=True)
        scale(tile,100,m["roi_um"],"100 µm")
    box(a[22],10.7,144.3,42.2,174.4)
    a[22].set_xlim(-3.55,2.55)
    tidy(a[22])
    a[22].set_xlabel("Bulk RNA p-Y1230/31 (z)")
    lg=a[22].get_legend()
    if lg:lg.set_bbox_to_anchor((-.16,1.015))
    box(a[23],44,140.6,129.1,161.3)
    for tx in a[23].texts:
        name=tx.get_text().split(" (")[0]
        tx.set_text(name.replace("ANGPT2+ vessel","ANGPT2+"))
    box(a[24],143.7,140.55,172.2,174.4)
    for p in a[24].patches:p.set_visible(False)
    a[24].set_ylim(-.43,5.63)
    for c in a[24].collections:
        if hasattr(c,"get_paths") and c.__class__.__name__.endswith("PolyCollection"):c.set_alpha(.72)

    # Each column is the same tile in all rows. Sort by vessel signal only.
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.stats import rankdata
    # The S21 input belongs to its own source workbook. Read the registered
    # bytes without allowing a second table tracker to replace the Fig7 ledger.
    import hashlib, io
    reg_s21, panels_path = fs._load_panels_registry(prefer_figure="FigS21")
    record = reg_s21.get("FigS21n_FLT4_HE_Tile_Spatial")
    if record is None or record.get("status") != "active":
        raise ValueError("Expected one active FigS21n tile table")
    tile_path = _resolve_tsv(table_root, "FigS21n_FLT4_HE_Tile_Spatial", prefer_figure="FigS21")
    if not tile_path.is_file():
        tile_path = fs._resolve_registered_data_file(
            record["current_file"],
            panels_path,
            figure=record.get("figure", ""),
            data_filename=record.get("data_filename", ""),
            panel_id="FigS21n_FLT4_HE_Tile_Spatial",
        )
    if not tile_path.is_file():
        raise FileNotFoundError(f"Missing FigS21n_FLT4_HE_Tile_Spatial table at {tile_path}")
    payload = tile_path.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    exp_sha = str(record.get("sha256", "")).strip().lower()
    if not exp_sha or not sha.startswith(exp_sha) or sha != "c72b300eb2a9458cf2e5254f8ec9845191080321ca28aa33db82beb13682cfc3":
        raise ValueError("Expected locked v2 tile table")
    tiles = pd.read_csv(io.BytesIO(payload), sep="\t")
    colors=["#DF8525","#0D988B","#D84048"]
    columns=["angio_vessel_z","lymph_z","p_Y1230_31"]
    slides=sorted(tiles.slide_id.unique())
    if len(slides)!=3 or slides[0]!="TCGA-DV-A4W0":
        raise ValueError("Unexpected spatial slide set")
    for i,slide in enumerate(slides):
        block=tiles.loc[tiles.slide_id==slide].sort_values(["angio_vessel_z","tile_id"],kind="stable")
        if len(block)<2 or not block.tile_id.is_unique or not np.isfinite(block[columns]).all().all():
            raise ValueError("Invalid tile identities or non-finite values")
        left=58.9+i*23.65
        for j,(field,col) in enumerate(zip(columns,colors)):
            values=(rankdata(block[field])-1)/(len(block)-1)
            y=164.7+3.1*j
            tile=fig.add_axes([left/174,1-(y+2.71)/225,22.6/174,2.71/225])
            tile.imshow(values[None,:],cmap=LinearSegmentedColormap.from_list(field,["#FAFBFD",col]),
                        vmin=0,vmax=1,interpolation="nearest",aspect="auto")
            tile.set_axis_off()
            if i==0:text(fig,58.2,y+1.4,["Vessel","Lymph","p-Y"][j],ha="right",sz=6.5)
        text(fig,left+11.3,162.9,slide.split("-")[-1],ha="center",sz=6.5)
    text(fig,91.0,176.0,"Within-slide rank · tiles ordered by vessel signal",ha="center",sz=6.5)
