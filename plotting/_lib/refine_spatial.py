"""
Spatial registration and layout refinement module for Figure 4 tissue analyses. Plots
vector phospho-UMAP embeddings, paired cell-state replication contrasts, QuRIE-seq
epitope correlations, registered GBM and breast cancer multi-modal tissue tiles, and
Xenium CD8A versus ZAP70 zoomed insets with scale bars. Demonstrates direct spatial
correspondence between inferred signaling activity and measured tumor-microenvironment
protein markers.
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


def ink(value):
    return chr(35) + value


DARK = ink("26374E")
BLUE = ink("3565A2")
MEASURED = ink("006D72")
MODEL = ink("BD2050")
BG = ink("0B1026")
PALETTE = LinearSegmentedColormap.from_list(
    "spatial", [(a, ink(b)) for a,b in [
    (0,"0B1026"),(.22,"323897"),(.46,"AA1C97"),(.68,"E13167"),
    (.86,"FF8140"),(1,"FFF59F")]], N=256)


def text(fig,x,y,value,color=DARK,bold=False,ha="center",size=6.6):
    return fig.text(x/174,1-y/225,value,color=color,ha=ha,va="center",
                    fontsize=size,fontweight="bold" if bold else "normal")


def place(axis,x,y,w,h):
    axis.set_position([x/174,1-(y+h)/225,w/174,h/225])


def panel(fig,x,y,w,h):
    ax=fig.add_axes([x/174,1-(y+h)/225,w/174,h/225])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def bar(fig,x,y,w,title,color=DARK,dash=False):
    fig.add_artist(Line2D([x/174,(x+w)/174],[1-y/225]*2,transform=fig.transFigure,
                    lw=.8 if dash else 1.45,ls="--" if dash else "-",solid_capstyle="butt",color=color))
    text(fig,x+w+.8,y,title,color=color,ha="left")


def focus(fig,ax,table_root):
    base=table_root.parents[2]/"special/fig4_spatial/cache"
    meta_p=base/"xenium_roi_iso_meta.json"
    npz_p=base/"xenium_ccrcc_45um_he_vs_27ab.npz"
    roi_img_p=base/"xenium_roi_iso_7553_6924_he.png"
    if not ax.images or not (meta_p.is_file() and npz_p.is_file() and roi_img_p.is_file()):
        return
    meta=json.loads(meta_p.read_text())
    x0,x1,y0,y1=[meta[k] for k in ("x0","x1","y0","y1")]
    with np.load(npz_p,allow_pickle=False) as z:
        xy=z["txy"].astype(float)
        ab=z["P_sm"][:,z["p_names"].tolist().index("CD8A")].astype(float)
        he=z["Ecal_sm"][:,z["k_names"].tolist().index("ZAP70")].astype(float)
    x,y=xy.T
    keep=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
    if not keep.any():
        raise ValueError("Empty red-box ROI")
    section_width=np.ptp(x)*1.06
    section_height=section_width*28.4/18.1
    left=x.min()-.03*np.ptp(x)
    top=(y.min()+y.max()-section_height)/2
    raw=np.asarray(ax.images[0].get_array())
    h,w=raw.shape[:2]
    ax.set_visible(False)
    tile_w=15.55
    tile_h=tile_w*28.4/18.1
    unit=tile_w/section_width
    zoom_h=6.50
    zoom_w=zoom_h*(x1-x0)/(y1-y0)
    roi_image=Image.open(roi_img_p).convert("RGB")
    for i,(title,col) in enumerate([("H&E",DARK),("CD8A protein",MEASURED),("H&E → ZAP70",MODEL)]):
        tx=76.8+i*(tile_w+1.18)
        ty=113.35
        sub=panel(fig,tx,ty,tile_w,tile_h)
        src_x=.35+i*19.1
        src_y=3.8
        sub.imshow(raw,extent=[0,57,39.8,0],interpolation="lanczos")
        sub.set_xlim(src_x,src_x+18.1)
        sub.set_ylim(src_y+28.4,src_y)
        sub.text(.05,.94,["H&E","CD8A","ZAP70"][i],va="center",ha="left",
                 fontsize=6.55,fontweight="bold",color="white" if i else DARK,
                 transform=sub.transAxes,zorder=10)
        if i:
            sub.add_patch(Rectangle((src_x+(x0-left)*18.1/section_width,
                               3.8+(y0-top)*28.4/section_height),
                               (x1-x0)*18.1/section_width,(y1-y0)*28.4/section_height,
                               facecolor="none",edgecolor=ink("FF555B"),linewidth=.8))
        zx=tx+tile_w-zoom_w-.35
        zy=ty+tile_h-zoom_h-.4
        zoom=panel(fig,zx,zy,zoom_w,zoom_h)
        if not i:
            zoom.imshow(roi_image,extent=(x0,x1,y1,y0),interpolation="lanczos")
        else:
            signal=(ab,he)[i-1]
            norm=(signal-np.nanmean(signal))/(np.nanstd(signal)+1e-6)
            cols=PALETTE(np.clip((norm[keep]+.75)/3.,0.,1.)**.92)
            theta=np.arange(6)*np.pi/3+np.pi/6
            offsets=31.5*.98*np.column_stack((np.cos(theta),np.sin(theta)))
            zoom.set_facecolor(BG)
            zoom.add_collection(PolyCollection(xy[keep,None,:]+offsets,facecolors=cols,
                                                lw=0,edgecolors="none",rasterized=True))
        zoom.set_xlim(x0,x1)
        zoom.set_ylim(y1,y0)
        zoom.set_aspect("equal")
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_color("white" if i else DARK)
            spine.set_linewidth(.55)
        if i==0:
            bar(fig,tx+.6,ty+tile_h-1.45,2000*unit,"2 mm",DARK)
        elif i==1:
            text(fig,tx+5.25,ty+tile_h-2.6,"500 μm","white")
            length=500*zoom_w/(x1-x0)
            fig.add_artist(Line2D([(tx+5.25-length/2)/174,(tx+5.25+length/2)/174],[1-(ty+tile_h-.85)/225]*2,transform=fig.transFigure,color="white",lw=1.25,solid_capstyle="butt"))
INK_RED=ink("C5303D")


def registered_detail(ax,table_root):
    """Show the identical antigen-defined field across all three assays."""
    from scipy.spatial import cKDTree
    cache=table_root.parents[2]/"special/fig4_spatial/cache"
    npz_p=cache/"gbm_cytassist_5756_ab_vs_scp.npz"
    if not ax.images or not npz_p.is_file():
        return
    with np.load(npz_p,allow_pickle=False) as z:
        pts=z["coords_px"].astype(float)
        measured=z["ab_ptprc"].astype(float)
        units=float(z["ppmm"][0])
    extent=np.ptp(pts,axis=0)*1.06
    w=max(extent[0],extent[1]*33.4/34.4)
    h=w*34.4/33.4
    origin=(pts.min(axis=0)+pts.max(axis=0))*.5-[w/2,h/2]
    norm=(pts-origin)*33.4/w
    distance,neighbors=cKDTree(pts).query(pts,k=40)
    eligible=distance[:,-1]<np.quantile(distance[:,-1],.8)
    k=np.argmax(np.where(eligible,measured[neighbors].mean(axis=1),-np.inf))
    x,y=norm[k]
    side=units/w*33.4*.8
    tile_w=5.65
    corner=(27.35,28.32)
    if np.any((norm[:,0]>corner[0]-.35)&(norm[:,1]>corner[1]-.35)):
        raise RuntimeError("GBM inset intersects tissue")
    array=np.asarray(ax.images[0].get_array())
    frame=ink("70F9FF")
    for j in range(3):
        start=.2+35.3*j
        x0=start+x-.5*side
        y0=3.8+y-.5*side
        ax.add_patch(Rectangle((x0,y0),side,side,edgecolor=frame,linewidth=.68,fc="none",zorder=10))
        zoom=ax.inset_axes([start+corner[0],3.8+corner[1],tile_w,tile_w],transform=ax.transData,zorder=10)
        zoom.imshow(array,extent=(0,104.5,44.8,0),interpolation="nearest")
        zoom.set_xlim(x0,x0+side)
        zoom.set_ylim(y0+side,y0)
        zoom.set_xticks([])
        zoom.set_yticks([])
        for spine in zoom.spines.values():
            spine.set_color(frame)
            spine.set_linewidth(.53)


def caption(ax,label,light=False):
    ax.text(.045,.963,label,transform=ax.transAxes,color=DARK if light else "white",
            va="center",ha="left",fontsize=6.55,fontweight="bold",zorder=15)

def tissue_maps(fig,a,table_root):
    gbm=a[10]
    if gbm.images:
        registered_detail(gbm,table_root)
        if len(gbm.patches)>=3:
            arr=np.asarray(gbm.images[0].get_array())
            gbm.set_visible(False)
            for i,name in enumerate(["CD45 protein","PTPRC mRNA","SCP2000 · PTPRC"]):
                x=5.4+i*36.1
                tile=panel(fig,x,40.8,35.1,39.93)
                tile.set_facecolor(BG)
                sx=.2+35.3*i
                tile.imshow(arr,extent=(0,104.5,44.8,0),interpolation="lanczos")
                tile.images[0].set_clip_path(Rectangle((sx,3.95),33.4,34.1,transform=tile.transData))
                tile.set_xlim(sx,sx+33.4);tile.set_ylim(39.8,1.8)
                caption(tile,name)
                box=gbm.patches[i]
                x0,y0=box.get_xy();side=box.get_width()
                tile.add_patch(Rectangle((x0,y0),side,side,edgecolor="#70F9FF",fc="none",lw=.6))
                roi=tile.inset_axes([.815,.070,.171,.150])
                roi.imshow(arr,extent=(0,104.5,44.8,0),interpolation="nearest")
                roi.set_xlim(x0,x0+side);roi.set_ylim(y0+side,y0)
                roi.set_xticks([]);roi.set_yticks([])
                for sp in roi.spines.values():
                    sp.set_visible(True);sp.set_linewidth(.45);sp.set_color("#70F9FF")
                if i==0:
                    bar(fig,x+1.25,79.35,3.829678*35.1/33.4,"1 mm",color="white")
                    text(fig,x+30,79.35,"GBM","white",True)
                elif i==1:
                    bar(fig,x+1.25,79.35,4,"CD45+",color="white",dash=True)
                else:
                    sc=panel(fig,x+9,78.76,17,1.15)
                    sc.imshow(arr,extent=(0,104.5,44.8,0),aspect="auto")
                    sc.set_xlim(80.5,98);sc.set_ylim(42.4,40.8)
                    text(fig,x+4.4,79.35,"Z −1","white");text(fig,x+29,79.35,"+2","white")
    if a[22].images:
        arr=np.asarray(a[22].images[0].get_array())
        a[22].set_visible(False)
        for i,name in enumerate(["Breast IF","EPCAM protein","FGFR1 mRNA","Inferred p-FRS2"]):
            x=5.4+i*42;y=82.15
            ax=panel(fig,x,y,40.9,25.55)
            ax.set_facecolor(BG)
            sx=.29+i%2*28.84;sy=3.22+i//2*16.37
            ax.imshow(arr,extent=(0,57,39.8,0),interpolation="lanczos")
            ax.images[0].set_clip_path(Rectangle((sx,sy+.09),27.45,12.82,transform=ax.transData))
            ax.set_xlim(sx,sx+27.45);ax.set_ylim(sy+14.8,sy-2.35)
            ax.text(.04,.932,name,color="white",fontsize=6.5,fontweight="bold",transform=ax.transAxes,va="center")
            if i==0:bar(fig,x+1,y+24.0,6.3363*40.9/27.45,"500 μm",color="white")
            if i==1:bar(fig,x+1,y+24.0,5,"EPCAM+",color="white",dash=True)

def refine(fig,table_root):
    a=fig.axes[:]
    tags={t.get_text():t for t in fig.texts if t.get_text() in list("ABCDEFGHIJKLMN")}
    for key,x,y in [("A",1.5,.6),("B",1.5,40.5),("C",114,40.5),("D",1.5,82.0),
                   ("E",1.5,109.35),("F",42.6,109.35),("G",72.3,109.35),("H",128.4,109.35),
                   ("I",1.5,151.0),("J",91.45,151.0),("K",1.5,183.1),("L",40,183.1),("M",77,183.1),("N",118,183.1)]:
        if key in tags:
            tags[key].set_position((x/174,1-y/225))
    import matplotlib.patheffects as pe
    uax,rep,qa=a[:3]
    lg=panel(fig,66,.6,61.5,4.5)
    a=[None]*10+a[3:]
    u=pd.read_csv(table_root/'A1_phospho_umap.tsv',sep='\t')
    place(uax,1.6,1.5,39,39)
    uax.set_xlim(-13.4,21.3);uax.set_ylim(-12.6,22.1)
    uax.set_aspect('equal')
    text(fig,7,1.95,'Phospho UMAP',bold=True,ha='left')
    palette=dict(zip(u.subclass,u.color))
    for j,l in enumerate(['Tumor','Epithelial','Fibroblast','Endothelial','Myeloid','T/NK','B/plasma','Other']):
        x=42.1;y=5.8+3.87*j
        fig.add_artist(Line2D([x/174],[1-y/225],transform=fig.transFigure,marker='o',ls='none',mfc=palette[l],mec='none',ms=4.4))
        text(fig,x+1.9,y,l,ha='left',size=6.55)
    # Keep all states as vector points in PDF and SVG.
    uax.set_rasterization_zorder(None)
    for points in uax.collections:
        points.set_rasterized(False)
    for label,x,y in [('Cytotoxic',12.85,13.8),('Macrophage',-4.2,15.95),('Myofibroblast',-6.25,9.05)]:
        txt=uax.text(x,y,label,ha='center',va='center',fontsize=6.5,zorder=8,color='#132134')
        txt.set_path_effects([pe.withStroke(linewidth=1.75,foreground='white')])
    place(rep,68.6,6.8,57.9,25.7)
    place(lg,66,.6,61.5,4.5)
    rep.tick_params(axis='x',labelrotation=0,pad=1.7,length=1.2)
    rep.set_xticks(range(3), [
        'Cytotoxic T/NK\nvs naive T',
        'Macrophage\nvs monocyte',
        'Myofibroblast\nvs fibroblast',
    ], fontsize=6.75, ha='center', multialignment='center', linespacing=1.12)
    data=pd.read_csv(table_root/'A2_replication.tsv',sep='\t')
    from matplotlib.collections import PathCollection
    data=data[data.group.isin(['T/NK','Myeloid','Stromal'])]
    groups=list(data.groupby(['group','subgroup'],sort=False))
    scat=[s for s in rep.collections if isinstance(s,PathCollection)]
    assert len(scat)==len(groups)
    for gi in range(3):
        coords=[]
        for k in range(2):
            idx=2*gi+k;pts=scat[idx];vals=groups[idx][1]
            pts.set_sizes([5.8]);pts.set_rasterized(False)
            off=pts.get_offsets();coord=gi+(-1 if k==0 else 1)*.21
            pts.set_offsets(off);coords.append(off)
            rep.scatter(coord,vals.pooled.iloc[0],marker='D',s=14,facecolor=vals.color.iloc[0],edgecolor=DARK,lw=.56,zorder=6)
        for v,w in zip(*coords):
            rep.plot([v[0],w[0]],[v[1],w[1]],color='#506579',lw=.33,alpha=.38,zorder=1.8)
    rep.get_legend().remove()
    lg.legend(handles=[Line2D([],[],marker='o',ms=4,ls='none',color=c,label=l) for l,c in [('SCP2000','#1856A2'),('mRNA','#28A184')]]+[Line2D([],[],marker='D',ms=3.6,ls='none',mec=DARK,mfc='white',label='Pooled')],loc='center',ncol=3,frameon=False,fontsize=6.5,handlelength=.85,columnspacing=.8,handletextpad=.32)
    place(qa,142,3.65,29.25,29.25)
    qa.set_aspect('equal')
    qa.tick_params(pad=1.3)
    qa.tick_params(axis='x',labelsize=6.9,pad=1.6)
    qa.set_xlabel('mRNA r',labelpad=1.9,fontsize=7.2)
    qa.set_ylabel('SCP2000 r',labelpad=.8,fontsize=6.5)
    text(fig,156.8,1.55,'QuRIE-seq',bold=True)
    for line in qa.lines[:2]:
        line.set_color('#CAD2DC');line.set_linewidth(.4)
    qa.collections[0].set_facecolor('#437EB7')
    qa.collections[0].set_edgecolor('#FFFFFF')
    qr=pd.read_csv(table_root/'A3_QuRIE.tsv',sep='\t')
    for lab,(x,y) in {'p-S6':(-.50,.69),'p-p38':(-.46,.26),'p-Akt':(.12,.68),'p-Erk1/2':(.50,.16)}.items():
        row=qr[qr.epitope==lab].iloc[0]
        qa.scatter(row.x,row.y,s=15,color='#D3334A',edgecolor='white',lw=.45,zorder=5)
        qa.annotate(lab,(row.x,row.y),xytext=(x,y),ha='center',va='center',color='#B72440',fontsize=6.5,arrowprops=dict(arrowstyle='-',color='#B72440',lw=.5),zorder=6)
    from scipy.stats import wilcoxon as _wilc
    _w = int((qr.y > qr.x).sum()); _n = len(qr); _p = float(_wilc(qr.y, qr.x, alternative='two-sided').pvalue)
    _ptxt = '9.8×10⁻⁴' if abs(_p - 0.0009765625) < 1e-6 else f'{_p:.2g}'
    qa.text(0.42,-0.50,f'{_w}/{_n}\nP = {_ptxt}',ha='center',va='center',fontsize=6.5,color='#222831',zorder=6)
    tissue_maps(fig,a,table_root)
    a[23].set_visible(False)
    for i in range(5):
        x=121.7+i*10.4
        place(a[11+2*i],x,44.1,9.45,2.85)
        for patch in a[11+2*i].patches:patch.set_visible(False)
        place(a[12+2*i],x,47.55,9.45,26.8)
        a[12+2*i].set_xlim(-.39,2.39)
        a[12+2*i].yaxis.labelpad=.5
    a[16].set_xlabel("")
    place(a[21],118,40.45,53.9,3.15)
    for t in a[21].get_legend().get_texts():
        if t.get_text()=="SCP":t.set_text("SCP2000")
    text(fig,147,79.7,"C  core     M  margin     S  stroma")
    text(fig,15.3,110.9,"Discordant (20/62)",ink("C63232"),True)
    text(fig,30.3,110.9,"Tumor",BLUE,True)
    text(fig,38.2,110.9,"TME",MEASURED,True)
    place(a[24],11.4,113.35,27.4,24.40)
    a[24].set_ylabel("SCP2000 AUROC − 0.5",fontsize=6.5,labelpad=1)
    a[24].set_xlabel("mRNA AUROC − 0.5",fontsize=6.5,labelpad=1)
    for dots in a[24].collections[:3]:dots.set_sizes([9])
    place(a[25],51.2,113.35,19.1,24.40)
    a[25].set_ylim(-.61,.96)
    a[25].set_yticks([-.50,0,.5],["−0.5","0","0.5"])
    a[25].set_ylabel("ccRCC MS r",fontsize=6.5,labelpad=.6)
    a[25].set_xticks([0,1,2],["Raw","−EC","−Str."],rotation=0)
    for t in a[25].texts:
        t.set_ha("center")
        t.set_position((1,{"p-FRS2":.578,"PROGENy":.162,"mRNA":-.496}[t.get_text()]))
    text(fig,60,110.9,"FGFR1 → FRS2",bold=True)
    focus(fig,a[26],table_root)
    # Rotate the master geometry into horizontal rows so all five method labels fit.
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import Affine2D
    ax=a[27]
    a[28].set_visible(False)
    place(ax,151.5,113.35,20.4,24.40)
    flip=Affine2D.from_values(0,1,1,0,0,0)+ax.transData
    for l in ax.lines:
        u,v=l.get_data()
        if l.get_transform()==ax.transData:
            l.set_data(v,u)
        else:
            l.set_visible(False)
    for patch in ax.patches:
        if isinstance(patch,Rectangle):
            patch.set_transform(flip)
        else:
            patch.set_visible(False)
    for c in ax.collections:
        c.set_rasterized(False)
        if isinstance(c,PathCollection):
            c.set_offsets(c.get_offsets()[:,::-1])
            c.set_sizes([2.25])
        else:
            c.set_transform(flip)
    ax.set_rasterization_zorder(None)
    ax.set_xlim(-.32,.57)
    ax.set_ylim(4.55,-.55)
    ax.set_xticks([-.2,0,.2,.4],['−0.2','0','0.2','0.4'],fontsize=6.5)
    ax.set_yticks(range(5),['Bulk RNA → total','H&E → adj. phospho','H&E → total phospho','H&E → parent RNA','H&E → 377-gene panel'],fontsize=6.5)
    ax.tick_params(axis='y',pad=2.4,length=0)
    ax.tick_params(axis='x',pad=1,length=1.6)
    ax.axvline(0,color='#8291A5',lw=.5,ls='--',zorder=1)
    ax.set_ylabel('')
    ax.set_xlabel('MS correlation (r)',fontsize=6.5,labelpad=1.2)
    for k in "IJKLMN":
        if k in tags:
            tags[k].remove()
