"""Low-level millimeter geometry and typography helpers for fixed-size figure plates.

Provides functions to position Matplotlib axes on a 174 by 225 mm canvas, adjust
vertical extents, place figure-level text and panel tags, standardize spine and
tick styling, and normalize rectangle bar widths. Supports exact, reproducible
alignment of panels during multi-panel figure layout and assembly.
"""
from matplotlib.patches import Rectangle

INK = "#1D304A"
GREY = "#60748F"


def box(ax, x, y, r, b):
    ax.set_position([x/174, 1-b/225, (r-x)/174, (b-y)/225])


def vertical(ax,y,b):
    pos=ax.get_position()
    box(ax,pos.x0*174,y,pos.x1*174,b)


def text(fig,x,y,s,c=INK,bold=False,sz=6.65,ha="left"):
    return fig.text(x/174,1-y/225,s,fontsize=sz,va='center',ha=ha,
                    color=c,weight='bold' if bold else 'normal')


def tags(fig,coordinates):
    for t in list(fig.texts):
        if t.get_text() in coordinates:
            x,y=coordinates[t.get_text()]
            t.set_position((x/174,1-y/225))
            t.set_color("#111E32")
        else:
            t.remove()


def tidy(a):
    a.spines[["right","top"]].set_visible(False)
    for sp in a.spines.values():
        sp.set_linewidth(.5)
        sp.set_color(INK)
    a.tick_params(labelsize=6.55,length=1.8,width=.45,pad=1.35,colors=INK)
    a.xaxis.label.set_size(6.7)
    a.yaxis.label.set_size(6.7)
    a.xaxis.labelpad=1.2
    a.yaxis.labelpad=1.2


def width(ax,span,horizontal=False):
    for bar in ax.patches:
        if isinstance(bar,Rectangle):
            if horizontal:
                bar.set_y(bar.get_y()+(bar.get_height()-span)/2)
                bar.set_height(span)
            else:
                bar.set_x(bar.get_x()+(bar.get_width()-span)/2)
                bar.set_width(span)
