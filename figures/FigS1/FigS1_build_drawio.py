"""Build the Supplementary Figure 1 draw.io XML schematic of the SCP2000 model architecture.

Generates vector diagram cells detailing the transcriptome sample encoder, site content tower, intra-protein three-dimensional distance-biased attention, delta-FiLM conditioning, mean-divergence split, parent-protein baseline, and synthesis readout heads. This diagram documents the structural design linking transcriptomic inputs to site-level phosphorylation predictions.
"""
import os
import sys
from pathlib import Path
from xml.sax.saxutils import escape
V = sys.argv[1] if len(sys.argv) > 1 else 'v1'
_out_dir = os.environ.get('FS_OUT_DIR', '').strip()
OUT = (Path(_out_dir) if _out_dir else Path(__file__).parent) / 'FigS1.drawio'
OUT.parent.mkdir(parents=True, exist_ok=True)

FONT = 'Arial'
BLUE, TEAL, GREEN, GLT, YEL, GREY, LAV, PEACH = '#CFE2F3', '#CDE5E2', '#D5E8C9', '#E6F0DE', '#F5F2C2', '#EBEBEB', '#DCD3E8', '#F7DFCB'
INK, LINE = '#222222', '#555555'
FS = float(os.environ.get('FS', '').strip() or '1.3')
fz = lambda v: round(v * FS, 1)
cells, n = [], [0]


def nid():
    n[0] += 1; return f'c{n[0]}'


def B(x, y, w, h, lab, fill, fs=13, bold=False, vid=None):
    i = vid or nid()
    st = f'rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=none;fontFamily={FONT};fontSize={fz(fs)};fontColor={INK};spacing=1;' + ('fontStyle=1;' if bold else '')
    cells.append(f'<mxCell id="{i}" value="{escape(lab)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def T(x, y, w, h, lab, fs=12, align='left', bold=False, color=INK, rot=0):
    i = nid()
    st = f'text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;fontFamily={FONT};fontSize={fz(fs)};fontColor={color};spacing=0;' + ('fontStyle=1;' if bold else '') + (f'rotation={rot};' if rot else '')
    cells.append(f'<mxCell id="{i}" value="{escape(lab)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def P(x, y, w, h, title, fill):
    i = nid()
    st = (f'swimlane;html=1;rounded=1;arcSize=4;startSize=30;fillColor={fill};swimlaneFillColor=#FFFFFF;strokeColor={fill};strokeWidth=1.5;'
          f'fontFamily={FONT};fontSize={fz(15)};fontStyle=1;fontColor={INK};swimlaneLine=0;collapsible=0;')
    cells.append(f'<mxCell id="{i}" value="{escape(title)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def O(cx, cy, sym='+'):
    i = nid()
    st = f'ellipse;html=1;fillColor=#FFFFFF;strokeColor={LINE};strokeWidth=1;fontFamily={FONT};fontSize=12;fontColor={INK};spacing=0;spacingTop=-2;'
    cells.append(f'<mxCell id="{i}" value="{sym}" style="{st}" vertex="1" parent="1"><mxGeometry x="{cx - 8}" y="{cy - 8}" width="16" height="16" as="geometry"/></mxCell>')
    return i


def E(s=None, t=None, pts=(), sp=None, tp=None, arrow=True, dashed=False, ex=None, en=None):
    i = nid()
    st = f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={LINE};strokeWidth=1.4;endSize=6;' + \
         ('endArrow=block;endFill=1;' if arrow else 'endArrow=none;') + ('dashed=1;' if dashed else '')
    if ex: st += f'exitX={ex[0]};exitY={ex[1]};exitDx=0;exitDy=0;'
    if en: st += f'entryX={en[0]};entryY={en[1]};entryDx=0;entryDy=0;'
    a = (f' source="{s}"' if s else '') + (f' target="{t}"' if t else '')
    g = ''.join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
    g = f'<Array as="points">{g}</Array>' if pts else ''
    g += (f'<mxPoint x="{sp[0]}" y="{sp[1]}" as="sourcePoint"/>' if sp else '') + (f'<mxPoint x="{tp[0]}" y="{tp[1]}" as="targetPoint"/>' if tp else '')
    cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1"{a}><mxGeometry relative="1" as="geometry">{g}</mxGeometry></mxCell>')
    return i


def it(s): return f'<i>{s}</i>'


SH = lambda s: f'Shape ({s})'
S_, Np = it('S'), it('N') + '<sub>p</sub>'
eb, dcb, ub, dub = it('e') + '<sub>b</sub>', 'Δ' + it('c') + '<sub>b</sub>', it('u') + '<sub>b</sub>', 'Δ' + it('u') + '<sub>b</sub>'
Lst, dL = it('L') + '<sub>static</sub>', 'Δ' + it('L') + '<sub>b,s</sub>'
Fp, Ds, Yh = it('F') + '<sub>parent</sub>', it('D') + '<sub>site</sub>', it('Ŷ') + '<sub>b,s</sub>'


# ---------------- panel titles ----------------
T(4, 4, 490, 28, '<b>a</b>&nbsp;&nbsp;SCP2000 model overview', fs=15)
T(522, 4, 860, 28, '<b>b</b>&nbsp;&nbsp;Detailed diagrams for key model components', fs=15)
R1Y, R1H, R2Y, R2H, R3Y, R3H = 40, 470, 522, 285, 819, 272
C = [(520, 270), (800, 300), (1110, 270)]
pb = [P(C[0][0], R1Y, C[0][1], R1H, 'Sample encoder', TEAL), P(C[1][0], R1Y, C[1][1], R1H, 'Site content tower', GREEN), P(C[2][0], R1Y, C[2][1], R1H, 'Intra-protein 3D attention', YEL),
      P(C[0][0], R2Y, C[0][1], R2H, 'Zero-initialized ΔFiLM', PEACH), P(C[1][0], R2Y, C[1][1], R2H, 'Mean–divergence split', GREEN), P(C[2][0], R2Y, C[2][1], R2H, 'Parent-protein baseline', BLUE),
      P(520, R3Y, 580, R3H, 'Site deviation synthesis', TEAL), P(1110, R3Y, 270, R3H, 'Readout', LAV)]

# ---------------- a: overview ----------------
LX, LW, RX, RW = 22, 200, 282, 212
lc, rc = LX + LW // 2, RX + RW // 2
BF, LF = 12, 10.5
T(LX - 10, 40, LW + 20, 22, '<b>Input:</b> transcriptome', fs=12.5, align='center')
T(RX - 10, 40, RW + 20, 22, '<b>Input:</b> site catalogue', fs=12.5, align='center')
E(sp=(lc, 64), tp=(lc, 110)); T(lc + 6, 72, 110, 30, SH('19,938'), fs=LF)
L1 = B(LX, 110, LW, 32, 'Gene vocabulary mask', GREY, fs=BF)
L2 = B(LX, 190, LW, 32, 'Biological priors', GREY, fs=BF)
E(L1, L2); T(lc + 6, 151, 110, 30, SH('18,655'), fs=LF)
L3 = B(LX, 285, LW, 40, 'Sample encoder', TEAL, fs=BF)
E(L2, L3); T(lc + 6, 226, 126, 56, 'Shape (18,655)<br>+ 339 + 10,589', fs=LF)
L4 = B(LX, 395, LW, 32, 'Program heads', TEAL, fs=BF)
E(L3, L4); T(lc + 6, 332, 90, 56, eb + '<br>' + SH('256'), fs=LF)
T(lc + 6, 434, 90, 50, ub + ', ' + dub + '<br>' + SH('64'), fs=LF)
ys = [110, 190, 270, 350, 430, 510, 590, 670]
labs = [('Site content tower', GREEN), ('Protein-context gate', GREEN), ('ΔFiLM', PEACH), ('Intra-protein attention', YEL),
        ('ΔFiLM', PEACH), ('Program loadings', GREEN), ('Mean–divergence split', GREEN), ('ΔFiLM', PEACH)]
R = [B(RX, y, RW, 32, l, f, fs=BF) for y, (l, f) in zip(ys, labs)]
for a_, b_ in zip(R, R[1:]):
    E(a_, b_)
E(sp=(rc, 64), tp=(rc, 110)); T(rc + 6, 72, 110, 30, SH(S_ + ', 1,781'), fs=LF)
for k, lab in [(0, SH(S_ + ', 128')), (3, SH(S_ + ', 128')), (5, SH(S_ + ', 64')), (6, Lst)]:
    T(rc + 6, ys[k] + 36, 110, 40, lab, fs=LF)
R9 = B(RX, 775, RW, 40, 'Site deviation synthesis', TEAL, fs=BF)
E(R[7], R9); T(rc + 6, 706, 110, 64, Lst + ', ' + dL + '<br>' + SH(S_ + ', 64'), fs=LF)
BX = 252
E(L3, R[2], pts=[(BX, 305), (BX, 286)], ex=(1, .5), en=(0, .5))
E(sp=(BX, 286), tp=(RX, 446), pts=[(BX, 446)])
E(sp=(BX, 446), tp=(RX, 686), pts=[(BX, 686)])
T(LX + LW + 2, 312, 28, 22, dcb, fs=LF, align='left')
E(L4, R9, pts=[(lc, 795)], ex=(.5, 1), en=(0, .5))
L5 = B(LX, 884, LW, 32, 'Parent-protein baseline', BLUE, fs=BF)
E(L2, L5, pts=[(10, 206), (10, 900)], ex=(0, .5), en=(0, .5))
s1 = O(rc, 900)
E(R9, s1); T(rc + 6, 822, 100, 50, Ds + '<br>' + SH(S_), fs=LF)
E(L5, s1, ex=(1, .5)); T(LX + LW + 6, 870, 60, 26, Fp, fs=LF, align='left')
T(rc + 12, 908, 90, 46, Yh + '<br>' + SH(S_), fs=LF)
E(s1, None, tp=(rc, 975), arrow=False, ex=(.5, 1))
heads = ['Site phosphorylation', 'Stoichiometry', 'Kinase &amp; phosphatase', 'Confidence tier']
hx = [12, 134, 256, 378]
E(sp=(hx[0] + 56, 975), tp=(hx[-1] + 56, 975), arrow=False)
for x, h in zip(hx, heads):
    hb = B(x, 995, 112, 46, h, LAV, fs=10.5)
    E(None, hb, sp=(x + 56, 975))
T(12, 1048, 478, 24, 'Downstream readouts', fs=12.5, align='center')

# ---------------- b1 sample encoder (3 parallel branches -> merge 512->256) ----------------
ox, oy = 520, R1Y
s_in = [
    (ox + 8,   'Expression<br>(18,655)', BLUE),
    (ox + 94,  'Pathways<br>(339)',      GREY),
    (ox + 180, 'Complexes<br>(10,589)',  GREY),
]
s_mlps = []
for sx, slab, scol in s_in:
    sb = B(sx, oy + 42, 82, 46, slab, scol, fs=9.0)
    sm = B(sx, oy + 114, 82, 62, 'Norm · Lin<br>GeLU · Lin<br>+ skip', BLUE, fs=8.5)
    E(sb, sm)
    s_mlps.append(sm)
mx = ox + 135
mg = B(mx - 86, oy + 210, 172, 34, 'Gated merge (512→256)', GREY, fs=9.5)
for sm, en_x in zip(s_mlps, [0.18, 0.50, 0.82]):
    E(sm, mg, ex=(.5, 1), en=(en_x, 0))
on = B(mx - 70, oy + 276, 140, 28, 'Output Norm', GREY, fs=10.5)
E(mg, on)
T(mx + 6, oy + 314, 120, 28, eb + ', ' + SH('256'), fs=10)
an = B(mx - 70, oy + 356, 140, 30, 'Subtract anchor', GREY, fs=10.5)
E(on, an)
T(ox + 4, oy + 324, 62, 36, 'Tissue or<br>lineage', fs=9.5)
E(sp=(ox + 8, oy + 371), tp=(mx - 70, oy + 371))
E(sp=(mx, oy + 386), tp=(mx, oy + R1H - 6))
T(mx + 6, oy + 412, 120, 28, dcb + ', ' + SH('256'), fs=10)

# ---------------- b2 site content tower (v2 UnifiedSiteTower: local + 0.55 intra + tanh parent gate + 0.30 cross) ----------------
ox, oy = 800, R1Y
BUS = ox + 286
f_box = B(ox + 10, oy + 38, 280, 74,
          '<b>Site features (1,781 dims)</b><br>'
          'ESM-2 (1,280) · Kinase motifs (404)<br>'
          '3D env &amp; topo (63) · AF geom (27) · ΔLLR (7)', GLT, fs=8.8)
lb = B(ox + 10, oy + 136, 128, 50, 'Local branch<br>LN·Lin·GeLU·Lin', GREY, fs=8.8)
ib = B(ox + 150, oy + 136, 128, 50, 'Intra branch<br>(within-protein −μ)', GREY, fs=8.5)
E(f_box, lb, ex=(.26, 1), en=(.5, 0))
E(f_box, ib, ex=(.74, 1), en=(.5, 0))
s3 = O(ox + 144, oy + 216, '+')
E(lb, s3, pts=[(ox + 74, oy + 216)], ex=(.5, 1), en=(0, .5))
E(ib, s3, pts=[(ox + 214, oy + 216)], ex=(.5, 1), en=(1, .5))
T(ox + 218, oy + 190, 56, 18, '× 0.55', fs=9.0)
T(ox + 154, oy + 220, 120, 20, 'loc, ' + SH(S_ + ', 128'), fs=9.5)

pc = B(ox + 10, oy + 258, 122, 46, 'Parent context<br>(3,008: seq + cov)', GLT, fs=8.8)
pb_ = B(ox + 144, oy + 264, 122, 34, 'Parent branch (128)', GREY, fs=8.8)
E(pc, pb_)
pg = B(ox + 10, oy + 324, 122, 34, '0.35 · tanh(gate)', GREY, fs=9.0)
cb = B(ox + 144, oy + 324, 122, 34, '0.30 · Cross MLP', BLUE, fs=9.0)
E(pb_, pg, ex=(.3, 1), en=(.5, 0))
E(pb_, cb, ex=(.7, 1), en=(.5, 0))
s4 = O(ox + 144, oy + 388, '+')
E(s3, s4, pts=[(ox + 286, oy + 216), (ox + 286, oy + 388)], ex=(1, .5), en=(1, .5))
E(pg, s4, pts=[(ox + 71, oy + 388)], ex=(.5, 1), en=(0, .5))
E(cb, s4, pts=[(ox + 205, oy + 368), (ox + 144, oy + 368)], ex=(.5, 1), en=(.5, 0))
sn = B(ox + 84, oy + 414, 120, 26, 'LayerNorm', GREY, fs=10.0)
E(s4, sn)
E(sp=(ox + 144, oy + 440), tp=(ox + 144, oy + R1H - 6))
T(ox + 152, oy + 444, 130, 18, SH(S_ + ', 128'), fs=9.5)

# ---------------- b3 intra-protein attention ----------------
ox, oy = 1110, R1Y
T(ox + 4, oy + 36, 158, 36, 'Sites of one protein<br>' + SH(Np + ', 128'), fs=10, align='center')
T(ox + 166, oy + 36, 100, 36, 'AlphaFold<br>distances ' + it('d') + '<sub>ij</sub>', fs=10, align='center')
qx = [ox + 10, ox + 62, ox + 114]
E(sp=(ox + 83, oy + 74), tp=(ox + 83, oy + 90), arrow=False)
E(sp=(qx[0] + 24, oy + 90), tp=(qx[2] + 24, oy + 90), arrow=False)
qs = []
for x, l in zip(qx, ['q', 'k', 'v']):
    q = B(x, oy + 108, 48, 26, 'Linear', BLUE, fs=9.5)
    E(None, q, sp=(x + 24, oy + 90))
    T(x + 28, oy + 138, 16, 18, it(l), fs=10)
    qs.append(q)
db = B(ox + 166, oy + 82, 98, 92, 'Distance bias ' + it('B') + '<sub>ij</sub><br>softplus(λ<sub>d</sub>) ·<br>max(0, 1 −<br>' + it('d') + '<sub>ij</sub> / 12 Å)', YEL, fs=9.5)
E(sp=(ox + 215, oy + 74), tp=(ox + 215, oy + 82))
at = B(ox + 10, oy + 222, 254, 54, 'softmax(' + it('q') + it('k') + '<sup>T</sup> / √32 + ' + it('B') + ') ' + it('v') + '<br>4 heads × 32', YEL, fs=10.5)
for q, x in zip(qs, qx):
    E(q, at, ex=(.5, 1), en=((x + 24 - ox - 10) / 254, 0))
E(db, at, ex=(.5, 1), en=((215 - 10) / 254, 0))
lo = B(ox + 82, oy + 330, 110, 28, 'Linear', BLUE, fs=10.5)
E(at, lo)
E(sp=(ox + 137, oy + 358), tp=(ox + 137, oy + R1H - 6))
T(ox + 143, oy + 395, 120, 20, SH(Np + ', 128'), fs=10)

# ---------------- b4 ΔFiLM ----------------
ox, oy = 520, R2Y
T(ox + 10, oy + 36, 110, 36, it('h') + '<br>' + SH(S_ + ', ' + it('d')), fs=10)
T(ox + 140, oy + 36, 125, 36, dcb + '<br>' + SH('256'), fs=10, align='center')
f1 = B(ox + 145, oy + 84, 115, 36, 'MLP ' + it('f') + '<br>zero-init output', BLUE, fs=9.5)
f2 = B(ox + 145, oy + 132, 115, 26, '3 tanh(' + it('x') + ' / 3)', GREY, fs=10)
f3 = B(ox + 145, oy + 170, 115, 26, '− ' + it('f') + '(0)', GREY, fs=10)
E(sp=(ox + 202, oy + 74), tp=(ox + 202, oy + 84)); E(f1, f2); E(f2, f3)
fm = B(ox + 12, oy + 222, 248, 28, '(1 + γ) · ' + it('h') + ' + β', GREY, fs=11)
E(f3, fm, ex=(.5, 1), en=((202 - 12) / 248, 0)); T(ox + 160, oy + 197, 36, 22, 'γ, β', fs=10, align='right')
E(sp=(ox + 55, oy + 74), tp=(ox + 55, oy + 222))
E(sp=(ox + 136, oy + 250), tp=(ox + 136, oy + R2H - 6))
T(ox + 142, oy + 254, 124, 22, it('d') + ' = 128 (×2) / 64', fs=9.5)

# ---------------- b5 mean–divergence split ----------------
ox, oy = 800, R2Y
T(ox + 80, oy + 36, 140, 36, it('L') + '<br>' + SH(S_ + ', 64'), fs=10, align='center')
E(sp=(ox + 150, oy + 72), tp=(ox + 150, oy + 82), arrow=False)
E(sp=(ox + 75, oy + 82), tp=(ox + 225, oy + 82), arrow=False)
mp = B(ox + 12, oy + 98, 126, 40, 'Mean over sites<br>of protein ' + it('p') + '(' + it('s') + ')', GREY, fs=10)
dv = B(ox + 162, oy + 98, 126, 40, 'Within-protein<br>deviation', GREY, fs=10)
E(None, mp, sp=(ox + 75, oy + 82)); E(None, dv, sp=(ox + 225, oy + 82))
E(mp, dv)
tv = B(ox + 162, oy + 170, 126, 26, '× τ<sub>div</sub>', GREY, fs=10.5)
E(dv, tv)
s6 = O(ox + 150, oy + 230)
E(mp, s6, pts=[(ox + 75, oy + 230)], ex=(.5, 1), en=(0, .5)); E(tv, s6, pts=[(ox + 225, oy + 230)], ex=(.5, 1), en=(1, .5))
T(ox + 80, oy + 142, 70, 22, it('L') + '<sub>parent</sub>', fs=10)
T(ox + 230, oy + 142, 60, 22, it('L') + '<sub>intra</sub>', fs=10)
T(ox + 230, oy + 200, 70, 22, 'τ<sub>div</sub>' + it('L') + '<sub>intra</sub>', fs=10)
E(sp=(ox + 150, oy + 238), tp=(ox + 150, oy + R2H - 6))
T(ox + 156, oy + 248, 140, 22, Lst + ', ' + SH(S_ + ', 64'), fs=10)

# ---------------- b6 parent-protein baseline ----------------
ox, oy = 1110, R2Y
T(ox + 8, oy + 36, 125, 36, 'Transcriptome', fs=10, align='center')
T(ox + 140, oy + 36, 125, 36, 'Complex<br>stoichiometry', fs=10, align='center')
a1 = B(ox + 15, oy + 82, 110, 38, 'Abundance<br>model', BLUE, fs=10)
a2 = B(ox + 145, oy + 82, 110, 38, 'Stoichiometry<br>model', BLUE, fs=10)
E(sp=(ox + 70, oy + 72), tp=(ox + 70, oy + 82)); E(sp=(ox + 200, oy + 72), tp=(ox + 200, oy + 82))
a3 = B(ox + 145, oy + 160, 110, 26, '× α<sub>s</sub>', GREY, fs=10.5)
E(a2, a3); T(ox + 205, oy + 124, 64, 32, 'Δ' + it('P') + '<sub>b,p(s)</sub>', fs=10)
s7 = O(ox + 135, oy + 222)
E(a1, s7, pts=[(ox + 70, oy + 222)], ex=(.5, 1), en=(0, .5)); E(a3, s7, pts=[(ox + 200, oy + 222)], ex=(.5, 1), en=(1, .5))
T(ox + 76, oy + 160, 60, 26, it('F') + '<sub>0</sub>(' + it('b') + ',' + it('s') + ')', fs=10)
E(sp=(ox + 135, oy + 230), tp=(ox + 135, oy + R2H - 6))
T(ox + 141, oy + 238, 125, 40, Fp + '<br>' + SH(S_), fs=10)

# ---------------- b7 synthesis ----------------
ox, oy = 520, R3Y
for x, l in [(ox + 60, ub), (ox + 160, Lst), (ox + 330, dL), (ox + 430, dub), (ox + 524, eb + ', site<br>features')]:
    T(x - 56, oy + 34, 112, 34, l, fs=10.5, align='center')
p1 = B(ox + 20, oy + 128, 180, 32, ub + '<sup>T</sup>' + it('L') + '<sub>static,s</sub>', GREY, fs=11)
p2 = B(ox + 236, oy + 128, 226, 32, dub + '<sup>T</sup>(' + it('L') + '<sub>static,s</sub> + ' + dL + ')', GREY, fs=11)
p3 = B(ox + 472, oy + 112, 104, 72, 'Low-rank<br>residual ' + it('R') + '<sub>b,s</sub><br>orthogonal,<br>RMS ≤ 0.15', BLUE, fs=9.5)
E(None, p1, sp=(ox + 60, oy + 68), en=(40 / 180, 0))
E(None, p1, sp=(ox + 160, oy + 68), en=(140 / 180, 0))
s8 = O(ox + 330, oy + 98)
E(None, s8, sp=(ox + 330, oy + 68))
E(None, s8, sp=(ox + 160, oy + 98))
E(s8, p2, ex=(.5, 1), en=(94 / 226, 0))
E(None, p2, sp=(ox + 430, oy + 68), en=(194 / 226, 0))
E(None, p3, sp=(ox + 524, oy + 68))
s9 = O(ox + 290, oy + 212, 'Σ')
E(p1, s9, pts=[(ox + 110, oy + 212)], ex=(.5, 1), en=(0, .5)); E(p2, s9, ex=(54 / 226, 1), en=(.5, 0)); E(p3, s9, pts=[(ox + 524, oy + 212)], ex=(.5, 1), en=(1, .5))
E(sp=(ox + 290, oy + 220), tp=(ox + 290, oy + R3H - 6))
T(ox + 296, oy + 232, 160, 22, Ds + ', ' + SH(S_), fs=10.5)

# ---------------- b8 readout ----------------
ox, oy = 1110, R3Y
T(ox + 10, oy + 36, 250, 24, Yh + ' = ' + Fp + ' + ' + Ds, fs=11, align='center')
E(sp=(ox + 135, oy + 60), tp=(ox + 135, oy + 74), arrow=False)
E(sp=(ox + 66, oy + 74), tp=(ox + 200, oy + 74), arrow=False)
for x in (ox + 66, ox + 200):
    E(sp=(x, oy + 74), tp=(x, oy + 90))
for k, (lab, h) in enumerate([('Phosphorylation ' + it('Ŷ'), 26), ('Stoichiometry<br>' + it('Ŷ') + ' − ' + Fp, 36), ('KSEA', 24), ('INKA', 24), ('Cosine reversal', 26)]):
    y = oy + 90 + [0, 32, 74, 104, 134][k]
    B(ox + 8, y, 116, h, lab, LAV, fs=9.5)
c1 = B(ox + 134, oy + 90, 128, 60, 'Seed s.d.<br>Detection frequency<br>Parent abundance', GREY, fs=9)
ic = B(ox + 134, oy + 172, 128, 36, 'Isotonic<br>calibration', GREY, fs=10)
tr = B(ox + 134, oy + 230, 128, 28, 'Tiers A / B / C', LAV, fs=10)
E(c1, ic); E(ic, tr)

xml = ('<mxfile host="drawio"><diagram name="Figure S1" id="s1"><mxGraphModel dx="1400" dy="1200" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       'fold="1" page="0" pageScale="1" pageWidth="1400" pageHeight="1200" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + ''.join(cells) + '</root></mxGraphModel></diagram></mxfile>')
OUT.write_text(xml)
print(OUT, len(cells), 'cells')
