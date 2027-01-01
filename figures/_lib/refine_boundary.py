"""
Multi-panel renderer for tumor-stroma boundary and spatial signaling readouts in the
final panels of Figure 4. Plots paired kinase effect matrices across 29 cancers, matched
H&E, immune, and stromal spatial maps, Kaplan-Meier survival curves with risk tables,
C-index comparisons, and adjusted hazard-ratio forest plots. Connects interface
phosphorylation architecture to patient survival stratification.
"""
import json
import warnings
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as Cmap
from matplotlib.patheffects import withStroke
from PIL import Image


def _grid_spacing(part):
    """Distance in micrometers between successive grid centers."""
    spacings = []
    for col in ("x_um", "y_um"):
        steps = np.diff(np.unique(part[col].to_numpy(dtype=float)))
        if not len(steps) or not np.allclose(steps, steps[0]) or steps[0] <= 0:
            raise ValueError(f"Invalid spatial grid in {col}")
        spacings.append(steps[0])
    if not np.isclose(*spacings):
        raise ValueError("Figure 4J requires square grid cells.")
    return spacings[0]


def render(fig, d, rows, resolved_tables=None, table_reader=None):
    tab = {r['panel']: d.parent / r['table'] for r in rows}
    resolved_tables = resolved_tables or {}
    def read(path): return pd.read_csv(path, sep='\t')
    def read_panel(panel_key):
        ref = resolved_tables.get(panel_key)
        if ref is not None:
            if table_reader is not None:
                return table_reader(ref)
            return pd.read_csv(ref, sep='\t')
        return read(tab[panel_key])

    ink = '#213854'; red = '#dc4e49'; blue = '#2667aa'; green = '#008d83'; bg_navy = '#0B1026'
    cm = Cmap.from_list('signed', ['#204896', '#60afd2', '#ffffff', '#fa906f', '#ad1237'], 257)
    plt.rcParams.update({
        'font.size': 6.6, 'text.color': ink,
        'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink,
        'axes.edgecolor': ink, 'axes.linewidth': .45,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.pad': 1, 'ytick.major.pad': 1,
        'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    })

    def ax(x, y, w, h, off=False):
        q = fig.add_axes([x / 174, 1 - (y + h) / 225, w / 174, h / 225])
        if off:
            q.axis('off')
        return q

    def txt(x, y, t, c=ink, ha='left', sz=6.6, bold=False, **kw):
        return fig.text(x / 174, 1 - y / 225, t, ha=ha, va='center', fontsize=sz,
                        color=c, weight='bold' if bold else 'normal', **kw)

    def tag(x, y, t):
        txt(x, y, t, '#334155', sz=9.5, bold=True)

    def key(x, y, w, c, lo, hi, h_bar=1.30, framed=False):
        kb = ax(x, y, w, h_bar, not framed)
        kb.pcolormesh(np.linspace(0, 1, 128)[None, :], cmap=c)
        if framed:
            kb.set_xticks([]); kb.set_yticks([])
            for sp in kb.spines.values():
                sp.set_visible(True); sp.set_color('#64748B'); sp.set_linewidth(.38)
        txt(x - .65, y + h_bar / 2, lo, ha='right', sz=6.55)
        txt(x + w + .65, y + h_bar / 2, hi, ha='left', sz=6.55)

    layout = {r['panel']: r for r in rows}

    mat = read_panel('I')
    counts = mat.drop_duplicates('cancer')
    groups = mat.groupby(['module', 'kinase'], sort=False)
    assert all(list(v.cancer) == list(counts.cancer) for _, v in groups)
    values = np.array([v.effect.to_numpy() for _, v in groups])
    assert values.shape == (12, 29) and np.isfinite(values).all()
    names = [gene for (_, gene), _ in groups]
    assert len(set(names)) == 12

    ix, iy, iw, ih = [float(layout['I'][k]) for k in ['x_mm', 'y_mm', 'w_mm', 'h_mm']]
    x = 15.80
    w = 79.75
    tag(ix, iy + 1.15, 'I')
    colors = ['#007f7d', '#4067ad', '#9d4568', '#ad5b0b']

    bar_y = iy + 0.45
    bar_h = 4.20
    qb = ax(x, bar_y, w, bar_h)
    qb.bar(np.arange(29) + .5, np.sqrt(counts['HE'].to_numpy(float)), width=.76, color='#3565A2', edgecolor='none')
    qb.set(xlim=(0, 29), ylim=(0, np.sqrt(1100.0)))
    qb.set_xticks([])
    qb.set_yticks(np.sqrt([0.0, 250.0, 1000.0]), ['0', '250', '1,000'], fontsize=6.52)
    qb.tick_params(axis='y', length=1.5, pad=1.0)
    qb.spines['left'].set_linewidth(.42)
    qb.spines['bottom'].set_linewidth(.42)
    txt(9.35, bar_y + bar_h * 0.54, 'Slides', ink, ha='right', sz=6.55, bold=True)

    txt(82.0, iy - 0.15, 'Paired Δ (SD)', ha='center', sz=6.55, bold=True)
    key(75.5, iy + 1.02, 13.0, cm, '−0.8', '+0.8', h_bar=1.14, framed=True)

    top = iy + 6.10
    h = 24.96
    q = ax(x, top, w, h)
    q.pcolormesh(values, cmap=cm, vmin=-.8, vmax=.8, edgecolors='white', linewidth=.22)
    q.invert_yaxis()
    q.set_xticks(np.arange(29) + .5, counts.cancer, rotation=90, fontsize=6.54)
    q.set_yticks([])
    q.tick_params(length=0, pad=.65)
    for sp in q.spines.values():
        sp.set_visible(False)

    for g, lab in enumerate(['CAF', 'Imm.', 'Front', 'Mit.']):
        col = colors[g]
        if g:
            q.axhline(g * 3, color='white', lw=1.35)
        txt(ix + 1.05, top + (g + .5) * h / 4, lab, col, ha='center', sz=6.54, bold=True, rotation=90)
        ax(ix + 2.85, top + g * h / 4 + .24, .42, h / 4 - .48, True).axvspan(0, 1, color=col, lw=0)

    for j, name in enumerate(names):
        yc = top + (j + .5) * h / 12
        txt(x - .65, yc, name, ink, 'right', 6.55)

    jx, jy, jw, jh = [float(layout['J'][k]) for k in ['x_mm', 'y_mm', 'w_mm', 'h_mm']]
    tag(jx + 0.25, jy + 1.15, 'J')
    both = read_panel('J')
    meta_path = d / 'J_geometry.json'
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
    else:
        meta = {}
        for _grp in ('Q4', 'Q1'):
            _sub = both[both.group == _grp]
            meta[_grp] = {
                'ncols': int(_sub['col'].max()) + 1,
                'nrows': int(_sub['row'].max()) + 1,
                'pid': str(_sub['patient'].iloc[0]),
                'grid_um': _grid_spacing(_sub),
            }
    have_he = all((d / f"J_{grp}.png").is_file() for grp in ("Q4", "Q1"))
    if not have_he:
        warnings.warn(
            "Figure 4J: rendering the paired immune and stromal maps only. "
            "Set SCP2000_FIGURE_AUX for matched H&E images.",
            UserWarning, stacklevel=2,
        )
    ncols_j = int(meta['Q4']['ncols'])
    nrows_j = int(meta['Q4']['nrows'])

    pal_j = {
        'immune': [bg_navy, '#0e2452', '#165ba8', '#1fa3eb', '#39e7ff', '#e8ffff'],
        'stroma': [bg_navy, '#32113a', '#7c1752', '#e22361', '#ff6b57', '#fff2b6'],
    }
    left = jx + 4.95
    gap = 0.95
    w_j = 22.75
    h_j = w_j * nrows_j / ncols_j
    if not have_he:
        gap = 3.0
        left += 10.0
    y0 = jy + 3.25

    for i, grp in enumerate(['Q4', 'Q1']):
        part = both[both.group == grp].sort_values(['row', 'col'])
        if (len(part) != ncols_j * nrows_j or part.patient.unique().tolist() != [meta[grp]['pid']]
                or not np.array_equal(part['row'], np.repeat(np.arange(nrows_j), ncols_j))
                or not np.array_equal(part['col'], np.tile(np.arange(ncols_j), nrows_j))
                or not np.isclose(_grid_spacing(part), float(meta[grp]['grid_um']))):
            raise ValueError(f"Figure 4J: inconsistent coordinates or image metadata for {grp}")
        edge = part.edge.to_numpy().reshape(nrows_j, ncols_j)
        comp = part.compartment.astype(str).to_numpy().reshape(nrows_j, ncols_j)
        top_j = y0 + i * (h_j + 1.20)
        _score_val = meta.get(grp, {}).get('score')
        if _score_val is None and 'score' in part.columns and part['score'].notna().any():
            _score_val = float(part['score'].dropna().iloc[0])
        if _score_val is not None:
            _score_lbl = f' {float(_score_val):+.2f}'.replace('-', '−')
        else:
            _score_lbl = ''
        txt(jx + 2.45, top_j + h_j / 2, f'{grp}{_score_lbl}',
            red if i == 0 else blue, 'center', 6.55, True, rotation=90)

        layers = [('immune', 'Immune signaling'), ('stroma', 'Stromal barrier')]
        if have_he:
            layers.insert(0, ('he', 'H&E'))
        for j, (name, lab) in enumerate(layers):
            pos = left + j * (w_j + gap)
            if i == 0:
                txt(pos + w_j / 2, jy + 1.35, lab, ha='center', sz=6.58, bold=True)
            a = ax(pos, top_j, w_j, h_j, True)
            a.set_facecolor(bg_navy)
            if name == 'he':
                with Image.open(d / f'J_{grp}.png') as he_image:
                    a.imshow(he_image, extent=(0, ncols_j, nrows_j, 0), interpolation='lanczos')
            else:
                cm2 = Cmap.from_list(name, pal_j[name], 256)
                cm2.set_bad(bg_navy)
                arr = part[name].to_numpy(dtype=float).reshape(nrows_j, ncols_j).copy()
                if name == 'stroma':
                    arr[(edge < 0.0) | (~np.isin(comp, ['CAF', 'Endothelial']))] = np.nan
                else:
                    arr[(edge < -1.2) | (edge > 7.5) | (~np.isin(comp, ['Lymphoid', 'Myeloid']))] = np.nan
                a.imshow(np.ma.masked_invalid(arr), extent=(0, ncols_j, nrows_j, 0),
                         cmap=cm2, vmin=-2, vmax=2, interpolation='nearest')
            a.contour(np.arange(ncols_j) + .5, np.arange(nrows_j) + .5, edge,
                      levels=[0], colors=['#334155' if name == 'he' else 'white'],
                      linewidths=.58, linestyles=[(0, (3.0, 1.8))], alpha=.95)
            a.set(xlim=(0, ncols_j), ylim=(nrows_j, 0))
            if j == 0:
                bar_cells = 500.0 / float(meta[grp]['grid_um'])
                a.plot([1.8, 1.8 + bar_cells], [nrows_j - 1.8, nrows_j - 1.8], color=ink, lw=1.5,
                       solid_capstyle='butt', path_effects=[withStroke(linewidth=2.6, foreground='white')])

    by = 178.10
    txt(left + (w_j / 2 if have_he else -6.0), by, '500 μm', ha='center', sz=6.56)
    for j, name in enumerate(['immune', 'stroma'], int(have_he)):
        pos = left + j * (w_j + gap)
        txt(pos + 0.35, by, 'Z', sz=6.56, bold=True)
        key(pos + 5.35, by - .65, w_j - 9.6, Cmap.from_list(name, pal_j[name]), '−2', '+2')

    hdr_y = 187.55
    for xx, k in zip([1.5, 39.6, 79.0, 119.0], 'KLMN'):
        tag(xx, hdr_y, k)
    txt(22.0, hdr_y, 'Fibrovascular stroma', ha='center', bold=True, sz=6.58)
    txt(61.2, hdr_y, 'Immune interface', ha='center', bold=True, sz=6.58)

    stats_path = d / 'L_statistics.json'
    stats = json.loads(stats_path.read_text()) if stats_path.is_file() else None
    kl_path = d / 'KL_OS_contrasts.tsv'
    k = read(kl_path).iloc[0] if kl_path.is_file() else None
    _SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')

    def fmt(hr, p):
        if p < .001:
            m, e = format(p, '.1e').split('e')
            sup = str(int(e)).translate(_SUP)
            return f'HR {hr:.2f}, P {m}×10{sup}'
        return f'HR {hr:.2f}, P {p:.2g}'

    for panel, xx in [('K', 11.0), ('L', 50.2)]:
        width = 22.0
        q = ax(xx, 190.45, width, 22.0)
        q._fs_square_kind = 'km'
        frame = read_panel(panel)
        risk_path = d / ('K_risk.tsv' if panel == 'K' else 'L_risk.tsv')
        risk = read(risk_path) if risk_path.is_file() else None
        for idx, lab in enumerate(['Low', 'High']):
            g = frame[frame.group == lab]
            c = red if lab == 'High' else blue
            q.fill_between(g.time.values, g.lo.values, g.hi.values, color=c, alpha=.14, step='post', lw=0)
            q.step(g.time, g.surv, where='post', color=c, lw=1.05)
            ty = 220.15 + 2.95 * idx
            mark = lab if panel == 'K' else ['Q1 (low)', 'Q4 (high)'][idx]
            if risk is not None:
                txt(xx - 3.2, ty, mark, c, 'right', 6.56, True)
                for _, r in risk[risk.group == lab].iterrows():
                    txt(xx + float(r.month) * width / 120, ty, str(int(r.at_risk)), c, 'center', 6.56)
            if panel == 'K':
                px, py = .36 + idx * .35, .935
            else:
                px, py = .54, .790 + idx * .145
            q.plot([px - .085, px - .02], [py] * 2, transform=q.transAxes, c=c, lw=1.15)
            q.text(px, py, mark, transform=q.transAxes, color=c, fontsize=6.56, va='center', weight='bold')
        q.set(xlim=(0, 120), ylim=(0, 1.02), xticks=[0, 40, 80, 120], yticks=[0, .5, 1])
        q.tick_params(labelsize=6.58)
        txt(xx + width / 2, 217.20, 'Months', ha='center', sz=6.58)
        if panel == 'K':
            q.set_ylabel('Overall survival', fontsize=6.58, labelpad=.6)
            if k is not None:
                n_tot = int(k.n_high + k.n_low)
                q.text(.03, .22, f'(n = {n_tot:,})', transform=q.transAxes, fontsize=6.55)
                q.text(.03, .07, fmt(k.HR_high_vs_low, k.logrank_p), transform=q.transAxes, fontsize=6.55)
        else:
            if stats is not None and risk is not None:
                v_q = stats['quartiles']
                n_q_plot = int(risk[risk.month == 0]['at_risk'].sum())
                q.text(.02, .22, f"n = {n_q_plot:,}", transform=q.transAxes, fontsize=6.54)
                q.text(.02, .07, f"Q4/Q1 {fmt(v_q['hr'], v_q['p'])}", transform=q.transAxes, fontsize=6.54)

    n = read_panel('N')
    m = read_panel('M')
    q = ax(89.6, 190.65, 26.8, 19.1)
    for lab, g in m.groupby('group'):
        c = g.color.iloc[0]
        q.plot(range(5), g['mean'], color=c, ls=g.ls.iloc[0], marker='o' if lab == 'OS' else 's',
               ms=3.1, mfc=c if lab == 'OS' else 'white', lw=.95, label=lab)
    q.set(yticks=[.64, .65, .66, .67], ylim=(.64, .672))
    q.tick_params(labelsize=6.58)
    q.set_ylabel('C-index', fontsize=6.58, labelpad=.4)
    q.set_xticks(range(5), ['Base', '+Pur', '+Imm', '+RNA', '+SCP2000'], rotation=90, ha='center', fontsize=6.58)
    q.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), frameon=False, ncol=2,
             fontsize=6.58, borderaxespad=0, handlelength=1.3, handletextpad=.4)

    def forest(q, tab_f, labels, lim, xt, split=None):
        yy = np.arange(len(tab_f), dtype=float)
        if split:
            yy[split:] += .45
        for j, (_, r) in enumerate(tab_f.iterrows()):
            c = red if r.hr > 1 else blue
            if split and j < split:
                c = '#bc5d27' if j == 0 else green
            if j % 2 == 0:
                q.axhspan(yy[j] - .47, yy[j] + .47, color='#f2f6fa', lw=0)
            q.plot([r.lo, r.hi], [yy[j]] * 2, c=c, lw=.95)
            q.plot(r.hr, yy[j], marker='D' if split and j < split else 'o', ms=3.4, color=c, mec='white', mew=.25)
        q.axvline(1, ls='--', color='#748192', lw=.55)
        q.set_yticks(yy, labels, fontsize=6.56)
        q.tick_params(axis='y', length=0, pad=2)
        q.tick_params(axis='x', labelsize=6.58)
        q.set(ylim=(yy[-1] + .6, -.6), xlim=lim, xticks=xt)
        q.spines['left'].set_visible(False)
        if split:
            q.axhline(split - .275, color='#8c9bae', lw=.5, ls=':')

    txt(149.5, hdr_y, 'Adjusted OS HR (95% CI)', ha='center', bold=True, sz=6.58)
    forest(ax(142.2, 190.05, 29.9, 31.1), n, n.item, (.77, 1.36), [.8, 1, 1.2], 4)
    return [str(d / nm) for nm in ['J_Q4.png', 'J_Q1.png', 'J_geometry.json', 'I_counts.tsv', 'K_risk.tsv', 'L_risk.tsv', 'L_statistics.json', 'KL_OS_contrasts.tsv'] if (d / nm).is_file()]
