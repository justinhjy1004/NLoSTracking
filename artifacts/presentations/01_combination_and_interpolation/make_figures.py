"""Figures and table snippets for the talk "Classifier Combination vs. Interpolation".

Reads only the saved results of ClassifierCombination/ (Step 7) and Interpolation/ (Step 8) and writes vector PDFs and
small LaTeX tables into figures/. Run via `make figures` (or `../../../venv/bin/python make_figures.py`).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CC = ROOT / 'ClassifierCombination'
IP = ROOT / 'Interpolation'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(CC))
from util.floor import feat, floor_graph, load_floor, load_samples  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('augment', IP / 'util' / 'augment.py')
augment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(augment)

# ---------------------------------------------------------------- style
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
GRAY, INK, INK2 = '#9a9a9a', '#191919', '#666666'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'lines.linewidth': 2,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})

MODELS = ['knn', 'svm', 'dt']
MODEL_LABEL = {'knn': 'KNN', 'svm': 'SVM', 'dt': 'DT'}
FEATS = ['RSSI', 'RTT', 'RTT+σ', 'RTT+RSSI_FTM', 'all']
FEAT_TEX = {'RSSI': 'RSSI', 'RTT': 'RTT', 'RTT+σ': r'RTT+$\sigma$', 'RTT+RSSI_FTM': r'RTT+RSSI\textsubscript{FTM}',
            'all': 'all'}
COMB = ['top1', 'centroid', 'equal_centroid', 'geodesic']
COMB_LABEL = {'top1': 'top-1', 'centroid': 'centroid', 'equal_centroid': 'equal centroid', 'geodesic': 'geodesic'}
COMB_SHORT = {'top1': 'top-1', 'centroid': 'cent.', 'equal_centroid': 'eq.\\ cent.', 'geodesic': 'geod.'}
COMB_COLOR = {'top1': GRAY, 'centroid': BLUE, 'equal_centroid': ORANGE, 'geodesic': AQUA}
TAUS = ['0.25', '0.1', 'none']
FILLS = ['none', 'delaunay', 'harmonic', 'geodesic_idw']
FILL_LABEL = {'none': 'none', 'delaunay': 'Delaunay', 'harmonic': 'harmonic', 'geodesic_idw': 'geodesic IDW'}
FILL_COLOR = {'none': GRAY, 'delaunay': BLUE, 'harmonic': AQUA, 'geodesic_idw': YELLOW}


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)
    print('wrote', name)


# Spanish table headers/labels for main_esp.tex (figures stay in English). Order matters: longer first.
ES = [
    ('best combining', 'mejor combinación'), ('best interpolation', 'mejor interpolación'),
    ('mean abs.\\ error', 'error abs.\\ medio'), ('nearest RTT fingerprint', 'huella RTT más cercana'),
    ('itself or nbr.', 'sí mismo o vecino'), ('itself', 'sí mismo'),
    ('same RP, other samples', 'mismo RP, otras muestras'), ('neighbouring RPs', 'RPs vecinos'),
    ('eq.\\ centroid', 'centroide ig.'), ('eq.\\ cent.', 'cent.\\ ig.'), ('no $\\tau$', 'sin $\\tau$'),
    ('geodesic IDW', 'IDW geodésico'), ('harmonic', 'armónico'), ('dense $\\cdot$', 'denso $\\cdot$'),
    ('features &', 'características &'), ('model &', 'modelo &'), ('fill &', 'relleno &'), ('zone &', 'zona &'),
    ('& best &', '& mejor &'), ('& rule', '& regla'), ('& worst', '& peor'), ('& surveyed', '& medidos'),
    ('\ncorridor &', '\npasillo &'), ('\nopen &', '\nabierta &'), ('\ngap edge &', '\nborde del hueco &'),
    ('\nall &', '\ntodas &'),
]


def write(name, text):
    (OUT / name).write_text(text)
    print('wrote', name)
    if name.startswith('tab_'):
        es = text
        for a, b in ES:
            es = es.replace(a, b)
        (OUT / name.replace('.tex', '_es.tex')).write_text(es)


# ---------------------------------------------------------------- data
rps, meta = load_floor(CC / 'data')
G = floor_graph(rps, radius=meta['radius_m'])
pos = {n: G.nodes[n]['pos'] for n in G}
plans = pd.read_csv(CC / 'data' / 'classifier_plans.csv')

c = pd.read_csv(CC / 'data' / 'classifier_rp_summary.csv.gz')
c['tau'] = c['tau'].astype(str)
c = c[c.p > 0]
cs, cu = c[c.masked], c[~c.masked]                      # masked / surveyed RPs

a = pd.read_csv(IP / 'data' / 'aug_rp_summary.csv.gz')
a = a[a.p > 0]
as_, au = a[a.masked], a[~a.masked]

rate = plans[plans.p > 0].groupby('p')['rate'].mean()   # realised mask rate per p


# ---------------------------------------------------------------- floor graph & masks
def draw_floor(ax, masked=(), node_size=22, show_aps=True):
    for u, v in G.edges:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.plot([x1, x2], [y1, y2], color='#c8c8c8', lw=0.9, zorder=1)
    pinned = [n for n in G if G.nodes[n]['pinned']]
    free = [n for n in G if not G.nodes[n]['pinned'] and n not in masked]
    for nodes, kw in [(free, dict(c=BLUE, label='surveyed RP')),
                      (pinned, dict(c=INK, marker='s', label='pinned (deg $\\leq$ 1, never masked)')),
                      (list(masked), dict(c='white', edgecolors=RED, linewidths=1.6, label='masked RP'))]:
        if nodes:
            xy = np.array([pos[n] for n in nodes])
            ax.scatter(xy[:, 0], xy[:, 1], s=node_size, zorder=3, **kw)
    if show_aps:
        for ap, (x, y) in meta['ap_coords'].items():
            ax.scatter([x], [y], marker='^', s=60, c=ORANGE, edgecolors='white', linewidths=1, zorder=4)
            ax.annotate(ap, (x, y), xytext=(4, 4), textcoords='offset points', fontsize=7, color=INK)
    ax.set_aspect('equal')
    ax.set_xlim(-0.8, 22.8)
    ax.set_ylim(-0.8, 14.8)
    ax.grid(False)
    ax.set_xlabel('x [m]')


fig, ax = plt.subplots(figsize=(5.2, 3.6))
draw_floor(ax)
ax.scatter([], [], marker='^', c=ORANGE, s=60, label='AP (known position)')
ax.set_ylabel('y [m]')
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7)
save(fig, 'floor_graph')

fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), sharey=True)
for ax, p in zip(axes, [0.2, 0.5, 1.0]):
    row = plans[(plans.p == p) & (plans.trial == 0)].iloc[0]
    hidden = {int(h) for h in str(row['hidden']).split()}
    draw_floor(ax, hidden, node_size=16, show_aps=False)
    ax.set_title(f'p = {p}: {len(hidden)} of {G.number_of_nodes()} RPs masked ({row["rate"]:.0%})')
axes[0].set_ylabel('y [m]')
h, l = axes[2].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=8)
save(fig, 'mask_examples')

fig, ax = plt.subplots(figsize=(3.0, 2.3))
st = plans[plans.p > 0].groupby('p')['rate'].agg(['mean', 'min', 'max'])
ax.fill_between(st.index, st['min'] * 100, st['max'] * 100, color=BLUE, alpha=0.18, lw=0)
ax.plot(st.index, st['mean'] * 100, '-o', color=BLUE, ms=4)
ax.set_xlabel('masking probability p')
ax.set_ylabel('RPs masked [%]')
ax.set_ylim(0, 50)
ax.annotate(f'plateau ≈ {st["mean"].iloc[-1]:.0%}', (1.0, st['mean'].iloc[-1] * 100), xytext=(-60, 12),
            textcoords='offset points', fontsize=8, color=INK2)
save(fig, 'mask_rate')

# ---------------------------------------------------------------- Step 7: combining
sk = cs.groupby(['features', 'model', 'tau', 'combiner'])['mean'].mean()
su = cu.groupby(['features', 'model', 'tau', 'combiner'])['mean'].mean()


def best_combo(f, m):
    s = sk.loc[(f, m)]
    s = s.drop([t for t in s.index if t[1] == 'top1'])
    return s.idxmin(), s.min()


# bar chart: per feature set, top-1 vs best combining, per model
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
for ax, m in zip(axes, MODELS):
    x = np.arange(len(FEATS))
    top = [sk.loc[(f, m, 'none', 'top1')] for f in FEATS]
    best = [best_combo(f, m)[1] for f in FEATS]
    ax.bar(x - 0.2, top, 0.38, color=GRAY, label='top-1')
    ax.bar(x + 0.2, best, 0.38, color=BLUE, label='best combination')
    for xi, v in zip(x, best):
        ax.text(xi + 0.2, v + 0.03, f'{v:.2f}', ha='center', fontsize=6.5, color=INK)
    ax.axhline(1.0, color=RED, lw=1, ls='--')
    ax.set_xticks(x, ['RSSI', 'RTT', 'RTT+σ', 'RTT+\nRSSI$_{FTM}$', 'all'], fontsize=7.5)
    ax.set_title(MODEL_LABEL[m])
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('mean error at masked RPs [m]')
axes[0].set_ylim(0, 2.0)
axes[0].legend(loc='upper right', fontsize=7.5)
save(fig, 'combo_features')

# tables
rows = []
for f in FEATS:
    cells = [FEAT_TEX[f]]
    for m in MODELS:
        (t, cb), v = best_combo(f, m)
        tau = r'$\tau$=' + t if t != 'none' else 'no $\\tau$'
        cells += [f'{sk.loc[(f, m, "none", "top1")]:.2f}', f'\\textbf{{{v:.2f}}}',
                  f'{{\\scriptsize {COMB_SHORT[cb]}, {tau}}}']
    rows.append(' & '.join(cells) + r' \\')
write('tab_combo_masked.tex', '\n'.join([
    r'\begin{tabular}{l rrl rrl rrl}', r'\toprule',
    r' & \multicolumn{3}{c}{KNN} & \multicolumn{3}{c}{SVM} & \multicolumn{3}{c}{DT} \\',
    r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
    r'features & top-1 & best & rule & top-1 & best & rule & top-1 & best & rule \\', r'\midrule',
    *rows, r'\bottomrule', r'\end{tabular}', '']))

rows = []
for f in FEATS:
    cells = [FEAT_TEX[f]]
    for m in MODELS:
        top = su.loc[(f, m, 'none', 'top1')]
        worst = su.loc[(f, m, 'none')].max()
        cells += [f'{top:.2f}', f'{worst:.2f}']
    rows.append(' & '.join(cells) + r' \\')
write('tab_combo_surveyed.tex', '\n'.join([
    r'\begin{tabular}{l rr rr rr}', r'\toprule',
    r' & \multicolumn{2}{c}{KNN} & \multicolumn{2}{c}{SVM} & \multicolumn{2}{c}{DT} \\',
    r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
    r'features & top-1 & worst & top-1 & worst & top-1 & worst \\', r'\midrule',
    *rows, r'\bottomrule', r'\end{tabular}', '']))

# ---------------------------------------------------------------- Step 8: interpolation
ak = as_.groupby(['features', 'model', 'mode', 'fill'])['mean'].mean()
au_ = au.groupby(['features', 'model', 'mode', 'fill'])['mean'].mean()
IFEATS = ['RTT', 'RTT+RSSI_FTM']

fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
for ax, f in zip(axes, IFEATS):
    groups = [(m, md) for m in MODELS for md in ['regular', 'dense']]
    x = np.arange(len(groups))
    w = 0.2
    for i, fl in enumerate(FILLS):
        if fl == 'none':
            vals = [ak.loc[(f, m, 'regular', fl)] for m, md in groups]   # dense+none differs only by midpoints
        else:
            vals = [ak.loc[(f, m, md, fl)] for m, md in groups]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=FILL_COLOR[fl], label=FILL_LABEL[fl])
    ax.axhline(1.0, color=RED, lw=1, ls='--')
    ax.set_xticks(x, [f'{MODEL_LABEL[m]}\n{md}' for m, md in groups], fontsize=7.5)
    ax.set_title({'RTT': 'RTT', 'RTT+RSSI_FTM': 'RTT + RSSI$_{FTM}$'}[f])
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('mean error at masked RPs [m]')
axes[0].set_ylim(0, 1.7)
axes[1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7.5, title='fill', title_fontsize=7.5)
save(fig, 'interp_fills')

# head-to-head: top-1 vs best combining vs best interpolation, per (features, model)
rows, labels, vals = [], [], []
for f in IFEATS:
    for m in MODELS:
        (t, cb), cv = best_combo(f, m)
        s = ak.loc[(f, m)].drop([(md, 'none') for md in ['regular', 'dense']])
        (md, fl), iv = s.idxmin(), s.min()
        top = sk.loc[(f, m, 'none', 'top1')]
        cost = au_.loc[(f, m, md, fl)]
        labels.append(f'{MODEL_LABEL[m]} · {"RTT" if f == "RTT" else "RTT+RSSI$_{FTM}$"}')
        vals.append((top, cv, iv))
        tau = r'$\tau$=' + t if t != 'none' else 'no $\\tau$'
        rows.append(f'{FEAT_TEX[f]} & {MODEL_LABEL[m]} & {top:.2f} & {cv:.2f} {{\\scriptsize({COMB_SHORT[cb]}, {tau})}}'
                    f' & \\textbf{{{iv:.2f}}} & {{\\scriptsize {md} $\\cdot$ {FILL_LABEL[fl]}}} & {cost:.2f} \\\\')
write('tab_interp.tex', '\n'.join([
    r'\begin{tabular}{ll r l r l r}', r'\toprule',
    r'features & model & top-1 & best combining & \multicolumn{2}{l}{best interpolation} & surveyed \\', r'\midrule',
    *rows, r'\bottomrule', r'\end{tabular}', '']))

fig, ax = plt.subplots(figsize=(6.4, 2.9))
y = np.arange(len(labels))[::-1]
h = 0.26
for i, (lab, col) in enumerate([('Baseline', GRAY), ('Combination', ORANGE),
                                ('Interpolation', BLUE)]):
    v = [t[i] for t in vals]
    ax.barh(y + (1 - i) * h, v, h * 0.9, color=col, label=lab)
    if i == 2:
        for yi, vi in zip(y, v):
            ax.text(vi + 0.02, yi - h, f'{vi:.2f}', va='center', fontsize=7, color=INK)
ax.axvline(1.0, color=RED, lw=1, ls='--')
ax.set_yticks(y, labels, fontsize=8)
ax.set_xlabel('mean error at masked RPs [m]')
ax.set_xlim(0, 1.75)
ax.grid(axis='y', visible=False)
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
save(fig, 'compare')

# error vs realised mask rate, KNN · RTT
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7), sharey=True)
xr = rate.values * 100
ax = axes[0]
for fl in FILLS:
    s = as_[(as_.model == 'knn') & (as_.features == 'RTT') & (as_['mode'] == 'regular') & (as_.fill == fl)]
    ax.plot(xr, s.groupby('p')['mean'].mean().values, '-o', ms=4, color=FILL_COLOR[fl], label=FILL_LABEL[fl])
ax.set_title('Step 8 fills · KNN · RTT · regular')
ax.legend(fontsize=7, loc='upper right', ncol=2)
ax = axes[1]
for m, col in zip(MODELS, [BLUE, ORANGE, AQUA]):
    (t, cb), _ = best_combo('RTT', m)
    s7 = cs[(cs.model == m) & (cs.features == 'RTT') & (cs.tau == t) & (cs.combiner == cb)]
    s = ak.loc[('RTT', m)].drop([(md, 'none') for md in ['regular', 'dense']])
    md, fl = s.idxmin()
    s8 = as_[(as_.model == m) & (as_.features == 'RTT') & (as_['mode'] == md) & (as_.fill == fl)]
    ax.plot(xr, s7.groupby('p')['mean'].mean().values, '--o', ms=3.5, lw=1.5, color=col, alpha=0.8)
    ax.plot(xr, s8.groupby('p')['mean'].mean().values, '-o', ms=4, color=col, label=MODEL_LABEL[m])
ax.plot([], [], 'k--', lw=1.5, label='best combining')
ax.plot([], [], 'k-', label='best interpolation')
ax.set_title('Step 7 vs. Step 8 · RTT')
ax.legend(fontsize=7, loc='upper left', ncol=2)
for ax in axes:
    ax.axhline(1.0, color=RED, lw=1, ls='--')
    ax.set_xlabel('RPs masked [%]')
axes[0].set_ylabel('mean error at masked RPs [m]')
axes[0].set_ylim(0.4, 1.8)
save(fig, 'error_vs_rate')

# floor maps of the error per masked RP, KNN · RTT
maps = [('top-1', cs[(cs.model == 'knn') & (cs.features == 'RTT') & (cs.tau == 'none') & (cs.combiner == 'top1')]),
        ('combining: eq. centroid', cs[(cs.model == 'knn') & (cs.features == 'RTT') & (cs.tau == 'none')
                                        & (cs.combiner == 'equal_centroid')]),
        ('interpolation: Delaunay', as_[(as_.model == 'knn') & (as_.features == 'RTT') & (as_['mode'] == 'regular')
                                        & (as_.fill == 'delaunay')])]
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0), sharey=True)
fig.subplots_adjust(wspace=0.08, right=0.9)
for ax, (title, d) in zip(axes, maps):
    e = d.groupby('rp')['mean'].mean()
    for u, v in G.edges:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.plot([x1, x2], [y1, y2], color='#dcdcdc', lw=0.8, zorder=1)
    rest = [n for n in G if n not in e.index]
    ax.scatter([pos[n][0] for n in rest], [pos[n][1] for n in rest], s=8, c='#cfcfcf', zorder=2)
    sc = ax.scatter([pos[n][0] for n in e.index], [pos[n][1] for n in e.index], c=e.values, cmap='Blues',
                    vmin=0, vmax=2.5, s=30, edgecolors=INK2, linewidths=0.4, zorder=3)
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xlim(-0.8, 22.8)
    ax.set_ylim(-0.8, 14.8)
    ax.set_title(f'{title}\nmean {e.mean():.2f} m')
    ax.set_xlabel('x [m]')
axes[0].set_ylabel('y [m]')
cb = fig.colorbar(sc, cax=fig.add_axes([0.915, 0.2, 0.012, 0.6]))
cb.set_label('mean error when masked [m]')
save(fig, 'error_maps')

# zone table (KNN RTT)
zone_rows = []
for zone in ['corridor', 'open', 'gap edge']:
    z7 = cs[(cs.model == 'knn') & (cs.features == 'RTT') & (cs.tau == 'none') & (cs.zone == zone)]
    z8 = as_[(as_.model == 'knn') & (as_.features == 'RTT') & (as_['mode'] == 'regular') & (as_.zone == zone)]
    zone_rows.append(f'{zone} & {z7[z7.combiner == "top1"]["mean"].mean():.2f} & '
                     f'{z7[z7.combiner == "equal_centroid"]["mean"].mean():.2f} & '
                     f'{z8[z8.fill == "delaunay"]["mean"].mean():.2f} \\\\')
write('tab_zones.tex', '\n'.join([
    r'\begin{tabular}{l rrr}', r'\toprule', r'zone & top-1 & eq.\ centroid & Delaunay \\', r'\midrule',
    *zone_rows, r'\bottomrule', r'\end{tabular}', '']))

# share within 1 m at masked RPs (KNN/SVM, RTT)
le_rows = []
for m in ['knn', 'svm', 'dt']:
    (t, cb), _ = best_combo('RTT', m)
    t1 = cs[(cs.model == m) & (cs.features == 'RTT') & (cs.tau == 'none') & (cs.combiner == 'top1')]['le1'].mean()
    c7 = cs[(cs.model == m) & (cs.features == 'RTT') & (cs.tau == t) & (cs.combiner == cb)]['le1'].mean()
    s = ak.loc[('RTT', m)].drop([(md, 'none') for md in ['regular', 'dense']])
    md, fl = s.idxmin()
    i8 = as_[(as_.model == m) & (as_.features == 'RTT') & (as_['mode'] == md) & (as_.fill == fl)]['le1'].mean()
    le_rows.append(f'{MODEL_LABEL[m]} & {t1:.0%} & {c7:.0%} & {i8:.0%} \\\\'.replace('%', r'\%'))
write('tab_le1.tex', '\n'.join([
    r'\begin{tabular}{l rrr}', r'\toprule', r'RTT & top-1 & best combining & best interpolation \\', r'\midrule',
    *le_rows, r'\bottomrule', r'\end{tabular}', '']))


# ---------------------------------------------------------------- Step 8: how good is the interpolated map itself?
# Same 60 plans and fills as Step 8. Interpolated value at a masked RP = weighted mean (Step 8 weights) of the
# training means (samples 0-49) of its source RPs, per feature, over the sources that heard the AP.
# Compared with the test mean (samples 50-99) measured at that RP.
S = load_samples(ROOT / 'NLoS_EETAC.csv', meta['ap_mac'], rps)
IMETRICS = ['RTT', 'RSSI_FTM']
icols = [feat(ap, m) for m in IMETRICS for ap in meta['aps']]
tr = S[S.k < 50].groupby('rp')[icols].mean()
te = S[S.k >= 50].groupby('rp')[icols].mean()
aplans = pd.read_csv(IP / 'data' / 'aug_plans.csv')
IFILLS = ['delaunay', 'harmonic', 'geodesic_idw']
recs = []
for _, pl in aplans[aplans.p > 0].iterrows():
    hidden = [int(h) for h in str(pl['hidden']).split()]
    surveyed = [n for n in G if n not in hidden]
    for fl in IFILLS:
        W, _ = augment.interp_weights(fl, G, surveyed, hidden)
        for r, (src, w) in W.items():
            M = tr.loc[src, icols].to_numpy()
            ok = ~np.isnan(M)
            wv = w[:, None] * ok
            with np.errstate(invalid='ignore', divide='ignore'):
                pred = (np.where(ok, M, 0) * wv).sum(axis=0) / wv.sum(axis=0)
            recs.append((pl['p'], pl['trial'], fl, r, pred))
iv = pd.DataFrame([(p_, t_, fl, r, c, v, te.loc[r, c]) for p_, t_, fl, r, pred in recs for c, v in zip(icols, pred)],
                  columns=['p', 'trial', 'fill', 'rp', 'col', 'pred', 'actual']).dropna()
iv['metric'] = iv['col'].str.split('|').str[1]
iv['err'] = (iv['pred'] - iv['actual']).abs()
mae = iv.groupby(['fill', 'metric'])['err'].mean()

# reference 1: same RP, training mean vs test mean (measurement noise floor)
# reference 2: two neighbouring RPs (<= 1.2 m apart), test means (how much the signal changes per step)
ref = {}
for m in IMETRICS:
    cm = [c for c in icols if c.endswith('|' + m)]
    ref[('same', m)] = (tr[cm] - te[cm]).abs().stack().mean()
    ref[('nb', m)] = pd.concat([(te.loc[u, cm] - te.loc[v, cm]).abs() for u, v in G.edges]).dropna().mean()

# can the interpolated RTT fingerprint be told apart? nearest real (test-mean) RTT fingerprint = the RP itself,
# or the RP or one of its graph neighbours (missing APs -> the 60 m sentinel, as in the classifiers)
rtt_cols = [feat(ap, 'RTT') for ap in meta['aps']]
T = te[rtt_cols].fillna(60).to_numpy()
idx = te.index.to_numpy()
hit = []
for _, _, fl, r, pred in recs:
    v = np.nan_to_num(pred[:len(rtt_cols)], nan=60.0)
    nn = idx[np.argmin(np.linalg.norm(T - v, axis=1))]
    hit.append((fl, nn == r, nn == r or G.has_edge(r, nn)))
hit = pd.DataFrame(hit, columns=['fill', 'exact', 'near']).groupby('fill').mean()

rows = [f'{FILL_LABEL[fl]} & {mae.loc[(fl, "RTT")]:.2f} & {mae.loc[(fl, "RSSI_FTM")]:.1f} & '
        f'{hit.loc[fl, "exact"]:.0%} & {hit.loc[fl, "near"]:.0%} \\\\'.replace('%', r'\%') for fl in IFILLS]
write('tab_interp_map.tex', '\n'.join([
    r'\begin{tabular}{l rr rr}', r'\toprule',
    r' & \multicolumn{2}{c}{mean abs.\ error} & \multicolumn{2}{c}{nearest RTT fingerprint} \\',
    r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
    r'fill & RTT [m] & RSSI\textsubscript{FTM} [dB] & itself & itself or nbr. \\', r'\midrule',
    *rows, r'\midrule',
    f'{{\\itshape same RP, other samples}} & {ref[("same", "RTT")]:.2f} & {ref[("same", "RSSI_FTM")]:.1f} & & \\\\',
    f'{{\\itshape neighbouring RPs}} & {ref[("nb", "RTT")]:.2f} & {ref[("nb", "RSSI_FTM")]:.1f} & & \\\\',
    r'\bottomrule', r'\end{tabular}', '']))

fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
for ax, m, unit in zip(axes, IMETRICS, ['m', 'dBm']):
    d = iv[(iv.fill == 'delaunay') & (iv.metric == m)]
    ax.scatter(d['actual'], d['pred'], s=5, color=BLUE, alpha=0.25, lw=0)
    lo, hi = np.nanpercentile(np.r_[d['actual'], d['pred']], [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    ax.set_xlabel(f'measured [{unit}]')
    ax.set_ylabel(f'interpolated [{unit}]')
    ax.set_title(f'{"RTT" if m == "RTT" else "RSSI$_{FTM}$"} · Delaunay · MAE {mae.loc[("delaunay", m)]:.2f} {unit}')
fig.tight_layout()
save(fig, 'interp_map_scatter')

(OUT / '.stamp').touch()
