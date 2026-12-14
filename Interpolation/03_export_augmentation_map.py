"""Build Augmentation_Visualization.html: an interactive companion to 01_augmented_classifiers / 02_augmentation_diagnostics.

Reads only the saved results (data/aug_rp_summary.csv.gz, data/aug_plans.csv), aggregates them per RP for every
(model, features, fill, mode, survey density p, users on skipped / surveyed RPs), embeds the result as JSON in
util/augmentation_map_template.html and writes Augmentation_Visualization.html.

    ../venv/bin/python 03_export_augmentation_map.py
"""
import json
from pathlib import Path

import pandas as pd

from util.augment import FILLS, MODES
from util.fingerprint import MODELS
from util.floor import load_floor, floor_graph

HERE = Path(__file__).resolve().parent
MODEL_LABEL = {'knn': 'KNN (k=10)', 'svm': 'SVM (RBF)', 'dt': 'Decision tree'}
FEATURES = ['RTT', 'RTT+RSSI_FTM']
FILL_INFO = {
    'none': 'no synthetic samples: the classifier only knows the surveyed RPs (Step 7 top-1)',
    'delaunay': 'barycentric weights of the Delaunay triangle of surveyed RPs',
    'geodesic_idw': 'inverse squared geodesic distance to every surveyed RP',
    'harmonic': 'inverse distance to the surveyed graph neighbours (1 hop)',
}
MODE_INFO = {'regular': 'classes = RPs', 'dense': 'classes = RPs + edge midpoints (0.6 m)'}
SETS = {True: 'skipped', False: 'surveyed'}


def ints(values, scale):
    """Per-RP values -> ints (value * scale), None for missing."""
    return [None if pd.isna(v) else int(round(v * scale)) for v in values]


def payload():
    all_rps, meta = load_floor(HERE / 'data')
    G = floor_graph(all_rps)
    rps = sorted(G.nodes)
    xy = all_rps.set_index('rp').loc[rps, ['x', 'y']].astype(float)

    res = pd.read_csv(HERE / 'data' / 'aug_rp_summary.csv.gz')
    plans = pd.read_csv(HERE / 'data' / 'aug_plans.csv', keep_default_na=False)
    models = [m for m in MODELS if m in set(res['model'])]
    p_values = sorted(res['p'].unique())
    p_levels = ['all'] + [f'{p:g}' for p in p_values if p > 0] + ['0']
    rate = plans.groupby('p')['rate'].mean()

    def rows_for(level):
        return res[res['p'] > 0] if level == 'all' else res[res['p'] == float(level)]

    zone = res.drop_duplicates('rp').set_index('rp').loc[rps, 'zone'].tolist()
    degree = [int(G.degree[r]) for r in rps]

    # how many plans put each RP in each set, per level (the same for every configuration)
    one = res[(res['model'] == models[0]) & (res['features'] == FEATURES[0]) & (res['fill'] == 'none')
              & (res['mode'] == 'regular')]
    counts = {}
    for level in p_levels:
        d = one[one['p'] > 0] if level == 'all' else one[one['p'] == float(level)]
        counts[level] = {SETS[m]: d[d['masked'] == m].groupby('rp').size().reindex(rps, fill_value=0).tolist()
                         for m in (True, False)}

    # per-RP aggregates: mean over the plans in which the RP was in that set
    stats = {}
    cols = ['mean', 'p90', 'le1', 'pred_mid']
    for level in p_levels:
        g = rows_for(level).groupby(['model', 'features', 'fill', 'mode', 'masked', 'rp'])[cols].mean()
        for key, block in g.groupby(level=[0, 1, 2, 3, 4]):
            model, fs, fill, mode, masked = key
            b = block.droplevel([0, 1, 2, 3, 4]).reindex(rps)
            stats[f'{model}|{fs}|{fill}|{mode}|{level}|{SETS[masked]}'] = [
                ints(b['mean'], 100), ints(b['p90'], 100), ints(b['le1'], 1000), ints(b['pred_mid'], 1000)]

    edges = [[*G.nodes[u]['pos'], *G.nodes[v]['pos']] for u, v in G.edges]
    mids = [[(G.nodes[u]['pos'][0] + G.nodes[v]['pos'][0]) / 2, (G.nodes[u]['pos'][1] + G.nodes[v]['pos'][1]) / 2]
            for u, v in G.edges]
    return {
        'MODELS': models, 'MODEL_LABEL': MODEL_LABEL, 'FEATURES': FEATURES,
        'FILLS': FILLS, 'FILL_INFO': FILL_INFO, 'MODES': MODES, 'MODE_INFO': MODE_INFO,
        'P_LEVELS': p_levels, 'RATE': {f'{p:g}': round(float(r), 4) for p, r in rate.items()},
        'AP_COORDS': {k: list(v) for k, v in meta['ap_coords'].items()},
        'rp': {'id': rps, 'x': xy['x'].tolist(), 'y': xy['y'].tolist(), 'zone': zone, 'degree': degree,
               'pinned': [bool(G.nodes[r]['pinned']) for r in rps]},
        'edges': edges, 'mids': mids, 'counts': counts, 'stats': stats,
        'n_plans': {level: int((plans['p'] > 0).sum()) if level == 'all'
                    else int((plans['p'] == float(level)).sum()) for level in p_levels},
    }


if __name__ == '__main__':
    data = payload()
    template = (HERE / 'util' / 'augmentation_map_template.html').read_text()
    out = template.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':'), ensure_ascii=False))
    (HERE / 'Augmentation_Visualization.html').write_text(out)
    print(f"wrote Augmentation_Visualization.html ({len(out.encode()) / 1024 / 1024:.1f} MiB, "
          f"{len(data['stats'])} map layers)")
