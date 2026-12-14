"""Build Classifier_Visualization.html: an interactive companion to 01_classifier_topn / 02_classifier_diagnostics.

Reads only the saved results (data/classifier_rp_summary.csv.gz, data/classifier_plans.csv), aggregates them per RP for every (model, features, threshold, combiner, survey density p,
users on skipped / surveyed RPs), embeds the result as JSON in util/classifier_map_template.html and writes
Classifier_Visualization.html.

    ../venv/bin/python 03_export_classifier_map.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from util.fingerprint import COMBINERS, MODELS
from util.floor import load_floor, floor_graph

HERE = Path(__file__).resolve().parent
MODEL_LABEL = {'knn': 'KNN (k=10)', 'svm': 'SVM (RBF)', 'dt': 'Decision tree'}
TAUS = ['0.25', '0.1', 'none']
N_CAND = 5
FEATURES = ['RSSI', 'RTT', 'RTT+σ', 'RTT+RSSI_FTM', 'all']
COMBINER_INFO = {
    'top1': 'the best candidate (discrete answer)',
    'centroid': 'probability-weighted mean of the candidates',
    'equal_centroid': 'unweighted mean of the candidates',
    'geodesic': 'point on the graph minimising Σ w·d_geo²',
}
SETS = {True: 'skipped', False: 'surveyed'}


def ints(values, scale):
    """Per-RP values -> ints (value * scale), None for missing."""
    return [None if pd.isna(v) else int(round(v * scale)) for v in values]


def payload():
    all_rps, meta = load_floor(HERE / 'data')
    G = floor_graph(all_rps)
    rps = sorted(G.nodes)
    xy = all_rps.set_index('rp').loc[rps, ['x', 'y']].astype(float)

    res = pd.read_csv(HERE / 'data' / 'classifier_rp_summary.csv.gz', dtype={'tau': str})
    plans = pd.read_csv(HERE / 'data' / 'classifier_plans.csv', keep_default_na=False)
    models = [m for m in MODELS if m in set(res['model'])]
    taus = [t for t in TAUS if t in set(res['tau'])]
    p_values = sorted(res['p'].unique())
    p_levels = ['all'] + [f'{p:g}' for p in p_values if p > 0] + ['0']
    level_of = lambda p: f'{p:g}'
    rate = plans.groupby('p')['rate'].mean()

    # per p level: the rows it covers ('all' = every sparse plan, p > 0)
    def rows_for(level):
        return res[res['p'] > 0] if level == 'all' else res[res['p'] == float(level)]

    zone = res.drop_duplicates('rp').set_index('rp').loc[rps, 'zone'].tolist()
    degree = [int(G.degree[r]) for r in rps]

    # how many plans put each RP in each set, per level (independent of model / features / config / combiner)
    one = res[(res['model'] == models[0]) & (res['features'] == FEATURES[0]) & (res['tau'] == taus[0])
              & (res['combiner'] == 'top1')]
    counts = {}
    for level in p_levels:
        d = one[one['p'] > 0] if level == 'all' else one[one['p'] == float(level)]
        counts[level] = {SETS[m]: d[d['masked'] == m].groupby('rp').size().reindex(rps, fill_value=0).tolist()
                         for m in (True, False)}

    # per-RP aggregates: mean over the plans in which the RP was in that set
    stats, ncand = {}, {}
    stat_cols = ['mean', 'p90', 'le1']
    for level in p_levels:
        d = rows_for(level)
        g = d.groupby(['model', 'features', 'tau', 'combiner', 'masked', 'rp'])[stat_cols + ['n_cand']].mean()
        for key, block in g.groupby(level=[0, 1, 2, 3, 4]):
            model, fs, tau, comb, masked = key
            b = block.droplevel([0, 1, 2, 3, 4]).reindex(rps)
            k = f'{model}|{fs}|{tau}|{comb}|{level}|{SETS[masked]}'
            stats[k] = [ints(b['mean'], 100), ints(b['p90'], 100), ints(b['le1'], 1000)]
            if comb == 'top1':
                ncand[f'{model}|{fs}|{tau}|{level}|{SETS[masked]}'] = ints(b['n_cand'], 100)

    edges = [[*G.nodes[u]['pos'], *G.nodes[v]['pos']] for u, v in G.edges]
    return {
        'MODELS': models, 'MODEL_LABEL': MODEL_LABEL, 'FEATURES': FEATURES,
        'N_CAND': N_CAND, 'TAUS': taus, 'COMBINERS': COMBINERS, 'COMBINER_INFO': COMBINER_INFO,
        'P_LEVELS': p_levels, 'RATE': {level_of(p): round(float(r), 4) for p, r in rate.items()},
        'AP_COORDS': {k: list(v) for k, v in meta['ap_coords'].items()},
        'rp': {'id': rps, 'x': xy['x'].tolist(), 'y': xy['y'].tolist(), 'zone': zone, 'degree': degree,
               'pinned': [bool(G.nodes[r]['pinned']) for r in rps]},
        'edges': edges, 'counts': counts, 'stats': stats, 'ncand': ncand,
        'n_plans': {level: int(plans[plans['p'] > 0].shape[0]) if level == 'all'
                    else int((plans['p'] == float(level)).sum()) for level in p_levels},
    }


if __name__ == '__main__':
    data = payload()
    template = (HERE / 'util' / 'classifier_map_template.html').read_text()
    out = template.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':'), ensure_ascii=False))
    (HERE / 'Classifier_Visualization.html').write_text(out)
    print(f"wrote Classifier_Visualization.html ({len(out.encode()) / 1024 / 1024:.1f} MiB, "
          f"{len(data['stats'])} map layers)")
