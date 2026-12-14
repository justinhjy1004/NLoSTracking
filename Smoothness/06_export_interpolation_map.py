"""Build Interpolation_Visualization.html: a standalone companion to 04_interpolation_benchmark / 05_interpolation_diagnostics.

Reads only the saved benchmark (data/benchmark_results.csv.gz, data/masks.csv) and the per-(AP, metric) graphs
(data/graph_*.csv). Aggregates per RP for every (AP, metric, method, p level), embeds the result as JSON in
util/interpolation_map_template.html and writes Interpolation_Visualization.html.

Per masked RP (over the masks that masked it):
    mae, bias        mean |error| and mean error over the masks where the method gives a value
    mean_pred        mean prediction;  nan_rate  share of masks with no prediction (pruned Delaunay / outside the hull)
    n_masked         how many masks masked the RP
    mae_common       mae on common support: only the masks where Delaunay gives a value (as in 05)

    ../venv/bin/python 06_export_interpolation_map.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from util.interpolators import METHODS

HERE = Path(__file__).resolve().parent
METHOD_LABEL = {'delaunay': 'Delaunay', 'pruned_delaunay': 'Pruned Delaunay',
                'harmonic': 'Graph harmonic', 'geodesic_idw': 'Geodesic IDW'}
METHOD_INFO = {
    'delaunay': 'linear on the 2D Delaunay triangulation of the observed RPs (Euclidean shortcuts across the gap)',
    'pruned_delaunay': 'Delaunay without triangles that have an edge > 2.5 m (no value there)',
    'harmonic': '1-hop inverse-distance mean of the observed graph neighbours',
    'geodesic_idw': 'inverse squared shortest-path distance to every observed RP',
}


def zone_of(x, y):
    return np.select([y <= 6, (y == 7) & (x > 1) & (x < 20.5)], ['corridor', 'gap edge'], 'open')


def r(values, nd=2):
    return [None if pd.isna(v) else round(float(v), nd) for v in values]


def payload():
    meta = json.loads((HERE / 'data' / 'graph_meta.json').read_text())
    aps, metrics = meta['aps'], meta['metrics']
    nodes = pd.read_csv(HERE / 'data' / 'graph_nodes.csv')
    edges = pd.read_csv(HERE / 'data' / 'graph_edges.csv')
    all_rps = pd.read_csv(HERE / 'data' / 'rps.csv').sort_values('rp')
    res = pd.read_csv(HERE / 'data' / 'benchmark_results.csv.gz')
    masks = pd.read_csv(HERE / 'data' / 'masks.csv', keep_default_na=False)
    methods = [m for m in METHODS if m in set(res['method'])]
    p_values = sorted(res['p'].unique())
    p_levels = ['all'] + [f'{p:g}' for p in p_values]

    # common support: (mask, rp) where Delaunay gives a value
    key = ['AP', 'metric', 'p', 'trial', 'rp']
    ok = res[res['method'] == 'delaunay'].set_index(key)['predicted'].notna().rename('common')
    res = res.join(ok, on=key)
    res['abs_common'] = res['abs_error'].where(res['common'])

    pos = {int(rr): (float(x), float(y)) for rr, x, y in all_rps[['rp', 'x', 'y']].itertuples(index=False)}
    graphs, stats, common_n, rates = {}, {}, {}, {}
    for (ap, metric), nd in nodes.groupby(['AP', 'metric'], sort=False):
        gk = f'{ap}|{metric}'
        nd = nd.sort_values('rp')
        ids = nd['rp'].astype(int).tolist()
        ed = edges[(edges['AP'] == ap) & (edges['metric'] == metric)]
        graphs[gk] = {'rp': ids, 'actual': r(nd['mean']), 'pinned': nd['pinned'].astype(bool).tolist(),
                      'degree': nd['degree'].astype(int).tolist(), 'n_valid': nd['n_valid'].astype(int).tolist(),
                      'edges': [[*pos[int(u)], *pos[int(v)]] for u, v in ed[['u', 'v']].itertuples(index=False)]}
        m_am = masks[(masks['AP'] == ap) & (masks['metric'] == metric)]
        rates[gk] = {f'{p:g}': round(float(x), 4) for p, x in m_am.groupby('p')['rate'].mean().items()}
        d_am = res[(res['AP'] == ap) & (res['metric'] == metric)]
        for level in p_levels:
            d = d_am if level == 'all' else d_am[d_am['p'] == float(level)]
            one = d[d['method'] == methods[0]].groupby('rp')
            common_n[f'{gk}|{level}'] = one['common'].sum().reindex(ids).fillna(0).astype(int).tolist()
            n_masked = one.size().reindex(ids).fillna(0).astype(int).tolist()
            for method in methods:
                g = d[d['method'] == method].groupby('rp')
                st = pd.DataFrame({'mae': g['abs_error'].mean(), 'bias': g['error'].mean(),
                                   'mean_pred': g['predicted'].mean(),
                                   'nan_rate': g['predicted'].apply(lambda s: s.isna().mean()),
                                   'mae_common': g['abs_common'].mean()}).reindex(ids)
                stats[f'{gk}|{method}|{level}'] = [r(st['mae']), r(st['bias']), r(st['mean_pred']),
                                                   r(st['nan_rate'], 3), r(st['mae_common']), n_masked]

    # fixed colour ranges per metric, so maps are comparable across APs, methods and p
    ranges = {}
    for metric in metrics:
        d = res[(res['metric'] == metric)]
        per_rp = d.groupby(['AP', 'method', 'rp']).agg(mae=('abs_error', 'mean'), bias=('error', 'mean'))
        act = nodes[nodes['metric'] == metric]['mean']
        ranges[metric] = {'mae': [0, round(float(np.nanpercentile(per_rp['mae'], 98)), 2)],
                          'bias': round(float(np.nanpercentile(per_rp['bias'].abs(), 98)), 2),
                          'value': [round(float(np.nanpercentile(act, 2)), 2), round(float(np.nanpercentile(act, 98)), 2)]}

    return {
        'APS': aps, 'METRICS': metrics, 'METRIC_UNIT': meta['metric_unit'], 'METHODS': methods,
        'METHOD_LABEL': METHOD_LABEL, 'METHOD_INFO': METHOD_INFO, 'P_LEVELS': p_levels, 'RATE': rates,
        'AP_COORDS': {k: list(v) for k, v in meta['ap_coords'].items()}, 'AP_MAC': meta['ap_mac'],
        'all_rp': {'id': all_rps['rp'].astype(int).tolist(), 'x': all_rps['x'].tolist(), 'y': all_rps['y'].tolist(),
                   'zone': zone_of(all_rps['x'], all_rps['y']).tolist()},
        'graphs': graphs, 'stats': stats, 'common_n': common_n, 'ranges': ranges,
        'n_trials': {level: int(masks['trial'].nunique() * (len(p_values) if level == 'all' else 1)) for level in p_levels},
    }


if __name__ == '__main__':
    data = payload()
    template = (HERE / 'util' / 'interpolation_map_template.html').read_text()
    out = template.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':'), ensure_ascii=False))
    (HERE / 'Interpolation_Visualization.html').write_text(out)
    print(f"wrote Interpolation_Visualization.html ({len(out.encode()) / 1024 / 1024:.1f} MiB, "
          f"{len(data['stats'])} map layers)")
