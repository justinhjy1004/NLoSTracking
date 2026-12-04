"""Build 03_ap_map.html: the interactive AP map from 01_smoothness.ipynb as a standalone Plotly.js page.

Runs the notebook's data cells (everything before the plots) to get df_rp, AP_COORDS,
AP_MAC, METRICS, METRIC_UNIT, STATS, ERROR_METRICS and DIVERGING_METRICS, embeds them as JSON in util/ap_map_template.html
and writes 03_ap_map.html.

    ../venv/bin/python 02_export_ap_map.py
"""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def notebook_namespace():
    nb = json.loads((HERE / '01_smoothness.ipynb').read_text())
    os.chdir(HERE)   # the notebook's DATA_PATH is relative to this folder
    ns = {}
    for cell in nb['cells']:
        src = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or not src.strip():
            continue
        if 'plt.subplots' in src or 'make_map' in src:   # plotting cells: not needed
            continue
        exec(src, ns)
    return ns


def payload(ns):
    df_rp = ns['df_rp']
    cols = [c for c in df_rp.columns if c not in ('AP', 'x', 'y')]
    clean = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)
    rp = {}
    for ap, d in df_rp.groupby('AP', sort=False):
        rp[ap] = {'x': d['x'].tolist(), 'y': d['y'].tolist(),
                  **{c: [clean(v) for v in d[c]] for c in cols}}
    return {
        'APS': list(ns['AP_MAC']),
        'AP_MAC': ns['AP_MAC'],
        'AP_COORDS': {k: list(v) for k, v in ns['AP_COORDS'].items()},
        'METRICS': ns['METRICS'],
        'METRIC_UNIT': ns['METRIC_UNIT'],
        'ERROR_METRICS': ns['ERROR_METRICS'],
        'DIVERGING_METRICS': ns['DIVERGING_METRICS'],
        'STATS': list(ns['STATS']),
        'rp': rp,
    }


if __name__ == '__main__':
    data = payload(notebook_namespace())
    template = (HERE / 'util' / 'ap_map_template.html').read_text()
    out = template.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
    (HERE / 'AP_Visualization.html').write_text(out)
    print(f"wrote AP_Visualization.html ({len(out) / 1024:.0f} KiB)")
