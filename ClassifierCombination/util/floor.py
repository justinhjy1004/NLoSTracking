"""Floor, samples and survey plans for ClassifierCombination (copied from Smoothness/util so this folder stands alone).

    load_floor     RP table (rp, x, y) and the floor metadata (APs, MAC addresses, known AP positions) from data/
    load_samples   one row per sample: rp, x, y, k (sample index 0..99) and one column per AP|metric, NaN = not heard
    floor_graph    1.2 m adjacency graph over all RPs (edge attr length; node attrs pos, degree, pinned)
    rp_means       per-RP mean of each feature over a subset of the samples
    sample_mask    randomized greedy independent set (the survey plans), identical to Smoothness/util/masking.py

Metrics: RSSI (passive scan, dBm), RTT (FTM distance, m), RSSI_FTM (dBm) and RTT_SD (σ, the std of the RTT distance
within one FTM burst, m).
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

METRIC_SUFFIX = {'RSSI': '0_value', 'RTT': '1_value', 'RSSI_FTM': '2_value', 'RTT_SD': '1_error'}
MISSING = {'RSSI': -100, 'RTT': -1000, 'RSSI_FTM': -1000, 'RTT_SD': -1000}   # placeholders in the CSV
P_VALUES = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def feat(ap, metric):
    return f'{ap}|{metric}'


def load_floor(folder='data'):
    """(all_rps DataFrame rp/x/y, meta dict with aps, ap_mac, ap_coords)."""
    folder = Path(folder)
    meta = json.loads((folder / 'floor_meta.json').read_text())
    return pd.read_csv(folder / 'rps.csv'), meta


def load_samples(path, ap_mac, all_rps):
    """One row per sample: rp, x, y, k (sample index within its RP, 0..99) and one column per AP|metric."""
    df = pd.read_csv(path, sep=';')
    out = df[['x', 'y']].copy()
    for ap, mac in ap_mac.items():
        for m, suf in METRIC_SUFFIX.items():
            col = df[f'{mac}#{suf}']
            out[feat(ap, m)] = col.where(col != MISSING[m])
    out = out.merge(all_rps[['rp', 'x', 'y']], on=['x', 'y'], how='left', validate='many_to_one')
    out['k'] = out.groupby('rp').cumcount()
    return out


def floor_graph(all_rps, radius=1.2):
    """Graph over every RP of the floor (node = rp, attrs pos; edge attr length)."""
    rps = all_rps.sort_values('rp').reset_index(drop=True)
    xy = rps[['x', 'y']].to_numpy(float)
    D = squareform(pdist(xy))
    G = nx.Graph()
    for r, (x, y) in zip(rps['rp'], xy):
        G.add_node(int(r), pos=(x, y))
    ii, jj = np.where((D > 0) & (D <= radius + 1e-9))
    for i, j in zip(ii, jj):
        if i < j:
            G.add_edge(int(rps['rp'][i]), int(rps['rp'][j]), length=float(D[i, j]))
    for n in G.nodes:
        G.nodes[n]['degree'] = G.degree[n]
        G.nodes[n]['pinned'] = G.degree[n] <= 1
    return G


def rp_means(samples, features, ks=None):
    """Per-RP mean of each feature over the samples whose index k is in `ks` (all if None). Index = rp."""
    s = samples if ks is None else samples[samples['k'].isin(ks)]
    return s.groupby('rp')[features].mean().sort_index()


def sample_mask(G, p, rng):
    """Shuffle the unpinned nodes; mask each one with probability p if none of its neighbours is masked."""
    candidates = np.array(sorted(n for n, pinned in G.nodes(data='pinned') if not pinned))
    rng.shuffle(candidates)
    masked = set()
    for n in candidates:
        if rng.random() < p and not any(nb in masked for nb in G.neighbors(n)):
            masked.add(int(n))
    return masked
