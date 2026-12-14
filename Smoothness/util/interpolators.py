"""Exact interpolators on the (AP, metric) RP graphs and the benchmark runner (Steps 3-4, 04_interpolation_benchmark.ipynb).

All methods share one signature:

    interpolate(method, G, observed, query) -> np.ndarray      (one prediction per query rp, NaN if undefined)

    G         networkx graph from util.graphs (node attrs: pos, value, degree, pinned; edge attr: length)
    observed  {rp: value} of the RPs that are not masked
    query     list of rp ids to predict

Every method is exact: a query rp that is in `observed` gets its own value back.

Methods
    delaunay         linear interpolation on the 2D Delaunay triangulation of the observed RPs (Euclidean shortcuts)
    pruned_delaunay  the same, but triangles with an edge longer than PRUNE_MAX_EDGE are dropped -> NaN there
    harmonic         1-hop inverse-distance weighted mean of the observed graph neighbours
    geodesic_idw     inverse-distance weighting (power Q) over all observed RPs, with shortest-path graph distance
"""
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError

METHODS = ['delaunay', 'pruned_delaunay', 'harmonic', 'geodesic_idw']
PRUNE_MAX_EDGE = 2.5   # m
IDW_POWER = 2          # q of the geodesic IDW
CORRIDOR_MAX_Y = 6     # RPs with y <= this lie on the 1D corridors (x = 1, x = 20.5) or the y = 0 row


def region_of(x, y):
    """'corridor' for the 1D part of the floor (y <= 6), 'open' for the 2D band and room (y >= 7)."""
    return np.where(np.asarray(y) <= CORRIDOR_MAX_Y, 'corridor', 'open')


# ---------------------------------------------------------------- helpers

def _xy(G, nodes):
    return np.array([G.nodes[n]['pos'] for n in nodes], dtype=float).reshape(-1, 2)


_GEO_CACHE = {}


def geodesic_distances(G):
    """All-pairs shortest-path lengths (edge attr 'length') as {u: {v: d}}, cached per graph object."""
    key = id(G)
    if key not in _GEO_CACHE or _GEO_CACHE[key][0] is not G:
        _GEO_CACHE[key] = (G, dict(nx.all_pairs_dijkstra_path_length(G, weight='length')))
    return _GEO_CACHE[key][1]


# ---------------------------------------------------------------- methods (query rps are all unobserved here)

def _delaunay(G, obs_nodes, obs_vals, query):
    # Same barycentric lookup as the pruned version, with no edge limit. A small tolerance keeps query points
    # that lie exactly on a hull edge (e.g. the y = 0 row) inside, where qhull's own find_simplex can miss them.
    return _pruned_delaunay(G, obs_nodes, obs_vals, query, max_edge=np.inf)


def _pruned_delaunay(G, obs_nodes, obs_vals, query, max_edge=PRUNE_MAX_EDGE, tol=1e-9):
    out = np.full(len(query), np.nan)
    if len(obs_nodes) < 3:
        return out
    pts = _xy(G, obs_nodes)
    try:
        tri = Delaunay(pts)
    except QhullError:
        return out
    simp = tri.simplices
    edges = np.stack([np.linalg.norm(pts[simp[:, i]] - pts[simp[:, j]], axis=1)
                      for i, j in ((0, 1), (1, 2), (0, 2))], axis=1)
    keep = edges.max(axis=1) <= max_edge + 1e-9
    if not keep.any():
        return out
    simp, T = simp[keep], tri.transform[keep]           # T[:, :2] inverse affine, T[:, 2] reference vertex
    q = _xy(G, query)
    b = np.einsum('kij,qkj->qki', T[:, :2], q[:, None, :] - T[None, :, 2])     # (Q, K, 2)
    bary = np.concatenate([b, 1 - b.sum(axis=2, keepdims=True)], axis=2)        # (Q, K, 3)
    inside = (bary >= -tol).all(axis=2)
    for i in range(len(query)):
        ks = np.flatnonzero(inside[i])
        if len(ks):
            k = ks[0]
            out[i] = bary[i, k] @ obs_vals[simp[k]]
    return out


def _harmonic(G, observed, query):
    out = np.full(len(query), np.nan)
    for i, n in enumerate(query):
        nb = [(observed[v], d) for v, d in ((v, G.edges[n, v]['length']) for v in G.neighbors(n)) if v in observed]
        if nb:
            vals, d = map(np.array, zip(*nb))
            w = 1 / d
            out[i] = (w * vals).sum() / w.sum()
    return out


def _geodesic_idw(G, observed, query, power=IDW_POWER):
    dist = geodesic_distances(G)
    out = np.full(len(query), np.nan)
    for i, n in enumerate(query):
        pairs = [(observed[v], d) for v, d in dist[n].items() if v in observed and d > 0]
        if pairs:
            vals, d = map(np.array, zip(*pairs))
            w = d ** -float(power)
            out[i] = (w * vals).sum() / w.sum()
    return out


# ---------------------------------------------------------------- public interface

def interpolate(method, G, observed, query):
    """Predict the value at each rp in `query` from `observed` ({rp: value}) with `method` (see METHODS)."""
    query = list(query)
    out = np.full(len(query), np.nan)
    known = np.array([n in observed for n in query], dtype=bool)
    out[known] = [observed[n] for n in np.array(query, dtype=object)[known]]
    todo = [n for n, k in zip(query, known) if not k]
    if not todo:
        return out

    if method in ('delaunay', 'pruned_delaunay'):
        obs_nodes = list(observed)
        obs_vals = np.array([observed[n] for n in obs_nodes], dtype=float)
        fn = _delaunay if method == 'delaunay' else _pruned_delaunay
        pred = fn(G, obs_nodes, obs_vals, todo)
    elif method == 'harmonic':
        pred = _harmonic(G, observed, todo)
    elif method == 'geodesic_idw':
        pred = _geodesic_idw(G, observed, todo)
    else:
        raise ValueError(f'unknown method {method!r}; choose from {METHODS}')
    out[~known] = pred
    return out


def split_observed(G, masked):
    """{rp: value} of every node of G that is not in `masked`."""
    masked = set(masked)
    return {n: v for n, v in G.nodes(data='value') if n not in masked}


def run_benchmark(graphs, masks, methods=METHODS, verbose=True):
    """Interpolate every mask with every method and return one row per (mask, method, masked rp).

    masks: DataFrame from util.masking.generate_masks.
    Columns: AP, metric, p, trial, rate, method, rp, x, y, degree, region, actual, predicted, error, abs_error
    (error = predicted - actual).
    """
    t0 = time.perf_counter()
    parts = []
    for (ap, metric), grp in masks.groupby(['AP', 'metric'], sort=False):
        G = graphs[(ap, metric)]['G']
        geodesic_distances(G)
        for m in grp.itertuples(index=False):
            query = list(m.masked)
            if not query:
                continue
            observed = split_observed(G, query)
            xy = _xy(G, query)
            base = {'AP': ap, 'metric': metric, 'p': m.p, 'trial': m.trial, 'rate': m.rate,
                    'rp': query, 'x': xy[:, 0], 'y': xy[:, 1],
                    'degree': [G.nodes[n]['degree'] for n in query],
                    'actual': [G.nodes[n]['value'] for n in query]}
            for method in methods:
                parts.append(pd.DataFrame({**base, 'method': method,
                                           'predicted': interpolate(method, G, observed, query)}))
        if verbose:
            print(f'{ap} {metric:8s} done ({time.perf_counter() - t0:5.1f} s)')
    res = pd.concat(parts, ignore_index=True)
    res['region'] = region_of(res['x'], res['y'])
    res['error'] = res['predicted'] - res['actual']
    res['abs_error'] = res['error'].abs()
    cols = ['AP', 'metric', 'p', 'trial', 'rate', 'method', 'rp', 'x', 'y', 'degree', 'region',
            'actual', 'predicted', 'error', 'abs_error']
    return res[cols]
