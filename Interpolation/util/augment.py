"""Signal-space augmentation of a sparse survey (01_augmented_classifiers.ipynb).

A survey plan skips some RPs. Before training a classifier we give it synthetic fingerprints:

    fill  (what the skipped RPs get)
        none          nothing: the classifier only knows the surveyed RPs (= ClassifierCombination top1)
        delaunay      barycentric weights of the Delaunay triangle of surveyed RPs that contains the skipped RP
        geodesic_idw  weights d_geo^-2 over every surveyed RP (shortest path on the floor graph)
        harmonic      weights 1/d over the surveyed graph neighbours (1 hop)

    mode
        regular       classes = the RPs
        dense         + one class at the midpoint of every graph edge whose two ends have samples (real or synthetic)

Every fill is a weighted mean of surveyed RPs, so a synthetic sample is built from REAL samples: for each of the
n synthetic samples, draw one random training sample of every source RP and take the weighted mean of the draws,
per feature, over the draws that heard the AP (weights renormalised; NaN if no draw has a value). A midpoint
sample is the same with weights 1/2, 1/2 over the edge's two ends. Mixing independent draws shrinks the spread
by about sqrt(sum w^2) compared with a real RP.

    interp_weights(fill, G, surveyed, hidden)  -> ({rp: (src, w)}, fallback rps)
    combine_draws(pools, src, w, n, rng)       -> (n, D) synthetic samples
    augment(train, G, hidden, fill, mode, cols, n, seed) -> (training DataFrame with 'label', 'kind', cols; class xy)
    run_plan(...)                              -> per-RP error rows of one plan (the benchmark unit, joblib-friendly)
"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

FILLS = ['none', 'delaunay', 'geodesic_idw', 'harmonic']
MODES = ['regular', 'dense']
IDW_POWER = 2
MID_OFFSET = 1000      # class id of the midpoint of edge e = MID_OFFSET + e (edges in sorted order)


# ---------------------------------------------------------------- interpolation weights

def _pos(G, nodes):
    return np.array([G.nodes[n]['pos'] for n in nodes], float).reshape(-1, 2)


def _harmonic(G, surveyed, r):
    nb = [(v, G.edges[r, v]['length']) for v in G.neighbors(r) if v in surveyed]
    if not nb:
        return None
    src, d = zip(*nb)
    w = 1 / np.array(d)
    return np.array(src), w / w.sum()


def _geodesic(dist, surveyed_list, r, power=IDW_POWER):
    pairs = [(v, dist[r][v]) for v in surveyed_list if v in dist[r] and dist[r][v] > 0]
    if not pairs:
        return None
    src, d = zip(*pairs)
    w = np.array(d) ** -float(power)
    return np.array(src), w / w.sum()


def _delaunay(G, surveyed_list, hidden, tol=1e-9):
    """{rp: (src, w)} for the hidden RPs inside the triangulation of the surveyed RPs (the others are missing).
    Same barycentric lookup as Smoothness/util/interpolators.py (with a small tolerance for hull edges)."""
    out = {}
    pts = _pos(G, surveyed_list)
    tri = Delaunay(pts)
    T, simp = tri.transform, tri.simplices
    q = _pos(G, hidden)
    b = np.einsum('kij,qkj->qki', T[:, :2], q[:, None, :] - T[None, :, 2])
    bary = np.concatenate([b, 1 - b.sum(axis=2, keepdims=True)], axis=2)       # (Q, K, 3)
    inside = (bary >= -tol).all(axis=2)
    for i, r in enumerate(hidden):
        ks = np.flatnonzero(inside[i])
        if len(ks):
            w = np.clip(bary[i, ks[0]], 0, None)
            keep = w > 1e-12                       # an RP on a triangle edge only uses the edge's two ends
            out[r] = (np.array(surveyed_list)[simp[ks[0]]][keep], w[keep] / w[keep].sum())
    return out


_DIST = {}


def geodesic_distances(G):
    """All-pairs shortest-path lengths on the floor graph, cached per graph object."""
    if id(G) not in _DIST or _DIST[id(G)][0] is not G:
        _DIST[id(G)] = (G, dict(nx.all_pairs_dijkstra_path_length(G, weight='length')))
    return _DIST[id(G)][1]


def interp_weights(fill, G, surveyed, hidden):
    """Weights of the surveyed source RPs for every hidden RP: ({rp: (src array, w array summing to 1)}, fallback).

    Delaunay is undefined outside the convex hull of the surveyed RPs: those RPs fall back to the harmonic weights
    and are listed in `fallback`."""
    surveyed = set(surveyed)
    s_list = sorted(surveyed)
    hidden = sorted(hidden)
    fallback = []
    if fill == 'harmonic':
        W = {r: _harmonic(G, surveyed, r) for r in hidden}
    elif fill == 'geodesic_idw':
        dist = geodesic_distances(G)
        W = {r: _geodesic(dist, s_list, r) for r in hidden}
    elif fill == 'delaunay':
        W = _delaunay(G, s_list, hidden) if hidden else {}
        for r in hidden:
            if r not in W:
                W[r] = _harmonic(G, surveyed, r)
                fallback.append(r)
    else:
        raise ValueError(f'unknown fill {fill!r}; choose from {FILLS[1:]}')
    missing = [r for r, v in W.items() if v is None]
    assert not missing, f'no surveyed source for {missing}'
    return W, fallback


# ---------------------------------------------------------------- synthetic samples

def combine_draws(pools, src, w, n, rng):
    """n synthetic samples: for each, one random row of every source pool, weighted mean per column over the
    non-NaN draws (weights renormalised). pools: {rp: (m, D) array}."""
    draws = np.stack([pools[s][rng.integers(0, len(pools[s]), n)] for s in src])     # (S, n, D)
    ok = ~np.isnan(draws)
    wv = np.asarray(w, float)[:, None, None] * ok
    with np.errstate(invalid='ignore', divide='ignore'):
        return (np.where(ok, draws, 0) * wv).sum(axis=0) / wv.sum(axis=0)


def edge_list(G):
    """Graph edges in a fixed order (u < v, sorted); midpoint class id = MID_OFFSET + index."""
    return sorted(tuple(sorted(e)) for e in G.edges)


def class_positions(G):
    """{class id: (x, y)} for every RP and every edge midpoint of the floor graph."""
    pos = {int(r): tuple(map(float, G.nodes[r]['pos'])) for r in G.nodes}
    for e, (u, v) in enumerate(edge_list(G)):
        pu, pv = np.array(G.nodes[u]['pos']), np.array(G.nodes[v]['pos'])
        pos[MID_OFFSET + e] = tuple((pu + pv) / 2)
    return pos


def augment(train, G, hidden, fill, mode, cols, n=50, seed=0):
    """Training set of one (plan, fill, mode).

    train: real training samples (column 'rp' and `cols`) of ALL RPs; the hidden ones are dropped here.
    Returns a DataFrame with columns label (class id), kind ('real' / 'synthetic' / 'midpoint') and `cols`;
    real rows come first, in the order of `train` (so fill 'none' + mode 'regular' is exactly the Step 7 set).

    The synthetic samples at the hidden RPs depend only on (seed, fill), so both modes share them. Each midpoint has
    its own generator (seed, edge), so midpoints between surveyed RPs are identical for every fill."""
    hidden = set(hidden)
    base = [int(v) for v in np.ravel(seed)]          # seed: an int or a list of ints
    real = train[~train['rp'].isin(hidden)]
    parts = [pd.DataFrame({'label': real['rp'].to_numpy(int), 'kind': 'real'}).join(
        real[cols].reset_index(drop=True))]
    pools = {int(r): g[cols].to_numpy(float) for r, g in real.groupby('rp')}

    if fill != 'none' and hidden:
        W, _ = interp_weights(fill, G, pools.keys(), hidden)
        rng = np.random.default_rng(base + [FILLS.index(fill)])
        for r in sorted(hidden):
            X = combine_draws(pools, *W[r], n, rng)
            pools[r] = X
            parts.append(pd.DataFrame(X, columns=cols).assign(label=r, kind='synthetic'))

    if mode == 'dense':
        for e, (u, v) in enumerate(edge_list(G)):
            if u in pools and v in pools:
                # one generator per edge: a midpoint between two surveyed RPs gets the same samples for every fill
                rng = np.random.default_rng(base + [99, e])
                X = combine_draws(pools, [u, v], [0.5, 0.5], n, rng)
                parts.append(pd.DataFrame(X, columns=cols).assign(label=MID_OFFSET + e, kind='midpoint'))
    elif mode != 'regular':
        raise ValueError(f'unknown mode {mode!r}; choose from {MODES}')

    out = pd.concat(parts, ignore_index=True)
    return out[['label', 'kind'] + list(cols)]


# ---------------------------------------------------------------- benchmark unit

def run_plan(plan, G, train, test, fs, scan, models, fills=FILLS, modes=MODES, n=50, seed=0):
    """Fit every (fill, mode, features, model) on one plan and score top-1 on the test samples.

    plan: dict p, trial, hidden. test: real test samples of every RP, sorted by (rp, k), equal count per RP.
    Returns a DataFrame: one row per (fill, mode, features, model, rp) with masked, n_classes, the error
    statistics of the RP's queries (mean, median, p90, le1, le05) and pred_mid (share of answers on a midpoint)."""
    from util.fingerprint import ClusteredClassifier, impute, rp_summary

    rps = sorted(G.nodes)
    pos = class_positions(G)
    all_cols = list(dict.fromkeys(list(scan) + [c for cols in fs.values() for c in cols]))
    q_rp = test['rp'].to_numpy()
    n_q = len(test) // len(rps)
    true = np.array([pos[r] for r in q_rp])
    scan_te = test[scan].to_numpy(float)
    masked = np.isin(rps, list(plan['hidden']))
    plan_seed = [seed, int(round(plan['p'] * 100)), plan['trial']]
    rows = []
    for fill in fills:
        for mode in modes:
            aug = augment(train, G, plan['hidden'], fill, mode, all_cols, n=n, seed=plan_seed)
            labels = sorted(aug['label'].unique())
            y = aug['label'].to_numpy()
            scan_tr = aug[scan].to_numpy(float)
            for fs_name, cols in fs.items():
                X_tr, X_te = impute(aug, cols), impute(test, cols)
                for model in models:
                    clf = ClusteredClassifier(model, labels, seed=0).fit(X_tr, scan_tr, y)
                    P = clf.predict_proba(X_te, scan_te)
                    pred = np.array(labels)[np.argmax(P, axis=1)]
                    pxy = np.array([pos[c] for c in pred])
                    err = np.hypot(*(pxy - true).T)
                    st = rp_summary(err.reshape(len(rps), n_q))
                    rows.append(pd.DataFrame({
                        'p': plan['p'], 'trial': plan['trial'], 'fill': fill, 'mode': mode, 'model': model,
                        'features': fs_name, 'rp': rps, 'masked': masked, 'n_classes': len(labels),
                        'pred_mid': (pred >= MID_OFFSET).reshape(len(rps), n_q).mean(axis=1), **st}))
    return pd.concat(rows, ignore_index=True)
