"""Classifier fingerprinting with top-N candidates and position combiners (01_classifier_topn.ipynb).

A classifier trained on the SURVEYED RPs can only answer a surveyed RP. When the user stands at an RP that was
not surveyed, the hope is that its probability is spread over the surveyed RPs around it, so that combining
the top candidates in POSITION space lands close to the truth.

Pieces
    feature_sets        the Demo feature sets over the 6 APs: RSSI, RTT, RTT+σ, RTT+RSSI_FTM, all
    impute              NaN -> per-metric sentinel, for the sklearn models
    ClusteredClassifier Demo pipeline: proximity clustering (strongest scan RSSI) -> one classifier per cluster
                        ('knn', 'svm' or 'dt'), probabilities returned over the global RP list
    select_candidates   top-N RPs with probability >= tau (tau None = no threshold; top-1 always kept),
                        weights renormalised
    FloorGeometry       floor graph segments, densified points and geodesic distances; combiners
    rp_summary          per-RP error statistics from a (n_rp, n_queries) error matrix
"""
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from util.floor import feat

MODELS = ['knn', 'svm', 'dt']
COMBINERS = ['top1', 'centroid', 'equal_centroid', 'geodesic']
# Value given to a missing reading for the sklearn models. RSSI: the CSV's own floor. RTT: farther than any
# measured range (max 52 m). RTT_SD: a large burst std, i.e. "no reliable range".
SENTINEL = {'RSSI': -100.0, 'RSSI_FTM': -100.0, 'RTT': 60.0, 'RTT_SD': 5.0}
KNN_K = 10
KNN_WEIGHTS = 'distance'
SVM_C = 1.0          # RBF SVM, gamma='scale'; probabilities by Platt scaling (internal 5-fold CV)
DT_MIN_LEAF = 10     # a fully grown tree has pure leaves (one-hot probabilities); 10 samples per leaf keeps them graded


def feature_sets(aps):
    """{name: [columns]} over all APs. 'all' = 18 columns (RSSI, RTT, RSSI_FTM over 6 APs), without σ."""
    f = lambda m: [feat(ap, m) for ap in aps]
    return {'RSSI': f('RSSI'), 'RTT': f('RTT'), 'RTT+σ': f('RTT') + f('RTT_SD'),
            'RTT+RSSI_FTM': f('RTT') + f('RSSI_FTM'), 'all': f('RSSI') + f('RTT') + f('RSSI_FTM')}


def metric_of(col):
    return col.split('|')[1]


def impute(df, cols):
    """(n, len(cols)) float array with NaN replaced by the sentinel of each column's metric."""
    X = df[cols].to_numpy(float).copy()
    fill = np.array([SENTINEL[metric_of(c)] for c in cols])
    nan = np.isnan(X)
    X[nan] = np.broadcast_to(fill, X.shape)[nan]
    return X


def proximity_cluster(scan):
    """Index of the AP with the strongest scan RSSI per row (NaN = not heard); -1 if no AP was heard."""
    s = np.where(np.isnan(scan), -np.inf, scan)
    c = np.argmax(s, axis=1)
    c[np.isinf(s.max(axis=1))] = -1
    return c


class ClusteredClassifier:
    """Demo pipeline: proximity clustering, then one classifier per cluster on the chosen feature columns.

    rps: the global list of RP ids; predict_proba returns (n, len(rps)) with 0 for RPs the model never saw."""

    def __init__(self, kind, rps, seed=0):
        assert kind in ('knn', 'svm', 'dt')
        self.kind, self.rps, self.seed = kind, list(rps), seed
        self.col = {r: i for i, r in enumerate(self.rps)}

    def _make(self, n):
        if self.kind == 'knn':
            return make_pipeline(StandardScaler(),
                                 KNeighborsClassifier(n_neighbors=min(KNN_K, n), weights=KNN_WEIGHTS))
        if self.kind == 'svm':
            return make_pipeline(StandardScaler(),
                                 SVC(kernel='rbf', C=SVM_C, gamma='scale', probability=True, random_state=self.seed))
        return DecisionTreeClassifier(min_samples_leaf=DT_MIN_LEAF, random_state=self.seed)

    def fit(self, X, scan, y):
        clusters = proximity_cluster(scan)
        self.models = {}
        for cl in np.unique(clusters):
            m = clusters == cl
            labels = np.unique(y[m])
            if len(labels) == 1:                      # a cluster seen at one RP only: always that RP
                self.models[cl] = ('const', labels[0])
            else:
                with warnings.catch_warnings():
                    # sklearn 1.9 deprecates SVC(probability=True) in favour of CalibratedClassifierCV, but that
                    # needs >= 5 samples per RP inside a cluster, which proximity clustering does not guarantee
                    warnings.filterwarnings('ignore', message='The `probability` parameter', category=FutureWarning)
                    self.models[cl] = ('model', self._make(m.sum()).fit(X[m], y[m]))
        vals, counts = np.unique(clusters, return_counts=True)
        self.fallback = vals[np.argmax(counts)]       # the largest cluster, for unseen clusters at test time
        return self

    def predict_proba(self, X, scan):
        clusters = proximity_cluster(scan)
        P = np.zeros((len(X), len(self.rps)))
        for cl in np.unique(clusters):
            m = np.flatnonzero(clusters == cl)
            kind, mdl = self.models.get(cl, self.models[self.fallback])
            if kind == 'const':
                P[m, self.col[mdl]] = 1.0
            else:
                cols = [self.col[c] for c in mdl.classes_]
                P[np.ix_(m, cols)] = mdl.predict_proba(X[m])
        return P


def select_candidates(P, N, tau):
    """Top-N columns of P with probability >= tau (the top-1 is always kept). tau None = no threshold: the top N
    with probability > 0.
    Returns idx (n, N) with -1 for dropped slots, and weights w (n, N) that sum to 1 per row."""
    order = np.argsort(-P, axis=1, kind='stable')[:, :N]
    p = np.take_along_axis(P, order, axis=1)
    keep = (p > 0) if tau is None else (p >= tau) & (p > 0)
    keep[:, 0] = True
    w = np.where(keep, p, 0.0)
    w /= w.sum(axis=1, keepdims=True)
    return np.where(keep, order, -1), w


class FloorGeometry:
    """Geometry of the walkable floor graph, indexed by position in `rps`, and the position combiners.

    xy (n_rp, 2) RP positions; seg_a/seg_b the edge segments; pts (m, 2) densified points (the first n_rp are
    the RPs); geo (m, n_rp) geodesic distance along the graph from every densified point to every RP."""

    def __init__(self, G, rps, step=0.25):
        self.rps = list(rps)
        ix = {r: i for i, r in enumerate(self.rps)}
        self.xy = np.array([G.nodes[r]['pos'] for r in self.rps], float)
        n = len(self.rps)
        A, B = [], []
        # Densified points: the RP nodes first (dense index i = RP i), then points every <= step m on each edge
        pts = [tuple(p) for p in self.xy]
        eu, ev, el = [], [], []
        for u, v, L in G.edges(data='length'):
            i, j = ix[u], ix[v]
            A.append(self.xy[i]); B.append(self.xy[j])
            k = max(int(np.ceil(L / step - 1e-9)), 1)
            chain = [i]
            for t in np.arange(1, k) / k:
                pts.append(tuple(self.xy[i] + t * (self.xy[j] - self.xy[i])))
                chain.append(len(pts) - 1)
            chain.append(j)
            for a, b in zip(chain[:-1], chain[1:]):
                eu.append(a); ev.append(b); el.append(L / k)
        self.seg_a, self.seg_b = np.array(A), np.array(B)
        self.pts = np.array(pts, float)
        m = len(self.pts)
        W = coo_matrix((el, (eu, ev)), shape=(m, m)).tocsr()
        D = dijkstra(W, directed=False, indices=np.arange(n))   # (n_rp, m) geodesic distances
        # Disconnected pieces: a finite but huge distance keeps the arg-min well defined
        self.geo = np.where(np.isinf(D), 1e6, D).T              # (m, n_rp)

    # ------------------------------------------------------------------ combiners
    def _centroid(self, idx, w):
        return (w[..., None] * self.xy[np.maximum(idx, 0)]).sum(axis=1)

    def snap(self, P):
        """Nearest point on any graph edge (exact projection on the segments) for each row of P (n, 2). Used by the
        checks: the geodesic combiner must always land on the graph."""
        d = self.seg_b - self.seg_a                                   # (E, 2)
        t = ((P[:, None, :] - self.seg_a[None]) * d[None]).sum(-1) / (d ** 2).sum(-1)[None]
        proj = self.seg_a[None] + np.clip(t, 0, 1)[..., None] * d[None]   # (n, E, 2)
        k = np.argmin(((proj - P[:, None, :]) ** 2).sum(-1), axis=1)
        return proj[np.arange(len(P)), k]

    def combine(self, name, idx, w):
        """Position estimate (n, 2) from candidates idx (n, N) (-1 = none) with weights w (n, N)."""
        if name == 'top1':
            return self.xy[idx[:, 0]]
        if name == 'centroid':
            return self._centroid(idx, w)
        if name == 'equal_centroid':
            e = (idx >= 0).astype(float)
            return self._centroid(idx, e / e.sum(axis=1, keepdims=True))
        if name == 'geodesic':
            cost = np.zeros((len(self.pts), len(idx)))
            for j in range(idx.shape[1]):
                cost += w[:, j][None, :] * self.geo[:, np.maximum(idx[:, j], 0)] ** 2
            return self.pts[np.argmin(cost, axis=0)]
        raise ValueError(f'unknown combiner {name!r}; choose from {COMBINERS}')


def rp_summary(E):
    """E (n_rp, q): position errors of the q queries at each RP -> dict of per-RP statistics (arrays)."""
    return {'mean': E.mean(axis=1), 'median': np.median(E, axis=1), 'p90': np.quantile(E, 0.9, axis=1),
            'le1': (E <= 1 + 1e-9).mean(axis=1), 'le05': (E <= 0.5 + 1e-9).mean(axis=1)}
