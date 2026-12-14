"""Clustered classifiers for Interpolation (trimmed copy of ClassifierCombination/util/fingerprint.py).

    feature_sets        the Demo feature sets over the 6 APs: RSSI, RTT, RTT+σ, RTT+RSSI_FTM, all
    impute              NaN -> per-metric sentinel, for the sklearn models
    ClusteredClassifier Demo pipeline: proximity clustering (strongest scan RSSI) -> one classifier per cluster
                        ('knn', 'svm' or 'dt'), probabilities returned over the global class list
    rp_summary          per-RP error statistics from a (n_rp, n_queries) error matrix
"""
import warnings

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from util.floor import feat

MODELS = ['knn', 'svm', 'dt']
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

    rps: the global list of class ids (RPs and, in dense mode, edge midpoints); predict_proba returns
    (n, len(rps)) with 0 for classes the model never saw."""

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



def rp_summary(E):
    """E (n_rp, q): position errors of the q queries at each RP -> dict of per-RP statistics (arrays)."""
    return {'mean': E.mean(axis=1), 'median': np.median(E, axis=1), 'p90': np.quantile(E, 0.9, axis=1),
            'le1': (E <= 1 + 1e-9).mean(axis=1), 'le05': (E <= 0.5 + 1e-9).mean(axis=1)}
