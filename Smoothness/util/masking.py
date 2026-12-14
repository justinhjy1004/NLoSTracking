"""Randomized greedy independent-set masks on the (AP, metric) RP graphs (Step 2, 04_interpolation_benchmark.ipynb).

A mask is a set of RPs whose value is hidden and must be interpolated from the others. It is built so that
* no pinned RP (degree <= 1) is ever masked, and
* no two masked RPs are adjacent (independent set), so every masked RP keeps all its neighbours observed.

Usage:
    from util.masking import generate_masks, check_mask
    MASKS = generate_masks(GRAPHS)          # one row per (AP, metric, p, trial)
"""
import numpy as np
import pandas as pd

P_VALUES = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
N_TRIALS = 50


def sample_mask(G, p, rng):
    """Shuffle the unpinned nodes; mask each one with probability p if none of its neighbours is masked."""
    candidates = np.array(sorted(n for n, pinned in G.nodes(data='pinned') if not pinned))
    rng.shuffle(candidates)
    masked = set()
    for n in candidates:
        if rng.random() < p and not any(nb in masked for nb in G.neighbors(n)):
            masked.add(int(n))
    return masked


def check_mask(G, mask):
    """Raise AssertionError if the mask is not an independent set or touches a pinned node."""
    mask = set(mask)
    bad_edges = [(u, v) for u, v in G.edges if u in mask and v in mask]
    bad_pinned = [n for n in mask if G.nodes[n]['pinned']]
    assert not bad_edges, f'adjacent masked nodes: {bad_edges}'
    assert not bad_pinned, f'pinned nodes masked: {bad_pinned}'


def generate_masks(graphs, ps=P_VALUES, n_trials=N_TRIALS, seed=0):
    """Return a DataFrame with one mask per (AP, metric, p, trial).

    Each mask has its own generator seeded by (seed, AP index, metric index, p index, trial), so a mask does not
    depend on the order of the loop or on the other masks.
    Columns: AP, metric, p, trial, masked (sorted tuple of rp), n_masked, n_nodes, n_unpinned,
             rate (n_masked / n_nodes), rate_unpinned (n_masked / n_unpinned).
    """
    aps = sorted({ap for ap, _ in graphs})
    metrics = list(dict.fromkeys(m for _, m in graphs))
    rows = []
    for (ap, metric), g in graphs.items():
        G = g['G']
        n_nodes = G.number_of_nodes()
        n_unpinned = sum(not pinned for _, pinned in G.nodes(data='pinned'))
        for pi, p in enumerate(ps):
            for trial in range(n_trials):
                rng = np.random.default_rng([seed, aps.index(ap), metrics.index(metric), pi, trial])
                mask = tuple(sorted(sample_mask(G, p, rng)))
                rows.append({'AP': ap, 'metric': metric, 'p': p, 'trial': trial, 'masked': mask,
                             'n_masked': len(mask), 'n_nodes': n_nodes, 'n_unpinned': n_unpinned,
                             'rate': len(mask) / n_nodes, 'rate_unpinned': len(mask) / max(n_unpinned, 1)})
    return pd.DataFrame(rows)


def masks_to_csv(masks, path):
    """Save masks with the rp tuple written as a space-separated string."""
    out = masks.copy()
    out['masked'] = out['masked'].map(lambda t: ' '.join(map(str, t)))
    out.to_csv(path, index=False)


def masks_from_csv(path):
    masks = pd.read_csv(path, keep_default_na=False)
    masks['masked'] = masks['masked'].map(lambda s: tuple(int(v) for v in s.split()) if s else ())
    return masks
