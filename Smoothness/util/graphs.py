"""Save and load the per-(AP, metric) RP adjacency graphs built in 03_adjacency_graphs.ipynb.

On disk (all in one folder):
    rps.csv          every RP of the floor: rp, x, y            (rp = global node id)
    graph_nodes.csv  AP, metric, rp, x, y, mean, n_valid, degree, pinned
    graph_edges.csv  AP, metric, u, v, length                   (u < v, global rp ids)
    graph_meta.json  radius, pinned rule, metrics, APs, AP -> MAC, AP coordinates

Usage:
    from util.graphs import load_graphs
    GRAPHS, ALL_RPS, meta = load_graphs('data')
    g = GRAPHS[('AP2', 'RSSI')]      # {'nodes': DataFrame, 'A': ndarray, 'G': nx.Graph}
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

NODE_COLS = ['AP', 'metric', 'rp', 'x', 'y', 'mean', 'n_valid', 'degree', 'pinned']
EDGE_COLS = ['AP', 'metric', 'u', 'v', 'length']


def save_graphs(graphs, all_rps, meta, folder):
    """Write GRAPHS {(ap, metric): {'nodes', 'A', 'G'}}, the RP table and the metadata to `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    nodes = pd.concat([g['nodes'][NODE_COLS] for g in graphs.values()], ignore_index=True)
    edges = pd.DataFrame(
        [(ap, metric, min(u, v), max(u, v), d)
         for (ap, metric), g in graphs.items()
         for u, v, d in g['G'].edges(data='length')],
        columns=EDGE_COLS,
    ).sort_values(['AP', 'metric', 'u', 'v'], ignore_index=True)
    meta = {**meta, 'keys': [list(k) for k in graphs]}

    all_rps[['rp', 'x', 'y']].to_csv(folder / 'rps.csv', index=False)
    nodes.to_csv(folder / 'graph_nodes.csv', index=False)
    edges.to_csv(folder / 'graph_edges.csv', index=False)
    (folder / 'graph_meta.json').write_text(json.dumps(meta, indent=2))
    return nodes, edges


def graph_from_tables(nodes, edges):
    """Rebuild (nodes, A, G) for one (AP, metric) from its rows of the node and edge tables."""
    nodes = nodes.sort_values('rp').reset_index(drop=True)
    idx = {rp: i for i, rp in enumerate(nodes['rp'])}

    A = np.zeros((len(nodes), len(nodes)), dtype=int)
    for u, v in edges[['u', 'v']].itertuples(index=False):
        A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1

    G = nx.Graph()
    for r in nodes.itertuples():
        G.add_node(r.rp, pos=(r.x, r.y), value=r.mean, degree=r.degree, pinned=r.pinned)
    G.add_weighted_edges_from(edges[['u', 'v', 'length']].itertuples(index=False), weight='length')
    return nodes, A, G


def load_graphs(folder):
    """Return GRAPHS {(ap, metric): {'nodes', 'A', 'G'}}, ALL_RPS and the metadata dict."""
    folder = Path(folder)
    meta = json.loads((folder / 'graph_meta.json').read_text())
    all_rps = pd.read_csv(folder / 'rps.csv')
    nodes = pd.read_csv(folder / 'graph_nodes.csv')
    edges = pd.read_csv(folder / 'graph_edges.csv')
    nodes['pinned'] = nodes['pinned'].astype(bool)

    n_groups = dict(list(nodes.groupby(['AP', 'metric'])))
    e_groups = dict(list(edges.groupby(['AP', 'metric'])))
    graphs = {}
    for ap, metric in map(tuple, meta['keys']):
        e = e_groups.get((ap, metric), edges.iloc[:0])
        n, A, G = graph_from_tables(n_groups[(ap, metric)], e)
        graphs[(ap, metric)] = {'nodes': n, 'A': A, 'G': G}
    return graphs, all_rps, meta
