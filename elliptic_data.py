"""Read Elliptic data and construct separate transaction graphs by timestep."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Snapshot:
    timestep: int
    features: np.ndarray
    labels: np.ndarray
    labeled: np.ndarray
    adjacency: sparse.csr_matrix
    ids: np.ndarray


def read_elliptic(directory):
    features = pd.read_csv(directory / "elliptic_txs_features.csv", header=None, dtype={0: str})
    if features.iloc[0, 0].strip().lower() == "txid":
        features = features.iloc[1:].copy()
    features.columns = ["txId", "timeStep"] + [f"f{i}" for i in range(1, features.shape[1] - 1)]
    features["txId"] = features["txId"].str.strip()
    features["timeStep"] = pd.to_numeric(features["timeStep"], errors="raise")
    classes = pd.read_csv(directory / "elliptic_txs_classes.csv", dtype=str)
    classes.columns = ["txId", "label"]
    classes["txId"] = classes["txId"].str.strip()
    classes["label"] = classes["label"].str.strip()
    edges = pd.read_csv(directory / "elliptic_txs_edgelist.csv", dtype=str)
    edges.columns = ["src", "dst"]
    for column in edges:
        edges[column] = edges[column].str.strip()
    return features.merge(classes, on="txId", how="left", validate="one_to_one"), edges


def build_snapshots(transactions, edges):
    feature_columns = [column for column in transactions if column.startswith("f")]
    snapshots = []
    for timestep, records in transactions.groupby("timeStep", sort=True):
        ids = records["txId"].to_numpy()
        features = (records[feature_columns].apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0).to_numpy(dtype=np.float32))
        labels = records["label"].map({"1": 1, "2": 0}).fillna(-1).to_numpy(dtype=int)
        lookup = pd.Index(ids)
        within = edges["src"].isin(lookup) & edges["dst"].isin(lookup)
        rows = lookup.get_indexer(edges.loc[within, "src"])
        cols = lookup.get_indexer(edges.loc[within, "dst"])
        pairs = (np.concatenate((rows, cols)), np.concatenate((cols, rows)))
        adjacency = sparse.csr_matrix((np.ones(2 * len(rows), dtype=np.float32), pairs),
                                     shape=(len(ids), len(ids)))
        snapshots.append(Snapshot(int(timestep), features, labels, labels >= 0, adjacency, ids))
    return snapshots


def make_demo(seed):
    """Generate small graphs with related nodes and a mix of known and unknown labels."""
    rng = np.random.default_rng(seed)
    transactions, edges = [], []
    for timestep in range(1, 50):
        ids = np.arange(75)
        group = ids // 15
        group_labels = np.zeros(5, dtype=int)
        group_labels[rng.integers(5)] = 1
        labels = group_labels[group]
        features = rng.normal(size=(len(ids), 8))
        features[:, 0] += 1.2 * labels
        ids = np.char.add(f"{timestep}-", ids.astype(str))
        frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(1, 9)])
        frame["txId"] = ids
        frame["timeStep"] = timestep
        frame["label"] = np.where(rng.random(len(ids)) < 0.25, "unknown",
                                  np.where(labels == 1, "1", "2"))
        transactions.append(frame)
        adjacent = rng.random((len(ids), len(ids))) < np.where(group[:, None] == group, 0.25, 0.025)
        rows, cols = np.nonzero(np.triu(adjacent, k=1))
        edges.append(pd.DataFrame({"src": ids[rows], "dst": ids[cols]}))
    return pd.concat(transactions, ignore_index=True), pd.concat(edges, ignore_index=True)
