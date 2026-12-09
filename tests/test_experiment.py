import unittest

import numpy as np
import pandas as pd
import torch

from GCN_Bitcoin import GCN, evaluate, prepare_graph
from elliptic_data import build_snapshots


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.transactions = pd.DataFrame({
            "txId": ["a", "b", "c", "d", "e", "f", "g"],
            "timeStep": [31, 31, 31, 35, 35, 36, 36],
            "label": ["1", "2", "unknown", "1", "2", "1", "2"],
            "f1": [0.9, 0.3, 0.5, 0.8, 0.4, 0.2, 0.7],
        })
        self.edges = pd.DataFrame({"src": ["a", "b"], "dst": ["c", "d"]})

    def test_snapshots_keep_unlabeled_neighbors_and_drop_cross_time_edges(self):
        first, later, _ = build_snapshots(self.transactions, self.edges)
        np.testing.assert_array_equal(first.labeled, [True, True, False])
        self.assertEqual(first.adjacency[0, 2], 1)
        self.assertEqual(first.adjacency[2, 0], 1)
        self.assertEqual(first.adjacency.nnz, 2)
        self.assertEqual(later.adjacency.nnz, 0)

    def test_no_edges_control_matches_identity_message_passing(self):
        _, snapshot, _ = build_snapshots(self.transactions, self.edges)
        graph = prepare_graph(snapshot, "cpu")
        model = GCN(1).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(graph, use_edges=True), model(graph, use_edges=False))

    def test_threshold_uses_validation_and_f1_averages_timesteps(self):
        validation, first, second = build_snapshots(self.transactions, self.edges)
        summary, details = evaluate(
            "test model", [validation], [np.array([0.8, 0.1, 1.0])],
            [first, second], [np.array([0.9, 0.2]), np.array([0.3, 0.95])],
        )
        self.assertEqual(summary["threshold"], 0.8)
        self.assertEqual(summary["illicit_f1"], 0.5)
        np.testing.assert_array_equal(details["timestep"], [35, 36])


if __name__ == "__main__":
    unittest.main()
