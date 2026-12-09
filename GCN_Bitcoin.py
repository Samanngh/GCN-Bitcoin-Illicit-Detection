"""Compare graph and feature-only classifiers on later Bitcoin transactions."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from elliptic_data import build_snapshots, make_demo, read_elliptic


ROOT = Path(__file__).resolve().parent


def normalize_adjacency(adjacency):
    matrix = adjacency + sparse.eye(adjacency.shape[0], dtype=np.float32, format="csr")
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    scale = sparse.diags(1 / np.sqrt(degree), format="csr")
    return (scale @ matrix @ scale).tocoo()


@dataclass
class TensorGraph:
    features: torch.Tensor
    labels: torch.Tensor
    labeled: torch.Tensor
    adjacency: torch.Tensor


def prepare_graph(snapshot, device):
    matrix = normalize_adjacency(snapshot.adjacency)
    indices = torch.from_numpy(np.stack((matrix.row, matrix.col))).long()
    values = torch.from_numpy(matrix.data)
    adjacency = torch.sparse_coo_tensor(indices, values, matrix.shape).coalesce()
    return TensorGraph(
        torch.from_numpy(snapshot.features).to(device),
        torch.from_numpy(snapshot.labels).to(device),
        torch.from_numpy(snapshot.labeled).to(device),
        adjacency.to(device),
    )


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, features, adjacency):
        hidden = self.lin(features)
        return hidden if adjacency is None else torch.sparse.mm(adjacency, hidden)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.5):
        super().__init__()
        self.g1 = GCNLayer(in_dim, hidden)
        self.g2 = GCNLayer(hidden, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph, use_edges):
        adjacency = graph.adjacency if use_edges else None
        hidden = self.dropout(self.g1(graph.features, adjacency).relu())
        return self.g2(hidden, adjacency)


@torch.no_grad()
def predict_torch(model, graphs, use_edges):
    model.eval()
    return [model(graph, use_edges).softmax(dim=1)[:, 1].cpu().numpy() for graph in graphs]


def train_neural(name, train, validation, class_ratio, device, seed, epochs, use_edges):
    torch.manual_seed(seed)
    model = GCN(train[0].features.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, class_ratio], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
    best_f1, stale = -1.0, 0

    for epoch in range(epochs):
        model.train()
        for graph in train:
            if not graph.labeled.any():
                continue
            logits = model(graph, use_edges)[graph.labeled]
            loss = criterion(logits, graph.labels[graph.labeled])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        validation_scores = predict_torch(model, validation, use_edges)
        scores = []
        for graph, prediction in zip(validation, validation_scores, strict=True):
            mask = graph.labeled.cpu().numpy()
            if mask.any():
                labels = graph.labels.cpu().numpy()[mask]
                scores.append(f1_score(labels, prediction[mask] >= 0.5, zero_division=0))
        mean_f1 = float(np.mean(scores))
        print(f"{name} | epoch={epoch + 1:02d} | validation F1 at 0.5={mean_f1:.4f}")
        if mean_f1 > best_f1:
            best_f1, stale = mean_f1, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break

    model.load_state_dict(best_state)
    return model


def pooled_scores(snapshots, scores):
    return (
        np.concatenate([snapshot.labels[snapshot.labeled] for snapshot in snapshots]),
        np.concatenate([values[snapshot.labeled] for snapshot, values in zip(snapshots, scores, strict=True)]),
    )


def best_f1_threshold(labels, scores):
    if np.unique(labels).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[f1.argmax()])


def evaluate(name, validation, validation_scores, test, test_scores):
    threshold = best_f1_threshold(*pooled_scores(validation, validation_scores))
    rows = []
    for snapshot, scores in zip(test, test_scores, strict=True):
        if not snapshot.labeled.any():
            continue
        labels = snapshot.labels[snapshot.labeled]
        predicted = scores[snapshot.labeled] >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predicted, average="binary", zero_division=0,
        )
        rows.append({
            "model": name, "timestep": snapshot.timestep, "labeled": len(labels),
            "illicit": int(labels.sum()), "accuracy": float(np.mean(labels == predicted)),
            "illicit_precision": precision, "illicit_recall": recall, "illicit_f1": f1,
        })
    frame = pd.DataFrame(rows)
    averages = frame[["accuracy", "illicit_precision", "illicit_recall", "illicit_f1"]].mean().to_dict()
    labels, scores = pooled_scores(test, test_scores)
    ap = float(average_precision_score(labels, scores)) if labels.any() else 0.0
    summary = {"model": name, "threshold": threshold, **averages, "pooled_average_precision": ap}
    return summary, frame


def run(snapshots, seed, epochs, device, output):
    train = [s for s in snapshots if 1 <= s.timestep <= 30]
    validation = [s for s in snapshots if 31 <= s.timestep <= 34]
    test = [s for s in snapshots if 35 <= s.timestep <= 49]
    for name, split in (("train", train), ("validation", validation), ("test", test)):
        if not split or not any(s.labeled.any() for s in split):
            raise ValueError(f"The {name} period must contain labeled transactions")
        print(f"{name}: {len(split)} timesteps, {sum(s.labeled.sum() for s in split):,} labels")

    x_train = np.concatenate([s.features[s.labeled] for s in train])
    y_train = np.concatenate([s.labels[s.labeled] for s in train])
    counts = np.bincount(y_train, minlength=2)
    if not counts.all():
        raise ValueError("Training requires both classes")
    class_ratio = float(counts[0] / counts[1])
    train_graphs, validation_graphs, test_graphs = [
        [prepare_graph(s, device) for s in split] for split in (train, validation, test)
    ]

    output.mkdir(parents=True, exist_ok=True)
    summaries, details = [], []
    for name, use_edges, filename in [
        ("GCN", True, "GCN_elliptic.pt"), ("MLP (no edges)", False, "MLP_no_edges.pt"),
    ]:
        model = train_neural(name, train_graphs, validation_graphs, class_ratio,
                             device, seed, epochs, use_edges)
        val_scores = predict_torch(model, validation_graphs, use_edges)
        test_scores = predict_torch(model, test_graphs, use_edges)
        summary, frame = evaluate(name, validation, val_scores, test, test_scores)
        summaries.append(summary)
        details.append(frame)
        torch.save(model.state_dict(), output / filename)
        if use_edges:
            prediction_frames = [
                pd.DataFrame({"timestep": s.timestep, "txId": s.ids, "y": s.labels,
                              "labeled": s.labeled, "p_illicit": scores})
                for s, scores in zip(test, test_scores, strict=True)
            ]
            pd.concat(prediction_frames, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)

    baseline = make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))
    baseline.fit(x_train, y_train)
    val_scores = [baseline.predict_proba(s.features)[:, 1] for s in validation]
    test_scores = [baseline.predict_proba(s.features)[:, 1] for s in test]
    summary, frame = evaluate("Logistic regression", validation, val_scores, test, test_scores)
    summaries.append(summary)
    details.append(frame)
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(output / "test_metrics.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output / "test_metrics_by_timestep.csv", index=False)
    print("\nHeld-out test metrics")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Outputs written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Generate synthetic graphs instead of reading Elliptic")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, help="Maximum epochs per neural model")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.seed < 0 or (args.epochs is not None and args.epochs < 1):
        parser.error("Use a nonnegative seed and at least one epoch")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))

    output = args.output_dir or ROOT / "outputs" / ("demo" if args.demo else "")
    epochs = args.epochs if args.epochs is not None else (12 if args.demo else 50)
    try:
        transactions, edges = make_demo(args.seed) if args.demo else read_elliptic(args.data_dir)
        snapshots = build_snapshots(transactions, edges)
        del transactions, edges
        run(snapshots, args.seed, epochs, device, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
