# Graph learning for illicit Bitcoin transaction detection

This project asks whether graph convolution improves illicit-transaction classification on the [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). A two-layer graph convolutional network is compared with a class-weighted logistic regression using the same supplied features and chronological splits.

## Experimental design

| Period | Use |
|---|---|
| Timesteps 1-30 | Fit models on labelled transactions |
| Timesteps 31-34 | Select GCN weights by validation F1 and choose each model's classification threshold |
| Timesteps 35-49 | Evaluate both fitted models on later observations |

The GCN uses edges within each timestep. Unlabelled nodes can participate in message passing, while loss and metrics use labelled transactions. The logistic baseline fits its feature scaling on the training period. Both models receive the supplied features, which include neighbourhood aggregates. The comparison measures the incremental value of passing messages along the edges given those features. See the [dataset paper](https://arxiv.org/abs/1908.02591).

## Held-out results

These results are from one CPU run with seed 42 on the original dataset. Each test timestep has equal weight.

| Model | Accuracy | Illicit precision | Illicit recall | Illicit F1 |
|---|---:|---:|---:|---:|
| Graph convolutional network | 0.909 | 0.258 | 0.403 | 0.286 |
| Logistic regression | 0.809 | 0.223 | 0.633 | 0.297 |

The GCN achieved higher accuracy and illicit precision. Logistic regression had higher illicit recall and slightly higher illicit F1 on this split. The comparison covers one time period and one GCN seed.

## Reproduce the comparison

Download the dataset from the link above. Place `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, and `elliptic_txs_classes.csv` in `data/` at the repository root, then run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python GCN_Bitcoin.py
```

- `outputs/test_metrics.csv` reports the comparison at the two validation-selected thresholds.
- `outputs/test_predictions.csv` contains per-transaction GCN probabilities for the test period.
- `outputs/GCN_elliptic.pt` contains the selected GCN weights.
