# Graph Learning for Illicit Bitcoin Transaction Detection

Do transaction edges improve classification of illicit Bitcoin transactions? This project compares a graph convolutional network (GCN) with a matched neural network that sees the same input features and uses no edges. Class-weighted logistic regression provides a second feature-only baseline.

## Held-out results

The test period contains **16,670 labeled transactions**, of which **1,083 are labeled illicit**. The table reports means across CPU runs with seeds 7, 42, and 123 on the Elliptic dataset.

| Model | Accuracy | Illicit precision | Illicit recall | Illicit F1 | Pooled average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| GCN | 0.921 | 0.271 | 0.391 | 0.297 | 0.417 |
| Matched MLP (no edges) | 0.923 | 0.331 | 0.441 | 0.336 | 0.477 |
| Logistic regression | 0.809 | 0.223 | 0.633 | 0.297 | 0.214 |

The matched MLP achieved higher illicit F1 and pooled average precision than the GCN in all three runs. Logistic regression had the highest illicit recall at its validation-selected threshold.

F1, precision, recall, and accuracy give each test timestep equal weight. Average precision pools labeled transactions from the entire test period and does not depend on a classification threshold. The three seeds reuse the same chronological split. [Results by seed](results/test_metrics_by_seed.csv) · [Results by timestep](results/test_metrics_by_timestep.csv)

## Run the synthetic demo

Run these commands from the repository root with Python 3.10 or newer. The demo generates small graphs and runs the full train, validate, and test pipeline.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python GCN_Bitcoin.py --demo --device cpu
```

The demo writes reports to `outputs/demo/`. Its scores describe synthetic data.

## Experimental design

| Timesteps | Use |
| --- | --- |
| 1–30 | Fit models on labeled transactions |
| 31–34 | Select neural checkpoints and model-specific classification thresholds |
| 35–49 | Evaluate on later labeled transactions |

- **Graph construction.** The GCN adds self-loops and symmetrizes edges within each timestep before degree normalization. Unlabeled nodes can pass messages. The loss and metrics use labeled nodes only.
- **Matched comparison.** Both neural variants use the same inputs, layer sizes, initialization seed, class weights, dropout, and training budget. The feature-only variant replaces neighborhood aggregation with the identity operation.
- **Validation.** Neural checkpoints are selected by mean timestep F1 at a threshold of 0.5. Each fitted model's final threshold maximizes F1 on pooled validation predictions. Logistic regression fits its scaler on training observations.
- **Interpretation.** The supplied Elliptic features already include neighborhood aggregates. This comparison measures the value of explicit message passing in addition to those features. [Dataset paper](https://arxiv.org/abs/1908.02591)

## Reproduce the Elliptic comparison

Download the [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and place `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, and `elliptic_txs_classes.csv` in `data/`. The reported runs used PyTorch 2.6.0 and scikit-learn 1.8.0.

```bash
for seed in 7 42 123; do
  python GCN_Bitcoin.py --device cpu --seed "$seed" --output-dir "outputs/seed-$seed"
done
```

Each run saves model-level and timestep-level metrics, the two neural checkpoints, and per-transaction GCN probabilities. Run the regression checks with `python -m unittest discover -s tests -v`.
