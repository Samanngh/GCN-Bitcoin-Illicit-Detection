import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------
# 0) Utils: graph + model
# ---------------------------

def normalize_adj(A: sp.csr_matrix) -> sp.csr_matrix:
    A_tilde = A + sp.eye(A.shape[0], dtype=np.float32, format="csr")
    deg = np.asarray(A_tilde.sum(1)).ravel()
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    D_inv_sqrt = sp.diags(deg_inv_sqrt, format="csr")
    return D_inv_sqrt @ A_tilde @ D_inv_sqrt

def to_torch_sparse(A):
    A = A.tocoo()
    idx = torch.tensor(np.vstack((A.row, A.col)), dtype=torch.long)
    val = torch.tensor(A.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, torch.Size(A.shape)).coalesce()

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
    def forward(self, x, A_norm):  # A_norm: torch.sparse
        x = self.lin(x)
        return torch.sparse.mm(A_norm, x)

class GCN(nn.Module):
    def __init__(self, in_dim, hid, out_dim=2, dropout=0.5):
        super().__init__()
        self.g1 = GCNLayer(in_dim, hid)
        self.g2 = GCNLayer(hid, out_dim)
        self.do = nn.Dropout(dropout)
    def forward(self, x, A):
        x = self.g1(x, A)
        x = F.relu(x)
        x = self.do(x)
        x = self.g2(x, A)
        return x

def slice_to_tensors(X, y, mask, A, device):
    X_t = torch.from_numpy(X).to(device)
    y_t = torch.from_numpy(y).long().to(device)
    m_t = torch.from_numpy(mask).bool().to(device)
    A_t = to_torch_sparse(normalize_adj(A)).to(device)
    return X_t, y_t, m_t, A_t

# ---------------------------
# 1) Load + merge
# ---------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

features = pd.read_csv(os.path.join(DATA_DIR, "elliptic_txs_features.csv"), header=None, dtype={0: str})
if features.iloc[0, 0].strip().lower() == "txid":
    features = features.iloc[1:].copy()
edges    = pd.read_csv(os.path.join(DATA_DIR, "elliptic_txs_edgelist.csv"), header=None, skiprows=[0])
classes  = pd.read_csv(os.path.join(DATA_DIR, "elliptic_txs_classes.csv"), header=None, skiprows=[0])

features.columns = ["txId", "timeStep"] + [f"f{i}" for i in range(1, features.shape[1] - 1)]
features["timeStep"] = pd.to_numeric(features["timeStep"], errors="raise")
edges.columns    = ["src", "dst"]
classes.columns  = ["txId", "label"]

print("Shapes:")
print("features:", features.shape)
print("edges:", edges.shape)
print("classes:", classes.shape)

features["txId"] = features["txId"].astype(str).str.strip()
classes["txId"]  = classes["txId"].astype(str).str.strip()
classes["label"] = classes["label"].astype(str).str.strip()
edges["src"]     = edges["src"].astype(str).str.strip()
edges["dst"]     = edges["dst"].astype(str).str.strip()

merged = features.merge(classes, on="txId", how="left")
print("\nLabel distribution:")
print(merged["label"].value_counts())

train = merged[merged["timeStep"].between(1, 34)]
test  = merged[merged["timeStep"].between(35, 49)]
print("\nTrain shape:", train.shape)
print("Test shape:", test.shape)
print("\nTrain label counts:\n", train["label"].value_counts())
print("\nTest label counts:\n", test["label"].value_counts())

# ---------------------------
# 2) Build slices with mask
# ---------------------------

def build_slice_with_mask(df_all: pd.DataFrame, edges_df: pd.DataFrame, ts: int,
                          label_map={'1':1, '2':0}):
    df_ts = df_all[df_all["timeStep"] == ts]
    if df_ts.empty:
        return None
    nodes = df_ts["txId"].to_numpy()

    # features by name (f1..), coerce to float
    feat_cols = [c for c in df_ts.columns if c.startswith("f")]
    X = (df_ts[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
         .to_numpy(dtype=np.float32))

    # labels + mask
    y = np.full(len(nodes), -1, dtype=int)
    mask = np.zeros(len(nodes), dtype=bool)
    labels_series = df_ts["label"].astype(str)
    known = labels_series.isin(label_map.keys())
    y[known.values] = labels_series[known].map(label_map).to_numpy(dtype=int)
    mask[known.values] = True

    # edges inside timestep (all nodes incl unknown)
    in_set = edges_df["src"].isin(nodes) & edges_df["dst"].isin(nodes)
    e = edges_df.loc[in_set, ["src","dst"]]
    if e.empty:
        A = sp.csr_matrix((len(nodes), len(nodes)), dtype=np.float32)
    else:
        idx = {n:i for i, n in enumerate(nodes)}
        rows = e["src"].map(idx).to_numpy()
        cols = e["dst"].map(idx).to_numpy()
        rows_ud = np.concatenate([rows, cols])
        cols_ud = np.concatenate([cols, rows])
        data_ud = np.ones_like(rows_ud, dtype=np.float32)
        A = sp.coo_matrix((data_ud, (rows_ud, cols_ud)), shape=(len(nodes), len(nodes))).tocsr()

    return X, y, mask, A, nodes

# Build test slices 35..49 (prints summary)
test_slices = []
for ts in range(35, 50):
    s = build_slice_with_mask(merged, edges, ts)
    if s is None: 
        continue
    X, y, mask, A, nodes = s
    print(f"t={ts}: X={X.shape}, labeled={mask.sum()}, illicit={(y==1).sum()}, "
          f"licit={(y==0).sum()}, edges={A.nnz}")
    test_slices.append((ts, X, y, mask, A, nodes))

# Build train slices 1..34
def build_train_slices_with_mask(merged, edges):
    train_slices = []
    for ts in range(1, 35):
        s = build_slice_with_mask(merged, edges, ts)
        if s is not None:
            X, y, mask, A, nodes = s
            train_slices.append((ts, X, y, mask, A, nodes))
    return train_slices

train_slices = build_train_slices_with_mask(merged, edges)
print(f"\nPrepared {len(train_slices)} train slices.")
for ts, X, y, mask, A, _ in train_slices[:3]:
    print(f"t={ts}: X={X.shape}, labeled={mask.sum()}, edges={A.nnz}")

# Train/val split
train_slices_tr = [s for s in train_slices if 1 <= s[0] <= 30]
train_slices_val = [s for s in train_slices if 31 <= s[0] <= 34]
print(f"Train timesteps: {[s[0] for s in train_slices_tr]}")
print(f"Val timesteps:   {[s[0] for s in train_slices_val]}")

# ---------------------------
# 3) Class weights + model
# ---------------------------

cnt = Counter()
for _, _, y, mask, _, _ in train_slices_tr:
    cnt.update(y[mask].tolist())
n0 = cnt.get(0, 1)  # licit
n1 = cnt.get(1, 1)  # illicit
w0, w1 = 1.0, n0 / max(n1, 1)
print(f"class weights: licit={w0:.2f}, illicit={w1:.2f}")

device = "cuda" if torch.cuda.is_available() else "cpu"
in_dim = train_slices_tr[0][1].shape[1]
torch.manual_seed(42)
model = GCN(in_dim, hid=64, out_dim=2, dropout=0.5).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
crit = nn.CrossEntropyLoss(weight=torch.tensor([w0, w1], dtype=torch.float32, device=device))

# ---------------------------
# 4) Train w/ early stopping on val illicit F1
# ---------------------------

def illicit_f1_on_slices(slices, threshold=0.5):
    f1s = []
    model.eval()
    with torch.no_grad():
        for _, X, y, mask, A, _ in slices:
            X_t, y_t, m_t, A_t = slice_to_tensors(X, y, mask, A, device)
            probs = torch.softmax(model(X_t, A_t), dim=1)[:, 1]
            preds = (probs >= threshold).long()
            y_m = y_t[m_t]; p_m = preds[m_t]
            if y_m.numel() == 0: 
                continue
            _, _, f1_arr, _ = precision_recall_fscore_support(
                y_m.cpu(), p_m.cpu(), labels=[0,1], average=None, zero_division=0
            )
            f1s.append(float(f1_arr[1]))
    return sum(f1s)/len(f1s) if f1s else 0.0

best_f1, bad, patience = -float("inf"), 0, 10
best_state = None

for epoch in range(50):
    model.train()
    total = 0.0
    for _, X, y, mask, A, _ in train_slices_tr:
        if not mask.any():
            continue
        X_t, y_t, m_t, A_t = slice_to_tensors(X, y, mask, A, device)
        logits = model(X_t, A_t)
        loss = crit(logits[m_t], y_t[m_t])
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()

    val_f1 = illicit_f1_on_slices(train_slices_val, threshold=0.5)
    print(f"Epoch {epoch:02d} | train_loss={total:.3f} | val_illicit_F1={val_f1:.3f}")
    if val_f1 > best_f1:
        best_f1, bad = val_f1, 0
        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= patience:
            print("Early stopping.")
            break

if best_state is not None:
    model.load_state_dict(best_state)

# ---------------------------
# 5) Tune threshold on val, then test
# ---------------------------

def best_f1_threshold(scored_slices):
    labels = np.concatenate([y for y, _ in scored_slices])
    scores = np.concatenate([p for _, p in scored_slices])
    if np.unique(labels).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
    # The trailing precision/recall point has no corresponding threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[f1.argmax()])


@torch.no_grad()
def score_gcn(slices):
    model.eval()
    scores = []
    for _, X, y, mask, A, _ in slices:
        if mask.any():
            X_t, _, m_t, A_t = slice_to_tensors(X, y, mask, A, device)
            p = torch.softmax(model(X_t, A_t), dim=1)[:, 1]
            scores.append((y[mask], p[m_t].cpu().numpy()))
    return scores


def score_features(model, slices):
    return [(y[mask], model.predict_proba(X[mask])[:, 1])
            for _, X, y, mask, _, _ in slices if mask.any()]


def evaluate(name, validation_scores, test_scores):
    threshold = best_f1_threshold(validation_scores)
    records = []
    for labels, scores in test_scores:
        predictions = scores >= threshold
        p, r, f, _ = precision_recall_fscore_support(
            labels, predictions, labels=[0, 1], average=None, zero_division=0,
        )
        records.append((np.mean(labels == predictions), p[1], r[1], f[1]))
    accuracy, precision, recall, f1 = np.mean(records, axis=0)
    return {"model": name, "threshold": threshold, "accuracy": accuracy,
            "illicit_precision": precision, "illicit_recall": recall, "illicit_f1": f1}


# This baseline uses the same labelled examples and chronological splits as the GCN.
labeled_train = [(X[mask], y[mask]) for _, X, y, mask, _, _ in train_slices_tr if mask.any()]
baseline = make_pipeline(
    StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
baseline.fit(np.concatenate([X for X, _ in labeled_train]), np.concatenate([y for _, y in labeled_train]))
metrics = pd.DataFrame([
    evaluate("GCN", score_gcn(train_slices_val), score_gcn(test_slices)),
    evaluate("Logistic regression", score_features(baseline, train_slices_val), score_features(baseline, test_slices)),
])
print("\nHeld-out test metrics (mean across timesteps):")
print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

# ---------------------------
# 6) Save outputs
# ---------------------------

out_dir = os.path.join(BASE_DIR, "outputs")
os.makedirs(out_dir, exist_ok=True)
metrics.to_csv(os.path.join(out_dir, "test_metrics.csv"), index=False)
torch.save(model.state_dict(), os.path.join(out_dir, "GCN_elliptic.pt"))
print("Saved weights to outputs/GCN_elliptic.pt")

rows = []
with torch.no_grad():
    for ts, X, y, mask, A, nodes in test_slices:
        X_t, y_t, m_t, A_t = slice_to_tensors(X, y, mask, A, device)
        probs = torch.softmax(model(X_t, A_t), dim=1)[:,1].cpu().numpy()
        rows.extend([
            {"timestep": ts, "txId": nodes[i], "y": int(y[i]),
             "labeled": bool(mask[i]), "p_illicit": float(probs[i])}
            for i in range(len(nodes))
        ])
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
print("Wrote predictions to outputs/test_predictions.csv")
