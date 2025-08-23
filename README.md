# GCN Bitcoin Illicit Transaction Detection

This project applies **Graph Convolutional Networks (GCNs)** to the [Elliptic Bitcoin Dataset](https://www.kaggle.com/ellipticco/elliptic-data-set) in order to classify **licit vs. illicit transactions**.

---

## 📂 Project Structure
GCN_Bitcoin_Project/
│── GCN_Bitcoin.py # Main training & evaluation script
│── requirements.txt # Python dependencies
│── data/ # Raw dataset CSVs (ignored by git)
│── outputs/ # Model weights & predictions (ignored)
│── src/ # Utility modules (if any)
│── README.md # Project documentation


---

## ⚙️ Requirements
Install dependencies with:

```bash
pip install -r requirements.txt

The code uses:

Python 3.10+

PyTorch

pandas, numpy, scipy, scikit-learn

networkx (optional for graph utils)

Dataset

The dataset contains Bitcoin transactions with graph structure:

Nodes: transactions (203,769)

Edges: Bitcoin flow between transactions (234,355)

Labels:

1 → illicit

2 → licit

unknown → unlabeled

👉 Dataset must be downloaded from Kaggle
 and placed into data/.

🚀 How to Run

Clone the repo and download the dataset into data/

Run the training script:

python GCN_Bitcoin.py


Outputs:

Model weights → outputs/GCN_elliptic.pt

Test predictions → outputs/test_predictions.csv


📈 Results

Using a temporal split (1–30 train, 31–34 validation, 35–49 test) and early stopping on validation F1:

Accuracy (test): ~0.92

Illicit Precision: ~0.28

Illicit Recall: ~0.40

Illicit F1: ~0.31

🔮 Next Steps

Hyperparameter tuning (hidden size, dropout, learning rate)

Experiment with focal loss to improve recall

Per-timestep threshold optimization

Feature standardization across timesteps


