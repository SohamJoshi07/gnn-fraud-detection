# GNN Financial Crime Detection

A Graph Neural Network system for detecting fraudulent transactions using the
IEEE-CIS Fraud Detection dataset. Implements and compares three GNN architectures
(GCN, GraphSAGE, GAT) with a Streamlit monitoring dashboard.

## Project structure

```
gnn_fraud/
├── data/                   # Raw CSVs go here (not committed to git)
├── src/
│   ├── config.py           # All hyperparameters & paths in one place
│   ├── data_loader.py      # Load & merge transaction + identity tables
│   ├── graph_builder.py    # Build heterogeneous transaction graph
│   ├── features.py         # Node feature engineering
│   ├── models.py           # GCN, GraphSAGE, GAT definitions
│   ├── train.py            # Training loop with early stopping
│   ├── evaluate.py         # AUC-PR, F1, recall@k, GNNExplainer
│   └── utils.py            # Helpers: seeding, checkpointing, logging
├── notebooks/
│   └── 01_eda.ipynb        # Exploratory data analysis & graph topology
├── dashboard/
│   └── app.py              # Streamlit dashboard (Phase 5)
├── models/                 # Saved model checkpoints
├── outputs/                # Plots, reports, predictions
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Place the Kaggle CSV files in `data/`:
- `train_transaction.csv`
- `train_identity.csv`
- `test_transaction.csv`
- `test_identity.csv`

## Running

```bash
# Phase 1 — build graph & run EDA
jupyter notebook notebooks/01_eda.ipynb

# Phase 2 — train all three models
python src/train.py --model gcn
python src/train.py --model sage
python src/train.py --model gat

# Phase 3 — evaluate & explain
python src/evaluate.py --model gat --checkpoint models/gat_best.pt

# Phase 4 — launch dashboard
streamlit run dashboard/app.py
```

## Architecture overview

Transactions are modelled as nodes in a graph. Edges connect transactions that
share identity attributes