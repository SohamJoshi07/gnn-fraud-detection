"""
dashboard/app.py
Streamlit monitoring dashboard for the GNN Fraud Detection system.

Panels:
  1. Model Comparison  — AUC-PR / F1 / Recall@k side-by-side
  2. Transaction Lookup — enter a TransactionID → fraud probability + subgraph
  3. Graph Explorer    — PyVis interactive network render
  4. Training Curves   — loss / AUC-PR per epoch for each model

Run:
    streamlit run dashboard/app.py
"""

import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import streamlit as st
from pathlib import Path
from pyvis.network import Network
import streamlit.components.v1 as components

# Add project root to sys.path so src.* imports work
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config      import MODEL_DIR, OUTPUT_DIR
from src.models      import build_model

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GNN Fraud Detection",
    page_icon="🕸️",
    layout="wide",
)

st.title("🕸️ GNN Financial Crime Detection")
st.caption("IEEE-CIS Fraud Detection · GCN · GraphSAGE · GAT")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Controls")
active_model = st.sidebar.selectbox("Active model", ["gcn", "sage", "gat"])
panel = st.sidebar.radio(
    "Panel",
    ["Model Comparison", "Transaction Lookup", "Graph Explorer", "Training Curves"],
)

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def load_metrics():
    results = {}
    for m in ["gcn", "sage", "gat"]:
        p = OUTPUT_DIR / f"{m}_metrics.json"
        if p.exists():
            results[m] = json.loads(p.read_text())
    return results


@st.cache_resource
def load_model_and_data(model_name: str):
    ckpt_path   = MODEL_DIR / f"{model_name}_best.pt"
    scaler_path = MODEL_DIR / f"{model_name}_scaler.pkl"
    if not ckpt_path.exists():
        return None, None, None, None

    from src.data_loader   import load_train, train_val_split
    from src.features      import build_node_features
    from src.graph_builder import build_train_graph

    df = load_train(verbose=False)
    train_df, val_df = train_val_split(df)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    X, _ = build_node_features(combined_df, scaler=scaler, fit_scaler=False)
    data  = build_train_graph(train_df, val_df, X)

    model = build_model(model_name, data.num_node_features)
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Pre-compute all fraud probabilities
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs  = F.softmax(logits, dim=1)[:, 1].numpy()

    txn_ids = combined_df["TransactionID"].values
    return model, data, probs, txn_ids


def load_history(model_name: str):
    p = MODEL_DIR / f"{model_name}_history.json"
    if p.exists():
        return json.loads(p.read_text())
    return []


# ── Panel 1: Model Comparison ─────────────────────────────────────────────────

if panel == "Model Comparison":
    st.header("Model Comparison")
    metrics = load_metrics()

    if not metrics:
        st.warning("No metrics found. Train at least one model first:\n"
                   "`python src/train.py --model gat`")
    else:
        rows = []
        for name, m in metrics.items():
            rows.append({"Model": name.upper(), **m})
        df_m = pd.DataFrame(rows).set_index("Model")

        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(df_m.style.highlight_max(axis=0, color="#d4edda"), height=160)
        with col2:
            best = df_m["AUC-PR"].idxmax()
            st.metric("Best model", best)
            st.metric("Best AUC-PR", f"{df_m['AUC-PR'].max():.4f}")

        st.subheader("PR curves")
        imgs = [(n, OUTPUT_DIR / f"{n}_pr_curve.png") for n in ["gcn","sage","gat"]]
        cols = st.columns(3)
        for col, (name, img_path) in zip(cols, imgs):
            with col:
                if img_path.exists():
                    st.image(str(img_path), caption=name.upper(), use_column_width=True)
                else:
                    st.info(f"Run evaluate.py for {name}")

        st.subheader("Score distributions")
        dist_cols = st.columns(3)
        for col, (name, _) in zip(dist_cols, imgs):
            with col:
                p = OUTPUT_DIR / f"{name}_score_dist.png"
                if p.exists():
                    st.image(str(p), caption=name.upper(), use_column_width=True)


# ── Panel 2: Transaction Lookup ───────────────────────────────────────────────

elif panel == "Transaction Lookup":
    st.header("Transaction Lookup")

    model, data, probs, txn_ids = load_model_and_data(active_model)

    if model is None:
        st.warning(f"No checkpoint found for {active_model.upper()}. "
                   "Train it first.")
    else:
        txn_input = st.text_input("Enter TransactionID", placeholder="e.g. 2987004")

        if txn_input:
            try:
                tid = int(txn_input)
                idx = np.where(txn_ids == tid)[0]
                if len(idx) == 0:
                    st.error("TransactionID not found in training set.")
                else:
                    node_idx = idx[0]
                    fraud_p  = float(probs[node_idx])
                    true_lbl = int(data.y[node_idx])

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Fraud probability", f"{fraud_p:.1%}")
                    col2.metric("Model decision",
                                "🚨 FRAUD" if fraud_p > 0.5 else "✅ LEGIT")
                    col3.metric("True label",
                                "Fraud" if true_lbl == 1 else "Legit")

                    # Neighbourhood
                    ei = data.edge_index.numpy()
                    neighbours = ei[1][ei[0] == node_idx].tolist()
                    st.write(f"**Connected transactions:** {len(neighbours)}")

                    if neighbours:
                        neigh_df = pd.DataFrame({
                            "node_idx":     neighbours[:50],
                            "txn_id":       txn_ids[neighbours[:50]],
                            "fraud_prob":   probs[neighbours[:50]].round(4),
                            "true_label":   data.y.numpy()[neighbours[:50]],
                        }).sort_values("fraud_prob", ascending=False)
                        st.dataframe(neigh_df, height=300)

            except ValueError:
                st.error("Please enter a valid integer TransactionID.")


# ── Panel 3: Graph Explorer ───────────────────────────────────────────────────

elif panel == "Graph Explorer":
    st.header("Graph Explorer")
    st.caption("Visualise a local subgraph around a transaction")

    model, data, probs, txn_ids = load_model_and_data(active_model)

    if model is None:
        st.warning(f"No checkpoint for {active_model.upper()}.")
    else:
        col1, col2 = st.columns([3, 1])
        with col1:
            center_id = st.text_input("Center TransactionID", placeholder="2987004")
        with col2:
            hops = st.selectbox("Hops", [1, 2], index=0)

        if center_id:
            try:
                tid = int(center_id)
                idx = np.where(txn_ids == tid)[0]
                if len(idx) == 0:
                    st.error("TransactionID not found.")
                else:
                    center_node = idx[0]
                    ei = data.edge_index.numpy()

                    # BFS to collect subgraph nodes
                    visited = {center_node}
                    frontier = {center_node}
                    for _ in range(hops):
                        new_front = set()
                        for n in frontier:
                            nbrs = set(ei[1][ei[0] == n].tolist())
                            new_front |= nbrs - visited
                        visited |= new_front
                        frontier = new_front

                    nodes = list(visited)[:200]  # cap for rendering

                    net = Network(height="500px", width="100%",
                                  bgcolor="#0e1117", font_color="white")
                    net.barnes_hut()

                    for n in nodes:
                        p  = float(probs[n])
                        lbl = data.y.numpy()[n]
                        color = "#e74c3c" if lbl == 1 else (
                                "#f39c12" if p > 0.4 else "#2ecc71")
                        size  = 20 if n == center_node else 10
                        title = (f"TxnID: {txn_ids[n]}<br>"
                                 f"Fraud prob: {p:.3f}<br>"
                                 f"True label: {'Fraud' if lbl else 'Legit'}")
                        net.add_node(int(n), label=str(txn_ids[n]),
                                     color=color, size=size, title=title)

                    edge_set = set()
                    for n in nodes:
                        for nbr in ei[1][ei[0] == n]:
                            if nbr in visited:
                                key = tuple(sorted([int(n), int(nbr)]))
                                if key not in edge_set:
                                    edge_set.add(key)
                                    net.add_edge(int(n), int(nbr))

                    net.save_graph("/tmp/fraud_subgraph.html")
                    html = open("/tmp/fraud_subgraph.html").read()
                    components.html(html, height=520)

                    st.caption("🔴 Confirmed fraud  🟡 High risk  🟢 Legit")

            except ValueError:
                st.error("Enter a valid integer.")


# ── Panel 4: Training Curves ──────────────────────────────────────────────────

elif panel == "Training Curves":
    st.header("Training Curves")
    import matplotlib.pyplot as plt

    models_to_show = st.multiselect(
        "Models", ["gcn", "sage", "gat"], default=["gcn", "sage", "gat"]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for m in models_to_show:
        hist = load_history(m)
        if hist:
            epochs  = [h["epoch"]    for h in hist]
            t_loss  = [h["train_loss"] for h in hist]
            v_ap    = [h["val_ap"]   for h in hist]
            ax1.plot(epochs, t_loss, label=m.upper())
            ax2.plot(epochs, v_ap,   label=m.upper())

    ax1.set_title("Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.set_title("Validation AUC-PR")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Average Precision")
    ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)

    if not any(load_history(m) for m in models_to_show):
        st.info("Train models first to see curves.")
