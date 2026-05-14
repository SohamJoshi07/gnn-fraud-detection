"""
evaluate.py
Post-training evaluation with fraud-specific metrics and GNNExplainer.

Metrics used (and why):
  AUC-PR   — area under precision-recall curve. Better than AUC-ROC when
             classes are severely imbalanced (fraud ~0.035 of transactions).
  F1@best  — F1 at the threshold that maximises it on the val set.
  Recall@k — of the top-k flagged transactions, what fraction are truly fraud?
             This is how fraud teams actually work — they review a fixed queue.

Run:
    python src/evaluate.py --model gat --checkpoint models/gat_best.pt
"""

import argparse
import pickle
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    f1_score,
)

from src.config       import MODEL_DIR, OUTPUT_DIR, RECALL_AT_K, RANDOM_SEED
from src.data_loader  import load_train, train_val_split
from src.features     import build_node_features
from src.graph_builder import build_train_graph
from src.models       import build_model
from src.utils        import set_seed, load_checkpoint


# ── Metrics ───────────────────────────────────────────────────────────────────

def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    top_k = np.argsort(y_score)[::-1][:k]
    return y_true[top_k].sum() / max(y_true.sum(), 1)


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Return (best_f1, best_threshold)."""
    prec, rec, thresh = precision_recall_curve(y_true, y_score)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    idx = np.argmax(f1s)
    return float(f1s[idx]), float(thresh[idx]) if idx < len(thresh) else 1.0


def compute_all_metrics(y_true, y_score, k=RECALL_AT_K) -> dict:
    ap      = average_precision_score(y_true, y_score)
    f1, thr = best_f1(y_true, y_score)
    r_at_k  = recall_at_k(y_true, y_score, k)
    return {
        "AUC-PR":     round(ap,     4),
        "F1":         round(f1,     4),
        "threshold":  round(thr,    4),
        f"recall@{k}": round(r_at_k, 4),
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_pr_curve(y_true, y_score, model_name: str):
    OUTPUT_DIR.mkdir(exist_ok=True)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"{model_name.upper()} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_pr_curve.png", dpi=150)
    plt.close(fig)
    print(f"[eval] PR curve saved → outputs/{model_name}_pr_curve.png")


def plot_score_distribution(y_true, y_score, model_name: str):
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_score[y_true == 0], bins=80, alpha=0.6, label="Legit",  density=True)
    ax.hist(y_score[y_true == 1], bins=80, alpha=0.6, label="Fraud", density=True)
    ax.set_xlabel("Fraud probability")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution — {model_name.upper()}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_score_dist.png", dpi=150)
    plt.close(fig)


# ── GNNExplainer ──────────────────────────────────────────────────────────────

def explain_node(
    model,
    data,
    node_idx: int,
    device,
    num_hops: int = 2,
):
    """
    Run GNNExplainer on a single node and return the important subgraph.
    Requires torch_geometric >= 2.0.
    """
    try:
        from torch_geometric.explain import Explainer, GNNExplainer as _GNNExp
    except ImportError:
        print("[explain] GNNExplainer requires torch_geometric >= 2.0")
        return None

    explainer = Explainer(
        model=model,
        algorithm=_GNNExp(epochs=200),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="log_probs",
        ),
    )

    explanation = explainer(
        data.x.to(device),
        data.edge_index.to(device),
        index=node_idx,
    )
    return explanation


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate(model_name: str, checkpoint_path: str):
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] model={model_name.upper()}  device={device}")

    # ── Re-build val graph (same split as training) ────────────────────────
    df = load_train()
    train_df, val_df = train_val_split(df)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    scaler_path = MODEL_DIR / f"{model_name}_scaler.pkl"
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    X, _ = build_node_features(combined_df, scaler=scaler, fit_scaler=False)
    data  = build_train_graph(train_df, val_df, X)

    # ── Load model ────────────────────────────────────────────────────────
    model = build_model(model_name, data.num_node_features)
    load_checkpoint(model, checkpoint_path)
    model = model.to(device)
    model.eval()

    # ── Inference ─────────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(data.x.to(device), data.edge_index.to(device))
        probs  = F.softmax(logits, dim=1)[:, 1].cpu().numpy()

    val_mask   = data.val_mask.numpy()
    y_true_val = data.y.numpy()[val_mask]
    y_pred_val = probs[val_mask]

    # ── Metrics ───────────────────────────────────────────────────────────
    metrics = compute_all_metrics(y_true_val, y_pred_val)
    print(f"\n{'='*40}")
    print(f"  {model_name.upper()} — Validation metrics")
    print(f"{'='*40}")
    for k, v in metrics.items():
        print(f"  {k:<15}: {v}")
    print(f"{'='*40}\n")

    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_pr_curve(y_true_val, y_pred_val, model_name)
    plot_score_distribution(y_true_val, y_pred_val, model_name)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default="gat")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    ckpt = args.checkpoint or str(MODEL_DIR / f"{args.model}_best.pt")
    evaluate(args.model, ckpt)
