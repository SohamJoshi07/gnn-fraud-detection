"""
train.py
Full training loop for any of the three GNN models.

Run:
    python src/train.py --model gcn
    python src/train.py --model sage
    python src/train.py --model gat
"""

import argparse
import time
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import average_precision_score

from src.config import (
    MODEL_DIR, EPOCHS, LR, WEIGHT_DECAY,
    PATIENCE, POS_WEIGHT, RANDOM_SEED,
    TRAIN_VAL_SPLIT,
)
from src.data_loader  import load_train, train_val_split
from src.features     import build_node_features
from src.graph_builder import build_train_graph
from src.models       import build_model
from src.utils        import set_seed, save_checkpoint, load_checkpoint


def train_epoch(model, data, optimizer, pos_weight, device):
    model.train()
    optimizer.zero_grad()

    logits = model(data.x.to(device), data.edge_index.to(device))
    mask   = data.train_mask.to(device)
    labels = data.y.to(device)

    # Weighted cross-entropy to handle class imbalance
    weight = torch.tensor([1.0, pos_weight], device=device)
    loss   = F.cross_entropy(logits[mask], labels[mask], weight=weight)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, device):
    model.eval()
    logits = model(data.x.to(device), data.edge_index.to(device))
    probs  = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
    labels = data.y.cpu().numpy()

    m_probs  = probs[mask.numpy()]
    m_labels = labels[mask.numpy()]

    loss = F.cross_entropy(
        torch.tensor(logits.cpu().numpy()[mask.numpy()]),
        torch.tensor(m_labels),
        weight=torch.tensor([1.0, POS_WEIGHT]),
    ).item()

    ap = average_precision_score(m_labels, m_probs)   # AUC-PR
    return loss, ap


def train(model_name: str = "gat"):
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] model={model_name.upper()}  device={device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    df = load_train()
    train_df, val_df = train_val_split(df, val_frac=TRAIN_VAL_SPLIT)

    combined_df = torch.utils.data._utils.collate  # placeholder — see below
    import pandas as pd
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    X, scaler = build_node_features(combined_df, fit_scaler=True)

    # Save scaler for inference
    import pickle
    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / f"{model_name}_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    data = build_train_graph(train_df, val_df, X)
    data = data.to("cpu")  # keep graph on CPU; move batches to device in loop

    # ── Model ─────────────────────────────────────────────────────────────────
    in_channels = data.num_node_features
    model = build_model(model_name, in_channels).to(device)
    print(f"[train] params={sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, verbose=True
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_ap    = 0.0
    patience_c = 0
    history    = []

    for epoch in range(1, EPOCHS + 1):
        t0         = time.time()
        train_loss = train_epoch(model, data, optimizer, POS_WEIGHT, device)
        val_loss, val_ap = evaluate(model, data, data.val_mask, device)
        scheduler.step(val_ap)

        elapsed = time.time() - t0
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_ap": val_ap,
        })

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:03d} | "
                  f"train_loss={train_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  "
                  f"val_AUC-PR={val_ap:.4f}  "
                  f"({elapsed:.1f}s)")

        # Early stopping & checkpointing
        if val_ap > best_ap:
            best_ap    = val_ap
            patience_c = 0
            save_checkpoint(model, optimizer, epoch, val_ap,
                            MODEL_DIR / f"{model_name}_best.pt")
            print(f"  ✓ best model saved  (AUC-PR={best_ap:.4f})")
        else:
            patience_c += 1
            if patience_c >= PATIENCE:
                print(f"[train] early stop at epoch {epoch} "
                      f"(no improvement for {PATIENCE} epochs)")
                break

    print(f"\n[train] done. Best val AUC-PR = {best_ap:.4f}")

    # Save training history
    import json
    with open(MODEL_DIR / f"{model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return best_ap


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gat",
                        choices=["gcn", "sage", "gat"])
    args = parser.parse_args()
    train(args.model)
