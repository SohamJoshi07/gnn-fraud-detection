"""
graph_builder.py
Build a PyTorch Geometric Data object from the merged transaction DataFrame.

Graph definition
----------------
- Node  : one per transaction
- Edge  : two transactions are connected if they share the same value in ANY
          of the EDGE_KEYS columns (card1, card2, addr1, P/R_emaildomain).
          This captures "same card", "same billing address", "same email" rings
          — the topological signature of organised fraud.

Why edges matter
----------------
A lone random fraudster looks like noise in tabular features.
But a fraud ring reuses cards, addresses, and email domains across many
transactions. GNNs aggregate neighbourhood information, so a suspicious
transaction "infects" its neighbours during message passing — enabling
detection of coordinated attacks that tabular models miss.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from collections import defaultdict
from src.config import EDGE_KEYS


def _shared_entity_edges(
    df: pd.DataFrame,
    key_cols: list[str],
    max_degree: int = 200,
) -> tuple[list[int], list[int]]:
    """
    For each column in key_cols, group transactions by shared value and
    add edges between every pair in the group (clique).

    max_degree: cap — skip groups larger than this to avoid mega-hubs
                (e.g. a popular email domain shared by 50k transactions
                 would create 2.5B edges and dominate the graph).
    """
    src_list, dst_list = [], []

    for col in key_cols:
        if col not in df.columns:
            print(f"  [graph] skipping missing column: {col}")
            continue

        groups = df.reset_index(drop=True).groupby(col).groups
        n_skipped = 0

        for val, idx in groups.items():
            if pd.isna(val):
                continue
            indices = list(idx)
            if len(indices) > max_degree:
                n_skipped += 1
                continue
            # Add all pairs (undirected → add both directions)
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    src_list.append(indices[i])
                    dst_list.append(indices[j])
                    src_list.append(indices[j])
                    dst_list.append(indices[i])

        print(f"  [graph] {col}: {len(groups)} groups, "
              f"{n_skipped} hubs skipped (>{max_degree})")

    return src_list, dst_list


def build_graph(
    df: pd.DataFrame,
    node_features: np.ndarray,
    labels: np.ndarray | None = None,
    train_mask: np.ndarray | None = None,
    val_mask: np.ndarray | None = None,
) -> Data:
    """
    Build a PyG Data object.

    Args:
        df            : merged DataFrame (used only for edge construction)
        node_features : float32 array of shape (N, F)
        labels        : int array of shape (N,) — isFraud; None for test
        train_mask    : boolean array of shape (N,)
        val_mask      : boolean array of shape (N,)

    Returns:
        PyG Data object ready for GNN training
    """
    print("[graph_builder] constructing edges ...")
    src, dst = _shared_entity_edges(df, EDGE_KEYS)

    if len(src) == 0:
        raise RuntimeError("No edges created — check EDGE_KEYS column names.")

    edge_index = torch.tensor([src, dst], dtype=torch.long)

    # De-duplicate edges
    edge_index = torch.unique(edge_index, dim=1)

    x = torch.tensor(node_features, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)

    if labels is not None:
        data.y = torch.tensor(labels, dtype=torch.long)

    if train_mask is not None:
        data.train_mask = torch.tensor(train_mask, dtype=torch.bool)

    if val_mask is not None:
        data.val_mask = torch.tensor(val_mask, dtype=torch.bool)

    print(f"[graph_builder] nodes={data.num_nodes:,}  "
          f"edges={data.num_edges:,}  "
          f"features={data.num_node_features}  "
          f"avg_degree={data.num_edges / data.num_nodes:.1f}")
    return data


def build_train_graph(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    node_features: np.ndarray,
) -> Data:
    """
    Combine train + val into one graph (both needed for neighbourhood context),
    but expose separate train_mask and val_mask for loss / metric computation.
    This is the standard transductive GNN training setup.
    """
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    n_train = len(train_df)
    n_total = len(combined_df)

    train_mask = np.zeros(n_total, dtype=bool)
    val_mask   = np.zeros(n_total, dtype=bool)
    train_mask[:n_train] = True
    val_mask[n_train:]   = True

    labels = combined_df["isFraud"].values.astype(int)

    return build_graph(
        df=combined_df,
        node_features=node_features,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
    )
