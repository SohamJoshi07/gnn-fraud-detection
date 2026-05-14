"""
models.py
Three GNN architectures for node-level fraud classification.

GCN       — Kipf & Welling (2017). Simple spectral baseline.
GraphSAGE — Hamilton et al. (2017). Inductive; works on unseen nodes.
GAT       — Veličković et al. (2018). Attention weights per neighbour.

All share the same interface:
    model(x, edge_index) → logits of shape (N, 2)

Usage:
    from src.models import build_model
    model = build_model("gat", in_channels=512)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv,
    SAGEConv,
    GATConv,
    BatchNorm,
)
from src.config import HIDDEN_DIM, NUM_LAYERS, DROPOUT, HEADS


# ── Base class ────────────────────────────────────────────────────────────────

class _FraudGNN(nn.Module):
    """Shared scaffold: input proj → GNN stack → classifier head."""

    def __init__(self, in_channels: int, hidden: int, num_layers: int, dropout: float):
        super().__init__()
        self.dropout = dropout

        # Project raw features to hidden dim
        self.input_proj = nn.Linear(in_channels, hidden)
        self.input_bn   = nn.BatchNorm1d(hidden)

        # GNN layers (defined by subclass)
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        # Classifier: hidden → 2
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )

    def _forward_convs(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Input projection
        x = F.relu(self.input_bn(self.input_proj(x)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # GNN message passing
        x = self._forward_convs(x, edge_index)

        # Classification head
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return fraud probability (class 1 softmax)."""
        with torch.no_grad():
            logits = self.forward(x, edge_index)
            return F.softmax(logits, dim=1)[:, 1]


# ── GCN ───────────────────────────────────────────────────────────────────────

class GCN(_FraudGNN):
    """
    Graph Convolutional Network.
    Aggregates neighbour features with symmetric normalisation.
    Best for: quick baseline, homophilic graphs.
    """

    def __init__(self, in_channels: int,
                 hidden: int = HIDDEN_DIM,
                 num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT):
        super().__init__(in_channels, hidden, num_layers, dropout)
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden, hidden))
            self.bns.append(BatchNorm(hidden))

    def _forward_convs(self, x, edge_index):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ── GraphSAGE ─────────────────────────────────────────────────────────────────

class GraphSAGE(_FraudGNN):
    """
    GraphSAGE (SAmple and aggreGatE).
    Samples a fixed-size neighbourhood → inductive, mini-batch friendly.
    Best for: large graphs, generalising to new transactions at inference time.
    """

    def __init__(self, in_channels: int,
                 hidden: int = HIDDEN_DIM,
                 num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT):
        super().__init__(in_channels, hidden, num_layers, dropout)
        for _ in range(num_layers):
            self.convs.append(SAGEConv(hidden, hidden))
            self.bns.append(BatchNorm(hidden))

    def _forward_convs(self, x, edge_index):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ── GAT ───────────────────────────────────────────────────────────────────────

class GAT(_FraudGNN):
    """
    Graph Attention Network.
    Learns per-edge attention weights — highly suspicious neighbours get
    higher weights during aggregation. Most expressive of the three.
    Best for: heterogeneous fraud patterns, interpreting which neighbours matter.
    """

    def __init__(self, in_channels: int,
                 hidden: int = HIDDEN_DIM,
                 num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT,
                 heads: int = HEADS):
        super().__init__(in_channels, hidden, num_layers, dropout)

        for i in range(num_layers):
            in_h  = hidden * heads if i > 0 else hidden
            # Last layer: single head → hidden dim for classifier
            out_h = hidden if i == num_layers - 1 else hidden
            n_h   = 1      if i == num_layers - 1 else heads
            concat = False if i == num_layers - 1 else True

            self.convs.append(
                GATConv(in_h, out_h, heads=n_h, concat=concat, dropout=dropout)
            )
            out_dim = out_h if not concat else out_h * n_h
            self.bns.append(BatchNorm(out_dim))

    def _forward_convs(self, x, edge_index):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.elu(x)           # ELU is standard for GAT
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(name: str, in_channels: int) -> _FraudGNN:
    """
    Args:
        name        : "gcn" | "sage" | "gat"
        in_channels : number of input node features (from feature matrix shape[1])
    """
    name = name.lower()
    if name == "gcn":
        return GCN(in_channels)
    elif name in ("sage", "graphsage"):
        return GraphSAGE(in_channels)
    elif name == "gat":
        return GAT(in_channels)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose: gcn | sage | gat")
