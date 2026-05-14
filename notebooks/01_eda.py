# %% [markdown]
# # GNN Fraud Detection — Exploratory Data Analysis
# **IEEE-CIS Fraud Detection Dataset**
#
# This notebook covers:
# 1. Data overview & fraud rate
# 2. Transaction feature distributions
# 3. Graph topology analysis
# 4. Edge key cardinality & hub detection

# %% Imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from collections import Counter

from src.data_loader   import load_train, train_val_split
from src.features      import build_node_features
from src.graph_builder import _shared_entity_edges
from src.config        import EDGE_KEYS

sns.set_theme(style="whitegrid", palette="muted")
pd.options.display.max_columns = 30

# %% [markdown]
# ## 1. Load data

# %%
df = load_train()
print(df.shape)
df.head(3)

# %% [markdown]
# ## 2. Fraud rate

# %%
fraud_rate = df["isFraud"].mean()
counts = df["isFraud"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].bar(["Legit", "Fraud"], counts.values, color=["#2ecc71", "#e74c3c"])
axes[0].set_title(f"Class distribution  (fraud={fraud_rate:.2%})")
axes[0].set_ylabel("Count")

# Zoom into fraud bar
axes[1].bar(["Fraud"], [counts[1]], color="#e74c3c")
axes[1].set_title(f"Fraud transactions: {counts[1]:,}")
for ax in axes: ax.grid(axis="y", alpha=0.4)

plt.tight_layout()
plt.savefig("../outputs/eda_class_dist.png", dpi=150)
plt.show()
print(f"Fraud rate: {fraud_rate:.4%}  ({counts[1]:,} / {len(df):,})")

# %% [markdown]
# ## 3. Transaction amount distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for lbl, grp in df.groupby("isFraud"):
    axes[0].hist(np.log1p(grp["TransactionAmt"]), bins=80,
                 alpha=0.6, label=["Legit","Fraud"][lbl], density=True)

axes[0].set_xlabel("log(1 + TransactionAmt)")
axes[0].set_title("Amount distribution by class")
axes[0].legend()

df.groupby("isFraud")["TransactionAmt"].describe().T.plot(kind="bar", ax=axes[1])
axes[1].set_title("Amount statistics")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("../outputs/eda_amounts.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Time patterns

# %%
df["day"] = df["TransactionDT"] // 86400

daily = df.groupby("day")["isFraud"].agg(["sum", "count"])
daily["rate"] = daily["sum"] / daily["count"]

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].plot(daily.index, daily["count"], lw=1)
axes[0].set_ylabel("Transactions / day")
axes[0].set_title("Transaction volume over time")

axes[1].plot(daily.index, daily["rate"] * 100, color="tomato", lw=1)
axes[1].set_ylabel("Fraud rate (%)")
axes[1].set_xlabel("Day")
axes[1].set_title("Daily fraud rate")

plt.tight_layout()
plt.savefig("../outputs/eda_time.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Edge key analysis — how many edges will the graph have?

# %%
print("Edge key cardinality (unique values):")
for col in EDGE_KEYS:
    if col in df.columns:
        n_unique = df[col].nunique()
        n_null   = df[col].isna().sum()
        groups   = df.groupby(col).size()
        print(f"  {col:<20} unique={n_unique:>6,}  null={n_null:>6,}  "
              f"max_group={groups.max():>6,}  median_group={groups.median():.1f}")

# %%
# Estimated edge count per key
print("\nEstimated edges per key (groups ≤ 200, pairs formula):")
for col in EDGE_KEYS:
    if col in df.columns:
        groups = df.groupby(col).size()
        small  = groups[groups <= 200]
        pairs  = (small * (small - 1)).sum()
        print(f"  {col:<20} ~{pairs:>10,} directed edges")

# %% [markdown]
# ## 6. Graph topology preview (sample)

# %%
# Build a small sample graph for topology inspection
SAMPLE_N = 5000
sample = df.sample(SAMPLE_N, random_state=42).reset_index(drop=True)

src, dst = _shared_entity_edges(sample, EDGE_KEYS)
G = nx.Graph()
G.add_nodes_from(range(len(sample)))
G.add_edges_from(zip(src, dst))

# Remove isolated nodes for cleaner visualisation
connected = [n for n in G.nodes if G.degree(n) > 0]
G_sub = G.subgraph(connected)

fraud_nodes = set(sample.index[sample["isFraud"] == 1])

print(f"\nSample graph stats (N={SAMPLE_N}):")
print(f"  Nodes w/ edges : {G_sub.number_of_nodes():,}")
print(f"  Edges          : {G_sub.number_of_edges():,}")
print(f"  Avg degree     : {np.mean([d for _, d in G_sub.degree()]):.2f}")
if nx.is_connected(G_sub):
    print(f"  Diameter       : {nx.diameter(G_sub)}")
else:
    largest_cc = max(nx.connected_components(G_sub), key=len)
    print(f"  Largest CC     : {len(largest_cc):,} nodes")

# %%
# Degree distribution
degrees = [d for _, d in G_sub.degree()]
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(degrees, bins=50, log=True)
ax.set_xlabel("Node degree")
ax.set_ylabel("Count (log scale)")
ax.set_title("Degree distribution of transaction graph")
plt.tight_layout()
plt.savefig("../outputs/eda_degree_dist.png", dpi=150)
plt.show()

# %%
# Fraud node clustering — are fraudsters more central?
fraud_in_graph = [n for n in fraud_nodes if n in G_sub]
legit_in_graph = [n for n in G_sub.nodes if n not in fraud_nodes]

fraud_deg = np.mean([G_sub.degree(n) for n in fraud_in_graph]) if fraud_in_graph else 0
legit_deg = np.mean([G_sub.degree(n) for n in legit_in_graph]) if legit_in_graph else 0

print(f"\nAvg degree — Fraud: {fraud_deg:.2f}  |  Legit: {legit_deg:.2f}")
print("(Higher fraud degree = fraud rings share more entities → graph signal)")

# %% [markdown]
# ## 7. Identity feature coverage

# %%
id_cols = [c for c in df.columns if c.startswith("id_")]
coverage = (df[id_cols].notna().mean() * 100).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 4))
coverage.plot(kind="bar", ax=ax, color="#3498db")
ax.set_ylabel("% non-null")
ax.set_title("Identity feature coverage")
ax.axhline(50, color="red", linestyle="--", alpha=0.5, label="50%")
ax.legend()
plt.tight_layout()
plt.savefig("../outputs/eda_id_coverage.png", dpi=150)
plt.show()

# %%
print("\nAll EDA plots saved to outputs/")
