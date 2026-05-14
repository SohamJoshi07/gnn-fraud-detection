"""
data_loader.py
Load and merge IEEE-CIS transaction + identity tables into a single DataFrame.
Handles the train (id_XX) vs test (id-XX) column name inconsistency.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src.config import (
    TRAIN_TXN, TRAIN_ID, TEST_TXN, TEST_ID,
    TXN_CATEGORICAL_COLS, ID_CATEGORICAL_COLS,
    RANDOM_SEED
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalise_id_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Rename id-XX → id_XX so train and test schemas match."""
    rename = {f"id-{i:02d}": f"id_{i:02d}" for i in range(1, 39)}
    return df.rename(columns=rename)


def _reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numerics to halve RAM usage (~400 MB saved on full dataset)."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes("int64").columns:
        df[col] = df[col].astype(np.int32)
    return df


def _encode_categoricals(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """Label-encode categorical columns; NaN becomes -1."""
    for col in cat_cols:
        if col in df.columns:
            df[col] = pd.Categorical(df[col]).codes.astype(np.int16)
    return df


# ── Public API ────────────────────────────────────────────────────────────────

def load_train(verbose: bool = True) -> pd.DataFrame:
    """
    Load and merge train_transaction + train_identity.
    Returns a single DataFrame indexed by TransactionID.
    """
    txn = pd.read_csv(TRAIN_TXN)
    idf = pd.read_csv(TRAIN_ID)
    idf = _normalise_id_cols(idf)

    df = txn.merge(idf, on="TransactionID", how="left")
    df = _reduce_memory(df)

    all_cat = TXN_CATEGORICAL_COLS + ID_CATEGORICAL_COLS
    df = _encode_categoricals(df, all_cat)

    if verbose:
        fraud_rate = df["isFraud"].mean() * 100
        print(f"[Train] rows={len(df):,}  fraud_rate={fraud_rate:.2f}%  "
              f"cols={df.shape[1]}")
    return df


def load_test(verbose: bool = True) -> pd.DataFrame:
    """
    Load and merge test_transaction + test_identity.
    Returns a single DataFrame indexed by TransactionID (no isFraud column).
    """
    txn = pd.read_csv(TEST_TXN)
    idf = pd.read_csv(TEST_ID)
    idf = _normalise_id_cols(idf)

    df = txn.merge(idf, on="TransactionID", how="left")
    df = _reduce_memory(df)

    all_cat = TXN_CATEGORICAL_COLS + ID_CATEGORICAL_COLS
    df = _encode_categoricals(df, all_cat)

    if verbose:
        print(f"[Test]  rows={len(df):,}  cols={df.shape[1]}")
    return df


def train_val_split(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporal split: last val_frac of transactions (by TransactionDT) → val.
    Always use temporal split for fraud — random split leaks future into past.
    """
    df_sorted = df.sort_values("TransactionDT")
    cut = int(len(df_sorted) * (1 - val_frac))
    return df_sorted.iloc[:cut].copy(), df_sorted.iloc[cut:].copy()
