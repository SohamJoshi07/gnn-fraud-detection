"""
features.py
Build the node feature matrix for the transaction graph.
Each transaction = one node; features are numeric + encoded categoricals.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import TXN_CATEGORICAL_COLS, ID_CATEGORICAL_COLS


# Columns to always drop before building feature matrix
_DROP_COLS = ["TransactionID", "isFraud", "TransactionDT"]


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract cyclic time features from TransactionDT (seconds since ref)."""
    dt = df["TransactionDT"]
    day_sec  = 86_400
    week_sec = 7 * day_sec

    df = df.copy()
    df["hour_sin"]    = np.sin(2 * np.pi * (dt % day_sec)  / day_sec)
    df["hour_cos"]    = np.cos(2 * np.pi * (dt % day_sec)  / day_sec)
    df["weekday_sin"] = np.sin(2 * np.pi * (dt % week_sec) / week_sec)
    df["weekday_cos"] = np.cos(2 * np.pi * (dt % week_sec) / week_sec)
    return df


def _amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform and bin TransactionAmt."""
    df = df.copy()
    df["log_amt"]   = np.log1p(df["TransactionAmt"])
    df["amt_cents"] = (df["TransactionAmt"] * 100).astype(int) % 100  # cents digit
    return df


def build_node_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = True,
) -> tuple[np.ndarray, StandardScaler]:
    """
    Convert a merged transaction DataFrame into a float32 feature matrix.

    Args:
        df:          Merged train or test DataFrame.
        scaler:      Pass a fitted scaler when transforming test data.
        fit_scaler:  True for train, False for test.

    Returns:
        X        : np.ndarray of shape (N, F), float32
        scaler   : fitted StandardScaler (reuse on test set)
    """
    df = _time_features(df)
    df = _amount_features(df)

    drop = [c for c in _DROP_COLS if c in df.columns]
    feat_df = df.drop(columns=drop)

    # Fill NaN: median for numerics, -1 already set for categoricals
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True))

    X = feat_df.values.astype(np.float32)

    if fit_scaler:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        assert scaler is not None, "Pass a fitted scaler for test data"
        X = scaler.transform(X)

    print(f"[Features] shape={X.shape}  NaN={np.isnan(X).sum()}")
    return X, scaler
