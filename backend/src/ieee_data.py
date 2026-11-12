"""Load and join the IEEE-CIS Fraud Detection training files.

Source: https://www.kaggle.com/competitions/ieee-fraud-detection/data
Place ``train_transaction.csv`` and ``train_identity.csv`` in ``backend/data/ieee/``.

The loader keeps Vesta's column names for model inputs (C*, D*, M*, V*, id_*, card*, ...)
and renames only the four fields the rest of the app already relies on:

    TransactionID -> transaction_id
    isFraud       -> is_fraud   (training data only)
    TransactionAmt-> amount
    TransactionDT -> timestamp  (seconds offset converted to a UTC datetime)

``TransactionDT`` is a time delta in seconds from an undisclosed reference. The community
consensus (and Kaggle's own discussion) places the reference at 2017-11-30, which gives
plausible hour-of-day and weekday patterns, so we use it. Absolute dates are an
approximation; only ordering and elapsed time are exact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ieee"
REFERENCE_TIME = pd.Timestamp("2017-11-30", tz="UTC")


def dt_to_timestamp(seconds) -> pd.Series:
    return REFERENCE_TIME + pd.to_timedelta(pd.to_numeric(seconds), unit="s")


def load_ieee(data_dir: Path = DATA_DIR, nrows: int | None = None) -> pd.DataFrame:
    """Return the merged, chronologically sorted training frame."""
    transaction_path = data_dir / "train_transaction.csv"
    identity_path = data_dir / "train_identity.csv"
    for path in (transaction_path, identity_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download the IEEE-CIS Fraud Detection data from "
                "https://www.kaggle.com/competitions/ieee-fraud-detection/data and place "
                "train_transaction.csv and train_identity.csv in backend/data/ieee/."
            )
    transactions = pd.read_csv(transaction_path, nrows=nrows)
    identity = pd.read_csv(identity_path)
    frame = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    frame = frame.rename(
        columns={
            "TransactionID": "transaction_id",
            "isFraud": "is_fraud",
            "TransactionAmt": "amount",
        }
    )
    frame["timestamp"] = dt_to_timestamp(frame["TransactionDT"])
    frame = frame.sort_values(["TransactionDT", "transaction_id"], kind="mergesort")
    # Downcast floats to keep ~600k x 430 columns well under a few GB.
    float_columns = frame.select_dtypes(include="float64").columns.difference(["amount"])
    frame[float_columns] = frame[float_columns].astype(np.float32)
    return frame.reset_index(drop=True)
