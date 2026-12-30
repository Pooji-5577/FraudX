"""SHAP-backed feature attribution and reviewer-friendly reason codes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.src.features import (
    FREQUENCY_KEYS,
    MODEL_FEATURES,
    PROFILE_FEATURES,
    START_DAY_FEATURES,
)


def shap_contributions(model, matrix: pd.DataFrame) -> np.ndarray:
    import shap

    if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
        transformed = model.named_steps["standardscaler"].transform(matrix)
        explainer = shap.LinearExplainer(model.named_steps["logisticregression"], transformed)
        values = explainer.shap_values(transformed)
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


_GROUP_LABELS = {
    "C": "Vesta count feature",
    "D": "Vesta time-delta feature",
    "V": "Vesta engineered feature",
}


def _fmt(value) -> str:
    return "missing" if pd.isna(value) else f"{float(value):,.6g}"


def _reason(feature: str, row: pd.Series) -> str:
    value = row[feature]
    amount = float(row["amount"])
    has_history = float(row.get("uid_txn_count_prior", 0) or 0) > 0
    # Values are lambdas so only the requested feature's text is built; evaluating all of
    # them eagerly would fail on unrelated NaN values.
    reasons = {
        "card_txn_count_1h": lambda: f"{int(value)} earlier transactions on this card in the last hour",
        "card_txn_count_24h": lambda: f"{int(value)} earlier transactions on this card in the last 24 hours",
        "uid_txn_count_24h": lambda: f"{int(value)} earlier transactions for this customer profile in the last 24 hours",
        "uid_txn_count_prior": lambda: (
            f"Customer profile has {int(value)} earlier transactions"
            if value else "No earlier transactions were found for this customer profile"
        ),
        "uid_amount_zscore": lambda: (
            f"Amount {amount:,.2f} is {abs(value):.1f} standard deviations "
            f"{'above' if value >= 0 else 'below'} this customer profile's prior average"
        ),
        "uid_amount_mean": lambda: (
            f"Customer profile's prior average amount was {value:,.2f}"
            if not pd.isna(value) else "No prior spending baseline for this customer profile"
        ),
        "uid_amount_std": lambda: "Customer profile's prior spending was unusually variable",
        "amount_to_uid_mean_ratio": lambda: (
            f"Amount was {value:.1f}x the customer profile's prior average"
            if has_history and not pd.isna(value) else "Amount evaluated without prior customer history"
        ),
        "amount": lambda: f"Transaction amount {amount:,.2f} was a strong model signal",
        "amount_log": lambda: f"Transaction amount {amount:,.2f} was a strong model signal",
        "amount_cents": lambda: f"Amount {amount:,.2f} has a cents pattern the model associates with risk",
        "seconds_since_uid_last_txn": lambda: (
            "No earlier transaction was available for this customer profile"
            if value < 0 else
            f"Transaction followed this customer profile's previous payment by {value / 60:,.1f} minutes"
        ),
        "rapid_repeat": lambda: "Transaction occurred within 5 minutes of this customer profile's previous payment",
        "uid_new_email": lambda: f"Email domain {row.get('P_emaildomain')} is new for this customer profile",
        "uid_new_device": lambda: f"Device {row.get('DeviceInfo')} is new for this customer profile",
        "uid_new_product": lambda: f"Product code {row.get('ProductCD')} is new for this customer profile",
        "email_mismatch": lambda: (
            f"Purchaser email domain {row.get('P_emaildomain')} differs from recipient domain {row.get('R_emaildomain')}"
        ),
        "hour_sin": lambda: f"Transaction time ({row['timestamp']}) contributed to the risk score",
        "hour_cos": lambda: f"Transaction time ({row['timestamp']}) contributed to the risk score",
        "weekday": lambda: f"Day of week ({row['timestamp']:%A}) contributed to the risk score",
        "dist1": lambda: f"Distance field dist1={_fmt(value)} contributed to the risk score",
        "dist2": lambda: f"Distance field dist2={_fmt(value)} contributed to the risk score",
        "addr1": lambda: f"Billing region code addr1={_fmt(value)} contributed to the risk score",
        "addr2": lambda: f"Billing country code addr2={_fmt(value)} contributed to the risk score",
    }
    if feature in reasons:
        return reasons[feature]()  # lazy: only the requested feature is formatted
    if feature in FREQUENCY_KEYS:
        subject = " + ".join(FREQUENCY_KEYS[feature])
        if value <= 0:
            return f"This {subject} value was never seen in the training data"
        return f"This {subject} value appears in {value:.3%} of training transactions"
    if feature in PROFILE_FEATURES:
        column = feature[len("uid_"):-len("_mean")]
        if pd.isna(value):
            return f"No earlier {column} values were available for this customer profile"
        return f"Customer profile's earlier average {column} was {_fmt(value)}"
    if feature in START_DAY_FEATURES:
        column = feature[: -len("_start_day")]
        if pd.isna(value):
            return f"{column} was not provided for this transaction, which the model associates with higher risk"
        return f"Start day estimated from Vesta time-delta {column} contributed to the risk score"
    if feature.endswith("_code"):
        column = feature[: -len("_code")]
        raw = row.get(column)
        shown = "missing" if pd.isna(raw) else str(raw)
        if pd.isna(raw):
            return f"{column} was not provided for this transaction, which the model associates with higher risk"
        return f"{column} = {shown} contributed to the risk score"
    if pd.isna(value):
        return f"{feature} was not provided for this transaction, which the model associates with higher risk"
    if feature[0] in _GROUP_LABELS and feature[1:].isdigit():
        return f"{_GROUP_LABELS[feature[0]]} {feature} = {_fmt(value)} increased risk"
    if feature.startswith("id_") or feature.startswith("card"):
        return f"Identity/card field {feature} = {_fmt(value)} increased risk"
    return f"{feature}={_fmt(value)} increased risk"


def explain_flagged(
    model,
    featured: pd.DataFrame,
    probabilities,
    threshold: float,
    feature_names: list[str] | None = None,
    top_n: int = 3,
) -> list[list[str]]:
    feature_names = feature_names or MODEL_FEATURES
    result: list[list[str]] = [[] for _ in range(len(featured))]
    flagged_positions = np.flatnonzero(np.asarray(probabilities) >= threshold)
    if len(flagged_positions) == 0:
        return result
    matrix = featured.iloc[flagged_positions][feature_names].astype("float32")
    contributions = shap_contributions(model, matrix)
    for local_i, position in enumerate(flagged_positions):
        positive = np.flatnonzero(contributions[local_i] > 0)
        ranked = positive[np.argsort(contributions[local_i, positive])[::-1]][:top_n]
        if len(ranked) == 0:
            ranked = np.argsort(np.abs(contributions[local_i]))[::-1][:top_n]
        result[position] = [_reason(feature_names[j], featured.iloc[position]) for j in ranked]
    return result
