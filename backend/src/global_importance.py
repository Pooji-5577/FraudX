"""Real, held-out global feature importance for the dashboard's signal panel.

Computes mean(|SHAP value|) per model feature on the same untouched test
window reported in backend/reports/metrics/evaluation.json, then groups the model
features into the signal categories the dashboard names, so the panel
shows a measured statistic instead of an illustrative guess.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.src.explain import shap_contributions
from backend.src.features import (
    C_FEATURES,
    D_FEATURES,
    FREQUENCY_FEATURES,
    MODEL_FEATURES,
    PROFILE_FEATURES,
    START_DAY_FEATURES,
    V_FEATURES,
    FeatureState,
    engineer_features,
    model_matrix,
)
from backend.src.ieee_data import load_ieee

def _build_signal_groups() -> dict[str, list[str]]:
    categorical_codes = lambda names: [f"{n}_code" for n in names]  # noqa: E731
    groups: dict[str, list[str]] = {
        "Transaction velocity": [
            "card_txn_count_1h", "card_txn_count_24h", "uid_txn_count_24h", "uid_txn_count_prior",
        ],
        "Amount deviation": [
            "amount", "amount_log", "amount_cents", "uid_amount_mean", "uid_amount_std",
            "uid_amount_zscore", "amount_to_uid_mean_ratio",
        ],
        "New identity signals": [
            "uid_new_email", "uid_new_device", "uid_new_product", "email_mismatch",
        ],
        "Time of day": ["hour_sin", "hour_cos", "weekday"],
        "Transaction recency": ["seconds_since_uid_last_txn", "rapid_repeat"],
        "Card & billing profile": [
            "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
            *categorical_codes(["ProductCD", "card4", "card6"]),
        ],
        "Email domain": categorical_codes(["P_emaildomain", "R_emaildomain"]),
        "Device & browser identity": [
            *[f"id_{i:02d}" for i in range(1, 12)],
            "id_13", "id_14", "id_17", "id_18", "id_19", "id_20", "id_21", "id_22",
            "id_24", "id_25", "id_26", "id_32",
            *categorical_codes([
                "DeviceType", "DeviceInfo", "id_12", "id_15", "id_16", "id_23", "id_27", "id_28",
                "id_29", "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
            ]),
        ],
        "Vesta count features (C)": list(C_FEATURES),
        "Vesta time-delta features (D)": [*D_FEATURES, *START_DAY_FEATURES],
        "Customer profile averages": list(PROFILE_FEATURES),
        "How common the card, email or device is": list(FREQUENCY_FEATURES),
        "Vesta match flags (M)": categorical_codes([f"M{i}" for i in range(1, 10)]),
        "Vesta engineered features (V)": list(V_FEATURES),
    }
    return groups


SIGNAL_GROUPS: dict[str, list[str]] = _build_signal_groups()


def _assert_groups_partition_features() -> None:
    grouped_features = {f for group in SIGNAL_GROUPS.values() for f in group}
    if grouped_features != set(MODEL_FEATURES):
        missing = set(MODEL_FEATURES) - grouped_features
        extra = grouped_features - set(MODEL_FEATURES)
        raise ValueError(f"SIGNAL_GROUPS must partition MODEL_FEATURES exactly; missing={missing} extra={extra}")


def group_and_normalize(mean_abs_shap: pd.Series) -> dict[str, float]:
    """Sum a per-feature mean(|SHAP|) series into signal groups, normalized to percent."""
    _assert_groups_partition_features()
    group_totals = {name: float(mean_abs_shap[feats].sum()) for name, feats in SIGNAL_GROUPS.items()}
    grand_total = sum(group_totals.values())
    return {
        name: round(100 * value / grand_total, 1) if grand_total else 0.0
        for name, value in group_totals.items()
    }


def compute_featured_importance(featured: pd.DataFrame, explanation_model) -> dict[str, float]:
    """Return grouped mean absolute SHAP influence for a scored dataset."""
    return compute_featured_importance_details(featured, explanation_model)[
        "signal_importance_percent"
    ]


def compute_featured_importance_details(featured: pd.DataFrame, explanation_model) -> dict:
    """Return SHAP influence and row coverage for each signal group."""
    if featured.empty:
        empty = {name: 0.0 for name in SIGNAL_GROUPS}
        return {
            "signal_importance_percent": empty,
            "signal_support_percent": empty.copy(),
        }
    contributions = shap_contributions(explanation_model, model_matrix(featured))
    absolute = np.abs(contributions)
    mean_abs = pd.Series(absolute.mean(axis=0), index=MODEL_FEATURES)
    importance = group_and_normalize(mean_abs)
    support = {}
    feature_indexes = {feature: index for index, feature in enumerate(MODEL_FEATURES)}
    for signal, features in SIGNAL_GROUPS.items():
        group_mass = absolute[:, [feature_indexes[feature] for feature in features]].sum(axis=1)
        support[signal] = round(100 * float(np.count_nonzero(group_mass > 1e-12)) / len(featured), 1)
    return {
        "signal_importance_percent": importance,
        "signal_support_percent": support,
    }


def compute_global_importance(
    root: Path = Path(__file__).resolve().parents[1],
) -> dict:
    """Mean absolute SHAP contribution per signal group, normalized to percent."""
    _assert_groups_partition_features()

    artifact = joblib.load(root / "models" / "fraud_detector.joblib")
    raw = load_ieee(root / "data" / "ieee")
    featured = engineer_features(
        raw,
        FeatureState(categories=artifact["categories"], frequencies=artifact["frequencies"]),
    )
    test_started = pd.Timestamp(artifact["test_started"])
    test = featured[featured["timestamp"] >= test_started]
    # SHAP over ~177k rows x deep trees is slow; every 9th row spans the whole window.
    test = test.iloc[::9]

    return {
        "held_out_test_start": str(test_started),
        "held_out_rows": int(len(test)),
        "sampling": "every 9th row of the held-out window",
        "method": (
            "mean(|SHAP value|) per model feature over the held-out test set, "
            "grouped into dashboard signal names and normalized to sum to 100%"
        ),
        "signal_importance_percent": compute_featured_importance(test, artifact["explanation_model"]),
    }


def write_global_importance_artifact(
    root: Path = Path(__file__).resolve().parents[1],
) -> dict:
    result = compute_global_importance(root)
    output_path = root / "reports" / "metrics" / "global_feature_importance.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    result = write_global_importance_artifact()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
