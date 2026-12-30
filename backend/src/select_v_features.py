"""Pick the most useful Vesta V columns using ONLY the training window (oldest 70%).

Usage: python -m backend.src.select_v_features [--top 80]
Prints a Python list to paste into ``V_FEATURES`` in features.py and writes
backend/reports/metrics/v_feature_gain.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from backend.src import features
from backend.src.features import FeatureState, engineer_features, fit_categories, fit_frequencies, model_matrix
from backend.src.ieee_data import load_ieee


def select(top: int = 80, seed: int = 20260903) -> list[str]:
    raw = load_ieee()
    cut = int(len(raw) * 0.70)
    state = FeatureState(
        categories=fit_categories(raw.iloc[:cut]), frequencies=fit_frequencies(raw.iloc[:cut])
    )
    all_v = [f"V{i}" for i in range(1, 340)]
    columns = features.model_features(all_v)
    featured = engineer_features(raw.iloc[:cut], state)
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
                          colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=seed)
    model.fit(model_matrix(featured, columns), featured["is_fraud"].astype(int))
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    v_gain = gain[gain.index.isin(all_v)].sort_values(ascending=False)
    out = Path(__file__).resolve().parents[1] / "reports" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    v_gain.rename("gain").to_csv(out / "v_feature_gain.csv")
    return sorted(v_gain.index[:top], key=lambda c: int(c[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=80)
    print(select(parser.parse_args().top))
