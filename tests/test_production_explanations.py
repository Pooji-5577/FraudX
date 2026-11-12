import numpy as np
import pandas as pd
import pytest

from backend.src.features import MODEL_FEATURES
from backend.src.score import FraudScorer

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _batch(count=12):
    """One busy pseudo-customer with escalating amounts, plus sparse IEEE-CIS fields."""
    return pd.DataFrame([
        {
            "transaction_id": f"explain-{i:02d}",
            "TransactionDT": 90_000 + 120 * i,
            "amount": 25.0 * (1 + i * i),
            "card1": 9999,
            "card4": "visa",
            "card6": "debit",
            "addr1": 204.0,
            "ProductCD": "C" if i % 2 else "W",
            "P_emaildomain": "gmail.com" if i < count - 1 else "protonmail.com",
        }
        for i in range(count)
    ])


def test_scorer_loads_the_ieee_cis_production_artifact():
    scorer = FraudScorer()
    assert scorer.artifact["model_name"] == "tuned_xgboost_uncalibrated"
    assert scorer.feature_names == MODEL_FEATURES
    assert "IEEE-CIS" in scorer.artifact["dataset"]
    assert scorer.artifact["categories"]["ProductCD"]  # vocabulary was learned from the training window
    assert 0.0 < scorer.threshold < 1.0
    assert scorer.artifact["threshold_selected_on"] == "validation"


def test_every_row_explains_its_decision_consistently_with_the_threshold():
    scorer = FraudScorer()
    result = scorer.score_batch(_batch())

    for _, row in result.iterrows():
        assert np.isfinite(row["score"]) and 0.0 <= row["score"] <= 1.0
        assert row["flagged"] == (row["score"] >= scorer.threshold)
        decision = row["reasons"][-1]
        if row["flagged"]:
            assert "met the" in decision and "review threshold" in decision
            assert len(row["reasons"]) >= 2  # at least one SHAP-backed reason before the decision line
        else:
            assert row["reasons"] == [
                f"Score {row['score']:.3f} stayed below the {scorer.threshold:.3f} review threshold"
            ]


def test_reasons_are_readable_and_never_expose_raw_nan_values():
    scorer = FraudScorer()
    result = scorer.score_batch(_batch())
    texts = [reason for reasons in result["reasons"] for reason in reasons]

    assert texts
    assert not any("nan" in text.lower().split() for text in texts)
    assert not any("=nan" in text.replace(" ", "").lower() for text in texts)


def test_score_batch_fills_reviewer_parameters_with_honest_values():
    result = FraudScorer().score_batch(_batch())

    assert (result["ip_billing"] == "Not available").all()  # IEEE-CIS has no IP geolocation
    assert set(result["device"]) == {"Unknown"}  # no DeviceInfo supplied
    assert result["velocity"].iloc[0] == 0 and result["velocity"].iloc[-1] > 0
    assert result["hour"].between(0, 23).all()
    assert result["amount_deviation"].iloc[0] == 0.0  # no history yet
    assert result["amount_deviation"].iloc[-1] > 0  # amounts escalate
    assert (result["status"] == np.where(result["flagged"], "Flagged", "Not flagged")).all()
