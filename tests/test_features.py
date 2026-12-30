import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from backend.src.features import (
    MODEL_FEATURES,
    FeatureState,
    engineer_features,
    fit_categories,
    fit_frequencies,
)

COLUMNS = [
    "transaction_id", "TransactionDT", "amount", "card1", "addr1",
    "P_emaildomain", "DeviceInfo", "ProductCD",
]


def _rows():
    # D1 is left missing, so all rows share one pseudo-customer (uid) keyed on the card.
    return pd.DataFrame(
        [
            ["t1", 36_000, 100.0, 1111, 300, "gmail.com", "SM-A", "W"],
            ["t2", 37_800, 120.0, 1111, 300, "gmail.com", "SM-A", "W"],
            ["t3", 43_200, 500.0, 1111, 300, "yahoo.com", "SM-B", "H"],
        ],
        columns=COLUMNS,
    )


def test_model_features_are_unique_and_all_produced():
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))
    featured = engineer_features(_rows())
    assert set(MODEL_FEATURES) <= set(featured.columns)


def test_future_rows_cannot_change_earlier_features():
    original = _rows()
    early_only = engineer_features(original.iloc[:2])
    with_future = engineer_features(original)
    assert_frame_equal(
        early_only[MODEL_FEATURES].reset_index(drop=True),
        with_future.iloc[:2][MODEL_FEATURES].reset_index(drop=True),
    )


def test_same_timestamp_rows_do_not_see_each_other():
    rows = _rows().iloc[:2].copy()
    rows.loc[1, "TransactionDT"] = rows.loc[0, "TransactionDT"]
    featured = engineer_features(rows)
    assert featured["card_txn_count_1h"].tolist() == [0, 0]
    assert featured["uid_txn_count_prior"].tolist() == [0, 0]


def test_expected_prior_history_values():
    featured = engineer_features(_rows())
    assert featured.loc[1, "card_txn_count_1h"] == 1
    assert featured.loc[1, "uid_new_device"] == 0
    assert featured.loc[1, "rapid_repeat"] == 0  # 30 minutes is not a rapid repeat
    assert featured.loc[1, "seconds_since_uid_last_txn"] == 1_800
    # t3 is 1.5 hours after t2, so only the 24-hour window sees both earlier rows.
    assert featured.loc[2, "card_txn_count_1h"] == 0
    assert featured.loc[2, "card_txn_count_24h"] == 2
    assert featured.loc[2, "uid_txn_count_prior"] == 2
    assert featured.loc[2, "uid_new_device"] == 1
    assert featured.loc[2, "uid_new_email"] == 1
    assert featured.loc[2, "uid_new_product"] == 1
    assert featured.loc[2, "amount_to_uid_mean_ratio"] == pytest.approx(500 / 110)
    assert featured.loc[2, "uid_amount_mean"] == pytest.approx(110.0)


def test_features_are_neutral_without_prior_history():
    featured = engineer_features(_rows().iloc[[0]])
    assert np.isnan(featured.loc[0, "amount_to_uid_mean_ratio"])
    assert featured.loc[0, "uid_amount_zscore"] == 0
    assert featured.loc[0, "uid_new_device"] == 0
    assert featured.loc[0, "rapid_repeat"] == 0
    assert featured.loc[0, "seconds_since_uid_last_txn"] == -1


def test_rapid_repeat_flags_a_payment_within_five_minutes():
    rows = _rows().iloc[:2].copy()
    rows.loc[1, "TransactionDT"] = rows.loc[0, "TransactionDT"] + 120
    assert engineer_features(rows).loc[1, "rapid_repeat"] == 1


def test_different_cards_do_not_share_history():
    rows = _rows().iloc[:2].copy()
    rows.loc[1, "card1"] = 2222
    featured = engineer_features(rows)
    assert featured["card_txn_count_1h"].tolist() == [0, 0]
    assert featured["uid_txn_count_prior"].tolist() == [0, 0]


def test_categorical_codes_use_training_vocabulary_and_unknowns_become_missing():
    rows = pd.DataFrame({"P_emaildomain": ["gmail.com"] * 25 + ["rare.example"] * 3})
    categories = fit_categories(rows)
    assert categories["P_emaildomain"] == {"gmail.com": 0}  # rare values fall below the minimum count
    featured = engineer_features(_rows(), FeatureState(categories=categories))
    assert featured.loc[0, "P_emaildomain_code"] == 0
    assert np.isnan(featured.loc[2, "P_emaildomain_code"])  # yahoo.com unseen in training


def test_timestamp_column_is_accepted_in_place_of_transaction_dt():
    rows = _rows().drop(columns="TransactionDT")
    rows["timestamp"] = ["2017-12-01T10:00:00Z", "2017-12-01T10:30:00Z", "2017-12-01T12:00:00Z"]
    featured = engineer_features(rows)
    assert featured.loc[1, "card_txn_count_1h"] == 1


def test_missing_required_columns_are_rejected():
    with pytest.raises(ValueError, match="missing required columns"):
        engineer_features(_rows().drop(columns="card1"))


def test_state_rejects_out_of_order_or_repeated_timestamps():
    state = FeatureState()
    engineer_features(_rows().iloc[:2], state)
    with pytest.raises(ValueError, match="later than"):
        engineer_features(_rows().iloc[[0]], state)


def test_history_is_keyed_independently_of_numeric_dtype():
    """card1 is an int in Kaggle's CSV but a float after JSON/pydantic; both must share history."""
    rows = _rows().iloc[:2].copy()
    state = FeatureState()
    engineer_features(rows.iloc[:1], state)  # history recorded with an integer card1
    later = rows.iloc[1:].copy()
    later["card1"] = later["card1"].astype(float)  # request arrives as a float
    featured = engineer_features(later, state)
    assert featured.loc[0, "uid_txn_count_prior"] == 1
    assert featured.loc[0, "card_txn_count_1h"] == 1


def test_profile_averages_use_only_earlier_known_values():
    rows = _rows()
    rows["C1"] = [2.0, np.nan, 10.0]
    featured = engineer_features(rows)
    assert np.isnan(featured.loc[0, "uid_C1_mean"])  # no history yet
    assert featured.loc[1, "uid_C1_mean"] == 2.0
    assert featured.loc[2, "uid_C1_mean"] == 2.0  # the missing value is skipped, not counted as 0


def test_start_day_is_stable_while_the_raw_gap_grows():
    rows = _rows()
    rows["TransactionDT"] = [10 * 86_400, 12 * 86_400, 15 * 86_400]
    rows["D2"] = [4.0, 6.0, 9.0]
    assert engineer_features(rows)["D2_start_day"].tolist() == [6.0, 6.0, 6.0]


def test_frequencies_come_from_training_rows_and_ignore_dtype_and_missing_style():
    training = pd.DataFrame({"card1": [1111, 1111, 2222, 3333], "P_emaildomain": ["gmail.com", None, None, None]})
    state = FeatureState(
        categories=fit_categories(training), frequencies=fit_frequencies(training)
    )
    rows = _rows()
    rows["card1"] = [1111.0, 9999.0, 2222.0]
    rows["P_emaildomain"] = ["gmail.com", np.nan, None]
    featured = engineer_features(rows, state)
    assert featured["card1_frequency"].tolist() == [0.5, 0.0, 0.25]  # unseen card -> 0
    assert featured["P_emaildomain_frequency"].tolist() == [0.25, 0.75, 0.75]
