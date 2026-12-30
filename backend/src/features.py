"""Point-in-time-correct feature engineering for IEEE-CIS transactions.

IEEE-CIS has no customer or device identifier, so we build a *pseudo-customer* key
(``uid``) from the card attributes, billing zip (``addr1``) and an estimated account
start day (``TransactionDT / 86400 - D1``). This is the widely used community approach;
it is a heuristic, not ground truth, and will sometimes merge or split real customers.

History features (counts, amount statistics, "new email/device/product for this uid")
use only transactions strictly earlier than the row being scored. Rows that share a
timestamp see the same prior state and are inserted into history afterwards.

Two more groups help separate unusual-but-legitimate payments from fraud:

* ``D*_start_day`` turns Vesta's "days since" columns into the calendar day they point
  to. That day stays the same across one account's payments, while the raw gap grows.
* ``*_frequency`` is how common a card, area, email domain or device was in the training
  window. The table is learned from training rows only and saved with the model.

Vesta's own engineered columns (C*, D*, M*, V*, id_*) are passed through unchanged;
their exact meaning is masked by the dataset publisher.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"transaction_id", "amount", "card1"}
# Either ``timestamp`` or ``TransactionDT`` (seconds offset) must be present.

C_FEATURES = [f"C{i}" for i in range(1, 15)]
D_FEATURES = [f"D{i}" for i in range(1, 16)]
# Vesta-engineered V columns kept after training-window gain selection
# (top 80 by gain on the oldest 70% only; reproduce with
# ``python -m backend.src.select_v_features``).
V_FEATURES: list[str] = [
    "V12", "V13", "V20", "V30", "V32", "V44", "V45", "V49", "V54", "V57",
    "V58", "V61", "V62", "V64", "V67", "V69", "V70", "V71", "V72", "V73",
    "V82", "V84", "V87", "V90", "V91", "V102", "V128", "V149", "V152", "V154",
    "V155", "V156", "V158", "V161", "V162", "V163", "V172", "V175", "V185", "V187",
    "V189", "V194", "V198", "V201", "V205", "V223", "V225", "V227", "V232", "V238",
    "V239", "V243", "V244", "V246", "V248", "V249", "V257", "V258", "V261", "V266",
    "V279", "V281", "V283", "V293", "V294", "V295", "V296", "V297", "V308", "V312",
    "V315", "V317", "V318", "V322", "V323", "V324", "V326", "V332", "V333", "V335",
]
NUMERIC_NATIVE = (
    ["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
    + C_FEATURES
    + D_FEATURES
    + [f"id_{i:02d}" for i in range(1, 12)]
    + ["id_13", "id_14", "id_17", "id_18", "id_19", "id_20", "id_21", "id_22",
       "id_24", "id_25", "id_26", "id_32"]
)
CATEGORICAL = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo", "id_12", "id_15", "id_16", "id_23", "id_27", "id_28",
       "id_29", "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
)
MIN_CATEGORY_COUNT = 20

# Vesta time gaps converted to the (stable) calendar day they point back to.
START_DAY_SOURCES = ["D2", "D4", "D10", "D11", "D15"]
START_DAY_FEATURES = [f"{column}_start_day" for column in START_DAY_SOURCES]
# Columns whose earlier average is tracked for each customer profile.
PROFILE_SOURCES = ["C1", "C5", "C9", "C11", "C13", "C14", "D4", "D9", "D10", "D15", "dist1"]
PROFILE_FEATURES = [f"uid_{column}_mean" for column in PROFILE_SOURCES]
# Feature name -> columns whose combined value is counted in the training window.
FREQUENCY_KEYS = {
    "card1_frequency": ["card1"],
    "addr1_frequency": ["addr1"],
    "card1_addr1_frequency": ["card1", "addr1"],
    "card_frequency": ["card1", "card2", "card3", "card5", "card4", "card6"],
    "P_emaildomain_frequency": ["P_emaildomain"],
    "DeviceInfo_frequency": ["DeviceInfo"],
    "browser_frequency": ["id_31"],
}
FREQUENCY_FEATURES = list(FREQUENCY_KEYS)

ENGINEERED = [
    "amount_log", "amount_cents", "hour_sin", "hour_cos", "weekday",
    "email_mismatch", "card_txn_count_1h", "card_txn_count_24h",
    "uid_txn_count_prior", "uid_txn_count_24h", "uid_amount_mean", "uid_amount_std",
    "uid_amount_zscore", "amount_to_uid_mean_ratio", "seconds_since_uid_last_txn",
    "rapid_repeat", "uid_new_email", "uid_new_device", "uid_new_product",
]


def model_features(v_features: list[str] | None = None) -> list[str]:
    v_features = V_FEATURES if v_features is None else v_features
    return (
        ["amount"] + ENGINEERED + START_DAY_FEATURES + PROFILE_FEATURES + FREQUENCY_FEATURES
        + NUMERIC_NATIVE + v_features
        + [f"{column}_code" for column in CATEGORICAL]
    )


MODEL_FEATURES = model_features()


def fit_categories(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Map each categorical value seen at least MIN_CATEGORY_COUNT times to an integer code."""
    categories: dict[str, dict[str, int]] = {}
    for column in CATEGORICAL:
        if column not in frame.columns:
            categories[column] = {}
            continue
        counts = frame[column].dropna().astype(str).value_counts()
        kept = sorted(counts[counts >= MIN_CATEGORY_COUNT].index)
        categories[column] = {value: code for code, value in enumerate(kept)}
    return categories


def _frequency_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Join key columns as text, formatting numbers as float64 so int and float inputs match."""
    parts = [
        (
            pd.to_numeric(frame[column], errors="coerce").astype("float64")
            if column in NUMERIC_NATIVE else frame[column]
        ).astype(object).where(frame[column].notna(), "missing").astype(str)
        for column in columns
    ]
    return parts[0] if len(parts) == 1 else parts[0].str.cat(parts[1:], sep="|")


def fit_frequencies(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of rows holding each value. Fit on training rows only."""
    frame = frame.reindex(columns=list(dict.fromkeys(sum(FREQUENCY_KEYS.values(), []))))
    return {
        name: _frequency_key(frame, columns).value_counts(normalize=True).to_dict()
        for name, columns in FREQUENCY_KEYS.items()
    }


def frequency_features(
    frame: pd.DataFrame, frequencies: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """Look up each row's training-window frequency; values never seen in training get 0."""
    return pd.DataFrame(
        {
            name: _frequency_key(frame, columns).map(frequencies.get(name, {})).astype(float).fillna(0.0)
            for name, columns in FREQUENCY_KEYS.items()
        },
        index=frame.index,
    )


@dataclass
class RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    @property
    def std(self) -> float:
        return sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)


@dataclass
class FeatureState:
    """Mutable history used for chronological batch or online scoring."""

    categories: dict[str, dict[str, int]] | None = None
    # Never fitted on the rows being scored: that would let later rows change earlier ones.
    frequencies: dict[str, dict[str, float]] | None = None
    card_1h: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    card_24h: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    uid_24h: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    uid_stats: dict[str, RunningStats] = field(default_factory=dict)
    uid_emails: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    uid_devices: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    uid_products: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    uid_last_seconds: dict[str, float] = field(default_factory=dict)
    # uid -> (sum, count of known values) for each PROFILE_SOURCES column
    uid_profile: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    latest_seconds: float | None = None


def _prune(queue: deque, cutoff: float) -> None:
    while queue and queue[0] < cutoff:
        queue.popleft()


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if "timestamp" not in frame.columns and "TransactionDT" not in frame.columns:
        raise ValueError("missing required column: timestamp or TransactionDT")
    result = frame.copy()
    if "timestamp" in result.columns:
        result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="raise")
        if "TransactionDT" not in result.columns:
            from backend.src.ieee_data import REFERENCE_TIME

            result["TransactionDT"] = (result["timestamp"] - REFERENCE_TIME).dt.total_seconds()
    else:
        from backend.src.ieee_data import dt_to_timestamp

        result["timestamp"] = dt_to_timestamp(result["TransactionDT"])
    result["TransactionDT"] = pd.to_numeric(result["TransactionDT"], errors="raise")
    result["amount"] = pd.to_numeric(result["amount"], errors="raise")
    if (result["amount"] < 0).any():
        raise ValueError("amount must be non-negative")
    numeric = NUMERIC_NATIVE + V_FEATURES
    present = [c for c in numeric if c in result.columns]
    result[present] = result[present].apply(pd.to_numeric, errors="coerce")
    # Add every absent input column in one concat (inserting one by one fragments the frame).
    absent = {c: np.nan for c in numeric + CATEGORICAL if c not in result.columns}
    if absent:
        result = pd.concat([result, pd.DataFrame(absent, index=result.index)], axis=1)
    return result.copy()  # defragment after many column inserts


def engineer_features(frame: pd.DataFrame, state: FeatureState | None = None) -> pd.DataFrame:
    """Return original rows plus model features based strictly on earlier timestamps."""
    state = state or FeatureState()
    if state.categories is None:
        state.categories = fit_categories(frame)
    data = _prepare(frame)
    if data.empty:
        raise ValueError("at least one transaction is required")
    if state.latest_seconds is not None and data["TransactionDT"].min() <= state.latest_seconds:
        raise ValueError(
            "transactions must be later than previously scored data; submit equal-timestamp rows in one batch"
        )
    data["input_order_internal"] = np.arange(len(data))
    data = data.sort_values(["TransactionDT", "transaction_id"], kind="mergesort").reset_index(drop=True)

    seconds = data["TransactionDT"].to_numpy(dtype=float)
    amounts = data["amount"].to_numpy(dtype=float)
    # Keys must not depend on dtype: card1 is an int in the CSV but a float once it has
    # passed through JSON/pydantic, and "13926" != "13926.0" would silently orphan a
    # request from its own history. Format every numeric key part as float64.
    key_numbers = data[["card1", "card2", "card3", "card5", "addr1"]].astype("float64").astype(str)
    card_key = (
        key_numbers[["card1", "card2", "card3", "card5"]].agg("|".join, axis=1)
        + "|" + data["card4"].astype(str) + "|" + data["card6"].astype(str)
    ).to_numpy()
    start_day = np.floor(seconds / 86400.0 - data["D1"].to_numpy(dtype=float))
    uid = (card_key + "|" + key_numbers["addr1"] + "|" + pd.Series(start_day).astype(str)).to_numpy()
    email = data["P_emaildomain"].astype(str).to_numpy()
    device = data["DeviceInfo"].astype(str).to_numpy()
    product = data["ProductCD"].astype(str).to_numpy()
    email_known = data["P_emaildomain"].notna().to_numpy()
    device_known = data["DeviceInfo"].notna().to_numpy()

    profile_values = data[PROFILE_SOURCES].to_numpy(dtype=float)
    profile_known = ~np.isnan(profile_values)
    profile_values = np.where(profile_known, profile_values, 0.0)

    n = len(data)
    profile_means = np.full((n, len(PROFILE_SOURCES)), np.nan)
    out = {name: np.zeros(n, dtype=float) for name in ENGINEERED}
    # Group rows that share a second: they all observe the same prior state.
    boundaries = np.flatnonzero(np.diff(seconds)) + 1
    for group in np.split(np.arange(n), boundaries):
        for i in group:
            c, u, t = card_key[i], uid[i], seconds[i]
            for queue, window in (
                (state.card_1h[c], 3600.0), (state.card_24h[c], 86400.0), (state.uid_24h[u], 86400.0)
            ):
                _prune(queue, t - window)
            stats = state.uid_stats.get(u)
            has_history = stats is not None and stats.count > 0
            std = stats.std if has_history else 0.0
            mean = stats.mean if has_history else np.nan
            out["card_txn_count_1h"][i] = len(state.card_1h[c])
            out["card_txn_count_24h"][i] = len(state.card_24h[c])
            out["uid_txn_count_prior"][i] = stats.count if has_history else 0
            out["uid_txn_count_24h"][i] = len(state.uid_24h[u])
            out["uid_amount_mean"][i] = mean
            out["uid_amount_std"][i] = std if has_history else np.nan
            out["uid_amount_zscore"][i] = (
                float(np.clip((amounts[i] - mean) / std, -20.0, 20.0)) if has_history and std > 1e-9 else 0.0
            )
            out["amount_to_uid_mean_ratio"][i] = (
                float(np.clip(amounts[i] / mean, 0.0, 25.0)) if has_history and mean > 1e-9 else np.nan
            )
            if has_history:
                sums, counts = state.uid_profile[u]
                np.divide(sums, counts, out=profile_means[i], where=counts > 0)
            last = state.uid_last_seconds.get(u)
            out["seconds_since_uid_last_txn"][i] = (t - last) if last is not None else -1.0
            out["rapid_repeat"][i] = float(last is not None and 0.0 <= t - last <= 300.0)
            out["uid_new_email"][i] = float(has_history and email_known[i] and email[i] not in state.uid_emails[u])
            out["uid_new_device"][i] = float(has_history and device_known[i] and device[i] not in state.uid_devices[u])
            out["uid_new_product"][i] = float(has_history and product[i] not in state.uid_products[u])
        for i in group:
            c, u, t = card_key[i], uid[i], seconds[i]
            state.card_1h[c].append(t)
            state.card_24h[c].append(t)
            state.uid_24h[u].append(t)
            state.uid_stats.setdefault(u, RunningStats()).update(amounts[i])
            state.uid_last_seconds[u] = t
            if u not in state.uid_profile:
                state.uid_profile[u] = (
                    np.zeros(len(PROFILE_SOURCES)), np.zeros(len(PROFILE_SOURCES))
                )
            sums, counts = state.uid_profile[u]
            sums += profile_values[i]
            counts += profile_known[i]
            if email_known[i]:
                state.uid_emails[u].add(email[i])
            if device_known[i]:
                state.uid_devices[u].add(device[i])
            state.uid_products[u].add(product[i])
    state.latest_seconds = float(seconds.max())

    hour = (seconds % 86400.0) / 3600.0
    out["amount_log"] = np.log1p(amounts)
    out["amount_cents"] = np.round(amounts - np.floor(amounts), 3)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekday"] = np.floor(seconds / 86400.0) % 7
    out["email_mismatch"] = (
        data["P_emaildomain"].notna() & data["R_emaildomain"].notna()
        & (data["P_emaildomain"] != data["R_emaildomain"])
    ).to_numpy(dtype=float)
    days = seconds / 86400.0
    for column, name in zip(START_DAY_SOURCES, START_DAY_FEATURES):
        out[name] = days - data[column].to_numpy(dtype=float)
    out.update(zip(PROFILE_FEATURES, profile_means.T))
    engineered = pd.concat(
        [pd.DataFrame(out, index=data.index), frequency_features(data, state.frequencies or {})], axis=1
    )
    codes = pd.DataFrame(
        {
            f"{column}_code": data[column].astype("string").map(state.categories[column]).astype(float)
            for column in CATEGORICAL
        },
        index=data.index,
    )
    result = pd.concat([data.drop(columns=[c for c in engineered.columns if c in data.columns]), engineered, codes], axis=1)
    result = result.sort_values("input_order_internal").drop(columns="input_order_internal")
    return result.reset_index(drop=True)


def model_matrix(featured: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    return featured.loc[:, features or MODEL_FEATURES].astype("float32")
