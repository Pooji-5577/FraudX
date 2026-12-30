"""Load the dashboard's transactions: demo fixtures, Razorpay payments, or a scored CSV."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import config, processing, razorpay_oauth
from frontend.ui import sync_csv_upload_state


def payments_frame(payments: list[dict]) -> pd.DataFrame:
    """Select merchant-facing fields instead of exposing the raw API payload."""
    if not payments:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "payment_id": [payment.get("id", "") for payment in payments],
            "created_at": [
                pd.to_datetime(payment.get("created_at"), unit="s", utc=True, errors="coerce")
                for payment in payments
            ],
            "amount": [
                razorpay_oauth.amount_from_subunits(payment.get("amount", 0), payment.get("currency", ""))
                for payment in payments
            ],
            "currency": [payment.get("currency", "") for payment in payments],
            "status": [payment.get("status", "") for payment in payments],
            "method": [payment.get("method", "") for payment in payments],
            "order_id": [payment.get("order_id") or "" for payment in payments],
            "email": [payment.get("email") or "" for payment in payments],
            "contact": [payment.get("contact") or "" for payment in payments],
            "international": [bool(payment.get("international", False)) for payment in payments],
            "velocity": [payment.get("velocity") for payment in payments],
            "ip_billing_mismatch": [payment.get("ip_billing_mismatch") for payment in payments],
            "new_device": [payment.get("new_device") for payment in payments],
            "amount_deviation": [payment.get("amount_deviation") for payment in payments],
            "risk_score": [payment.get("risk_score") for payment in payments],
            "risk_status": [payment.get("risk_status") for payment in payments],
            "actual": [payment.get("actual") for payment in payments],
        }
    ).sort_values("created_at", ascending=False, ignore_index=True)


def mock_payments(from_timestamp: int, to_timestamp: int) -> list[dict]:
    """Create deterministic Razorpay-shaped transactions for the requested period."""
    start = pd.to_datetime(from_timestamp, unit="s", utc=True)
    end = pd.to_datetime(to_timestamp, unit="s", utc=True)
    if start > end:
        return []
    timestamps = pd.date_range(start=start, end=end, periods=80)
    statuses = ["captured", "captured", "captured", "failed", "authorized", "refunded"]
    methods = ["upi", "card", "netbanking", "wallet", "card", "upi"]
    currencies = ["INR", "INR", "INR", "INR", "USD", "INR"]
    payments = []
    for index, timestamp in enumerate(reversed(timestamps)):
        status = statuses[index % len(statuses)]
        velocity = 1 + ((index * 5) % 18)
        ip_billing_mismatch = index % 7 == 0
        new_device = index % 5 == 0
        amount_deviation = ((index * 19) % 141) - 20
        odd_hour = timestamp.hour < 6 or timestamp.hour >= 23
        risk_score = min(
            0.99,
            0.35 * min(velocity / 12, 1)
            + 0.20 * ip_billing_mismatch
            + 0.33 * new_device
            + 0.04 * min(abs(amount_deviation) / 100, 1)
            + 0.08 * odd_hour,
        )
        risk_status = (
            "High risk"
            if risk_score >= config.DEMO_BLOCKING_THRESHOLD
            else "Review"
            if risk_score >= config.DEMO_REVIEW_THRESHOLD
            else "Low risk"
        )
        payments.append(
            {
                "id": f"pay_demo_{index + 1:04d}",
                "created_at": int(timestamp.timestamp()),
                "amount": 9_900 + ((index * 7_913) % 240_000),
                "currency": currencies[index % len(currencies)],
                "status": status,
                "method": methods[index % len(methods)],
                "order_id": f"order_demo_{index + 1:04d}",
                "email": f"customer{(index % 18) + 1}@example.com",
                "contact": f"+9190000{index % 100000:05d}",
                "international": currencies[index % len(currencies)] != "INR",
                "velocity": velocity,
                "ip_billing_mismatch": ip_billing_mismatch,
                "new_device": new_device,
                "amount_deviation": amount_deviation,
                "risk_score": round(risk_score, 3),
                "risk_status": risk_status,
                "actual": "Fraud" if index % 11 == 0 else "Legitimate",
            }
        )
    return payments


def format_currency_costs(costs: dict[str, float]) -> str:
    symbols = {"INR": "₹", "USD": "$"}
    if not costs:
        return "₹0.00"
    return " · ".join(
        f"{symbols.get(currency, currency + ' ')}{amount:,.2f}"
        for currency, amount in sorted(costs.items())
    )


def load_dashboard_transactions(*, show_date_filter: bool = False) -> pd.DataFrame:
    today = pd.Timestamp.now(tz="UTC").date()
    default_start = today - pd.Timedelta(days=29)
    loaded_range = st.session_state.get("razorpay_loaded_range", (default_start, today))
    selected_dates = loaded_range
    apply_dates = False
    if show_date_filter:
        with st.form("razorpay_date_filters"):
            date_column, action_column = st.columns([3, 1], vertical_alignment="bottom")
            with date_column:
                selected_dates = st.date_input(
                    "Transaction date range (UTC)", value=loaded_range, max_value=today
                )
            with action_column:
                apply_dates = st.form_submit_button(
                    "Apply date range", type="primary", use_container_width=True
                )
    if apply_dates or "razorpay_payments" not in st.session_state:
        if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
            st.warning("Choose both a start date and an end date.")
            return payments_frame(st.session_state.get("razorpay_payments", []))
        range_start, range_end = selected_dates
        if range_start > range_end:
            st.warning("The start date must be before the end date.")
            return payments_frame(st.session_state.get("razorpay_payments", []))
        from_timestamp = int(pd.Timestamp(range_start, tz="UTC").timestamp())
        to_timestamp = int(
            (pd.Timestamp(range_end, tz="UTC") + pd.Timedelta(days=1, seconds=-1)).timestamp()
        )
        connection = st.session_state["razorpay_connection"]
        try:
            with st.spinner("Loading transactions from Razorpay…"):
                st.session_state["razorpay_payments"] = (
                    mock_payments(from_timestamp, to_timestamp)
                    if connection.get("mock")
                    else razorpay_oauth.fetch_payments(
                        connection["access_token"],
                        from_timestamp=from_timestamp,
                        to_timestamp=to_timestamp,
                    )
                )
                st.session_state["razorpay_loaded_range"] = (range_start, range_end)
        except razorpay_oauth.RazorpayOAuthError as exc:
            st.error(str(exc))
    return payments_frame(st.session_state.get("razorpay_payments", []))


def active_transaction_dataset(transactions: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Return the uploaded scored dataset when it is the active review source."""
    sync_csv_upload_state()
    upload_result = st.session_state.get("csv_tester_results")
    if upload_result and st.session_state.get("csv_tester_active"):
        return processing.uploaded_scores_to_dashboard_transactions(
            upload_result["scored"],
            review_threshold=float(upload_result.get("decision_threshold") or config.DEMO_REVIEW_THRESHOLD),
        ), True
    return transactions, False
