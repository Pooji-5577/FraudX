"""Transaction explorer page."""

from __future__ import annotations

from html import escape
import json

import pandas as pd
import streamlit as st

from frontend import config, processing
from frontend.transactions import format_currency_costs
from frontend.ui import (
    PILL_COLORS,
    RISK_STATUS_PILL_LABELS,
    open_demo_view,
    render_page_header,
    sync_csv_upload_state,
)
from frontend.views.csv_tester import render_csv_batch_tester


def _render_fraud_parameters_panel(
    filtered: pd.DataFrame,
    *,
    signal_importance: dict[str, float] | None = None,
    signal_support: dict[str, float] | None = None,
    upload_active: bool = False,
    upload_pending: bool = False,
    upload_filename: str | None = None,
    upload_row_count: int | None = None,
    upload_flagged_count: int | None = None,
    decision_threshold: float | None = None,
) -> None:
    """Full-width panel: measured SHAP signal influence for the active dataset."""
    with st.container(border=True):
        st.markdown('<span class="explorer-panel-anchor"></span>', unsafe_allow_html=True)
        title = "Model signal influence" if upload_active else "Fraud detection parameters"
        st.markdown(
            f'<div class="explorer-panel-title">:material/tune: {title}</div>',
            unsafe_allow_html=True,
        )
        if upload_pending:
            st.info("Run the model to calculate signal influence for this CSV.")
            return
        if upload_active and not isinstance(signal_importance, dict):
            st.info("Dataset signal influence is unavailable for this scored CSV.")
            return
        if upload_active and not isinstance(signal_support, dict):
            st.info("Dataset signal coverage is unavailable for this scored CSV.")
            return
        caption = (
            "Mean absolute SHAP influence from the trained XGBoost model on this uploaded CSV."
            if upload_active
            else "Real mean absolute SHAP signal importance from the held-out test set — read-only."
        )
        st.markdown(f'<div class="explorer-panel-caption">{caption}</div>', unsafe_allow_html=True)
        if upload_active:
            row_count = int(upload_row_count) if upload_row_count is not None else len(filtered)
            flagged_count = (
                int(upload_flagged_count) if upload_flagged_count is not None else None
            )
            metadata = [
                f"Dataset: {str(upload_filename or 'uploaded CSV')}",
                f"{row_count:,} rows scored",
            ]
            if flagged_count is not None:
                metadata.append(f"{flagged_count:,} flagged")
            if decision_threshold is not None:
                metadata.append(f"review threshold {float(decision_threshold):.3f}")
            st.caption(" · ".join(metadata))
        try:
            importance_values = (
                signal_importance
                if upload_active
                else processing.load_global_importance(config.GLOBAL_IMPORTANCE_PATH)["signal_importance_percent"]
            )
            if not importance_values:
                st.info("Dataset signal influence is unavailable for this scored CSV.")
                return
            if upload_active:
                top_signal, top_percent = max(
                    importance_values.items(), key=lambda item: float(item[1])
                )
                st.markdown(
                    f"**Top model driver:** {escape(str(top_signal))} · "
                    f"{float(top_percent):.1f}% of total mean absolute SHAP influence"
                )
            def importance_row(signal: str, percent: float) -> str:
                coverage = (
                    f'<small>Contributed in {float(signal_support.get(signal, 0.0)):.1f}% of scored rows</small>'
                    if upload_active else ""
                )
                return (
                    f'<div class="importance-row"><div class="importance-signal">'
                    f'<span>{escape(str(signal))}</span>{coverage}</div>'
                    f'<div class="importance-track"><div class="importance-fill" style="width:{percent}%"></div></div>'
                    f'<strong>{percent:.1f}%</strong></div>'
                )

            rows = "".join(
                importance_row(str(signal), float(percent))
                for signal, percent in importance_values.items()
            )
            st.markdown(f'<div class="importance-panel">{rows}</div>', unsafe_allow_html=True)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            st.info(f"Signal importance unavailable: {exc}")


def render_transactions_view(transactions: pd.DataFrame, *, is_mock: bool) -> None:
    st.markdown('<span class="transaction-explorer-route-label">Transaction explorer</span>', unsafe_allow_html=True)
    sync_csv_upload_state()
    upload_result = st.session_state.get("csv_tester_results")
    using_upload = bool(upload_result and st.session_state.get("csv_tester_active"))
    upload_pending = st.session_state.get("csv_tester_upload") is not None and not using_upload
    if using_upload:
        transactions = processing.uploaded_scores_to_dashboard_transactions(
            upload_result["scored"],
            review_threshold=float(upload_result.get("decision_threshold") or config.DEMO_REVIEW_THRESHOLD),
        )
    has_model_scores = is_mock or using_upload
    loaded_range = st.session_state.get("razorpay_loaded_range")
    header_col, meta_col = st.columns([2.2, 1.3], vertical_alignment="top")
    with header_col:
        render_page_header(
            "Uploaded transaction results" if using_upload else "Transaction explorer" if is_mock else "Account transactions",
            f"Reviewing {len(transactions):,} transactions scored from the uploaded CSV."
            if using_upload else "Explore transactions, apply filters, and understand how fraud risk is computed."
            if is_mock else "Payment history loaded from the connected Razorpay Test Mode account.",
        )
    with meta_col:
        if loaded_range and not using_upload:
            st.markdown(
                '<div class="connection-bar" style="justify-content:center;margin-top:0.4rem;">'
                f'<span class="connection-led"></span>{loaded_range[0]:%d %b %Y} – {loaded_range[1]:%d %b %Y}</div>',
                unsafe_allow_html=True,
            )
        st.download_button(
            "Export", processing.csv_injection_safe(transactions).to_csv(index=False),
            "razorpay_transactions.csv", mime="text/csv", use_container_width=True,
            key="explorer_export_all",
        )
    if is_mock and not using_upload:
        st.info("Demo signals are simulated; they are not real Razorpay fraud findings.")
    elif using_upload:
        st.info("The table, totals, flagged count, averages, and signal influence below use the uploaded CSV.")

    prefill = st.session_state.pop("explorer_search_prefill", None)
    if prefill is not None:
        st.session_state["explorer_filter_search"] = prefill

    with st.container(border=True):
        st.markdown('<span class="filters-card-anchor"></span>', unsafe_allow_html=True)
        title_col, clear_col = st.columns([4, 1], vertical_alignment="center")
        with title_col:
            st.markdown(
                '<div class="filters-card-title">:material/filter_alt: Filters</div>', unsafe_allow_html=True
            )
        with clear_col:
            clear_clicked = st.button("Clear all", key="explorer_clear_filters", use_container_width=True)
        if clear_clicked:
            for key in (
                "explorer_filter_search", "explorer_filter_status", "explorer_filter_method",
                "explorer_filter_currency", "explorer_filter_risk_status", "explorer_filter_international",
                "explorer_geography_filter", "explorer_device_filter", "explorer_amount_min",
                "explorer_amount_max", "explorer_risk_min", "explorer_risk_max",
            ):
                st.session_state.pop(key, None)
            st.rerun()
        one, two, three, four = st.columns(4)
        with one:
            search = st.text_input(
                "Search", placeholder="Payment ID, order ID, email…", key="explorer_filter_search"
            )
            statuses = st.multiselect(
                "Status", sorted(value for value in transactions["status"].dropna().unique() if value),
                key="explorer_filter_status",
            )
        with two:
            methods = st.multiselect(
                "Payment method", sorted(value for value in transactions["method"].dropna().unique() if value),
                key="explorer_filter_method",
            )
            currencies = st.multiselect(
                "Currency", sorted(value for value in transactions["currency"].dropna().unique() if value),
                key="explorer_filter_currency",
            )
        with three:
            st.caption("Amount range")
            amount_min_col, amount_max_col = st.columns(2)
            with amount_min_col:
                min_amount = st.number_input(
                    "Amount min", value=None, placeholder="Min", label_visibility="collapsed",
                    key="explorer_amount_min",
                )
            with amount_max_col:
                max_amount = st.number_input(
                    "Amount max", value=None, placeholder="Max", label_visibility="collapsed",
                    key="explorer_amount_max",
                )
            international_only = st.checkbox(
                "International payments only", key="explorer_filter_international"
            )
        with four:
            risk_statuses = []
            min_risk = max_risk = None
            if has_model_scores and transactions["risk_status"].notna().any():
                st.caption("Risk score range (0–1)")
                risk_min_col, risk_max_col = st.columns(2)
                with risk_min_col:
                    min_risk = st.number_input(
                        "Risk min", value=None, placeholder="Min", label_visibility="collapsed",
                        min_value=0.0, max_value=1.0, step=0.05, key="explorer_risk_min",
                    )
                with risk_max_col:
                    max_risk = st.number_input(
                        "Risk max", value=None, placeholder="Max", label_visibility="collapsed",
                        min_value=0.0, max_value=1.0, step=0.05, key="explorer_risk_max",
                    )
                risk_statuses = st.multiselect(
                    "Risk status",
                    [v for v in ("High risk", "Review", "Low risk") if v in set(transactions["risk_status"])],
                    key="explorer_filter_risk_status",
                )
        if has_model_scores:
            geo_col, dev_col = st.columns(2)
            with geo_col:
                geography_filter = st.selectbox(
                    "Geography", ["Any", "Match", "Mismatch"], key="explorer_geography_filter"
                )
            with dev_col:
                device_filter = st.selectbox(
                    "Device", ["Any", "Known", "New"], key="explorer_device_filter"
                )
        else:
            geography_filter = device_filter = "Any"
        st.write("")

    filtered = transactions.copy()
    if search:
        needle = search.casefold()
        searchable = filtered[["payment_id", "order_id", "email", "contact"]].astype(str)
        filtered = filtered[
            searchable.apply(lambda column: column.str.casefold().str.contains(needle)).any(axis=1)
        ]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    if methods:
        filtered = filtered[filtered["method"].isin(methods)]
    if currencies:
        filtered = filtered[filtered["currency"].isin(currencies)]
    if min_amount is not None:
        filtered = filtered[filtered["amount"] >= min_amount]
    if max_amount is not None:
        filtered = filtered[filtered["amount"] <= max_amount]
    if has_model_scores and min_risk is not None:
        filtered = filtered[filtered["risk_score"] >= min_risk]
    if has_model_scores and max_risk is not None:
        filtered = filtered[filtered["risk_score"] <= max_risk]
    if risk_statuses:
        filtered = filtered[filtered["risk_status"].isin(risk_statuses)]
    if international_only:
        filtered = filtered[filtered["international"]]
    if has_model_scores and geography_filter != "Any":
        filtered = filtered[filtered["ip_billing_mismatch"].eq(geography_filter == "Mismatch")]
    if has_model_scores and device_filter != "Any":
        filtered = filtered[filtered["new_device"].eq(device_filter == "New")]

    render_csv_batch_tester()

    if has_model_scores:
        _render_fraud_parameters_panel(
            filtered,
            signal_importance=(upload_result or {}).get("signal_importance_percent")
            if using_upload else None,
            signal_support=(upload_result or {}).get("signal_support_percent")
            if using_upload else None,
            upload_active=using_upload,
            upload_pending=upload_pending,
            upload_filename=(upload_result or {}).get("filename") if using_upload else None,
            upload_row_count=(upload_result or {}).get("row_count") if using_upload else None,
            upload_flagged_count=(
                int(upload_result["scored"]["flagged"].astype(bool).sum())
                if using_upload else None
            ),
            decision_threshold=(upload_result or {}).get("decision_threshold")
            if using_upload else None,
        )
    else:
        st.caption("Fraud detection parameters are available in the synthetic demo.")

    total_values = filtered.groupby("currency")["amount"].sum().to_dict()
    avg_currency = filtered["currency"].mode().iat[0] if filtered["currency"].notna().any() else ""
    avg_amount = filtered["amount"].mean() if len(filtered) else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(":material/database: Total transactions", f"{len(filtered):,}")
    if has_model_scores:
        flagged = int(filtered["risk_status"].eq("High risk").sum())
        flagged_pct = (flagged / len(filtered) * 100) if len(filtered) else 0.0
        m2.metric(
            ":material/warning: Flagged transactions", f"{flagged:,}",
            delta=f"{flagged_pct:.1f}%", delta_color="inverse",
        )
    else:
        m2.metric(":material/check_circle: Captured", f"{filtered['status'].eq('captured').sum():,}")
    m3.metric(":material/payments: Total transaction amount", format_currency_costs(total_values))
    m4.metric(
        ":material/bar_chart: Avg. transaction amount",
        format_currency_costs({avg_currency: avg_amount}) if avg_currency else "₹0.00",
    )
    st.caption(f"Showing {len(filtered):,} of {len(transactions):,} loaded transactions.")

    st.markdown(f"#### Transactions ({len(filtered):,})")
    if has_model_scores:
        if using_upload:
            displayed = pd.DataFrame({
                "Transaction ID": filtered["payment_id"],
                "Date & Time": filtered["created_at"].dt.strftime("%d %b %Y, %I:%M %p"),
                "User": filtered["email"].where(filtered["email"].ne(""), filtered["contact"]),
                "Amount": filtered.apply(lambda row: f"{row['currency']} {row['amount']:,.2f}", axis=1),
                "Method": filtered["method"].str.title(),
                "Velocity/hr": pd.to_numeric(filtered["velocity"], errors="coerce").round(2),
                "Geo mismatch": filtered["ip_billing_mismatch"].map({1.0: "Mismatch", 0.0: "Match", True: "Mismatch", False: "Match"}).fillna("Unknown"),
                "Risk score": (filtered["risk_score"] * 100).round().astype("Int64"),
                "Status": filtered["risk_status"].map(RISK_STATUS_PILL_LABELS),
                "Reasons": filtered["reasons"].map(
                    lambda items: "; ".join(items) if isinstance(items, list) else str(items)
                ),
            })
        else:
            displayed = pd.DataFrame({
                "Transaction ID": filtered["payment_id"],
                "Date & Time": filtered["created_at"].dt.strftime("%d %b %Y, %I:%M %p"),
                "Customer": filtered["email"].where(filtered["email"].ne(""), filtered["contact"]),
                "Amount": filtered.apply(lambda row: f"{row['currency']} {row['amount']:,.2f}", axis=1),
                "Payment method": filtered["method"].str.title(),
                "Risk score": (filtered["risk_score"] * 100).round().astype("Int64"),
                "Status": filtered["risk_status"].map(RISK_STATUS_PILL_LABELS),
                "Payment status": filtered["status"].str.title(),
            })

        def _style_row(row: pd.Series) -> list[str]:
            color, bg = PILL_COLORS.get(row["Status"], ("#5c6472", "#f0f2f5"))
            styles = []
            for column in row.index:
                if column == "Risk score":
                    styles.append(f"color:{color}; font-weight:600;")
                elif column == "Status":
                    styles.append(
                        f"color:{color}; background-color:{bg}; border-radius:999px; "
                        "font-weight:600; text-align:center;"
                    )
                else:
                    styles.append("")
            return styles

        styled = displayed.style.apply(_style_row, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True, height=470)
    else:
        st.info(
            "Razorpay does not supply device history, IP comparison, velocity, or fraud labels, "
            "so real payments are not assigned a fabricated score."
        )
        displayed = filtered[[
            "payment_id", "created_at", "amount", "currency", "status", "method",
            "order_id", "email", "contact",
        ]]
        st.dataframe(displayed, use_container_width=True, hide_index=True, height=470)

    st.download_button(
        "Download filtered transactions", processing.csv_injection_safe(displayed).to_csv(index=False),
        "razorpay_transactions.csv", mime="text/csv", key="explorer_download_filtered",
    )
    if is_mock and not using_upload and len(filtered):
        jump_col, action_col = st.columns([3, 1], vertical_alignment="bottom")
        with jump_col:
            jump_to = st.selectbox(
                "Open a transaction in Transaction investigation",
                filtered["payment_id"].tolist(), key="explorer_jump_to",
            )
        with action_col:
            st.button(
                "Open →", type="primary", use_container_width=True, key="explorer_jump_button",
                on_click=open_demo_view, args=("Transaction investigation", jump_to),
            )
    elif using_upload and len(filtered):
        jump_col, action_col = st.columns([3, 1], vertical_alignment="bottom")
        with jump_col:
            jump_to = st.selectbox(
                "Open an uploaded transaction in Transaction investigation",
                filtered["payment_id"].tolist(), key="explorer_upload_jump_to",
            )
        with action_col:
            st.button(
                "Open →", type="primary", use_container_width=True, key="explorer_upload_jump_button",
                on_click=open_demo_view, args=("Transaction investigation", jump_to),
            )
