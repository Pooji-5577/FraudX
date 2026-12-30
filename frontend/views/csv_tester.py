"""CSV batch tester shown on the Transaction explorer page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import config, processing


CSV_TESTER_REQUIRED_COLUMNS = ["TransactionID", "TransactionDT", "TransactionAmt", "card1"]


def render_csv_batch_tester() -> None:
    """Score an analyst-supplied CSV with the real trained model, independent of the demo data above."""
    # Kaggle IEEE-CIS format. Only these four are required; every additional IEEE-CIS
    # column (card2-6, addr1, P_emaildomain, C1-C14, D1-D15, M1-M9, V*, id_*, DeviceInfo...)
    # improves accuracy when present.
    template = pd.DataFrame([{
        "TransactionID": 3_000_001,
        "TransactionDT": 15_811_131,
        "TransactionAmt": 49.99,
        "ProductCD": "W",
        "card1": 13926,
        "card2": 327.0,
        "card4": "visa",
        "card6": "debit",
        "addr1": 315.0,
        "P_emaildomain": "gmail.com",
    }])
    with st.container(border=True):
        st.markdown('<span class="csv-tester-anchor"></span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="csv-tester-title"><span class="material-symbols-rounded">upload_file</span>'
            'Run the fraud model on a CSV</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="csv-tester-caption">Attach your transaction data, then run the trained '
            'model to identify suspicious transactions and review their fraud scores.</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Attach transactions CSV", type=["csv"], key="csv_tester_upload"
        )
        run_clicked = st.button(
            "Run model", type="primary", key="csv_tester_score_button", use_container_width=True
        )
        st.download_button(
            "Download CSV template", template.to_csv(index=False), "fraud_test_template.csv",
            mime="text/csv", key="csv_tester_template", use_container_width=True,
        )
        st.caption(
            "Uses the IEEE-CIS Fraud Detection (Kaggle) format. Required columns: "
            + ", ".join(CSV_TESTER_REQUIRED_COLUMNS)
            + ". Any other IEEE-CIS columns present (card2-6, addr1, email domains, C/D/M/V, id_*, "
            "DeviceInfo) are used automatically; missing ones are treated as unknown."
        )
        if uploaded is None:
            if run_clicked:
                st.info("Attach a CSV file before running the model.")
            return
        try:
            uploaded_df = pd.read_csv(uploaded)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read this file as CSV: {exc}")
            return
        if uploaded_df.empty:
            st.info("The uploaded CSV has no rows to score.")
            return
        try:
            normalized_upload = processing.normalize_uploaded_transactions(uploaded_df)
        except (TypeError, ValueError) as exc:
            st.error(f"Could not detect usable transaction values: {exc}")
            return
        uploaded_transactions = normalized_upload["transactions"]
        mapped = normalized_upload["mapped"]
        inferred = normalized_upload["inferred"]
        ignored = normalized_upload["ignored"]
        st.success(
            f"Detected {len(mapped)} model field(s) from {len(uploaded_df.columns)} CSV column(s). "
            f"{len(uploaded_transactions):,} row(s) ready to score."
        )
        if mapped:
            st.caption(
                "Detected columns: "
                + ", ".join(f"{source} → {target}" for source, target in mapped.items())
            )
        if inferred:
            st.warning(
                "Missing model fields were inferred: " + ", ".join(inferred)
                + ". Scores use the available evidence and may have lower confidence."
            )
        if ignored:
            st.caption("Additional CSV columns retained by the source but not used by this model: " + ", ".join(ignored))
        if run_clicked:
            try:
                with st.spinner(
                    f"Scoring and saving {len(uploaded_transactions):,} transaction(s) with the trained model…"
                ):
                    saved_dataset = processing.score_and_save_uploaded_dataset(
                        uploaded_transactions, uploaded.name, config.SCORING_API_URL
                    )
                st.session_state["csv_tester_results"] = {
                    "file_id": uploaded.file_id,
                    **saved_dataset,
                }
                st.session_state["csv_tester_active"] = True
                for key in (
                    "explorer_filter_search", "explorer_filter_status", "explorer_filter_method",
                    "explorer_filter_currency", "explorer_filter_risk_status", "explorer_filter_international",
                    "explorer_geography_filter", "explorer_device_filter", "explorer_amount_min",
                    "explorer_amount_max", "explorer_risk_min", "explorer_risk_max",
                ):
                    st.session_state.pop(key, None)
                st.rerun()
            except (processing.ScoringAPIError, ValueError) as exc:
                st.error(str(exc))
                st.session_state.pop("csv_tester_results", None)
                st.session_state.pop("csv_tester_active", None)

        cached = st.session_state.get("csv_tester_results")
        if cached and cached["file_id"] == uploaded.file_id:
            scored = cached["scored"]
            if cached.get("storage_status") == "unavailable":
                st.warning(
                    f"Scored {cached['row_count']:,} rows with the trained model. "
                    f"Database save is pending: {cached.get('storage_error')}"
                )
            else:
                st.success(
                    f"Scored and saved {cached['row_count']:,} rows. Dataset ID: {cached['dataset_id']}"
                )
            flagged = int(scored["flagged"].sum())
            flag_rate = flagged / len(scored) if len(scored) else 0.0
            r1, r2, r3 = st.columns(3)
            r1.metric("Transactions scored", f"{len(scored):,}")
            r2.metric("Flagged by the model", f"{flagged:,}")
            r3.metric("Flag rate", f"{flag_rate:.1%}")

            def result_series(column: str, default: object = None) -> pd.Series:
                if column in scored.columns:
                    return scored[column]
                return pd.Series([default] * len(scored), index=scored.index)

            currency = result_series("currency", "USD").fillna("USD").astype(str).str.upper()
            amount = pd.to_numeric(result_series("amount"), errors="coerce")
            velocity = pd.to_numeric(result_series("velocity"), errors="coerce")
            if velocity.isna().all():
                velocity = pd.to_numeric(result_series("card_txn_count_1h"), errors="coerce")
            ip_billing = result_series("ip_billing")
            computed_ip_billing = result_series("geo_mismatch").map(
                {1.0: "Mismatch", 0.0: "Match", True: "Mismatch", False: "Match"}
            )
            ip_billing = ip_billing.where(ip_billing.notna(), computed_ip_billing).fillna("—")
            device = result_series("device")
            computed_device = result_series("is_new_device").map(
                {1.0: "New", 0.0: "Known", True: "New", False: "Known"}
            )
            device = device.where(device.notna(), computed_device).fillna("—")
            amount_deviation = pd.to_numeric(
                result_series("amount_deviation"), errors="coerce"
            )
            if amount_deviation.isna().all():
                amount_deviation = pd.to_numeric(
                    result_series("user_amount_zscore"), errors="coerce"
                )
            hour = pd.to_numeric(result_series("hour"), errors="coerce")
            if hour.isna().all():
                hour = pd.to_datetime(result_series("timestamp"), utc=True, errors="coerce").dt.hour
            timestamp = pd.to_datetime(
                result_series("timestamp"), utc=True, errors="coerce"
            ).dt.strftime("%d %b %Y, %H:%M")
            status = result_series("status").where(
                result_series("status").notna(),
                scored["flagged"].map({True: "Flagged", False: "Not flagged"}),
            )
            actual = result_series("actual").fillna("—")
            display = pd.DataFrame({
                "Txn": scored["transaction_id"],
                "Timestamp": timestamp,
                "Amount (₹)": [
                    f"{'₹' if code == 'INR' else code + ' '}{value:,.2f}"
                    if pd.notna(value) else "—"
                    for code, value in zip(currency, amount, strict=True)
                ],
                "Velocity": velocity.round(2),
                "IP/billing": ip_billing,
                "Device": device,
                "Amt. dev.": amount_deviation.round(2),
                "Hour": hour.round().astype("Int64"),
                "Score": scored["score"].astype(float),
                "Status": status,
                "Actual": actual,
                "Reasons": scored["reasons"].map(
                    lambda items: "; ".join(items) if isinstance(items, list) else str(items)
                ),
            })
            st.caption(
                "Velocity, IP/billing, device, amount deviation, hour, score, and status come from the "
                "backend scoring response. Actual is shown only when the uploaded CSV includes a label."
            )
            st.dataframe(
                display, use_container_width=True, hide_index=True,
                column_config={
                    "Velocity": st.column_config.NumberColumn("Velocity", format="%.2f"),
                    "Amt. dev.": st.column_config.NumberColumn("Amt. dev.", format="%.2f"),
                    "Hour": st.column_config.NumberColumn("Hour", format="%02d"),
                    "Score": st.column_config.ProgressColumn(
                        "Score", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                },
            )
            st.download_button(
                "Download scored results", processing.csv_injection_safe(display).to_csv(index=False),
                "scored_transactions.csv", mime="text/csv", key="csv_tester_download",
            )
