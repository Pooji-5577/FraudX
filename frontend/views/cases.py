"""Case management page."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from frontend import config, processing
from frontend.case_panels import (
    fetch_case,
    render_case_status_bar,
    render_investigation_notes_panel,
)
from frontend.ui import RISK_STATUS_PILL_LABELS, render_page_header


def render_case_management(transactions: pd.DataFrame) -> None:
    """Analyst case-management workbench, backed by the real case-store API.

    Cases live in fraud_cases/fraud_case_notes (backend/src/case_store.py) keyed
    only by transaction_id, status, risk_score, and timestamps — there is no
    customer/amount/priority field there. Those columns are enriched here by
    joining against whichever transactions are currently loaded (mock demo data
    or a connected Razorpay Test Mode account), the same dataset Transaction
    explorer/investigation use, so a case looks up its own transaction's details
    rather than duplicating them.
    """
    st.markdown('<span class="case-management-route-label">Case management</span>', unsafe_allow_html=True)
    render_page_header(
        "Case Management",
        "View, investigate, and resolve fraud cases. Track status, assign ownership, and take action.",
    )
    try:
        cases = processing.list_fraud_cases(config.SCORING_API_URL)
    except processing.ScoringAPIError as exc:
        st.warning(f"Case storage unavailable: {exc}")
        return
    if not cases:
        st.info(
            "No cases have been opened yet. Marking a transaction under investigation, "
            "confirmed fraud, or a false positive from Transaction investigation opens one here."
        )
        return

    cases_df = pd.DataFrame(cases)
    cases_df["created_at"] = pd.to_datetime(cases_df["created_at"], errors="coerce", utc=True)
    cases_df["updated_at"] = pd.to_datetime(cases_df["updated_at"], errors="coerce", utc=True)

    txn_lookup = (
        transactions.set_index("payment_id") if not transactions.empty else pd.DataFrame()
    )

    def _priority(txn_id: str, fallback_score: float | None) -> str:
        if txn_id in txn_lookup.index:
            return RISK_STATUS_PILL_LABELS.get(txn_lookup.loc[txn_id, "risk_status"], "—")
        if fallback_score is None or pd.isna(fallback_score):
            return "—"
        if fallback_score >= config.DEMO_BLOCKING_THRESHOLD:
            return "Flagged"
        if fallback_score >= config.DEMO_REVIEW_THRESHOLD:
            return "Review"
        return "Legit"

    cases_df["priority"] = [
        _priority(txn_id, score)
        for txn_id, score in zip(cases_df["transaction_id"], cases_df["risk_score"])
    ]
    cases_df["customer"] = cases_df["transaction_id"].map(
        lambda txn_id: (
            (str(txn_lookup.loc[txn_id, "email"]) or str(txn_lookup.loc[txn_id, "contact"]))
            if txn_id in txn_lookup.index else "—"
        )
    )
    cases_df["amount_label"] = cases_df["transaction_id"].map(
        lambda txn_id: (
            f"{txn_lookup.loc[txn_id, 'currency']} {txn_lookup.loc[txn_id, 'amount']:,.2f}"
            if txn_id in txn_lookup.index else "—"
        )
    )

    total = len(cases_df)
    open_count = int((cases_df["status"] == "open").sum())
    resolved_mask = cases_df["status"].isin(["confirmed_fraud", "false_positive"])
    resolved_count = int(resolved_mask.sum())
    resolved_deltas = (
        cases_df.loc[resolved_mask, "updated_at"] - cases_df.loc[resolved_mask, "created_at"]
    ).dropna()
    if not resolved_deltas.empty:
        avg_seconds = resolved_deltas.dt.total_seconds().mean()
        hours, minutes = divmod(int(avg_seconds // 60), 60)
        avg_label = f"{hours}h {minutes}m" if hours else f"{minutes}m"
    else:
        avg_label = "—"

    st.markdown(
        '<div class="cm-metrics">'
        f'<div class="cm-metric"><span class="cm-metric-icon blue">folder</span>'
        f'<div><small>Total cases</small><strong>{total:,}</strong></div></div>'
        f'<div class="cm-metric"><span class="cm-metric-icon red">warning</span>'
        f'<div><small>Open cases</small><strong>{open_count:,}</strong></div></div>'
        f'<div class="cm-metric"><span class="cm-metric-icon green">check_circle</span>'
        f'<div><small>Resolved cases</small><strong>{resolved_count:,}</strong></div></div>'
        f'<div class="cm-metric"><span class="cm-metric-icon purple">schedule</span>'
        f'<div><small>Avg. resolution time</small><strong>{avg_label}</strong></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    filter_cols = st.columns(4)
    with filter_cols[0]:
        status_filter = st.multiselect(
            "Status", list(config.CASE_STATUS_LABELS.values()), key="cm_filter_status",
        )
    with filter_cols[1]:
        priority_filter = st.multiselect(
            "Priority", ["Flagged", "Review", "Legit"], key="cm_filter_priority",
        )
    with filter_cols[2]:
        assignee_options = sorted(v for v in cases_df["updated_by"].dropna().unique() if v)
        assignee_filter = st.multiselect("Assigned to", assignee_options, key="cm_filter_assignee")
    with filter_cols[3]:
        search = st.text_input(
            "Search", placeholder="Transaction ID, customer…", key="cm_filter_search",
        )

    filtered = cases_df.reset_index(drop=True)
    if status_filter:
        keys = {key for key, label in config.CASE_STATUS_LABELS.items() if label in status_filter}
        filtered = filtered[filtered["status"].isin(keys)]
    if priority_filter:
        filtered = filtered[filtered["priority"].isin(priority_filter)]
    if assignee_filter:
        filtered = filtered[filtered["updated_by"].isin(assignee_filter)]
    if search:
        needle = search.strip().lower()
        filtered = filtered[
            filtered["transaction_id"].str.lower().str.contains(needle, na=False)
            | filtered["customer"].str.lower().str.contains(needle, na=False)
        ]
    filtered = filtered.reset_index(drop=True)

    list_col, detail_col = st.columns([2.1, 1.15], gap="large")
    with list_col:
        st.markdown(f"#### Cases ({len(filtered)})")
        if filtered.empty:
            st.info("No cases match these filters.")
        else:
            display = pd.DataFrame({
                "Transaction ID": filtered["transaction_id"],
                "Customer": filtered["customer"],
                "Amount": filtered["amount_label"],
                "Risk score": filtered["risk_score"],
                "Priority": filtered["priority"],
                "Status": filtered["status"].map(config.CASE_STATUS_LABELS),
                "Assigned to": filtered["updated_by"].fillna("Unassigned"),
                "Updated": filtered["updated_at"],
            })
            event = st.dataframe(
                display,
                hide_index=True,
                use_container_width=True,
                on_select="rerun",
                selection_mode="single-row",
                key="cm_case_table",
                column_config={
                    "Risk score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                    "Updated": st.column_config.DatetimeColumn(format="D MMM, h:mm a"),
                },
            )
            selected_rows = event.selection.rows if event and event.selection else []
            if selected_rows:
                st.session_state["cm_selected_case"] = filtered.iloc[selected_rows[0]]["transaction_id"]
            elif "cm_selected_case" not in st.session_state:
                st.session_state["cm_selected_case"] = filtered.iloc[0]["transaction_id"]

    with detail_col:
        selected_id = st.session_state.get("cm_selected_case")
        if not selected_id or selected_id not in filtered["transaction_id"].values:
            st.info("Select a case from the list to inspect it.")
        else:
            case_row = cases_df.loc[cases_df["transaction_id"] == selected_id].iloc[0]
            case, notes = fetch_case(selected_id)
            with st.container(border=True):
                st.markdown(f"##### {escape(selected_id)}")
                st.caption(
                    f"Priority: {case_row['priority']} · "
                    f"{config.CASE_STATUS_LABELS.get(case_row['status'], case_row['status'])}"
                )
                if selected_id in txn_lookup.index:
                    txn_row = txn_lookup.loc[selected_id]
                    st.markdown(
                        f"**Amount:** {txn_row['currency']} {txn_row['amount']:,.2f}  \n"
                        f"**Customer:** {escape(str(txn_row.get('email') or txn_row.get('contact') or '—'))}  \n"
                        f"**Method:** {escape(str(txn_row.get('method', '—')))}"
                    )
                fallback_row = pd.Series({
                    "payment_id": selected_id,
                    "risk_score": case_row.get("risk_score", float("nan")),
                })
                render_case_status_bar(fallback_row, case)
                render_investigation_notes_panel(selected_id, notes)
