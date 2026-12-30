"""Real and simulated payment-action panels and the demo guide; no page currently renders them."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import config, processing, razorpay_oauth
from frontend.mock_enforcement import apply_mock_action, initial_mock_scenarios
from frontend.ui import open_demo_view


def render_enforcement_panel(connection: dict) -> None:
    """Render explicit human actions for webhook-created review records."""
    from backend.src.razorpay_enforcement import (
        EnforcementError,
        EnforcementService,
        RazorpayGateway,
    )
    from backend.src.review_store import SupabaseStoreError, review_store_from_environment

    st.markdown("### Human-approved Test Mode enforcement")
    if config.RAZORPAY_MODE != "test":
        st.error("Enforcement is disabled: FraudLens is restricted to Razorpay Test Mode.")
        return
    try:
        store = review_store_from_environment(config.RAZORPAY_ENFORCEMENT_DB)
        actionable = [
            review
            for review in store.list_reviews()
            if review["review_status"] in {"pending_review", "already_captured"}
        ]
    except SupabaseStoreError as exc:
        st.error(f"Review storage is unavailable: {exc}")
        return
    if not actionable:
        st.caption("No webhook-authorized payments are waiting for a human decision.")
        return
    if connection.get("mode") != "test":
        st.error(
            "Enforcement is disabled for this unmarked or legacy OAuth session. Reconnect using "
            "the Test Mode OAuth flow."
        )
        return

    selected_id = st.selectbox(
        "Payment awaiting review",
        [review["payment_id"] for review in actionable],
        key="enforcement_payment_id",
    )
    review = next(item for item in actionable if item["payment_id"] == selected_id)
    st.write(
        f"**{selected_id}** · {review['currency']} {razorpay_oauth.amount_from_subunits(review['amount'], review['currency']):,.2f} "
        f"· Razorpay status: `{review['payment_status']}`"
    )
    if review.get("risk_score") is None:
        st.info(
            "No FraudLens score or SHAP evidence is available for this real payment because Razorpay "
            "does not supply the device, IP-geography, velocity, and history inputs required by the model."
        )
    else:
        st.metric("FraudLens score", f"{float(review['risk_score']):.3f}")
        if review.get("evidence"):
            st.json(review["evidence"])

    reviewer = st.text_input(
        "Reviewer identity",
        placeholder="Name or work email",
        key=f"reviewer_identity_{selected_id}",
    )
    try:
        service = EnforcementService(
            store,
            RazorpayGateway(connection["access_token"]),
            mode=config.RAZORPAY_MODE,
        )
        if review["review_status"] == "pending_review":
            approve_column, fraud_column = st.columns(2)
            with approve_column:
                approve = st.button("Approve & capture", type="primary", use_container_width=True)
            with fraud_column:
                confirm_fraud = st.button(
                    "Confirm fraud & release authorization", use_container_width=True
                )
            if approve:
                service.approve_and_capture(selected_id, actor=reviewer)
                st.success("Payment captured in Razorpay Test Mode; fulfillment approved.")
            if confirm_fraud:
                service.confirm_fraud(selected_id, actor=reviewer)
                st.success(
                    "Capture withheld and fulfillment stopped. Razorpay will auto-refund the uncaptured "
                    "authorization after the configured timeout."
                )
        else:
            st.warning("Already captured—this payment could not be held for review.")
            if st.button("Refund & stop fulfillment", type="primary", use_container_width=True):
                service.refund_and_stop(selected_id, actor=reviewer)
                st.success("Full refund requested in Razorpay Test Mode; fulfillment stopped.")
    except EnforcementError as exc:
        st.error(str(exc))

    audit = store.list_audit_entries(selected_id)
    if audit:
        st.markdown("#### Enforcement audit log")
        st.dataframe(pd.DataFrame(audit), use_container_width=True, hide_index=True)


def render_mock_enforcement_panel() -> None:
    """Render a session-only walkthrough that cannot reach Razorpay."""
    st.markdown(
        """
        <div class="mock-enforcement-shell">
          <div class="mock-enforcement-kicker">SIMULATED ENFORCEMENT WALKTHROUGH</div>
          <h2>Payment review</h2>
          <p>A payment the bank authorized but has not yet been captured. Review it before it settles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sim-banner">Simulation only — no Razorpay API call or real money movement</div>',
        unsafe_allow_html=True,
    )
    scenarios = st.session_state.setdefault(
        "mock_enforcement_scenarios", initial_mock_scenarios()
    )
    audit_log = st.session_state.setdefault("mock_enforcement_audit", [])
    scenario_id = st.radio(
        "Demo enforcement scenario",
        ["authorized", "captured"],
        format_func=lambda value: scenarios[value]["scenario"],
        horizontal=True,
        key="mock_enforcement_scenario_id",
    )
    scenario = scenarios[scenario_id]
    amount = razorpay_oauth.amount_from_subunits(scenario["amount"], scenario["currency"])
    symbol = {"INR": "₹", "USD": "$"}.get(scenario["currency"], scenario["currency"] + " ")
    st.markdown(
        f"""
        <div class="payment-card">
          <div class="payment-card-head">
            <div><div class="payment-id">{scenario['payment_id']}</div>
              <span class="status-badge">{scenario['status']}</span></div>
            <div><div class="payment-amount">{symbol}{amount:,.2f}</div>
              <div class="payment-subline">{scenario['method']} · {scenario['amount']} subunits</div></div>
          </div>
          <div class="payment-fields">
            <div><small>Fulfillment</small><strong>{scenario['fulfillment_status']}</strong></div>
            <div><small>Billing country</small><strong>{scenario['billing_country']}</strong></div>
            <div><small>Customer</small><strong>{scenario['billing_name']}</strong></div>
            <div><small>Email</small><strong>{scenario['billing_email']}</strong></div>
            <div><small>Contact</small><strong>{scenario['billing_contact']}</strong></div>
            <div><small>Order ID</small><strong class="payment-id">{scenario['order_id']}</strong></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Real Razorpay payment data does not include enough device history, IP geography, velocity, "
        "and customer history for a genuine FraudLens model score. This payment and decision are "
        "simulated for demonstration; no score has been fabricated."
    )

    if scenario_id == "authorized":
        approve_column, fraud_column = st.columns(2)
        with approve_column:
            approve = st.button(
                "Approve & capture",
                key="mock_approve_capture",
                type="primary",
                use_container_width=True,
                disabled=scenario["status"] != "Authorized — awaiting review",
            )
        with fraud_column:
            confirm_fraud = st.button(
                "Confirm fraud & release authorization",
                key="mock_confirm_fraud",
                use_container_width=True,
                disabled=scenario["status"] != "Authorized — awaiting review",
            )
        if approve:
            scenario = apply_mock_action(
                scenarios, audit_log, scenario_id="authorized", action="approve"
            )
            st.success("Simulation updated to Captured. No capture request was sent.")
        if confirm_fraud:
            scenario = apply_mock_action(
                scenarios, audit_log, scenario_id="authorized", action="confirm_fraud"
            )
            st.success("Capture withheld and simulated fulfillment stopped.")
    else:
        refund = st.button(
            "Refund & stop fulfillment",
            key="mock_refund_stop",
            type="primary",
            use_container_width=True,
            disabled=scenario["status"] != "Captured before review",
        )
        if refund:
            scenario = apply_mock_action(
                scenarios, audit_log, scenario_id="captured", action="refund"
            )
            st.success("Simulation updated to Refunded. No refund request was sent.")

    if scenario["status"] == "Capture withheld":
        st.warning(
            "In the real manual-capture flow, the uncaptured authorization would wait for Razorpay's "
            "automatic refund after the merchant's configured timeout. This simulation does not execute it."
        )
    st.markdown("### Audit log")
    if audit_log:
        st.dataframe(pd.DataFrame(audit_log), use_container_width=True, hide_index=True)
    else:
        st.caption("No actions taken yet in this session.")


def render_mock_demo_guide(transactions: pd.DataFrame) -> None:
    """Show a deterministic, end-to-end tour of every mock-only demo case."""
    if transactions.empty:
        st.info("The mock demo has no transactions for the selected date range.")
        return
    catalog = processing.demo_case_catalog(transactions, threshold=config.DEMO_BLOCKING_THRESHOLD)
    high_risk = transactions.loc[
        transactions["risk_score"].ge(config.DEMO_BLOCKING_THRESHOLD)
    ].sort_values("risk_score", ascending=False)
    report_payment_id = str(high_risk.iloc[0]["payment_id"]) if not high_risk.empty else None

    st.markdown(
        """
        <div class="demo-tour">
          <div class="demo-tour-kicker">COMPLETE MOCK DEMO</div>
          <h2>Demo every case in one session</h2>
          <p>These synthetic rows deliberately include the normal risk bands, both error types,
          a reviewer-ready evidence report, grounded AI chat, and the three human enforcement outcomes.
          Use the shortcuts below to walk a judge through the whole product without touching Razorpay.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Risk cases in this dataset")
    st.caption(
        "Counts and examples are derived from the same 80 synthetic rows shown in Transactions. "
        "The labels below are synthetic evaluation labels, not findings about a real customer."
    )
    metric_columns = st.columns(len(catalog))
    for column, row in zip(metric_columns, catalog.to_dict("records")):
        with column:
            column.metric(row["Case"], f"{int(row['Rows']):,}")
    st.dataframe(
        catalog,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rows": st.column_config.NumberColumn("Rows", format="%d"),
            "Example score": st.column_config.ProgressColumn(
                "Example score", min_value=0.0, max_value=1.0, format="%.3f"
            ),
        },
    )

    st.markdown(
        '<div class="demo-boundary"><strong>Demo boundary:</strong> this workspace opens directly '
        'in synthetic demo mode. Real payments are intentionally not scored because the Payments API '
        'does not include the device, IP-geography, velocity, and history signals this trained model '
        'needs.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Shortcuts for the live walkthrough")
    shortcut_columns = st.columns(3)
    with shortcut_columns[0]:
        st.button(
            "Investigate top alert",
            key="demo_open_investigation",
            type="primary",
            use_container_width=True,
            disabled=report_payment_id is None,
            on_click=open_demo_view,
            args=("Transaction investigation", report_payment_id),
        )
    with shortcut_columns[1]:
        st.button(
            "Explore all transactions",
            key="demo_open_explorer",
            use_container_width=True,
            on_click=open_demo_view,
            args=("Transaction explorer",),
        )
    with shortcut_columns[2]:
        st.button(
            "Open case management",
            key="demo_open_cases",
            use_container_width=True,
            on_click=open_demo_view,
            args=("Case management",),
        )
    st.caption(
        "The action panel below this tour covers Authorized → Approve & capture, Authorized → Confirm "
        "fraud & release authorization, and Captured → Refund & stop fulfillment. Every action is "
        "session-only in the demo session and is recorded in the visible audit log."
    )
