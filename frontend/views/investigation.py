"""Transaction investigation page."""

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
from frontend.transactions import active_transaction_dataset
from frontend.ui import open_demo_view, render_page_header


def _risk_indicator_cards(row: pd.Series) -> list[dict]:
    """Icon-card view of the same four real signals as the fraud-signals table."""
    velocity = int(row["velocity"])
    deviation = float(row["amount_deviation"])
    mismatch = bool(row["ip_billing_mismatch"])
    new_device = bool(row["new_device"])
    return [
        {
            "icon": "trending_up",
            "title": "Transaction velocity",
            "detail": f"{velocity} recent transactions",
            "severity": "high" if velocity >= 8 else "medium" if velocity >= 4 else "low",
        },
        {
            "icon": "location_on",
            "title": "IP/billing geography",
            "detail": "Mismatch" if mismatch else "Match",
            "severity": "high" if mismatch else "low",
        },
        {
            "icon": "devices",
            "title": "Device history",
            "detail": "New device" if new_device else "Known device",
            "severity": "high" if new_device else "low",
        },
        {
            "icon": "payments",
            "title": "Amount deviation",
            "detail": f"{deviation:+.0f}% vs. baseline",
            "severity": "high" if abs(deviation) >= 75 else "medium" if abs(deviation) >= 30 else "low",
        },
    ]


def _render_transaction_chat(row: pd.Series) -> None:
    payment_id = str(row["payment_id"])
    chats = st.session_state.setdefault("razorpay_transaction_chats", {})
    history = chats.setdefault(payment_id, [])
    with st.container(height=420, border=True):
        if not history:
            st.caption("Ask why this transaction was flagged, summarize its risk factors, or request next steps.")
        for message in history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

    question_col, send_col = st.columns([5, 1], vertical_alignment="bottom")
    with question_col:
        typed_question = st.text_input(
            "Ask about this transaction",
            key=f"investigation_question_{payment_id}",
            placeholder="Ask anything about this transaction…",
            label_visibility="collapsed",
        )
    with send_col:
        send_clicked = st.button(
            "Send question", key=f"investigation_send_{payment_id}", use_container_width=True
        )
    suggestions = (
        "Summarize risk factors",
        "Is this customer genuine?",
        "What should I do next?",
    )
    suggestion_columns = st.columns(3)
    selected_question = typed_question.strip() if send_clicked else ""
    for column, suggestion in zip(suggestion_columns, suggestions):
        with column:
            if st.button(
                suggestion,
                key=f"investigation_suggestion_{payment_id}_{suggestion}",
                use_container_width=True,
            ):
                selected_question = suggestion
    if send_clicked and not selected_question:
        st.warning("Enter a question before sending.")
        return
    if not selected_question:
        return

    prior = history[-8:]
    history.append({"role": "user", "content": selected_question})
    context = {
        "payment_id": payment_id, "transaction_id": payment_id,
        "timestamp": row["created_at"].isoformat(), "amount": float(row["amount"]),
        "currency": str(row["currency"]), "status": str(row["status"]),
        "method": str(row["method"]), "order_id": str(row["order_id"]),
        "email": str(row["email"]), "contact": str(row["contact"]),
        "international": bool(row["international"]),
        "velocity": None if pd.isna(row["velocity"]) else float(row["velocity"]),
        "ip_billing_mismatch": None if pd.isna(row["ip_billing_mismatch"]) else bool(row["ip_billing_mismatch"]),
        "new_device": None if pd.isna(row["new_device"]) else bool(row["new_device"]),
        "amount_deviation": None if pd.isna(row["amount_deviation"]) else float(row["amount_deviation"]),
        "risk_score": None if pd.isna(row["risk_score"]) else float(row["risk_score"]),
        "risk_status": None if pd.isna(row["risk_status"]) else str(row["risk_status"]),
        "actual": None if pd.isna(row["actual"]) else str(row["actual"]),
        "reasons": row.get("reasons") if isinstance(row.get("reasons"), list) else [],
        "review_threshold": float(
            (st.session_state.get("csv_tester_results") or {}).get("decision_threshold")
            or config.DEMO_REVIEW_THRESHOLD
        ),
    }
    try:
        response = processing.ask_preview_transaction_question(
            context, selected_question, prior, config.SCORING_API_URL
        )
        answer = response["answer"] if response["status"] == "generated" else response.get("error", "Unable to answer.")
    except processing.ScoringAPIError as exc:
        answer = str(exc)
    history.append({"role": "assistant", "content": answer})
    st.rerun()


def _step_investigation(options: list[str], delta: int) -> None:
    current = st.session_state.get("investigation_payment_id")
    if current in options:
        index = options.index(current)
        st.session_state["investigation_payment_id"] = options[max(0, min(len(options) - 1, index + delta))]


def render_transaction_investigation(transactions: pd.DataFrame, *, is_mock: bool) -> None:
    """Full signal detail, the AI evidence report, grounded chat, and case actions for one transaction."""
    st.markdown('<span class="investigation-reference-active"></span>', unsafe_allow_html=True)
    render_page_header(
        "Transaction investigation",
        "Review transaction details, analyze risk factors, and take appropriate action.",
    )
    transactions, using_upload = active_transaction_dataset(transactions)
    if transactions.empty:
        st.info("No transactions are loaded for the selected date range.")
        return
    options = transactions.sort_values(
        "risk_score", ascending=False, na_position="last"
    )["payment_id"].astype(str).tolist()
    if st.session_state.get("investigation_payment_id") not in options:
        st.session_state["investigation_payment_id"] = options[0]
    current_index = options.index(st.session_state["investigation_payment_id"])
    payment_id = st.session_state["investigation_payment_id"]
    row = transactions.loc[transactions["payment_id"].astype(str).eq(payment_id)].iloc[0]
    scored = not pd.isna(row["risk_score"])

    if scored:
        status_label = str(row["risk_status"])
        badge_class = "high" if status_label == "High risk" else "review" if status_label == "Review" else "safe"
        badge_html = f'<span class="alert-priority alert-priority-{badge_class}">{escape(status_label)}</span>'
    else:
        badge_html = ""
    amount_label = f"{escape(str(row['currency']))} {float(row['amount']):,.2f}"
    score_label = f"{float(row['risk_score']) * 100:.0f} / 100" if scored else "N/A"
    status_chip = escape(str(row["risk_status"] if scored else row["status"]).replace("_", " ").title())
    method_label = str(row["method"]).title()
    customer_label = str(row["email"]) or str(row["contact"]) or "Customer"
    detail_pairs = [
        ("Transaction ID", payment_id),
        ("Date & Time", f"{row['created_at']:%b %d, %Y, %I:%M %p}"),
        ("Payment Method", method_label),
        ("Order ID", str(row.get("order_id") or "Not available")),
        ("Customer", customer_label),
        ("Currency", str(row["currency"])),
        ("International", "Yes" if bool(row["international"]) else "No"),
        (
            "Location comparison",
            "Not available" if pd.isna(row["ip_billing_mismatch"])
            else "Mismatch" if bool(row["ip_billing_mismatch"]) else "Match",
        ),
        (
            "Device history",
            "Not available" if pd.isna(row["new_device"])
            else "New device" if bool(row["new_device"]) else "Known device",
        ),
        ("Recent velocity", "Not available" if pd.isna(row["velocity"]) else f"{float(row['velocity']):.1f}/hr"),
        (
            "Amount deviation",
            "Not available" if pd.isna(row["amount_deviation"])
            else f"{float(row['amount_deviation']):+.0f}% vs. baseline",
        ),
        ("Payment Status", str(row["status"]).replace("_", " ").title()),
        ("Transaction Status", status_chip),
        ("Risk Score", score_label),
    ]
    details_html = "".join(
        f'<div><span>{escape(label)}</span><strong>{escape(str(value))}</strong></div>'
        for label, value in detail_pairs
    )
    severity_badge = {"high": "High", "medium": "Medium", "low": "Low"}
    risk_cards = []
    if scored and not any(pd.isna(row[field]) for field in (
        "velocity", "ip_billing_mismatch", "new_device", "amount_deviation"
    )):
        risk_cards = [
            (card["icon"], card["title"], card["detail"], card["severity"])
            for card in _risk_indicator_cards(row)
        ]
    cards_html = "".join(
        f"""
        <div class="ti-risk-card ti-risk-{severity}">
          <span class="material-symbols-rounded">{icon}</span>
          <strong>{title}</strong>
          <p>{detail}</p>
          <em>{severity_badge[severity]}</em>
        </div>
        """
        for icon, title, detail, severity in risk_cards
    ) or '<p class="ti-empty-state">No model risk indicators are available for this transaction.</p>'
    related = transactions.loc[
        ~transactions["payment_id"].astype(str).eq(payment_id)
    ].sort_values(["risk_score", "created_at"], ascending=[False, False], na_position="last").head(4)
    related_rows = []
    for _, item in related.iterrows():
        related_score = "N/A" if pd.isna(item["risk_score"]) else f"{float(item['risk_score']) * 100:.0f}"
        related_status = str(item.get("risk_status") or item["status"]).replace("_", " ").title()
        related_pill = "review" if str(item.get("risk_status")) == "Review" else "flagged"
        related_rows.append(f"""
        <tr>
          <td>{escape(str(item['payment_id']))}</td>
          <td>{item['created_at']:%b %d, %I:%M %p}</td>
          <td>{escape(str(item['currency']))} {float(item['amount']):,.2f}</td>
          <td>{escape(str(item['method']).title())}</td>
          <td>{related_score}</td>
          <td><span class="ti-table-pill {related_pill}">{escape(related_status)}</span></td>
        </tr>
        """)
    related_html = "".join(related_rows)
    back_col, nav_spacer, previous_col, next_col = st.columns(
        [2.4, 4, 1.5, 1.5], vertical_alignment="center"
    )
    with back_col:
        st.button(
            "← Back to alerts", key="investigation_back", on_click=open_demo_view,
            args=("Overview",), use_container_width=True,
        )
    with previous_col:
        st.button(
            "Previous transaction", key="investigation_previous", disabled=current_index == 0,
            on_click=_step_investigation, args=(options, -1), use_container_width=True,
        )
    with next_col:
        st.button(
            "Next transaction", key="investigation_next", disabled=current_index == len(options) - 1,
            on_click=_step_investigation, args=(options, 1), use_container_width=True,
        )

    main_col, assistant_col = st.columns([1.42, 1], gap="large", vertical_alignment="top")
    with main_col:
        st.markdown(
            f"""
        <div class="ti-shell">
          <div class="ti-main-stack">
            <main>
              <section class="ti-hero">
                <div class="ti-icon"><span class="material-symbols-rounded">credit_card</span></div>
                <div>
                  <span>Transaction ID</span>
                  <h2>{escape(payment_id)}</h2>
                  <p>{row['created_at']:%b %d, %Y, %I:%M %p}</p>
                </div>
                {badge_html}
                <div class="ti-amount"><span>Amount</span><strong>{amount_label}</strong></div>
              </section>
              <section class="ti-card">
                <div class="ti-card-head"><h3>Transaction Details</h3></div>
                <div class="ti-detail-grid">{details_html}</div>
              </section>
              <section class="ti-card">
                <div class="ti-card-head"><h3>Risk Indicators</h3></div>
                <div class="ti-risk-grid">{cards_html}</div>
              </section>
              <section class="ti-card">
                <div class="ti-card-head"><h3>Related Transactions</h3></div>
                <table class="ti-related">
                  <thead><tr><th>Transaction ID</th><th>Date & Time</th><th>Amount</th><th>Payment method</th><th>Risk Score</th><th>Status</th></tr></thead>
                  <tbody>{related_html}</tbody>
                </table>
              </section>
            </main>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with assistant_col:
        with st.container(border=True):
            st.markdown('<span class="ti-interactive-ai-anchor"></span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="ti-ai-title"><span class="material-symbols-rounded">auto_awesome</span>'
                '<div><h3>Ask About This Transaction</h3>'
                '<p>Answers come from the backend using this transaction’s recorded risk evidence.</p>'
                '</div></div>',
                unsafe_allow_html=True,
            )
            _render_transaction_chat(row)
            if scored:
                score = float(row["risk_score"])
                if st.button(
                    "Generate full evidence report", type="primary",
                    key="investigation_generate_report", use_container_width=True,
                ):
                    transaction = {
                        "payment_id": payment_id, "velocity": float(row["velocity"]),
                        "ip_billing_mismatch": bool(row["ip_billing_mismatch"]),
                        "new_device": bool(row["new_device"]),
                        "amount_deviation": float(row["amount_deviation"]),
                        "risk_score": score,
                    }
                    try:
                        with st.spinner("Turning verified signals into a reviewer-ready explanation…"):
                            report = processing.generate_demo_transaction_report(
                                transaction, config.SCORING_API_URL, threshold=config.DEMO_BLOCKING_THRESHOLD
                            )
                        st.session_state["demo_evidence_report"] = {
                            "payment_id": payment_id, "report": report
                        }
                    except processing.ScoringAPIError as exc:
                        st.error(str(exc))
                saved = st.session_state.get("demo_evidence_report")
                if saved and saved["payment_id"] == payment_id:
                    report = saved["report"]
                    if report.get("summary"):
                        st.info(report["summary"])
                    elif report.get("error"):
                        st.warning(report["error"])

        with st.container(border=True):
            st.markdown('<span class="ti-interactive-notes-anchor"></span>', unsafe_allow_html=True)
            case, notes = fetch_case(payment_id)
            render_investigation_notes_panel(payment_id, notes)
            render_case_status_bar(row, case)
