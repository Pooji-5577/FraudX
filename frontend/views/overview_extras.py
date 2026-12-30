"""Overview sections that no page currently renders."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from frontend import config, processing
from frontend.ui import open_demo_view


def _signal_reasons(row: pd.Series) -> list[str]:
    """Human-readable reason chips derived from a mock row's own risk signals."""
    reasons = []
    velocity = row.get("velocity")
    if velocity is not None and not pd.isna(velocity) and int(velocity) >= 8:
        reasons.append(f"{int(velocity)} recent transactions")
    if row.get("ip_billing_mismatch"):
        reasons.append("IP/billing mismatch")
    if row.get("new_device"):
        reasons.append("New device")
    deviation = row.get("amount_deviation")
    if deviation is not None and not pd.isna(deviation) and abs(float(deviation)) >= 50:
        reasons.append(f"Amount {float(deviation):+.0f}% vs. baseline")
    return reasons or ["Elevated composite risk score"]


def _render_overview_steps(transactions: pd.DataFrame) -> None:
    """The Input → Detect → Results → Action pipeline, backed by the loaded window's real counts."""
    total = len(transactions)
    flagged = int(transactions["risk_status"].eq("High risk").sum())
    st.markdown(
        f"""
        <div class="workflow workflow-four">
          <div class="workflow-step">
            <div class="workflow-number">STEP 1</div>
            <div class="workflow-title">Input data</div>
            <p>{total:,} transactions loaded for the selected window.</p>
          </div>
          <div class="workflow-step">
            <div class="workflow-number">STEP 2</div>
            <div class="workflow-title">Detect spikes</div>
            <p>FraudLens scores every transaction with statistical and ML signals.</p>
          </div>
          <div class="workflow-step">
            <div class="workflow-number">STEP 3</div>
            <div class="workflow-title">View results</div>
            <p>Fraud trend, spike alerts, and the high-risk queue, below.</p>
          </div>
          <div class="workflow-step">
            <div class="workflow-number">STEP 4</div>
            <div class="workflow-title">Take action</div>
            <p>{flagged:,} transactions flagged high risk—investigate or decide now.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _overview_status_badge(score: float) -> tuple[str, str]:
    if score >= config.DEMO_BLOCKING_THRESHOLD:
        return "Flagged", "flagged"
    if score >= config.DEMO_REVIEW_THRESHOLD:
        return "Review", "review"
    return "Clear", "clear"


def _render_overview_trend_chart(transactions: pd.DataFrame) -> None:
    st.markdown("#### Transaction trend")
    daily = transactions.assign(day=transactions["created_at"].dt.floor("D"))
    trend = daily.groupby("day").agg(
        **{
            "Total transactions": ("payment_id", "count"),
            "Flagged high risk": ("risk_status", lambda status: status.eq("High risk").sum()),
        }
    )
    st.line_chart(trend, height=280)
    st.caption("Daily transaction volume vs. transactions flagged high risk in the loaded window.")


def _render_overview_high_risk_panel(alerts: pd.DataFrame) -> None:
    st.markdown("#### High-risk transactions")
    if alerts.empty:
        st.success("No transactions are at or above the review threshold in this window.")
        return
    reviewer = st.text_input(
        "Reviewer identity",
        placeholder="Name or work email",
        key="overview_reviewer_identity",
    )
    for _, row in alerts.head(5).iterrows():
        payment_id = str(row["payment_id"])
        score = float(row["risk_score"])
        is_high = score >= config.DEMO_BLOCKING_THRESHOLD
        status_label = "Flagged" if is_high else "Review"
        status_class = "high" if is_high else "review"
        created_at = pd.Timestamp(row["created_at"])
        with st.container(border=True):
            st.markdown(
                f'<span class="alert-card-anchor alert-card-{status_class}"></span>'
                f"""
                <div class="alert-card-header">
                  <span class="alert-priority alert-priority-{status_class}">{status_label}</span>
                  <span class="alert-risk-score"><strong>{score:.0%}</strong> risk score</span>
                </div>
                <div class="alert-payment-line">
                  <strong>{escape(str(row['currency']))} {float(row['amount']):,.2f}</strong>
                  <span>{escape(payment_id)}</span>
                </div>
                <div class="alert-payment-meta">{created_at:%d %b %Y, %H:%M UTC}</div>
                """,
                unsafe_allow_html=True,
            )
            legit_col, fraud_col, investigate_col = st.columns(3)
            with legit_col:
                mark_legit = st.button(
                    "Mark legitimate", key=f"overview_legit_{payment_id}", use_container_width=True
                )
            with fraud_col:
                mark_fraud = st.button(
                    "Confirm fraud", key=f"overview_fraud_{payment_id}", use_container_width=True
                )
            with investigate_col:
                st.button(
                    "Investigate →", key=f"overview_investigate_{payment_id}",
                    type="primary", use_container_width=True, on_click=open_demo_view,
                    args=("Transaction investigation", payment_id),
                )
            if mark_legit or mark_fraud:
                try:
                    processing.set_fraud_case_status(
                        payment_id,
                        "false_positive" if mark_legit else "confirmed_fraud",
                        config.SCORING_API_URL,
                        actor=reviewer,
                        risk_score=score,
                    )
                    st.success("Case updated.")
                    st.rerun()
                except processing.ScoringAPIError as exc:
                    st.error(str(exc))
    if len(alerts) > 5:
        st.caption(f"Showing the top 5 of {len(alerts):,} flagged transactions—see all below.")


def _render_overview_spike_banner(transactions: pd.DataFrame) -> None:
    daily_flagged = (
        transactions.assign(day=transactions["created_at"].dt.floor("D"))
        .groupby("day")["risk_status"].apply(lambda status: status.eq("High risk").sum())
        .sort_index()
    )
    if len(daily_flagged) < 2:
        return
    latest_day, latest = daily_flagged.index[-1], daily_flagged.iloc[-1]
    baseline = daily_flagged.iloc[:-1].mean()
    if baseline <= 0 or latest <= baseline * 1.5:
        return
    increase = (latest / baseline - 1) * 100
    st.markdown(
        f"""
        <div class="spike-banner">
          <div><strong>Fraud spike detected!</strong><br>
          Transactions flagged high risk on {latest_day:%d %b %Y} are {increase:.0f}% above the
          window's daily average—see the high-risk queue above.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_alert_queue(alerts: pd.DataFrame) -> None:
    """The full, filterable list of every transaction at or above the review threshold."""
    high_priority = alerts["risk_score"].ge(config.DEMO_BLOCKING_THRESHOLD)
    high_count = int(high_priority.sum())
    review_count = len(alerts) - high_count
    st.markdown(
        f"""
        <div class="alert-queue-guide">
          <div>
            <strong>How to use this queue</strong>
            <span>Risk score ranks review urgency—it is not proof of fraud.</span>
          </div>
          <div class="alert-guide-bands">
            <span class="alert-band alert-band-high">High priority · {config.DEMO_BLOCKING_THRESHOLD:.0%}–100%</span>
            <span class="alert-band alert-band-review">Needs review · {config.DEMO_REVIEW_THRESHOLD:.0%}–{config.DEMO_BLOCKING_THRESHOLD - .01:.0%}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2, a3 = st.columns(3)
    a1.metric("Needs analyst review", f"{len(alerts):,}", help=f"Risk score at or above {config.DEMO_REVIEW_THRESHOLD:.0%}")
    a2.metric("High priority", f"{high_count:,}", help=f"Risk score at or above {config.DEMO_BLOCKING_THRESHOLD:.0%}")
    a3.metric("Review band", f"{review_count:,}", help=f"Risk score from {config.DEMO_REVIEW_THRESHOLD:.0%} to {config.DEMO_BLOCKING_THRESHOLD - .01:.0%}")

    filter_col, count_col = st.columns([3, 1], vertical_alignment="bottom")
    with filter_col:
        priority_filter = st.radio(
            "Show alerts",
            ["High priority", "All alerts", "Review band"],
            horizontal=True,
            key="fraud_alert_priority_filter",
        )
    if priority_filter == "High priority":
        visible_alerts = alerts.loc[high_priority]
    elif priority_filter == "Review band":
        visible_alerts = alerts.loc[~high_priority]
    else:
        visible_alerts = alerts
    with count_col:
        st.caption(f"Showing **{len(visible_alerts):,}** of **{len(alerts):,}** alerts")

    for _, row in visible_alerts.iterrows():
        score = float(row["risk_score"])
        is_high = score >= config.DEMO_BLOCKING_THRESHOLD
        priority_label = "HIGH PRIORITY" if is_high else "NEEDS REVIEW"
        priority_class = "high" if is_high else "review"
        next_step = (
            "Review the evidence before fulfillment and record the case outcome."
            if is_high else
            "Check customer context and escalate only when the evidence supports it."
        )
        reason_chips = "".join(
            f'<span class="alert-reason-chip">{escape(reason)}</span>'
            for reason in _signal_reasons(row)
        )
        created_at = pd.Timestamp(row["created_at"])
        with st.container(border=True):
            st.markdown(
                f'<span class="alert-card-anchor alert-card-{priority_class}"></span>',
                unsafe_allow_html=True,
            )
            details, action = st.columns([5, 1.45], vertical_alignment="center")
            with details:
                st.markdown(
                    f"""
                    <div class="alert-card-header">
                      <span class="alert-priority alert-priority-{priority_class}">{priority_label}</span>
                      <span class="alert-risk-score"><strong>{score:.0%}</strong> risk score</span>
                    </div>
                    <div class="alert-payment-line">
                      <strong>{escape(str(row['currency']))} {float(row['amount']):,.2f}</strong>
                      <span>{escape(str(row['payment_id']))}</span>
                    </div>
                    <div class="alert-payment-meta">
                      {escape(str(row['method']).title())} · {escape(str(row['status']).title())} ·
                      {created_at:%d %b %Y, %H:%M UTC}
                    </div>
                    <div class="alert-reason-label">WHY IT WAS FLAGGED</div>
                    <div class="alert-reason-list">{reason_chips}</div>
                    <div class="alert-next-step"><strong>Next step:</strong> {next_step}</div>
                    """,
                    unsafe_allow_html=True,
                )
            with action:
                st.button(
                    "Review transaction →",
                    key=f"alert_investigate_{row['payment_id']}",
                    type="primary" if is_high else "secondary",
                    use_container_width=True,
                    on_click=open_demo_view,
                    args=("Transaction investigation", str(row["payment_id"])),
                )
