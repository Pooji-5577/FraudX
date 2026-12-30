"""Overview page."""

from __future__ import annotations

from html import escape
from textwrap import dedent

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from frontend import config
from frontend.transactions import active_transaction_dataset
from frontend.ui import render_page_header


def _render_overview_infographic(transactions: pd.DataFrame, alerts: pd.DataFrame) -> None:
    """A reference-style overview panel: process cards, spike trend, high-risk table, and callout."""
    total = len(transactions)
    flagged = int(transactions["risk_status"].eq("High risk").sum())
    dated = transactions.assign(day=pd.to_datetime(transactions["created_at"], utc=True).dt.floor("D"))
    daily = dated.groupby("day").agg(
        total=("payment_id", "count"),
        flagged=("risk_status", lambda status: status.eq("High risk").sum()),
    )
    if daily.empty:
        daily = pd.DataFrame({"total": [0], "flagged": [0]}, index=[pd.Timestamp.utcnow().floor("D")])
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    if len(full_index) > 7:
        full_index = full_index[-7:]
    daily = daily.reindex(full_index, fill_value=0)
    total_points = daily["total"].astype(float).tolist()
    flagged_points = daily["flagged"].astype(float).tolist()
    labels = [pd.Timestamp(day).strftime("%b %d") for day in daily.index]

    def points(values: list[float], *, height: int = 210, width: int = 430) -> str:
        if not values:
            return ""
        max_value = max(max(total_points or [1]), max(flagged_points or [1]), 1)
        step = width / max(len(values) - 1, 1)
        coords = []
        for index, value in enumerate(values):
            x = 16 + index * step
            y = 18 + (height - 36) * (1 - (value / max_value))
            coords.append(f"{x:.1f},{y:.1f}")
        return " ".join(coords)

    latest_day = pd.Timestamp(daily.index[-1]).strftime("%b %d, %Y")
    previous_flagged = daily["flagged"].iloc[:-1]
    previous_average = float(previous_flagged.mean()) if len(previous_flagged) else 0.0
    latest_flagged = float(daily["flagged"].iloc[-1])
    if previous_average > 0:
        increase = int(round(((latest_flagged - previous_average) / previous_average) * 100))
    else:
        increase = 100 if latest_flagged > 0 else 0
    increase_label = f"{increase:+d}%"
    spike_title = "Fraud Spike Detected!" if increase > 0 else "Fraud Trend Stable"
    spike_copy = (
        "There is a significant increase in fraudulent transactions compared to the usual pattern."
        if increase > 0
        else "The latest uploaded transactions do not show an increase over the previous daily pattern."
    )
    spike_label_x = 352
    spike_label_y = 42

    table_rows = []
    high_risk_rows = alerts.sort_values(
        ["risk_score", "created_at"], ascending=[False, False], na_position="last"
    ).head(5)
    for _, row in high_risk_rows.iterrows():
        txn_id = str(row["payment_id"])
        created_at = pd.Timestamp(row["created_at"]).strftime("%b %d, %H:%M")
        amount_label = f"{float(row['amount']):,.0f}"
        score = int(round(float(row["risk_score"]) * 100))
        status_label = "Flagged" if str(row.get("risk_status")) == "High risk" else "Review"
        status_class = "flagged" if status_label == "Flagged" else "review"
        table_rows.append(
            f"""
            <tr>
              <td>{escape(txn_id)}</td>
              <td>{escape(created_at)}</td>
              <td>{escape(amount_label)}</td>
              <td>{score}</td>
              <td><span class="overview-status overview-status-{status_class}">{status_label}</span></td>
            </tr>
            """
        )
    rows_html = "".join(table_rows) or (
        '<tr><td colspan="5">No uploaded transactions are above the review threshold.</td></tr>'
    )
    x_labels = "".join(
        f'<span style="left:{(index / max(len(labels) - 1, 1)) * 100:.1f}%">{escape(label)}</span>'
        for index, label in enumerate(labels)
    )

    overview_css = (config.PROJECT_ROOT / "frontend" / "redesign.css").read_text()
    components.html(
        dedent(f"""
        <style>
        {overview_css}
        html,
        body {{
          margin: 0;
          background: transparent;
        }}
        .overview-reference {{
          margin: 0;
          padding: 0;
        }}
        </style>
        <section class="overview-reference">
          <div class="overview-hero">
            <div>
              <h1>Fraud Spike Detection</h1>
              <p>Identify unusual spikes in fraudulent transactions and take action early.</p>
            </div>
            <div class="overview-hero-pill">
              <span class="overview-shield">
                <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.4 19.5 5.2v5.7c0 4.9-3 8.9-7.5 10.7-4.5-1.8-7.5-5.8-7.5-10.7V5.2L12 2.4Z"/><path d="M12 6.2v11.1c2.6-1.3 4.2-3.7 4.2-6.5V7.4L12 6.2Z"/></svg>
              </span>
              <div><strong>Detect <b>•</b> Analyze <b>•</b> Prevent</strong><span>Safer transactions. A more secure tomorrow.</span></div>
            </div>
          </div>

          <div class="overview-flow">
            <div class="overview-step-card">
              <div class="overview-step-head"><span>1</span><strong>Input Data</strong></div>
              <p>Upload or connect your transaction data.</p>
              <div class="overview-upload">
                <span class="overview-symbol">upload</span>
                <em>Drag & drop your file here<br>or</em>
                <button>Choose File</button>
              </div>
              <small>Supported formats: CSV, Excel</small>
            </div>
            <div class="overview-arrow">→</div>
            <div class="overview-step-card">
              <div class="overview-step-head"><span>2</span><strong>Detect Spikes</strong></div>
              <p>We analyze transaction patterns to find unusual spikes in fraud.</p>
              <div class="overview-icon-circle"><span class="overview-symbol">search</span></div>
              <ul><li>Monitor transaction volume</li><li>Identify abnormal patterns</li><li>Use statistical & ML models</li></ul>
            </div>
            <div class="overview-arrow">→</div>
            <div class="overview-step-card">
              <div class="overview-step-head"><span>3</span><strong>View Results</strong></div>
              <p>See detected spikes and high-risk transactions.</p>
              <div class="overview-icon-circle"><span class="overview-symbol">bar_chart</span></div>
              <ul><li>Time-wise fraud trend</li><li>Spike alerts</li><li>High-risk transactions list</li></ul>
            </div>
            <div class="overview-arrow">→</div>
            <div class="overview-step-card">
              <div class="overview-step-head"><span>4</span><strong>Take Action</strong></div>
              <p>Review and act on the detected fraud.</p>
              <div class="overview-icon-circle"><span class="overview-symbol">settings</span></div>
              <ul><li>Investigate suspicious activity</li><li>Block or flag transactions</li><li>Export report</li></ul>
            </div>
          </div>

          <div class="overview-analytics-row">
            <div class="overview-panel overview-trend-panel">
              <h2>Transaction Trend</h2>
              <div class="overview-legend"><span><i class="dot-muted"></i>Total Transactions</span><span><i></i>Fraudulent Transactions</span></div>
              <div class="overview-chart">
                <svg viewBox="0 0 470 245" preserveAspectRatio="none" aria-hidden="true">
                  <g class="overview-grid">
                    <path d="M36 28H450M36 76H450M36 124H450M36 172H450M36 220H450"/>
                    <path d="M36 28V220M105 28V220M174 28V220M243 28V220M312 28V220M381 28V220M450 28V220"/>
                  </g>
                  <polyline class="overview-line-muted" points="{points(total_points)}"/>
                  <polyline class="overview-line-blue" points="{points(flagged_points)}"/>
                  <circle class="overview-dot-blue" cx="446" cy="47" r="6"/>
                  <path class="overview-spike-arrow" d="M446 13v26m0 0-8-8m8 8 8-8"/>
                </svg>
                <div class="overview-spike-chip" style="left:{spike_label_x}px;top:{spike_label_y}px">Spike Detected</div>
                <div class="overview-axis-labels">{x_labels}</div>
              </div>
            </div>

            <div class="overview-panel overview-risk-table">
              <div class="overview-table-head"><h2>High-Risk Transactions</h2><span>View All</span></div>
              <table>
                <thead><tr><th>Transaction ID</th><th>Date & Time</th><th>Amount</th><th>Risk Score</th><th>Status</th></tr></thead>
                <tbody>{rows_html}</tbody>
              </table>
            </div>
          </div>

          <div class="overview-spike-callout">
            <div class="overview-callout-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.4 19.5 5.2v5.7c0 4.9-3 8.9-7.5 10.7-4.5-1.8-7.5-5.8-7.5-10.7V5.2L12 2.4Z"/><path d="M12 6.2v11.1c2.6-1.3 4.2-3.7 4.2-6.5V7.4L12 6.2Z"/></svg></div>
            <div class="overview-callout-copy"><h2>{escape(spike_title)}</h2><p>{escape(spike_copy)}</p></div>
            <div class="overview-callout-meta"><span>Spike Time</span><strong>{escape(latest_day)}, 10:00 - 12:00</strong></div>
            <div class="overview-callout-meta"><span>Increase</span><strong class="overview-increase">{escape(increase_label)}</strong></div>
            <button class="overview-investigate">Investigate Now</button>
          </div>

          <div class="overview-footer"><span>Fraud detection today. A safer tomorrow.</span><span>Secure <b>•</b> Reliable <b>•</b> Intelligent</span></div>
        </section>
        """),
        height=1190,
        scrolling=False,
    )


def render_overview(transactions: pd.DataFrame, *, connection: dict, is_mock_session: bool) -> None:
    """Reference-style fraud spike overview."""
    transactions, using_upload = active_transaction_dataset(transactions)
    if transactions.empty:
        render_page_header(
            "Fraud overview",
            "Detect unusual spikes, review flagged transactions, and act on them-all in one place.",
        )
        st.info("No transactions are loaded for the selected date range.")
    elif not transactions["risk_score"].notna().any():
        render_page_header(
            "Fraud overview",
            "Detect unusual spikes, review flagged transactions, and act on them-all in one place.",
        )
        st.info(
            "Fraud overview needs scored transactions. Real Razorpay payments have no FraudLens "
            "score because the Payments API does not supply the required signals."
        )
    else:
        if using_upload:
            st.info("Overview is using the uploaded CSV scored by the backend model.")
        alerts = transactions[transactions["risk_score"].ge(config.DEMO_REVIEW_THRESHOLD)].sort_values(
            ["risk_score", "created_at"], ascending=[False, False]
        )
        _render_overview_infographic(transactions, alerts)
