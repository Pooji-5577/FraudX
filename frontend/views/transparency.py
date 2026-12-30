"""Held-out metrics, cost explorer, and global importance; no page currently renders them."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from frontend import config, processing


MODEL_LABELS = {
    "tuned_xgboost_uncalibrated": "XGBoost (tuned)",
    "tuned_xgboost_calibrated": "XGBoost (tuned, calibrated)",
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regression",
}


def render_global_importance() -> None:
    st.markdown("### What drives the model's score")
    st.caption("Global SHAP importance across the full held-out test set — not specific to one transaction.")
    try:
        importance = processing.load_global_importance(config.GLOBAL_IMPORTANCE_PATH)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.info(f"Global feature importance unavailable: {exc}")
        return
    rows = "".join(
        f'<div class="importance-row"><span>{signal}</span>'
        f'<div class="importance-track"><div class="importance-fill" style="width:{percent}%"></div></div>'
        f'<strong>{percent:.1f}%</strong></div>'
        for signal, percent in importance["signal_importance_percent"].items()
    )
    st.markdown(f'<div class="importance-panel">{rows}</div>', unsafe_allow_html=True)


def render_model_transparency_section(transactions: pd.DataFrame) -> None:
    """The trained model's held-out performance, cost explorer, and global importance.

    Embedded in Overview rather than its own nav item: this is real,
    static model evaluation content, not something that needs a page of its own.
    """
    st.divider()
    st.markdown("### Held-out model performance")
    evaluation_path = config.PROJECT_ROOT / "backend" / "reports" / "metrics" / "evaluation.json"
    try:
        evaluation = json.loads(evaluation_path.read_text())
        selected = evaluation["chosen"]
        ranking = evaluation["ranking"]
        curve = processing.load_threshold_curve(config.THRESHOLD_CURVE_PATH)
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        st.info(f"Evaluation artifacts unavailable; run `python -m backend.src.train`. ({exc})")
        render_global_importance()
        return
    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("Precision", f"{selected['precision']:.1%}")
    h2.metric("Recall", f"{selected['recall']:.1%}")
    h3.metric("F1", f"{selected['f1']:.1%}")
    h4.metric("False-positive rate", f"{selected['false_positive_rate']:.1%}")
    h5.metric("PR-AUC", f"{float(ranking['average_precision']):.3f}")
    st.caption(
        f"Newest 30% held-out test window at the validation-selected threshold "
        f"{selected['threshold']:.3f}. Illustrative error cost: "
        f"${selected['total_cost']:,.0f}. Synthetic data only."
    )
    st.info(
        "This is prototype validation on generated labels, not production accuracy. "
        "SHAP reasons identify model contributors, not proof that a payment is fraudulent."
    )
    st.markdown("### Threshold sensitivity explorer")
    st.caption(
        "Descriptive what-if analysis on the held-out test set. It does not replace the "
        "validation-selected threshold and must not be treated as a production policy."
    )
    left, right = st.columns(2)
    with left:
        cost_fp = st.slider("False-positive cost ($)", 1, 200, 5)
    with right:
        cost_fn = st.slider("False-negative cost ($)", 10, 2000, 100, 10)
    priced = processing.cost_curve_for_ratio(curve, cost_fp, cost_fn)
    cheapest = processing.cheapest_threshold_row(priced)
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Lowest-cost test point", f"{cheapest['threshold']:.2f}")
    p2.metric("Precision there", f"{cheapest['precision']:.1%}")
    p3.metric("Recall there", f"{cheapest['recall']:.1%}")
    p4.metric("Descriptive cost", f"${cheapest['total_cost']:,.0f}")
    st.line_chart(priced.set_index("threshold")["total_cost"])
    render_global_importance()
    if transactions["risk_score"].notna().any():
        st.markdown("### Demonstration decision audit")
        st.caption("Synthetic labels evaluate the mock decisions; this is separate from real payments.")
        evidence = processing.risk_evidence_summary(transactions, threshold=config.DEMO_BLOCKING_THRESHOLD)
        e1, e2, e3 = st.columns(3)
        e1.metric("Demo transactions", f"{evidence['transactions']:,}")
        e2.metric("Flagged for fraud", f"{evidence['blocked']:,}")
        e3.metric("Correctly caught", f"{evidence['correctly_caught']:,}")
        st.dataframe(
            processing.risk_audit_rows(transactions, threshold=config.DEMO_BLOCKING_THRESHOLD),
            use_container_width=True, hide_index=True,
        )
