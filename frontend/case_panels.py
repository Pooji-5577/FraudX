"""Case status and notes panels shared by the investigation and case pages."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from frontend import config, processing


def fetch_case(payment_id: str) -> tuple[dict | None, list[dict]]:
    try:
        payload = processing.get_fraud_case(payment_id, config.SCORING_API_URL)
        return payload.get("case"), payload.get("notes") or []
    except processing.ScoringAPIError as exc:
        st.warning(f"Case storage unavailable: {exc}")
        return None, []


def render_investigation_notes_panel(payment_id: str, notes: list[dict]) -> None:
    st.markdown("### Investigation notes")
    if not notes:
        st.caption("No notes yet.")
    else:
        with st.container(height=220, border=False):
            for note in notes:
                st.markdown(
                    f'<div class="investigation-note"><strong>{escape(note.get("author") or "Analyst")}</strong> '
                    f'<span>{escape(str(note.get("created_at", "")))}</span>'
                    f'<p>{escape(note["note"])}</p></div>',
                    unsafe_allow_html=True,
                )
    note_text = st.text_area(
        "Add a note", key=f"case_note_{payment_id}", placeholder="Investigation notes…",
        label_visibility="collapsed",
    )
    if st.button("+ Add note", key=f"case_save_note_{payment_id}", use_container_width=True):
        analyst = st.session_state.get("investigation_analyst_name", "")
        if note_text.strip():
            try:
                processing.add_fraud_case_note(payment_id, note_text, config.SCORING_API_URL, author=analyst)
                st.success("Note saved.")
                st.rerun()
            except processing.ScoringAPIError as exc:
                st.error(str(exc))
        else:
            st.warning("Write a note before saving.")


def render_case_status_bar(row: pd.Series, case: dict | None) -> None:
    payment_id = str(row["payment_id"])
    current_status = case["status"] if case else "open"
    updated_by = f" · last updated by {case['updated_by']}" if case and case.get("updated_by") else ""
    st.markdown(
        f"Case status: **{config.CASE_STATUS_LABELS.get(current_status, current_status)}**{updated_by}"
    )
    analyst = st.text_input(
        "Analyst name", key="investigation_analyst_name", placeholder="Name or work email"
    )
    legit_col, review_col, escalate_col = st.columns(3)
    with legit_col:
        mark_false_positive = st.button(
            "Mark as legitimate", use_container_width=True, key=f"case_fp_{payment_id}"
        )
    with review_col:
        mark_investigating = st.button(
            "Keep under investigation", use_container_width=True, key=f"case_investigating_{payment_id}"
        )
    with escalate_col:
        mark_fraud = st.button(
            "Escalate: confirm fraud", type="primary", use_container_width=True, key=f"case_fraud_{payment_id}"
        )
    action = (
        "false_positive" if mark_false_positive
        else "under_investigation" if mark_investigating
        else "confirmed_fraud" if mark_fraud
        else None
    )
    if action:
        try:
            risk_score = None if pd.isna(row["risk_score"]) else float(row["risk_score"])
            processing.set_fraud_case_status(payment_id, action, config.SCORING_API_URL, actor=analyst, risk_score=risk_score)
            st.success(f"Case marked {config.CASE_STATUS_LABELS[action]}.")
            st.rerun()
        except processing.ScoringAPIError as exc:
            st.error(str(exc))
