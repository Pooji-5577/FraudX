"""Branding, shared labels, and small helpers used by several dashboard pages."""

from __future__ import annotations

import streamlit as st


CUT_LENS_MARK_SVG = (
    '<svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg" style="display:block;width:100%;height:100%;">'
    '<polygon points="60,26 89.4,43 89.4,77 60,94 30.6,77 30.6,43" '
    'fill="none" stroke="{stroke}" stroke-width="7" stroke-linejoin="round" />'
    '<polygon points="69,44.4 78,60 69,75.6 51,75.6 42,60 51,44.4" fill="#8ec5ff" />'
    '</svg>'
)


FRAUDGUARD_SHIELD_SVG = (
    '<svg viewBox="0 0 48 48" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M24 3.5 41 10v13.1c0 10.4-6.8 18.3-17 21.4C13.8 41.4 7 33.5 7 23.1V10L24 3.5Z" '
    'fill="#4f7df3"/>'
    '<path d="M24 9.5v28.2c6.7-2.6 10.9-8.1 10.9-14.6v-8.7L24 9.5Z" fill="#2f5fd7"/>'
    '<path d="M24 12.4 14.1 16.1v7.1c0 5.8 3.8 10.7 9.9 13.2V12.4Z" fill="#7ea5ff"/>'
    '<path d="M24 12.4v24c6.1-2.5 9.9-7.4 9.9-13.2v-7.1L24 12.4Z" fill="#5f8cff"/>'
    '</svg>'
)


def brand_lockup(size: str = "26px", text_size: str = "1.05rem", text_color: str = "#eef4ff", stroke: str = "#5d94fc") -> str:
    mark = CUT_LENS_MARK_SVG.format(stroke=stroke)
    return (
        f'<div class="brand-lockup" style="font-size:{text_size};color:{text_color};">'
        f'<span class="brand-mark" style="width:{size};height:{size};">{mark}</span>'
        f'<span>Fraud<span style="color:{stroke};">Lens</span></span></div>'
    )


def fraudguard_brand_lockup() -> str:
    return (
        '<div class="fraudguard-brand-lockup">'
        f'<span class="fraudguard-brand-mark">{FRAUDGUARD_SHIELD_SVG}</span>'
        '<div class="fraudguard-brand-text">'
        '<span class="fraudguard-brand-name">FraudLens</span>'
        '<span class="fraudguard-brand-tagline">Detect <b>•</b> Analyze <b>•</b> Prevent</span>'
        '</div>'
        '</div>'
    )


RISK_STATUS_PILL_LABELS = {"High risk": "Flagged", "Review": "Review", "Low risk": "Legit"}


PILL_COLORS = {
    "Flagged": ("#d13b3b", "rgba(209, 59, 59, 0.09)"),
    "Review": ("#b3760f", "rgba(179, 118, 15, 0.1)"),
    "Legit": ("#1a7f37", "rgba(26, 127, 55, 0.1)"),
}


def open_demo_view(view: str, payment_id: str | None = None) -> None:
    """Route the mock tour buttons through the existing navigation rail."""
    st.session_state["fraudlens_view"] = view
    if payment_id:
        st.session_state["demo_report_payment_id"] = payment_id
        st.session_state["investigation_payment_id"] = payment_id


def sync_csv_upload_state() -> None:
    """Discard scored results as soon as the selected CSV changes."""
    if "csv_tester_upload" not in st.session_state:
        return
    uploaded = st.session_state.get("csv_tester_upload")
    current_file_id = getattr(uploaded, "file_id", None)
    cached = st.session_state.get("csv_tester_results")
    if cached and cached.get("file_id") != current_file_id:
        st.session_state.pop("csv_tester_results", None)
        st.session_state.pop("csv_tester_active", None)


def render_page_header(title: str, copy: str = "") -> None:
    st.markdown(
        f'<div class="page-head"><h1>{title}</h1><p>{copy}</p></div>',
        unsafe_allow_html=True,
    )
