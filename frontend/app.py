"""FraudLens dashboard entry point: page setup, connection, navigation, and routing.

Each page lives in ``frontend/views/``. Streamlit reruns this file on every interaction.
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from dotenv import load_dotenv

from frontend import config, razorpay_oauth
from frontend.connection import render_connection_screen
from frontend.transactions import load_dashboard_transactions
from frontend.ui import brand_lockup, fraudguard_brand_lockup, open_demo_view
from frontend.views.cases import render_case_management
from frontend.views.explorer import render_transactions_view
from frontend.views.investigation import render_transaction_investigation
from frontend.views.overview import render_overview

load_dotenv(config.PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="FraudLens",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"<style>{(config.PROJECT_ROOT / 'frontend' / 'redesign.css').read_text()}</style>",
    unsafe_allow_html=True,
)

if "razorpay_connection" not in st.session_state:
    if config.RAZORPAY_MOCK_AUTH:
        st.session_state["razorpay_connection"] = {
            "access_token": "mock-access-token",
            "razorpay_account_id": "acc_mock_demo",
            "mode": "test",
            "mock": True,
        }
    else:
        render_connection_screen()

connection = st.session_state["razorpay_connection"]
is_mock_session = bool(connection.get("mock"))
if not is_mock_session and connection.get("razorpay_account_id"):
    # The webhook process records an account.app.authorization_revoked event in the
    # shared review store. Clear this process's token on its next run as well.
    from backend.src.review_store import SupabaseStoreError, review_store_from_environment

    try:
        revoked = review_store_from_environment(config.RAZORPAY_ENFORCEMENT_DB).is_authorization_revoked(
            str(connection["razorpay_account_id"])
        )
    except SupabaseStoreError as exc:
        st.error(f"Review storage is unavailable: {exc}")
        st.stop()
    if revoked:
        for key in (
            "razorpay_connection", "razorpay_payments", "razorpay_loaded_range",
            "razorpay_transaction_chats", "fraudlens_view",
        ):
            st.session_state.pop(key, None)
        st.session_state["razorpay_revoked_notice"] = True
        st.rerun()

with st.sidebar:
    st.markdown(
        brand_lockup(text_size="1.2rem", text_color="#16233D", stroke="#5D94FC"),
        unsafe_allow_html=True,
    )
    # Streamlit renders `:material/name:` shortcodes in widget labels as real
    # Material Symbols vector icons (see streamlit.material_icon_names for
    # the valid name list), not emoji glyphs.
    navigation_icons = {
        "Overview": "monitoring",
        "Transaction explorer": "travel_explore",
        "Transaction investigation": "manage_search",
        "Case management": "folder_open",
    }
    navigation = list(navigation_icons)
    if st.session_state.get("fraudlens_view") not in navigation:
        st.session_state["fraudlens_view"] = navigation[0]
    view = st.radio(
        "Navigation",
        navigation,
        index=0,
        key="fraudlens_view",
        format_func=lambda item: f":material/{navigation_icons[item]}:  {item}",
    )
    st.markdown(
        '<div class="defense-footer">Defense-only. No model decision automatically changes a payment.</div>',
        unsafe_allow_html=True,
    )

def _run_global_search() -> None:
    """Route the top-bar search box into Transaction explorer's search filter."""
    query = st.session_state.get("global_search_query", "").strip()
    if query:
        st.session_state["fraudlens_view"] = "Transaction explorer"
        st.session_state["explorer_search_prefill"] = query


account_id = connection.get("razorpay_account_id", "")
connection_name = "Demo mode" if is_mock_session else "Razorpay connected"
connection_detail = (
    "Synthetic UI fixtures · rule-based demo scores" if is_mock_session else account_id
)
flagged_count = sum(
    1 for payment in st.session_state.get("razorpay_payments", [])
    if payment.get("risk_status") == "High risk"
)
avatar_label = "Poojitha"
avatar_initials = "PP"

if view == "Overview":
    st.markdown(
        '<style>.block-container{max-width:none!important;padding-left:1.55rem!important;'
        'padding-right:1.55rem!important;}</style>'
        '<span class="overview-screen-active"></span>'
        '<span class="overview-route-label">Fraud Spike Detection Transaction Trend '
        'Fraud Spike Detected! Detect Spikes High-Risk Transactions</span>',
        unsafe_allow_html=True,
    )

st.markdown(
    f'<div class="topnav-state-text">{connection_name} · {connection_detail}</div>',
    unsafe_allow_html=True,
)
brand_col, search_col, bell_col, account_col, *disconnect_col = st.columns(
    [2.25, 3.2, 0.36, 1.05] + ([0.86] if not is_mock_session else []),
    vertical_alignment="center",
)
with brand_col:
    st.markdown(
        fraudguard_brand_lockup(),
        unsafe_allow_html=True,
    )
with search_col:
    st.text_input(
        "Search",
        key="global_search_query",
        placeholder="Search cases, transaction IDs, customer IDs...",
        label_visibility="collapsed",
        on_change=_run_global_search,
    )
with bell_col:
    st.markdown(
        f'<span class="topbar-bell-anchor" data-count="{flagged_count if flagged_count else 3}"></span>',
        unsafe_allow_html=True,
    )
    st.button(
        "",
        icon=":material/notifications:",
        key="topbar_bell", help="Flagged transactions in the loaded window",
        on_click=open_demo_view, args=("Overview",),
    )
with account_col:
    st.markdown(
        f'<div class="topbar-account"><div class="topbar-avatar">{avatar_initials}</div>'
        f'<strong>{avatar_label}</strong><span class="topbar-chevron">⌄</span></div>',
        unsafe_allow_html=True,
    )
disconnect = False
if not is_mock_session and disconnect_col:
    with disconnect_col[0]:
        disconnect = st.button("Disconnect", use_container_width=True)
if disconnect:
    if not is_mock_session:
        try:
            razorpay_oauth.revoke_access_token(
                connection["access_token"], client_id=config.RAZORPAY_CLIENT_ID,
                client_secret=config.RAZORPAY_CLIENT_SECRET,
            )
        except razorpay_oauth.RazorpayOAuthError as exc:
            st.error(f"Account is still connected: {exc}")
            st.stop()
    for key in (
        "razorpay_connection", "razorpay_payments", "razorpay_loaded_range",
        "razorpay_transaction_chats", "fraudlens_view",
    ):
        st.session_state.pop(key, None)
    st.rerun()

if view == "Overview":
    transactions = load_dashboard_transactions(show_date_filter=False)
    st.markdown('<div class="overview-content-spacer"></div>', unsafe_allow_html=True)
    render_overview(transactions, connection=connection, is_mock_session=is_mock_session)
elif view == "Case management":
    transactions = load_dashboard_transactions(show_date_filter=False)
    render_case_management(transactions)
else:
    transactions = load_dashboard_transactions(show_date_filter=view == "Transaction explorer")
    if transactions.empty:
        st.info("No transactions were found for the selected date range.")
    elif view == "Transaction explorer":
        render_transactions_view(transactions, is_mock=is_mock_session)
    elif view == "Transaction investigation":
        render_transaction_investigation(transactions, is_mock=is_mock_session)
