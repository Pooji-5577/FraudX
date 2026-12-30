"""Razorpay Test Mode connection screen."""

from __future__ import annotations

import streamlit as st

from frontend import config, razorpay_oauth


def oauth_is_configured() -> bool:
    """Return whether the server has a complete Razorpay Partner app config."""
    values = (config.RAZORPAY_CLIENT_ID, config.RAZORPAY_CLIENT_SECRET, config.RAZORPAY_REDIRECT_URI)
    return all(value and not value.startswith("replace-with-") for value in values)


def render_connection_screen() -> None:
    """Render the optional real-account OAuth entry point when mock mode is disabled."""
    callback_error = st.query_params.get("error")
    authorization_code = st.query_params.get("code")
    returned_state = st.query_params.get("state")
    if callback_error:
        st.error("Razorpay account access was not approved. Please try connecting again.")
    elif authorization_code:
        if not razorpay_oauth.consume_oauth_state(returned_state):
            st.error("The Razorpay login response could not be verified. Please start again.")
        elif not oauth_is_configured():
            st.error("Razorpay OAuth is not configured on this server.")
        else:
            try:
                token = razorpay_oauth.exchange_authorization_code(
                    authorization_code,
                    client_id=config.RAZORPAY_CLIENT_ID,
                    client_secret=config.RAZORPAY_CLIENT_SECRET,
                    redirect_uri=config.RAZORPAY_REDIRECT_URI,
                    mode=config.RAZORPAY_MODE,
                )
            except razorpay_oauth.RazorpayOAuthError as exc:
                st.error(str(exc))
            else:
                st.session_state["razorpay_connection"] = token
                st.query_params.clear()
                st.rerun()

    st.markdown(
        '<div class="login-shell"><h1>Connect a Razorpay account</h1>'
        '<p>Read access loads Test Mode payment history for review. Write access is required '
        'for explicit human-approved capture and refund actions.</p></div>',
        unsafe_allow_html=True,
    )
    if config.RAZORPAY_MODE != "test":
        st.error("FraudLens Razorpay access is restricted to Test Mode.")
    elif oauth_is_configured():
        st.link_button(
            "Connect Razorpay Test Mode account",
            razorpay_oauth.build_authorization_url(
                config.RAZORPAY_CLIENT_ID, config.RAZORPAY_REDIRECT_URI, razorpay_oauth.issue_oauth_state()
            ),
            type="primary",
            use_container_width=True,
        )
        st.caption("Credentials stay server-side; this dashboard never receives the client secret.")
    else:
        st.warning(
            "Razorpay OAuth is not configured. Set RAZORPAY_CLIENT_ID, "
            "RAZORPAY_CLIENT_SECRET, and RAZORPAY_REDIRECT_URI, or leave "
            "RAZORPAY_MOCK_AUTH=true for the local demo."
        )
    st.stop()
