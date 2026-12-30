"""Dashboard settings.

Environment-backed settings are read each time they are used (``config.SCORING_API_URL``).
Streamlit reruns ``app.py`` but keeps imported modules loaded, so values stored here at
import time would ignore ``.env`` loading and later changes. Use ``config.NAME``; do not
``from frontend.config import NAME`` for these.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_CURVE_PATH = PROJECT_ROOT / "backend" / "reports" / "metrics" / "threshold_curve.csv"
GLOBAL_IMPORTANCE_PATH = (
    PROJECT_ROOT / "backend" / "reports" / "metrics" / "global_feature_importance.json"
)

CASE_STATUS_LABELS = {
    "open": "Open",
    "under_investigation": "Under investigation",
    "confirmed_fraud": "Confirmed fraud",
    "false_positive": "False positive",
}

_ENVIRONMENT_SETTINGS = {
    "RAZORPAY_CLIENT_ID": lambda: os.getenv("RAZORPAY_CLIENT_ID", ""),
    "RAZORPAY_CLIENT_SECRET": lambda: os.getenv("RAZORPAY_CLIENT_SECRET", ""),
    "RAZORPAY_REDIRECT_URI": lambda: os.getenv("RAZORPAY_REDIRECT_URI", ""),
    "RAZORPAY_MODE": lambda: os.getenv("RAZORPAY_MODE", "test").lower(),
    "RAZORPAY_ENFORCEMENT_DB": lambda: Path(
        os.getenv(
            "RAZORPAY_ENFORCEMENT_DB",
            str(PROJECT_ROOT / "backend" / "data" / "razorpay_enforcement.sqlite3"),
        )
    ),
    "RAZORPAY_MOCK_AUTH": lambda: os.getenv("RAZORPAY_MOCK_AUTH", "true").lower() == "true",
    "SCORING_API_URL": lambda: os.getenv("SCORING_API_URL", "http://localhost:8000").rstrip("/"),
    "DEMO_BLOCKING_THRESHOLD": lambda: float(os.getenv("DEMO_BLOCKING_THRESHOLD", "0.65")),
    "DEMO_REVIEW_THRESHOLD": lambda: float(os.getenv("DEMO_REVIEW_THRESHOLD", "0.40")),
}


def __getattr__(name: str):
    if name in _ENVIRONMENT_SETTINGS:
        return _ENVIRONMENT_SETTINGS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
