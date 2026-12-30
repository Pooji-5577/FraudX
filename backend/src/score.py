"""Stateful single-transaction and chronological batch scoring."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd

from backend.src.explain import explain_flagged
from backend.src.features import MODEL_FEATURES, FeatureState, engineer_features, model_matrix
from backend.src.report import generate_report


class FraudScorer:
    def __init__(
        self,
        model_path: str | Path = Path(__file__).resolve().parents[1]
        / "models"
        / "fraud_detector.joblib",
    ) -> None:
        self.artifact = joblib.load(model_path)
        self.model = self.artifact["model"]
        self.explanation_model = self.artifact.get("explanation_model", self.model)
        self.threshold = float(self.artifact["threshold"])
        self.feature_names = self.artifact.get("feature_names", MODEL_FEATURES)
        self.categories = self.artifact["categories"]
        self.state = FeatureState(
            categories=self.categories, frequencies=self.artifact["frequencies"]
        )
        self._lock = Lock()

    def score_batch(self, transactions: pd.DataFrame) -> pd.DataFrame:
        with self._lock:
            data = transactions.copy()
            # ``velocity`` is accepted as a friendly upload field. Keep the original
            # value for the result contract; it never replaces the computed features.
            featured = engineer_features(data, self.state)
            probabilities = self.model.predict_proba(model_matrix(featured, self.feature_names))[:, 1]
            reasons = explain_flagged(
                self.explanation_model, featured, probabilities, self.threshold, self.feature_names
            )
            for index, probability in enumerate(probabilities):
                decision = (
                    f"Score {probability:.3f} met the {self.threshold:.3f} review threshold"
                    if probability >= self.threshold
                    else f"Score {probability:.3f} stayed below the {self.threshold:.3f} review threshold"
                )
                reasons[index] = [*reasons[index], decision]
        result = featured.copy().reset_index(drop=True)
        result["score"] = probabilities
        result["flagged"] = probabilities >= self.threshold
        result["blocked"] = result["flagged"]
        result["reasons"] = reasons

        # Stable reviewer-facing parameters returned by the batch API and persisted
        # for uploaded datasets. Each is derived from a real IEEE-CIS signal; where the
        # dataset has no such information the value says so instead of guessing.
        computed_velocity = result["card_txn_count_1h"].astype(float)
        if "velocity" in result.columns:
            provided = pd.to_numeric(result["velocity"], errors="coerce")
            result["velocity"] = provided.where(provided.notna(), computed_velocity)
        else:
            result["velocity"] = computed_velocity

        # IEEE-CIS carries no IP geolocation, so a billing/IP comparison is not possible.
        if "ip_billing" not in result.columns:
            result["ip_billing"] = "Not available"
        else:
            provided = result["ip_billing"].astype("string").str.strip()
            result["ip_billing"] = provided.where(provided.notna() & provided.ne(""), "Not available")

        computed_device = pd.Series(
            np.select(
                [result["uid_new_device"].astype(bool), result["DeviceInfo"].notna()],
                ["New", "Known"],
                default="Unknown",
            ),
            index=result.index,
        )
        if "device" in result.columns:
            provided = result["device"].astype("string").str.strip()
            result["device"] = provided.where(provided.notna() & provided.ne(""), computed_device)
        else:
            result["device"] = computed_device

        # Percentage deviation from this customer profile's prior mean (0 with no history).
        computed_deviation = (
            pd.to_numeric(result["amount_to_uid_mean_ratio"], errors="coerce") - 1.0
        ).mul(100.0).fillna(0.0)
        if "amount_deviation" in result.columns:
            provided = pd.to_numeric(result["amount_deviation"], errors="coerce")
            result["amount_deviation"] = provided.where(provided.notna(), computed_deviation)
        else:
            result["amount_deviation"] = computed_deviation

        computed_hour = pd.to_datetime(result["timestamp"], utc=True).dt.hour
        if "hour" in result.columns:
            provided = pd.to_numeric(result["hour"], errors="coerce")
            result["hour"] = provided.where(provided.notna(), computed_hour)
        else:
            result["hour"] = computed_hour
        result["hour"] = result["hour"].round().astype(int)
        result["status"] = np.where(result["flagged"], "Flagged", "Not flagged")
        if "actual" not in result.columns:
            result["actual"] = None
        return result

    def score_one(self, transaction: dict, include_report: bool = False) -> dict:
        result = self.score_batch(pd.DataFrame([transaction])).iloc[0]
        response = {
            "score": float(result["score"]),
            "flagged": bool(result["flagged"]),
            "blocked": bool(result["blocked"]),
            "reasons": result["reasons"],
        }
        if include_report and response["blocked"]:
            report = generate_report(
                result.to_dict(), response["score"], response["blocked"], self.threshold, response["reasons"]
            )
            if report is not None:
                response["report"] = report
        return response
