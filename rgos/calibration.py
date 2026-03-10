"""Per-agent probability calibration using isotonic regression / Platt scaling."""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rgos.config import RGOSConfig
from rgos.math_utils import safe_log

logger = logging.getLogger(__name__)


@dataclass
class CalibrationMetrics:
    """Quality metrics for a fitted calibrator."""

    brier_score: float = 1.0
    log_loss: float = 10.0
    reliability_bins: list[dict[str, float]] = field(default_factory=list)
    n_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "brier_score": self.brier_score,
            "log_loss": self.log_loss,
            "reliability_bins": self.reliability_bins,
            "n_samples": self.n_samples,
        }


class AgentCalibrator:
    """Calibrator for a single (agent, horizon) pair.

    Uses isotonic regression by default; falls back to Platt (logistic) when
    isotonic fails (e.g. non-monotonic edge cases).
    """

    def __init__(self, agent_name: str, horizon: int, config: RGOSConfig) -> None:
        self.agent_name = agent_name
        self.horizon = horizon
        self._config = config
        self._model: Any = None
        self._method: str = "none"
        self._metrics: CalibrationMetrics = CalibrationMetrics()
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def method(self) -> str:
        return self._method

    @property
    def metrics(self) -> CalibrationMetrics:
        return self._metrics

    def fit(self, probs_raw: list[float], labels: list[int]) -> CalibrationMetrics:
        """Fit calibrator on historical (raw_prob, binary_label) pairs.

        Returns calibration metrics.
        """
        n = len(probs_raw)
        if n < self._config.calibration_min_samples:
            logger.info(
                "Calibrator %s h=%d: only %d samples, skipping fit",
                self.agent_name, self.horizon, n,
            )
            self._is_fitted = False
            self._method = "none"
            return self._metrics

        X = np.array(probs_raw, dtype=np.float64)
        y = np.array(labels, dtype=np.int32)

        # Try isotonic first
        try:
            from sklearn.isotonic import IsotonicRegression

            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            iso.fit(X, y)
            self._model = iso
            self._method = "isotonic"
            self._is_fitted = True
        except Exception as exc:
            logger.warning("Isotonic fit failed for %s: %s, trying Platt", self.agent_name, exc)
            try:
                from sklearn.linear_model import LogisticRegression

                lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
                lr.fit(X.reshape(-1, 1), y)
                self._model = lr
                self._method = "platt"
                self._is_fitted = True
            except Exception as exc2:
                logger.error("Platt fit also failed for %s: %s", self.agent_name, exc2)
                self._is_fitted = False
                self._method = "none"

        if self._is_fitted:
            preds = self.predict_batch(probs_raw)
            self._metrics = self._compute_metrics(preds, labels)

        return self._metrics

    def predict(self, prob_raw: float) -> float:
        """Calibrate a single raw probability. Returns raw if not fitted."""
        if not self._is_fitted:
            return prob_raw
        return self.predict_batch([prob_raw])[0]

    def predict_batch(self, probs_raw: list[float]) -> list[float]:
        """Calibrate a batch of raw probabilities."""
        if not self._is_fitted:
            return list(probs_raw)

        X = np.array(probs_raw, dtype=np.float64)

        if self._method == "isotonic":
            result = self._model.predict(X)
        elif self._method == "platt":
            result = self._model.predict_proba(X.reshape(-1, 1))[:, 1]
        else:
            return list(probs_raw)

        return [float(max(1e-6, min(1.0 - 1e-6, v))) for v in result]

    def serialize(self) -> bytes:
        """Serialize the calibrator model to bytes."""
        return pickle.dumps({
            "model": self._model,
            "method": self._method,
            "is_fitted": self._is_fitted,
            "metrics": self._metrics.to_dict(),
        })

    def deserialize(self, blob: bytes) -> None:
        """Restore calibrator from serialized bytes."""
        data = pickle.loads(blob)
        self._model = data["model"]
        self._method = data["method"]
        self._is_fitted = data["is_fitted"]
        m = data.get("metrics", {})
        self._metrics = CalibrationMetrics(
            brier_score=m.get("brier_score", 1.0),
            log_loss=m.get("log_loss", 10.0),
            reliability_bins=m.get("reliability_bins", []),
            n_samples=m.get("n_samples", 0),
        )

    @staticmethod
    def _compute_metrics(preds: list[float], labels: list[int]) -> CalibrationMetrics:
        """Compute Brier score, log loss, and reliability diagram bins."""
        n = len(preds)
        if n == 0:
            return CalibrationMetrics()

        brier = sum((p - y) ** 2 for p, y in zip(preds, labels)) / n
        log_loss_val = -sum(
            y * safe_log(p) + (1 - y) * safe_log(1 - p)
            for p, y in zip(preds, labels)
        ) / n

        # Reliability bins (10 bins)
        num_bins = 10
        bins: list[dict[str, float]] = []
        for i in range(num_bins):
            lo = i / num_bins
            hi = (i + 1) / num_bins
            in_bin = [(p, y) for p, y in zip(preds, labels) if lo <= p < hi]
            if in_bin:
                avg_pred = sum(p for p, _ in in_bin) / len(in_bin)
                avg_true = sum(y for _, y in in_bin) / len(in_bin)
                bins.append({
                    "bin_lo": lo, "bin_hi": hi,
                    "avg_predicted": round(avg_pred, 4),
                    "avg_actual": round(avg_true, 4),
                    "count": len(in_bin),
                })
            else:
                bins.append({
                    "bin_lo": lo, "bin_hi": hi,
                    "avg_predicted": 0.0, "avg_actual": 0.0, "count": 0,
                })

        return CalibrationMetrics(
            brier_score=round(brier, 6),
            log_loss=round(log_loss_val, 6),
            reliability_bins=bins,
            n_samples=n,
        )


class CalibrationManager:
    """Manages calibrators for all (agent, horizon) pairs."""

    def __init__(self, config: RGOSConfig) -> None:
        self._config = config
        self._calibrators: dict[tuple[str, int], AgentCalibrator] = {}

    def get_calibrator(self, agent_name: str, horizon: int) -> AgentCalibrator:
        """Get or create a calibrator for the given agent and horizon."""
        key = (agent_name, horizon)
        if key not in self._calibrators:
            self._calibrators[key] = AgentCalibrator(agent_name, horizon, self._config)
        return self._calibrators[key]

    def calibrate(self, agent_name: str, horizon: int, prob_raw: float) -> tuple[float, str]:
        """Calibrate a raw probability.

        Returns (calibrated_prob, status) where status is one of:
            'calibrated', 'insufficient_data', 'error'
        """
        cal = self.get_calibrator(agent_name, horizon)
        if not cal.is_fitted:
            return prob_raw, "insufficient_data"
        try:
            return cal.predict(prob_raw), "calibrated"
        except Exception as exc:
            logger.warning("Calibration predict failed for %s: %s", agent_name, exc)
            return prob_raw, "error"

    def fit_calibrator(
        self, agent_name: str, horizon: int,
        probs_raw: list[float], labels: list[int],
    ) -> CalibrationMetrics:
        """Fit (or refit) a calibrator with historical data."""
        cal = self.get_calibrator(agent_name, horizon)
        return cal.fit(probs_raw, labels)

    def load_from_blobs(self, blobs: dict[tuple[str, int], bytes]) -> None:
        """Load calibrators from serialized blobs (from DB)."""
        for (agent_name, horizon), blob in blobs.items():
            cal = self.get_calibrator(agent_name, horizon)
            try:
                cal.deserialize(blob)
            except Exception as exc:
                logger.warning("Failed to load calibrator %s h=%d: %s", agent_name, horizon, exc)

    def get_all_blobs(self) -> dict[tuple[str, int], bytes]:
        """Serialize all fitted calibrators."""
        result = {}
        for key, cal in self._calibrators.items():
            if cal.is_fitted:
                result[key] = cal.serialize()
        return result
