"""Online multiplicative weight learning per (regime, horizon)."""

from __future__ import annotations

import logging
import math
from typing import Any

from rgos.config import RGOSConfig
from rgos.math_utils import safe_log

logger = logging.getLogger(__name__)


class OnlineWeightLearner:
    """Multiplicative-weights update for agent ensemble.

    Maintains w[agent, regime] reflecting recent predictive performance.
    Uses log-loss as the loss function:
        loss_i = -[y * log(p_i) + (1-y) * log(1 - p_i)]
        w_i <- w_i * exp(-eta * loss_i)
    Then normalize and apply floor.
    """

    def __init__(self, config: RGOSConfig) -> None:
        self._config = config
        # weights[(regime_id, horizon)][agent_name] = float
        self._weights: dict[tuple[str, int], dict[str, float]] = {}

    def get_weights(self, regime_id: str, horizon: int) -> dict[str, float]:
        """Get current weights for a regime. Initializes equal if not found."""
        key = (regime_id, horizon)
        if key not in self._weights:
            self._init_equal(key)
        return dict(self._weights[key])

    def set_weights(self, regime_id: str, horizon: int, weights: dict[str, float]) -> None:
        """Set weights directly (e.g. loaded from DB)."""
        self._weights[(regime_id, horizon)] = dict(weights)

    def update(
        self,
        regime_id: str,
        horizon: int,
        agent_probs: dict[str, float],
        y_label: int,
    ) -> dict[str, float]:
        """Update weights based on realized outcome.

        Args:
            regime_id: The regime when the prediction was made.
            horizon: Forecast horizon.
            agent_probs: {agent_name: direction_prob_calibrated} at prediction time.
            y_label: 1 if realized return > 0, else 0.

        Returns:
            Updated weights dict.
        """
        key = (regime_id, horizon)
        if key not in self._weights:
            self._init_equal(key)

        w = self._weights[key]
        eta = self._config.eta
        min_w = self._config.min_w

        for agent, p in agent_probs.items():
            if agent not in w:
                # New agent; initialize with average weight
                avg = sum(w.values()) / max(len(w), 1)
                w[agent] = avg

            # Log loss for this agent
            loss = -(y_label * safe_log(p) + (1 - y_label) * safe_log(1 - p))

            # Multiplicative update
            w[agent] = w[agent] * math.exp(-eta * loss)

        # Apply floor
        for agent in w:
            w[agent] = max(min_w, w[agent])

        # Normalize
        total = sum(w.values())
        if total > 0:
            for agent in w:
                w[agent] = w[agent] / total

        self._weights[key] = w

        logger.debug(
            "Weights updated for regime=%s h=%d label=%d: %s",
            regime_id, horizon, y_label,
            {a: round(v, 4) for a, v in w.items()},
        )
        return dict(w)

    def _init_equal(self, key: tuple[str, int]) -> None:
        """Initialize equal weights for all configured agents."""
        n = len(self._config.agent_names)
        if n == 0:
            self._weights[key] = {}
            return
        equal = 1.0 / n
        self._weights[key] = {name: equal for name in self._config.agent_names}

    def get_all_weights(self) -> dict[tuple[str, int], dict[str, float]]:
        """Return full weights dictionary for persistence."""
        return {k: dict(v) for k, v in self._weights.items()}

    def load_all_weights(self, data: dict[tuple[str, int], dict[str, float]]) -> None:
        """Load weights from persistence layer."""
        for k, v in data.items():
            self._weights[k] = dict(v)
