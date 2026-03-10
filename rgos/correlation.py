"""Correlation-aware consensus computation across agents."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from rgos.config import RGOSConfig
from rgos.math_utils import safe_logit, clip_logit

logger = logging.getLogger(__name__)


class CorrelationTracker:
    """Track rolling signal correlations and compute consensus strength A.

    Stores a rolling window of logit-transformed calibrated probabilities
    per agent, computes empirical correlation, applies shrinkage, and
    computes the independence-aware conviction measure A.
    """

    def __init__(self, config: RGOSConfig) -> None:
        self._config = config
        # signal_history[(symbol, horizon)][agent_name] = [logit_values...]
        self._history: dict[tuple[str, int], dict[str, list[float]]] = {}
        # cached correlation matrices per (symbol, horizon)
        self._corr_cache: dict[tuple[str, int], np.ndarray] = {}
        self._agent_order_cache: dict[tuple[str, int], list[str]] = {}

    def record_signals(
        self,
        symbol: str,
        horizon: int,
        agent_cal_probs: dict[str, float],
    ) -> None:
        """Record today's calibrated probabilities for rolling correlation."""
        key = (symbol, horizon)
        if key not in self._history:
            self._history[key] = {}

        window = self._config.corr_window
        clip = self._config.logit_clip

        for agent, p in agent_cal_probs.items():
            s = clip_logit(safe_logit(p, self._config.prob_eps), clip)
            if agent not in self._history[key]:
                self._history[key][agent] = []
            self._history[key][agent].append(s)
            # Keep only rolling window
            if len(self._history[key][agent]) > window:
                self._history[key][agent] = self._history[key][agent][-window:]

    def compute_correlation_matrix(
        self, symbol: str, horizon: int, agents: list[str],
    ) -> np.ndarray:
        """Compute (optionally shrunk) correlation matrix for given agents.

        Returns identity if insufficient data.
        """
        key = (symbol, horizon)
        n_agents = len(agents)
        history = self._history.get(key, {})

        # Check we have enough data for all agents
        min_len = min(
            (len(history.get(a, [])) for a in agents),
            default=0,
        )

        if min_len < 10:
            # Insufficient data; return identity
            C = np.eye(n_agents)
            self._corr_cache[key] = C
            self._agent_order_cache[key] = list(agents)
            return C

        # Build signal matrix [T x n_agents]
        T = min_len
        S = np.zeros((T, n_agents))
        for j, agent in enumerate(agents):
            vals = history.get(agent, [])
            S[:, j] = vals[-T:]

        # Empirical correlation
        try:
            C_emp = np.corrcoef(S, rowvar=False)
            if np.any(np.isnan(C_emp)):
                C_emp = np.eye(n_agents)
        except Exception:
            C_emp = np.eye(n_agents)

        # Shrinkage toward identity
        lam = self._config.shrinkage_lambda
        C = lam * np.eye(n_agents) + (1 - lam) * C_emp

        self._corr_cache[key] = C
        self._agent_order_cache[key] = list(agents)
        return C

    def compute_consensus_strength(
        self,
        symbol: str,
        horizon: int,
        weights: dict[str, float],
        agent_cal_probs: dict[str, float],
    ) -> float:
        """Compute consensus strength A (independence-aware conviction).

        A = (sum_i w_i * s_i) / sqrt(sum_{i,j} w_i * w_j * C_ij)

        where s_i = logit(p_i_cal) clipped.
        """
        agents = sorted(weights.keys())
        n = len(agents)
        if n == 0:
            return 0.0

        C = self.compute_correlation_matrix(symbol, horizon, agents)
        clip = self._config.logit_clip
        eps = self._config.prob_eps

        # Build weight and signal vectors
        w = np.array([weights.get(a, 0.0) for a in agents])
        s = np.array([
            clip_logit(safe_logit(agent_cal_probs.get(a, 0.5), eps), clip)
            for a in agents
        ])

        numerator = float(np.dot(w, s))

        # Denominator: sqrt(w^T C w)
        denom_sq = float(w @ C @ w)
        denom = math.sqrt(max(denom_sq, 1e-12))

        A = numerator / max(denom, 1e-6)
        return A

    def get_cached_matrix(self, symbol: str, horizon: int) -> tuple[np.ndarray | None, list[str]]:
        """Return cached correlation matrix and agent order."""
        key = (symbol, horizon)
        return self._corr_cache.get(key), self._agent_order_cache.get(key, [])

    def serialize_matrix(self, symbol: str, horizon: int) -> dict[str, Any] | None:
        """Serialize correlation matrix for persistence."""
        key = (symbol, horizon)
        C = self._corr_cache.get(key)
        agents = self._agent_order_cache.get(key, [])
        if C is None:
            return None
        return {
            "matrix": C.tolist(),
            "agent_names": agents,
        }
