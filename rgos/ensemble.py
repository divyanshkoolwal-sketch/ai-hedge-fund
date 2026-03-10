"""Ensemble forecast and action policy (backward compatible with PM gate)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from rgos.config import RGOSConfig
from rgos.math_utils import safe_sigmoid, safe_logit, clip_logit

logger = logging.getLogger(__name__)


@dataclass
class EnsembleResult:
    """Full output of the RGOS ensemble forecast."""

    # Ensemble aggregates
    ensemble_prob: float = 0.5
    ensemble_expected_return: float = 0.0
    ensemble_confidence: float = 0.0

    # RGOS action after all gates
    rgos_action: str = "hold"  # buy / sell / hold

    # Gate details
    edge_gate_passed: bool = False
    magnitude_gate_passed: bool = False
    independence_gate_passed: bool = False

    # Backward-compatible PM vote check
    pm_gate_passed: bool = False
    calibrated_votes: dict[str, str] = field(default_factory=dict)  # agent -> BUY/SELL/HOLD
    calibrated_confs: dict[str, float] = field(default_factory=dict)  # agent -> conf

    # Final action (after PM backward-compat gate)
    final_action: str = "hold"
    final_confidence: float = 0.0

    # Context
    regime_id: str = ""
    consensus_A: float = 0.0
    weights_used: dict[str, float] = field(default_factory=dict)

    # Per-agent calibrated probs
    agent_probs_calibrated: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ensemble_prob": round(self.ensemble_prob, 6),
            "ensemble_expected_return": round(self.ensemble_expected_return, 6),
            "ensemble_confidence": round(self.ensemble_confidence, 4),
            "rgos_action": self.rgos_action,
            "edge_gate": self.edge_gate_passed,
            "magnitude_gate": self.magnitude_gate_passed,
            "independence_gate": self.independence_gate_passed,
            "pm_gate": self.pm_gate_passed,
            "final_action": self.final_action,
            "final_confidence": round(self.final_confidence, 4),
            "regime_id": self.regime_id,
            "consensus_A": round(self.consensus_A, 4),
            "weights_used": {k: round(v, 4) for k, v in self.weights_used.items()},
            "calibrated_votes": self.calibrated_votes,
            "agent_probs_calibrated": {
                k: round(v, 4) for k, v in self.agent_probs_calibrated.items()
            },
        }


class EnsembleForecaster:
    """Compute ensemble probability, expected return, confidence, and action."""

    def __init__(self, config: RGOSConfig) -> None:
        self._config = config

    def compute(
        self,
        agent_cal_probs: dict[str, float],
        agent_expected_returns: dict[str, float | None],
        weights: dict[str, float],
        consensus_A: float,
        regime_id: str,
    ) -> EnsembleResult:
        """Run the full ensemble computation and action policy.

        Args:
            agent_cal_probs: {agent: calibrated_direction_prob}
            agent_expected_returns: {agent: expected_return or None}
            weights: {agent: regime_weight}
            consensus_A: Independence-aware conviction from CorrelationTracker
            regime_id: Current regime ID

        Returns:
            EnsembleResult with all fields populated.
        """
        result = EnsembleResult(
            regime_id=regime_id,
            consensus_A=consensus_A,
            weights_used=dict(weights),
            agent_probs_calibrated=dict(agent_cal_probs),
        )

        active_agents = [a for a in agent_cal_probs if a in weights]
        if not active_agents:
            return result

        # --- Ensemble probability: sigmoid(sum w_i * logit(p_i_cal)) -----------
        cfg = self._config
        logit_sum = 0.0
        w_sum = 0.0
        for agent in active_agents:
            w = weights[agent]
            p = agent_cal_probs[agent]
            logit_sum += w * clip_logit(safe_logit(p, cfg.prob_eps), cfg.logit_clip)
            w_sum += w

        if w_sum > 0:
            logit_sum /= w_sum  # Normalize by weight sum for stability
            logit_sum *= w_sum  # Scale back

        p_ens = safe_sigmoid(logit_sum)
        result.ensemble_prob = p_ens

        # --- Ensemble expected return: sum w_i * mu_i --------------------------
        mu_ens = 0.0
        mu_w_sum = 0.0
        for agent in active_agents:
            mu = agent_expected_returns.get(agent)
            if mu is not None:
                mu_ens += weights[agent] * mu
                mu_w_sum += weights[agent]
        if mu_w_sum > 0:
            mu_ens /= mu_w_sum
        result.ensemble_expected_return = mu_ens

        # --- Ensemble confidence -----------------------------------------------
        conf_ens = abs(p_ens - 0.5) * 2.0
        A_ratio = min(abs(consensus_A) / max(cfg.A_target, 1e-6), 1.0)
        conf_ens_final = max(0.0, min(1.0, conf_ens * A_ratio))
        result.ensemble_confidence = conf_ens_final

        # --- Action policy (three gates) ---------------------------------------
        # 1. Edge gate
        if p_ens > cfg.p_buy:
            rgos_action = "buy"
            result.edge_gate_passed = True
        elif p_ens < cfg.p_sell:
            rgos_action = "sell"
            result.edge_gate_passed = True
        else:
            rgos_action = "hold"
            result.edge_gate_passed = False

        # 2. Magnitude gate
        result.magnitude_gate_passed = abs(mu_ens) > cfg.mu_min

        # 3. Independence gate
        result.independence_gate_passed = abs(consensus_A) > cfg.A_min

        # All gates must pass
        if not (result.edge_gate_passed and result.magnitude_gate_passed
                and result.independence_gate_passed):
            rgos_action = "hold"

        result.rgos_action = rgos_action

        # --- Backward-compatible PM vote mapping -------------------------------
        for agent in active_agents:
            p_cal = agent_cal_probs[agent]
            if p_cal > cfg.vote_buy:
                result.calibrated_votes[agent] = "BUY"
            elif p_cal < cfg.vote_sell:
                result.calibrated_votes[agent] = "SELL"
            else:
                result.calibrated_votes[agent] = "HOLD"
            result.calibrated_confs[agent] = abs(p_cal - 0.5) * 2.0

        # Check PM gate: RGOS action needs 2+ agents voting same direction with conf > 0.6
        if rgos_action == "buy":
            agreeing = [
                a for a in active_agents
                if result.calibrated_votes.get(a) == "BUY"
                and result.calibrated_confs.get(a, 0) > 0.6
            ]
            result.pm_gate_passed = len(agreeing) >= 2
        elif rgos_action == "sell":
            agreeing = [
                a for a in active_agents
                if result.calibrated_votes.get(a) == "SELL"
                and result.calibrated_confs.get(a, 0) > 0.6
            ]
            result.pm_gate_passed = len(agreeing) >= 2
        else:
            result.pm_gate_passed = False

        # --- Final action: RGOS + PM gate --------------------------------------
        if rgos_action in ("buy", "sell") and result.pm_gate_passed:
            result.final_action = rgos_action
            result.final_confidence = conf_ens_final
        else:
            result.final_action = "hold"
            result.final_confidence = conf_ens_final

        logger.info(
            "RGOS ensemble: p=%.3f mu=%.5f A=%.3f conf=%.3f "
            "rgos=%s pm_gate=%s final=%s",
            p_ens, mu_ens, consensus_A, conf_ens_final,
            rgos_action, result.pm_gate_passed, result.final_action,
        )

        return result
