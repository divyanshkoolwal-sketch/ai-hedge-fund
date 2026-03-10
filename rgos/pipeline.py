"""RGOS pipeline - orchestrates calibration, regime, weights, correlation, ensemble."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any

from agents.base_agent import AgentOutput
from rgos.calibration import CalibrationManager
from rgos.config import RGOSConfig
from rgos.correlation import CorrelationTracker
from rgos.ensemble import EnsembleForecaster, EnsembleResult
from rgos.math_utils import (
    direction_prob_from_signal,
    expected_return_from_prob,
)
from rgos.persistence import RGOSPersistence
from rgos.regime import RegimeDetector
from rgos.weights import OnlineWeightLearner
from storage.database import Database

logger = logging.getLogger(__name__)


class RGOSPipeline:
    """Top-level orchestrator for the Regime-Gated Online Stacking layer.

    Sits between the analysis agents and the Portfolio Manager, calibrating
    probabilities, detecting regimes, learning weights, and producing an
    ensemble forecast that is backward-compatible with the existing PM gate.
    """

    def __init__(
        self,
        config: RGOSConfig | None = None,
        db: Database | None = None,
    ) -> None:
        self._config = config or RGOSConfig()
        self._regime = RegimeDetector(self._config)
        self._calibration = CalibrationManager(self._config)
        self._weights = OnlineWeightLearner(self._config)
        self._correlation = CorrelationTracker(self._config)
        self._ensemble = EnsembleForecaster(self._config)
        self._persistence: RGOSPersistence | None = None

        if db is not None:
            self._persistence = RGOSPersistence(db)
            self._load_state()

    # --- Main entry point -----------------------------------------------------

    def process(
        self,
        symbol: str,
        agent_outputs: list[AgentOutput],
        quant_features: dict[str, Any],
        run_date: str | None = None,
    ) -> EnsembleResult:
        """Run the full RGOS pipeline for one symbol.

        Args:
            symbol: Ticker symbol.
            agent_outputs: Outputs from the 4 analysis agents.
            quant_features: Dict with volatility_20d, price_vs_sma50, etc.
            run_date: Date string YYYY-MM-DD (defaults to today).

        Returns:
            EnsembleResult with ensemble forecast and backward-compatible action.
        """
        if run_date is None:
            run_date = date.today().isoformat()

        horizon = self._config.horizon_days
        cfg = self._config

        # Filter to analysis agents only (exclude PM, Risk)
        analysis_outputs = [
            o for o in agent_outputs if o.agent_name in cfg.agent_names
        ]

        if not analysis_outputs:
            logger.warning("No analysis agent outputs for %s", symbol)
            return EnsembleResult()

        # 1. Convert agent outputs to direction probabilities
        agent_probs_raw: dict[str, float] = {}
        agent_expected_returns: dict[str, float | None] = {}
        for output in analysis_outputs:
            # Use existing direction_prob_raw if set, else derive from signal
            prob = getattr(output, "direction_prob_raw", None)
            if prob is None:
                prob = direction_prob_from_signal(output.signal.value, output.confidence)
            agent_probs_raw[output.agent_name] = prob

            # Expected return
            er = getattr(output, "expected_return_raw", None)
            if er is None:
                vol = quant_features.get("volatility_20d")
                er = expected_return_from_prob(prob, vol, cfg.k_expected_return, horizon)
            agent_expected_returns[output.agent_name] = er

        # 2. Detect regime
        regime_id = self._regime.get_regime(symbol, quant_features)

        # 3. Calibrate probabilities
        agent_probs_cal: dict[str, float] = {}
        cal_statuses: dict[str, str] = {}
        for agent, prob_raw in agent_probs_raw.items():
            prob_cal, status = self._calibration.calibrate(agent, horizon, prob_raw)
            agent_probs_cal[agent] = prob_cal
            cal_statuses[agent] = status

        # 4. Get regime weights
        weights = self._weights.get_weights(regime_id, horizon)
        # Only include active agents
        active_agents = list(agent_probs_cal.keys())
        active_weights = {a: weights.get(a, 1.0 / len(active_agents)) for a in active_agents}
        # Renormalize
        w_sum = sum(active_weights.values())
        if w_sum > 0:
            active_weights = {a: w / w_sum for a, w in active_weights.items()}

        # 5. Record signals for correlation tracking
        self._correlation.record_signals(symbol, horizon, agent_probs_cal)

        # 6. Compute consensus strength A
        consensus_A = self._correlation.compute_consensus_strength(
            symbol, horizon, active_weights, agent_probs_cal,
        )

        # 7. Compute calibrated expected returns
        cal_expected_returns: dict[str, float | None] = {}
        for agent in active_agents:
            vol = quant_features.get("volatility_20d")
            cal_expected_returns[agent] = expected_return_from_prob(
                agent_probs_cal[agent], vol, cfg.k_expected_return, horizon,
            )

        # 8. Ensemble forecast + action policy
        result = self._ensemble.compute(
            agent_cal_probs=agent_probs_cal,
            agent_expected_returns=cal_expected_returns,
            weights=active_weights,
            consensus_A=consensus_A,
            regime_id=regime_id,
        )

        # 9. Persist predictions
        if self._persistence:
            for output in analysis_outputs:
                agent = output.agent_name
                self._persistence.save_prediction(
                    date=run_date,
                    symbol=symbol,
                    horizon=horizon,
                    agent_name=agent,
                    direction_prob_raw=agent_probs_raw.get(agent),
                    direction_prob_cal=agent_probs_cal.get(agent),
                    expected_return_raw=agent_expected_returns.get(agent),
                    uncertainty_raw=getattr(output, "uncertainty_raw", None),
                    agent_signal_original=output.signal.value,
                    agent_conf_original=output.confidence,
                    regime_id=regime_id,
                    calibration_status=cal_statuses.get(agent, "ok"),
                )

            # Save correlation matrix
            corr_data = self._correlation.serialize_matrix(symbol, horizon)
            if corr_data:
                self._persistence.save_correlation(run_date, horizon, symbol, corr_data)

        logger.info(
            "RGOS %s: regime=%s p_ens=%.3f final=%s conf=%.3f",
            symbol, regime_id, result.ensemble_prob,
            result.final_action, result.final_confidence,
        )

        return result

    # --- Label maturation + weight update ------------------------------------

    def mature_labels(
        self,
        current_date: str,
        get_price_fn: Any = None,
    ) -> int:
        """Check for predictions that have matured and update weights.

        Args:
            current_date: Today's date YYYY-MM-DD.
            get_price_fn: Callable(symbol, date_str) -> float or None.
                         Used to compute realized returns.

        Returns:
            Number of labels computed.
        """
        if not self._persistence:
            return 0

        horizon = self._config.horizon_days
        pending = self._persistence.get_pending_labels(horizon, current_date)
        count = 0

        for item in pending:
            pred_date = item["date"]
            symbol = item["symbol"]

            if get_price_fn is None:
                continue

            # Get prices
            try:
                price_at_pred = get_price_fn(symbol, pred_date)
                price_at_eval = get_price_fn(symbol, current_date)
            except Exception:
                continue

            if price_at_pred is None or price_at_eval is None or price_at_pred <= 0:
                continue

            realized_return = (price_at_eval - price_at_pred) / price_at_pred
            y_label = 1 if realized_return > 0 else 0

            self._persistence.save_outcome(
                date=pred_date,
                symbol=symbol,
                horizon=horizon,
                realized_return=realized_return,
                y_label=y_label,
            )

            # Update weights for this prediction
            preds = self._persistence.get_predictions_for_weight_update(
                pred_date, symbol, horizon,
            )
            if preds:
                regime_id = preds[0]["regime_id"]
                agent_probs = {
                    p["agent_name"]: p["prob_cal"]
                    for p in preds
                    if p["prob_cal"] is not None
                }
                if agent_probs:
                    updated = self._weights.update(regime_id, horizon, agent_probs, y_label)
                    self._persistence.save_weights(regime_id, horizon, updated)

            count += 1

        logger.info("Matured %d labels for horizon=%d", count, horizon)
        return count

    # --- Calibrator refit ----------------------------------------------------

    def refit_calibrators(self) -> dict[str, Any]:
        """Refit calibration models for all agents using accumulated data.

        Returns metrics per agent.
        """
        if not self._persistence:
            return {}

        horizon = self._config.horizon_days
        results = {}

        for agent_name in self._config.agent_names:
            data = self._persistence.get_predictions_for_calibration(
                agent_name, horizon,
            )
            if not data:
                results[agent_name] = {"status": "no_data"}
                continue

            probs = [d["prob_raw"] for d in data]
            labels = [d["label"] for d in data]

            metrics = self._calibration.fit_calibrator(agent_name, horizon, probs, labels)
            results[agent_name] = metrics.to_dict()

            # Persist model
            cal = self._calibration.get_calibrator(agent_name, horizon)
            if cal.is_fitted:
                blob = cal.serialize()
                self._persistence.save_calibration_model(
                    agent_name, horizon, blob, metrics.to_dict(),
                )

        logger.info("Calibrator refit complete: %s", results)
        return results

    # --- State management ----------------------------------------------------

    def _load_state(self) -> None:
        """Load persisted state (weights, calibrators) from DB."""
        if not self._persistence:
            return

        # Load weights
        try:
            all_w = self._persistence.load_all_weights()
            self._weights.load_all_weights(all_w)
            logger.info("Loaded %d regime weight sets", len(all_w))
        except Exception as exc:
            logger.warning("Failed to load weights: %s", exc)

        # Load calibrators
        try:
            blobs = self._persistence.load_calibration_models()
            self._calibration.load_from_blobs(blobs)
            logger.info("Loaded %d calibration models", len(blobs))
        except Exception as exc:
            logger.warning("Failed to load calibrators: %s", exc)
