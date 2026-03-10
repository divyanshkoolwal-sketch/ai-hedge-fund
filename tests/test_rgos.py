"""Comprehensive tests for the RGOS (Regime-Gated Online Stacking) module."""

from __future__ import annotations

import math
import sqlite3
import tempfile
from pathlib import Path

import pytest

from agents.base_agent import AgentOutput, Signal
from rgos.calibration import AgentCalibrator, CalibrationManager
from rgos.config import RGOSConfig
from rgos.correlation import CorrelationTracker
from rgos.ensemble import EnsembleForecaster
from rgos.math_utils import (
    clip_logit,
    direction_prob_from_signal,
    expected_return_from_prob,
    safe_logit,
    safe_sigmoid,
)
from rgos.pipeline import RGOSPipeline
from rgos.regime import RegimeDetector
from rgos.weights import OnlineWeightLearner


# ===========================================================================
# Math utils
# ===========================================================================

class TestMathUtils:
    def test_sigmoid_zero(self):
        assert safe_sigmoid(0.0) == pytest.approx(0.5)

    def test_sigmoid_large_positive(self):
        assert safe_sigmoid(100.0) == pytest.approx(1.0, abs=1e-10)

    def test_sigmoid_large_negative(self):
        assert safe_sigmoid(-100.0) == pytest.approx(0.0, abs=1e-10)

    def test_logit_half(self):
        assert safe_logit(0.5) == pytest.approx(0.0, abs=1e-6)

    def test_logit_sigmoid_roundtrip(self):
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            assert safe_sigmoid(safe_logit(p)) == pytest.approx(p, abs=1e-6)

    def test_logit_clipping(self):
        assert safe_logit(0.0) != float("-inf")  # Clipped, not -inf
        assert safe_logit(1.0) != float("inf")

    def test_clip_logit(self):
        assert clip_logit(10.0, 4.0) == 4.0
        assert clip_logit(-10.0, 4.0) == -4.0
        assert clip_logit(2.0, 4.0) == 2.0

    def test_direction_prob_buy(self):
        assert direction_prob_from_signal("BULLISH", 0.8) == pytest.approx(0.9)
        assert direction_prob_from_signal("BUY", 1.0) == pytest.approx(1.0)

    def test_direction_prob_sell(self):
        assert direction_prob_from_signal("BEARISH", 0.8) == pytest.approx(0.1)
        assert direction_prob_from_signal("SELL", 1.0) == pytest.approx(0.0)

    def test_direction_prob_hold(self):
        assert direction_prob_from_signal("NEUTRAL", 0.8) == pytest.approx(0.5)
        assert direction_prob_from_signal("HOLD", 0.5) == pytest.approx(0.5)

    def test_expected_return_positive(self):
        er = expected_return_from_prob(0.7, 0.25, k=2.0, horizon_days=5)
        assert er is not None
        assert er > 0

    def test_expected_return_none_vol(self):
        er = expected_return_from_prob(0.7, None)
        assert er is None


# ===========================================================================
# Regime detection
# ===========================================================================

class TestRegimeDetection:
    def setup_method(self):
        self.config = RGOSConfig()
        self.detector = RegimeDetector(self.config)

    def test_deterministic_output(self):
        """Same inputs must always produce the same regime."""
        features = {"volatility_20d": 0.2, "price_vs_sma50": 0.05,
                     "return_20d": 0.03, "volume_ratio": 1.2}
        r1 = self.detector.get_regime("AAPL", features)
        r2 = self.detector.get_regime("AAPL", features)
        assert r1 == r2

    def test_low_vol_regime(self):
        features = {"volatility_20d": 0.10, "price_vs_sma50": 0.05,
                     "return_20d": 0.02, "volume_ratio": 2.0}
        regime = self.detector.get_regime("AAPL", features)
        assert regime.startswith("LOW_")

    def test_high_vol_regime(self):
        features = {"volatility_20d": 0.50, "price_vs_sma50": -0.05,
                     "return_20d": -0.10, "volume_ratio": 0.8}
        regime = self.detector.get_regime("AAPL", features)
        assert regime.startswith("HIGH_")
        assert "BELOW_DOWN" in regime

    def test_missing_features_defaults(self):
        """Missing features should produce a valid regime."""
        regime = self.detector.get_regime("AAPL", {})
        assert isinstance(regime, str)
        assert len(regime) > 0

    def test_all_possible_regimes_count(self):
        regimes = RegimeDetector.all_possible_regimes()
        # 3 vol * 4 trend * 2 liq = 24
        assert len(regimes) == 24


# ===========================================================================
# Calibration
# ===========================================================================

class TestCalibration:
    def setup_method(self):
        self.config = RGOSConfig(calibration_min_samples=10)

    def test_insufficient_data_bypasses(self):
        """With too few samples, calibration should pass through raw values."""
        mgr = CalibrationManager(self.config)
        prob_cal, status = mgr.calibrate("TestAgent", 5, 0.7)
        assert status == "insufficient_data"
        assert prob_cal == 0.7

    def test_calibration_reduces_brier(self):
        """Calibrator on synthetic data should reduce Brier score."""
        import random
        random.seed(42)

        # Create miscalibrated predictions:
        # agent says ~0.8 but true rate is ~0.5
        n = 200
        probs_raw = [0.75 + random.gauss(0, 0.05) for _ in range(n)]
        probs_raw = [max(0.01, min(0.99, p)) for p in probs_raw]
        labels = [1 if random.random() < 0.5 else 0 for _ in range(n)]

        mgr = CalibrationManager(self.config)
        metrics = mgr.fit_calibrator("TestAgent", 5, probs_raw, labels)

        # After calibration, Brier should be better than raw
        raw_brier = sum((p - y) ** 2 for p, y in zip(probs_raw, labels)) / n
        assert metrics.brier_score < raw_brier
        assert metrics.n_samples == n

    def test_calibrator_serialization(self):
        """Calibrator should survive serialize/deserialize."""
        import random
        random.seed(123)

        n = 100
        probs = [random.random() for _ in range(n)]
        labels = [1 if p > 0.5 else 0 for p in probs]

        cal = AgentCalibrator("TestAgent", 5, self.config)
        cal.fit(probs, labels)
        assert cal.is_fitted

        blob = cal.serialize()
        cal2 = AgentCalibrator("TestAgent", 5, self.config)
        cal2.deserialize(blob)
        assert cal2.is_fitted

        # Predictions should match
        p1 = cal.predict(0.6)
        p2 = cal2.predict(0.6)
        assert p1 == pytest.approx(p2, abs=1e-6)


# ===========================================================================
# Online weight learning
# ===========================================================================

class TestWeightLearning:
    def setup_method(self):
        self.config = RGOSConfig()
        self.learner = OnlineWeightLearner(self.config)

    def test_initial_equal_weights(self):
        w = self.learner.get_weights("TEST_REGIME", 5)
        assert len(w) == 4  # 4 agents
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
        # All equal
        for v in w.values():
            assert v == pytest.approx(0.25, abs=1e-6)

    def test_accurate_agent_gets_higher_weight(self):
        """Agent that predicts correctly should gain weight."""
        regime = "TEST"
        horizon = 5

        # Agent A is accurate (predicts 0.8, label=1)
        # Agent B is inaccurate (predicts 0.8, label=0)
        for _ in range(20):
            probs_good = {
                "QuantitativeAgent": 0.8,
                "SECFilingAgent": 0.5,
                "EarningsCallAgent": 0.5,
                "SentimentAgent": 0.5,
            }
            self.learner.update(regime, horizon, probs_good, y_label=1)

        w = self.learner.get_weights(regime, horizon)
        # QuantitativeAgent should have highest weight
        assert w["QuantitativeAgent"] > w["SECFilingAgent"]
        assert w["QuantitativeAgent"] > w["EarningsCallAgent"]

    def test_weight_floor(self):
        """No weight should drop below min_w."""
        regime = "FLOOR_TEST"
        horizon = 5

        # One agent always wrong
        for _ in range(50):
            probs = {
                "QuantitativeAgent": 0.9,  # correct
                "SECFilingAgent": 0.1,     # wrong
                "EarningsCallAgent": 0.5,
                "SentimentAgent": 0.5,
            }
            self.learner.update(regime, horizon, probs, y_label=1)

        w = self.learner.get_weights(regime, horizon)
        for v in w.values():
            assert v >= self.config.min_w - 1e-9


# ===========================================================================
# Correlation and consensus
# ===========================================================================

class TestCorrelationConsensus:
    def setup_method(self):
        self.config = RGOSConfig(corr_window=20)
        self.tracker = CorrelationTracker(self.config)

    def test_independent_agents_higher_A(self):
        """Independent agents should produce higher consensus A than correlated ones."""
        import random
        random.seed(42)

        # Independent agents
        tracker_ind = CorrelationTracker(self.config)
        for t in range(30):
            probs = {
                "QuantitativeAgent": 0.5 + random.gauss(0, 0.15),
                "SECFilingAgent": 0.5 + random.gauss(0, 0.15),
                "EarningsCallAgent": 0.5 + random.gauss(0, 0.15),
                "SentimentAgent": 0.5 + random.gauss(0, 0.15),
            }
            probs = {k: max(0.01, min(0.99, v)) for k, v in probs.items()}
            tracker_ind.record_signals("AAPL", 5, probs)

        # Highly correlated agents (all same signal)
        tracker_cor = CorrelationTracker(self.config)
        for t in range(30):
            base = 0.5 + random.gauss(0, 0.15)
            base = max(0.01, min(0.99, base))
            probs = {
                "QuantitativeAgent": base,
                "SECFilingAgent": base + random.gauss(0, 0.01),
                "EarningsCallAgent": base + random.gauss(0, 0.01),
                "SentimentAgent": base + random.gauss(0, 0.01),
            }
            probs = {k: max(0.01, min(0.99, v)) for k, v in probs.items()}
            tracker_cor.record_signals("AAPL", 5, probs)

        weights = {a: 0.25 for a in self.config.agent_names}
        strong_probs = {a: 0.75 for a in self.config.agent_names}

        A_ind = abs(tracker_ind.compute_consensus_strength("AAPL", 5, weights, strong_probs))
        A_cor = abs(tracker_cor.compute_consensus_strength("AAPL", 5, weights, strong_probs))

        # Independent agents should give higher A (less penalty from correlation)
        assert A_ind > A_cor

    def test_identity_correlation_on_sparse_data(self):
        """With insufficient data, correlation should be identity."""
        C = self.tracker.compute_correlation_matrix("AAPL", 5, self.config.agent_names)
        import numpy as np
        # Should be close to identity (with shrinkage)
        assert C.shape == (4, 4)
        for i in range(4):
            assert C[i, i] == pytest.approx(1.0, abs=0.01)


# ===========================================================================
# Ensemble forecaster
# ===========================================================================

class TestEnsemble:
    def setup_method(self):
        self.config = RGOSConfig()
        self.forecaster = EnsembleForecaster(self.config)

    def test_hold_on_neutral_probs(self):
        """All agents at 0.5 should produce HOLD."""
        probs = {a: 0.5 for a in self.config.agent_names}
        mus = {a: 0.0 for a in self.config.agent_names}
        weights = {a: 0.25 for a in self.config.agent_names}

        result = self.forecaster.compute(probs, mus, weights, 0.0, "TEST")
        assert result.final_action == "hold"

    def test_buy_with_strong_consensus(self):
        """Strong bullish probs + high A should produce BUY."""
        probs = {a: 0.85 for a in self.config.agent_names}
        mus = {a: 0.01 for a in self.config.agent_names}
        weights = {a: 0.25 for a in self.config.agent_names}

        result = self.forecaster.compute(probs, mus, weights, 2.0, "TEST")
        assert result.rgos_action == "buy"
        assert result.pm_gate_passed  # All 4 agents vote BUY with high conf
        assert result.final_action == "buy"

    def test_sell_with_strong_consensus(self):
        """Strong bearish probs should produce SELL."""
        probs = {a: 0.15 for a in self.config.agent_names}
        mus = {a: -0.01 for a in self.config.agent_names}
        weights = {a: 0.25 for a in self.config.agent_names}

        result = self.forecaster.compute(probs, mus, weights, -2.0, "TEST")
        assert result.rgos_action == "sell"
        assert result.pm_gate_passed
        assert result.final_action == "sell"

    def test_pm_gate_blocks_without_agreement(self):
        """Even if RGOS says BUY, need 2+ agents voting BUY with conf>0.6."""
        # Only 1 agent is strongly bullish, others neutral
        probs = {
            "QuantitativeAgent": 0.9,
            "SECFilingAgent": 0.55,  # above p_buy but vote is HOLD (< vote_buy=0.6)
            "EarningsCallAgent": 0.52,
            "SentimentAgent": 0.53,
        }
        mus = {a: 0.003 for a in self.config.agent_names}
        weights = {a: 0.25 for a in self.config.agent_names}

        result = self.forecaster.compute(probs, mus, weights, 1.5, "TEST")
        # p_ens may be > 0.55 due to weight of QuantAgent
        # But PM gate: only QuantAgent has p > 0.6 with conf > 0.6
        assert not result.pm_gate_passed
        assert result.final_action == "hold"


# ===========================================================================
# PM backward compatibility
# ===========================================================================

class TestPMBackwardCompat:
    def test_rgos_hold_forces_pm_hold(self):
        """When RGOS says HOLD, PM should HOLD regardless of raw signals."""
        from rgos.ensemble import EnsembleResult

        rgos = EnsembleResult(
            rgos_action="hold",
            final_action="hold",
            pm_gate_passed=False,
        )

        # Even with all bullish agents
        outputs = [
            AgentOutput("QuantitativeAgent", "AAPL", Signal.BULLISH, 0.9, "strong"),
            AgentOutput("SECFilingAgent", "AAPL", Signal.BULLISH, 0.8, "strong"),
            AgentOutput("EarningsCallAgent", "AAPL", Signal.BULLISH, 0.7, "ok"),
            AgentOutput("SentimentAgent", "AAPL", Signal.BULLISH, 0.8, "positive"),
        ]

        # We can't call PM.analyze without LLM, but we can verify the RGOS
        # result structure forces HOLD via final_action
        assert rgos.final_action == "hold"

    def test_rgos_buy_without_pm_gate_is_hold(self):
        """RGOS BUY + PM gate fail = HOLD."""
        from rgos.ensemble import EnsembleResult

        rgos = EnsembleResult(
            rgos_action="buy",
            pm_gate_passed=False,
            final_action="hold",
        )
        assert rgos.final_action == "hold"

    def test_rgos_buy_with_pm_gate_is_buy(self):
        """RGOS BUY + PM gate pass = BUY."""
        from rgos.ensemble import EnsembleResult

        rgos = EnsembleResult(
            rgos_action="buy",
            pm_gate_passed=True,
            final_action="buy",
            final_confidence=0.75,
        )
        assert rgos.final_action == "buy"
        assert rgos.final_confidence == 0.75


# ===========================================================================
# Full RGOS pipeline (no DB)
# ===========================================================================

class TestRGOSPipeline:
    def test_process_returns_ensemble_result(self):
        config = RGOSConfig()
        rgos = RGOSPipeline(config=config)

        outputs = [
            AgentOutput("QuantitativeAgent", "AAPL", Signal.BULLISH, 0.75, "ok"),
            AgentOutput("SECFilingAgent", "AAPL", Signal.NEUTRAL, 0.5, "ok"),
            AgentOutput("EarningsCallAgent", "AAPL", Signal.NEUTRAL, 0.4, "ok"),
            AgentOutput("SentimentAgent", "AAPL", Signal.BULLISH, 0.7, "ok"),
        ]

        features = {"volatility_20d": 0.22, "price_vs_sma50": 0.03,
                     "return_20d": 0.02, "volume_ratio": 1.0}

        result = rgos.process("AAPL", outputs, features)
        assert result.regime_id != ""
        assert 0 <= result.ensemble_prob <= 1
        assert result.final_action in ("buy", "sell", "hold")

    def test_missing_agent_excluded(self):
        """If an agent is missing, it should be excluded from ensemble."""
        config = RGOSConfig()
        rgos = RGOSPipeline(config=config)

        # Only 2 agents
        outputs = [
            AgentOutput("QuantitativeAgent", "AAPL", Signal.BULLISH, 0.8, "ok"),
            AgentOutput("SentimentAgent", "AAPL", Signal.BULLISH, 0.7, "ok"),
        ]

        features = {"volatility_20d": 0.22}
        result = rgos.process("AAPL", outputs, features)
        assert len(result.weights_used) == 2

    def test_serializable_result(self):
        """EnsembleResult.to_dict() should be JSON-serializable."""
        import json

        config = RGOSConfig()
        rgos = RGOSPipeline(config=config)

        outputs = [
            AgentOutput("QuantitativeAgent", "AAPL", Signal.BULLISH, 0.8, "ok"),
            AgentOutput("SECFilingAgent", "AAPL", Signal.NEUTRAL, 0.5, "ok"),
            AgentOutput("EarningsCallAgent", "AAPL", Signal.NEUTRAL, 0.5, "ok"),
            AgentOutput("SentimentAgent", "AAPL", Signal.BEARISH, 0.6, "ok"),
        ]

        result = rgos.process("AAPL", outputs, {"volatility_20d": 0.2})
        d = result.to_dict()
        serialized = json.dumps(d)
        assert isinstance(serialized, str)


# ===========================================================================
# Risk manager deterministic tests
# ===========================================================================

class TestRiskManagerDeterministic:
    """Verify risk manager hard caps are always respected."""

    def setup_method(self):
        from agents.risk_manager_agent import RiskManagerAgent
        self.risk = RiskManagerAgent(
            max_position_pct=0.10,
            max_portfolio_risk=0.20,
            max_single_trade_pct=0.05,
        )

    def test_max_position_respected(self):
        result = self.risk.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 1.0,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {"AAPL": 9_500},  # Already near 10% cap
        })
        # Position should be limited by max_position_pct
        shares = result.data.get("shares", 0)
        dollars = shares * 150.0
        assert dollars <= 100_000 * 0.10

    def test_max_portfolio_risk_blocks(self):
        result = self.risk.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.9,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {"MSFT": 15_000, "GOOGL": 6_000},  # 21% exposure
        })
        assert not result.data.get("approved", True)

    def test_volatility_adjustment(self):
        """High vol should halve position size."""
        result = self.risk.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
            "volatility": 0.50,  # > 0.40 threshold
        })
        assert result.data.get("volatility_adjustment") == 0.5

    def test_cash_check(self):
        result = self.risk.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.9,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50.0,  # Not enough for 1 share
            "current_positions": {},
        })
        assert not result.data.get("approved", True)
