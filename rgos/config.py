"""RGOS configuration with sane defaults."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RGOSConfig:
    """All tuneable parameters for the RGOS pipeline.

    Every value has a sensible default. Override via constructor kwargs.
    """

    # Forecast horizon in trading days
    horizon_days: int = 5

    # --- Online weight learning -----------------------------------------------
    eta: float = 0.25                    # Multiplicative-weights learning rate
    min_w: float = 0.02                  # Floor per agent before renormalization

    # --- Correlation / consensus ----------------------------------------------
    corr_window: int = 60               # Rolling window (trading days) for signal corr
    shrinkage_lambda: float = 0.5       # Shrinkage toward identity for sparse corr

    # --- Ensemble action thresholds -------------------------------------------
    p_buy: float = 0.55                 # Edge gate: p_ens > p_buy ⇒ BUY candidate
    p_sell: float = 0.45                # Edge gate: p_ens < p_sell ⇒ SELL candidate
    mu_min: float = 0.002               # Magnitude gate: |mu_ens| > mu_min
    A_min: float = 0.8                  # Independence gate: A > A_min
    A_target: float = 1.0               # Target consensus for confidence scaling

    # --- Backward-compatible PM vote mapping ----------------------------------
    vote_buy: float = 0.60              # Agent cal prob > vote_buy ⇒ BUY vote
    vote_sell: float = 0.40             # Agent cal prob < vote_sell ⇒ SELL vote

    # --- Numeric stability ----------------------------------------------------
    logit_clip: float = 4.0             # Clip logit values to [-clip, clip]
    prob_eps: float = 1e-6              # Floor/ceiling for probabilities in logit

    # --- Calibration ----------------------------------------------------------
    calibration_min_samples: int = 30   # Min samples to fit a calibrator
    calibration_refit_interval_days: int = 30  # Re-fit calibrators every N days

    # --- Expected return mapping ----------------------------------------------
    k_expected_return: float = 2.0      # Scale constant for direction_prob → E[r]

    # --- Regime detection thresholds ------------------------------------------
    vol_low: float = 0.15               # volatility_20d < vol_low ⇒ LOW
    vol_high: float = 0.35              # volatility_20d > vol_high ⇒ HIGH
    volume_ratio_high: float = 1.5      # volume_ratio > threshold ⇒ HIGH liquidity

    # --- Agent list (analysis agents only; PM and Risk excluded) --------------
    agent_names: list[str] = field(default_factory=lambda: [
        "QuantitativeAgent",
        "SECFilingAgent",
        "EarningsCallAgent",
        "SentimentAgent",
    ])
