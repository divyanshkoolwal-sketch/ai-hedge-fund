"""Numerically stable math helpers for RGOS."""

from __future__ import annotations

import math


def safe_sigmoid(x: float) -> float:
    """Numerically stable sigmoid: 1 / (1 + exp(-x))."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def safe_logit(p: float, eps: float = 1e-6) -> float:
    """Logit with probability clamping: log(p / (1-p))."""
    p = max(eps, min(1.0 - eps, p))
    return math.log(p / (1.0 - p))


def clip_logit(x: float, max_val: float = 4.0) -> float:
    """Clip a logit value to [-max_val, max_val]."""
    return max(-max_val, min(max_val, x))


def safe_log(x: float, eps: float = 1e-15) -> float:
    """Log with floor to avoid -inf."""
    return math.log(max(eps, x))


def direction_prob_from_signal(signal: str, confidence: float) -> float:
    """Convert categorical signal + confidence to P(return > 0).

    Rules from spec:
        buy  => 0.5 + 0.5 * confidence
        sell => 0.5 - 0.5 * confidence
        hold / neutral => 0.5
    """
    confidence = max(0.0, min(1.0, confidence))
    s = signal.upper()
    if s in ("BULLISH", "BUY"):
        return 0.5 + 0.5 * confidence
    elif s in ("BEARISH", "SELL"):
        return 0.5 - 0.5 * confidence
    return 0.5


def expected_return_from_prob(
    direction_prob: float,
    volatility_20d: float | None,
    k: float = 2.0,
    horizon_days: int = 5,
) -> float | None:
    """Approximate expected return from direction probability.

    E[r] = (p - 0.5) * k * (vol_20d / sqrt(252)) * sqrt(horizon)
    """
    if volatility_20d is None or volatility_20d <= 0:
        return None
    daily_vol = volatility_20d / math.sqrt(252)
    horizon_vol = daily_vol * math.sqrt(horizon_days)
    return (direction_prob - 0.5) * k * horizon_vol
