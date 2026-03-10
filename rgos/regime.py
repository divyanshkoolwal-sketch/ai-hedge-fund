"""Regime detection from market/symbol features (deterministic, no LLM)."""

from __future__ import annotations

import logging
from typing import Any

from rgos.config import RGOSConfig

logger = logging.getLogger(__name__)


class RegimeDetector:
    """Deterministic regime classification from quantitative features.

    Regime is a string like "MED_ABOVE_UP_HIGH" composed of:
        vol_bucket:       LOW | MED | HIGH
        trend_bucket:     ABOVE_UP | ABOVE_DOWN | BELOW_UP | BELOW_DOWN
        liquidity_bucket: LOW | HIGH
    """

    def __init__(self, config: RGOSConfig) -> None:
        self._config = config

    def get_regime(self, symbol: str, quant_features: dict[str, Any]) -> str:
        """Classify current regime from quant features.

        Expected keys in quant_features:
            - volatility_20d (float or None)
            - price_vs_sma50 (float or None)  -> above/below
            - sma_50 (float or None)          -> for slope, need previous
            - current_price (float)
            - avg_volume_20d (int or None)
            - volume_ratio (float or None)

        If features are missing, defaults to MED/ABOVE_UP/HIGH (neutral).
        """
        vol_bucket = self._classify_volatility(quant_features)
        trend_bucket = self._classify_trend(quant_features)
        liquidity_bucket = self._classify_liquidity(quant_features)

        regime_id = f"{vol_bucket}_{trend_bucket}_{liquidity_bucket}"
        logger.debug("Regime for %s: %s", symbol, regime_id)
        return regime_id

    def _classify_volatility(self, features: dict[str, Any]) -> str:
        """Classify realized volatility into LOW/MED/HIGH."""
        vol = features.get("volatility_20d")
        if vol is None:
            return "MED"
        if vol < self._config.vol_low:
            return "LOW"
        if vol > self._config.vol_high:
            return "HIGH"
        return "MED"

    def _classify_trend(self, features: dict[str, Any]) -> str:
        """Classify trend: price vs SMA50 (ABOVE/BELOW) + slope direction (UP/DOWN).

        For slope, we use price_vs_sma50: if positive and current_price > sma_50
        we check the sign of price_vs_sma20 vs price_vs_sma50 as a proxy.
        Simplification: use sign of return_20d as slope proxy.
        """
        price_vs_sma50 = features.get("price_vs_sma50")
        if price_vs_sma50 is None:
            return "ABOVE_UP"  # neutral default

        above_below = "ABOVE" if price_vs_sma50 >= 0 else "BELOW"

        # Use 20-day return as a proxy for SMA50 slope direction
        ret_20d = features.get("return_20d")
        if ret_20d is not None:
            slope = "UP" if ret_20d >= 0 else "DOWN"
        else:
            slope = "UP"  # default

        return f"{above_below}_{slope}"

    def _classify_liquidity(self, features: dict[str, Any]) -> str:
        """Classify liquidity from volume metrics."""
        volume_ratio = features.get("volume_ratio")
        if volume_ratio is None:
            return "HIGH"  # default
        return "HIGH" if volume_ratio >= self._config.volume_ratio_high else "LOW"

    @staticmethod
    def all_possible_regimes() -> list[str]:
        """Return all possible regime IDs for initialization."""
        vol_buckets = ["LOW", "MED", "HIGH"]
        trend_buckets = ["ABOVE_UP", "ABOVE_DOWN", "BELOW_UP", "BELOW_DOWN"]
        liq_buckets = ["LOW", "HIGH"]
        regimes = []
        for v in vol_buckets:
            for t in trend_buckets:
                for l in liq_buckets:
                    regimes.append(f"{v}_{t}_{l}")
        return regimes
