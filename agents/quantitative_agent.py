"""Quantitative analysis agent - financial ratios and technicals via pandas + LLM synthesis."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from agents.base_agent import AgentOutput, BaseAgent, Signal
from utils.formatters import format_pct
from utils.llm import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a quantitative analyst at a hedge fund. You analyze financial metrics and technical indicators to determine if a stock is a buy, sell, or hold.

You must respond with valid JSON only (no markdown, no explanation outside JSON):
{
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": 0.0 to 1.0,
  "reasoning": "Brief explanation of your quantitative analysis"
}"""


class QuantitativeAgent(BaseAgent):
    """Computes financial metrics with pandas, uses LLM for final synthesis."""

    name = "QuantitativeAgent"

    def __init__(self, llm: LLMClient) -> None:
        super().__init__()
        self._llm = llm

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        bars: pd.DataFrame | None = data.get("bars")
        if bars is None or bars.empty:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning="No price data available for quantitative analysis.",
            )

        metrics = self._compute_metrics(bars)

        user_prompt = f"""Analyze {symbol} based on these quantitative metrics:

{self._format_metrics(metrics)}

Current price: ${metrics.get('current_price', 'N/A')}

Based on these metrics, provide your signal (BULLISH/BEARISH/NEUTRAL), confidence (0-1), and reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal(result["signal"]),
                confidence=float(result["confidence"]),
                reasoning=result["reasoning"],
                data=metrics,
            )
        except Exception as exc:
            self.logger.error("LLM synthesis failed: %s", exc)
            return self._fallback_analysis(symbol, metrics)

    def _compute_metrics(self, bars: pd.DataFrame) -> dict[str, Any]:
        """Compute all quantitative metrics from price bars."""
        close = bars["close"].astype(float)
        volume = bars["volume"].astype(float)

        metrics: dict[str, Any] = {}

        # Current price
        metrics["current_price"] = round(float(close.iloc[-1]), 2)

        # Returns
        metrics["return_1d"] = round(float(close.pct_change().iloc[-1]), 4)
        metrics["return_5d"] = round(float(close.iloc[-1] / close.iloc[-5] - 1), 4) if len(close) >= 5 else None
        metrics["return_20d"] = round(float(close.iloc[-1] / close.iloc[-20] - 1), 4) if len(close) >= 20 else None
        metrics["return_60d"] = round(float(close.iloc[-1] / close.iloc[-60] - 1), 4) if len(close) >= 60 else None

        # Simple Moving Averages
        if len(close) >= 20:
            metrics["sma_20"] = round(float(close.rolling(20).mean().iloc[-1]), 2)
        if len(close) >= 50:
            metrics["sma_50"] = round(float(close.rolling(50).mean().iloc[-1]), 2)

        # Price vs SMAs
        if "sma_20" in metrics:
            metrics["price_vs_sma20"] = round(float(close.iloc[-1] / metrics["sma_20"] - 1), 4)
        if "sma_50" in metrics:
            metrics["price_vs_sma50"] = round(float(close.iloc[-1] / metrics["sma_50"] - 1), 4)

        # RSI (14-period)
        metrics["rsi_14"] = round(self._compute_rsi(close, 14), 2)

        # Volatility (20-day annualized)
        daily_returns = close.pct_change().dropna()
        if len(daily_returns) >= 20:
            metrics["volatility_20d"] = round(float(daily_returns.tail(20).std() * (252 ** 0.5)), 4)

        # Volume analysis
        if len(volume) >= 20:
            avg_vol = float(volume.rolling(20).mean().iloc[-1])
            metrics["avg_volume_20d"] = int(avg_vol)
            metrics["volume_ratio"] = round(float(volume.iloc[-1] / avg_vol), 2) if avg_vol > 0 else None

        # 52-week high/low (approximate from available data)
        metrics["high_in_period"] = round(float(close.max()), 2)
        metrics["low_in_period"] = round(float(close.min()), 2)
        metrics["pct_from_high"] = round(float(close.iloc[-1] / close.max() - 1), 4)

        return metrics

    @staticmethod
    def _compute_rsi(prices: pd.Series, period: int = 14) -> float:
        """Compute RSI indicator."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        val = rsi.iloc[-1]
        return float(val) if pd.notna(val) else 50.0

    @staticmethod
    def _format_metrics(metrics: dict[str, Any]) -> str:
        """Format metrics dict into a readable string for the LLM."""
        lines = []
        for k, v in metrics.items():
            if v is None:
                continue
            if "return" in k or "pct" in k or "volatility" in k or "vs_sma" in k:
                lines.append(f"  {k}: {format_pct(v)}")
            else:
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def _fallback_analysis(self, symbol: str, metrics: dict[str, Any]) -> AgentOutput:
        """Simple rule-based fallback when LLM fails."""
        rsi = metrics.get("rsi_14", 50)
        price_vs_sma20 = metrics.get("price_vs_sma20", 0)

        if rsi < 30 and price_vs_sma20 < -0.05:
            signal, confidence = Signal.BULLISH, 0.5  # Oversold
        elif rsi > 70 and price_vs_sma20 > 0.05:
            signal, confidence = Signal.BEARISH, 0.5  # Overbought
        else:
            signal, confidence = Signal.NEUTRAL, 0.3

        return AgentOutput(
            agent_name=self.name,
            symbol=symbol,
            signal=signal,
            confidence=confidence,
            reasoning=f"Fallback: RSI={rsi}, price vs SMA20={format_pct(price_vs_sma20)}",
            data=metrics,
        )
