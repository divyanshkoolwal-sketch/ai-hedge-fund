#!/usr/bin/env python3
"""Backtest harness for the RGOS ensemble layer.

Generates synthetic price data and mocked agent outputs, runs the
RGOS pipeline day-by-day, and reports how weights/calibration evolve.

Usage:
    python -m rgos.backtest
    python -m rgos.backtest --days 200 --symbols AAPL MSFT
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.base_agent import AgentOutput, Signal
from rgos.config import RGOSConfig
from rgos.ensemble import EnsembleResult
from rgos.math_utils import direction_prob_from_signal
from rgos.pipeline import RGOSPipeline


@dataclass
class DayData:
    date: str
    close: float
    vol_20d: float
    return_20d: float
    price_vs_sma50: float
    volume_ratio: float


def generate_prices(n_days: int, seed: int = 42) -> list[DayData]:
    """Generate synthetic daily price data with trends and vol regimes."""
    rng = random.Random(seed)
    price = 150.0
    prices = []
    closes = []

    for d in range(n_days):
        # Regime shifts every ~50 days
        regime_phase = (d // 50) % 3
        if regime_phase == 0:
            drift, vol = 0.001, 0.015   # low vol uptrend
        elif regime_phase == 1:
            drift, vol = -0.0005, 0.025  # med vol downtrend
        else:
            drift, vol = 0.0, 0.035      # high vol sideways

        ret = drift + rng.gauss(0, vol)
        price *= (1 + ret)
        closes.append(price)

        # Compute rolling features
        if d >= 20:
            vol_20d = _rolling_vol(closes[-20:])
            return_20d = closes[-1] / closes[-20] - 1
        else:
            vol_20d = vol * math.sqrt(252)
            return_20d = 0.0

        sma50 = sum(closes[max(0, d - 49):d + 1]) / min(d + 1, 50)
        price_vs_sma50 = price / sma50 - 1

        date_str = f"2024-{(d // 30) + 1:02d}-{(d % 30) + 1:02d}"

        prices.append(DayData(
            date=date_str,
            close=price,
            vol_20d=vol_20d,
            return_20d=return_20d,
            price_vs_sma50=price_vs_sma50,
            volume_ratio=0.8 + rng.random() * 0.8,
        ))

    return prices


def _rolling_vol(closes: list[float]) -> float:
    if len(closes) < 2:
        return 0.2
    rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(252)


def mock_agent_outputs(
    symbol: str,
    future_return: float,
    rng: random.Random,
) -> list[AgentOutput]:
    """Generate mocked agent outputs with varying accuracy.

    QuantitativeAgent: most accurate (sees price data)
    SECFilingAgent:    moderately accurate
    EarningsCallAgent: noisy
    SentimentAgent:    somewhat accurate but noisy
    """
    agents = [
        ("QuantitativeAgent", 0.6),   # 60% signal accuracy
        ("SECFilingAgent", 0.55),
        ("EarningsCallAgent", 0.45),
        ("SentimentAgent", 0.52),
    ]

    outputs = []
    for agent_name, accuracy in agents:
        # Agent's guess: correct with probability = accuracy
        if rng.random() < accuracy:
            correct_signal = Signal.BULLISH if future_return > 0 else Signal.BEARISH
        else:
            correct_signal = Signal.BEARISH if future_return > 0 else Signal.BULLISH

        # Add some holds
        if abs(future_return) < 0.005 and rng.random() < 0.3:
            correct_signal = Signal.NEUTRAL

        confidence = 0.4 + rng.random() * 0.5  # 0.4 to 0.9

        outputs.append(AgentOutput(
            agent_name=agent_name,
            symbol=symbol,
            signal=correct_signal,
            confidence=round(confidence, 2),
            reasoning=f"Mock {agent_name} signal",
        ))

    return outputs


def run_backtest(
    symbols: list[str],
    n_days: int = 150,
    horizon: int = 5,
    seed: int = 42,
) -> dict:
    """Run a full backtest and return summary statistics."""
    config = RGOSConfig(horizon_days=horizon)
    rgos = RGOSPipeline(config=config)

    rng = random.Random(seed)
    all_prices = {sym: generate_prices(n_days, seed=seed + i)
                  for i, sym in enumerate(symbols)}

    results = {
        "total_predictions": 0,
        "correct_predictions": 0,
        "actions": {"buy": 0, "sell": 0, "hold": 0},
        "weight_history": [],
    }

    for day_idx in range(horizon, n_days - horizon):
        for sym in symbols:
            prices = all_prices[sym]
            today = prices[day_idx]
            future = prices[day_idx + horizon]
            future_return = (future.close - today.close) / today.close

            # Generate agent outputs
            outputs = mock_agent_outputs(sym, future_return, rng)

            # Quant features
            features = {
                "volatility_20d": today.vol_20d,
                "price_vs_sma50": today.price_vs_sma50,
                "return_20d": today.return_20d,
                "volume_ratio": today.volume_ratio,
            }

            # Run RGOS
            result = rgos.process(sym, outputs, features, run_date=today.date)

            results["total_predictions"] += 1
            results["actions"][result.final_action] += 1

            # Check if prediction was correct
            if result.final_action == "buy" and future_return > 0:
                results["correct_predictions"] += 1
            elif result.final_action == "sell" and future_return < 0:
                results["correct_predictions"] += 1
            elif result.final_action == "hold":
                pass  # Don't count holds

        # Snapshot weights periodically
        if day_idx % 20 == 0:
            w = rgos._weights.get_all_weights()
            results["weight_history"].append({
                "day": day_idx,
                "weights": {str(k): {a: round(v, 4) for a, v in ws.items()}
                            for k, ws in w.items()},
            })

    # Accuracy (excluding holds)
    directional = results["actions"]["buy"] + results["actions"]["sell"]
    if directional > 0:
        results["directional_accuracy"] = results["correct_predictions"] / directional
    else:
        results["directional_accuracy"] = 0.0

    return results


def main():
    parser = argparse.ArgumentParser(description="RGOS Backtest")
    parser.add_argument("--days", type=int, default=150, help="Number of trading days")
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Running RGOS backtest: {args.days} days, {args.symbols}, horizon={args.horizon}d")
    print("=" * 60)

    results = run_backtest(args.symbols, args.days, args.horizon, args.seed)

    print(f"\nTotal predictions:     {results['total_predictions']}")
    print(f"Actions:               {results['actions']}")
    print(f"Correct directional:   {results['correct_predictions']}")
    print(f"Directional accuracy:  {results['directional_accuracy']:.1%}")

    if results["weight_history"]:
        print("\nWeight evolution (last snapshot):")
        last = results["weight_history"][-1]
        for regime, weights in last["weights"].items():
            print(f"  {regime}: {weights}")


if __name__ == "__main__":
    main()
