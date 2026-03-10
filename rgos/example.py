#!/usr/bin/env python3
"""Minimal runnable RGOS example.

Demonstrates:
  1. Creating agent outputs
  2. Running the RGOS pipeline
  3. Inspecting the ensemble result

Usage:
    python -m rgos.example
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.base_agent import AgentOutput, Signal
from rgos.config import RGOSConfig
from rgos.pipeline import RGOSPipeline


def main():
    print("=" * 60)
    print("RGOS Example - Single-day pipeline run")
    print("=" * 60)

    # 1. Configure RGOS
    config = RGOSConfig(
        horizon_days=5,
        eta=0.25,
        p_buy=0.55,
        p_sell=0.45,
    )

    # 2. Create pipeline (no DB for this example)
    rgos = RGOSPipeline(config=config)

    # 3. Simulate agent outputs
    agent_outputs = [
        AgentOutput(
            agent_name="QuantitativeAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.75,
            reasoning="RSI=35 (oversold), price above SMA20 by 2%, strong volume",
        ),
        AgentOutput(
            agent_name="SECFilingAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.65,
            reasoning="10-K shows 12% revenue growth, strong cash position",
        ),
        AgentOutput(
            agent_name="EarningsCallAgent",
            symbol="AAPL",
            signal=Signal.NEUTRAL,
            confidence=0.50,
            reasoning="Mixed guidance, management cautious on macro",
        ),
        AgentOutput(
            agent_name="SentimentAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.70,
            reasoning="Positive analyst upgrades, product launch excitement",
        ),
    ]

    # 4. Quant features from the market data
    quant_features = {
        "current_price": 178.50,
        "volatility_20d": 0.22,
        "price_vs_sma50": 0.04,
        "price_vs_sma20": 0.02,
        "return_20d": 0.05,
        "return_5d": 0.01,
        "rsi_14": 35.0,
        "volume_ratio": 1.3,
        "avg_volume_20d": 50_000_000,
    }

    # 5. Run RGOS pipeline
    result = rgos.process(
        symbol="AAPL",
        agent_outputs=agent_outputs,
        quant_features=quant_features,
        run_date="2024-06-15",
    )

    # 6. Print results
    print("\n--- Input Summary ---")
    for out in agent_outputs:
        prob = result.agent_probs_calibrated.get(out.agent_name, "?")
        vote = result.calibrated_votes.get(out.agent_name, "?")
        print(f"  {out.agent_name:25s}  signal={out.signal.value:8s}  "
              f"conf={out.confidence:.2f}  cal_prob={prob}  vote={vote}")

    print(f"\n--- Regime ---")
    print(f"  Regime ID: {result.regime_id}")

    print(f"\n--- Weights ---")
    for agent, w in result.weights_used.items():
        print(f"  {agent:25s}  w={w:.4f}")

    print(f"\n--- Ensemble ---")
    print(f"  P(return > 0):       {result.ensemble_prob:.4f}")
    print(f"  E[return]:           {result.ensemble_expected_return:.6f}")
    print(f"  Consensus A:         {result.consensus_A:.4f}")
    print(f"  Ensemble confidence: {result.ensemble_confidence:.4f}")

    print(f"\n--- Gates ---")
    print(f"  Edge gate (p_ens > {config.p_buy} or < {config.p_sell}): "
          f"{'PASS' if result.edge_gate_passed else 'FAIL'}")
    print(f"  Magnitude gate (|mu| > {config.mu_min}): "
          f"{'PASS' if result.magnitude_gate_passed else 'FAIL'}")
    print(f"  Independence gate (|A| > {config.A_min}): "
          f"{'PASS' if result.independence_gate_passed else 'FAIL'}")
    print(f"  PM compat gate (2+ agents agree): "
          f"{'PASS' if result.pm_gate_passed else 'FAIL'}")

    print(f"\n--- Decision ---")
    print(f"  RGOS action:  {result.rgos_action.upper()}")
    print(f"  Final action: {result.final_action.upper()}")
    print(f"  Final conf:   {result.final_confidence:.4f}")

    print(f"\n--- Full result (JSON) ---")
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
