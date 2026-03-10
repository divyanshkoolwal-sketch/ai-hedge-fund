"""Portfolio manager agent - synthesizes all agent signals into a final decision.

Supports optional RGOS ensemble layer for calibrated, regime-aware decisions
while preserving backward compatibility with the original 2+ agents >0.6 gate.
"""

from __future__ import annotations

import logging
from typing import Any

from agents.base_agent import AgentOutput, BaseAgent, Signal
from utils.llm import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the chief investment officer of a hedge fund. You receive analysis from four specialized agents and must make the final investment decision.

Agents reporting to you:
1. QuantitativeAgent - Technical indicators and financial metrics
2. SECFilingAgent - Fundamental analysis from SEC filings
3. EarningsCallAgent - Earnings call transcript analysis
4. SentimentAgent - News sentiment analysis

Decision rules you MUST follow:
- At least 2 agents must agree on a directional signal (BULLISH or BEARISH) with confidence > 0.6 for you to act
- If fewer than 2 agents agree with sufficient confidence, default to HOLD
- Weight the agents' confidence scores in your overall confidence
- Consider conflicts between fundamental (SEC/Earnings) and technical (Quant/Sentiment) views

You must respond with valid JSON only (no markdown, no explanation outside JSON):
{
  "action": "buy" | "sell" | "hold",
  "confidence": 0.0 to 1.0,
  "reasoning": "Explanation of your synthesis and decision"
}"""

# Minimum agreement threshold
MIN_AGREEING_AGENTS = 2
MIN_CONFIDENCE = 0.6


class PortfolioManagerAgent(BaseAgent):
    """Orchestrator agent that synthesizes all analysis agent outputs."""

    name = "PortfolioManagerAgent"

    def __init__(self, llm: LLMClient) -> None:
        super().__init__()
        self._llm = llm

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        """Synthesize agent outputs into a final buy/sell/hold decision.

        Expected data keys:
            - agent_outputs: list of AgentOutput from analysis agents
            - rgos (optional): EnsembleResult from RGOS pipeline

        If ``rgos`` is present, uses calibrated votes/confidences for the
        agreement gate and adds RGOS metadata to the output.  Otherwise
        falls back to the original raw-signal logic.
        """
        agent_outputs: list[AgentOutput] = data.get("agent_outputs", [])
        rgos_result = data.get("rgos")

        if not agent_outputs:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.0,
                reasoning="No agent outputs to synthesize.",
            )

        # ---- RGOS path (calibrated, regime-aware) ----------------------------
        if rgos_result is not None:
            return self._analyze_with_rgos(symbol, agent_outputs, rgos_result)

        # ---- Original path (backward compatible) -----------------------------
        return self._analyze_original(symbol, agent_outputs)

    # ------------------------------------------------------------------
    # Original (pre-RGOS) analysis path - UNCHANGED
    # ------------------------------------------------------------------

    def _analyze_original(self, symbol: str, agent_outputs: list[AgentOutput]) -> AgentOutput:
        """Original PM logic using raw signals and confidences."""
        # Pre-check: do we meet the minimum agreement threshold?
        bullish = [o for o in agent_outputs if o.signal == Signal.BULLISH and o.confidence >= MIN_CONFIDENCE]
        bearish = [o for o in agent_outputs if o.signal == Signal.BEARISH and o.confidence >= MIN_CONFIDENCE]

        has_bull_consensus = len(bullish) >= MIN_AGREEING_AGENTS
        has_bear_consensus = len(bearish) >= MIN_AGREEING_AGENTS

        if not has_bull_consensus and not has_bear_consensus:
            avg_confidence = sum(o.confidence for o in agent_outputs) / len(agent_outputs)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=avg_confidence,
                reasoning=self._build_hold_reasoning(agent_outputs),
                data={"action": "hold"},
            )

        # Build summary for LLM synthesis
        summary = self._format_agent_outputs(agent_outputs)

        user_prompt = f"""Make your final investment decision for {symbol}.

Agent Analysis Summary:
{summary}

Pre-check results:
- Bullish agents (>0.6 confidence): {len(bullish)} ({', '.join(o.agent_name for o in bullish) or 'none'})
- Bearish agents (>0.6 confidence): {len(bearish)} ({', '.join(o.agent_name for o in bearish) or 'none'})

Provide your final decision (buy/sell/hold), overall confidence, and reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            action = result["action"].lower()
            confidence = float(result["confidence"])

            signal_map = {"buy": Signal.BULLISH, "sell": Signal.BEARISH, "hold": Signal.NEUTRAL}
            signal = signal_map.get(action, Signal.NEUTRAL)

            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=signal,
                confidence=confidence,
                reasoning=result["reasoning"],
                data={"action": action},
            )
        except Exception as exc:
            self.logger.error("Portfolio manager synthesis failed: %s", exc)
            return self._fallback_decision(symbol, agent_outputs, bullish, bearish)

    # ------------------------------------------------------------------
    # RGOS-enhanced analysis path
    # ------------------------------------------------------------------

    def _analyze_with_rgos(
        self,
        symbol: str,
        agent_outputs: list[AgentOutput],
        rgos_result: Any,
    ) -> AgentOutput:
        """PM logic using RGOS calibrated ensemble.

        The RGOS EnsembleResult already contains:
            - final_action:       buy/sell/hold (after all gates + PM compat check)
            - final_confidence:   calibrated ensemble confidence
            - calibrated_votes:   {agent: BUY/SELL/HOLD}  using cal probs
            - calibrated_confs:   {agent: float}
            - pm_gate_passed:     bool (2+ calibrated agents agree with >0.6 conf)
            - ensemble_prob, ensemble_expected_return, consensus_A, regime_id, etc.
        """
        final_action = getattr(rgos_result, "final_action", "hold")
        final_confidence = getattr(rgos_result, "final_confidence", 0.0)
        pm_gate = getattr(rgos_result, "pm_gate_passed", False)
        rgos_action = getattr(rgos_result, "rgos_action", "hold")

        # Build RGOS metadata for the output
        rgos_meta = {}
        if hasattr(rgos_result, "to_dict"):
            rgos_meta = rgos_result.to_dict()

        # If RGOS says HOLD, PM must HOLD (spec requirement)
        if rgos_action == "hold" or not pm_gate:
            avg_confidence = sum(o.confidence for o in agent_outputs) / len(agent_outputs)
            reasoning = self._build_rgos_hold_reasoning(agent_outputs, rgos_result)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=avg_confidence,
                reasoning=reasoning,
                data={"action": "hold", "rgos": rgos_meta},
            )

        # RGOS + PM gate passed: proceed with LLM synthesis
        # Use calibrated votes in the prompt for better LLM context
        cal_votes = getattr(rgos_result, "calibrated_votes", {})
        cal_confs = getattr(rgos_result, "calibrated_confs", {})

        summary = self._format_agent_outputs(agent_outputs)
        cal_summary = "\n".join(
            f"  {a}: vote={cal_votes.get(a, '?')} cal_conf={cal_confs.get(a, 0):.2f}"
            for a in cal_votes
        )

        user_prompt = f"""Make your final investment decision for {symbol}.

Agent Analysis Summary:
{summary}

RGOS Calibrated Votes:
{cal_summary}

RGOS Ensemble: p_ens={getattr(rgos_result, 'ensemble_prob', 0.5):.3f}, action={rgos_action}, confidence={final_confidence:.3f}, regime={getattr(rgos_result, 'regime_id', '?')}

The RGOS ensemble recommends {rgos_action.upper()} with calibrated confidence. Provide your final decision (buy/sell/hold), overall confidence, and reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            action = result["action"].lower()

            # Use RGOS confidence as the authoritative confidence
            # (LLM may provide its own, but RGOS is calibrated)
            confidence = final_confidence

            signal_map = {"buy": Signal.BULLISH, "sell": Signal.BEARISH, "hold": Signal.NEUTRAL}
            signal = signal_map.get(action, Signal.NEUTRAL)

            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=signal,
                confidence=confidence,
                reasoning=result["reasoning"],
                data={
                    "action": action,
                    "rgos": rgos_meta,
                },
            )
        except Exception as exc:
            self.logger.error("PM RGOS synthesis failed: %s", exc)
            # Fallback: use RGOS action directly
            signal_map = {"buy": Signal.BULLISH, "sell": Signal.BEARISH, "hold": Signal.NEUTRAL}
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=signal_map.get(final_action, Signal.NEUTRAL),
                confidence=final_confidence,
                reasoning=f"RGOS fallback: {final_action} (LLM synthesis failed: {exc})",
                data={"action": final_action, "rgos": rgos_meta},
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fallback_decision(
        self,
        symbol: str,
        outputs: list[AgentOutput],
        bullish: list[AgentOutput],
        bearish: list[AgentOutput],
    ) -> AgentOutput:
        """Rule-based fallback when LLM fails."""
        if len(bullish) > len(bearish):
            avg_conf = sum(o.confidence for o in bullish) / len(bullish)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.BULLISH,
                confidence=avg_conf,
                reasoning=f"Fallback: {len(bullish)} bullish agents vs {len(bearish)} bearish",
                data={"action": "buy"},
            )
        elif len(bearish) > len(bullish):
            avg_conf = sum(o.confidence for o in bearish) / len(bearish)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.BEARISH,
                confidence=avg_conf,
                reasoning=f"Fallback: {len(bearish)} bearish agents vs {len(bullish)} bullish",
                data={"action": "sell"},
            )
        return AgentOutput(
            agent_name=self.name,
            symbol=symbol,
            signal=Signal.NEUTRAL,
            confidence=0.3,
            reasoning="Fallback: No clear consensus",
            data={"action": "hold"},
        )

    @staticmethod
    def _format_agent_outputs(outputs: list[AgentOutput]) -> str:
        lines = []
        for o in outputs:
            lines.append(f"  {o.agent_name}:")
            lines.append(f"    Signal: {o.signal.value}")
            lines.append(f"    Confidence: {o.confidence:.2f}")
            lines.append(f"    Reasoning: {o.reasoning[:300]}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _build_hold_reasoning(outputs: list[AgentOutput]) -> str:
        parts = []
        for o in outputs:
            parts.append(f"{o.agent_name}: {o.signal.value} ({o.confidence:.2f})")
        return f"HOLD - insufficient consensus. Signals: {', '.join(parts)}"

    @staticmethod
    def _build_rgos_hold_reasoning(outputs: list[AgentOutput], rgos_result: Any) -> str:
        parts = []
        for o in outputs:
            parts.append(f"{o.agent_name}: {o.signal.value} ({o.confidence:.2f})")

        rgos_action = getattr(rgos_result, "rgos_action", "hold")
        pm_gate = getattr(rgos_result, "pm_gate_passed", False)
        p_ens = getattr(rgos_result, "ensemble_prob", 0.5)
        A = getattr(rgos_result, "consensus_A", 0.0)

        reason_parts = [f"HOLD - RGOS action={rgos_action}, pm_gate={pm_gate}"]
        reason_parts.append(f"p_ens={p_ens:.3f}, A={A:.3f}")
        reason_parts.append(f"Signals: {', '.join(parts)}")

        if rgos_action != "hold":
            edge = getattr(rgos_result, "edge_gate_passed", False)
            mag = getattr(rgos_result, "magnitude_gate_passed", False)
            ind = getattr(rgos_result, "independence_gate_passed", False)
            failed = []
            if not edge:
                failed.append("edge")
            if not mag:
                failed.append("magnitude")
            if not ind:
                failed.append("independence")
            if not pm_gate:
                failed.append("pm_compat(2+agents)")
            if failed:
                reason_parts.append(f"Failed gates: {', '.join(failed)}")

        return " | ".join(reason_parts)
