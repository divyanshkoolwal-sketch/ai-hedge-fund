"""Earnings call transcript analysis agent via Claude."""

from __future__ import annotations

import logging
from typing import Any

from agents.base_agent import AgentOutput, BaseAgent, Signal
from utils.formatters import truncate_text
from utils.llm import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert equity analyst specializing in earnings call analysis. You listen to management commentary, analyst Q&A, and forward guidance to assess company prospects.

Focus on:
- Revenue and earnings guidance (raised, maintained, lowered)
- Management tone and confidence level
- Key growth drivers and headwinds discussed
- Capital allocation plans (buybacks, dividends, M&A)
- Analyst concerns and management responses
- Any surprises vs consensus expectations

You must respond with valid JSON only (no markdown, no explanation outside JSON):
{
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": 0.0 to 1.0,
  "reasoning": "Detailed explanation citing specific transcript quotes or themes"
}"""


class EarningsCallAgent(BaseAgent):
    """Analyzes earnings call transcripts using Claude."""

    name = "EarningsCallAgent"

    def __init__(self, llm: LLMClient) -> None:
        super().__init__()
        self._llm = llm

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        transcripts: list[dict] = data.get("transcripts", [])

        if not transcripts:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning="No earnings transcripts available for analysis.",
            )

        # Build combined transcript text
        sections = []
        for t in transcripts:
            text = truncate_text(t.get("transcript", ""), max_chars=35_000)
            sections.append(
                f"=== Q{t['quarter']} {t['year']} Earnings Call ===\n{text}"
            )

        combined = "\n\n".join(sections)
        combined = truncate_text(combined, max_chars=70_000)

        user_prompt = f"""Analyze the following earnings call transcripts for {symbol} and provide your investment signal.

{combined}

Based on your analysis of management commentary, guidance, and analyst Q&A, provide your signal (BULLISH/BEARISH/NEUTRAL), confidence (0-1), and detailed reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal(result["signal"]),
                confidence=float(result["confidence"]),
                reasoning=result["reasoning"],
                data={"transcripts_analyzed": len(transcripts)},
            )
        except Exception as exc:
            self.logger.error("Earnings call analysis failed: %s", exc)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning=f"Analysis failed: {exc}",
            )
