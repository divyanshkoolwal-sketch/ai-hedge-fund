"""SEC filing analysis agent - analyzes 10-K, 10-Q, 8-K filings via Claude."""

from __future__ import annotations

import logging
from typing import Any

from agents.base_agent import AgentOutput, BaseAgent, Signal
from utils.formatters import truncate_text
from utils.llm import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior fundamental analyst at a hedge fund specializing in SEC filing analysis. You analyze 10-K (annual reports), 10-Q (quarterly reports), and 8-K (material events) filings to assess a company's financial health, risk factors, and investment potential.

Focus on:
- Revenue growth and profitability trends
- Balance sheet strength (debt levels, cash position)
- Risk factors and legal proceedings
- Management discussion and analysis (MD&A)
- Material events or changes in business operations
- Accounting red flags or unusual items

You must respond with valid JSON only (no markdown, no explanation outside JSON):
{
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": 0.0 to 1.0,
  "reasoning": "Detailed explanation citing specific filing data"
}"""


class SECFilingAgent(BaseAgent):
    """Analyzes SEC filings (10-K, 10-Q, 8-K) using Claude."""

    name = "SECFilingAgent"

    def __init__(self, llm: LLMClient) -> None:
        super().__init__()
        self._llm = llm

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        filings: list[dict] = data.get("filings", [])

        if not filings:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning="No SEC filings available for analysis.",
            )

        # Build combined filing text for analysis
        filing_sections = []
        for f in filings:
            content = truncate_text(f.get("content", ""), max_chars=25_000)
            filing_sections.append(
                f"=== {f['filing_type']} (Filed: {f['filing_date']}) ===\n{content}"
            )

        combined_text = "\n\n".join(filing_sections)
        combined_text = truncate_text(combined_text, max_chars=70_000)

        user_prompt = f"""Analyze the following SEC filings for {symbol} and provide your investment signal.

{combined_text}

Based on your analysis of these filings, provide your signal (BULLISH/BEARISH/NEUTRAL), confidence (0-1), and detailed reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal(result["signal"]),
                confidence=float(result["confidence"]),
                reasoning=result["reasoning"],
                data={"filings_analyzed": len(filings)},
            )
        except Exception as exc:
            self.logger.error("SEC filing analysis failed: %s", exc)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning=f"Analysis failed: {exc}",
            )
