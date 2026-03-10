"""News sentiment analysis agent via Claude."""

from __future__ import annotations

import logging
from typing import Any

from agents.base_agent import AgentOutput, BaseAgent, Signal
from utils.llm import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a sentiment analysis specialist at a hedge fund. You analyze recent news headlines and summaries to gauge market sentiment for a stock.

Focus on:
- Overall sentiment trend (improving, deteriorating, stable)
- Material news events (product launches, lawsuits, executive changes)
- Analyst upgrades/downgrades
- Industry or sector-wide developments
- Regulatory or political impacts
- Short-term catalysts vs noise

You must respond with valid JSON only (no markdown, no explanation outside JSON):
{
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": 0.0 to 1.0,
  "reasoning": "Explanation of sentiment assessment citing specific news items"
}"""


class SentimentAgent(BaseAgent):
    """Analyzes news sentiment using Claude."""

    name = "SentimentAgent"

    def __init__(self, llm: LLMClient) -> None:
        super().__init__()
        self._llm = llm

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        articles: list[dict] = data.get("news", [])

        if not articles:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning="No recent news articles available for sentiment analysis.",
            )

        # Format news for analysis
        news_text = self._format_articles(articles)

        user_prompt = f"""Analyze the following recent news articles for {symbol} and assess the overall market sentiment.

{news_text}

Based on these news items, provide your sentiment signal (BULLISH/BEARISH/NEUTRAL), confidence (0-1), and reasoning."""

        try:
            result = self._llm.query_json(SYSTEM_PROMPT, user_prompt)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal(result["signal"]),
                confidence=float(result["confidence"]),
                reasoning=result["reasoning"],
                data={"articles_analyzed": len(articles)},
            )
        except Exception as exc:
            self.logger.error("Sentiment analysis failed: %s", exc)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.1,
                reasoning=f"Analysis failed: {exc}",
            )

    @staticmethod
    def _format_articles(articles: list[dict]) -> str:
        """Format news articles into a readable text block."""
        lines = []
        for i, a in enumerate(articles, 1):
            lines.append(f"[{i}] {a.get('created_at', 'Unknown date')}")
            lines.append(f"    Headline: {a.get('headline', 'N/A')}")
            lines.append(f"    Source: {a.get('source', 'N/A')}")
            summary = a.get("summary", "")
            if summary:
                lines.append(f"    Summary: {summary[:500]}")
            lines.append("")
        return "\n".join(lines)
