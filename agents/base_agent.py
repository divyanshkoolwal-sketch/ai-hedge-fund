"""Base agent ABC and AgentOutput dataclass."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Signal(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


@dataclass
class AgentOutput:
    """Standardized output from every analysis agent."""

    agent_name: str
    symbol: str
    signal: Signal
    confidence: float  # 0.0 to 1.0
    reasoning: str
    data: dict[str, Any] = field(default_factory=dict)

    # --- RGOS additive fields (optional; do not break existing usage) ---------
    direction_prob_raw: float | None = None   # P(return > 0), derived if not set
    expected_return_raw: float | None = None  # Optional point estimate
    uncertainty_raw: float | None = None      # Optional uncertainty measure
    evidence_ids: list[str] = field(default_factory=list)  # Stable evidence IDs

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, self.confidence))


class BaseAgent(ABC):
    """Abstract base class for all analysis agents."""

    name: str = "BaseAgent"

    def __init__(self) -> None:
        self.logger = logging.getLogger(self.name)

    @abstractmethod
    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        """Run analysis and return a structured output.

        Args:
            symbol: Ticker symbol (e.g. "AAPL").
            data: Dict of ingested data (filings, transcripts, bars, news, etc.).

        Returns:
            AgentOutput with signal, confidence, and reasoning.
        """
        ...
