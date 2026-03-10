"""Risk manager agent - pure math, no LLM. Enforces position limits and computes sizing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from agents.base_agent import AgentOutput, BaseAgent, Signal

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    """Output of risk validation."""

    approved: bool
    position_size_shares: int
    position_size_dollars: float
    reason: str
    risk_metrics: dict[str, Any]


class RiskManagerAgent(BaseAgent):
    """Deterministic risk management - validates and sizes positions.

    No LLM is used. All decisions are rule-based.
    """

    name = "RiskManagerAgent"

    def __init__(
        self,
        max_position_pct: float = 0.10,
        max_portfolio_risk: float = 0.20,
        max_single_trade_pct: float = 0.05,
    ) -> None:
        super().__init__()
        self.max_position_pct = max_position_pct
        self.max_portfolio_risk = max_portfolio_risk
        self.max_single_trade_pct = max_single_trade_pct

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        """Run risk checks. `data` must include portfolio_state, price, and proposed_action."""
        decision = self.validate_trade(
            symbol=symbol,
            proposed_action=data.get("proposed_action", "hold"),
            confidence=data.get("confidence", 0.0),
            current_price=data.get("price", 0.0),
            portfolio_equity=data.get("portfolio_equity", 0.0),
            portfolio_cash=data.get("portfolio_cash", 0.0),
            current_positions=data.get("current_positions", {}),
            volatility=data.get("volatility"),
        )

        signal = Signal.NEUTRAL
        if decision.approved:
            if data.get("proposed_action") == "buy":
                signal = Signal.BULLISH
            elif data.get("proposed_action") == "sell":
                signal = Signal.BEARISH

        return AgentOutput(
            agent_name=self.name,
            symbol=symbol,
            signal=signal,
            confidence=1.0 if decision.approved else 0.0,
            reasoning=decision.reason,
            data={
                "approved": decision.approved,
                "shares": decision.position_size_shares,
                "dollars": decision.position_size_dollars,
                **decision.risk_metrics,
            },
        )

    def validate_trade(
        self,
        symbol: str,
        proposed_action: str,
        confidence: float,
        current_price: float,
        portfolio_equity: float,
        portfolio_cash: float,
        current_positions: dict[str, float],
        volatility: float | None = None,
    ) -> RiskDecision:
        """Validate a proposed trade against risk limits and compute position size."""
        risk_metrics: dict[str, Any] = {}

        if proposed_action == "hold" or current_price <= 0 or portfolio_equity <= 0:
            return RiskDecision(
                approved=False,
                position_size_shares=0,
                position_size_dollars=0.0,
                reason="No trade proposed or invalid price/equity.",
                risk_metrics=risk_metrics,
            )

        # Max position size (% of portfolio)
        max_position_dollars = portfolio_equity * self.max_position_pct
        risk_metrics["max_position_dollars"] = round(max_position_dollars, 2)

        # Max single trade size
        max_trade_dollars = portfolio_equity * self.max_single_trade_pct
        risk_metrics["max_trade_dollars"] = round(max_trade_dollars, 2)

        # Current exposure in this symbol
        current_exposure = current_positions.get(symbol, 0.0)
        risk_metrics["current_exposure"] = round(current_exposure, 2)

        # Total portfolio exposure
        total_exposure = sum(current_positions.values())
        exposure_ratio = total_exposure / portfolio_equity if portfolio_equity > 0 else 0
        risk_metrics["total_exposure_ratio"] = round(exposure_ratio, 4)

        if proposed_action == "buy":
            # Check portfolio risk limit
            if exposure_ratio >= self.max_portfolio_risk:
                return RiskDecision(
                    approved=False,
                    position_size_shares=0,
                    position_size_dollars=0.0,
                    reason=f"Total portfolio exposure ({exposure_ratio:.1%}) exceeds max ({self.max_portfolio_risk:.1%}).",
                    risk_metrics=risk_metrics,
                )

            # Check single position limit
            if current_exposure >= max_position_dollars:
                return RiskDecision(
                    approved=False,
                    position_size_shares=0,
                    position_size_dollars=0.0,
                    reason=f"Position in {symbol} already at max ({current_exposure:.0f}/{max_position_dollars:.0f}).",
                    risk_metrics=risk_metrics,
                )

            # Check cash available
            if portfolio_cash < current_price:
                return RiskDecision(
                    approved=False,
                    position_size_shares=0,
                    position_size_dollars=0.0,
                    reason=f"Insufficient cash (${portfolio_cash:.0f}) for even 1 share at ${current_price:.2f}.",
                    risk_metrics=risk_metrics,
                )

            # Compute position size
            remaining_room = max_position_dollars - current_exposure
            trade_dollars = min(max_trade_dollars, remaining_room, portfolio_cash)

            # Adjust for volatility if available
            if volatility and volatility > 0.4:
                trade_dollars *= 0.5  # Halve position for high-vol stocks
                risk_metrics["volatility_adjustment"] = 0.5

            # Scale by confidence
            trade_dollars *= confidence
            risk_metrics["confidence_scaling"] = confidence

            shares = int(trade_dollars / current_price)
            if shares < 1:
                return RiskDecision(
                    approved=False,
                    position_size_shares=0,
                    position_size_dollars=0.0,
                    reason="Computed position size is less than 1 share.",
                    risk_metrics=risk_metrics,
                )

            return RiskDecision(
                approved=True,
                position_size_shares=shares,
                position_size_dollars=round(shares * current_price, 2),
                reason=f"Approved: {shares} shares of {symbol} at ${current_price:.2f} = ${shares * current_price:.2f}",
                risk_metrics=risk_metrics,
            )

        elif proposed_action == "sell":
            # For sells, liquidate current position (or as much as we have)
            if current_exposure <= 0:
                return RiskDecision(
                    approved=False,
                    position_size_shares=0,
                    position_size_dollars=0.0,
                    reason=f"No position in {symbol} to sell.",
                    risk_metrics=risk_metrics,
                )

            shares = int(current_exposure / current_price)
            shares = max(1, shares)

            return RiskDecision(
                approved=True,
                position_size_shares=shares,
                position_size_dollars=round(shares * current_price, 2),
                reason=f"Approved sell: {shares} shares of {symbol} at ${current_price:.2f}",
                risk_metrics=risk_metrics,
            )

        return RiskDecision(
            approved=False,
            position_size_shares=0,
            position_size_dollars=0.0,
            reason=f"Unknown action: {proposed_action}",
            risk_metrics=risk_metrics,
        )
