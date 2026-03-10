"""Trade executor agent - submits orders via Alpaca API. No LLM used."""

from __future__ import annotations

import logging
from typing import Any

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from agents.base_agent import AgentOutput, BaseAgent, Signal
from config import Settings
from storage.database import Database

logger = logging.getLogger(__name__)


class TradeExecutorAgent(BaseAgent):
    """Executes trades via Alpaca. Deterministic - no LLM."""

    name = "TradeExecutorAgent"

    def __init__(self, settings: Settings, db: Database) -> None:
        super().__init__()
        self._client = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
            paper=True,
        )
        self._db = db

    def analyze(self, symbol: str, data: dict[str, Any]) -> AgentOutput:
        """Execute a trade based on risk-approved decision.

        Expected data keys:
            - action: "buy" or "sell"
            - shares: number of shares
            - run_id: pipeline run ID
        """
        action = data.get("action", "hold")
        shares = data.get("shares", 0)
        run_id = data.get("run_id", "unknown")

        if action == "hold" or shares <= 0:
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=1.0,
                reasoning="No trade to execute (HOLD or 0 shares).",
            )

        try:
            order = self._submit_order(symbol, action, shares)
            trade_id = self._db.save_trade(
                run_id=run_id,
                symbol=symbol,
                side=action,
                qty=shares,
                order_type="market",
                alpaca_order_id=str(order.id),
                status=str(order.status),
            )

            signal = Signal.BULLISH if action == "buy" else Signal.BEARISH
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=signal,
                confidence=1.0,
                reasoning=f"Order submitted: {action} {shares} shares. Order ID: {order.id}, Status: {order.status}",
                data={
                    "order_id": str(order.id),
                    "status": str(order.status),
                    "trade_db_id": trade_id,
                },
            )
        except Exception as exc:
            self.logger.error("Order execution failed for %s: %s", symbol, exc)
            return AgentOutput(
                agent_name=self.name,
                symbol=symbol,
                signal=Signal.NEUTRAL,
                confidence=0.0,
                reasoning=f"Order execution failed: {exc}",
            )

    def _submit_order(self, symbol: str, action: str, shares: int) -> Any:
        """Submit a market order to Alpaca."""
        side = OrderSide.BUY if action == "buy" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=symbol,
            qty=shares,
            side=side,
            time_in_force=TimeInForce.DAY,
        )
        order = self._client.submit_order(order_data=request)
        self.logger.info("Submitted %s order: %s %d shares of %s", action, order.id, shares, symbol)
        return order

    def get_account(self) -> dict[str, Any]:
        """Get current Alpaca account info."""
        account = self._client.get_account()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "buying_power": float(account.buying_power),
            "portfolio_value": float(account.portfolio_value),
        }

    def get_positions(self) -> dict[str, dict[str, Any]]:
        """Get current open positions as {symbol: {qty, market_value, ...}}."""
        positions = self._client.get_all_positions()
        result = {}
        for pos in positions:
            result[pos.symbol] = {
                "qty": float(pos.qty),
                "market_value": float(pos.market_value),
                "avg_entry_price": float(pos.avg_entry_price),
                "unrealized_pl": float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc),
                "current_price": float(pos.current_price),
            }
        return result
