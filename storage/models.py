"""Data models for database records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class AgentDecisionRecord:
    """Represents a stored agent decision."""

    id: int
    run_id: str
    symbol: str
    agent_name: str
    signal: str
    confidence: float
    reasoning: str
    raw_data: str | None
    created_at: str

    @classmethod
    def from_row(cls, row) -> AgentDecisionRecord:
        return cls(
            id=row["id"],
            run_id=row["run_id"],
            symbol=row["symbol"],
            agent_name=row["agent_name"],
            signal=row["signal"],
            confidence=row["confidence"],
            reasoning=row["reasoning"],
            raw_data=row["raw_data"],
            created_at=row["created_at"],
        )


@dataclass
class TradeRecord:
    """Represents a stored trade."""

    id: int
    run_id: str
    symbol: str
    side: str
    qty: float
    order_type: str
    status: str
    alpaca_order_id: str | None
    filled_price: float | None
    created_at: str

    @classmethod
    def from_row(cls, row) -> TradeRecord:
        return cls(
            id=row["id"],
            run_id=row["run_id"],
            symbol=row["symbol"],
            side=row["side"],
            qty=row["qty"],
            order_type=row["order_type"],
            status=row["status"],
            alpaca_order_id=row["alpaca_order_id"],
            filled_price=row["filled_price"],
            created_at=row["created_at"],
        )


@dataclass
class PortfolioSnapshotRecord:
    """Represents a stored portfolio snapshot."""

    id: int
    run_id: str
    total_equity: float
    cash: float
    positions_json: str
    created_at: str

    @classmethod
    def from_row(cls, row) -> PortfolioSnapshotRecord:
        return cls(
            id=row["id"],
            run_id=row["run_id"],
            total_equity=row["total_equity"],
            cash=row["cash"],
            positions_json=row["positions_json"],
            created_at=row["created_at"],
        )
