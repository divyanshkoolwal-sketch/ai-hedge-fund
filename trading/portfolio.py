"""Portfolio state dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PortfolioState:
    """Snapshot of current portfolio state from Alpaca."""

    equity: float = 0.0
    cash: float = 0.0
    buying_power: float = 0.0
    positions: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def position_symbols(self) -> list[str]:
        return list(self.positions.keys())

    @property
    def total_exposure(self) -> float:
        return sum(p.get("market_value", 0.0) for p in self.positions.values())

    @property
    def exposure_ratio(self) -> float:
        if self.equity <= 0:
            return 0.0
        return self.total_exposure / self.equity

    def get_position_value(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        if not pos:
            return 0.0
        return pos.get("market_value", 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "equity": self.equity,
            "cash": self.cash,
            "buying_power": self.buying_power,
            "positions": self.positions,
            "total_exposure": self.total_exposure,
            "exposure_ratio": self.exposure_ratio,
        }
