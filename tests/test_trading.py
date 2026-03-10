"""Trading module tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading.portfolio import PortfolioState
from trading.risk import compute_max_drawdown, compute_sharpe_ratio, compute_volatility


class TestPortfolioState:
    def test_empty_portfolio(self):
        ps = PortfolioState()
        assert ps.equity == 0.0
        assert ps.total_exposure == 0.0
        assert ps.exposure_ratio == 0.0
        assert ps.position_symbols == []

    def test_with_positions(self):
        ps = PortfolioState(
            equity=100_000,
            cash=80_000,
            positions={
                "AAPL": {"market_value": 10_000, "qty": 50},
                "MSFT": {"market_value": 10_000, "qty": 30},
            },
        )
        assert ps.total_exposure == 20_000
        assert ps.exposure_ratio == pytest.approx(0.20)
        assert ps.get_position_value("AAPL") == 10_000
        assert ps.get_position_value("GOOGL") == 0.0
        assert set(ps.position_symbols) == {"AAPL", "MSFT"}

    def test_to_dict(self):
        ps = PortfolioState(equity=100_000, cash=50_000)
        d = ps.to_dict()
        assert d["equity"] == 100_000
        assert d["cash"] == 50_000
        assert "exposure_ratio" in d


class TestRiskHelpers:
    def test_compute_volatility(self):
        prices = pd.Series([100, 102, 101, 103, 105, 104, 106, 108, 107, 109,
                            110, 112, 111, 113, 115, 114, 116, 118, 117, 119,
                            120, 122])
        vol = compute_volatility(prices, window=20)
        assert vol > 0
        assert vol < 2.0  # Reasonable annualized vol

    def test_compute_volatility_short_series(self):
        prices = pd.Series([100, 102, 101])
        vol = compute_volatility(prices, window=20)
        assert vol >= 0

    def test_compute_max_drawdown(self):
        # Simple case: goes up then down
        prices = pd.Series([100, 110, 120, 100, 90, 95])
        dd = compute_max_drawdown(prices)
        assert dd == pytest.approx(-0.25)  # 90/120 - 1

    def test_compute_max_drawdown_empty(self):
        assert compute_max_drawdown(pd.Series([], dtype=float)) == 0.0

    def test_compute_sharpe_ratio(self):
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252) * 0.01 + 0.001)
        sharpe = compute_sharpe_ratio(returns)
        assert isinstance(sharpe, float)

    def test_compute_sharpe_zero_std(self):
        returns = pd.Series([0.0, 0.0, 0.0])
        assert compute_sharpe_ratio(returns) == 0.0
